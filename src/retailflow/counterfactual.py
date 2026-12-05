"""Compare bounded retail plans on independent business snapshots."""

import json
import re
from collections import Counter

from langchain_core.messages import HumanMessage, ToolMessage

from retailflow.tools import SCHEMAS, invoke, valid_arguments
from retailflow.upstream.data_model import RetailDB


TEAM_ACTIONS = {"cancel_pending_order", "return_delivered_order_items", "exchange_delivered_order_items"}
CONDITIONAL = re.compile(r"\b(?:if|unless|otherwise|whichever|instead)\b", re.I)
OPERATIONS = re.compile(r"\b(?:return|exchange|cancel)\b", re.I)
CROSS_ORDER_PAYMENT = re.compile(r"\b(?:(?:other|another) order|each other)['’]s (?:original )?payment method\b", re.I)
EXCLUDED_OPERATIONS = re.compile(r"\b(?:do not|don['’]t|never|without)\s+(?:return|exchange|cancel)\b"
                                 r"(?:\s+(?:or|nor)\s+(?:return|exchange|cancel)\b)*", re.I)


def needs_plan_comparison(customer):
    """Route competing business operations and cross-order refund alternatives."""
    if not CONDITIONAL.search(customer):
        return False
    requested = EXCLUDED_OPERATIONS.sub("", customer)
    operations = {name.lower() for name in OPERATIONS.findall(requested)}
    return len(operations) > 1 or ("return" in operations and bool(CROSS_ORDER_PAYMENT.search(requested)))

ITEM_IDS = {"type": "array", "items": {"type": "string"}, "minItems": 1}
ACTION = {"type": "object", "properties": {"name": {"type": "string", "enum": sorted(TEAM_ACTIONS)},
                                           "order_id": {"type": "string"}, "item_ids": ITEM_IDS,
                                           "new_item_ids": ITEM_IDS, "payment_method_id": {"type": "string"},
                                           "reason": {"type": "string", "enum": ["ordered by mistake", "no longer needed"]}},
          "required": ["name", "order_id"], "additionalProperties": False}


def _tool(name, description, properties):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": list(properties),
                           "additionalProperties": False}}}


PLAN_TOOL = _tool("submit_retail_plans", "Submit primary and fallback plans as two separate action lists.",
                  {key: {"type": "array", "maxItems": 4, "items": ACTION} for key in ("primary", "fallback")})
REVIEW_TOOL = _tool("choose_retail_plan", "Select one plan by zero-based index. Use -1 to abstain.",
                    {"index": {"type": "integer", "enum": [-1, 0, 1]}})
STAGE_TOOL = _tool("stage_reviewed_action", "Show the next reviewed action for user confirmation.", {})
STAGE_TOOL_NAME = STAGE_TOOL["function"]["name"]

PLAN_PROMPT = (
    "You are the planning agent. Submit the requested primary sequence and any distinct, explicitly authorized "
    "fallback through the native submit_retail_plans tool. Use only verified order, item, catalog and payment IDs. "
    "Map every applicable operation in a sequence, including all orders. For a refund preference fallback, keep the "
    "items and orders unchanged and use each order's original_payment_method_id. Changing a refund method is still a return. "
    "The executor draft is tentative. Return steps have four flat keys: name, order_id, item_ids, payment_method_id. "
    "Exchange also needs new_item_ids. Cancellation uses name, order_id, reason. "
    "Put the alternatives in separate primary and fallback lists. Each list is the whole sequence for that alternative. "
    "When the customer asks to choose between mutually exclusive operations, put each complete option in its own list. "
    "Group multiple items of the same order and operation into one step. "
    "Use an empty list for an alternative you cannot infer. "
    "When the customer asks for a fallback and the first branch has a genuine candidate, submit both. "
    "Do not invent substitute products or silently omit requested actions. Emit exactly one native call."
)
REVIEW_PROMPT = (
    "You independently review retail plans that were simulated on separate business copies. Select a feasible plan "
    "that fully respects the customer's items, preferences, conditions and ordering. Apply their fallback only when "
    "its condition holds. Use the reported simulated results to compare monetary outcomes when requested. "
    "Abstain if neither plan is faithful to the customer. A feasible plan is not user confirmation. "
    "Emit exactly one native choose_retail_plan call."
)


def parse_native_payload(response, tool):
    if response.invalid_tool_calls or response.response_metadata.get("done_reason") == "length" or len(response.tool_calls) != 1:
        return None
    call = response.tool_calls[0]
    required = tool["function"]["parameters"]["required"]
    return call["args"] if call["name"] == tool["function"]["name"] and set(call["args"]) == set(required) else None


def candidate_plans(value, previous=None):
    if value is None:
        return [], ["Call submit_retail_plans exactly once with primary and fallback lists."]
    plans, errors = [], []
    for branch in ("primary", "fallback"):
        rows = value[branch]
        if not isinstance(rows, list) or len(rows) > 4:
            errors.append(f"{branch} must contain at most four action objects.")
            continue
        original_rows = previous.get(branch) if previous else None
        if isinstance(original_rows, list) and original_rows and (len(original_rows) != len(rows) or any(
                isinstance(original, dict) and isinstance(original.get("name"), str) and original["name"] in TEAM_ACTIONS
                and (not isinstance(repaired, dict) or repaired.get("name") != original["name"])
                for original, repaired in zip(original_rows, rows))):
            errors.append(f"Repair must preserve the action sequence in the submitted {branch} branch.")
            continue
        plan = []
        for index, row in enumerate(rows, start=1):
            if not isinstance(row, dict) or not isinstance(row.get("name"), str) or row["name"] not in TEAM_ACTIONS:
                errors.append(f"{branch} step {index} needs a supported action name.")
                continue
            args = {key: value for key, value in row.items() if key != "name"}
            if not valid_arguments(row["name"], args):
                expected = SCHEMAS[row["name"]]
                missing = sorted(expected.keys() - args.keys())
                unexpected = sorted(args.keys() - expected.keys())
                fields = ", ".join(sorted(expected))
                errors.append(f"{branch} step {index} ({row['name']}) requires {fields}. "
                              f"Missing fields: {missing}. Unexpected fields: {unexpected}. "
                              "Use nonempty strings and nonempty lists of strings for item IDs.")
                continue
            plan.append({"name": row["name"], "args": args})
        if plan and plan not in plans:
            plans.append(plan)
    return ([], errors) if errors else (plans, [])


def simulate_plans(session, verified_order_ids, plans, verified_catalog=()):
    """Call the same business methods as live execution without a live dispatcher or store."""
    results = []
    catalog = {product["product_id"]: product["variants"] for product in verified_catalog}
    for plan in plans:
        snapshot = RetailDB.model_validate(session["business"])
        steps = []
        for action in plan:
            name, args = action["name"], action["args"]
            order_id = args["order_id"]
            step = {"order_id": order_id, "name": name}
            steps.append(step)
            order = snapshot.orders.get(order_id)
            if not session.get("user_id") or order_id not in verified_order_ids or not order or order.user_id != session["user_id"]:
                step.update(code="UNVERIFIED_ORDER")
                break
            try:
                previous = order.model_dump(mode="json")
                if name == "exchange_delivered_order_items":
                    products = {item["item_id"]: item["product_id"] for item in previous["items"]}
                    business_catalog = session["business"]["products"]
                    if any((variants := catalog.get(products.get(old_id), {})).get(new_id) is None
                           or variants[new_id] != business_catalog[products[old_id]]["variants"].get(new_id)
                           for old_id, new_id in zip(args["item_ids"], args["new_item_ids"])):
                        step.update(code="UNVERIFIED_REPLACEMENT")
                        break
                result = invoke(snapshot, name, args)
            except ValueError as error:
                step.update(code="POLICY_DENIED", reason=str(error))
                break
            step.update(code="OK", status=result["status"])
            if name == "return_delivered_order_items":
                counts = Counter(args["item_ids"])
                subtotal = 0.0
                for item in previous["items"]:
                    if counts[item["item_id"]]:
                        subtotal += item["price"]
                        counts[item["item_id"]] -= 1
                step["return_item_subtotal"] = round(subtotal, 2)
            elif name == "exchange_delivered_order_items":
                step["exchange_price_difference"] = result["exchange_price_difference"]
            else:
                step["refund_total"] = round(sum(payment["amount"] for payment in
                    result["payment_history"][len(previous["payment_history"]):]
                    if payment["transaction_type"] == "refund"), 2)
        results.append({"feasible": len(steps) == len(plan) and all(step["code"] == "OK" for step in steps),
                        "steps": steps})
    return results


def live_evidence(messages, user_id):
    customers, orders, products, outcomes = [], {}, {}, []
    for message in messages:
        if isinstance(message, HumanMessage) and not message.additional_kwargs.get("confirmed_proposal_id"):
            customers.append(message.content)
        elif message.additional_kwargs.get("committed_tool"):
            outcomes.append(json.loads(message.content.removeprefix("Application outcome: ")))
        elif isinstance(message, ToolMessage) and message.status == "success":
            if message.name == "get_order_details":
                order = json.loads(message.content)["data"]
                if order["user_id"] == user_id:
                    summary = {key: order[key] for key in ("order_id", "items", "status")}
                    if order["payment_history"]:
                        summary["original_payment_method_id"] = order["payment_history"][0]["payment_method_id"]
                    orders[order["order_id"]] = summary
            elif message.name == "get_product_details":
                product = json.loads(message.content)["data"]
                products[product["product_id"]] = {key: product[key] for key in ("product_id", "name", "variants")}
    return {"customer_messages": customers, "verified_orders": list(orders.values()),
            "verified_catalog": list(products.values()), "confirmed_outcomes": outcomes}


def unread_exchange_product(evidence):
    """Find the catalog key for an explicitly named item in an authenticated order read."""
    customer = "\n".join(text for text in evidence["customer_messages"] if isinstance(text, str))
    if re.search(r"\b(?:do not|don['’]t|never|no longer)\b[^.!?;\n]*\bexchange\b"
                 r"|\b(?:never mind|forget that|changed my mind)\b", customer, re.I):
        return None
    mentions = re.findall(r"(?:^|[.!?;]\s+|\band\s+)(?:in (?:order )?(#W\d+),\s+)?(?:please )?"
                          r"exchange\s+([^.!?;\n]+?)\s+(?:for|to|with)\b", customer, re.I | re.M)
    if len(mentions) != 1:
        return None
    prefix, mention = mentions[0]
    refs = set(re.findall(r"#W\d+", f"{prefix} {mention}".upper()))
    if len(refs) > 1 or refs != set(re.findall(r"#W\d+", customer.upper())):
        return None
    products = {item["product_id"] for order in evidence["verified_orders"] if order["status"] == "delivered"
                and (not refs or order["order_id"] in refs)
                for item in order["items"]
                if re.search(r"(?<!\w)" + re.escape(item["name"].replace("-", " ")) + r"(?!\w)",
                             mention.replace("-", " "), re.I)}
    if len(products) == 1:
        product_id = products.pop()
        if not any(product["product_id"] == product_id for product in evidence["verified_catalog"]):
            return product_id
    return None


def active_plan(messages, user_id):
    """Advance a plan only from application receipts following its actual proposals."""
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, HumanMessage) and not message.additional_kwargs.get("confirmed_proposal_id"):
            return None
        plan = message.additional_kwargs.get("counterfactual_plan")
        if plan is not None and plan["user_id"] == user_id:
            tail = messages[index + 1:]
            actions = plan["actions"]
            step, proposed, seen = 0, {}, set()
            for event in tail:
                if isinstance(event, ToolMessage) and event.name in TEAM_ACTIONS | {STAGE_TOOL_NAME}:
                    proposal = json.loads(event.content).get("proposal")
                    if proposal:
                        proposed[proposal["proposal_id"]] = {key: proposal[key] for key in ("name", "args")}
                elif event.additional_kwargs.get("committed_tool"):
                    receipt = json.loads(event.content.removeprefix("Application outcome: "))
                    proposal_id = receipt.get("proposal_id")
                    if proposal_id in seen:
                        continue
                    if step < len(actions) and proposed.get(proposal_id) == actions[step]:
                        step += 1
                        seen.add(proposal_id)
            request_start = next((offset for offset in range(index - 1, -1, -1)
                                  if messages[offset].additional_kwargs.get("request_start")), 0)
            explain = any(isinstance(customer, HumanMessage) and isinstance(customer.content, str)
                          and re.search(r"\b(?:explain|tell me) why\b", customer.content, re.I)
                          for customer in messages[request_start:index])
            return {"remaining": actions[step:], "completed": step,
                    "rejections": plan.get("rejections", []) if explain else []}
    return None
