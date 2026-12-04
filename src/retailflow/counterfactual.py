"""Compare bounded retail plans on independent business snapshots."""

import json
import re
from collections import Counter

from langchain_core.messages import HumanMessage, ToolMessage

from retailflow.tools import invoke, valid_arguments
from retailflow.upstream.data_model import RetailDB


TEAM_ACTIONS = {"cancel_pending_order", "return_delivered_order_items", "exchange_delivered_order_items"}
CONDITIONAL = re.compile(r"\b(?:if|unless|otherwise|whichever|instead)\b", re.I)

ACTION = {"type": "object", "properties": {"name": {"type": "string", "enum": sorted(TEAM_ACTIONS)},
                                           "args": {"type": "object"}},
          "required": ["name", "args"], "additionalProperties": False}


def _tool(name, description, key, schema):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": {key: schema}, "required": [key],
                           "additionalProperties": False}}}


PLAN_TOOL = _tool("submit_retail_plans", "Submit up to two distinct sequences of potential retail actions.", "plans",
                  {"type": "array", "minItems": 1, "maxItems": 2, "items": {
                      "type": "array", "minItems": 1, "maxItems": 4, "items": ACTION}})
REVIEW_TOOL = _tool("choose_retail_plan", "Select one plan by zero-based index. Use -1 to abstain.", "index",
                    {"type": "integer", "enum": [-1, 0, 1]})

PLAN_PROMPT = (
    "You are the planning agent. Submit the requested primary sequence and any distinct, explicitly authorized "
    "fallback through the native submit_retail_plans tool. Use only verified order, item, catalog and payment IDs. "
    "Map every applicable operation in a sequence, including all orders. For a refund preference fallback, keep the "
    "items and orders unchanged and use each order's original payment method. The executor draft is tentative. "
    "Action keys are name and args. Return args: order_id, item_ids, payment_method_id. Exchange adds new_item_ids. "
    "Cancellation args: order_id and reason ('ordered by mistake' or 'no longer needed'). "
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


def parse_native_payload(response, tool, key):
    if response.invalid_tool_calls or response.response_metadata.get("done_reason") == "length" or len(response.tool_calls) != 1:
        return None
    call = response.tool_calls[0]
    return call["args"].get(key) if call["name"] == tool["function"]["name"] and set(call["args"]) == {key} else None


def candidate_plans(value):
    if not isinstance(value, list) or not 1 <= len(value) <= 2:
        return []
    plans = []
    for plan in value:
        if not isinstance(plan, list) or not 1 <= len(plan) <= 4:
            return []
        for action in plan:
            if (not isinstance(action, dict) or set(action) != {"name", "args"}
                    or not isinstance(action["name"], str) or action["name"] not in TEAM_ACTIONS
                    or not valid_arguments(action["name"], action["args"])):
                return []
        if plan not in plans:
            plans.append(plan)
    return plans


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
                    orders[order["order_id"]] = {key: order[key] for key in ("order_id", "items", "status", "payment_history")}
            elif message.name == "get_product_details":
                product = json.loads(message.content)["data"]
                products[product["product_id"]] = {key: product[key] for key in ("product_id", "name", "variants")}
    return {"customer_messages": customers, "verified_orders": list(orders.values()),
            "verified_catalog": list(products.values()), "confirmed_outcomes": outcomes}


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
                if isinstance(event, ToolMessage) and event.name in TEAM_ACTIONS:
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
