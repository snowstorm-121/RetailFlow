"""Define a custom Reasoning and Action agent.

Works with a chat model with tool calling support.
"""

from datetime import UTC, datetime
import json
import re
import time
from typing import Dict, List, Literal, cast

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, messages_to_dict
from langgraph.graph import StateGraph, add_messages
from langgraph.prebuilt import ToolNode
from langgraph.runtime import Runtime

from react_agent.context import Context
from react_agent.state import InputState, RetailState, State
from react_agent.tools import ASK_USER_FIELDS, RETAIL_TOOLS, TOOLS, native_dialogue_examples, retail_tools_for_session
from retailflow.tools import ADDRESS_TOOLS, IDENTITY_TOOLS, WRITE_TOOLS, valid_arguments
from react_agent.utils import load_chat_model

# Define the function that calls the model


async def call_model(
    state: State, runtime: Runtime[Context]
) -> Dict[str, List[AIMessage]]:
    """Call the LLM powering our "agent".

    This function prepares the prompt, initializes the model, and processes the response.

    Args:
        state (State): The current state of the conversation.
        config (RunnableConfig): Configuration for the model run.

    Returns:
        dict: A dictionary containing the model's response message.
    """
    # Initialize the model with tool binding. Change the model or add more tools here.
    model = load_chat_model(runtime.context).bind_tools(TOOLS)

    # Format the system prompt. Customize this to change the agent's behavior.
    system_message = runtime.context.system_prompt.format(
        system_time=datetime.now(tz=UTC).isoformat()
    )

    # Get the model's response
    response = cast( # type: ignore[redundant-cast]
        AIMessage,
        await model.ainvoke(
            [{"role": "system", "content": system_message}, *state.messages],
            stream=False,
        ),
    )

    # Handle the case when it's the last step and the model still wants to use a tool
    if state.is_last_step and response.tool_calls:
        return {
            "messages": [
                AIMessage(
                    id=response.id,
                    content="Sorry, I could not find an answer to your question in the specified number of steps.",
                )
            ]
        }

    # Return the model's response as a list to be added to existing messages
    return {"messages": [response]}


# Define a new graph

builder = StateGraph(State, input_schema=InputState, context_schema=Context)

# Define the two nodes we will cycle between
builder.add_node(call_model)
builder.add_node("tools", ToolNode(TOOLS))

# Set the entrypoint as `call_model`
# This means that this node is the first one called
builder.add_edge("__start__", "call_model")


def route_model_output(state: State) -> Literal["__end__", "tools"]:
    """Determine the next node based on the model's output.

    This function checks if the model's last message contains tool calls.

    Args:
        state (State): The current state of the conversation.

    Returns:
        str: The name of the next node to call ("__end__" or "tools").
    """
    last_message = state.messages[-1]
    if not isinstance(last_message, AIMessage):
        raise ValueError(
            f"Expected AIMessage in output edges, but got {type(last_message).__name__}"
        )
    # If there is no tool call, then we finish
    if not last_message.tool_calls:
        return "__end__"
    # Otherwise we execute the requested actions
    return "tools"


# Add a conditional edge to determine the next step after `call_model`
builder.add_conditional_edges(
    "call_model",
    # After call_model finishes running, the next node(s) are scheduled
    # based on the output from route_model_output
    route_model_output,
)

# Add a normal edge from `tools` to `call_model`
# This creates a cycle: after using tools, we always return to the model
builder.add_edge("tools", "call_model")

# Compile the builder into an executable graph
graph = builder.compile(name="ReAct Agent")


def _requests_information(text):
    if not isinstance(text, str):
        return False
    request = (r"(?:(?:could|can|would) you (?:please )?(?:provide|share|tell|confirm|give)|"
               r"please (?:provide|share|tell|confirm|give)|(?:i |i'll |i will )(?:need|require)|"
               r"may i (?:have|ask)|(?:until|before) you (?:provide|confirm)|what (?:is|are)|which)")
    field = r"email|(?:full|first|last) name|ZIP|postal|identity|order (?:number|id)|items?|payment|refund method|reason"
    return bool(re.search(request + r"[^.!?]{0,100}(?:" + field + r")", text, re.I))




def _text_json_object(text):
    if not isinstance(text, str):
        return {}
    candidate = text.strip()
    if candidate.startswith("```json\n") and candidate.endswith("```"):
        candidate = candidate[8:-3].strip()
    if not candidate.startswith("{"):
        return {}
    try:
        return json.loads(candidate)
    except ValueError:
        return {}


def _is_text_tool_action(text):
    """Recognize the observed malformed action envelope; never execute its contents."""
    value = _text_json_object(text)
    name = value.get("action")
    if name is None and isinstance(value.get("arguments"), dict):
        name = value.get("name")
    return isinstance(name, str) and any(tool["function"]["name"] == name for tool in RETAIL_TOOLS)


def _text_proposal_operation(text):
    """Classify a draft by shape without forwarding any of its argument values."""
    value = _text_json_object(text)
    operations = [
        (verb, tool) for wrapper, verb, tool in (
            ("cancellation_proposal", "cancel", "cancel_pending_order"),
            ("return_proposal", "return", "return_delivered_order_items"),
            ("exchange_proposal", "exchange", "exchange_delivered_order_items"),
            ("modification_proposal", "modify|change", "modify_pending_order_items"),
        ) if valid_arguments(tool, value.get(wrapper))
    ]
    return operations[0] if len(operations) == 1 else None


def _reported_missing_tool(text):
    if not isinstance(text, str) or not text.lstrip().startswith("{"):
        return None
    try:
        response = json.loads(text)
    except ValueError:
        return None
    if response.get("error") != "tool_name_not_found" or not isinstance(response.get("message"), str):
        return None
    match = re.fullmatch(r"The tool '([a-z_]+)' was not found in the available tools list\.?", response["message"])
    return match[1] if match else None


def _requests_cancelled_order_reinstatement(text):
    return bool(re.fullmatch(
        r"\s*(?:please )?(?:undo (?:an?|the|my) order I cancel(?:l)?ed|"
        r"(?:reinstate|restore|reactivate|reopen) (?:my|the|an?) cancel(?:l)?ed order(?: #W\d+)?|"
        r"undo the cancellation of (?:my|the) order(?: #W\d+)?)"
        r"(?: and (?:make sure it gets delivered|deliver it|ship it)(?: as soon as possible)?)?[.!]?\s*",
        text, re.I,
    ))


def _identity_is_grounded(args, messages):
    supplied = "\n".join(m.content for m in messages if isinstance(m, HumanMessage) and isinstance(m.content, str)).casefold()
    return all(re.search(r"(?<!\w)" + re.escape(value.casefold()) + r"(?!\w)", supplied) for value in args.values())


def make_retail_graph(environment, thread_id, model_factory, metrics, max_model_calls, config=None,
                      persist_messages=None, before_model=None, goal_state=None, persist_goal=None):
    """Build the retail loop around the template's model → tool → model pattern."""

    from retailflow.context import ContextBudgetExceeded, build_model_context
    from retailflow.preproposal import (address_copy_target, address_order_candidates, cross_product_cancel_target,
                                        false_cancellation_claim, inventory_order_request, item_cancel_fallbacks,
                                        item_change_targets, item_order_excluded, other_order_return, preserved_variant_conflicts,
                                        preferred_variant_matches, product_order_candidates, requested_variants,
                                        single_item_exchange, wrong_item_target)
    from retailflow.address_followups import (address_receipt_opening, advisory_opening, explicit_address_steps, matching_variants,
                                              processing_guarantee_fact, verified_address_reply)
    from retailflow.cancel_goals import GOAL_TOOL, GOAL_PROMPT, validate_goal, goal_progress
    from retailflow.cancel_goals import GOAL_REFERENCE_TOOL, GOAL_REFERENCE_PROMPT, goal_reference_input, resolve_goal_references
    from retailflow.receipts import confirmed_returns
    from retailflow.counterfactual import (PLAN_PROMPT, PLAN_TOOL, REVIEW_PROMPT, REVIEW_TOOL,
                                           STAGE_TOOL, STAGE_TOOL_NAME, TEAM_ACTIONS, active_plan, candidate_plans, live_evidence,
                                           needs_plan_comparison, parse_native_payload, simulate_plans, unread_exchange_product)

    config = config or {}
    team_enabled = config.get("counterfactual_team", False)
    metrics.setdefault("dialogue_repairs", 0)
    metrics.setdefault("receipt_reviews", 0)
    proposal_repair_active = False
    continuation_checked = False
    account_copy_retry_draft_id = None
    focused_step = None
    reusable_reads = IDENTITY_TOOLS | {"get_user_details", "get_order_details"}
    successful_reads = {}
    metrics.setdefault("reused_reads", 0)

    def persist(state, messages):
        if persist_messages:
            persist_messages(add_messages(state["messages"], messages))

    def active_request(messages):
        start = next((i for i in range(len(messages) - 1, -1, -1)
                      if messages[i].additional_kwargs.get("request_start")), 0)
        return messages[start:]

    def customer_text(messages):
        return "\n".join(message.content for message in messages
                         if isinstance(message, HumanMessage) and isinstance(message.content, str))

    async def review_counterfactual(state: RetailState, runtime: Runtime[Context]):
        calls = state["messages"][-1].tool_calls
        held = calls[0] if calls else None
        session = environment.load_session(thread_id)
        evidence = live_evidence(active_request(state["messages"]), session["user_id"])
        verified = {order["order_id"] for order in evidence["verified_orders"]}
        report = {"executor_draft": {key: held[key] for key in ("name", "args")} if held else None, "roles": []}
        metrics["counterfactual"] = report
        available_calls = min(max_model_calls, config.get("episode_calls_remaining", max_model_calls))

        async def role_call(role, prompt, payload, tool):
            messages = [SystemMessage(content=prompt), HumanMessage(content=json.dumps(payload, ensure_ascii=False))]
            input_tokens = (len(json.dumps(messages_to_dict(messages), ensure_ascii=False)) + len(json.dumps(tool))) // 4
            context_limit = int(runtime.context.num_ctx) - int(runtime.context.num_predict)
            budget = min(context_limit, int(config.get("context_budget_tokens", context_limit)))
            blocked = "context_budget" if input_tokens + 128 > budget else before_model() if before_model else None
            if blocked:
                report["budget_failure"] = blocked
                report["roles"].append({"role": role, "outcome": blocked})
                return None
            metrics["model_calls"] += 1
            metrics["team_model_calls"] = metrics.get("team_model_calls", 0) + 1
            start = time.perf_counter()
            try:
                response = await model_factory(runtime.context).bind_tools([tool]).ainvoke(messages, stream=False)
            finally:
                metrics["model_seconds"] += time.perf_counter() - start
            report["roles"].append({"role": role, "input": messages_to_dict(messages),
                                    "tool": tool["function"]["name"], "response": messages_to_dict([response])[0]})
            if usage := response.usage_metadata:
                for name in ("input_tokens", "output_tokens"):
                    metrics[name] = (metrics[name] or 0) + usage.get(name, 0)
                if usage.get("input_tokens", 0) > context_limit:
                    report["budget_failure"] = "actual_context_limit"
                    return None
            return parse_native_payload(response, tool)

        selected = None
        reason = "counterfactual_budget"
        if state["model_calls"] + 2 < available_calls:
            if product_id := unread_exchange_product(evidence):
                arguments = {"product_id": product_id}
                start = time.perf_counter()
                lookup = environment.dispatch_tool(thread_id, "get_product_details", arguments)
                metrics["tool_seconds"] += time.perf_counter() - start
                metrics["tool_calls"] += 1
                metrics["tool_attempts"].append({"name": "get_product_details", "args": arguments, "code": lookup["code"],
                                                 "message": lookup.get("message"), "attempt": 1, "origin": "application"})
                report["catalog_lookup"] = {"product_id": product_id, "code": lookup["code"]}
                if lookup["ok"]:
                    evidence["verified_catalog"].append({key: lookup["data"][key] for key in ("product_id", "name", "variants")})
            evidence["executor_draft"] = report["executor_draft"]
            submission = await role_call("planner", PLAN_PROMPT, evidence, PLAN_TOOL)
            plans, errors = candidate_plans(submission)
            if errors:
                report["validation_errors"] = errors
                spent = state["model_calls"] + metrics.get("team_model_calls", 0)
                if not report.get("budget_failure") and spent + 3 <= available_calls:
                    repaired = await role_call(
                        "planner_repair", PLAN_PROMPT + "\nRepair the rejected native arguments using the validation errors. "
                        "Preserve the submitted action sequence in every branch. Keep the customer's conditions and established facts. "
                        "A malformed branch has not been proven ineligible.",
                        {**evidence, "rejected_submission": submission, "validation_errors": errors}, PLAN_TOOL,
                    )
                    plans, errors = candidate_plans(repaired, previous=submission)
                    if errors:
                        report["repair_validation_errors"] = errors
            reason = "counterfactual_no_valid_plans"
            if plans:
                simulations = simulate_plans(session, verified, plans, evidence["verified_catalog"])
                report.update(plans=plans, simulations=simulations)
                review = {"customer_messages": evidence["customer_messages"], "confirmed_outcomes": evidence["confirmed_outcomes"],
                          "verified_orders": evidence["verified_orders"], "plans": plans, "simulations": simulations}
                verdict = await role_call("verifier", REVIEW_PROMPT, review, REVIEW_TOOL)
                decision = verdict.get("index") if verdict else None
                report["reviewer_index"] = decision
                reason = "counterfactual_no_approved_plan"
                if type(decision) is int and 0 <= decision < len(plans) and simulations[decision]["feasible"]:
                    report["selected_index"] = decision
                    selected = {"user_id": session["user_id"], "actions": plans[decision],
                                "rejections": [{"order_id": step["order_id"], "reason": step["reason"]}
                                               for simulation in simulations for step in simulation["steps"]
                                               if step["code"] == "POLICY_DENIED"]}
        reason = report.get("budget_failure", reason)
        metadata = {"counterfactual_plan": selected} if selected else {}
        explanation = "This draft did not stage a proposal. Use only the reviewed next step."
        if held:
            feedback = ToolMessage(name=held["name"], tool_call_id=held["id"], status="error", additional_kwargs=metadata,
                                   content=json.dumps({"ok": False, "code": "COUNTERFACTUAL_REVIEWED" if selected else reason,
                                                       "message": explanation}))
        else:
            feedback = SystemMessage(content=explanation, additional_kwargs=metadata)
        persist(state, [feedback])
        status = ("repairing" if selected else "budget_exceeded"
                  if report.get("budget_failure") or reason == "counterfactual_budget" else "failed")
        return {"messages": [feedback], "model_calls": state["model_calls"] + metrics.get("team_model_calls", 0),
                "status": status, "failure_reason": None if selected else reason}

    def request_text(messages):
        return advisory_opening([m.content for m in messages
                                 if isinstance(m, HumanMessage) and isinstance(m.content, str)])

    def reinstatement_request(messages):
        customer = [m.content for m in messages if isinstance(m, HumanMessage) and isinstance(m.content, str)]
        if not customer or not _requests_cancelled_order_reinstatement(customer[0]):
            return False
        if any(m.additional_kwargs.get("reinstatement_identity") for m in messages):
            bare_identity = (r"[\w.+-]+@[\w.-]+\.[A-Za-z]+|"
                             r"[A-Za-z][\w'-]*(?: [A-Za-z][\w'-]*)+, (?:ZIP )?\d{5}")
            customer = [customer[0], *(text for text in customer[1:]
                                      if not re.fullmatch(bare_identity, text.strip().rstrip("."), re.I))]
        return bool(advisory_opening(customer))

    def inventory_request(messages):
        return inventory_order_request([m.content for m in messages
                                        if isinstance(m, HumanMessage) and isinstance(m.content, str)])

    def exchange_scope(messages, session):
        if any(m.additional_kwargs.get("committed_tool") == "exchange_delivered_order_items" for m in messages):
            return None
        customer = []
        selection = None
        awaiting_source = False
        for message in messages:
            if message.additional_kwargs.get("exchange_source_question"):
                awaiting_source = True
            elif isinstance(message, HumanMessage) and isinstance(message.content, str):
                if awaiting_source:
                    selection, awaiting_source = message.content, False
                elif not re.fullmatch(r"(?:(?:please )?use )?(?:my|the) "
                                      r"(?:original payment method|gift card|credit card|visa|mastercard|paypal)\.?\s*",
                                      message.content.strip(), re.I):
                    customer.append(message.content)
        opening, _ = inventory_order_request(customer)
        return single_item_exchange(opening, session["business"], session["user_id"], selection)

    def read_scope(session):
        last_receipt = session.get("last_receipt") or {}
        return session["user_id"], last_receipt.get("result", {}).get("proposal_id")

    def address_copy_evidence(messages, opening, session):
        if not opening or not session.get("user_id"):
            return None
        for message in messages:
            if message.additional_kwargs.get("address_copy_user_id") == session["user_id"]:
                return message.additional_kwargs["address_copy"]
            if isinstance(message, ToolMessage) and message.name == "get_user_details":
                data = json.loads(message.content).get("data")
                if isinstance(data, dict) and data.get("user_id") == session["user_id"] and data.get("address_copy"):
                    return data["address_copy"]
        return address_copy_target(opening, session["business"], session["user_id"])

    async def retail_model(state: RetailState, runtime: Runtime[Context]):
        nonlocal proposal_repair_active, continuation_checked, account_copy_retry_draft_id, focused_step
        focused_step = None
        if state["model_calls"] >= max_model_calls:
            return {"status": "budget_exceeded", "failure_reason": "model_call_budget"}
        prompt = runtime.context.system_prompt.format(system_time=datetime.now(tz=UTC).isoformat())
        session = environment.load_session(thread_id)
        active_messages = active_request(state["messages"])
        reviewed_plan = active_plan(active_messages, session["user_id"]) if team_enabled else None
        reviewed_next = (reviewed_plan["remaining"] or [None])[0] if reviewed_plan else None
        opening = request_text(active_messages)
        reinstatement = reinstatement_request(active_messages)
        if reinstatement and session["user_id"]:
            args = {"summary": "Customer requested to reinstate a cancelled order."}
            start = time.perf_counter()
            result = environment.dispatch_tool(thread_id, "transfer_to_human_agents", args)
            metrics["tool_seconds"] += time.perf_counter() - start
            metrics["tool_calls"] += 1
            metrics["tool_attempts"].append({"name": "transfer_to_human_agents", "args": args, "code": result["code"],
                                             "attempt": 1, "origin": "application"})
            message = ToolMessage(content=json.dumps(result), name="transfer_to_human_agents",
                                  tool_call_id=f"application-handoff-{active_messages[0].id}",
                                  status="success" if result["ok"] else "error",
                                  additional_kwargs={"reinstatement_handoff": True})
            return {"messages": [message], "status": "handed_off" if result["ok"] else "failed",
                    "failure_reason": None if result["ok"] else result["code"]}
        if reinstatement and not any(m.additional_kwargs.get("reinstatement_identity") for m in active_messages):
            question = "A cancelled order cannot be reinstated. To record a local handoff, what is your full name and ZIP or email?"
            return {"messages": [AIMessage(content=question, additional_kwargs={"reinstatement_identity": True})],
                    "status": "needs_input", "request": {"fields": ["identity"], "question": question}}
        exchange = exchange_scope(active_messages, session) if reviewed_plan is None else None
        if exchange and len(exchange["items"]) > 1:
            choices = [f"{row['order_id']} ({', '.join(f'{key}: {value}' for key, value in row['options'].items())})"
                       for row in exchange["items"]]
            question = "Which item would you like to exchange? " + "; ".join(choices)
            return {"messages": [AIMessage(content=question, additional_kwargs={"exchange_source_question": True})],
                    "status": "needs_input", "request": {"fields": ["exchange_items"], "question": question}}
        if exchange:
            prompt += ("\nVerified original item for the single exchange: " + json.dumps(exchange, ensure_ascii=False)
                       + ". Read its order and product if needed. Use available_replacements when present. "
                         "If that list is empty, a matching adjacent size has not been verified. Keep the separate confirmation.")
        planning = not reinstatement and goal_state is not None and goal_state.get("needs_refresh", True)
        progress = None
        if goal_state is not None and not planning and not reinstatement:
            inventory = None
            for message in state["messages"]:
                if isinstance(message, ToolMessage) and message.name == "get_user_details":
                    value = json.loads(message.content)
                    if value.get("ok") and value["data"]["user_id"] == session.get("user_id"):
                        inventory = value["data"]["orders"]
            with environment.storage.transaction() as db:
                receipts = db.execute("SELECT args_json, result_json FROM receipts WHERE thread = ? AND name = ?",
                                      (thread_id, "cancel_pending_order")).fetchall()
            committed = {json.loads(row["args_json"])["order_id"] for row in receipts if json.loads(row["result_json"]).get("ok")}
            progress = goal_progress(goal_state, session.get("user_id"), session["business"], inventory, committed)
            persist_goal()
            prompt += "\nCancellation goal progress (not write authorization): " + json.dumps(progress)
        address_request = any(
            isinstance(message, HumanMessage) and isinstance(message.content, str)
            and re.search(r"\b(?:address|suite|ship(?:ping)?)\b", message.content, re.I)
            and re.search(r"\b(?:cancel|return|exchange|all|every)\b|\balso\s+(?:modify|change|update|switch)\b", message.content, re.I)
            for message in active_messages
        )
        outcomes = [message for message in active_messages
                    if message.additional_kwargs.get("application_result")]
        if reinstatement:
            next_step = ("Use a native identity lookup with the customer-supplied email or name and ZIP. "
                         "Ask only for identity if necessary; the application records the local handoff after verification.")
            prompt += "\n" + next_step
        cancel_steps, remaining_question = (item_cancel_fallbacks(opening, session["business"], session["user_id"])
                                            if goal_state is None and reviewed_plan is None else ([], ""))
        cross_product = None if goal_state is not None or cancel_steps or reviewed_plan is not None else cross_product_cancel_target(
            opening, session["business"], session["user_id"])
        if cross_product:
            cancel_steps = [{"order_id": cross_product, "reason": None,
                             "explanation": "A change to a different product was unavailable. "
                                            "The order was ineligible for return before cancellation."}]
        cancelled = {json.loads(message.content.removeprefix("Application outcome: ")).get("order_id")
                     for message in outcomes
                     if message.additional_kwargs.get("committed_tool") == "cancel_pending_order"}
        next_cancel = next((step for step in cancel_steps if step["order_id"] not in cancelled
                            and session["business"]["orders"][step["order_id"]]["status"] == "pending"), None)
        cancel_fallback = next_cancel["order_id"] if next_cancel else None
        if cancel_fallback:
            if cross_product:
                reads = [json.loads(message.content)["data"] for message in active_messages
                         if isinstance(message, ToolMessage) and message.name == "get_order_details"
                         and message.status == "success"]
            else:
                args = {"order_id": cancel_fallback}
                start = time.perf_counter()
                max_attempts = 2 if int(config.get("max_retry_per_call", 1)) > 0 else 1
                for attempt in range(1, max_attempts + 1):
                    result = environment.dispatch_tool(thread_id, "get_order_details", args)
                    metrics["tool_attempts"].append({"name": "get_order_details", "args": args,
                                                     "code": result["code"], "message": result.get("message"),
                                                     "attempt": attempt, "origin": "application"})
                    if result["code"] != "TEMPORARY_FAILURE":
                        break
                metrics["tool_seconds"] += time.perf_counter() - start
                metrics["tool_calls"] += attempt
                metrics["retries"] += attempt - 1
                if not result["ok"]:
                    return {"status": "failed", "failure_reason": result["code"]}
                reads = [result["data"]]
            if any(order["order_id"] == cancel_fallback and order["user_id"] == session["user_id"]
                   and order["status"] == "pending" for order in reads):
                marker = {"cancel_fallback_order": cancel_fallback, "cancel_fallback_user": session["user_id"]}
                reason = next_cancel["reason"]
                if not reason and any(all(message.additional_kwargs.get(key) == value for key, value in marker.items())
                       for message in active_messages):
                    latest_user = next(message.content for message in reversed(active_messages)
                                       if isinstance(message, HumanMessage))
                    if isinstance(latest_user, str):
                        value = latest_user.strip().lower().rstrip(".")
                        reason = {
                            "no longer needed": "no longer needed", "i no longer need it": "no longer needed",
                            "i no longer need the order": "no longer needed", "ordered by mistake": "ordered by mistake",
                            "i ordered it by mistake": "ordered by mistake",
                            "i ordered the order by mistake": "ordered by mistake",
                        }.get(value)
                if not reason:
                    question = (f"Order {cancel_fallback} is pending. {next_cancel['explanation']} "
                                "For the cancellation you requested as a "
                                "fallback, what is the reason: ordered by mistake or no longer needed?")
                    clarification = AIMessage(content=question, additional_kwargs=marker)
                    return {"messages": [clarification], "status": "needs_input",
                            "request": {"fields": ["cancel_reason"], "question": question}}
                args = {"order_id": cancel_fallback, "reason": reason}
                start = time.perf_counter()
                staged = environment.stage_cancellation(thread_id, args)
                metrics["tool_seconds"] += time.perf_counter() - start
                metrics["tool_calls"] += 1
                metrics["tool_attempts"].append({"name": "cancel_pending_order", "args": args,
                                                 "code": staged["code"], "message": staged.get("message"),
                                                 "attempt": 1, "origin": "application"})
                if staged["code"] == "CONFIRMATION_REQUIRED":
                    proposal = staged["proposal"]
                    proposal_notice = SystemMessage(
                        content=f"Application staged cancellation proposal {proposal['proposal_id']}. Separate confirmation is required.",
                        additional_kwargs={"application_proposal": True, **({
                            "cancel_fallback_proposal_id": proposal["proposal_id"],
                            "cancel_fallback_explanation": next_cancel["explanation"],
                        } if len(cancel_steps) == 1 and not remaining_question else {})},
                    )
                    return {"messages": [proposal_notice], "status": "needs_confirmation", "request": proposal}
                return {"status": "failed", "failure_reason": staged["code"]}
            if not cross_product:
                return {"status": "failed", "failure_reason": "cancellation_target_not_verified"}
            prompt += ("\nThe customer explicitly requested an item change, then a return, then cancellation. "
                       f"Read the unique matching order {cancel_fallback} using get_order_details to verify eligibility.")
        if remaining_question and len(cancelled) == len(cancel_steps):
            prompt += (f"\nThe recorded cancellations are complete. Use verified reads to answer this remaining "
                       f"customer question: {remaining_question} Summarize the confirmed cancellations accurately.")
        copy = address_copy_evidence(active_messages, opening, session)
        address_request = address_request or copy is not None
        remaining_copy_step = None
        if copy:
            destination = session["business"]["orders"][copy["destination_order_id"]]
            account = session["business"]["users"][session["user_id"]]
            prompt += ("\nVerified address copy roles: " + json.dumps(copy, ensure_ascii=False)
                       + ". The source order is read-only for the copy. For the shipping proposal, use destination_order_id "
                         "as order_id and copy every address field including country. An explicitly requested account default "
                         "change requires a separate proposal with user_id. Continue other requested items after confirmation."
                       + f" Shipping address already matches: {destination['address'] == copy['address']}. "
                         f"Account address already matches: {account['address'] == copy['address']}.")
            retry_focus = state["model_calls"] == 1 and (
                state["messages"][-1].additional_kwargs.get("focused_write_mismatch")
                or state["messages"][-1].additional_kwargs.get("protocol_feedback") == "focused_prose")
            if config.get("confirmed_this_turn") and outcomes:
                if (destination["address"] != copy["address"] and destination["status"] in
                        {"pending", "pending (item modified)"}):
                    remaining_copy_step = {"tool": "modify_pending_order_address",
                                           "order_id": copy["destination_order_id"], **copy["address"]}
                elif copy["update_default"] and account["address"] != copy["address"]:
                    remaining_copy_step = {"tool": "modify_user_address", "user_id": session["user_id"],
                                           **copy["address"]}
                if remaining_copy_step and (state["model_calls"] == 0 or retry_focus
                                            or state["messages"][-1].additional_kwargs.get("protocol_feedback") == "focused_prose"):
                    focused_step = remaining_copy_step
                    prompt += ("\nThe confirmed action is complete. Propose this remaining address change separately: "
                               + json.dumps(focused_step, ensure_ascii=False))
        steps = explicit_address_steps(opening) if address_request else []
        if steps:
            committed = set()
            for message in outcomes:
                receipt = message.content.removeprefix("Application outcome: ")
                if message.additional_kwargs.get("committed_tool") and receipt != message.content:
                    order_id = json.loads(receipt).get("order_id")
                    committed.add((message.additional_kwargs["committed_tool"], order_id))
            checklist = [{**step, "committed": (step["tool"], step["order_id"]) in committed} for step in steps]
            next_step = next((step for step in checklist if not step["committed"]), None)
            if (next_step and session.get("user_id") and any(step["committed"] for step in checklist)
                    and len(checklist) > 1 and goal_state is None):
                target = session["business"]["orders"].get(next_step["order_id"], {})
                eligible_statuses = {"pending", "pending (item modified)"} if next_step["tool"] == "modify_pending_order_address" else {"pending"}
                if target.get("user_id") == session["user_id"] and target.get("status") in eligible_statuses:
                    retry_focus = (state["model_calls"] == 1 and
                                   (state["messages"][-1].additional_kwargs.get("focused_write_mismatch")
                                    or state["messages"][-1].additional_kwargs.get("protocol_feedback") == "focused_prose"))
                    if focused_step is None and config.get("confirmed_this_turn") and (state["model_calls"] == 0 or retry_focus):
                        focused_step = next_step
                    prompt += ("\nNext explicit step: " + json.dumps(next_step, ensure_ascii=False)
                               + ". Check business prerequisites and use a read tool or ask_user if needed. "
                                 "If eligible, make a native proposal for separate user confirmation.")
            prompt += ("\nExplicit request checklist (planning only; later user changes override it): "
                       + json.dumps(checklist, ensure_ascii=False)
                       + ". Continue any pending step through verified reads and a native proposal. "
                         "For pending item changes, read the old item in its order, then look up that item's product_id. "
                         "Use only available catalog variant IDs. Any catalog option hits are partial evidence: verify "
                         "all requested preferences before selecting. Never invent an ID or repeat committed steps.")
        item_targets = item_change_targets(opening, session["business"], session["user_id"])
        dependent_choice = re.search(r"\b(?:if (?:you can )?only (?:do )?one|whichever|"
                                     r"(?:choose|pick) the (?:one|option) that (?:saves|costs))\b", opening, re.I)
        if focused_step is None and config.get("confirmed_this_turn") and session.get("user_id"):
            returns = confirmed_returns(active_messages, session["user_id"])
            if returns:
                focused_step = other_order_return(opening.strip(), session["business"],
                                                  session["user_id"], returns[0]["order_id"])
        continue_return = bool(focused_step and focused_step["tool"] == "return_delivered_order_items")
        if continue_return:
            focused_step["order_lookup_required"] = (session["target_order_id"] != focused_step["order_id"] or not any(
                isinstance(message, ToolMessage) and message.name == "get_order_details" and message.status == "success"
                and (read := json.loads(message.content)["data"])["order_id"] == focused_step["order_id"]
                and read["user_id"] == session["user_id"] and read["status"] == "delivered"
                for message in active_messages))
            prompt += ("\nA return for one order is confirmed. The customer separately requested a return in another order. "
                       "It needs its own native proposal and confirmation. Never repeat the confirmed return. "
                       "Use the customer's refund preference and verify eligible payment methods. Next step: "
                       + json.dumps(focused_step, ensure_ascii=False))
            if focused_step["order_lookup_required"]:
                prompt += " First call get_order_details for " + focused_step["order_id"] + "."
        continue_item_change = False
        if (focused_step is None and config.get("confirmed_this_turn") and len(item_targets) == 1 and outcomes
                and not dependent_choice and outcomes[-1].additional_kwargs.get("committed_tool") == "return_delivered_order_items"
                and re.search(r"(?:^|[.!?]\s+)(?:please )?(?:modify|change|switch) "
                              r"[^.!?]+ in (?:another|the other) order to [^.!?]+"
                              r"(?:\.\s+If the exact version is unavailable, list all available "
                              r"[\w -]+ options(?:; I prefer [\w -]+)?)?\.?\s*$", opening, re.I)):
            target = item_targets[0]
            returned = json.loads(outcomes[-1].content.removeprefix("Application outcome: "))
            if (target["order_id"] != returned["order_id"] and returned["user_id"] == session["user_id"]
                    and not re.search(r"\b(?:if|unless|until|before|after|provided|only when)\b",
                                      target["requested_variant"], re.I)):
                continue_item_change = True
                focused_step = {"tool": "modify_pending_order_items", "order_id": target["order_id"],
                                "item_id": target["item_id"], "product_id": target["product_id"],
                                "requested_variant": target["requested_variant"], "catalog_lookup_required": True}
                catalog_id = target["product_id"]
                for message in reversed(active_messages):
                    if not isinstance(message, ToolMessage) or message.name != "get_product_details" or message.status != "success":
                        continue
                    catalog = json.loads(message.content)["data"]
                    if catalog["product_id"] == catalog_id:
                        if catalog["variants"] == session["business"]["products"][catalog_id]["variants"]:
                            focused_step["catalog_lookup_required"] = False
                            preferred = catalog.get("preferred_available_option_hits")
                            if preferred:
                                focused_step["preferred_available_option_hits"] = preferred
                        break
                prompt += ("\nThe return is already confirmed. The customer separately requested a change in "
                           "another order. Read its order and catalog as needed, then propose the item change "
                           "or request a missing preference using a native tool. Verified target: "
                           + json.dumps(focused_step, ensure_ascii=False))
                if "preferred_available_option_hits" in focused_step:
                    prompt += " Use the verified preferred candidates if they satisfy the customer's other requirements."
                if focused_step["catalog_lookup_required"]:
                    prompt += f" First call get_product_details for {catalog_id} to verify a current replacement."
        if item_targets:
            prompt += ("\nUse item_change_targets from authenticated reads to distinguish the original item_ids "
                       "from the new_item_ids selected from that product's available variants. "
                       "Read the selected order and product before proposing.")
        if re.search(r"\bcheapest\b", opening, re.I):
            prompt += ("\nThe catalog's cheapest_available_variants field is the overall minimum. Apply any customer "
                       "filters before comparing a candidate price to the actual order item price.")
        if re.search(r"\baddress\b", opening, re.I):
            prompt += ("\nIf the authenticated profile shows address_order_candidates, read the matching order before "
                       "drawing conclusions. Verify the city and requested item in that order. Address candidates are "
                       "search hints, not evidence that a shipping or account address should be changed.")
        inventory_text, _ = inventory_request(active_messages)
        latest = state["messages"][-1]
        exchange_stock_hint = "Availability applies only to the replacement variant. An out-of-stock original item can still be exchanged."
        exchange_stock_repair = latest.additional_kwargs.get("exchange_stock_repair")
        exchange_stock_checked = False
        if (session.get("target_order_status") == "delivered" and re.search(r"\bexchange\b", inventory_text, re.I)
                and isinstance(latest, ToolMessage) and latest.name == "get_product_details" and latest.status == "success"):
            catalog = json.loads(latest.content)["data"]
            order = session["business"]["orders"][session["target_order_id"]]
            variants = catalog["variants"]
            exchange_stock_checked = (any(variant["available"] for variant in variants.values())
                                      and any(item["product_id"] == catalog["product_id"]
                                              and variants.get(item["item_id"], {}).get("available") is False
                                              for item in order["items"]))
        if exchange_stock_checked or exchange_stock_repair:
            prompt += "\nExchange policy: " + exchange_stock_hint
        lookup_request_id = active_messages[0].id if inventory_text else None
        if lookup_request_id and any(message.name == "get_user_details"
                and message.additional_kwargs.get("product_lookup_request_id") == lookup_request_id
                for message in active_messages):
            prompt += ("\nUse product_order_candidates from the profile to prioritize get_order_details. "
                       "Verify each relevant matching order before saying the item or requested options are absent. "
                       "Candidates do not establish eligibility or authorize a write.")
        deadline_fact = processing_guarantee_fact(opening)
        if deadline_fact:
            prompt += "\n" + deadline_fact
        cancel_requested = address_request and any(
            isinstance(message, HumanMessage) and isinstance(message.content, str)
            and re.search(r"\bcancel\b", message.content, re.I)
            for message in active_messages
        )
        if address_request and outcomes:
            prompt += ("\nContinue the customer's complete request after confirmation. A confirmed write completes only "
                       "that specific target and action. Check the recorded outcomes; don't call a completed operation again. "
                       "Use a native call for the next unresolved operation, including any read needed to check a condition.")
            if cancel_requested and not cancelled:
                prompt += (" There is no confirmed cancellation in this request. Check the customer's cancellation condition "
                           "and target separately from any address update. If eligible, call cancel_pending_order to propose; "
                           "otherwise explain why it remains unresolved. Never claim it was cancelled.")
        context_messages = state["messages"]
        focused_prose = focused_step and context_messages[-1].additional_kwargs.get("protocol_feedback") == "focused_prose"
        if focused_prose:
            context_messages = [*context_messages[:-2], context_messages[-1]]
        examples = [] if focused_prose else native_dialogue_examples()
        example_tokens = len(json.dumps(messages_to_dict(examples))) // 4
        available = (int(runtime.context.num_ctx) - int(runtime.context.num_predict) -
                     len(json.dumps(RETAIL_TOOLS)) // 4 - len(prompt) // 4 - example_tokens - 128)
        budget = min(int(config.get("context_budget_tokens", available)), available)
        metrics["context_budget_tokens"] = budget
        try:
            visible = build_model_context({**session, "messages": context_messages},
                                          {"context_budget_tokens": budget, "structured_context": config.get("structured_context", True),
                                           "product_lookup_request_id": lookup_request_id,
                                           "required_outcome_ids": {message.id for message in outcomes}
                                           if address_request or remaining_question or continue_item_change or continue_return else set()})
        except ContextBudgetExceeded:
            return {"status": "budget_exceeded", "failure_reason": "context_budget"}
        repair = (isinstance(latest, SystemMessage) and latest.additional_kwargs.get("protocol_feedback"))
        missing_identity = (isinstance(latest, ToolMessage) and
                            json.loads(latest.content).get("code") == "MISSING_USER_INFORMATION")
        information_repair = repair and latest.additional_kwargs["protocol_feedback"] == "information"
        offered = retail_tools_for_session(session) if config.get("state_tool_filter", False) else RETAIL_TOOLS
        if reinstatement:
            handoff_tools = IDENTITY_TOOLS | {"ask_user"}
            offered = [tool for tool in offered if tool["function"]["name"] in handoff_tools]
        if cancel_steps:
            offered = [tool for tool in offered if tool["function"]["name"] not in WRITE_TOOLS]
        if focused_step:
            offered = [tool for tool in offered if tool["function"]["name"] not in WRITE_TOOLS
                       or (not focused_step.get("catalog_lookup_required")
                           and not focused_step.get("order_lookup_required")
                           and tool["function"]["name"] == focused_step["tool"])]
        if focused_prose:
            scope_tools = {focused_step["tool"], "get_user_details", "get_order_details", "get_product_details", "ask_user"}
            offered = [tool for tool in offered if tool["function"]["name"] in scope_tools]
        if information_repair or missing_identity:
            offered = [RETAIL_TOOLS[-1]]
        if repair == "read_pending_orders":
            offered = [tool for tool in offered if tool["function"]["name"] == "get_user_details"]
        if planning:
            offered = [GOAL_REFERENCE_TOOL if config.get("cancel_goal_references", False) else GOAL_TOOL]
        if reviewed_plan is not None:
            write_name = reviewed_next["name"] if reviewed_next else None
            offered = [tool for tool in offered if tool["function"]["name"] not in WRITE_TOOLS
                       or tool["function"]["name"] == write_name]
        model = model_factory(runtime.context).bind_tools(offered)
        isolated_repair = config.get("isolated_information_repair", False)
        if information_repair and (session.get("user_id") or isolated_repair):
            # Retry only the failed information request. Replaying it as the latest
            # assistant answer encourages the small model to repeat prose.
            question = state["messages"][-2].content
            prompt = ("Make one native ask_user tool call requesting the customer information in the quoted message. "
                      "Use the matching allowed field categories. Do not answer the message, do not invent facts, "
                      "and do not output plain text.")
            visible = [HumanMessage(content=json.dumps({"customer_information_request": question}),
                                    additional_kwargs={"protocol_retry_input": True})]
            if isolated_repair:
                examples = []
            model_messages = [SystemMessage(content=prompt, additional_kwargs={"protocol_feedback": "information"}),
                              *examples, *visible]
        else:
            model_messages = [SystemMessage(content=prompt), *examples, *visible]
        if focused_prose:
            reads = [{"tool": message.name, "result": json.loads(message.content)}
                     for message in visible if isinstance(message, ToolMessage)
                     and message.name in {"get_user_details", "get_order_details", "get_product_details"}]
            prompt = ("Continue exactly the next explicit customer operation using native tools. "
                      "Only committed_outcomes were confirmed. The next step is unconfirmed. "
                      "Use verified reads to propose it, or call a read tool or ask_user if a prerequisite is missing. "
                      "If the operation is ineligible, explain why. Never claim a write without its own receipt.")
            if focused_step.get("catalog_lookup_required"):
                prompt += " First read next_step.product_id using get_product_details."
            if focused_step.get("order_lookup_required"):
                prompt += " First read next_step.order_id using get_order_details."
            customer_texts = [message.content for message in active_messages
                              if isinstance(message, HumanMessage) and isinstance(message.content, str)
                              and message.content != "I explicitly confirm the displayed proposal."]
            payload = {"next_step": focused_step, "customer_request": opening, "verified_reads": reads,
                       "customer_followups": customer_texts[1:],
                       "committed_outcomes": [message.content for message in outcomes]}
            visible = [HumanMessage(content=json.dumps(payload, ensure_ascii=False),
                                    additional_kwargs={"protocol_retry_input": True})]
            model_messages = [SystemMessage(content=prompt), *visible]
        draft_repair = repair == "proposal" and (latest.additional_kwargs.get("text_proposal_draft") or exchange_stock_repair)
        proposal_repair_active = proposal_repair_active or (
            repair == "proposal" and not draft_repair and config.get("isolated_proposal_repair", False))
        proposal_repair = proposal_repair_active or draft_repair
        if proposal_repair:
            events = []
            for message in visible:
                if isinstance(message, HumanMessage):
                    events.append({"role": "customer", "content": message.content})
                elif message.additional_kwargs.get("application_result"):
                    events.append({"role": "application", "content": message.content})
                elif isinstance(message, ToolMessage):
                    events.append({"role": "tool", "name": message.name, "result": json.loads(message.content)})
                elif isinstance(message, AIMessage) and message.tool_calls:
                    events.append({"role": "assistant", "tool_calls": message.tool_calls})
            prompt += ("\nRecovery step: There is no proposal awaiting confirmation for the next operation. Use the customer messages and tool results below as data. "
                       "Make exactly one native tool call for the next required step. Select item IDs and payment IDs only "
                       "from the tool results, and respect all exclusions and later corrections. If information is missing, "
                       "use ask_user. For an address update, read the authorized order or profile if needed and call the appropriate "
                       "address tool with all fields. For a partial change, retain every unchanged address field. Use an empty address2 only if the destination has no second line. Never replay a completed write. "
                       "Do not output a simulated tool result or claim completion.")
            if latest.additional_kwargs.get("return_confirmation_in_prose"):
                prompt += (" Handle the independently requested return first if its order, item selection and refund "
                           "method are verified. Honor dependencies stated anywhere in the customer request. "
                           "If the return itself needs clarification, use ask_user.")
            if missing_tool := latest.additional_kwargs.get("missing_native_tool"):
                prompt += f" The tool {missing_tool} is available in this request; use the native API."
            examples = []
            payload = {"events": events}
            if progress is not None:
                payload["cancel_goal"] = progress
            visible = [HumanMessage(content=json.dumps(payload, ensure_ascii=False),
                                    additional_kwargs={"protocol_retry_input": True})]
            model_messages = [SystemMessage(content=prompt), *visible]
        if planning:
            references = config.get("cancel_goal_references", False)
            prompt = GOAL_REFERENCE_PROMPT if references else GOAL_PROMPT
            examples = []
            customer_messages = [m.content for m in state["messages"] if isinstance(m, HumanMessage)]
            payload = goal_reference_input(customer_messages) if references else {"customer_messages": customer_messages}
            visible = [HumanMessage(content=json.dumps(payload, ensure_ascii=False))]
            model_messages = [SystemMessage(content=prompt), *visible]
        if repair == "receipt_review":
            prompt = ("Correct the draft using the verified receipt. Preserve and answer the customer's additional questions "
                      "using the supplied history and facts. Do not invent dates, facts or actions. "
                      "A return request is not a settled refund; no arrival date is established. "
                      "No further items in the same order can be returned, including unselected items. "
                      "Output only the corrected customer-facing answer. If information is unavailable, say so.")
            visible = [HumanMessage(content=json.dumps({"draft": state["messages"][-2].content,
                "history": messages_to_dict([m for m in visible if not isinstance(m, SystemMessage)]),
                "receipt": next(m.content for m in reversed(state["messages"]) if m.additional_kwargs.get("application_result"))}, ensure_ascii=False))]
            model_messages = [SystemMessage(content=prompt), *visible]
            offered = []
            model = model_factory(runtime.context).bind_tools(offered)
        if reviewed_next:
            focused_step = None
            prompt = ("The next retail action was reviewed. Call stage_reviewed_action with no arguments exactly once. "
                      "The application will display the action for user confirmation. Do not output text.")
            examples = []
            visible = [HumanMessage(content=json.dumps({"operation": reviewed_next["name"],
                                                        "order_id": reviewed_next["args"]["order_id"]}))]
            model_messages = [SystemMessage(content=prompt), *visible]
            offered = [STAGE_TOOL]
            model = model_factory(runtime.context).bind_tools(offered)
            available = (int(runtime.context.num_ctx) - int(runtime.context.num_predict) - len(prompt) // 4
                         - len(json.dumps(offered)) // 4 - 128)
            budget = min(available, int(config.get("context_budget_tokens", available)))
        if len(json.dumps(messages_to_dict(visible), ensure_ascii=False)) // 4 + 1 > budget:
            return {"status": "budget_exceeded", "failure_reason": "context_budget"}
        if before_model:
            reason = before_model()
            if reason:
                return {"status": "budget_exceeded", "failure_reason": reason}
        metrics["context_trimmed_messages"] = len(state["messages"]) - len(visible) + int(config.get("structured_context", True))
        metrics["context_estimated_tokens"] = (len(prompt) + len(json.dumps(offered if reviewed_next else RETAIL_TOOLS)) +
                                                len(json.dumps(messages_to_dict([*examples, *visible]), ensure_ascii=False))) // 4
        kept_ids = {message.id for message in visible if message.id}
        input_record = {"budget_tokens": budget, "estimate_method": "serialized_characters_divided_by_4",
                        "estimated_total_input_tokens": metrics["context_estimated_tokens"],
                        "actual_input_tokens": None,
                        "messages": messages_to_dict(model_messages),
                        "tool_names": [tool["function"]["name"] for tool in offered],
                        "dropped_messages": [{"index": index, "type": message.type, "id": message.id}
                                             for index, message in enumerate(state["messages"]) if message.id not in kept_ids]}
        metrics["context_inputs"].append(input_record)
        start = time.perf_counter()
        metrics["model_calls"] += 1
        try:
            response = await model.ainvoke(model_messages, stream=False)
        finally:
            metrics["model_seconds"] += time.perf_counter() - start
        text_action = not response.tool_calls and _is_text_tool_action(response.content)
        text_proposal = _text_proposal_operation(response.content) if not response.tool_calls and not text_action else None
        if text_proposal:
            response.additional_kwargs["unverified_proposal_draft"] = True
        persist(state, [response])
        usage = response.usage_metadata
        if usage:
            input_record["actual_input_tokens"] = usage.get("input_tokens")
            metrics["input_tokens"] = (metrics["input_tokens"] or 0) + usage.get("input_tokens", 0)
            metrics["output_tokens"] = (metrics["output_tokens"] or 0) + usage.get("output_tokens", 0)
            if usage.get("input_tokens", 0) > int(runtime.context.num_ctx) - int(runtime.context.num_predict):
                return {"messages": [response], "model_calls": state["model_calls"] + 1,
                        "status": "budget_exceeded", "failure_reason": "actual_context_limit"}
        if response.response_metadata.get("done_reason") == "length":
            return {"messages": [response], "model_calls": state["model_calls"] + 1,
                    "status": "failed", "failure_reason": "output_truncated"}
        if response.invalid_tool_calls:
            return {"messages": [response], "model_calls": state["model_calls"] + 1,
                    "status": "failed", "failure_reason": "invalid_tool_call"}
        if planning and (len(response.tool_calls) != 1 or response.tool_calls[0]["name"] != "update_cancel_goal"):
            return {"messages": [response], "model_calls": state["model_calls"] + 1,
                    "status": "failed", "failure_reason": "cancel_goal_not_registered"}
        if repair == "receipt_review":
            if (response.tool_calls or not isinstance(response.content, str) or not response.content.strip()
                    or text_action or text_proposal):
                return {"messages": [response], "model_calls": state["model_calls"] + 1,
                        "status": "failed", "failure_reason": "receipt_review_invalid_response"}
            return {"messages": [response], "model_calls": state["model_calls"] + 1, "status": "answered"}
        if not response.tool_calls:
            review_budget = min(max_model_calls, config.get("episode_calls_remaining", max_model_calls))
            if reviewed_next:
                if not metrics.get("reviewed_execution_retries") and state["model_calls"] + 1 < review_budget:
                    metrics["reviewed_execution_retries"] = 1
                    return {"messages": [response], "model_calls": state["model_calls"] + 1, "status": "repairing"}
                return {"messages": [response], "model_calls": state["model_calls"] + 1,
                        "status": "failed", "failure_reason": "counterfactual_step_unstaged"}
            if text_proposal:
                verb, tool = text_proposal
                request_pattern = r"(?:^|[.!?;]\s+)(?:in (?:order )?#W\d+,\s+)?(?:please\s+)?(?:" + verb + r")\b"
                if (proposal_repair or metrics["dialogue_repairs"] >= 1 or state["model_calls"] + 1 >= review_budget
                        or not session.get("user_id") or tool not in input_record["tool_names"]
                        or not re.search(request_pattern, inventory_text, re.I)):
                    return {"messages": [response], "model_calls": state["model_calls"] + 1,
                            "status": "failed", "failure_reason": "proposal_not_created"}
                metrics["dialogue_repairs"] += 1
                feedback = SystemMessage(
                    content="The text draft did not stage a proposal. Rebuild the next step using the customer request, "
                            "verified results and a native tool call.",
                    additional_kwargs={"protocol_feedback": "proposal", "text_proposal_draft": True},
                )
                persist(state, [response, feedback])
                return {"messages": [response, feedback], "model_calls": state["model_calls"] + 1, "status": "repairing"}
            if (reinstatement and not continuation_checked and state["model_calls"] + 1 < review_budget
                    and not _requests_information(response.content) and not text_action):
                continuation_checked = True
                feedback = SystemMessage(content=next_step + " Use a native tool, not a normal answer.",
                                         additional_kwargs={"protocol_feedback": "reinstatement_handoff"})
                persist(state, [response, feedback])
                return {"messages": [response, feedback], "model_calls": state["model_calls"] + 1, "status": "repairing"}
            copy_read = bool(remaining_copy_step and isinstance(latest, ToolMessage)
                             and latest.name in {"get_order_details", "get_user_details"}
                             and latest.status == "success")
            if copy_read and latest.name == "get_order_details":
                read_order = json.loads(latest.content)["data"]["order_id"]
                copy_read = read_order in {copy["source_order_id"], copy["destination_order_id"]}
            if ((copy_read or continue_item_change or continue_return or (focused_step and state["model_calls"] == 0))
                    and not continuation_checked and state["model_calls"] + 1 < review_budget
                    and not _requests_information(response.content) and not _is_text_tool_action(response.content)):
                continuation_checked = True
                metrics["focused_prose_repairs"] = 1
                if remaining_copy_step and remaining_copy_step["tool"] == "modify_user_address":
                    account_copy_retry_draft_id = response.id
                feedback = SystemMessage(
                    content="The preceding draft did not use a native tool. Work only on the next explicit step. "
                            "Use a native call to read, request missing details, or propose the eligible write. "
                            "If the step is genuinely ineligible, explain the reason using verified facts.",
                    additional_kwargs={"protocol_feedback": "focused_prose"},
                )
                persist(state, [response, feedback])
                return {"messages": [response, feedback], "model_calls": state["model_calls"] + 1, "status": "repairing"}
            if (exchange_stock_checked and "exchange_delivered_order_items" in input_record["tool_names"]
                    and state["model_calls"] + 1 < review_budget and not metrics["dialogue_repairs"]
                    and isinstance(response.content, str)
                    and re.search(r"\b(?:original|old) (?:item|variant) is (?:currently )?"
                                  r"\b(?:out of stock|unavailable|not available)(?:\s*\([^)]*\))?[,;]?\s+"
                                  r"(?:so|therefore) (?:it |I |we )?(?:cannot|can't) (?:be exchanged|proceed|process|exchange)\b",
                                  response.content, re.I)):
                metrics["dialogue_repairs"] += 1
                feedback = SystemMessage(content=exchange_stock_hint, additional_kwargs={
                    "protocol_feedback": "proposal", "exchange_stock_repair": True,
                })
                persist(state, [response, feedback])
                return {"messages": [response, feedback], "model_calls": state["model_calls"] + 1, "status": "repairing"}
            if (progress is not None and not progress["complete"]
                    and not _requests_information(response.content)):
                if metrics["dialogue_repairs"] >= 1:
                    return {"messages": [response], "model_calls": state["model_calls"] + 1,
                            "status": "failed", "failure_reason": "cancel_goal_incomplete"}
                metrics["dialogue_repairs"] += 1
                feedback = SystemMessage(content="Cancellation goal remains incomplete. Use a native tool for the next step; each proposal needs confirmation.",
                                         additional_kwargs={"protocol_feedback": "proposal"})
                persist(state, [response, feedback])
                return {"messages": [response, feedback], "model_calls": state["model_calls"] + 1, "status": "repairing"}
            if text_action:
                return {"messages": [response], "model_calls": state["model_calls"] + 1,
                        "status": "failed", "failure_reason": "non_native_tool_action"}
            if proposal_repair:
                return {"messages": [response], "model_calls": state["model_calls"] + 1,
                        "status": "failed", "failure_reason": "proposal_not_created"}
            if information_repair:
                return {"messages": [response], "model_calls": state["model_calls"] + 1,
                        "status": "failed", "failure_reason": "information_request_not_structured"}
            text = response.content
            missing_tool = _reported_missing_tool(text)
            if missing_tool and missing_tool not in input_record["tool_names"]:
                return {"messages": [response], "model_calls": state["model_calls"] + 1,
                        "status": "failed", "failure_reason": "model_reported_unavailable_tool"}
            address_confirmation = (isinstance(text, str) and re.search(r"\b(?:address|suite|shipping)\b", text, re.I)
                                    and re.search(r"\b(?:change|chang(?:ing|ed)|updat\w*|modify|proceed)\b", text, re.I))
            proposal_missing = (isinstance(text, str) and session.get("user_id")
                                and (address_confirmation or session.get("target_order_status") in {None, "pending", "delivered"})
                                and re.search(r"please confirm|(?:could|can|would) you confirm|do you (?:confirm|want)|would you like (?:me )?to (?:proceed|cancel|return|exchange|modify)|\b(?:proposal|return request|cancellation request|exchange request|modification proposal)(?: (?:has been |was |is now )?| for [^.!?\n]+? (?:has been |was |is now ))(?:successfully )?(?:created|submitted|staged)\b", text, re.I)
                                and (address_confirmation or re.search(r"cancel|return|exchange|modify|modification", text, re.I)))
            explicit_confirmation = (isinstance(text, str) and re.search(
                r"please confirm (?:if|whether) you (?:would like|want|wish)|would you like (?:me )?to (?:proceed|cancel|return|exchange|modify)|do you want me to",
                text, re.I))
            return_clause = re.search(r"(?:^|[.!?]\s+)(?:please )?return\s+([^.!?\n]+)", opening, re.I)
            return_order_ids = set(re.findall(r"#W\d+", return_clause[1].upper())) if return_clause else set()
            # Resolve "return it" only against a product named in the preceding sentence.
            return_referent = (re.split(r"[.!?]\s+", opening[:return_clause.start()])[-1]
                               if return_clause and re.match(r"it\b", return_clause[1], re.I) else "")
            return_confirmation = bool(
                isinstance(text, str) and session.get("user_id") and return_clause and len(return_order_ids) <= 1
                and not re.search(r"\b(?:if|unless|until|before|after|provided|only when)\b", return_clause[1], re.I)
                and not dependent_choice
                and not re.match(r"[.!?]\s+(?:(?:only|do (?:this|that|it) only)\b)",
                                 opening[return_clause.end():], re.I)
                and re.search(r"\bconfirm (?:if|whether) you (?:want|wish|would like) to "
                              r"(?:proceed with returning|return)\b"
                              r"|\bconfirm\s*:\s*\n[ \t>*_+\-✅]*return\b"
                              r"|\b(?:I|we) will (?:create|proceed with creating) a return proposal\b"
                              r"|\breturn request(?: for [^.!?\n]{1,90})? is (?:now )?in progress\b", text, re.I)
                and any(isinstance(message, ToolMessage) and message.name == "get_order_details"
                        and message.status == "success"
                        and (order := json.loads(message.content)["data"])["status"] == "delivered"
                        and order["user_id"] == session["user_id"]
                        and session["business"]["orders"].get(order["order_id"], {}).get("status") == "delivered"
                        and (order["order_id"] in return_order_ids if return_order_ids else
                             any(re.search(r"\b" + re.escape(item["name"].rsplit(maxsplit=1)[-1]) + r"\b",
                                           return_clause[1], re.I)
                                 or re.search(r"\b" + re.escape(item["name"]) + r"\b", return_referent, re.I)
                                 for item in order["items"]))
                        for message in active_messages)
            )
            kind = ("empty" if not text else "proposal" if return_confirmation or (proposal_missing and explicit_confirmation) else
                    "information" if _requests_information(text) else "proposal" if proposal_missing else None)
            if missing_tool:
                kind = "proposal" if missing_tool in WRITE_TOOLS else "tool_binding"
            receipts = [json.loads(message.content.removeprefix("Application outcome: ")) for message in outcomes
                        if message.additional_kwargs.get("committed_tool")]
            if (kind in {None, "proposal"} and account_copy_retry_draft_id and reviewed_plan is None
                    and (repair == "focused_prose" or copy_read) and goal_state is None
                    and remaining_copy_step and remaining_copy_step["tool"] == "modify_user_address"
                    and destination["address"] == copy["address"]
                    and any(receipt["name"] == "modify_pending_order_address"
                            and receipt["order_id"] == copy["destination_order_id"]
                            and receipt.get("user_id") == session["user_id"]
                            and receipt.get("updated_address") == copy["address"] for receipt in receipts)):
                args = {"user_id": session["user_id"], **copy["address"]}
                start = time.perf_counter()
                staged = environment.stage_account_address(thread_id, args)
                metrics["tool_seconds"] += time.perf_counter() - start
                metrics["tool_calls"] += 1
                metrics["tool_attempts"].append({"name": "modify_user_address", "args": args,
                                                 "code": staged["code"], "message": staged.get("message"),
                                                 "attempt": 1, "origin": "application"})
                if staged["code"] == "CONFIRMATION_REQUIRED":
                    proposal = staged["proposal"]
                    marker = SystemMessage(
                        content=f"Application staged account address proposal {proposal['proposal_id']}. "
                                "Separate confirmation is required.",
                        additional_kwargs={
                            "application_proposal": True,
                            "superseded_draft_ids": [account_copy_retry_draft_id, response.id],
                        },
                    )
                    persist(state, [response, marker])
                    return {"messages": [response, marker], "model_calls": state["model_calls"] + 1,
                            "status": "needs_confirmation", "request": proposal}
            if kind:
                if (kind == "proposal" and team_enabled and reviewed_plan is None and session["user_id"]
                        and needs_plan_comparison(customer_text(active_messages))
                        and live_evidence(active_messages, session["user_id"])["verified_orders"]):
                    response.additional_kwargs["unverified_proposal_draft"] = True
                    persist(state, [response])
                    return {"messages": [response], "model_calls": state["model_calls"] + 1, "status": "reviewing_plan"}
                reason = {"empty": "empty_model_response", "proposal": "proposal_not_created",
                          "tool_binding": "model_reported_unavailable_tool",
                          "information": "information_request_not_structured"}[kind]
                if metrics["dialogue_repairs"] >= 1:
                    return {"messages": [response], "model_calls": state["model_calls"] + 1,
                            "status": "failed", "failure_reason": reason}
                metrics["dialogue_repairs"] += 1
                feedback_text = {
                    "information": "Your previous response requests information from the customer, so the task is not complete. "
                                   "Request that information by making one native ask_user call with the allowed field categories. "
                                   "Do not repeat a plain-text question and do not invent customer details.",
                    "proposal": "No operation proposal exists. Do not ask for confirmation in text. "
                                "Use the appropriate native business tool with verified parameters to stage the requested operation first. "
                                "The application obtains confirmation. Do not claim completion or substitute a different action.",
                    "empty": "The previous model response was empty. Continue with a native tool call if needed, "
                             "or give an accurate nonempty final answer. Do not invent customer details.",
                    "tool_binding": "The listed native tools are available. Use a native tool for the current step.",
                }[kind]
                if missing_tool:
                    feedback_text = (f"{missing_tool} was offered. Your previous draft did not execute a tool. "
                                     "Continue with an appropriate native call using verified evidence.")
                feedback = SystemMessage(content=feedback_text, additional_kwargs={
                    "protocol_feedback": kind,
                    **({"missing_native_tool": missing_tool} if missing_tool else {}),
                    **({"return_confirmation_in_prose": True} if return_confirmation else {}),
                })
                persist(state, [response, feedback])
                return {"messages": [response, feedback], "model_calls": state["model_calls"] + 1, "status": "repairing"}
            if continue_return:
                return {"messages": [response], "model_calls": state["model_calls"] + 1,
                        "status": "failed", "failure_reason": "return_continuation_incomplete"}
            if (item_targets and isinstance(text, str) and isinstance(latest, ToolMessage)
                    and latest.name in IDENTITY_TOOLS and latest.status == "success"
                    and not metrics.get("authenticated_lookup_retries") and state["model_calls"] + 1 < review_budget
                    and re.search(r"\b(?:I will (?:now )?(?:retrieve|check|search|look up)|please wait while I (?:search|check))\b",
                                  text, re.I)):
                metrics["authenticated_lookup_retries"] = 1
                feedback = SystemMessage(
                    content=f"Authentication succeeded. Call get_user_details for {session['user_id']} "
                            "to look up the orders now. Do not tell the customer to wait.",
                    additional_kwargs={"protocol_feedback": "read_pending_orders"},
                )
                persist(state, [response, feedback])
                return {"messages": [response, feedback], "model_calls": state["model_calls"] + 1, "status": "repairing"}
            if (address_request and outcomes and config.get("confirmed_this_turn")
                    and not continuation_checked and state["model_calls"] + 1 < review_budget):
                continuation_checked = True
                metrics["address_completion_reviews"] = 1
                feedback = SystemMessage(
                    content="Before ending, compare every customer request with the committed application outcomes. "
                            "If an operation remains, make one native call to continue. Never repeat a committed action. "
                            "If all goals were processed, or the remaining steps are impossible, report each outcome accurately.",
                    additional_kwargs={"protocol_feedback": "address_completion"},
                )
                persist(state, [response, feedback])
                return {"messages": [response, feedback], "model_calls": state["model_calls"] + 1, "status": "repairing"}
            if isinstance(text, str) and session.get("user_id"):
                if false_cancellation_claim(text, session["business"], session["user_id"], cancelled,
                                            unresolved_cancellation=bool(cancel_requested and outcomes and not cancelled)):
                    return {"messages": [response], "model_calls": state["model_calls"] + 1,
                            "status": "failed", "failure_reason": "unverified_cancellation_claim"}
            if receipts and session.get("user_id"):
                order_reads = []
                source_order_id = None
                answer_request = opening
                if not copy and any(receipt["name"] == "modify_user_address" for receipt in receipts):
                    answer_request = opening or address_receipt_opening(active_messages)
                    for message in active_messages:
                        if isinstance(message, ToolMessage) and message.name == "get_order_details":
                            read = json.loads(message.content)
                            if read.get("ok"):
                                order_reads.append(read["data"])
                    references = set(re.findall(r"#W\d+", answer_request.upper()))
                    if not references and re.search(r"\baddress\b", answer_request, re.I):
                        owned = session["business"]["users"][session["user_id"]]["orders"]
                        candidates = address_order_candidates(answer_request, session["business"], session["user_id"], owned)
                        references = {row["order_id"] for row in candidates}
                    if len(references) == 1:
                        source_order_id = references.pop()
                grounded = verified_address_reply(answer_request, receipts, order_reads, session["user_id"], copy, source_order_id)
                if grounded is not None:
                    metrics["original_model_answer"] = response.content
                    metrics["application_rendered_receipt"] = True
                    reply = AIMessage(content=grounded, additional_kwargs={"application_rendered_receipt": True})
                    return {"messages": [response, reply], "model_calls": state["model_calls"] + 1, "status": "answered"}
        if (not response.tool_calls and config.get("receipt_answer_review", False)
                and not metrics["receipt_reviews"] and session.get("target_order_status") == "return requested"
                and any(m.additional_kwargs.get("application_result") for m in state["messages"])):
            metrics["receipt_reviews"] += 1
            feedback = SystemMessage(content="Review the draft against the committed return receipt.",
                                     additional_kwargs={"protocol_feedback": "receipt_review"})
            persist(state, [response, feedback])
            return {"messages": [response, feedback], "model_calls": state["model_calls"] + 1, "status": "repairing"}
        return {"messages": [response], "model_calls": state["model_calls"] + 1,
                "status": "running" if response.tool_calls else "answered"}

    def retail_tools(state: RetailState):
        calls = state["messages"][-1].tool_calls
        if len(calls) != 1:
            metrics["protocol_errors"] += 1
            messages = [ToolMessage(content=json.dumps({"code": "PROTOCOL_ERROR", "message": "Call exactly one tool at a time."}),
                                    name=call["name"], tool_call_id=call["id"], status="error") for call in calls]
            persist(state, messages)
            return {"messages": messages}
        call = calls[0]
        name, args = call["name"], call["args"]
        if (team_enabled and name in WRITE_TOOLS) or name == STAGE_TOOL_NAME:
            current = (active_plan(active_request(state["messages"]), environment.load_session(thread_id)["user_id"])
                       if team_enabled else None)
            if name == STAGE_TOOL_NAME and current and current["remaining"] and not args and name in metrics["context_inputs"][-1]["tool_names"]:
                name, args = current["remaining"][0]["name"], current["remaining"][0]["args"]
            elif name == STAGE_TOOL_NAME or current is not None:
                code = "COUNTERFACTUAL_SCOPE_MISMATCH"
                result = {"ok": False, "code": code, "message": "An active reviewed proposal requires the offered tool with no arguments."}
                metrics["tool_calls"] += 1
                metrics["tool_attempts"].append({"tool_call_id": call["id"], "name": name, "args": args, "code": code, "attempt": 1})
                message = ToolMessage(content=json.dumps(result), name=name, tool_call_id=call["id"], status="error")
                persist(state, [message])
                return {"messages": [message]}
        stage_reviewed = call["name"] == STAGE_TOOL_NAME
        dispatch = environment.stage_reviewed_action if stage_reviewed else environment.dispatch_tool
        reinstatement = reinstatement_request(active_request(state["messages"]))
        start = time.perf_counter()
        retries = 0
        copy = None
        read_key = None
        read_session = None
        reused_read = False
        lookup_request_id = None
        focused_key = "user_id" if focused_step and "user_id" in focused_step else "order_id"
        focused_mismatch = bool(focused_step and name in WRITE_TOOLS and
                                ((name, args.get(focused_key)) != (focused_step["tool"], focused_step[focused_key])
                                 or ("item_id" in focused_step and args.get("item_ids") != [focused_step["item_id"]])))
        if focused_mismatch:
            result = {"ok": False, "code": "INVALID_ARGUMENT",
                      "message": f"The next explicit step is {focused_step['tool']} for {focused_step[focused_key]}. "
                                 "This rejected call did not undo any confirmed action. Read or clarify the target if needed."}
            metrics["tool_attempts"].append({"tool_call_id": call["id"], "name": name, "args": args,
                                             "code": result["code"], "message": result["message"], "attempt": 1})
            status, request = "running", None
        elif focused_step and focused_step.get("catalog_lookup_required") and name == focused_step["tool"]:
            result = {"ok": False, "code": "INVALID_ARGUMENT",
                      "message": f"Read the current catalog for product {focused_step['product_id']} before proposing a change."}
            status, request = "running", None
        elif not stage_reviewed and name not in metrics["context_inputs"][-1]["tool_names"]:
            result = {"ok": False, "code": "INVALID_ARGUMENT", "message": "This tool was not offered in the current model request."}
            status, request = "running", None
        elif name == "update_cancel_goal":
            customer_messages = [m.content for m in state["messages"] if isinstance(m, HumanMessage)]
            plan = (resolve_goal_references(args, customer_messages) if config.get("cancel_goal_references", False)
                    else args if validate_goal(args, customer_messages) else None)
            if plan is None:
                result = {"ok": False, "code": "INVALID_ARGUMENT", "message": "Invalid cancellation goal; no business action allowed."}
                message = ToolMessage(content=json.dumps(result), name=name, tool_call_id=call["id"], status="error")
                metrics["tool_calls"] += 1
                metrics["tool_seconds"] += time.perf_counter() - start
                persist(state, [message])
                return {"messages": [message], "status": "failed", "failure_reason": "invalid_cancel_goal"}
            targets = (goal_state.get("targets") if goal_state.get("scope") == plan["scope"]
                       and goal_state.get("order_ids") == plan["order_ids"] else None)
            goal_state.clear()
            goal_state.update(plan, targets=targets, needs_refresh=False)
            persist_goal()
            result = {"ok": True, "code": "GOAL_RECORDED", "data": plan}
            status, request = "running", None
        elif name == "ask_user" and reinstatement and args.get("fields") != ["identity"]:
            result = {"ok": False, "code": "INVALID_ARGUMENT",
                      "message": "A reinstatement handoff does not need order details. Ask only for identity if needed."}
            status, request = "running", None
        elif name == "ask_user":
            if (set(args) == {"fields", "question"} and isinstance(args["question"], str) and args["question"]
                    and isinstance(args["fields"], list) and args["fields"]
                    and all(isinstance(field, str) and field in ASK_USER_FIELDS for field in args["fields"])
                    and len(set(args["fields"])) == len(args["fields"])):
                active = active_request(state["messages"])
                customer_text = " ".join(message.content for message in active
                                         if isinstance(message, HumanMessage) and isinstance(message.content, str))
                address_text = re.sub(r"\be-?mail address\b", "email", args["question"] + " " + customer_text, flags=re.I)
                question = args["question"]
                identity_zip = not re.search(r"\bZIP\b", question, re.I) or re.search(
                    r"\b(?:full|first|last) name and (?:your )?ZIP\b", question, re.I)
                if (set(args["fields"]) == {"identity", "address"} and identity_zip
                        and re.search(r"\b(?:e-?mail|(?:full|first|last) name)\b", args["question"], re.I)
                        and not re.search(r"\b(?:address|street|suite|apartment|ship\w*|delivery|mailing|where|"
                                          r"city|state|country|province|town|postcode|postal code|house|destination)\b",
                                          address_text, re.I)):
                    args = {**args, "fields": ["identity"]}
                    metrics["clarification_fields_normalized"] = metrics.get("clarification_fields_normalized", 0) + 1
                result = {"ok": True, "code": "NEEDS_INPUT", "data": args}
                status, request = "needs_input", args
                if args["fields"] == ["order"]:
                    lookup_text, delegated = inventory_request(active)
                    if delegated and lookup_text:
                        session = environment.load_session(thread_id)
                        user_id = session["user_id"]
                        order_ids = session["business"]["users"].get(user_id, {}).get("orders", ())
                        matches = product_order_candidates(lookup_text, session["business"], user_id, order_ids)
                        if len(matches) == 1 and not any(
                            isinstance(m, ToolMessage) and (
                                (m.name == "get_order_details" and m.status == "success"
                                 and json.loads(m.content)["data"]["order_id"] == matches[0]["order_id"])
                                or (m.name == "ask_user" and json.loads(m.content).get("code") == "ORDER_LOOKUP_AVAILABLE")
                            ) for m in active
                        ):
                            result = {"ok": False, "code": "ORDER_LOOKUP_AVAILABLE",
                                      "message": "The customer asked you to find the order. Read this owned candidate with get_order_details.",
                                      "data": {"product_order_candidates": matches}}
                            lookup_request_id = active[0].id
                            status, request = "running", None
                if "identity" in args["fields"]:
                    user_id = environment.load_session(thread_id)["user_id"]
                    verified = user_id and any(
                        isinstance(message, ToolMessage) and message.name in IDENTITY_TOOLS
                        and message.status == "success" and json.loads(message.content).get("data") == user_id
                        for message in active
                    )
                    if verified:
                        metrics["identity_clarifications_skipped"] = metrics.get("identity_clarifications_skipped", 0) + 1
                        remaining = [field for field in args["fields"] if field != "identity"]
                        refund_question = None
                        if remaining == ["refund_method"]:
                            refund = re.search(r"\band ((?:what is your (?:preferred )?|which )refund method"
                                               r"\b[^?]*\?)\s*$", question, re.I)
                            if refund and not re.search(r"\b(?:e-?mail|ZIP|full name|identity)\b", refund[1], re.I):
                                refund_question = refund[1][0].upper() + refund[1][1:]
                            elif re.fullmatch(r"(?:could|can|would) you (?:please )?confirm (?:your )?e-?mail"
                                              r"(?: address)? and (?:your )?preferred refund method\?", question, re.I):
                                refund_question = "Which refund method would you like to use?"
                        if refund_question:
                            request = {"fields": remaining, "question": refund_question}
                            result["data"] = request
                        else:
                            guidance = ("Ask only for any other information that is still missing: " + ", ".join(remaining)
                                        if remaining else "Continue with the customer's request using the verified account.")
                            result = {"ok": False, "code": "IDENTITY_ALREADY_VERIFIED",
                                      "message": "The active request already verified this account. " + guidance}
                            status, request = "running", None
            else:
                result = {"ok": False, "code": "INVALID_ARGUMENT", "message": "ask_user needs fields and question."}
                status, request = "running", None
        else:
            if name in reusable_reads and valid_arguments(name, args):
                read_key = (name, json.dumps(args, sort_keys=True))
            cached = successful_reads.get(read_key)
            if cached:
                session = environment.load_session(thread_id)
                if (cached[0] != read_scope(session) or session.get("pending_action")
                        or (name == "get_order_details" and session["target_order_id"] != args["order_id"])):
                    cached = None
            if cached:
                result = {**cached[1],
                          "message": "This exact read already succeeded in this turn. Use its verified data. "
                                     "Take the next unresolved step or read a different target if needed."}
                reused_read = True
                metrics["reused_reads"] += 1
            elif (name == "cancel_pending_order" and goal_state is not None
                    and (goal_state.get("needs_refresh") or goal_state.get("scope") == "none"
                         or args.get("order_id") not in (goal_state.get("targets") or []))):
                result = {"ok": False, "code": "POLICY_DENIED", "message": "Cancellation is outside the recorded goal. No proposal was created."}
            elif name in IDENTITY_TOOLS and valid_arguments(name, args) and not _identity_is_grounded(args, state["messages"]):
                result = {"ok": False, "code": "MISSING_USER_INFORMATION",
                          "message": "These identity values were not supplied by the customer. Call ask_user for identity; do not guess.",
                          "fields": ["identity"]}
            elif name == "exchange_delivered_order_items" and valid_arguments(name, args):
                session = environment.load_session(thread_id)
                scope = exchange_scope(active_request(state["messages"]), session)
                result = None
                if scope:
                    items = scope["items"]
                    if len(items) != 1 or (args["order_id"], args["item_ids"]) != (items[0]["order_id"], [items[0]["item_id"]]):
                        result = {"ok": False, "code": "INVALID_ARGUMENT",
                                  "message": "Use only the verified original item for this exchange.", "data": scope}
                    elif "available_replacements" in scope and (len(args["new_item_ids"]) != 1 or
                            args["new_item_ids"][0] not in {row["item_id"] for row in scope["available_replacements"]}):
                        result = {"ok": False, "code": "INVALID_ARGUMENT",
                                  "message": "The replacement does not match the requested adjacent size and options.",
                                  "data": scope}
                if result is None:
                    result = dispatch(thread_id, name, args)
            elif name in ADDRESS_TOOLS or name == "modify_pending_order_items":
                active = active_request(state["messages"])
                opening = request_text(active)
                session = environment.load_session(thread_id)
                business, user_id = session["business"], session["user_id"]
                result = None
                if name in ADDRESS_TOOLS:
                    copy = address_copy_evidence(active, opening, session)
                    if copy and name == "modify_user_address" and not copy["update_default"]:
                        result = {"ok": False, "code": "INVALID_ARGUMENT",
                                  "message": "No proposal created. The customer only requested a shipping address change."}
                    elif copy:
                        target = ({"order_id": copy["destination_order_id"]} if name == "modify_pending_order_address"
                                  else {"user_id": user_id})
                        expected = {**target, **copy["address"]}
                        if args != expected:
                            result = {"ok": False, "code": "INVALID_ARGUMENT",
                                      "message": "No proposal created. Use the copy destination and every source address field.",
                                      "data": expected}
                elif valid_arguments(name, args):
                    order = business["orders"].get(args["order_id"])
                    targets = item_change_targets(opening, business, user_id)
                    mismatch = wrong_item_target(opening, targets, order, args) if order and order["user_id"] == user_id else None
                    conflicts = preserved_variant_conflicts(opening, business, user_id, args)
                    if order and order["user_id"] == user_id and item_order_excluded(opening, args["order_id"]):
                        result = {"ok": False, "code": "INVALID_ARGUMENT",
                                  "message": "No proposal created. The customer requested an item in another order. "
                                             "Read or clarify that order before proposing a change."}
                    elif mismatch:
                        result = {"ok": False, "code": "INVALID_ARGUMENT",
                                  "message": "No proposal created. The item_id below matches the requested original item; "
                                             "read its catalog and use it in item_ids, not in new_item_ids.",
                                  "data": mismatch}
                    elif conflicts:
                        result = {"ok": False, "code": "INVALID_ARGUMENT",
                                  "message": "No proposal created. The selected variant changes required unchanged options: "
                                             + ", ".join(conflicts) + ". Check the complete catalog for an available match. "
                                             "If none exists, follow the customer's stated fallback."}
                    else:
                        for old_id, new_id in zip(args["item_ids"], args["new_item_ids"]):
                            target = next((target for target in targets if target["order_id"] == args["order_id"]
                                           and target["item_id"] == old_id), None)
                            if target:
                                variants = business["products"][target["product_id"]]["variants"]
                                choices = requested_variants(variants, target["requested_variant"])
                                if choices and new_id not in {choice["item_id"] for choice in choices}:
                                    result = {"ok": False, "code": "INVALID_ARGUMENT",
                                              "message": "No proposal created. The replacement misses the requested catalog requirement.",
                                              "data": {"requested_variant": target["requested_variant"],
                                                       "available_option_hits": choices[:8]}}
                                    break
                if result is None:
                    result = dispatch(thread_id, name, args)
            else:
                result = dispatch(thread_id, name, args)
            metrics["tool_attempts"].append({"tool_call_id": call["id"], "name": name, "args": args,
                                             "code": result["code"], "message": result.get("message"), "attempt": 1,
                                             **({"native_tool_name": STAGE_TOOL_NAME} if stage_reviewed else {}),
                                             **({"reused_read": True} if reused_read else {})})
            while (result["code"] == "TEMPORARY_FAILURE" and name not in WRITE_TOOLS
                   and retries < min(1, max(0, int(config.get("max_retry_per_call", 1))))):
                retries += 1
                result = environment.dispatch_tool(thread_id, name, args)
                metrics["tool_attempts"].append({"tool_call_id": call["id"], "name": name, "args": args,
                                                 "code": result["code"], "message": result.get("message"), "attempt": retries + 1})
            metrics["retries"] = metrics.get("retries", 0) + retries
            status = {"CONFIRMATION_REQUIRED": "needs_confirmation", "POLICY_DENIED": "refused",
                      "OK": "handed_off" if name == "transfer_to_human_agents" else "running"}.get(result["code"], "running")
            request = result.get("proposal") if status == "needs_confirmation" else None
        if config.get("catalog_availability_facts", False) and name == "get_product_details" and result["ok"]:
            result["data"]["available_variant_count"] = sum(
                variant["available"] is True for variant in result["data"]["variants"].values())
        if name in {"get_order_details", "get_product_details", "get_user_details"} and result["ok"] and not reused_read:
            active = active_request(state["messages"])
            opening = request_text(active)
            session = read_session = environment.load_session(thread_id)
            targets = item_change_targets(opening, session["business"], session["user_id"])
            if name == "get_user_details":
                copy = address_copy_evidence(active, opening, session)
                if copy:
                    result["data"]["address_copy"] = copy
                if targets:
                    result["data"]["item_change_targets"] = targets
                candidates = address_order_candidates(opening, session["business"], session["user_id"],
                                                      result["data"]["orders"])
                if candidates:
                    result["data"]["address_order_candidates"] = candidates
                lookup_text, _ = inventory_request(active)
                candidates = product_order_candidates(lookup_text, session["business"], session["user_id"],
                                                      result["data"]["orders"])
                if candidates:
                    result["data"]["product_order_candidates"] = candidates
            elif name == "get_order_details":
                targets = [target for target in targets if target["order_id"] == args["order_id"]]
                if targets:
                    result["data"]["item_change_targets"] = targets
            else:
                product = result["data"]
                if re.search(r"\bcheapest\b", opening, re.I):
                    product["cheapest_available_variants"] = requested_variants(product["variants"], "the cheapest available version")
                preferences = {target["requested_variant"] for target in targets
                               if target["product_id"] == args["product_id"]}
                if len(preferences) == 1:
                    preference = preferences.pop()
                    candidates = requested_variants(product["variants"], preference)
                    if candidates:
                        product["available_option_hits"] = candidates[:8]
                        if len(candidates) <= 8:
                            preferred = preferred_variant_matches(candidates, opening)
                            if preferred:
                                product["preferred_available_option_hits"] = preferred
        if name == "get_product_details" and result["ok"]:
            active = active_request(state["messages"])
            product = result["data"]
            for step in explicit_address_steps(request_text(active)):
                if step["tool"] != "modify_pending_order_items":
                    continue
                for message in reversed(active):
                    if not isinstance(message, ToolMessage) or message.name != "get_order_details":
                        continue
                    read = json.loads(message.content)
                    if read.get("ok") and read["data"]["order_id"] == step["order_id"]:
                        if any(item["product_id"] == args["product_id"]
                               and re.search(r"(?<!\w)" + re.escape(item["name"]) + r"(?!\w)",
                                             step["item_description"], re.I)
                               for item in read["data"]["items"]):
                            candidates = matching_variants(product["variants"], step["preferences"])
                            if candidates:
                                product["available_option_hits"] = candidates
                        break
        if config.get("profile_order_summaries", False) and name == "get_user_details" and result["ok"] and not reused_read:
            session = environment.load_session(thread_id)
            result["data"]["order_summaries"] = [
                {"order_id": order_id, "status": order["status"],
                 "items": [{key: item[key] for key in ("name", "item_id", "product_id", "options")}
                           for item in order["items"]]}
                for order_id in result["data"]["orders"]
                if (order := session["business"]["orders"][order_id])["user_id"] == session["user_id"]]
        if read_key is not None and result["ok"] and not reused_read:
            if name == "get_order_details":
                for key in tuple(successful_reads):
                    if key[0] == name:
                        del successful_reads[key]
            successful_reads[read_key] = (read_scope(read_session or environment.load_session(thread_id)), result)
        metrics["tool_seconds"] += time.perf_counter() - start
        metrics["tool_calls"] += int(not reused_read) + retries
        metadata = {"focused_write_mismatch": True} if focused_mismatch else {}
        if name == "get_user_details" and result["ok"] and result["data"].get("product_order_candidates"):
            lookup_request_id = active_request(state["messages"])[0].id
        if lookup_request_id:
            metadata["product_lookup_request_id"] = lookup_request_id
        if copy and status == "needs_confirmation" and name in ADDRESS_TOOLS:
            metadata.update(address_copy=copy, address_copy_user_id=session["user_id"])
        message = ToolMessage(content=json.dumps(result, ensure_ascii=False), name=call["name"], tool_call_id=call["id"],
                              status="success" if result["ok"] else "error", additional_kwargs=metadata)
        persist(state, [message])
        return {"messages": [message], "status": status, "request": request}

    def after_model(state: RetailState):
        if state["status"] == "reviewing_plan":
            return "counterfactual"
        if state["status"] == "repairing":
            return "model"
        if team_enabled and state["status"] == "running":
            calls = state["messages"][-1].tool_calls
            if len(calls) == 1 and calls[0]["name"] in TEAM_ACTIONS | {"transfer_to_human_agents"}:
                active = active_request(state["messages"])
                customer = customer_text(active)
                handoff = calls[0]["name"] == "transfer_to_human_agents"
                if needs_plan_comparison(customer) and (not handoff or not re.search(r"\b(?:human|representative|supervisor)\b", customer, re.I)):
                    session = environment.load_session(thread_id)
                    if (session["user_id"] and active_plan(active, session["user_id"]) is None
                            and (not handoff or live_evidence(active, session["user_id"])["verified_orders"])):
                        previous = session["last_receipt"]
                        if previous and previous["name"] == calls[0]["name"]:
                            receipt = environment.receipt_for_proposal(thread_id, previous["result"]["proposal_id"])
                            if receipt and receipt["args"] == calls[0]["args"]:
                                return "tools"
                        return "counterfactual"
        return "tools" if state["status"] == "running" else "__end__"

    def after_tools(state: RetailState):
        return "model" if state["status"] == "running" else "__end__"

    retail = StateGraph(RetailState, context_schema=Context)
    retail.add_node("model", retail_model)
    retail.add_node("tools", retail_tools)
    retail.add_node("counterfactual", review_counterfactual)
    retail.add_edge("__start__", "model")
    retail.add_conditional_edges("model", after_model)
    retail.add_conditional_edges("tools", after_tools)
    retail.add_conditional_edges("counterfactual", lambda state: "model" if state["status"] == "repairing" else "__end__")
    return retail.compile(name="RetailFlow Agent")
