import asyncio
import json

import pytest

from langchain_core.messages import AIMessage

from test_agent_loop import call, runtime


FIRST_ORDER, OTHER_ORDER = "#W5490111", "#W7387996"
FIRST = {"order_id": FIRST_ORDER, "item_ids": ["1421289881", "4579334072", "4947717507", "6117189161"],
         "payment_method_id": "credit_card_3124723"}
OTHER = {"order_id": OTHER_ORDER, "item_ids": ["5796612084"], "payment_method_id": "paypal_9497703"}
RETURN = "return_delivered_order_items"


def action(args):
    return {"name": RETURN, "args": args}


def test_planner_repair_reports_invalid_fields_across_both_branches():
    from retailflow.counterfactual import candidate_plans

    incomplete = {"name": RETURN, "order_id": FIRST_ORDER, "item_ids": FIRST["item_ids"]}
    plans, errors = candidate_plans({"primary": [incomplete, incomplete], "fallback": [incomplete]})
    assert not plans
    assert [error.split(" (")[0] for error in errors] == ["primary step 1", "primary step 2", "fallback step 1"]
    assert all("Missing fields: ['payment_method_id']" in error for error in errors)


@pytest.mark.parametrize("constraint", ["", " Do not cancel the order."])
def test_catalog_preference_keeps_native_exchange_proposal(tmp_path, constraint):
    order_id = "#W2378156"
    exchange = {"order_id": order_id, "item_ids": ["1151293680", "4983901480"],
                "new_item_ids": ["7706410293", "7747408585"], "payment_method_id": "credit_card_9513926"}
    worker, _, config = runtime(tmp_path, [
        call("find_user_id_by_name_zip", {"first_name": "Yusuf", "last_name": "Rossi", "zip": "19122"}, "identity"),
        call("get_order_details", {"order_id": order_id}, "order"),
        call("exchange_delivered_order_items", exchange, "native"),
        AIMessage(content="The preview is ready."),
    ], counterfactual_team=True)
    result = asyncio.run(worker.run_turn("preference", {"kind": "message", "text":
        f"Yusuf Rossi ZIP 19122. Exchange the keyboard in {order_id} for clicky switches, keeping RGB and full size. "
        "If unavailable, no backlight is acceptable. Also exchange the thermostat to Google Home compatibility."
        + constraint}, config))
    assert result["status"] == "needs_confirmation" and result["request"]["args"] == exchange
    assert "counterfactual" not in result["usage"]
    assert worker.environment.get_order("preference", order_id)["status"] == "delivered"


def test_replayed_confirmed_fallback_uses_original_receipt(tmp_path):
    order_id = "#W3361211"
    args = {"order_id": order_id, "reason": "no longer needed"}
    worker, _, config = runtime(tmp_path, [
        call("ask_user", {"fields": ["identity"], "question": "Your name and ZIP?"}, "who"),
        call("find_user_id_by_name_zip", {"first_name": "Aarav", "last_name": "Lee", "zip": "85025"}, "identity"),
        call("get_order_details", {"order_id": order_id}, "order"),
        call("cancel_pending_order", args, "repeat"),
        AIMessage(content="The cancellation was accepted."),
    ], counterfactual_team=True)

    async def run():
        thread = "cancel-fallback"
        first = await worker.run_turn(thread, {"kind": "message", "text":
            "Change my luggage set to a coat. If that cannot be done, return that item; "
            "if that is also impossible, cancel the whole order."}, config)
        assert first["status"] == "needs_input", first["text"]
        identified = await worker.run_turn(thread, {"kind": "message", "text":
            "You are Aarav Lee. You live in Phoenix, AZ 85025."}, config)
        assert identified["status"] == "needs_input" and identified["request"]["fields"] == ["cancel_reason"]
        staged = await worker.run_turn(thread, {"kind": "message", "text": "I no longer need it."}, config)
        assert staged["status"] == "needs_confirmation", staged["text"]
        pid = staged["request"]["proposal_id"]
        final = await worker.run_turn(thread, {"kind": "confirmation", "proposal_id": pid, "accepted": True}, config)
        assert final["status"] == "answered"
        assert "counterfactual" not in final["usage"]
        assert worker.environment.receipt_for_proposal(thread, pid)["args"] == args
        with worker.environment.storage.transaction() as db:
            assert db.execute("SELECT COUNT(*) FROM receipts WHERE thread = ?", (thread,)).fetchone()[0] == 1

    asyncio.run(run())


def test_mixed_prose_review_reads_catalog_for_named_exchange_item(tmp_path):
    order_id = "#W7181492"
    exchange = {"order_id": order_id, "item_ids": ["8118291112"], "new_item_ids": ["8277474082"],
                "payment_method_id": "paypal_3024827"}
    worker, model, config = runtime(tmp_path, [
        call("find_user_id_by_email", {"email": "isabella.johansson9391@example.com"}, "identity"),
        call("get_order_details", {"order_id": order_id}, "details"),
        AIMessage(content="Please confirm whether you would like to proceed with the exchange."),
        call("submit_retail_plans", {"primary": [{"name": "exchange_delivered_order_items", **exchange}],
                                      "fallback": []}, "plans"),
        call("choose_retail_plan", {"index": 0}, "review"),
        call("stage_reviewed_action", {}, "stage"),
    ], max_model_calls_per_turn=9, counterfactual_team=True)
    result = asyncio.run(worker.run_turn("exchange-and-return", {"kind": "message", "text":
        "My email is isabella.johansson9391@example.com. Return my garden hose and exchange my hiking boots for "
        "the same specs except waterproof. If the order permits only one operation, I prefer the exchange."}, config))
    assert result["status"] == "needs_confirmation" and result["request"]["args"] == exchange
    evidence = json.loads(model.inputs[3][-1].content)
    assert len(evidence["verified_catalog"]) == 1
    assert "8277474082" in evidence["verified_catalog"][0]["variants"]
    assert sum(a["name"] == "get_product_details" and a.get("origin") == "application"
               for a in result["usage"]["tool_attempts"]) == 1
    assert worker.environment.get_order("exchange-and-return", order_id)["status"] == "delivered"


@pytest.mark.parametrize(("request_text", "status"), [
    ("Do not exchange my hiking boots for waterproof ones.", "delivered"),
    ("Please don't ever exchange my hiking boots for waterproof ones.", "delivered"),
    ("Exchange my hiking boots for waterproof ones.\nI no longer want to exchange my hiking boots.", "delivered"),
    ("Exchange my hiking boots in #W999 for waterproof ones.", "delivered"),
    ("In #W999, exchange my hiking boots for waterproof ones.", "delivered"),
    ("Exchange my hiking boots for waterproof ones and exchange my tablet for a bigger one.", "delivered"),
    ("Exchange my hiking boots for waterproof ones.", "pending"),
])
def test_catalog_prefetch_abstains_when_exchange_target_is_unresolved(request_text, status):
    from retailflow.counterfactual import unread_exchange_product

    order = {"order_id": "#W123", "status": status,
             "items": [{"name": "Hiking Boots", "product_id": "boots"}, {"name": "Tablet", "product_id": "tablet"}]}
    assert unread_exchange_product({"customer_messages": [request_text], "verified_orders": [order],
                                    "verified_catalog": []}) is None


def test_stage_trigger_without_reviewed_plan_cannot_propose(tmp_path):
    worker, _, config = runtime(tmp_path, [
        call("find_user_id_by_email", {"email": "mia.garcia2723@example.com"}, "identity"),
        call("stage_reviewed_action", {}, "unavailable-stage"),
        AIMessage(content="There is no approved plan."),
    ], counterfactual_team=True)
    result = asyncio.run(worker.run_turn("unreviewed", {"kind": "message", "text":
                         "My email is mia.garcia2723@example.com. Find my account."}, config))
    assert result["usage"]["tool_attempts"][-1]["code"] == "COUNTERFACTUAL_SCOPE_MISMATCH"
    assert worker.environment.pending_proposal("unreviewed") is None


def test_store_serializes_same_thread_without_blocking_other_sessions(tmp_path):
    from retailflow.storage import Storage

    first = Storage(tmp_path / "retail.sqlite")
    second = Storage(tmp_path / "retail.sqlite")

    async def run():
        entered = []

        async def turn(thread):
            async with second.turn_lock(thread):
                entered.append(thread)

        async with first.turn_lock("same"):
            pending = asyncio.create_task(turn("same"))
            await asyncio.wait_for(turn("different"), timeout=1)
            assert entered == ["different"] and not pending.done()
        await asyncio.wait_for(pending, timeout=1)
        assert entered == ["different", "same"]

    asyncio.run(run())


def test_simulation_isolates_branches_and_checks_order_access(tmp_path):
    from conftest import STATE_REF
    from retailflow.counterfactual import simulate_plans
    from retailflow.environment import RetailEnvironment

    environment = RetailEnvironment(tmp_path / "retail.sqlite")
    environment.create_session("dry-run", STATE_REF)
    environment.dispatch_tool("dry-run", "find_user_id_by_email", {"email": "mia.garcia2723@example.com"})
    before = environment.state_hash("dry-run")
    session = environment.load_session("dry-run")
    plans = [[action(FIRST), action(FIRST)], [action(FIRST), action(OTHER)]]
    results = simulate_plans(session, {FIRST_ORDER, OTHER_ORDER}, plans)
    assert [plan["feasible"] for plan in results] == [False, True]
    assert results[0]["steps"][1]["code"] == "POLICY_DENIED"
    assert [step["order_id"] for step in results[1]["steps"]] == [FIRST_ORDER, OTHER_ORDER]
    assert simulate_plans(session, {FIRST_ORDER}, [[action(OTHER)]])[0]["steps"][0]["code"] == "UNVERIFIED_ORDER"
    assert environment.state_hash("dry-run") == before
    assert environment.pending_proposal("dry-run") is None

    another = "exchange-dry-run"
    environment.create_session(another, STATE_REF)
    environment.dispatch_tool(another, "find_user_id_by_email", {"email": "isabella.johansson9391@example.com"})
    target = "#W7181492"
    order = environment.get_order(another, target)
    product_id = next(item["product_id"] for item in order["items"] if item["item_id"] == "8118291112")
    exchange = [[{"name": "exchange_delivered_order_items", "args": {"order_id": target, "item_ids": ["8118291112"],
                  "new_item_ids": ["8277474082"], "payment_method_id": "paypal_3024827"}}]]
    session = environment.load_session(another)
    assert simulate_plans(session, {target}, exchange)[0]["steps"][0]["code"] == "UNVERIFIED_REPLACEMENT"
    catalog = environment.dispatch_tool(another, "get_product_details", {"product_id": product_id})["data"]
    assert simulate_plans(session, {target}, exchange, [catalog])[0]["feasible"]


@pytest.mark.parametrize("outcome", ["complete", "revise", "unsafe_selection", "premature_handoff", "proposal_in_prose",
                                     "repair_plan", "repair_budget", "repair_drops_primary"])
def test_team_previews_then_executes_only_confirmed_actions(tmp_path, outcome):
    draft = {**FIRST, "payment_method_id": OTHER["payment_method_id"]}
    fallback = [action(FIRST), action(OTHER)]
    worker, model, config = runtime(tmp_path, [
        call("find_user_id_by_email", {"email": "mia.garcia2723@example.com"}, "identity"),
        call("get_order_details", {"order_id": FIRST_ORDER}, "first-read"),
        call("get_order_details", {"order_id": OTHER_ORDER}, "other-read"),
        (call("transfer_to_human_agents", {"summary": "Cannot refund to the other order's payment method."}, "draft")
         if outcome == "premature_handoff" else AIMessage(content="Please confirm if you would like to proceed with the return.")
         if outcome == "proposal_in_prose" else call(RETURN, draft, "draft")),
        *([call("submit_retail_plans", {"primary": [{"name": RETURN, "order_id": FIRST_ORDER,
                                                    "item_ids": FIRST["item_ids"]}], "fallback": []}, "invalid-plan")]
          if outcome in {"repair_plan", "repair_budget", "repair_drops_primary"} else []),
        call("submit_retail_plans", {"primary": [] if outcome == "repair_drops_primary" else [{"name": RETURN, **draft}],
                                      "fallback": [{"name": step["name"], **step["args"]} for step in fallback]}, "plans"),
        call("choose_retail_plan", {"index": 0 if outcome == "unsafe_selection" else 1}, "review"),
        call("stage_reviewed_action", {}, "stage-first"),
        *([call("get_order_details", {"order_id": OTHER_ORDER}, "new-read")] if outcome == "revise" else []),
        (call(RETURN, OTHER, "stage-other") if outcome == "revise" else call("stage_reviewed_action", {}, "stage-other")),
        AIMessage(content="The two return requests were recorded."),
    ], max_model_calls_per_turn=7 if outcome == "repair_budget" else 10,
        counterfactual_team=True, return_receipt_response=True)

    async def run():
        thread = "two-returns"
        result = await worker.run_turn(thread, {"kind": "message", "text":
            "My email is mia.garcia2723@example.com. Return everything in both my orders to the other order's "
            "payment method. If that is not permitted, explain why and return each to its original payment method instead."}, config)
        if outcome in {"unsafe_selection", "repair_budget", "repair_drops_primary"}:
            assert result["status"] == "failed"
            assert worker.environment.pending_proposal(thread) is None
            assert worker.environment.get_order(thread, FIRST_ORDER)["status"] == "delivered"
            assert result["usage"]["team_model_calls"] == (1 if outcome == "repair_budget" else 2)
            return
        assert result["status"] == "needs_confirmation" and result["request"]["args"] == FIRST
        assert result["usage"]["team_model_calls"] == (3 if outcome == "repair_plan" else 2)
        if outcome == "repair_plan":
            roles = result["usage"]["counterfactual"]["roles"]
            assert [role["role"] for role in roles] == ["planner", "planner_repair", "verifier"]
            assert "payment_method_id" in json.loads(roles[1]["input"][-1]["data"]["content"])["validation_errors"][0]
        assert result["usage"]["counterfactual"]["selected_index"] == 1
        assert [plan["feasible"] for plan in result["usage"]["counterfactual"]["simulations"]] == [False, True]
        assert len(model.inputs) == (8 if outcome == "repair_plan" else 7)
        assert len(model.inputs[-1]) == 2
        assert json.loads(model.inputs[-1][-1].content) == {"operation": RETURN, "order_id": FIRST_ORDER}
        assert [bound["function"]["name"] for bound in model.bound_tools] == ["stage_reviewed_action"]
        first_id = result["request"]["proposal_id"]
        assert worker.environment.receipt_for_proposal(thread, first_id) is None
        if outcome == "revise":
            revised = await worker.run_turn(thread, {"kind": "message", "text":
                f"Return only the mouse from {OTHER_ORDER} to its original payment method."}, config)
            assert revised["status"] == "needs_confirmation" and revised["request"]["args"] == OTHER
            assert revised["request"]["proposal_id"] != first_id
            stale = await worker.run_turn(thread, {"kind": "confirmation", "proposal_id": first_id, "accepted": True}, config)
            assert stale["failure_reason"] == "INVALID_CONFIRMATION"
            assert worker.environment.get_order(thread, FIRST_ORDER)["status"] == "delivered"
            return
        resumed_config = {key: value for key, value in config.items() if key != "counterfactual_team"}
        second = await worker.run_turn(thread, {"kind": "confirmation", "proposal_id": first_id, "accepted": True}, resumed_config)
        assert second["status"] == "needs_confirmation" and second["request"]["args"] == OTHER
        assert second["request"]["proposal_id"] != first_id
        assert worker.environment.get_order(thread, OTHER_ORDER)["status"] == "delivered"
        final = await worker.run_turn(thread, {"kind": "confirmation", "proposal_id": second["request"]["proposal_id"],
                                              "accepted": True}, resumed_config)
        assert final["status"] == "answered"
        assert all(order in final["text"] for order in (FIRST_ORDER, OTHER_ORDER))
        assert "Payment method should be the original payment method" in final["text"]
        assert worker.environment.get_order(thread, OTHER_ORDER)["status"] == "return requested"

    asyncio.run(run())
