"""Authenticated retail tool dispatcher with durable user confirmation."""

import hashlib
import json
import time
import uuid
from pathlib import Path

from retailflow.storage import Storage
from retailflow.tools import ADDRESS_TOOLS, IDENTITY_TOOLS, SCHEMAS, WRITE_TOOLS, invoke, valid_arguments
from retailflow.upstream.data_model import RetailDB
from retailflow.upstream.paths import RETAIL_DB_PATH


PROPOSAL_TTL_SECONDS = 900


class PreExecutionTemporaryFailure(Exception):
    """The tool did not start, so a read may be retried with identical arguments."""


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _result(code, message):
    return {"ok": False, "code": code, "message": message}


def _business_error(exc):
    message = str(exc)
    return _result("NOT_FOUND" if "not found" in message.lower() else "POLICY_DENIED", message)


def _merge_model_changes(raw, before, after):
    """Apply actual model changes without inserting unchanged schema defaults into raw JSON."""
    for key in before.keys() - after.keys():
        raw.pop(key, None)
    for key, value in after.items():
        if key in before and before[key] == value:
            continue
        if isinstance(value, dict) and isinstance(before.get(key), dict) and isinstance(raw.get(key), dict):
            _merge_model_changes(raw[key], before[key], value)
        else:
            raw[key] = value


class RetailEnvironment:
    def __init__(self, store_path: Path = Path("runtime/business.sqlite")):
        self.store_path = Path(store_path)
        self.storage = Storage(self.store_path)

    def create_session(self, thread_id: str, initial_state_ref: str) -> None:
        source = RETAIL_DB_PATH.read_bytes()
        expected = f"retail-db@{hashlib.sha256(source).hexdigest()}"
        if initial_state_ref != expected:
            raise ValueError("initial state reference does not match fixed retail DB")
        with self.storage.transaction() as db:
            db.execute("INSERT OR IGNORE INTO sessions(thread, business_json) VALUES (?, ?)", (thread_id, source.decode()))

    def _session(self, db, thread_id):
        row = db.execute("SELECT * FROM sessions WHERE thread = ?", (thread_id,)).fetchone()
        if row is None:
            raise KeyError(f"unknown thread: {thread_id}")
        return row

    def get_order(self, thread_id: str, order_id: str) -> dict:
        with self.storage.transaction() as db:
            business = json.loads(self._session(db, thread_id)["business_json"])
        return business["orders"][order_id]

    def state_hash(self, thread_id: str) -> str:
        with self.storage.transaction() as db:
            business = json.loads(self._session(db, thread_id)["business_json"])
        return hashlib.sha256(_json(business).encode()).hexdigest()

    def load_session(self, thread_id: str) -> dict:
        with self.storage.transaction() as db:
            row = db.execute("SELECT * FROM sessions WHERE thread = ?", (thread_id,)).fetchone()
            receipt = db.execute("SELECT name, result_json FROM receipts WHERE thread = ? ORDER BY rowid DESC LIMIT 1",
                                 (thread_id,)).fetchone()
        if row is None:
            return {}
        business = json.loads(row["business_json"])
        target = business["orders"].get(row["target_order_id"], {})
        return {"business": business, "user_id": row["user_id"],
                "target_order_id": row["target_order_id"],
                "target_order_status": target.get("status"),
                "pending_action": self.pending_proposal(thread_id),
                "last_receipt": {"name": receipt["name"], "result": json.loads(receipt["result_json"])} if receipt else None}

    def receipt_for_proposal(self, thread_id: str, proposal_id: str):
        with self.storage.transaction() as db:
            row = db.execute("SELECT name, args_json, result_json FROM receipts WHERE thread = ? AND "
                             "json_extract(result_json, '$.proposal_id') = ?", (thread_id, proposal_id)).fetchone()
        return {"name": row["name"], "args": json.loads(row["args_json"]), "result": json.loads(row["result_json"])} if row else None

    def pending_proposal(self, thread_id: str):
        with self.storage.transaction() as db:
            pending = self._session(db, thread_id)["pending_json"]
            proposal = json.loads(pending) if pending else None
            if proposal and time.time() - proposal["created_at"] > PROPOSAL_TTL_SECONDS:
                db.execute("UPDATE sessions SET pending_json = NULL WHERE thread = ?", (thread_id,))
                return None
            return proposal

    def invalidate_pending(self, thread_id: str) -> None:
        with self.storage.transaction() as db:
            row = self._session(db, thread_id)
            pending = json.loads(row["pending_json"]) if row["pending_json"] else None
            if pending:
                db.execute("UPDATE sessions SET pending_json = NULL, target_order_id = NULL WHERE thread = ?", (thread_id,))

    def confirm_action(self, thread_id: str, proposal_id: str, accepted: bool) -> dict:
        if type(accepted) is not bool:
            return _result("INVALID_CONFIRMATION", "Confirmation must be an explicit yes or no.")
        with self.storage.transaction() as db:
            row = self._session(db, thread_id)
            pending = json.loads(row["pending_json"]) if row["pending_json"] else None
            if not pending or pending["proposal_id"] != proposal_id:
                return _result("INVALID_CONFIRMATION", "Proposal does not match this session.")
            if time.time() - pending["created_at"] > PROPOSAL_TTL_SECONDS:
                db.execute("UPDATE sessions SET pending_json = NULL WHERE thread = ?", (thread_id,))
                return _result("INVALID_CONFIRMATION", "Proposal expired; request a new confirmation.")
            if not accepted:
                db.execute("UPDATE sessions SET pending_json = NULL WHERE thread = ?", (thread_id,))
                return {"ok": True, "code": "DECLINED"}
            pending["confirmed"] = True
            db.execute("UPDATE sessions SET pending_json = ? WHERE thread = ?", (_json(pending), thread_id))
            return {"ok": True, "code": "CONFIRMED"}

    def stage_account_address(self, thread_id: str, args: dict) -> dict:
        """Preview and stage an account address change without executing a pending write."""
        return self._dispatch_tool(thread_id, "modify_user_address", args, proposal_only=True)

    def stage_cancellation(self, thread_id: str, args: dict) -> dict:
        """Preview a cancellation without executing a pending write."""
        return self._dispatch_tool(thread_id, "cancel_pending_order", args, proposal_only=True)

    def stage_reviewed_action(self, thread_id: str, name: str, args: dict) -> dict:
        """Create a proposal from an application-approved recipe."""
        if name not in WRITE_TOOLS:
            return _result("INVALID_ARGUMENT", "A reviewed proposal must be a retail write action.")
        return self._dispatch_tool(thread_id, name, args, proposal_only=True)

    def dispatch_tool(self, thread_id: str, name: str, args: dict) -> dict:
        return self._dispatch_tool(thread_id, name, args)

    def _dispatch_tool(self, thread_id: str, name: str, args: dict, *, proposal_only=False) -> dict:
        if name not in SCHEMAS:
            return _result("UNKNOWN_TOOL", "This tool is outside the fixed retail scope.")
        if not valid_arguments(name, args):
            return _result("INVALID_ARGUMENT", "Arguments do not match the fixed tool schema.")
        arguments = _json(args)
        with self.storage.transaction() as sql:
            row = self._session(sql, thread_id)
            business = json.loads(row["business_json"])
            user_id = row["user_id"]
            pending = json.loads(row["pending_json"]) if row["pending_json"] else None
            if pending and time.time() - pending["created_at"] > PROPOSAL_TTL_SECONDS:
                sql.execute("UPDATE sessions SET pending_json = NULL WHERE thread = ?", (thread_id,))
                pending = None
            if proposal_only and pending:
                return _result("PROPOSAL_ALREADY_PENDING", "Resolve the current proposal before creating another.")
            changed_target = "order_id" in args and pending and args["order_id"] != pending["args"].get("order_id")
            changed_profile = name == "get_user_details" and args["user_id"] != user_id
            changed_write = name in WRITE_TOOLS and pending and (pending["name"] != name or pending["args"] != args)
            if pending and (changed_target or changed_profile or changed_write):
                sql.execute("UPDATE sessions SET pending_json = NULL WHERE thread = ?", (thread_id,))
                pending = None
            if name not in IDENTITY_TOOLS and not user_id:
                return _result("AUTH_REQUIRED", "Locate the user by email or name and ZIP code first.")
            if name in {"get_user_details", "modify_user_address"} and args["user_id"] != user_id:
                return _result("POLICY_DENIED", "Only the authenticated user's profile can be accessed.")
            if "order_id" in args:
                order = business["orders"].get(args["order_id"])
                if order and order["user_id"] != user_id:
                    return _result("POLICY_DENIED", "This order belongs to another user.")
            if name in WRITE_TOOLS and not pending:
                receipt = sql.execute("SELECT result_json FROM receipts WHERE thread = ? AND name = ? AND args_json = ? ORDER BY rowid DESC LIMIT 1",
                                      (thread_id, name, arguments)).fetchone()
                if receipt:
                    previous = json.loads(receipt["result_json"])
                    if name not in ADDRESS_TOOLS:
                        return previous
                    target = order if "order_id" in args else business["users"][user_id]
                    if target and target["address"] == previous["data"]["address"]:
                        return previous
            snapshot = RetailDB.model_validate(business)
            if name in WRITE_TOOLS:
                if not pending or not pending["confirmed"]:
                    try:
                        preview = invoke(snapshot, name, args)  # Validate on a disposable copy, before proposing.
                    except ValueError as exc:
                        return _business_error(exc)
                    except Exception as exc:
                        return _result("TOOL_ERROR", f"{type(exc).__name__}: {exc}")
                    if not pending:
                        pending = {"proposal_id": uuid.uuid4().hex, "name": name, "args": args, "confirmed": False, "created_at": time.time()}
                        if name in ADDRESS_TOOLS:
                            target = business["orders"][args["order_id"]] if "order_id" in args else business["users"][user_id]
                            pending["display"] = {"old_address": target["address"], "new_address": preview["address"]}
                        else:
                            order = business["orders"][args["order_id"]]
                            selected = args.get("item_ids")
                            pending["display"] = {"items": [{"name": item["name"], "item_id": item["item_id"], "options": item["options"], "price": item["price"]}
                                                              for item in order["items"] if selected is None or item["item_id"] in selected],
                                                  "all_items": [{"name": item["name"], "item_id": item["item_id"], "options": item["options"], "price": item["price"]} for item in order["items"]],
                                                  "original_payment_method_id": order["payment_history"][0]["payment_method_id"]}
                            if name in {"exchange_delivered_order_items", "modify_pending_order_items"}:
                                pairs = []
                                for old_id, new_id in zip(args["item_ids"], args["new_item_ids"]):
                                    old = next(item for item in order["items"] if item["item_id"] == old_id)
                                    new = business["products"][old["product_id"]]["variants"][new_id]
                                    pairs.append({"name": old["name"], "old_item_id": old_id, "new_item_id": new_id,
                                                  "old_options": old["options"], "new_options": new["options"],
                                                  "old_price": old["price"], "new_price": new["price"]})
                                pending["display"].update(exchange_pairs=pairs,
                                    price_difference=round(sum(p["new_price"] - p["old_price"] for p in pairs), 2),
                                    payment_method_id=args["payment_method_id"],
                                    payment_source=business["users"][user_id]["payment_methods"][args["payment_method_id"]]["source"],
                                    settlement_status="not_settled" if name == "exchange_delivered_order_items" else "simulated_payment_recorded_on_commit")
                        sql.execute("UPDATE sessions SET pending_json = ? WHERE thread = ?", (_json(pending), thread_id))
                    return {"ok": False, "code": "CONFIRMATION_REQUIRED", "proposal_id": pending["proposal_id"], "proposal": pending}
                try:
                    completed = RetailDB.model_validate(business)
                    result = invoke(completed, name, args)
                except ValueError as exc:
                    return _business_error(exc)
                except Exception as exc:
                    return _result("TOOL_ERROR", f"{type(exc).__name__}: {exc}")
                response = {"ok": True, "code": "OK", "data": result, "proposal_id": pending["proposal_id"]}
                key = hashlib.sha256(f"{thread_id}:{pending['proposal_id']}:{name}:{arguments}".encode()).hexdigest()
                sql.execute("INSERT INTO receipts(action_key, thread, name, args_json, result_json) VALUES (?, ?, ?, ?, ?)", (key, thread_id, name, arguments, _json(response)))
                _merge_model_changes(business, snapshot.model_dump(mode="json"), completed.model_dump(mode="json"))
                sql.execute("UPDATE sessions SET business_json = ?, pending_json = NULL WHERE thread = ?", (_json(business), thread_id))
                return response
            try:
                result = invoke(snapshot, name, args)
            except PreExecutionTemporaryFailure as exc:
                return _result("TEMPORARY_FAILURE", str(exc))
            except ValueError as exc:
                return _result("NOT_FOUND", str(exc))
            except Exception as exc:
                return _result("TOOL_ERROR", f"{type(exc).__name__}: {exc}")
            if name in IDENTITY_TOOLS:
                if user_id and user_id != result:
                    if pending:
                        sql.execute("UPDATE sessions SET pending_json = NULL WHERE thread = ?", (thread_id,))
                    return _result("POLICY_DENIED", "This session is bound to one user.")
                if not user_id:
                    sql.execute("UPDATE sessions SET user_id = ? WHERE thread = ?", (result, thread_id))
            if name == "get_order_details":
                sql.execute("UPDATE sessions SET target_order_id = ? WHERE thread = ?", (args["order_id"], thread_id))
            return {"ok": True, "code": "OK", "data": result}


def create_session(thread_id: str, initial_state_ref: str) -> None:
    RetailEnvironment().create_session(thread_id, initial_state_ref)


def dispatch_tool(thread_id: str, name: str, args: dict) -> dict:
    return RetailEnvironment().dispatch_tool(thread_id, name, args)


def confirm_action(thread_id: str, proposal_id: str, accepted: bool) -> dict:
    return RetailEnvironment().confirm_action(thread_id, proposal_id, accepted)
