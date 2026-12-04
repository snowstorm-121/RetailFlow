"""SQLite transaction boundary for a session's business snapshot and receipts."""

import asyncio
import hashlib
import sqlite3
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path


class Storage:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.transaction() as db:
            db.execute("CREATE TABLE IF NOT EXISTS sessions (thread TEXT PRIMARY KEY, business_json TEXT NOT NULL, user_id TEXT, pending_json TEXT)")
            if "target_order_id" not in {row[1] for row in db.execute("PRAGMA table_info(sessions)")}:
                db.execute("ALTER TABLE sessions ADD COLUMN target_order_id TEXT")
            db.execute("CREATE TABLE IF NOT EXISTS receipts (action_key TEXT PRIMARY KEY, thread TEXT NOT NULL, name TEXT NOT NULL, args_json TEXT NOT NULL, result_json TEXT NOT NULL)")
            # Address changes can repeat after a newer confirmed change.
            db.execute("DROP INDEX IF EXISTS receipt_lookup")
            db.execute("CREATE INDEX IF NOT EXISTS receipt_by_arguments ON receipts(thread, name, args_json)")
            db.execute("CREATE TABLE IF NOT EXISTS conversations (thread TEXT PRIMARY KEY, messages_json TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS runtime_state (thread TEXT PRIMARY KEY, metadata_json TEXT NOT NULL)")

    @asynccontextmanager
    async def turn_lock(self, thread: str):
        """Serialize model turns for one session, including separate CLI processes."""
        import fcntl

        path = self.path.resolve()
        directory = path.with_name(path.name + ".turn-locks")
        directory.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(thread.encode()).hexdigest()
        with (directory / key).open("ab") as lock:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    await asyncio.sleep(0.05)
            yield

    @contextmanager
    def transaction(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        try:
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()
