import os
import re
import sqlite3
import stat
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from .settings import MEMORY_DIRECTORY


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


class LocalMemoryStore:
    def __init__(self, directory: Path = MEMORY_DIRECTORY) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.directory, stat.S_IRWXU)
        except OSError:
            pass

        self.database_path = self.directory / "nova_memory.sqlite3"
        self.connection = sqlite3.connect(
            str(self.database_path),
            check_same_thread=False,
        )
        self.connection.row_factory = sqlite3.Row
        try:
            os.chmod(self.database_path, stat.S_IRUSR | stat.S_IWUSR)
        except OSError:
            pass
        self._initialize()
        self.session_id: str | None = None

    def close(self) -> None:
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback) -> None:
        self.close()

    def _initialize(self) -> None:
        self.connection.executescript(
            """
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = FULL;
            PRAGMA foreign_keys = ON;

            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                started_at TEXT NOT NULL,
                ended_at TEXT
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                language TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'general',
                source TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(key)
            );

            CREATE TABLE IF NOT EXISTS memory_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id INTEGER,
                key TEXT NOT NULL,
                old_value TEXT,
                new_value TEXT NOT NULL,
                changed_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_messages_session
                ON messages(session_id, created_at);
            CREATE INDEX IF NOT EXISTS idx_memories_key
                ON memories(key);
            CREATE INDEX IF NOT EXISTS idx_memories_updated
                ON memories(updated_at);

            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'application',
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS provider_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                provider TEXT NOT NULL,
                prompt TEXT NOT NULL,
                outcome TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE SET NULL
            );
            """
        )
        self.connection.commit()

    def start_session(self) -> str:
        session_id = str(uuid.uuid4())
        self.connection.execute(
            "INSERT INTO sessions (id, started_at) VALUES (?, ?)",
            (session_id, _utcnow()),
        )
        self.connection.commit()
        self.session_id = session_id
        return session_id

    def end_session(self) -> None:
        if self.session_id:
            self.connection.execute(
                "UPDATE sessions SET ended_at = ? WHERE id = ?",
                (_utcnow(), self.session_id),
            )
            self.connection.commit()

    def set_setting(
        self,
        key: str,
        value: str,
        category: str = "application",
    ) -> None:
        key = " ".join(key.strip().lower().split())
        value = " ".join(value.split())
        if not key or not value:
            return
        self.connection.execute(
            """
            INSERT INTO settings (key, value, category, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                category = excluded.category,
                updated_at = excluded.updated_at
            """,
            (key, value, category, _utcnow()),
        )
        self.connection.commit()

    def get_setting(self, key: str, default: str = "") -> str:
        row = self.connection.execute(
            "SELECT value FROM settings WHERE key = ?",
            (" ".join(key.strip().lower().split()),),
        ).fetchone()
        return row["value"] if row else default

    def list_settings(self) -> list[sqlite3.Row]:
        return self.connection.execute(
            """
            SELECT key, value, category, updated_at
            FROM settings
            ORDER BY updated_at DESC
            """
        ).fetchall()

    def add_message(
        self,
        role: str,
        content: str,
        language: str | None = None,
        session_id: str | None = None,
    ) -> int:
        content = content.strip()
        if not content:
            return 0
        if session_id is None:
            session_id = self.session_id
        if session_id is None:
            session_id = self.start_session()
        cursor = self.connection.execute(
            """
            INSERT INTO messages (session_id, role, content, language, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (session_id, role, content, language, _utcnow()),
        )
        self.connection.commit()
        return int(cursor.lastrowid)

    def upsert_memory(
        self,
        key: str,
        value: str,
        category: str = "general",
        source: str | None = None,
    ) -> int:
        key = " ".join(key.casefold().split())
        value = " ".join(value.split())
        if not key or not value:
            return 0
        now = _utcnow()
        existing = self.connection.execute(
            "SELECT id, value FROM memories WHERE key = ?",
            (key,),
        ).fetchone()

        if existing:
            memory_id = int(existing["id"])
            if existing["value"].strip() != value:
                self.connection.execute(
                    """
                    UPDATE memories
                    SET value = ?, category = ?, source = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (value, category, source, now, memory_id),
                )
                self.connection.execute(
                    """
                    INSERT INTO memory_history
                        (memory_id, key, old_value, new_value, changed_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (memory_id, key, existing["value"], value, now),
                )
        else:
            cursor = self.connection.execute(
                """
                INSERT INTO memories
                    (key, value, category, source, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (key, value, category, source, now, now),
            )
            memory_id = int(cursor.lastrowid)
        self.connection.commit()
        return memory_id

    def extract_and_store(self, text: str) -> list[dict]:
        text = text.strip()
        if not text:
            return []
        created: list[dict] = []
        lower = text.casefold()

        patterns = (
            (
                r"(?:remember that|remember this)\s*[:\-]?\s*(.+)",
                "instruction",
                "remembered",
            ),
            (
                r"(?:my name is|call me)\s+(.+)",
                "preference",
                "name",
            ),
            (
                r"(?:i prefer|i like)\s+(.+)",
                "preference",
                "preference",
            ),
            (
                r"(?:my preferred|preferred)\s+([^ ]+)\s+(?:is|=)\s*(.+)",
                "preference",
                "preferred",
            ),
            (
                r"(?:i am working on|my project is|project)\s*[:\-]?\s*(.+)",
                "project",
                "project",
            ),
            (
                r"(?:my instruction is|always)\s*[:\-]?\s*(.+)",
                "instruction",
                "instruction",
            ),
            (
                r"(?:setting|configure)\s+([a-z][\w -]*)\s*(?:to|=)\s*(.+)",
                "setting",
                "setting",
            ),
        )

        for pattern, category, default_key in patterns:
            match = re.search(pattern, lower)
            if not match:
                continue
            if default_key == "preference" and len(match.groups()) == 2:
                key = "preference " + match.group(1).strip()
                value = match.group(2).strip()
            elif default_key == "setting" and len(match.groups()) == 2:
                key = "setting " + match.group(1).strip()
                value = match.group(2).strip()
            elif default_key == "preferred" and len(match.groups()) == 2:
                key = "preferred " + match.group(1).strip()
                value = match.group(2).strip()
            elif default_key == "name":
                value = match.group(1).strip()
                key = "name"
            else:
                value = match.group(1).strip()
                key = default_key
            memory_id = self.upsert_memory(
                key,
                value,
                category,
                "automatic",
            )
            created.append(
                {
                    "id": memory_id,
                    "key": key,
                    "value": value,
                    "category": category,
                }
            )
            break
        return created

    def log_provider(
        self,
        provider: str,
        prompt: str,
        outcome: str,
        session_id: str | None = None,
    ) -> int:
        if session_id is None:
            session_id = self.session_id
        cursor = self.connection.execute(
            """
            INSERT INTO provider_logs
                (session_id, provider, prompt, outcome, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (session_id, provider, prompt.strip(), outcome, _utcnow()),
        )
        self.connection.commit()
        return int(cursor.lastrowid)

    def recent_messages(self, limit: int = 12) -> list[sqlite3.Row]:
        return self.connection.execute(
            """
            SELECT role, content, created_at
            FROM messages
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    def list_memories(self, limit: int = 100) -> list[sqlite3.Row]:
        return self.connection.execute(
            """
            SELECT id, key, value, category, source, created_at, updated_at
            FROM memories
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    def search_memories(self, query: str, limit: int = 20) -> list[sqlite3.Row]:
        terms = [
            term
            for term in re.findall(r"[a-z0-9]+", query.casefold())
            if len(term) >= 2
        ]
        if not terms:
            return []
        sql = (
            "SELECT id, key, value, category, source, created_at, updated_at "
            "FROM memories WHERE "
        )
        conditions = []
        parameters: list[str] = []
        for term in terms:
            conditions.append(
                "(LOWER(key) LIKE ? OR LOWER(value) LIKE ? "
                "OR LOWER(category) LIKE ?)"
            )
            pattern = f"%{term}%"
            parameters.extend((pattern, pattern, pattern))
        sql += " AND ".join(conditions)
        sql += " ORDER BY updated_at DESC LIMIT ?"
        parameters.append(str(limit))
        return self.connection.execute(sql, parameters).fetchall()

    def get_memory(self, memory_id: int) -> sqlite3.Row | None:
        return self.connection.execute(
            "SELECT * FROM memories WHERE id = ?",
            (memory_id,),
        ).fetchone()

    def update_memory(self, memory_id: int, value: str) -> bool:
        existing = self.get_memory(memory_id)
        if existing is None:
            return False
        value = " ".join(value.split())
        if not value:
            return False
        now = _utcnow()
        self.connection.execute(
            "UPDATE memories SET value = ?, updated_at = ? WHERE id = ?",
            (value, now, memory_id),
        )
        self.connection.execute(
            """
            INSERT INTO memory_history
                (memory_id, key, old_value, new_value, changed_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (memory_id, existing["key"], existing["value"], value, now),
        )
        self.connection.commit()
        return True

    def delete_memory(self, memory_id: int) -> bool:
        cursor = self.connection.execute(
            "DELETE FROM memories WHERE id = ?",
            (memory_id,),
        )
        self.connection.execute(
            "DELETE FROM memory_history WHERE memory_id = ?",
            (memory_id,),
        )
        self.connection.commit()
        return cursor.rowcount > 0

    def delete_matching_memories(self, query: str) -> int:
        matches = self.search_memories(query, limit=100)
        for memory in matches:
            self.delete_memory(int(memory["id"]))
        return len(matches)

    def clear_all_memories(self) -> int:
        cursor = self.connection.execute("DELETE FROM memories")
        self.connection.execute("DELETE FROM memory_history")
        self.connection.commit()
        return cursor.rowcount

    def list_messages(self, limit: int = 100) -> list[sqlite3.Row]:
        return self.connection.execute(
            """
            SELECT id, session_id, role, content, language, created_at
            FROM messages
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    def relevant_context(self, query: str = "", limit: int = 10) -> list[sqlite3.Row]:
        if query:
            matched = self.search_memories(query, limit=limit)
            if matched:
                return list(matched)
        return self.list_memories(limit=limit)

    def context_text(self, query: str = "", limit: int = 10) -> str:
        memories = self.relevant_context(query=query, limit=limit)
        lines = []
        if memories:
            lines.append("Saved memories:")
            lines.extend(
                f"- {memory['key']}: {memory['value']}"
                for memory in memories
            )
        recent = list(reversed(self.recent_messages(limit=6)))
        if recent:
            lines.append("Recent conversation:")
            lines.extend(
                f"- {message['role']}: {message['content']}"
                for message in recent
            )
        return "\n".join(lines)

    def export_json(self) -> dict:
        return {
            "exported_at": _utcnow(),
            "sessions": [
                dict(row)
                for row in self.connection.execute(
                    "SELECT id, started_at, ended_at FROM sessions "
                    "ORDER BY started_at"
                )
            ],
            "messages": [
                dict(row)
                for row in self.connection.execute(
                    "SELECT id, session_id, role, content, language, created_at "
                    "FROM messages ORDER BY created_at"
                )
            ],
            "memories": [dict(row) for row in self.list_memories(limit=10000)],
            "settings": [dict(row) for row in self.list_settings()],
            "provider_logs": [
                dict(row)
                for row in self.connection.execute(
                    "SELECT id, session_id, provider, prompt, outcome, created_at "
                    "FROM provider_logs ORDER BY created_at"
                )
            ],
        }
