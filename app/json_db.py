"""Simple atomic JSON file database replacing SQLAlchemy and Alembic."""

import asyncio
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class JsonDB:
    """Async-safe JSON file store for users, documents, and chat sessions."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()
        if not self.path.exists():
            self._write_sync({"users": [], "documents": [], "sessions": []})

    def _read_sync(self) -> dict[str, list[dict[str, Any]]]:
        if not self.path.exists():
            return {"users": [], "documents": [], "sessions": []}
        data = json.loads(self.path.read_text(encoding="utf-8"))
        return {
            "users": list(data.get("users", [])),
            "documents": list(data.get("documents", [])),
            "sessions": list(data.get("sessions", [])),
        }

    def _write_sync(self, data: dict[str, list[dict[str, Any]]]) -> None:
        tmp_path = self.path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.path)

    async def read(self) -> dict[str, list[dict[str, Any]]]:
        async with self._lock:
            return await asyncio.to_thread(self._read_sync)

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[dict[str, list[dict[str, Any]]]]:
        async with self._lock:
            data = await asyncio.to_thread(self._read_sync)
            yield data
            await asyncio.to_thread(self._write_sync, data)

    async def check_ready(self) -> tuple[bool, str]:
        try:
            await self.read()
            return True, "json"
        except Exception as exc:
            return False, type(exc).__name__
