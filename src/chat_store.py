from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from .config import DATA_DIR


class ChatStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or DATA_DIR / "chat29.json"
        self.lock = threading.RLock()

    def load(self) -> list[dict[str, Any]]:
        with self.lock:
            if not self.path.exists():
                return []
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return []
            messages = data.get("messages", []) if isinstance(data, dict) else []
            return messages if isinstance(messages, list) else []

    def append(self, message: dict[str, Any]) -> None:
        with self.lock:
            messages = self.load()
            messages.append(message)
            self._write(messages)

    def clear(self) -> None:
        with self.lock:
            self.path.unlink(missing_ok=True)

    def _write(self, messages: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps({"messages": messages}, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)


store = ChatStore()

