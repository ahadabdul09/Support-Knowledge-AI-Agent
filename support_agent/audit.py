from datetime import datetime, timezone
import json
from pathlib import Path
import threading
from typing import Any


class RequestLogger:
    """Append operational metadata without storing customer prompts or answers."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()

    def log(self, event: dict[str, Any]) -> None:
        record = {"timestamp": datetime.now(timezone.utc).isoformat(), **event}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self.path.open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(record, sort_keys=True) + "\n")
