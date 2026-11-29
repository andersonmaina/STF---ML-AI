"""
Central Log Bus for Strategy Finder.
Provides a thread-safe publish/subscribe event bus for structured logging,
row counts, execution stage durations, and pipeline transparency.
Zero UI dependencies.
"""

import sys
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional
import threading


class LogLevel(str, Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


@dataclass
class LogEvent:
    timestamp: datetime
    level: LogLevel
    stage: str
    message: str
    row_count: Optional[int] = None
    elapsed_sec: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "level": self.level.value,
            "stage": self.stage,
            "message": self.message,
            "row_count": self.row_count,
            "elapsed_sec": self.elapsed_sec,
            "metadata": self.metadata,
        }

    def format_line(self) -> str:
        ts = self.timestamp.strftime("%Y-%m-%d %H:%M:%S")
        prefix = f"[{ts}] [{self.level.value:<5}] [{self.stage}] {self.message}"
        details = []
        if self.row_count is not None:
            details.append(f"rows={self.row_count}")
        if self.elapsed_sec is not None:
            details.append(f"time={self.elapsed_sec:.3f}s")
        if details:
            return f"{prefix} ({', '.join(details)})"
        return prefix


class LogBus:
    """Thread-safe publish/subscribe logger bus."""

    def __init__(self, console_output: bool = True, default_level: LogLevel = LogLevel.INFO):
        self._lock = threading.RLock()
        self._subscribers: List[Callable[[LogEvent], None]] = []
        self._history: List[LogEvent] = []
        self._console_output = console_output
        self._default_level = default_level

    def subscribe(self, callback: Callable[[LogEvent], None]) -> None:
        """Register a callback that receives every LogEvent."""
        with self._lock:
            if callback not in self._subscribers:
                self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[LogEvent], None]) -> None:
        """Unregister a subscriber."""
        with self._lock:
            if callback in self._subscribers:
                self._subscribers.remove(callback)

    def publish(self, event: LogEvent) -> None:
        """Distribute an event to history and all subscribers."""
        with self._lock:
            self._history.append(event)
            if self._console_output:
                print(event.format_line(), flush=True)
            for sub in list(self._subscribers):
                try:
                    sub(event)
                except Exception as exc:
                    print(f"[LogBus Error] Subscriber failed: {exc}", file=sys.stderr)

    def log(
        self,
        stage: str,
        message: str,
        level: LogLevel = LogLevel.INFO,
        row_count: Optional[int] = None,
        elapsed_sec: Optional[float] = None,
        **metadata: Any,
    ) -> LogEvent:
        """Convenience method to construct and publish an event."""
        event = LogEvent(
            timestamp=datetime.now(timezone.utc),
            level=level,
            stage=stage,
            message=message,
            row_count=row_count,
            elapsed_sec=elapsed_sec,
            metadata=metadata,
        )
        self.publish(event)
        return event

    def get_history(
        self,
        stage: Optional[str] = None,
        min_level: Optional[LogLevel] = None,
        limit: Optional[int] = None,
    ) -> List[LogEvent]:
        """Query log history with optional filtering."""
        with self._lock:
            events = list(self._history)

        if stage:
            events = [e for e in events if e.stage == stage]

        level_order = {LogLevel.DEBUG: 0, LogLevel.INFO: 1, LogLevel.WARNING: 2, LogLevel.ERROR: 3}
        if min_level:
            min_val = level_order[min_level]
            events = [e for e in events if level_order[e.level] >= min_val]

        if limit:
            events = events[-limit:]

        return events

    def clear(self) -> None:
        with self._lock:
            self._history.clear()


# Default singleton instance for convenience
log_bus = LogBus(console_output=True)
