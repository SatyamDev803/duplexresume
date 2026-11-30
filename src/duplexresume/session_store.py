"""In-memory store of saved sessions, with a time limit and a size limit.

The server runs one session at a time, so the store is only touched from the event loop
and needs no lock. Disk-tier snapshots own files; the store deletes them whenever their
entry leaves (expired, evicted, replaced or popped), so the snapshot directory never
holds sessions the store has forgotten.
"""

from __future__ import annotations

import re
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from duplexresume.snapshot import Snapshot, snapshot_files

_SESSION_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


def valid_session_id(session_id: str) -> bool:
    """1 to 64 ASCII letters, digits, '-' or '_': safe as a file name, nothing else."""
    return _SESSION_ID.fullmatch(session_id) is not None


@dataclass
class SessionEntry:
    snapshot: Snapshot
    fingerprint: str
    frames_seen: int
    saved_at: float  # wall-clock time of the save, for the metrics log


class SessionStore:
    def __init__(
        self,
        max_sessions: int = 4,
        ttl_s: float = 900.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_sessions < 1:
            raise ValueError("max_sessions must be at least 1")
        self.max_sessions = max_sessions
        self.ttl_s = ttl_s
        self._clock = clock
        # session_id -> (entry, time stored by self._clock); oldest first.
        self._entries: OrderedDict[str, tuple[SessionEntry, float]] = OrderedDict()

    def put(self, session_id: str, entry: SessionEntry) -> list[str]:
        """Store `entry`, replacing any entry with the same ID. Returns the IDs of other
        sessions removed to make room or because they expired."""
        removed = self._drop_expired()
        previous = self._entries.pop(session_id, None)
        if previous is not None:
            keep = set(snapshot_files(entry.snapshot))
            self._delete_files(previous[0], keep=keep)
        while len(self._entries) >= self.max_sessions:
            oldest, (old_entry, _) = self._entries.popitem(last=False)
            self._delete_files(old_entry)
            removed.append(oldest)
        self._entries[session_id] = (entry, self._clock())
        return removed

    def get(self, session_id: str) -> SessionEntry | None:
        """The stored entry, or None if there is none or it has expired."""
        self._drop_expired()
        item = self._entries.get(session_id)
        return None if item is None else item[0]

    def pop(self, session_id: str) -> SessionEntry | None:
        """Remove and return the entry (its disk files are deleted), or None."""
        self._drop_expired()
        item = self._entries.pop(session_id, None)
        if item is None:
            return None
        self._delete_files(item[0])
        return item[0]

    def __len__(self) -> int:
        return len(self._entries)

    def _drop_expired(self) -> list[str]:
        now = self._clock()
        expired = [sid for sid, (_, stored) in self._entries.items() if now - stored > self.ttl_s]
        for sid in expired:
            entry, _ = self._entries.pop(sid)
            self._delete_files(entry)
        return expired

    @staticmethod
    def _delete_files(entry: SessionEntry, keep: set | None = None) -> None:
        for path in snapshot_files(entry.snapshot):
            if keep is None or path not in keep:
                path.unlink(missing_ok=True)
