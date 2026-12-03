"""限量、线程安全地缓存不可变的单字去杂结果。"""
from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock


@dataclass(frozen=True)
class CleanupDecision:
    alpha: bytes | None
    uncertain: bool


class CharacterCleanupCache:
    def __init__(self, max_bytes=32 * 1024 * 1024, max_entries=256):
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self._entries = OrderedDict()
        self._lock = RLock()
        self.clear()

    def clear(self):
        with self._lock:
            self._entries.clear()
            self._bytes = 0
            self._hits = self._misses = 0

    def get(self, key):
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None
            self._hits += 1
            self._entries.move_to_end(key)
            return entry

    @staticmethod
    def _size(entry):
        return 256 + len(entry.alpha or b"")

    def put(self, key, entry):
        size = self._size(entry)
        if size > self.max_bytes or self.max_entries <= 0:
            return
        with self._lock:
            previous = self._entries.pop(key, None)
            if previous is not None:
                self._bytes -= self._size(previous)
            self._entries[key] = entry
            self._bytes += size
            while self._bytes > self.max_bytes or len(self._entries) > self.max_entries:
                _, removed = self._entries.popitem(last=False)
                self._bytes -= self._size(removed)

    def info(self):
        with self._lock:
            return {"entries": len(self._entries), "bytes": self._bytes,
                    "hits": self._hits, "misses": self._misses}


CLEANUP_CACHE = CharacterCleanupCache()
