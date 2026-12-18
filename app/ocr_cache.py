"""按模型版本及完整归一化批次持久缓存原始识别结果，不保存图像或人工校对。"""
import hashlib
import json
from pathlib import Path
import sqlite3


class OCRDiskCache:
    """缓存不可用时退回正常推理，不影响字库和已保存的识别结果。"""

    def __init__(self, path, namespace, max_entries=50000):
        self.path = Path(path)
        self.namespace = json.dumps(namespace, ensure_ascii=True, separators=(",", ":"))
        self.max_entries = max_entries
        self._connection = None
        self._disabled = False
        self._writes = 0

    def _connect(self):
        if self._disabled:
            return None
        if self._connection is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(self.path, timeout=.2, check_same_thread=False)
            try:
                connection.execute("PRAGMA journal_mode=WAL")
                connection.execute("PRAGMA synchronous=NORMAL")
                connection.execute("CREATE TABLE IF NOT EXISTS predictions "
                                   "(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            except Exception:
                connection.close()
                raise
            self._connection = connection
        return self._connection

    def _key(self, digest, shape):
        return hashlib.sha256(self.namespace.encode() + repr(tuple(shape)).encode() + digest).hexdigest()

    @staticmethod
    def _valid(value, count):
        return (isinstance(value, (list, tuple)) and len(value) == count
                and all(isinstance(item, (list, tuple)) and len(item) == 2
                        and isinstance(item[0], str) and len(item[0]) <= 256
                        and isinstance(item[1], (int, float)) and 0 <= item[1] <= 1
                        for item in value))

    def _unavailable(self, error):
        from .diagnostics import task_checkpoint
        task_checkpoint("识别缓存不可用，继续正常推理", 原因=str(error))
        try:
            self.close()
        except sqlite3.Error:
            pass
        self._disabled = True

    def get(self, digest, shape):
        try:
            connection = self._connect()
            if connection is None:
                return None
            row = connection.execute("SELECT value FROM predictions WHERE key=?",
                                     (self._key(digest, shape),)).fetchone()
            if row:
                value = json.loads(row[0])
                if self._valid(value, shape[0]):
                    return [tuple(item) for item in value]
        except (OSError, sqlite3.Error, ValueError, TypeError) as error:
            self._unavailable(error)
        return None

    def put(self, digest, shape, predictions):
        if not self._valid(predictions, shape[0]):
            return
        try:
            connection = self._connect()
            if connection is None:
                return
            with connection:
                connection.execute("INSERT OR REPLACE INTO predictions(key,value) VALUES (?,?)",
                                   (self._key(digest, shape), json.dumps(predictions, ensure_ascii=True)))
                # 定期按插入顺序淘汰，避免每次识别都扫描缓存表。
                if self._writes % 128 == 0:
                    connection.execute("DELETE FROM predictions WHERE rowid IN "
                                       "(SELECT rowid FROM predictions ORDER BY rowid DESC LIMIT -1 OFFSET ?)",
                                       (self.max_entries,))
            self._writes += 1
        except (OSError, sqlite3.Error, ValueError, TypeError) as error:
            self._unavailable(error)

    def close(self):
        if self._connection is not None:
            self._connection.close()
            self._connection = None
