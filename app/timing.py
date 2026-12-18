"""记录图片处理耗时，供性能比较和问题排查使用。"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from threading import Lock
from functools import wraps
from time import perf_counter


ROOT = Path(__file__).resolve().parent.parent
TIMING_LOG = ROOT / "logs" / "处理耗时.log"
_LOCK = Lock()


def time_page_stage(stage):
    """为单字导出和缩略图记录独立耗时，失败也保留记录。"""
    def decorate(function):
        @wraps(function)
        def measured(image, record, *args, **kwargs):
            started = perf_counter()
            state = "完成"
            try:
                return function(image, record, *args, **kwargs)
            except BaseException:
                state = "未完成"
                raise
            finally:
                write_timing(stage, record.get("source"), perf_counter() - started, status=state,
                             字数=len(record.get("regions", ())))
        return measured
    return decorate


def write_timing(stage: str, source, elapsed: float, *, algorithm="", status="完成", detail="", **extra) -> None:
    """追加一条图片处理耗时记录。"""
    record = {
        "时间": datetime.now().isoformat(timespec="seconds"),
        "图片": str(Path(source)) if source else "",
        "步骤": stage,
        "算法": algorithm,
        "耗时秒": round(float(elapsed), 3),
        "状态": status,
        "说明": detail,
        **extra,
    }
    try:
        TIMING_LOG.parent.mkdir(parents=True, exist_ok=True)
        with _LOCK, TIMING_LOG.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except OSError:
        pass
