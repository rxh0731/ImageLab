"""记录崩溃前的任务阶段，并用任务编号串联后台与界面日志。"""
from contextvars import ContextVar
from datetime import datetime
import json
import os
import sys
from threading import get_native_id
from time import perf_counter
from uuid import uuid4


current_run = ContextVar("desktop_diagnostic_run", default=None)


class DiagnosticRun:
    """在关键操作前后留下可关联的诊断记录。"""

    def __init__(self, workspace, operation, **details):
        self.id = uuid4().hex[:12]
        self.workspace = workspace
        self.operation = operation
        self.details = details
        self.started = perf_counter()

    def mark(self, phase, **details):
        diagnostic_event(phase, 任务=self.id, 工作区=self.workspace, 操作=self.operation,
                         已耗时秒=round(perf_counter() - self.started, 3), **(self.details | details))


def diagnostic_event(phase, **details):
    """立即写出一条诊断记录，不让日志写入故障打断用户任务。"""
    stream = sys.stderr
    if stream is None:
        return
    record = {"时间": datetime.now().astimezone().isoformat(timespec="milliseconds"),
              "进程": os.getpid(), "线程": get_native_id(), "阶段": phase, **details}
    try:
        print(json.dumps(record, ensure_ascii=False, default=str), file=stream, flush=True)
    except (OSError, ValueError):
        pass


def task_checkpoint(phase, **details):
    """给当前后台任务记录细分阶段。"""
    run = current_run.get()
    if run:
        run.mark(phase, **details)
