"""在无控制台的情况下启动桌面应用并记录诊断日志。"""
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import faulthandler
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import subprocess
import sys
import traceback

from .diagnostics import diagnostic_event

ROOT = Path(__file__).resolve().parent.parent
LOG_FILE = ROOT / "logs" / "imagelab-desktop.log"


def _show_error(message):
    script = ROOT / "start_imagelab.vbs"
    script_host = Path(os.environ["SystemRoot"]) / "System32" / "wscript.exe"
    subprocess.run(
        [str(script_host), str(script), "--show-error"],
        env={**os.environ, "IMAGELAB_START_ERROR": message},
        check=False,
    )


def _run_desktop():
    from .desktop import main

    return main()


def _dependency_versions():
    """在导入桌面组件之前记录相关依赖版本。"""
    versions = {}
    for name in ("PySide6", "shiboken6", "opencv-python", "opencv-python-headless", "numpy", "Pillow"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            continue
    return versions


def main():
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        log = LOG_FILE.open("a", encoding="utf-8", buffering=1)
    except OSError as exc:
        _show_error(f"无法创建启动日志：\n{LOG_FILE}\n\n{exc}")
        return 1
    with log, redirect_stdout(log), redirect_stderr(log):
        print(f"\n[{datetime.now().isoformat(timespec='seconds')}] ImageLab 启动，PID={os.getpid()}", flush=True)
        already_enabled = faulthandler.is_enabled()
        faulthandler.enable(file=log, all_threads=True)
        try:
            diagnostic_event("崩溃记录已启用", Python=sys.version.split()[0], 解释器=sys.executable,
                             依赖=_dependency_versions())
            result = _run_desktop()
            diagnostic_event("桌面事件循环已返回", 退出代码=result)
            return result
        except Exception:
            diagnostic_event("桌面程序异常退出")
            traceback.print_exc()
            log.flush()
            _show_error(f"桌面程序未能正常启动。\n请查看错误日志：\n{LOG_FILE}")
            return 1
        finally:
            # 先解除对当前文件描述符的引用，再关闭日志文件。
            faulthandler.disable()
            if already_enabled and sys.__stderr__ is not None:
                faulthandler.enable(file=sys.__stderr__, all_threads=True)


if __name__ == "__main__":
    raise SystemExit(main())
