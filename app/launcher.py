"""在无控制台的情况下启动桌面应用并记录诊断日志。"""
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import os
from pathlib import Path
import subprocess
import traceback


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


def main():
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        log = LOG_FILE.open("a", encoding="utf-8", buffering=1)
    except OSError as exc:
        _show_error(f"无法创建启动日志：\n{LOG_FILE}\n\n{exc}")
        return 1
    with log, redirect_stdout(log), redirect_stderr(log):
        print(f"\n[{datetime.now().isoformat(timespec='seconds')}] ImageLab 启动")
        try:
            return _run_desktop()
        except Exception:
            traceback.print_exc()
            log.flush()
            _show_error(f"桌面程序未能正常启动。\n请查看错误日志：\n{LOG_FILE}")
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
