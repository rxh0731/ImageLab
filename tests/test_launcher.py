import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from app import launcher


class DesktopLauncherTests(unittest.TestCase):
    def test_windowless_startup_has_writable_output_and_preserves_unicode_log(self):
        with TemporaryDirectory() as temporary:
            log = Path(temporary) / "logs" / "desktop.log"
            def run():
                self.assertIsNotNone(sys.stdout)
                self.assertIsNotNone(sys.stderr)
                print("启动完成")
                print("诊断信息", file=sys.stderr)
                return 0
            # 使用 pythonw 启动时，通常没有标准输出和标准错误流。
            with patch.object(launcher, "LOG_FILE", log), patch.object(launcher, "_run_desktop", side_effect=run), \
                 patch.object(launcher, "_show_error") as error, \
                 patch.object(sys, "stdout", None), patch.object(sys, "stderr", None):
                self.assertEqual(launcher.main(), 0)
                self.assertIsNone(sys.stdout)
                self.assertIsNone(sys.stderr)
            error.assert_not_called()
            self.assertIn("启动完成", log.read_text(encoding="utf-8"))
            self.assertIn("诊断信息", log.read_text(encoding="utf-8"))

    def test_import_failure_is_logged_and_reported_instead_of_disappearing(self):
        with TemporaryDirectory() as temporary:
            log = Path(temporary) / "desktop.log"
            with patch.object(launcher, "LOG_FILE", log), \
                 patch.object(launcher, "_run_desktop", side_effect=ImportError("缺少桌面依赖")), \
                 patch.object(launcher, "_show_error") as error:
                self.assertEqual(launcher.main(), 1)
            error.assert_called_once()
            self.assertIn(str(log), error.call_args.args[0])
            self.assertIn("ImportError: 缺少桌面依赖", log.read_text(encoding="utf-8"))

    def test_log_directory_failure_reports_error_before_starting_app(self):
        with TemporaryDirectory() as temporary:
            blocked = Path(temporary) / "not-a-directory"
            blocked.write_text("file", encoding="utf-8")
            with patch.object(launcher, "LOG_FILE", blocked / "desktop.log"), \
                 patch.object(launcher, "_run_desktop") as run, \
                 patch.object(launcher, "_show_error") as error:
                self.assertEqual(launcher.main(), 1)
            run.assert_not_called()
            self.assertIn("无法创建启动日志", error.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
