import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
import unittest
from unittest.mock import patch

from PIL import Image
from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QFont, QFontDatabase, QImage, QKeyEvent, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (QApplication, QAbstractScrollArea, QComboBox, QDialogButtonBox,
                              QCheckBox, QLabel, QLineEdit, QPushButton, QScrollArea, QSpinBox, QWidget,
                              QMessageBox)

from app import desktop, library_project, library_ui
from app.baseline_v1 import segmentation as baseline_segmentation
from app.character_project import fingerprint, load_record, save_record, sync_exports
from app.library_project import ALGORITHMS, LibraryProject, algorithm_parameters
from app.segmentation import CharacterRegion
from app.widgets import PageJumpSpinBox


class WorkspaceLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        if Path("C:/Windows/Fonts/msyh.ttc").exists():
            QFontDatabase.addApplicationFont("C:/Windows/Fonts/msyh.ttc")
        cls.app.setFont(QFont("Microsoft YaHei", 9))

    def setUp(self):
        temp = TemporaryDirectory(prefix="imagelab_layout_")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.addCleanup(patch.stopall)
        patch.object(desktop, "PREVIEW_CACHE", self.root / "cache").start()
        patch.object(desktop, "TEMPLATES", self.root / "templates").start()
        self.window = desktop.MainWindow()
        self.window.project_home.libraries = self.root / "字库"
        self.addCleanup(self.window.close)
        self.workspace = self.window.character_workspace
        self.workspace.output_root = self.root / "characters"
        self.workspace.source_root = self.root
        self.workspace.files = [self.root / f"字帖{i:03d}.png" for i in (1, 2)]
        self.records = []
        for source in self.workspace.files:
            with Image.new("RGBA", (240, 200)) as image:
                image.paste((30, 40, 50, 255), (15, 15, 45 + len(self.records), 65))
                image.save(source, dpi=(300, 300))
            regions = [CharacterRegion(10 + (i % 6) * 35, 10 + (i // 6) * 70,
                30, 60, "未识别" if i % 3 == 0 else "字", "待校对" if i % 3 == 0 else "已确认")
                for i in range(12)]
            record = {"version": 1, "source": str(source.resolve()), "fingerprint": fingerprint(source),
                      "size": [240, 200], "dpi": [300, 300], "dpi_missing": False,
                      "reading_order": "vertical_rl", "regions": [asdict(r) for r in regions],
                      "exports": {}, "analyzed": True}
            save_record(self.workspace.output_root, record)
            self.workspace.records[record["source"]] = record
            self.records.append(record)
        self.workspace._show_page(Image.open(self.workspace.files[0]).convert("RGBA"), self.records[0], 0)
        self.workspace.refresh_navigation()

    def test_all_page_jump_controls_share_the_cleanup_style(self):
        controls = (self.window.jump_spin, self.workspace.jump_spin,
                    self.window.algorithm_adjustment.sample_jump)
        for control in controls:
            with self.subTest(control=control):
                self.assertIsInstance(control, PageJumpSpinBox)
                self.assertEqual(control.size().toTuple(), (106, 36))
                self.assertEqual(control.property("pageJump"), True)
                self.assertIn("::up-button", control.styleSheet())
                self.assertIn("::down-button", control.styleSheet())

    def wait(self):
        started = time.monotonic()
        while self.workspace.busy():
            self.app.processEvents()
            QTest.qWait(5)
            if self.workspace.busy() and time.monotonic() - started > 15:
                self.fail("Character task did not finish")
        self.app.processEvents()

    def tearDown(self):
        self.workspace.pending_table.commit_editor()
        self.workspace._review_drafts.clear()
        self.workspace.page_dirty = False

    def test_qt_default_input_menu_and_dialog_buttons_are_chinese(self):
        translator = desktop.install_qt_chinese(self.app)
        try:
            field = QLineEdit("經")
            menu = field.createStandardContextMenu()
            labels = [action.text() for action in menu.actions() if not action.isSeparator()]
            for command in ("剪切", "复制", "粘贴", "删除", "全选"):
                self.assertTrue(any(command in label for label in labels), labels)
            standard = QDialogButtonBox.StandardButton
            box = QDialogButtonBox(standard.Ok | standard.Cancel)
            self.assertEqual({button.text() for button in box.buttons()}, {"确定", "取消"})
        finally:
            self.app.removeTranslator(translator)
            translator.deleteLater()

    def test_project_home_shows_three_default_algorithms_and_library_counts(self):
        home = self.window.project_home
        home.libraries = self.root / "字库"
        bindings = {stage: {"algorithm": next(iter(algorithms)), "template": "模板", "params": {}}
                    for stage, algorithms in ALGORITHMS.items()}
        spec = {"format": "png", "dpi": 300, "width": 600, "height": 900}
        project = LibraryProject.create(home.libraries, "测试字库", self.root, False,
                                        spec, bindings, lambda *_: None)
        for source, record in zip(project.originals, self.records):
            page = project.result_path(source)
            page.write_bytes(source.read_bytes())
            save_record(project.characters, {**record, "source": str(page), "fingerprint": fingerprint(page)})

        self.window.resize(1280, 720)
        self.window.show()
        self.window.show_library_home()
        if home._statistics_task:
            self.assertTrue(home._statistics_task.wait(5000))
        self.app.processEvents()
        table = home.table
        self.assertEqual([table.horizontalHeaderItem(col).text() for col in range(table.columnCount())],
                         ["字库名称", "默认抠图算法", "默认分字算法", "默认文字识别",
                          "原图", "已初始化", "已提取", "总单字数", "操作"])
        self.assertEqual([table.item(0, col).text() for col in range(home.ACTION_COLUMN)],
                         ["测试字库", "抠图算法-谢福平手书", "分字算法-谢福平手书",
                          "PP-OCRv6 Medium", "2", "2", "2", "24"])
        buttons = {widget.text() for widget in self.window.findChildren(QPushButton) if widget.isVisible()}
        self.assertTrue({"新建字库", "进入字库添加", "修改", "删除"}.issubset(buttons))
        self.assertFalse({"字库项目", "字库添加", "处理方案", "返回首页"} & buttons)
        self.assertFalse(table.horizontalScrollBar().isVisible())
        cards = [control.parentWidget() for control in
                 (home.stage_buttons[2], home.duplicate_button, home.stage_buttons[4])]
        self.assertEqual([frame.objectName() for frame in cards], ["libraryCard"] * 3)
        self.assertEqual(len({frame.y() for frame in cards}), 1)
        self.assertLess(cards[0].x(), cards[1].x())
        self.assertLess(cards[1].x(), cards[2].x())
        self.assertTrue(home.duplicate_button.isEnabled())
        self.assertEqual(self.window.size().toTuple(), (1280, 720))
        with patch.object(self.window, "open_library_stage") as open_stage:
            home.duplicate_button.click()
        open_stage.assert_called_once_with(home.selected(), 4)

        self.window.workspace_stack.setCurrentIndex(0)
        back = next(widget for widget in self.window.findChildren(QPushButton) if widget.text() == "返回首页")
        self.assertTrue(back.isVisible())
        QTest.mouseClick(back, Qt.MouseButton.LeftButton)
        self.assertIs(self.window.workspace_stack.currentWidget(), home)
        self.assertFalse(back.isVisible())

        home.duplicate_button.click()
        page = self.window.library_duplicate
        self.assertIs(self.window.workspace_stack.currentWidget(), page)
        deadline = time.monotonic() + 5
        while page.task and time.monotonic() < deadline:
            QTest.qWait(10)
        self.assertIsNone(page.task)
        visible_buttons = [widget for widget in self.window.findChildren(QPushButton)
                           if widget.isVisible() and widget.text() == "返回首页"]
        self.assertEqual(visible_buttons, [back])
        visible_labels = [label.text().strip() for label in self.window.findChildren(QLabel) if label.isVisible()]
        self.assertEqual(visible_labels.count("重复字形检查"), 1)
        self.assertEqual([text for text in visible_labels if text.endswith(project.name)], [f"·  {project.name}"])
        QTest.mouseClick(back, Qt.MouseButton.LeftButton)
        self.assertIs(self.window.workspace_stack.currentWidget(), home)

    def test_project_row_actions_target_the_clicked_library(self):
        home = self.window.project_home
        home.libraries = self.root / "字库"
        bindings = {stage: {"algorithm": next(iter(algorithms)), "template": "自定义模板", "params": {"saved": True}}
                    for stage, algorithms in ALGORITHMS.items()}
        spec = {"format": "png", "dpi": 300, "width": 600, "height": 900}
        first, second = (LibraryProject.create(home.libraries, name, self.root, False, spec, bindings, lambda *_: None)
                         for name in ("甲字库", "乙字库"))
        self.window.show_library_home()

        def action(project, name):
            row = next(i for i, item in enumerate(home.projects) if item.directory == project.directory)
            return next(widget for widget in home.table.cellWidget(row, home.ACTION_COLUMN).findChildren(QPushButton)
                        if widget.text() == name)

        def save_changes():
            dialog = self.app.activeModalWidget()
            dialog.name.setText("已修改")
            dialog.dpi.setValue(450)
            algorithm = dialog.algorithms["characters"]
            algorithm.setCurrentIndex(1)
            next(widget for widget in dialog.findChildren(QPushButton) if widget.text() == "保存修改").click()

        home.table.selectRow(home.projects.index(next(item for item in home.projects if item.directory == first.directory)))
        QTimer.singleShot(0, save_changes)
        action(second, "修改").click()
        self.assertEqual(LibraryProject(first.directory).name, "甲字库")
        updated = LibraryProject(second.directory)
        self.assertEqual(updated.name, "已修改")
        self.assertEqual(updated.spec["dpi"], 450)
        self.assertEqual(updated.data["bindings"]["characters"]["algorithm"], "characters-taishan-v1")
        self.assertEqual(updated.data["bindings"]["characters"]["params"],
                         algorithm_parameters("characters", "characters-taishan-v1"))
        self.assertEqual(updated.originals, second.originals)

        with patch.object(desktop, "ask_message", return_value=False), patch("app.library_ui.QFile") as trash:
            action(second, "删除").click()
            trash.assert_not_called()

        with patch.object(desktop, "ask_message", return_value=True), patch("app.library_ui.QFile") as trash:
            def move():
                second.directory.rename(self.root / "模拟回收站")
                return True

            trash.return_value.moveToTrash.side_effect = move
            action(second, "删除").click()
            trash.assert_called_once_with(str(second.directory))
        self.assertEqual([project.name for project in home.projects], ["甲字库"])

    def test_algorithm_workbench_aligns_downsampled_result_after_reset(self):
        self.window.resize(1550, 760)
        self.window.show()
        self.window.show_algorithm_adjustment()
        page = self.window.algorithm_adjustment
        original, result = page.views
        self.assertEqual(page.choose_button.text(), "浏览")
        self.assertFalse(page.reset_button.icon().isNull())
        self.assertEqual(page.reset_button.text(), "")
        self.assertEqual(page.reset_button.accessibleName(), "重置视图")
        self.assertIs(page.original_view.parentWidget(), page.original_title.parentWidget())
        self.assertGreater(page.original_view.parentWidget().geometry().left(),
                           page.result_view.parentWidget().geometry().left())
        self.assertIsNone(page.original_title.parentWidget().findChild(QCheckBox))
        source = self.root / "原始样图.png"
        with Image.new("RGB", (600, 1800), "white") as image:
            image.save(source, dpi=(150, 150))

        def wait_for_preview():
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                self.app.processEvents()
                if (page.trial_worker is None and not page.high_res_timer.isActive()
                        and not any(view._loaders for view in page.views)):
                    return
                time.sleep(.005)
            self.fail(page.status.text())

        def cleanup(_, output, *args, **kwargs):
            output.mkdir()
            with Image.new("RGBA", (200, 600)) as image:
                image.save(output / source.name)
            return {"enhanced": source.name}

        def assert_aligned():
            self.assertEqual(original.zoom, result.zoom)
            self.assertEqual(original.pan, result.pan)
            self.assertEqual(original._image_rect().size(), result._image_rect().size())

        with patch.object(page, "_write_timing_log", return_value=0):
            page.load_sample(source)
            wait_for_preview()
            original.zoom_at(QPointF(120, 180), 120)
            before = original.zoom, QPointF(original.pan)
            self.assertNotEqual(before[1], QPointF())
            with patch("app.algorithm_workspace.algorithm") as algorithm:
                algorithm.return_value.process_image.side_effect = cleanup
                page.run_buttons["cleanup"].click()
                wait_for_preview()
            self.assertEqual((original.zoom, original.pan), before)
            self.assertEqual(result.source_size, (200, 600))
            assert_aligned()

            result.zoom_at(QPointF(150, 200), 120)
            assert_aligned()
            page.reset_button.click()
            wait_for_preview()
            assert_aligned()
            self.assertEqual(original.pan, QPointF())
            self.assertAlmostEqual(original.zoom, min(view.fit_scale() for view in page.views))

    def test_algorithm_workbench_hides_title_and_released_alt_wheel_pans(self):
        self.window.resize(1550, 760)
        self.window.show()
        self.window.show_library_home()
        title = self.window.findChild(QLabel, "title")
        self.assertFalse(title.isVisible())
        self.window.show_algorithm_adjustment()
        self.app.processEvents()
        page = self.window.algorithm_adjustment
        self.assertFalse(title.isVisible())
        original, result = page.views
        image = QImage(240, 320, QImage.Format.Format_RGB32)
        image.fill(Qt.GlobalColor.white)
        original.set_preview_image(image)
        result.set_preview_image(image)
        point = QPointF(original.rect().center())

        def wheel(angle, modifiers=Qt.KeyboardModifier.NoModifier):
            event = QWheelEvent(point, original.mapToGlobal(point), QPoint(), angle,
                                Qt.MouseButton.NoButton, modifiers, Qt.ScrollPhase.NoScrollPhase, False)
            self.app.sendEvent(original, event)

        with patch("app.widgets.sys", platform="win32"), patch("app.widgets.ctypes") as native:
            key_state = native.windll.user32.GetAsyncKeyState
            key_state.return_value = 0x8000
            self.app.sendEvent(original, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Alt,
                                                  Qt.KeyboardModifier.AltModifier))
            initial_zoom = original.zoom
            wheel(QPoint(0, 120))
            self.assertGreater(original.zoom, initial_zoom)
            zoom, pan = original.zoom, QPointF(original.pan)
            # 没有收到松键事件，系统只报告曾经按下，滚轮消息仍带有过期的 Alt。
            key_state.return_value = 1
            wheel(QPoint(0, 120), Qt.KeyboardModifier.AltModifier)
            wheel(QPoint(120, 0))
            self.assertEqual((original.zoom, result.zoom), (zoom, zoom))
            self.assertEqual(original.pan - pan, QPointF(-96, 96))
            self.assertEqual(original.pan, result.pan)

        self.window.show_library_home()
        self.assertFalse(title.isVisible())

    def test_algorithm_sample_directory_requires_explicit_scan(self):
        self.window.show_algorithm_adjustment()
        page = self.window.algorithm_adjustment
        samples = self.root / "样图"
        nested = samples / "子目录"
        nested.mkdir(parents=True)
        first, second = samples / "1.png", nested / "2.png"
        for path in (first, second):
            with Image.new("RGB", (12, 12), "white") as image:
                image.save(path)

        def browse(directory, accepted=True):
            def exec_dialog(dialog):
                self.assertFalse(any(option.text() == "遍历子目录"
                                     for option in dialog.findChildren(QCheckBox)))
                return int(accepted)

            with patch.object(desktop.QFileDialog, "exec", exec_dialog), \
                    patch.object(desktop.QFileDialog, "selectedFiles", return_value=[str(directory)]):
                page.choose_button.click()

        def scan():
            page.scan_button.click()
            self.assertEqual(page.active, "scan")
            self.assertFalse(page.scan_button.isEnabled())
            deadline = time.monotonic() + 10
            while page.trial_worker and time.monotonic() < deadline:
                QTest.qWait(5)
            self.assertIsNone(page.trial_worker, page.status.text())

        self.assertTrue(page.sample_path.isReadOnly())
        self.assertFalse(page.sample_recursive.isChecked())
        self.assertFalse(page.scan_button.isEnabled())
        browse(samples, accepted=False)
        self.assertEqual(page.sample_path.text(), "")
        browse(samples)
        self.assertEqual(page.sample_path.text(), str(samples))
        self.assertTrue(page.scan_button.isEnabled())
        self.assertIsNone(page.trial_worker)
        self.assertEqual(page.sample_files, [])
        self.assertFalse(page.run_buttons["cleanup"].isEnabled())

        with patch.object(page, "_write_timing_log", return_value=0):
            scan()
            self.assertEqual(page.sample_files, [first])
            self.assertEqual(page.sample, first)
            self.assertIsNone(page.cleaned)
            self.assertTrue(page.run_buttons["cleanup"].isEnabled())
            browse(nested, accepted=False)
            self.assertEqual(page.sample, first)

            page.sample_recursive.click()
            self.assertIsNone(page.sample)
            self.assertTrue(page.original_view.pixmap.isNull())
            self.assertEqual(page.sample_page_label.text(), "0 / 0")
            self.assertFalse(page.run_buttons["cleanup"].isEnabled())
            scan()
            self.assertEqual(page.sample_files, [first, second])
            self.assertEqual(page.sample, first)
            self.assertEqual(page.sample_page_label.text(), "1 / 2")

            browse(nested)
            self.assertEqual(page.sample_path.text(), str(nested))
            self.assertEqual(page.sample_files, [])
            self.assertIsNone(page.trial_worker)
            scan()
            self.assertEqual(page.sample, second)

    def test_algorithm_sample_navigation_layout_and_direct_jump(self):
        self.window.resize(1280, 720)
        self.window.show()
        self.window.show_algorithm_adjustment()
        page = self.window.algorithm_adjustment
        self.app.processEvents()
        preview = page.reset_button.parentWidget()
        selection = page.choose_button.parentWidget()
        sidebar = selection.parentWidget()
        scroll = sidebar.findChild(QScrollArea)
        self.assertIsNotNone(scroll)
        self.assertTrue(all(scroll.isAncestorOf(panel) for panel in page.panels.values()))
        title = selection.findChild(QLabel, "libraryHeading")
        self.assertEqual(title.text(), "样图选择")
        self.assertLess(selection.geometry().bottom(), scroll.geometry().top())
        self.assertEqual(selection.geometry().top(), sidebar.rect().top())
        selection_left = selection.mapTo(sidebar, selection.rect().topLeft()).x()
        selection_right = selection.mapTo(sidebar, selection.rect().topRight()).x()
        for stage in page.panels.values():
            self.assertEqual(selection_left, stage.mapTo(sidebar, stage.rect().topLeft()).x())
            self.assertEqual(selection_right, stage.mapTo(sidebar, stage.rect().topRight()).x())
        self.assertLess(title.geometry().bottom(), page.sample_path.geometry().top())
        self.assertLess(page.sample_path.geometry().right(), page.choose_button.geometry().left())
        self.assertLess(page.sample_path.geometry().bottom(), page.sample_recursive.geometry().top())
        self.assertLess(page.sample_recursive.geometry().bottom(), page.scan_button.geometry().top())
        self.assertEqual(page.preview_frame.geometry().left() - page.sidebar_frame.geometry().right(), 5)
        return_home = next(control for control in self.window.findChildren(QPushButton)
                           if control.text() == "返回首页" and control.isVisible())
        return_right = return_home.mapTo(self.window, QPoint()).x() + return_home.width()
        preview_right = page.preview_frame.mapTo(self.window, QPoint()).x() + page.preview_frame.width()
        self.assertEqual(preview_right, return_right)
        self.assertEqual(page.sidebar_frame.mapTo(page, QPoint()).y(), 0)
        self.assertEqual(page.sidebar_frame.objectName(), self.window.cleanup_project_sidebar.objectName())
        self.assertEqual(page.sidebar_frame.width(), self.window.cleanup_project_sidebar.width())
        self.assertEqual(page.preview_frame.objectName(), self.window.cleanup_preview.objectName())
        cleanup_title = self.window.preview_splitter.widget(1).findChild(QLabel, "previewLabel")
        self.assertEqual(page.original_title.styleSheet(), cleanup_title.styleSheet())
        self.assertEqual(page.result_title.styleSheet(), cleanup_title.styleSheet())
        self.assertAlmostEqual(*page.preview_splitter.sizes(), delta=1)
        self.assertIs(page.sidebar_frame.parentWidget(), page)
        self.assertIs(page.preview_frame.parentWidget(), page)
        self.assertTrue(page.sidebar_frame.rect().contains(
            page.sidebar_frame.layout().itemAt(0).widget().geometry()))
        self.assertTrue(page.preview_frame.rect().contains(
            page.preview_frame.layout().itemAt(0).widget().geometry()))
        self.assertTrue(page.choose_button.isVisible())
        controls = (page.reset_button, page.previous_sample_button,
                    page.next_sample_button, page.sample_page_label, page.sample_jump)
        centers = [control.mapTo(preview, control.rect().center()) for control in controls]
        self.assertEqual(sorted(point.x() for point in centers), [point.x() for point in centers])
        self.assertLessEqual(max(point.y() for point in centers) - min(point.y() for point in centers), 1)
        self.assertAlmostEqual(centers[0].x(), preview.rect().center().x(), delta=1)
        self.assertEqual(self.window.size().toTuple(), (1280, 720))
        self.assertEqual(page.sample_page_label.text(), "0 / 0")
        self.assertFalse(page.sample_jump.isEnabled())

        for width, height in ((1280, 720), (1920, 1009), (1280, 720)):
            self.window.resize(width, height)
            self.app.processEvents()
            self.assertEqual(page.sample_selection.width(), page.settings_viewport.width())
            for stage in page.panels.values():
                self.assertEqual(page.sample_selection.width(), stage.width())

        samples = self.root / "翻页样图"
        samples.mkdir()
        for index in range(1, 5):
            with Image.new("RGB", (24, 18), "white") as image:
                image.save(samples / f"{index}.png")

        def wait_for_sample(index):
            deadline = time.monotonic() + 10
            while page.trial_worker and time.monotonic() < deadline:
                QTest.qWait(5)
            self.assertIsNone(page.trial_worker, page.status.text())
            self.assertEqual(page.sample, samples / f"{index}.png")
            self.assertEqual(page.original_filename.text(), f"{index}.png")
            self.assertEqual(page.sample_page_label.text(), f"{index} / 4")
            self.assertEqual(page.sample_jump.value(), index)

        with patch.object(page, "_write_timing_log", return_value=0):
            page.set_sample_directory(samples)
            page.scan_button.click()
            self.assertFalse(page.sample_jump.isEnabled())
            wait_for_sample(1)
            self.assertEqual(page.sample_jump.maximum(), 4)
            self.assertFalse(page.previous_sample_button.isEnabled())
            self.assertTrue(page.sample_jump.isEnabled())
            editor = page.sample_jump.lineEdit()
            editor.setFocus()
            editor.selectAll()
            QTest.keyClicks(editor, "3")
            QTest.keyClick(editor, Qt.Key.Key_Return)
            wait_for_sample(3)
            page.next_sample_button.click()
            wait_for_sample(4)
            self.assertFalse(page.next_sample_button.isEnabled())
            page.previous_sample_button.click()
            wait_for_sample(3)

        empty = self.root / "空样图目录"
        empty.mkdir()
        page.set_sample_directory(empty)
        with patch.object(page, "_write_timing_log", return_value=0):
            page.scan_button.click()
            deadline = time.monotonic() + 10
            while page.trial_worker and time.monotonic() < deadline:
                QTest.qWait(5)
            self.assertIsNone(page.trial_worker)
        self.assertIn("没有可读取的图片", page.status.text())
        self.assertEqual(page.sample_page_label.text(), "0 / 0")
        self.assertTrue(all(not control.isEnabled() for control in
                            (page.previous_sample_button, page.next_sample_button, page.sample_jump)))

    def test_new_library_section_order_and_import_actions(self):
        self.window.project_home.libraries = self.root / "字库"
        self.window.resize(1280, 720)
        self.window.show()
        self.window.show_algorithm_adjustment()
        self.app.processEvents()
        reference = self.window.algorithm_adjustment
        return_home = next(control for control in self.window.findChildren(QPushButton)
                           if control.text() == "返回首页" and control.isVisible())

        def bounds(widget):
            return widget.rect().translated(widget.mapTo(self.window, QPoint()))

        reference_top_left = bounds(reference.sidebar_frame).topLeft()
        reference_top_right = bounds(reference.preview_frame).topRight()
        reference_gap = bounds(reference.preview_frame).left() - bounds(reference.sidebar_frame).right() - 1
        return_home.click()

        page = self.window.project_home.import_page

        def assert_frame_alignment(title):
            left, right = bounds(page.left), bounds(page.table.parentWidget())
            heading = next(label for label in self.window.findChildren(QLabel, "libraryHeading")
                           if label.isVisible() and label.text() == title)
            self.assertEqual(left.topLeft(), reference_top_left)
            self.assertEqual(right.topRight(), reference_top_right)
            self.assertEqual(left.left(), bounds(heading).left())
            self.assertEqual(right.right(), bounds(return_home).right())
            middle = bounds(page.comparison_panel)
            self.assertEqual(middle.left() - left.right() - 1, reference_gap)
            self.assertEqual(right.left() - middle.right() - 1, reference_gap)
            self.assertEqual(left.top(), middle.top())
            self.assertEqual(middle.top(), right.top())
            self.assertTrue(page.progress.isHidden())
            page.progress.show()
            page.update_progress(50, "正在扫描原图")
            self.app.processEvents()
            bar, message = bounds(page.progress), bounds(page.note)
            self.assertEqual(bar.left(), left.left())
            self.assertEqual(bar.right(), right.right())
            self.assertEqual(message.center(), bar.center())
            self.assertEqual(page.note.alignment(), Qt.AlignmentFlag.AlignCenter)
            self.assertEqual(page.progress.value(), 50)
            page.progress.hide()

        self.window.project_home.open_import()
        self.app.processEvents()
        assert_frame_alignment("新建字库")
        form = page.form
        headings = [form.layout().itemAt(i).widget() for i in range(form.layout().count())]
        headings = [widget for widget in headings if isinstance(widget, QLabel)
                    and widget.objectName() == "libraryHeading"]
        self.assertEqual([label.text() for label in headings], ["字库规格", "算法选择", "导入原图"])
        ordered_controls = (headings[0], form.name, form.white, headings[1],
                            *form.algorithms.values(), headings[2], form.source,
                            form.recursive, page.scan_button)
        for upper, lower in zip(ordered_controls, ordered_controls[1:]):
            self.assertLess(upper.geometry().bottom(), lower.geometry().top(),
                            (upper, lower))
        self.assertEqual(page.scan_button.geometry().center().y(), page.action.geometry().center().y())
        self.assertTrue(all(control.isVisible() for control in (*ordered_controls, page.action)))
        self.assertEqual(self.window.size().toTuple(), (1280, 720))
        self.assertTrue(form.import_actions.indexOf(page.scan_button) >= 0)
        self.assertTrue(form.import_actions.indexOf(page.action) >= 0)
        self.assertIs(page.scan_button.parentWidget(), form)
        self.assertIs(page.action.parentWidget(), form)
        self.assertLess(form.layout().indexOf(form.recursive),
                        next(i for i in range(form.layout().count())
                             if form.layout().itemAt(i).layout() is form.import_actions))
        top = page.filter.parentWidget().layout().itemAt(0).layout()
        self.assertGreater(top.indexOf(page.filter), top.indexOf(top.itemAt(0).widget()))
        self.assertIs(page.filter.parentWidget(), page.table.parentWidget())
        new_source_position = form.source.mapTo(page, form.source.rect().topLeft())
        self.window.project_home.open_import(LibraryProject.create(
            self.root / "字库", "测试字库", self.root, False,
            {"width": 180, "height": 220, "dpi": 300, "format": "png"},
            {stage: {"algorithm": identity, "template": name, "params": algorithm_parameters(stage, identity)}
             for stage, entries in ALGORITHMS.items()
             for identity, (name, _) in list(entries.items())[:1]}, lambda *_: None))
        self.app.processEvents()
        assert_frame_alignment("字库添加")
        form = page.form
        self.assertEqual([label.text() for label in form.findChildren(QLabel, "libraryHeading")],
                         ["字库规格", "算法选择", "导入原图"])
        self.assertEqual(form.name.text(), "测试字库")
        self.assertEqual(form.dpi.value(), 300)
        self.assertEqual([field.value() for field in form.pixels], [180, 220])
        self.assertTrue(all(field.isReadOnly() for field in (form.name, form.dpi, *form.pixels, *form.mm)))
        self.assertTrue(all(not control.isEnabled() for control in
                            (form.format, form.white, *form.algorithms.values())))
        self.assertEqual(form.selected_algorithms(),
                         {stage: binding["algorithm"] for stage, binding in page.project.data["bindings"].items()})
        self.assertEqual(form.source.mapTo(page, form.source.rect().topLeft()), new_source_position)
        browse = next(control for control in form.findChildren(QPushButton) if control.text() == "浏览")
        self.assertEqual(browse.geometry().center().y(), form.source.geometry().center().y())
        self.assertLess(form.source.geometry().right(), browse.geometry().left())
        self.assertIs(page.scan_button.parentWidget(), page.form)
        self.assertGreaterEqual(page.form.import_actions.indexOf(page.scan_button), 0)
        self.assertLess(page.form.recursive.geometry().bottom(), page.scan_button.geometry().top())
        self.assertTrue(page.scan_button.isVisible())
        self.assertIs(page.action.parentWidget(), page.form)
        self.assertGreater(page.form.import_actions.indexOf(page.action),
                           page.form.import_actions.indexOf(page.scan_button))
        self.assertEqual(page.scan_button.geometry().center().y(), page.action.geometry().center().y())
        self.assertLess(page.scan_button.geometry().right(), page.action.geometry().left())
        self.assertEqual(page.action.text(), "添加原图")
        self.assertTrue(page.action.isVisible())
        self.assertEqual(page.result_header.indexOf(page.filter), page.result_header.count() - 1)
        self.assertEqual(page.filter.currentText(), "全部图片")
        self.assertTrue(page.filter.isVisible())
        self.assertLess(page.filter.geometry().bottom(), page.table.geometry().top())
        self.window.project_home.open_import()
        self.app.processEvents()
        assert_frame_alignment("新建字库")
        self.assertIs(page.scan_button.parentWidget(), page.form)
        self.assertIs(page.action.parentWidget(), page.form)
        self.assertGreaterEqual(page.result_header.indexOf(page.filter), 0)

    def test_append_originals_keeps_library_settings_and_skips_duplicates(self):
        home = self.window.project_home
        home.libraries = self.root / "字库"
        source = self.root / "初始原图"
        source.mkdir()
        additions = self.root / "新增原图"
        additions.mkdir()
        with Image.new("RGB", (16, 24), "white") as image:
            image.save(source / "原图.png")
            image.save(additions / "重复图.png")
        with Image.new("RGB", (16, 24), "black") as image:
            image.save(additions / "新图.png")
        bindings = {stage: {"algorithm": identity, "template": name,
                            "params": algorithm_parameters(stage, identity)}
                    for stage, entries in ALGORITHMS.items()
                    for identity, (name, _) in list(entries.items())[:1]}
        spec = {"width": 180, "height": 220, "dpi": 300, "format": "png"}
        project = LibraryProject.create(home.libraries, "测试字库", source, False, spec, bindings, lambda *_: None)
        expected_spec, expected_bindings = project.spec, project.data["bindings"]
        home.open_import(project)
        page = home.import_page

        def wait_for_task():
            deadline = time.monotonic() + 10
            while home.task and time.monotonic() < deadline:
                QTest.qWait(5)
            self.assertIsNone(home.task, page.note.text())

        browse = next(control for control in page.form.findChildren(QPushButton) if control.text() == "浏览")
        with patch.object(desktop, "choose_directory", return_value=str(additions)):
            browse.click()
        self.assertEqual(page.form.source.text(), str(additions))
        self.assertFalse(page.action.isEnabled())
        page.scan_button.click()
        wait_for_task()
        self.assertEqual(len(page.scan.available), 1)
        self.assertEqual(len(page.scan.duplicates), 1)
        self.assertEqual(page.action.text(), "添加原图 1 张")
        page.action.click()
        wait_for_task()
        saved = LibraryProject(project.directory)
        self.assertCountEqual([path.name for path in saved.originals], ["原图.png", "新图.png"])
        self.assertEqual(saved.spec, expected_spec)
        self.assertEqual(saved.data["bindings"], expected_bindings)

    def test_import_comparison_previews_share_zoom_and_pan(self):
        self.window.resize(1280, 720)
        self.window.show()
        self.window.project_home.open_import()
        page = self.window.project_home.import_page
        candidate, matched, unique = (self.root / name for name in ("候选.jpg", "匹配.tif", "独有.jpg"))
        with Image.new("RGB", (2100, 1200), (211, 161, 83)) as image:
            exif = image.getexif()
            exif[274] = 6
            image.save(candidate, dpi=(300, 300), exif=exif)
            image.save(matched, dpi=(300, 300), exif=exif)
        with Image.new("RGB", (40, 40), "white") as image:
            image.save(unique)
        page.scan_done(library_project.ImageScan(self.root, [(unique, "摘要")], [(candidate, matched)], []))
        page.show_scan()
        page.filter.setCurrentIndex(1)

        def wait_for(condition):
            deadline = time.monotonic() + 10
            while not condition() and time.monotonic() < deadline:
                QTest.qWait(5)
            self.assertTrue(condition())

        left, right = page.views
        wait_for(lambda: not right.pixmap.isNull() and page.preview_worker is None)
        self.assertEqual(left.source_size, (1200, 2100))
        self.assertEqual(right.source_size, left.source_size)
        self.assertEqual(left.pixmap.size().toTuple(), (600, 1050))
        self.assertEqual(right.pixmap.size().toTuple(), (600, 1050))
        self.assertEqual(left.zoom, right.zoom)

        def wheel(receiver, target, delta, modifiers=Qt.KeyboardModifier.NoModifier):
            center = QPointF(target.rect().center() + QPoint(20, -10))
            global_point = target.mapToGlobal(center)
            event = QWheelEvent(receiver.mapFromGlobal(global_point), global_point, QPoint(), delta,
                                Qt.MouseButton.NoButton, modifiers, Qt.ScrollPhase.NoScrollPhase, False)
            self.app.sendEvent(receiver, event)

        with patch("app.desktop.alt_wheel_is_active", side_effect=lambda event: bool(
                event.modifiers() & Qt.KeyboardModifier.AltModifier)):
            initial_zoom = left.zoom
            wheel(page.table, left, QPoint(0, 120), Qt.KeyboardModifier.AltModifier)
            self.assertAlmostEqual(left.zoom, initial_zoom * 1.15)
            self.assertEqual(left.zoom, right.zoom)
            self.assertEqual(left.pan, right.pan)
            start_pan = QPointF(left.pan)
            wheel(right, right, QPoint(120, -120))
            self.assertEqual(left.pan, start_pan + QPointF(-96, -96))
            self.assertEqual(left.pan, right.pan)

        start = right.rect().center()
        offset = QPoint(22, 14)
        start_pan = QPointF(right.pan)
        right.setFocus()
        QTest.keyPress(right, Qt.Key.Key_Space)
        self.assertEqual(right.cursor().shape(), Qt.CursorShape.OpenHandCursor)
        QTest.mousePress(right, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(right, start + offset)
        QTest.mouseRelease(right, Qt.MouseButton.LeftButton, pos=start + offset)
        QTest.keyRelease(right, Qt.Key.Key_Space)
        self.assertEqual(right.pan, start_pan + QPointF(offset))
        self.assertEqual(left.pan, right.pan)
        self.assertEqual(right.cursor().shape(), Qt.CursorShape.ArrowCursor)
        page.reset_preview_button.click()
        self.assertEqual(left.pan, QPointF())
        self.assertEqual(right.pan, QPointF())
        self.assertEqual(left.zoom, initial_zoom)
        left.zoom_at(QPointF(left.rect().center()), 120)
        left.set_view_state(960, QPointF())
        right.set_view_state(960, QPointF())
        wait_for(lambda: left.pixmap.size().toTuple() == (1200, 2100)
                        and right.pixmap.size().toTuple() == (1200, 2100))

        page.filter.setCurrentIndex(0)
        wait_for(lambda: left.source_size == (40, 40) and page.preview_worker is None)
        self.assertTrue(right.pixmap.isNull())
        self.assertFalse(right._loading_timer.isActive())
        self.assertEqual(right.empty_message, "暂无匹配图片")
        self.assertTrue(page.reset_preview_button.isEnabled())

    def test_library_import_cancels_before_commit_and_disables_cancel_during_commit(self):
        home = self.window.project_home
        home.libraries = self.root / "字库"
        source = self.root / "初始原图"
        additions = self.root / "新增原图"
        nested = additions / "子目录"
        source.mkdir()
        nested.mkdir(parents=True)
        with Image.new("RGB", (16, 24), "white") as image:
            image.save(source / "原图.png")
        added = nested / "新图.png"
        with Image.new("RGB", (16, 24), "black") as image:
            image.save(added)
        bindings = {stage: {"algorithm": next(iter(entries)), "template": "测试",
                            "params": algorithm_parameters(stage, next(iter(entries)))}
                    for stage, entries in ALGORITHMS.items()}
        project = LibraryProject.create(home.libraries, "现有字库", source, False,
                                        {"width": 180, "height": 220, "dpi": 300, "format": "png"},
                                        bindings, lambda *_: None)
        saved_original = project.originals[0]
        metadata = project.metadata / "项目.json"
        saved_metadata = metadata.read_bytes()
        new_library = home.libraries / "新增字库"
        self.window.resize(1280, 720)
        self.window.show()
        page = home.import_page

        def wait_for(condition):
            deadline = time.monotonic() + 5
            while not condition() and time.monotonic() < deadline:
                QTest.qWait(5)
            self.assertTrue(condition(), page.note.text())

        def assert_cancel_button(text):
            self.app.processEvents()
            self.assertEqual(page.cancel_button.text(), text)
            self.assertTrue(page.cancel_button.isVisible())
            self.assertTrue(page.cancel_button.isEnabled())
            self.assertLess(page.progress.geometry().right(), page.cancel_button.x())

        def cancel_when_blocked(target, name, button, text):
            reached, release = Event(), Event()
            original = getattr(target, name)

            def blocked(*args, **kwargs):
                result = original(*args, **kwargs)
                reached.set()
                release.wait(10)
                return result

            with patch.object(target, name, side_effect=blocked):
                button.click()
                try:
                    wait_for(reached.is_set)
                    assert_cancel_button(text)
                    page.cancel_button.click()
                    self.assertFalse(page.cancel_button.isEnabled())
                    self.assertEqual(page.note.text(), "正在取消…")
                finally:
                    release.set()
                wait_for(lambda: home.task is None)
            self.assertTrue(page.cancel_button.isHidden())
            self.assertTrue(page.progress.isHidden())

        for current in (None, project):
            with self.subTest(append=current is not None):
                home.open_import(current)
                if current is None:
                    page.form.name.setText(new_library.name)
                page.form.source.setText(str(additions))
                page.form.recursive.setChecked(True)
                cancel_when_blocked(library_project, "digest_file", page.scan_button, "取消扫描")
                self.assertIn("已取消扫描", page.note.text())
                self.assertIsNone(page.scan)
                self.assertEqual(page.table.rowCount(), 0)
                self.assertFalse(page.action.isEnabled())
                self.assertEqual(page.form.source.text(), str(additions))
                self.assertTrue(page.form.recursive.isChecked())
                page.scan_button.click()
                wait_for(lambda: home.task is None)
                scan = page.scan
                self.assertEqual(len(scan.available), 1)

                cancel_when_blocked(library_project, "copy_originals", page.action, "取消导入")
                self.assertIn("已取消导入", page.note.text())
                self.assertIs(page.scan, scan)
                self.assertTrue(page.action.isEnabled())
                self.assertFalse(new_library.exists())
                self.assertEqual(list(project.original.iterdir()), [saved_original])
                self.assertEqual(metadata.read_bytes(), saved_metadata)
                self.assertEqual(list(home.libraries.glob(".导入-*")), [])
                self.assertEqual(list(project.directory.glob(".添加-*")), [])
                self.assertTrue(added.is_file())

        reached, release = Event(), Event()
        begin = library_ui.LibraryImportTask.begin_commit

        def hold_commit(task):
            begin(task)
            reached.set()
            release.wait(10)

        with patch.object(library_ui.LibraryImportTask, "begin_commit", hold_commit):
            page.action.click()
            try:
                wait_for(lambda: reached.is_set() and not page.cancel_button.isEnabled())
                self.assertTrue(page.cancel_button.isVisible())
                self.assertEqual(page.note.text(), "正在写入字库…")
                self.assertFalse(home.task.request_cancel())
            finally:
                release.set()
            wait_for(lambda: home.task is None)
        self.assertCountEqual([path.name for path in LibraryProject(project.directory).originals],
                              ["原图.png", "子目录.新图.png"])

    def test_algorithm_workbench_requires_order_and_invalidates_dependent_results(self):
        self.window.project_home.libraries = self.root / "字库"
        self.window.show_library_home()
        self.window.resize(1280, 720)
        self.window.show()
        home = self.window.project_home
        next(b for b in home.findChildren(QPushButton) if b.text() == "算法调整").click()
        page = self.window.algorithm_adjustment
        self.assertIs(self.window.workspace_stack.currentWidget(), page)
        self.assertFalse(page.isWindow())

        def availability():
            return [button.isEnabled() for button in page.run_buttons.values()]

        def wait_for_stage():
            deadline = time.monotonic() + 15
            while page.trial_worker and time.monotonic() < deadline:
                self.app.processEvents()
                QTest.qWait(5)
            self.assertIsNone(page.trial_worker, page.status.text())
            self.assertFalse(page.progress.isVisible())

        source = self.root / "算法样图.png"
        with Image.new("RGB", (180, 180), "white") as image:
            image.paste((20, 20, 20), (50, 55, 115, 120))
            image.save(source)
        original = source.read_bytes()
        self.assertEqual(availability(), [False, False, False])
        page.load_sample(source)
        self.assertFalse(page.progress.isVisible())
        self.assertTrue(page.original_view._loading_timer.isActive())
        wait_for_stage()
        self.assertFalse(page.original_view._loading_timer.isActive())
        self.assertEqual(availability(), [True, False, False])

        def recognize(_, regions, **kwargs):
            regions[0].label = "法"
            regions[0].status = "已确认"

        with patch("app.ocr_pipeline.recognize_regions", side_effect=recognize) as ocr:
            page.run_buttons["cleanup"].click()
            self.assertEqual(availability(), [False, False, False])
            wait_for_stage()
            self.assertEqual(availability(), [True, True, False])
            page.run_buttons["characters"].click()
            wait_for_stage()
            self.assertEqual(availability(), [True, True, True])
            self.assertEqual(len(page.regions), 1)
            ocr.assert_not_called()
            page.run_buttons["ocr"].click()
            wait_for_stage()
            ocr.assert_called_once()
        self.assertTrue(page.result_view.recognized)
        self.assertEqual(page.result_view.regions[0].label, "法")
        self.assertEqual(page.regions[0].label, "未识别")
        page.original_view.zoom_at(QPointF(120, 120), 120)
        self.assertEqual(page.result_view.zoom, page.original_view.zoom)
        self.assertEqual(page.result_view.pan, page.original_view.pan)

        page.controls["ocr"]["ocr_threshold"].setValue(.75)
        self.assertFalse(page.result_view.recognized)
        self.assertEqual(availability(), [True, True, True])
        self.assertIn("识别文字", page.status.text())
        page.controls["characters"]["fragment_gap_scale"].setValue(1.1)
        self.assertFalse(page.result_view.regions)
        self.assertEqual(availability(), [True, True, False])
        page.controls["cleanup"]["threshold_bias"].setValue(7)
        self.assertTrue(page.result_view.pixmap.isNull())
        self.assertEqual(availability(), [True, False, False])
        self.assertIn("重新点击", page.status.text())
        temporary = Path(page.temporary.name)
        self.window.show_library_home()
        self.assertFalse(temporary.exists())
        self.assertEqual(source.read_bytes(), original)

    def test_all_pages_fit_1280_720_without_scrolling_or_hidden_actions(self):
        self.window.resize(1280, 720)
        self.window.show()
        for module, tabs, parameters in ((0, self.window.cleanup_pages, self.window.cleanup_parameter_tabs),
                                         (1, self.workspace.pages, self.workspace.parameter_tabs)):
            self.window.workspace_tabs.setCurrentIndex(module)
            for page in range(tabs.count()):
                tabs.setCurrentIndex(page)
                for parameter_page in range(parameters.count()) if page == 1 else [0]:
                    parameters.setCurrentIndex(parameter_page)
                    self.app.processEvents()
                    self.assertEqual(self.window.size().toTuple(), (1280, 720))
                    for widget in self.window.findChildren(QWidget):
                        if not widget.isVisible():
                            continue
                        if isinstance(widget, QAbstractScrollArea):
                            self.assertFalse(widget.verticalScrollBar().isVisible())
                            self.assertFalse(widget.horizontalScrollBar().isVisible())
                        if isinstance(widget, (QPushButton, QLineEdit, QComboBox, QSpinBox)):
                            rect = widget.rect().translated(widget.mapTo(self.window, widget.rect().topLeft()))
                            self.assertTrue(self.window.rect().contains(rect), (module, page, widget.objectName(), rect))
                    buttons = ((self.window.process_button, self.window.export_button, self.window.batch_button)
                               if module == 0 else (self.workspace.analyze_button, self.workspace.export_button,
                                                    self.workspace.batch_button))
                    self.assertTrue(all(button.isVisible() for button in buttons))
                    cancel = self.window.cancel_batch_button if module == 0 else self.workspace.cancel_button
                    self.assertFalse(cancel.isVisible())

    def test_returning_to_character_workbench_does_not_open_extra_window(self):
        self.window.show()
        self.window.workspace_tabs.setCurrentIndex(1)
        self.app.processEvents()
        initial_windows = {widget for widget in self.app.topLevelWidgets() if widget.isVisible()}
        self.assertIn(self.window, initial_windows)

        for index in (1, 0, 2, 0):
            self.workspace.workflow_tabs.setCurrentIndex(index)
            self.app.processEvents()
            self.assertEqual(
                {widget for widget in self.app.topLevelWidgets() if widget.isVisible()},
                initial_windows,
            )

    def open_character_library(self, stage="ocr"):
        bindings = {stage: {"algorithm": identity, "template": name,
                            "params": algorithm_parameters(stage, identity)}
                    for stage, entries in ALGORITHMS.items()
                    for identity, (name, _) in list(entries.items())[:1]}
        project = LibraryProject.create(self.root / "字库", "测试字库", self.root, False,
                                        {"width": 180, "height": 220, "dpi": 300, "format": "png"},
                                        bindings, lambda *_: None)
        for original in project.originals:
            with Image.open(original) as image:
                project.save_initialized(original, image, (300, 300),
                                         project.cleanup_provenance(project.cleanup_parameters()), True)
        self.window.resize(1280, 720)
        self.window.show()
        self.window.open_library_stage(project, 1)
        self.assertTrue(self.workspace.loading_preview._loading_timer.isActive())
        self.assertFalse(self.workspace.bars_widget.isVisible())
        self.wait()
        if stage == "ocr":
            self.workspace.set_workflow_stage("ocr")
        return project

    def save_library_test_record(self, project, record):
        """为识别工作区准备已经提取保存的单字。"""
        with Image.open(record["source"]).convert("RGBA") as image:
            sync_exports(image, record, project.characters, project.character_parameters())
        save_record(project.characters, record)

    def show_library_test_record(self, record):
        """载入已保存的测试字形，使用独立识别界面验证审核交互。"""
        self.save_library_test_record(self.workspace.library, record)
        self.workspace._show_page(Image.open(self.workspace.files[0]).convert("RGBA"), record, 0)

    def fake_character_recognition(self, image, regions, threshold, report, model_id=None, **_options):
        for index, region in enumerate(regions):
            region.label = "法" if index else "字"
            region.recognition_score = .30 if index else .92
            region.status = "待校对" if index else "已确认"
            region.ocr_pending = False

    def test_extraction_preview_actions_share_a_centered_bottom_row(self):
        self.open_character_library("extract")
        panel = self.workspace.panel
        for width, height in ((1280, 720), (1920, 1009), (1280, 720)):
            with self.subTest(width=width, height=height):
                self.window.resize(width, height)
                self.app.processEvents()
                preview = panel.preview.geometry()
                fit = panel.review_fit_button.geometry()
                navigation = self.workspace.nav_widget.geometry()
                buttons = (panel.merge_button, panel.split_button,
                           panel.delete_button, panel.add_button)
                self.assertEqual(self.window.size().toTuple(), (width, height))
                self.assertTrue(self.workspace.file_label.isHidden())
                self.assertEqual(panel.preview_frame.objectName(), "panel")
                self.assertTrue(panel.preview_frame.isAncestorOf(panel.preview))
                self.assertTrue(self.workspace.project_actions.isAncestorOf(self.workspace.analyze_button))
                self.assertTrue(self.workspace.project_actions.isAncestorOf(self.workspace.batch_button))
                self.assertFalse(self.workspace.library_actions.isVisible())
                self.assertAlmostEqual(fit.center().x(), preview.center().x(), delta=1)
                self.assertEqual(navigation.right(), preview.right())
                self.assertLess(fit.right(), navigation.left())
                centers = [fit.center().y(), navigation.center().y()]
                for button in buttons:
                    self.assertTrue(button.isVisible())
                    self.assertGreater(button.geometry().top(), preview.bottom())
                    self.assertLess(button.geometry().right(), fit.left())
                    centers.append(button.geometry().center().y())
                self.assertEqual(buttons[0].geometry().left(), preview.left())
                save = self.workspace.export_button
                self.assertTrue(save.isVisible())
                self.assertTrue(panel.preview_frame.isAncestorOf(save))
                self.assertGreaterEqual(save.geometry().left() - panel.add_button.geometry().right(), 18)
                self.assertLess(save.geometry().right(), fit.left())
                centers.append(save.geometry().center().y())
                self.assertLessEqual(max(centers) - min(centers), 1)

    def test_extraction_state_filter_combines_search_and_navigation(self):
        project = self.open_character_library("extract")
        workspace = self.workspace
        for row, source in enumerate(workspace.files):
            record = {**workspace.record, "source": str(source.resolve()), "fingerprint": fingerprint(source),
                      "analyzed": True,
                      "regions": [asdict(CharacterRegion(15, 15, 30, 50, segmentation_reviewed=bool(row)))],
                      "exports": {}}
            self.save_library_test_record(project, record)
            workspace.records[record["source"]] = record
        workspace.load_page(0)
        self.wait()
        selector = workspace.project_file_filter
        selector.setCurrentIndex(selector.findData("已审核"))
        self.assertTrue(workspace.project_files.item(0).isHidden())
        self.assertFalse(workspace.project_files.item(1).isHidden())
        self.assertEqual(workspace._eligible(), [1])
        workspace.next_button.click()
        self.wait()
        self.assertEqual(workspace.current_index, 1)
        self.assertTrue(workspace.export_button.isVisible())
        self.assertTrue(workspace.panel.preview_frame.isAncestorOf(workspace.export_button))
        workspace.project_file_search.setText("001")
        self.assertEqual(workspace._eligible(), [])
        workspace.project_file_search.clear()
        self.assertEqual(workspace._eligible(), [1])
        selector.setCurrentIndex(selector.findData("待审核"))
        self.assertEqual(workspace._eligible(), [0])
        selector.setCurrentIndex(selector.findData("待提取"))
        self.assertEqual(workspace._eligible(), [])
        workspace.panel.add_button.click()
        selector.setCurrentIndex(selector.findData("未保存"))
        self.assertEqual(workspace._eligible(), [1])
        state = workspace.capture_position()
        self.assertEqual(state["file_filter"], "未保存")

    def test_library_reading_order_is_saved_in_specification(self):
        project = self.open_character_library("extract")
        self.assertNotIn("reading_order", project.spec)
        project.data["bindings"]["characters"]["params"]["reading_order"] = "horizontal_lr"
        legacy = library_ui.CreateLibraryDialog(self.window, project)
        self.addCleanup(legacy.close)
        self.assertEqual(legacy.reading_order.currentData(), "horizontal_lr")
        legacy.reading_order.setCurrentIndex(legacy.reading_order.findData("vertical_rl"))
        legacy.validate()
        restored = LibraryProject(project.directory)
        self.assertEqual(restored.spec["reading_order"], "vertical_rl")
        self.assertEqual(restored.character_parameters()["reading_order"], "vertical_rl")
        self.assertEqual(restored.page_binding("characters")["params"]["reading_order"], "vertical_rl")
        self.assertFalse(any(label.text() == "阅读顺序" for label in self.workspace.project_actions.findChildren(QLabel)))
        embedded = library_ui.CreateLibraryDialog(self.window, restored, embedded=True)
        self.addCleanup(embedded.close)
        self.assertEqual(embedded.reading_order.currentData(), "vertical_rl")
        self.assertFalse(embedded.reading_order.isEnabled())

    def test_single_and_batch_extraction_use_library_specification_order(self):
        project = self.open_character_library("extract")
        project.data["spec"]["reading_order"] = "horizontal_lr"
        workspace = self.workspace
        with patch("app.character_project.segment_page_regions",
                   side_effect=lambda *_: [CharacterRegion(15, 15, 30, 50)]), patch.object(
                       project, "extract_page", wraps=project.extract_page) as extract:
            workspace.analyze_button.click()
            self.wait()
            self.assertEqual(workspace.record["reading_order"], "horizontal_lr")
            workspace.export_button.click()
            self.wait()
            workspace._start_library_batch(True)
            self.wait()
        self.assertEqual(extract.call_count, 3)
        for call in extract.call_args_list:
            self.assertEqual(call.args[1], "horizontal_lr")
            self.assertEqual(call.args[4]["params"]["reading_order"], "horizontal_lr")
        for source in workspace.files:
            saved = load_record(project.characters, source)
            self.assertEqual(saved["reading_order"], "horizontal_lr")
            self.assertNotIn("characters", project.extraction_updates(saved))

    def test_ocr_preview_keeps_its_filename_and_top_fit_button(self):
        self.open_character_library("extract")
        self.workspace.set_workflow_stage("ocr")
        with Image.open(self.workspace.files[0]) as image:
            self.workspace._show_page(image.convert("RGBA"), self.workspace.record, 0)
        self.app.processEvents()
        panel = self.workspace.panel
        self.assertTrue(self.workspace.file_label.isVisible())
        self.assertLess(panel.review_fit_button.geometry().bottom(), panel.preview.geometry().top())
        self.assertGreater(self.workspace.nav_widget.geometry().top(), panel.preview.geometry().bottom())

    def test_dense_library_ocr_result_refreshes_without_a_legacy_thumbnail_list(self):
        self.window.resize(1280, 720)
        self.window.show()
        self.open_character_library(stage="extract")
        workspace = self.workspace
        regions = [CharacterRegion(3 + col * 12, 3 + row * 16, 8, 12, label="桓",
                                   status="已确认", recognition_score=.95)
                   for col in range(44) for row in range(54)]
        image = Image.new("RGBA", (528, 864), (40, 50, 60, 255))
        record = {**workspace.record, "analyzed": True, "size": list(image.size),
                  "regions": [asdict(region) for region in regions]}
        with patch.object(desktop, "CharacterReviewList", side_effect=AssertionError("不应创建旧列表")):
            workspace._complete_library_task("analyze", {"image": image, "record": record, "index": 0})
        self.app.processEvents()
        panel = workspace.panel
        table = panel.result_table
        self.assertIsNone(panel.region_list)
        self.assertEqual(table.rowCount(), 2376)
        self.assertEqual(table.item(0, 0).text(), "1.1")
        last = table.rowCount() - 1
        self.assertEqual(table.item(last, 0).text(), "44.54")
        panel._load_result_thumbnails()
        self.assertFalse(table.item(0, 1).icon().isNull())
        self.assertTrue(table.item(last, 1).icon().isNull())
        panel._preview_region_selected(last)
        self.assertEqual(panel.preview.selected, last)
        self.app.processEvents()
        panel._load_result_thumbnails()
        self.assertFalse(table.item(last, 1).icon().isNull())
        panel.delete_selected()
        self.assertEqual(table.rowCount(), 2375)
        panel.undo_review()
        self.assertEqual(table.rowCount(), 2376)
        self.assertEqual(table.item(last, 2).text(), "2376")
        self.app.processEvents()
        workspace.page_dirty = False

    def test_library_character_tab_moves_directly_between_editable_results(self):
        project = self.open_character_library()
        workspace = self.workspace
        patch.object(workspace, "resolve_review_edits", return_value=True).start()
        regions = [CharacterRegion(20, 5 + 15 * i, 12, 10, label="字",
                                   recognition_score=.25 if i == 3 else .95,
                                   ocr_pending=i == 1) for i in range(12)]
        record = {**workspace.record, "analyzed": True, "regions": [asdict(region) for region in regions]}
        self.save_library_test_record(project, record)
        workspace.load_page(0)
        self.wait()
        panel = workspace.panel
        table = panel.result_table
        editors = [table.cellWidget(row, 2) for row in range(len(regions))]
        self.assertTrue(editors[1].isReadOnly())

        def tab_to(row, modifiers=Qt.KeyboardModifier.NoModifier):
            QTest.keyClick(self.app.focusWidget(), Qt.Key.Key_Tab, modifiers)
            self.app.processEvents()
            self.assertIs(self.app.focusWidget(), editors[row])
            self.assertEqual(table.currentRow(), row)

        editors[0].setFocus()
        editors[0].selectAll()
        editors[0].setText("法")
        tab_to(2)
        self.assertEqual(panel.regions[0].label, "法")
        tab_to(3)
        tab_to(2, Qt.KeyboardModifier.ShiftModifier)

        panel.confidence_filter.setCurrentIndex(1)
        self.assertTrue(table.isRowHidden(3))
        tab_to(4)
        editors[0].setFocus()
        tab_to(11, Qt.KeyboardModifier.ShiftModifier)
        self.assertTrue(table.viewport().rect().contains(table.visualItemRect(table.item(11, 0)).center()))
        tab_to(0)

    def test_page_review_confirms_unchanged_text_and_survives_reload(self):
        project = self.open_character_library()
        workspace = self.workspace
        regions = [CharacterRegion(15, 15 + row * 70, 30, 50, label=label,
                                   status="已确认", recognition_score=.99)
                   for row, label in enumerate(("語", "者"))]
        record = {**workspace.record, "analyzed": True, "regions": [asdict(r) for r in regions]}
        self.show_library_test_record(record)
        panel = workspace.panel
        editor = panel.result_table.cellWidget(0, 2)
        editor.editingFinished.emit()
        panel.result_table.setCurrentCell(1, 0)
        self.assertFalse(workspace.page_dirty)
        self.assertFalse(any(r.manually_reviewed for r in panel.regions))
        panel.confirm_page_button.click()
        self.assertTrue(all(r.manually_reviewed for r in panel.regions))
        self.assertEqual(panel.review_summary.text(), "已审核 2 / 2")
        self.assertTrue(workspace.page_dirty)
        workspace.export_button.click()
        self.wait()
        saved = load_record(project.characters, workspace.files[0])
        self.assertTrue(all(r["manually_reviewed"] for r in saved["regions"]))
        workspace.load_page(0)
        self.wait()
        self.assertEqual(workspace.panel.review_summary.text(), "已审核 2 / 2")
        self.assertFalse(workspace.page_dirty)
        workspace.panel.result_table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
        self.assertTrue(workspace.page_dirty)
        self.assertFalse(workspace.panel.regions[0].manually_reviewed)
        workspace.panel.undo_review()
        self.assertTrue(workspace.panel.regions[0].manually_reviewed)
        self.assertFalse(workspace.page_dirty)

    def test_filtered_page_confirmation_includes_hidden_and_skips_invalid(self):
        self.open_character_library()
        workspace = self.workspace
        regions = [CharacterRegion(15, 10 + row * 40, 25, 30, label=label,
                                   recognition_score=score, ocr_pending=row == 3)
                   for row, (label, score) in enumerate((("語", .99), ("者", .2), ("未识别", 0), ("如", .99)))]
        record = {**workspace.record, "analyzed": True, "regions": [asdict(r) for r in regions]}
        self.show_library_test_record(record)
        panel = workspace.panel
        panel.confidence_filter.setCurrentIndex(1)
        with patch.object(desktop, "ask_message", return_value=False):
            panel.confirm_page_button.click()
        self.assertFalse(any(r.manually_reviewed for r in panel.regions))
        with patch.object(desktop, "ask_message", return_value=True) as prompt:
            panel.confirm_page_button.click()
        self.assertIn("筛选隐藏项", prompt.call_args.args[2])
        self.assertEqual([r.manually_reviewed for r in panel.regions], [True, True, False, False])
        self.assertEqual(panel.review_summary.text(), "已审核 2 / 4")
        self.assertEqual(panel.result_table.currentRow(), 2)
        for row in (2, 3):
            self.assertFalse(panel.result_table.item(row, 0).flags() & Qt.ItemFlag.ItemIsUserCheckable)
        panel.review_filter.setCurrentIndex(panel.review_filter.findData("pending"))
        self.assertFalse(panel.result_table.isRowHidden(2))
        self.assertTrue(panel.result_table.isRowHidden(3))
        panel.review_filter.setCurrentIndex(panel.review_filter.findData("ocr_pending"))
        self.assertFalse(panel.result_table.isRowHidden(3))

    def test_unreviewed_save_can_continue_cancel_or_save_partial_progress(self):
        project = self.open_character_library()
        workspace = self.workspace
        regions = [CharacterRegion(15, 15 + row * 70, 30, 50, label="字", recognition_score=.99)
                   for row in range(2)]
        record = {**workspace.record, "analyzed": True, "regions": [asdict(r) for r in regions]}
        self.show_library_test_record(record)
        panel = workspace.panel
        panel.result_table.item(0, 0).setCheckState(Qt.CheckState.Checked)
        self.choose_unsaved_action("继续审核", {"继续审核", "仍然保存", "取消"})
        workspace.export_button.click()
        self.assertEqual(panel.review_filter.currentData(), "pending")
        self.assertTrue(workspace.page_dirty)
        self.choose_unsaved_action("取消", {"继续审核", "仍然保存", "取消"})
        workspace.export_button.click()
        self.assertTrue(workspace.page_dirty)
        self.choose_unsaved_action("仍然保存", {"继续审核", "仍然保存", "取消"})
        workspace.export_button.click()
        self.wait()
        saved = load_record(project.characters, workspace.files[0])
        self.assertEqual([r["manually_reviewed"] for r in saved["regions"]], [True, False])
        self.assertFalse(workspace.page_dirty)

    def test_manual_edit_candidate_and_boundary_review_states(self):
        project = self.open_character_library()
        workspace = self.workspace
        regions = [CharacterRegion(15, 15 + row * 70, 30, 50, label="元", recognition_score=.99)
                   for row in range(2)]
        record = {**workspace.record, "analyzed": True, "regions": [asdict(r) for r in regions]}
        record["recognition_binding"] = workspace._project_bindings()[1]
        self.show_library_test_record(record)
        panel = workspace.panel
        editor = panel.result_table.cellWidget(0, 2)
        editor.setText("无")
        editor.editingFinished.emit()
        self.assertTrue(panel.regions[0].manually_reviewed)
        editor.setText("无元")
        editor.editingFinished.emit()
        self.assertEqual(editor.text(), "无")
        second = panel.result_table.cellWidget(1, 2)
        panel._fill_reference_candidate(panel.regions[1], second, "元")
        self.assertTrue(panel.regions[1].manually_reviewed)
        workspace.save_library_page(confirmed=True)
        self.wait()
        self.window.open_library_stage(project, 1)
        self.wait()
        panel = workspace.panel
        panel._remember_review()
        panel.regions[0].width += 1
        panel._preview_region_edit_finished(0)
        self.assertTrue(panel.regions[0].ocr_pending)
        self.assertFalse(panel.regions[0].manually_reviewed)
        self.assertTrue(panel.regions[1].manually_reviewed)
        workspace.export_button.click()
        self.wait()
        self.window.open_library_stage(project, "ocr")
        self.wait()
        with patch("app.character_project.recognize_with_model", side_effect=self.fake_character_recognition):
            workspace.reread_modified()
            self.wait()
        panel = workspace.panel
        self.assertFalse(panel.regions[0].ocr_pending)
        self.assertFalse(panel.regions[0].manually_reviewed)
        self.assertTrue(panel.regions[1].manually_reviewed)

    def test_explicit_recognition_warns_and_resets_reviewed_characters(self):
        self.open_character_library()
        workspace = self.workspace
        region = CharacterRegion(15, 15, 30, 50, label="元", recognition_score=.99, manually_reviewed=True)
        record = {**workspace.record, "analyzed": True, "regions": [asdict(region)]}
        self.show_library_test_record(record)
        with patch.object(desktop, "ask_message", return_value=False):
            workspace.recognize_current()
        self.assertTrue(workspace.panel.regions[0].manually_reviewed)
        with patch.object(desktop, "ask_message", return_value=True), patch(
                "app.character_project.recognize_with_model", side_effect=self.fake_character_recognition) as recognize:
            workspace.recognize_current()
            self.wait()
        self.assertFalse(recognize.call_args.args[1][0].manually_reviewed)
        self.assertFalse(workspace.panel.regions[0].manually_reviewed)

    def test_page_review_is_independent_of_automatic_reference_match(self):
        self.open_character_library()
        workspace = self.workspace
        regions = [CharacterRegion(15, 15 + row * 70, 30, 50, label="語", recognition_score=.99)
                   for row in range(2)]
        record = {**workspace.record, "analyzed": True, "regions": [asdict(r) for r in regions]}
        self.show_library_test_record(record)
        panel = workspace.panel
        panel.set_reference_candidates({region.uid: {"status": "same", "reason": "经文一致"}
                                        for region in panel.regions}, enabled=True)
        self.assertFalse(any(r.manually_reviewed for r in panel.regions))
        self.assertEqual(panel.result_table.item(0, 4).text(), "一致")
        panel.confirm_page_button.click()
        self.assertTrue(all(r.manually_reviewed for r in panel.regions))
        self.assertEqual(panel.result_table.item(0, 4).text(), "一致")
        self.assertEqual(panel.review_summary.text(), "已审核 2 / 2")
        panel.result_table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
        self.assertEqual(panel.result_table.item(0, 4).text(), "一致")

    def test_clicking_result_only_brings_offscreen_glyph_into_view_without_zooming(self):
        self.open_character_library()
        workspace = self.workspace
        regions = [CharacterRegion(15 + i * 50, 25 + i * 30, 20, 26, label="法", recognition_score=.98)
                   for i in range(3)]
        record = {**workspace.record, "analyzed": True, "regions": [asdict(region) for region in regions]}
        self.show_library_test_record(record)
        self.app.processEvents()
        panel = workspace.panel
        table, preview = panel.result_table, panel.preview
        preview.zoom = 3.75
        preview.pan = QPointF(820, -460)

        def click_result(row, column, modifiers=Qt.KeyboardModifier.NoModifier):
            item = table.item(row, column)
            QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, modifiers,
                             table.visualItemRect(item).center())

        def assert_visible(row):
            self.assertEqual(preview.selected, row)
            viewport = QRectF(preview.rect()).adjusted(12, 12, -12, -12)
            region = preview._display_rect(row)
            self.assertGreaterEqual(region.left(), viewport.left() - 1)
            self.assertGreaterEqual(region.top(), viewport.top() - 1)
            self.assertLessEqual(region.right(), viewport.right() + 1)
            self.assertLessEqual(region.bottom(), viewport.bottom() + 1)
            self.assertEqual(preview.zoom, 3.75)

        click_result(0, 1)
        assert_visible(0)
        self.assertGreater((preview._display_rect(0).center() - QRectF(preview.rect()).center()).manhattanLength(), 1)
        pan = QPointF(preview.pan)
        click_result(1, 0, Qt.KeyboardModifier.ShiftModifier)
        self.assertEqual(panel.selected_rows(), [1, 0])
        self.assertEqual(preview.pan, pan)

        editor = table.cellWidget(2, 2)
        QTest.mouseClick(editor, Qt.MouseButton.LeftButton)
        assert_visible(2)
        self.assertTrue(editor.hasFocus())
        before_editor_click = QPointF(preview.pan)
        QTest.mouseClick(editor, Qt.MouseButton.LeftButton)
        self.assertEqual(preview.pan, before_editor_click)
        preview.pan += QPointF(-140, 30)
        item = table.item(2, 0)
        QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton,
                         pos=table.visualItemRect(item).center())
        assert_visible(2)

        preview.pan += QPointF(75, 35)
        pan = QPointF(preview.pan)
        panel.refresh_table()
        self.assertEqual(preview.pan, pan)

    def test_extraction_result_keeps_visible_glyph_still_and_moves_only_required_axes(self):
        self.open_character_library(stage="extract")
        regions = [CharacterRegion(20, 20, 24, 28), CharacterRegion(130, 90, 24, 28)]
        record = {**self.workspace.record, "analyzed": True, "regions": [asdict(region) for region in regions]}
        self.workspace._show_page(Image.open(self.workspace.files[0]).convert("RGBA"), record, 0)
        self.app.processEvents()
        preview = self.workspace.panel.preview
        table = self.workspace.panel.result_table
        preview.zoom = 2
        viewport = QRectF(preview.rect()).adjusted(12, 12, -12, -12)
        for edge in ("left", "right", "top", "bottom"):
            with self.subTest(edge=edge):
                preview.center_on_region(0)
                region = preview._display_rect(0)
                offsets = {"left": QPointF(viewport.left() - region.left() - 30, 0),
                           "right": QPointF(viewport.right() - region.right() + 30, 0),
                           "top": QPointF(0, viewport.top() - region.top() - 30),
                           "bottom": QPointF(0, viewport.bottom() - region.bottom() + 30)}
                preview.pan += offsets[edge]
                before = QPointF(preview.pan)
                item = table.item(0, 0)
                QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton,
                                 pos=table.visualItemRect(item).center())
                self.assertEqual(preview.zoom, 2)
                self.assertTrue(viewport.adjusted(-.001, -.001, .001, .001).contains(preview._display_rect(0)))
                movement = preview.pan - before
                self.assertAlmostEqual(movement.manhattanLength(), 30)
                if edge in ("left", "right"):
                    self.assertEqual(movement.y(), 0)
                else:
                    self.assertEqual(movement.x(), 0)
                before = QPointF(preview.pan)
                self.workspace.panel._locate_clicked_result(0, 1)
                self.assertEqual(preview.pan, before)

        preview.zoom = 100
        preview.center_on_region(0)
        before = QPointF(preview.pan)
        preview.ensure_region_visible(0)
        self.assertEqual(preview.pan, before)
        self.assertEqual(preview.zoom, 100)
        preview.pan += QPointF(100000, -100000)
        preview.ensure_region_visible(0)
        self.assertTrue(preview._display_rect(0).adjusted(-.001, -.001, .001, .001).contains(viewport))
        before = QPointF(preview.pan)
        preview.ensure_region_visible(0)
        self.assertEqual(preview.pan, before)

    def test_library_reference_uses_columns_and_keeps_editor_when_candidates_arrive(self):
        from app.reference_text import ReferenceMatcher
        from tests.test_reference_text import SCRIPTURE

        project = self.open_character_library()
        workspace = self.workspace
        regions = [CharacterRegion(190 - column * 48, 16 + row * 47, 30, 35, label=char,
                                   status="已确认", recognition_score=.99)
                   for column, text in enumerate(("語者不", "此法元", "布施如", "行布施"))
                   for row, char in enumerate(text)]
        record = {**workspace.record, "analyzed": True, "regions": [asdict(region) for region in regions]}
        self.save_library_test_record(project, record)
        workspace.load_page(0)
        self.wait()
        panel = workspace.panel
        editor = panel.result_table.cellWidget(5, 2)
        editor.setFocus()
        workspace.reference_matcher = ReferenceMatcher(SCRIPTURE)
        workspace._set_reference_enabled(True)
        with patch("app.character_workspace.write_timing") as timing:
            workspace._refresh_reference_candidates()
            self.assertFalse(workspace.busy())
            workspace._reference_worker.wait()
            self.app.processEvents()
            self.assertEqual(timing.call_args.args[0], "经文匹配")
        self.assertIs(editor, panel.result_table.cellWidget(5, 2))
        self.assertEqual(editor.text(), "元")
        self.assertIs(self.app.focusWidget(), editor)
        self.assertFalse(workspace.page_dirty)
        candidate = panel.result_table.cellWidget(5, 3)
        self.assertEqual(candidate.text(), "无")
        self.assertEqual(panel.result_table.item(5, 4).text(), "疑似误识")
        self.assertEqual(panel.result_table.item(4, 4).text(), "一致")
        self.assertLessEqual(panel.result_table.columnWidth(2), 40)
        self.assertLessEqual(panel.result_table.columnWidth(3), 40)
        self.assertEqual(panel.result_table.horizontalScrollBar().maximum(), 0)
        self.assertIn("此法无實", candidate.toolTip())
        QTest.mouseDClick(candidate, Qt.MouseButton.LeftButton)
        self.assertEqual(editor.text(), "无")
        self.assertTrue(workspace.page_dirty)
        self.assertEqual(load_record(project.characters, workspace.files[0])["regions"][5]["label"], "元")
        workspace.reference_checkbox.setChecked(False)
        self.assertEqual(panel.result_table.columnCount(), 3)
        with patch.object(workspace, "resolve_review_edits", return_value=True):
            workspace.load_page(0)
            self.wait()
        self.assertEqual(workspace.panel.result_table.cellWidget(5, 2).text(), "元")

    def test_library_reference_ignores_previous_page_worker(self):
        from app.reference_text import ReferenceMatcher

        project = self.open_character_library()
        workspace = self.workspace
        regions = [CharacterRegion(40, 15 + i * 31, 25, 25, label=char)
                   for i, char in enumerate("天地元黃")]
        record = {**workspace.record, "analyzed": True, "regions": [asdict(region) for region in regions]}
        self.save_library_test_record(project, record)
        workspace.load_page(0)
        self.wait()
        matcher = workspace.reference_matcher = ReferenceMatcher("天地玄黃")
        workspace._set_reference_enabled(True)
        release = Event()

        def delayed_match(*args, **kwargs):
            if not release.wait(10):
                raise TimeoutError
            return review_bands(*args, **kwargs)

        review_bands = matcher.review_bands
        with patch.object(matcher, "review_bands", side_effect=delayed_match), patch(
                "app.character_workspace.write_timing"):
            workspace._refresh_reference_candidates()
            worker = workspace._reference_worker
            try:
                workspace.load_page(1)
                self.wait()
                self.assertEqual(workspace.current_index, 1)
                self.assertTrue(worker.isRunning())
            finally:
                release.set()
                worker.wait()
                self.app.processEvents()
            self.assertEqual(workspace.panel.reference_candidates, {})
            self.assertEqual(workspace.panel.result_table.rowCount(), 0)

    def test_library_character_layout_local_recognition_and_save(self):
        project = self.open_character_library(stage="extract")
        workspace = self.workspace
        defaults = project.data["bindings"]["characters"]["algorithm"]
        workspace.project_segment.setCurrentIndex(1)
        alternative = workspace.project_segment.currentData()
        workspace.project_ocr.setCurrentIndex(1)
        alternative_ocr = workspace.project_ocr.currentData()
        self.assertNotEqual(alternative, defaults)
        self.assertEqual(workspace.project_files.count(), 2)
        self.assertEqual(workspace.project_files.currentRow(), 0)
        self.assertTrue(workspace.project_actions.isAncestorOf(workspace.analyze_button))
        self.assertTrue(workspace.panel.preview_frame.isAncestorOf(workspace.export_button))
        self.assertTrue(workspace.project_actions.isAncestorOf(workspace.batch_button))
        regions = [CharacterRegion(12, 12, 35, 60), CharacterRegion(18, 92, 22, 40)]
        with patch("app.character_project.segment_page_regions", return_value=regions), patch(
                "app.character_project.recognize_for_review", side_effect=self.fake_character_recognition):
            workspace.analyze_button.click()
            self.assertFalse(workspace.bars_widget.isVisible())
            workspace.library_progress.parentWidget().layout().activate()
            self.assertTrue(workspace.library_progress.isVisible())
            self.assertTrue(all(widget.isHidden() for widget in workspace.legacy_bars))
            self.assertTrue(workspace.cancel_button.isVisible())
            self.assertTrue(workspace.cancel_button.isEnabled())
            self.assertLess(workspace.library_progress.geometry().right(), workspace.cancel_button.x())
            self.assertEqual(workspace.status.geometry().center(), workspace.library_progress.geometry().center())
            self.assertEqual(workspace.status.alignment(), Qt.AlignmentFlag.AlignCenter)
            self.assertEqual(workspace.library_progress.x(), 0)
            self.assertEqual(workspace.cancel_button.geometry().right(),
                             workspace.library_progress.parentWidget().rect().right())
            self.wait()
        self.assertEqual(workspace.record["algorithm_binding"]["algorithm"], alternative)
        self.assertEqual(workspace.record["recognition_binding"]["algorithm"], alternative_ocr)
        self.assertEqual(project.data["bindings"]["characters"]["algorithm"], defaults)
        self.assertIsNone(load_record(project.characters, workspace.files[0]))
        self.assertEqual(self.window.size().toTuple(), (1280, 720))
        self.assertFalse(workspace.bars_widget.isVisible())
        self.assertTrue(workspace.library_progress.isHidden())
        self.assertFalse(workspace.cancel_button.isVisible())
        panel = workspace.panel
        self.assertTrue(panel.preview.isVisible())
        self.assertTrue(panel.result_table.isVisible())
        self.assertFalse(panel.undo_button.isVisible())
        self.assertEqual([panel.result_table.item(row, 0).text() for row in range(2)], ["1.1", "1.2"])
        self.assertEqual(panel.preview.region_numbers, ["1.1", "1.2"])
        self.assertIsNone(panel.result_table.cellWidget(1, 2))
        self.assertFalse(panel.confidence_filter.isVisible())
        self.assertTrue(all(region.ocr_pending for region in panel.regions))
        panel.add_button.click()
        self.assertEqual(len(panel.regions), 3)
        panel.preview.setFocus()
        QTest.keyClick(panel.preview, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        self.assertEqual(len(panel.regions), 2)
        workspace.export_button.click()
        self.wait()
        saved = load_record(project.characters, workspace.files[0])
        self.assertEqual([region["label"] for region in saved["regions"]], ["未识别", "未识别"])
        self.assertEqual(len(saved["exports"]), 2)
        self.assertFalse(workspace.page_dirty)
        panel._remember_review()
        panel.regions[0].width += 1
        panel._preview_region_edit_finished(0)
        self.choose_unsaved_action("取消", {"保存", "丢弃", "取消"})
        workspace.next_button.click()
        self.assertEqual(workspace.current_index, 0)
        self.assertTrue(workspace.page_dirty)
        self.choose_unsaved_action("丢弃", {"保存", "丢弃", "取消"})
        workspace.project_files.setCurrentRow(1)
        self.assertTrue(workspace.panel.preview._loading_timer.isActive())
        self.assertFalse(workspace.bars_widget.isVisible())
        self.wait()
        self.assertEqual(workspace.current_index, 1)
        self.assertEqual(workspace.project_files.currentRow(), 1)
        self.assertEqual(workspace.panel.result_table.rowCount(), 0)
        self.assertEqual(load_record(project.characters, workspace.files[0]), saved)

    def test_library_character_batch_skips_existing_and_does_not_open_review_page(self):
        project = self.open_character_library(stage="extract")
        workspace = self.workspace
        first = workspace.files[0]
        record = {**workspace.record, "analyzed": True,
                  "regions": [asdict(CharacterRegion(10, 10, 45, 70, ocr_pending=True))]}
        self.save_library_test_record(project, record)
        workspace.records[record["source"]] = record
        with patch.object(desktop, "batch_existing_choice", return_value=False) as choice, patch(
                "app.character_project.segment_page_regions", side_effect=lambda *_: [CharacterRegion(10, 10, 45, 70)]) as segment, patch(
                "app.character_project.recognize_for_review", side_effect=self.fake_character_recognition):
            workspace.batch_button.click()
            self.wait()
        self.assertEqual(choice.call_args.args[1:3], (2, 1))
        self.assertEqual(segment.call_count, 1)
        self.assertEqual(load_record(project.characters, first), record)
        self.assertEqual(len(load_record(project.characters, workspace.files[1])["exports"]), 1)
        self.assertTrue(all(not region.get("manually_reviewed") for region in
                            load_record(project.characters, workspace.files[1])["regions"]))
        self.assertEqual(workspace.pages.currentIndex(), 0)
        self.assertIn("跳过 1 张", workspace.status.text())

    def test_reference_batch_checks_skipped_pages_and_saves_only_user_edits(self):
        from app.reference_text import ReferenceMatcher

        project = self.open_character_library()
        workspace = self.workspace
        regions = [CharacterRegion(40, 15 + i * 31, 25, 25, label=char, recognition_score=.99)
                   for i, char in enumerate("天地元黃")]
        record = {**workspace.record, "analyzed": True, "ocr_completed": True,
                  "regions": [asdict(region) for region in regions]}
        first = workspace.files[0]
        self.save_library_test_record(project, record)
        second = {**record, "source": str(workspace.files[1]), "fingerprint": fingerprint(workspace.files[1]),
                  "ocr_completed": False, "regions": [asdict(CharacterRegion(10, 10, 45, 70, ocr_pending=True))],
                  "exports": {}}
        self.save_library_test_record(project, second)
        workspace.records[second["source"]] = second
        workspace.records[record["source"]] = record
        workspace.load_page(0)
        self.wait()
        workspace.reference_matcher = ReferenceMatcher("天地玄黃")
        workspace._set_reference_enabled(True)
        with patch.object(desktop, "batch_existing_choice", return_value=False), patch(
                "app.character_project.segment_page_regions", side_effect=lambda *_: [CharacterRegion(10, 10, 45, 70)]), patch(
                "app.character_project.recognize_with_model", side_effect=self.fake_character_recognition) as recognize:
            workspace.batch_button.click()
            self.wait()
        self.assertEqual(recognize.call_count, 1)
        self.assertEqual(workspace.panel.result_pages.currentIndex(), 1)
        review = workspace._reference_list
        self.assertEqual(review.table.horizontalScrollBar().maximum(), 0)
        row = next(i for i, entry in enumerate(review.visible_entries) if entry.get("character") == "玄")
        review.table.setCurrentCell(row, 3)
        review.table.itemDoubleClicked.emit(review.table.item(row, 3))
        self.assertEqual(load_record(project.characters, first)["regions"][2]["label"], "元")
        workspace.load_page(1)
        self.wait()
        self.assertIs(workspace._reference_list, review)
        self.assertTrue(review.save.isEnabled())
        review.save.click()
        self.wait()
        saved = load_record(project.characters, first)
        self.assertEqual(saved["regions"][2]["label"], "玄")
        self.assertTrue(saved["regions"][2]["manually_reviewed"])
        self.assertEqual(len(saved["exports"]), 4)
        self.assertFalse(review.save.isEnabled())

    def test_tab_switches_preserve_canvas_selection_and_never_start_analysis(self):
        panel = self.workspace.panel
        panel.region_list.setCurrentRow(10)
        with patch.object(desktop, "process_image") as cleanup, patch("app.character_workspace.analyze_page") as analyze:
            for index in (1, 2, 3, 0):
                self.workspace.pages.setCurrentIndex(index)
            self.assertIs(self.workspace.panel, panel)
            self.assertEqual(panel.region_list.currentRow(), 10)
            self.assertEqual(panel.preview.selected, 10)
            cleanup.assert_not_called()
            analyze.assert_not_called()

    def test_character_canvas_wheel_pans_and_alt_wheel_zooms_at_cursor(self):
        self.window.resize(1280, 720)
        self.window.show()
        self.window.workspace_tabs.setCurrentIndex(1)
        self.app.processEvents()
        canvas = self.workspace.panel.preview
        point = canvas.rect().center() + QPoint(65, -40)

        def wheel(angle, pixel=QPoint(), modifiers=Qt.KeyboardModifier.NoModifier):
            event = QWheelEvent(QPointF(point), QPointF(canvas.mapToGlobal(point)), pixel, angle,
                                Qt.MouseButton.NoButton, modifiers, Qt.ScrollPhase.NoScrollPhase, False)
            with patch("app.widgets.sys", platform="linux"):
                self.app.sendEvent(canvas, event)

        wheel(QPoint(0, -120))
        self.assertEqual(canvas.zoom, 1.0)
        self.assertLess(canvas.pan.y(), 0)
        self.assertEqual(canvas.pan.x(), 0)
        wheel(QPoint(120, 0))
        self.assertEqual(canvas.zoom, 1.0)
        self.assertLess(canvas.pan.x(), 0)
        before = QPointF(canvas.pan)
        wheel(QPoint(), QPoint(-13, 8))
        self.assertEqual(canvas.pan - before, QPointF(13, 8))

        anchor = canvas._image_position(QPointF(point))
        wheel(QPoint(0, 120), modifiers=Qt.KeyboardModifier.AltModifier)
        self.assertGreater(canvas.zoom, 1.0)
        self.assertLess((canvas._image_position(QPointF(point)) - anchor).manhattanLength(), 1e-6)
        before = canvas.zoom
        wheel(QPoint(0, -120), modifiers=Qt.KeyboardModifier.AltModifier)
        self.assertLess(canvas.zoom, before)
        self.assertLess((canvas._image_position(QPointF(point)) - anchor).manhattanLength(), 1e-6)

    def test_space_left_drag_pans_even_when_pressed_over_a_character_box(self):
        self.window.resize(1280, 720)
        self.window.show()
        self.window.workspace_tabs.setCurrentIndex(1)
        self.app.processEvents()
        panel = self.workspace.panel
        canvas = panel.preview
        panel.region_list.setCurrentRow(0)
        canvas.setFocus()
        box = canvas._display_rect(0)
        start = box.center().toPoint()
        offset = QPoint(25, 15)
        end = start + offset
        saved = asdict(panel.regions[0])
        QTest.keyPress(canvas, Qt.Key.Key_Space)
        self.assertEqual(canvas.cursor().shape(), Qt.CursorShape.OpenHandCursor)
        QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
        self.assertEqual(canvas.cursor().shape(), Qt.CursorShape.ClosedHandCursor)
        QTest.mouseMove(canvas, end)
        QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=end)
        QTest.keyRelease(canvas, Qt.Key.Key_Space)
        self.assertEqual(canvas.pan, QPointF(offset))
        self.assertEqual(canvas._display_rect(0), box.translated(QPointF(offset)))
        self.assertEqual(asdict(panel.regions[0]), saved)

    def test_alt_wheel_routes_to_character_canvas_while_an_editor_has_focus(self):
        self.window.resize(1280, 720)
        self.window.show()
        self.window.workspace_tabs.setCurrentIndex(1)
        panel = self.workspace.panel
        panel.region_list.setCurrentRow(0)
        canvas, editor = panel.preview, panel.region_name
        editor.setFocus()
        self.app.processEvents()
        self.assertTrue(editor.hasFocus())
        point = QPointF(canvas.rect().center() + QPoint(65, -40))
        anchor = canvas._image_position(point)
        no_modifier = Qt.KeyboardModifier.NoModifier

        def wheel(receiver, global_point, delta, modifiers=no_modifier):
            event = QWheelEvent(receiver.mapFromGlobal(global_point), global_point, QPoint(), delta,
                                Qt.MouseButton.NoButton, modifiers, Qt.ScrollPhase.NoScrollPhase, False)
            self.app.sendEvent(receiver, event)

        global_point = canvas.mapToGlobal(point)
        with patch("app.widgets.sys", platform="win32"), patch("app.widgets.ctypes") as native:
            key_state = native.windll.user32.GetAsyncKeyState
            key_state.return_value = 0x8000
            # 滚轮消息缺少 Alt 修饰键，Qt 将事件交给获得焦点的编辑控件。
            wheel(editor, global_point, QPoint(0, 120))
            self.assertGreater(canvas.zoom, 1.0)
            self.assertTrue(editor.hasFocus())
            self.assertLess((canvas._image_position(point) - anchor).manhattanLength(), 1e-6)
            # 部分设备会通过水平轴发送带修饰键的滚轮增量。
            wheel(editor, global_point, QPoint(120, 0), Qt.KeyboardModifier.AltModifier)
            self.assertAlmostEqual(canvas.zoom, 1.3225)
            self.assertLess((canvas._image_position(point) - anchor).manhattanLength(), 1e-6)
            wheel(editor, editor.mapToGlobal(QPointF(editor.rect().center())), QPoint(0, -120),
                  Qt.KeyboardModifier.AltModifier)
            self.assertAlmostEqual(canvas.zoom, 1.3225)
            key_state.return_value = 0
            wheel(canvas, global_point, QPoint(0, -120), Qt.KeyboardModifier.AltModifier)
            self.assertAlmostEqual(canvas.zoom, 1.3225)
            self.assertNotEqual(canvas._image_position(point), anchor)

    def test_group_navigation_and_canvas_selection_keep_global_indices(self):
        panel = self.workspace.panel
        self.assertEqual([i for i in range(12) if not panel.region_list.item(i).isHidden()], list(range(12)))
        self.assertFalse(panel.region_list.pages.next.isEnabled())
        panel._preview_region_selected(11)
        self.assertEqual(panel.preview.selected, 11)
        self.assertEqual(panel.region_order.value(), 12)
        self.assertIn("012.png", panel.filename_preview.text())
        panel.toggle_item_status(panel.region_list.item(11))
        self.assertEqual(panel.regions[11].status, "待校对")
        self.assertEqual(panel.regions[5].status, "已确认")
        panel.region_list.setCurrentRow(5)
        panel.confirm_and_next()
        self.assertEqual(panel.region_list.currentRow(), 6)
        self.assertEqual(panel.region_list.page, 0)

    def test_shift_selects_individual_character_boxes_for_merge(self):
        panel = self.workspace.panel
        self.window.resize(1280, 720)
        self.window.show()
        self.window.workspace_tabs.setCurrentIndex(1)
        panel.arrange_library_review(QLabel("字帖001.png"), QWidget(), .5, stage="extract")
        self.app.processEvents()
        canvas = panel.preview
        table = panel.result_table
        first, skipped, last = 0, 1, 2

        def click_box(row, modifiers=Qt.KeyboardModifier.NoModifier):
            QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, modifiers,
                             canvas._display_rect(row).center().toPoint())

        click_box(first)
        click_box(last, Qt.KeyboardModifier.ShiftModifier)
        self.assertEqual(panel.selected_rows(), [last, first])
        self.assertEqual(canvas.selected_rows, {first, last})
        snapshot = canvas.grab()
        rendered = snapshot.toImage()
        for row in (first, last):
            box = canvas._display_rect(row)
            point = (QPointF(box.left(), box.top() + box.height() * .25) * snapshot.devicePixelRatio()).toPoint()
            self.assertEqual(rendered.pixelColor(point).name(), "#6db8f4")
        click_box(last, Qt.KeyboardModifier.ShiftModifier)
        self.assertEqual(panel.selected_rows(), [first])
        click_box(skipped, Qt.KeyboardModifier.ControlModifier)
        self.assertEqual(panel.selected_rows(), [skipped])

        def click_number(row, modifiers=Qt.KeyboardModifier.NoModifier):
            index = table.model().index(row, 0)
            QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, modifiers,
                             table.visualRect(index).center())

        click_number(first)
        click_number(last, Qt.KeyboardModifier.ShiftModifier)
        self.assertEqual(panel.selected_rows(), [last, first])
        self.assertEqual(canvas.selected_rows, {first, last})
        click_number(last, Qt.KeyboardModifier.ShiftModifier)
        self.assertEqual(panel.selected_rows(), [first])
        click_number(last, Qt.KeyboardModifier.ControlModifier)
        self.assertEqual(panel.selected_rows(), [last])
        click_box(first, Qt.KeyboardModifier.ShiftModifier)
        self.assertTrue(panel.merge_button.isEnabled())
        count = len(panel.regions)
        panel.merge_button.click()
        self.assertEqual(len(panel.regions), count - 1)
        self.assertEqual(sum(region.ocr_pending for region in panel.regions), 1)

    def test_extraction_review_is_separate_from_ocr_review(self):
        panel = self.workspace.panel
        panel.arrange_library_review(QLabel("字帖001.png"), QWidget(), .5, stage="extract")
        panel.regions[0].manually_reviewed = True
        self.assertEqual(panel.confirm_page_button.text(), "通过审核")
        self.assertFalse(panel.regions[0].segmentation_reviewed)
        previous_status = panel.regions[0].status
        panel.result_table.item(0, 0).setCheckState(Qt.CheckState.Checked)
        self.assertTrue(panel.regions[0].segmentation_reviewed)
        self.assertTrue(panel.regions[0].manually_reviewed)
        self.assertEqual(panel.regions[0].status, previous_status)
        panel.result_table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)

        panel.confirm_page_button.click()
        self.assertTrue(all(region.segmentation_reviewed for region in panel.regions))
        self.assertTrue(panel.regions[0].manually_reviewed)
        self.assertIn("分字已审核", panel.review_summary.text())

        panel._remember_review()
        panel.regions[0].x += 1
        panel._preview_region_edit_finished(0)
        self.assertFalse(panel.regions[0].segmentation_reviewed)
        self.assertFalse(panel.regions[0].manually_reviewed)

    def test_tables_page_without_losing_source_row_and_filter_operates(self):
        self.workspace.pages.setCurrentIndex(2)
        table = self.workspace.pending_table
        self.assertEqual(table.rowCount(), 8)
        table.pages.next.click()
        self.assertEqual([i for i in range(8) if not table.isRowHidden(i)], [5, 6, 7])
        self.workspace.open_pending(5, 0)
        self.wait()
        self.assertEqual(self.workspace.current_index, 1)
        self.assertEqual(self.workspace.panel.region_list.currentRow(), 3)
        self.assertEqual(self.workspace.pages.currentIndex(), 0)
        self.workspace.review_filter.setCurrentIndex(3)
        self.workspace.pages.setCurrentIndex(2)
        self.assertEqual(table.rowCount(), 24)

    def test_discard_and_apply_parameter_settings(self):
        window = self.window
        before = window._current_params()
        name = window.template_combo.currentText()
        window.cleanup_pages.setCurrentIndex(1)
        window.template_combo.setCurrentIndex(1)
        window.use_output_dpi.setChecked(True)
        window.output_dpi.setValue(600)
        window._discard_cleanup_settings()
        self.assertEqual(window._current_params(), before)
        self.assertEqual(window.template_combo.currentText(), name)
        self.workspace.pages.setCurrentIndex(1)
        old = self.workspace.settings()
        self.workspace.margin.setValue(25)
        self.workspace.unify.setChecked(True)
        self.workspace.discard_settings()
        self.assertEqual(self.workspace.settings(), old)
        self.workspace.pages.setCurrentIndex(1)
        self.workspace.margin.setValue(15)
        self.workspace.apply_settings()
        self.assertEqual(self.workspace.pages.currentIndex(), 0)
        self.assertEqual(self.workspace.panel.preview_margin, 15)

    def test_pending_name_from_another_page_is_saved_and_exported(self):
        workspace = self.workspace
        workspace.pages.setCurrentIndex(2)
        workspace.pending_table.item(4, 4).setText("住")
        workspace.save_all_review_edits()
        self.wait()
        self.assertEqual(workspace.current_index, 0)
        self.assertEqual(workspace.records[str(workspace.files[1])]["regions"][0]["label"], "住")
        self.assertTrue((workspace.output_root / "字帖002" / "住-字帖002-001.png").is_file())

    def test_inline_drafts_survive_pages_filters_and_bulk_status_changes(self):
        workspace = self.workspace
        workspace.pages.setCurrentIndex(2)
        table = workspace.pending_table
        table.item(0, 4).setText("衆")
        self.assertEqual(table.item(0, 5).text(), "已确认")
        self.assertEqual(table.item(0, 6).text(), "待保存")
        self.assertEqual(workspace.records[str(workspace.files[0])]["regions"][0]["label"], "未识别")
        table.pages.next.click()
        table.item(5, 4).setText("法")
        workspace.review_filter.setCurrentIndex(3)
        workspace.review_filter.setCurrentIndex(0)
        self.assertEqual(table.item(0, 4).text(), "衆")
        self.assertEqual(table.item(5, 4).text(), "法")
        table.item(0, 0).setCheckState(Qt.CheckState.Checked)
        table.item(1, 0).setCheckState(Qt.CheckState.Checked)
        workspace.set_checked_review_status("已确认")
        self.assertEqual(table.item(1, 5).text(), "待校对")  # 未识别字名保持待校对。
        workspace.set_checked_review_status("待校对")
        self.assertEqual(table.item(0, 5).text(), "待校对")
        self.assertEqual(len(workspace._review_drafts), 2)
        workspace.discard_review_edits(confirmed=True)
        self.assertEqual(table.item(0, 4).text(), "")
        self.assertFalse(workspace._review_drafts)

    def test_enter_commits_and_advances_across_page_boundary(self):
        window, workspace = self.window, self.workspace
        window.resize(1280, 720)
        window.show()
        window.workspace_tabs.setCurrentIndex(1)
        workspace.pages.setCurrentIndex(2)
        table = workspace.pending_table
        table.edit_cell(4, 4)
        self.app.processEvents()
        editor = table._review_editor
        editor.setText("住")
        QTest.keyClick(editor, Qt.Key.Key_Return)
        self.app.processEvents()
        self.assertEqual(table.item(4, 4).text(), "住")
        self.assertEqual(table.currentRow(), 5)
        self.assertEqual(table.page, 1)
        table._review_editor.setText("法")
        table.pages.previous.click()  # 在编辑控件消失前提交内容。
        self.assertEqual(table.item(5, 4).text(), "法")
        self.assertEqual(len(workspace._review_drafts), 2)

    def test_tab_moves_between_editable_columns_and_escape_cancels(self):
        self.window.show()
        workspace = self.workspace
        self.window.workspace_tabs.setCurrentIndex(1)
        workspace.pages.setCurrentIndex(2)
        table = workspace.pending_table
        table.edit_cell(0, 4)
        self.app.processEvents()
        table._review_editor.setText("衆")
        QTest.keyClick(table._review_editor, Qt.Key.Key_Tab)
        self.app.processEvents()
        self.assertEqual(table.currentColumn(), 5)
        self.assertEqual(table._review_editor.currentText(), "已确认")
        QTest.keyClick(table._review_editor, Qt.Key.Key_Tab)
        self.app.processEvents()
        self.assertEqual((table.currentRow(), table.currentColumn()), (1, 4))
        table._review_editor.setText("取消的输入")
        QTest.keyClick(table._review_editor, Qt.Key.Key_Escape)
        table.commit_editor()
        self.assertEqual(table.item(1, 4).text(), "")
        self.assertEqual(len(workspace._review_drafts), 1)

    def test_multiple_edits_save_together_without_moving_or_reanalyzing_page(self):
        workspace = self.workspace
        workspace.pages.setCurrentIndex(2)
        workspace.pending_table.item(0, 4).setText("衆")
        workspace.pending_table.item(5, 4).setText("佛")
        with patch("app.character_workspace.analyze_page") as analyze, patch.object(desktop, "process_image") as cleanup:
            workspace.save_all_review_edits()
            self.wait()
            analyze.assert_not_called()
            cleanup.assert_not_called()
        self.assertFalse(workspace._review_drafts)
        self.assertEqual(workspace.current_index, 0)
        self.assertEqual(workspace.panel.regions[0].label, "衆")
        self.assertTrue((workspace.output_root / "字帖002" / "佛-字帖002-004.png").exists())

    def test_failed_items_keep_drafts_while_successful_edits_are_removed(self):
        workspace = self.workspace
        workspace.pages.setCurrentIndex(2)
        workspace.pending_table.item(0, 4).setText("衆")
        workspace.pending_table.item(4, 4).setText("佛")
        target = workspace.output_root / "字帖002" / "佛-字帖002-001.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"external image")
        with patch.object(desktop, "ask_message", return_value=False):
            workspace.save_all_review_edits()
            self.wait()
        self.assertEqual(len(workspace._review_drafts), 1)
        self.assertEqual(len(workspace._review_errors), 1)
        self.assertEqual(target.read_bytes(), b"external image")
        key = next(iter(workspace._review_drafts))
        row = next(i for i in range(workspace.pending_table.rowCount()) if workspace._review_key(i) == key)
        self.assertEqual(workspace.pending_table.item(row, 6).text(), "保存失败")

    def test_confirming_recognized_entries_marks_them_manually_reviewed(self):
        workspace = self.workspace
        workspace.review_filter.setCurrentIndex(3)
        workspace.pages.setCurrentIndex(2)
        workspace.pending_table.item(1, 0).setCheckState(Qt.CheckState.Checked)
        workspace.set_checked_review_status("已确认")
        self.assertEqual(len(workspace._review_drafts), 1)
        workspace.save_all_review_edits()
        self.wait()
        self.assertTrue(workspace.panel.regions[1].manually_reviewed)

    def choose_unsaved_action(self, text, expected=None):
        def click():
            box = self.app.activeModalWidget()
            self.assertIsInstance(box, QMessageBox)
            try:
                self.assertEqual({b.text() for b in box.buttons()}, expected or {"保存并继续", "放弃修改", "取消"})
                next(b for b in box.buttons() if b.text() == text).click()
            finally:
                if box.isVisible():
                    box.reject()
        QTimer.singleShot(0, click)

    def test_close_can_cancel_or_save_all_before_leaving(self):
        workspace = self.workspace
        self.window.show()
        workspace.pages.setCurrentIndex(2)
        workspace.pending_table.item(0, 4).setText("衆")
        self.choose_unsaved_action("取消")
        self.assertFalse(self.window.close())
        self.assertTrue(self.window.isVisible())
        self.assertEqual(len(workspace._review_drafts), 1)
        self.choose_unsaved_action("保存并继续")
        self.assertFalse(self.window.close())
        self.wait()
        self.assertFalse(self.window.isVisible())
        self.assertTrue((workspace.output_root / "字帖001" / "衆-字帖001-001.png").exists())

    def test_directory_switch_can_discard_all_drafts(self):
        workspace = self.workspace
        workspace.pages.setCurrentIndex(2)
        workspace.pending_table.setCurrentCell(0, 4)
        workspace.pending_table.item(0, 4).setText("衆")
        destination = self.root / "other"
        destination.mkdir()
        self.choose_unsaved_action("放弃修改")
        workspace.set_source(destination)
        self.assertEqual(workspace.source_root, destination)
        self.assertFalse(workspace._review_drafts)


if __name__ == "__main__":
    unittest.main()
