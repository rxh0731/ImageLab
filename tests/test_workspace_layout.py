import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from PIL import Image
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QFont, QFontDatabase, QKeyEvent, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (QApplication, QAbstractScrollArea, QComboBox, QDialogButtonBox,
                              QLineEdit, QPushButton, QSpinBox, QWidget, QMessageBox)

from app import desktop
from app.baseline_v1 import segmentation as baseline_segmentation
from app.character_project import fingerprint, save_record
from app.library_project import ALGORITHMS, LibraryProject
from app.segmentation import CharacterRegion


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
        self.addCleanup(self.window.close)
        self.workspace = self.window.character_workspace
        self.workspace.output_root = self.root / "characters"
        self.workspace.source_root = self.root
        self.workspace.files = [self.root / f"字帖{i:03d}.png" for i in (1, 2)]
        self.records = []
        for source in self.workspace.files:
            with Image.new("RGBA", (240, 200)) as image:
                image.paste((30, 40, 50, 255), (15, 15, 45, 65))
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

    def wait(self):
        started = time.monotonic()
        while self.workspace.busy():
            self.app.processEvents()
            QTest.qWait(5)
            if time.monotonic() - started > 15:
                self.fail("Character task did not finish")
        self.app.processEvents()

    def tearDown(self):
        self.workspace.pending_table.commit_editor()
        self.workspace._review_drafts.clear()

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

    def test_project_home_shows_requested_columns_and_click_switches_dimensions(self):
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
        self.app.processEvents()
        table = home.table
        self.assertEqual([table.horizontalHeaderItem(col).text() for col in range(table.columnCount())],
                         ["字库名称", "抠图算法", "分字算法", "单字尺寸（毫米）", "单字格式",
                          "DPI", "原图", "已初始化", "单字提取", "总单字数", "操作"])
        self.assertEqual([table.item(0, col).text() for col in range(home.ACTION_COLUMN)],
                         ["测试字库", "抠图算法-谢福平手书", "分字算法-谢福平手书", "50.80 × 76.20 毫米",
                          "PNG", "300", "2", "2", "2", "24"])
        buttons = {widget.text() for widget in self.window.findChildren(QPushButton) if widget.isVisible()}
        self.assertTrue({"新建字库", "进入字库添加", "修改", "删除"}.issubset(buttons))
        self.assertFalse({"字库项目", "字库添加", "处理方案", "返回首页"} & buttons)

        header = table.horizontalHeader()
        for unit, size in (("像素", "600 × 900 像素"), ("毫米", "50.80 × 76.20 毫米")):
            point = QPoint(header.sectionViewportPosition(3) + header.sectionSize(3) // 2, header.height() // 2)
            QTest.mouseClick(header.viewport(), Qt.MouseButton.LeftButton, pos=point)
            self.assertEqual(table.horizontalHeaderItem(3).text(), f"单字尺寸（{unit}）")
            self.assertEqual(table.item(0, 3).text(), size)
            self.assertFalse(table.horizontalScrollBar().isVisible())

        self.window.workspace_stack.setCurrentIndex(0)
        back = next(widget for widget in self.window.findChildren(QPushButton) if widget.text() == "返回首页")
        self.assertTrue(back.isVisible())
        QTest.mouseClick(back, Qt.MouseButton.LeftButton)
        self.assertIs(self.window.workspace_stack.currentWidget(), home)
        self.assertFalse(back.isVisible())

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
        self.assertEqual(updated.data["bindings"]["characters"]["params"], {"saved": True})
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
        self.assertTrue(page.progress.isVisible())
        wait_for_stage()
        self.assertEqual(availability(), [True, False, False])

        def recognize(_, regions, **kwargs):
            regions[0].label = "法"
            regions[0].status = "已确认"

        with patch.object(baseline_segmentation, "recognize_regions", side_effect=recognize) as ocr:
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
                    buttons = ((self.window.process_button, self.window.export_button, self.window.cancel_batch_button)
                               if module == 0 else (self.workspace.analyze_button, self.workspace.export_button,
                                                    self.workspace.cancel_button))
                    self.assertTrue(all(button.isVisible() for button in buttons))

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
        self.app.sendEvent(editor, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Alt,
                                           Qt.KeyboardModifier.AltModifier))
        # 滚轮消息缺少 Alt 修饰键，Qt 将事件交给获得焦点的编辑控件。
        wheel(editor, global_point, QPoint(0, 120))
        self.assertGreater(canvas.zoom, 1.0)
        self.assertTrue(editor.hasFocus())
        self.assertLess((canvas._image_position(point) - anchor).manhattanLength(), 1e-6)
        self.app.sendEvent(editor, QKeyEvent(QEvent.Type.KeyRelease, Qt.Key.Key_Alt, no_modifier))
        # 部分设备会通过水平轴发送带修饰键的滚轮增量。
        wheel(editor, global_point, QPoint(120, 0), Qt.KeyboardModifier.AltModifier)
        self.assertAlmostEqual(canvas.zoom, 1.3225)
        self.assertLess((canvas._image_position(point) - anchor).manhattanLength(), 1e-6)
        wheel(editor, editor.mapToGlobal(QPointF(editor.rect().center())), QPoint(0, -120),
              Qt.KeyboardModifier.AltModifier)
        self.assertAlmostEqual(canvas.zoom, 1.3225)
        wheel(canvas, global_point, QPoint(0, -120))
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

    def choose_unsaved_action(self, text):
        def click():
            box = self.app.activeModalWidget()
            self.assertIsInstance(box, QMessageBox)
            self.assertEqual({b.text() for b in box.buttons()}, {"保存并继续", "放弃修改", "取消"})
            next(b for b in box.buttons() if b.text() == text).click()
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
