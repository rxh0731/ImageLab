"""验证各功能的位置持久保存、字库隔离和失效记录回退。"""
import json
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image, ImageDraw
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from app import desktop
from app.character_project import fingerprint, save_record, sync_exports
from app.library_project import LibraryProject, algorithm_parameters
from app.segmentation import CharacterRegion
from app.workspace_position import decode_view, position_index


class WorkspacePositionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = TemporaryDirectory(prefix="imagelab_positions_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "样图"
        self.source.mkdir()
        for index in range(3):
            with Image.new("RGBA", (240, 240)) as image:
                draw = ImageDraw.Draw(image)
                for row in range(4):
                    x, y = 20 + row % 2 * 100, 20 + row // 2 * 100
                    draw.rectangle((x + 5, y + 5, x + 20 + row * 3, y + 50), fill="black")
                image.putpixel((230, 230 - index), (index + 1, 0, 0, 255))
                image.save(self.source / f"字帖{index + 1:03d}.png", dpi=(300, 300))
        for name, value in (("ROOT", self.root), ("PREVIEW_CACHE", self.root / "cache"),
                            ("TEMPLATES", self.root / "templates")):
            item = patch.object(desktop, name, value)
            item.start()
            self.addCleanup(item.stop)
        self.project = self.make_project("甲字库")
        self.window = self.make_window()

    def make_project(self, name):
        bindings = {stage: {"algorithm": identity, "template": "测试",
                            "params": algorithm_parameters(stage, identity)}
                    for stage, identity in (("cleanup", "cleanup-shiefuping-v2"),
                                             ("characters", "characters-shiefuping-v1"))}
        project = LibraryProject.create(self.root / "字库", name, self.source, False,
            {"width": 100, "height": 120, "dpi": 300, "format": "png"}, bindings, lambda *_: None)
        for original in project.originals:
            with Image.open(original) as image:
                source = project.save_initialized(original, image, (300, 300), {}, manual=True)
            regions = [CharacterRegion(20 + row % 2 * 100, 20 + row // 2 * 100, 60, 70,
                                       label, "已确认") for row, label in enumerate("法如是聞")]
            record = {"version": 1, "source": str(source.resolve()), "fingerprint": fingerprint(source),
                      "size": [240, 240], "dpi": [300, 300], "dpi_missing": False,
                      "reading_order": "vertical_rl", "regions": [asdict(region) for region in regions],
                      "exports": {}, "analyzed": True}
            with Image.open(source) as image:
                sync_exports(image, record, project.characters, project.character_parameters())
            save_record(project.characters, record)
        return project

    def make_window(self):
        window = desktop.MainWindow(project_mode=True)
        window.resize(1280, 800)
        window.show()

        def close():
            window._edited_dirty = False
            window.current_saved = True
            window.character_workspace.page_dirty = False
            window.close()
        self.addCleanup(close)
        return window

    def wait_for(self, condition):
        deadline = monotonic() + 15
        while monotonic() < deadline:
            self.app.processEvents()
            if condition():
                self.app.processEvents()
                return
            QTest.qWait(5)
        self.fail("等待位置恢复超时")

    def open_stage(self, stage, project=None):
        self.window.open_library_stage(project or self.project, stage)
        self.wait_for(lambda: not self.window.library_busy()
                      and not self.window._cleanup_preview_workers)

    def test_cleanup_restart_and_project_isolation(self):
        self.open_stage(0)
        self.window.change_file(1)
        self.wait_for(lambda: not self.window._cleanup_preview_workers)
        source = self.window.source
        self.window.original_view.set_view_state(2.5, QPointF(31, -22))
        self.window.cleaned_view.set_view_state(2.5, QPointF(31, -22))
        self.window.cleanup_file_search.setText("002")
        self.window.show_library_home()
        other = self.make_project("乙字库")
        self.open_stage(0, other)
        self.assertEqual(self.window.current_index, 0)
        self.assertEqual(self.window.cleanup_file_search.text(), "")
        self.window.show_library_home()
        self.open_stage(0)
        self.assertEqual(self.window.source, source)
        self.assertEqual(self.window.original_view.zoom, 2.5)
        self.assertEqual(self.window.cleaned_view.pan, QPointF(31, -22))
        self.assertEqual(self.window.cleanup_file_search.text(), "002")
        self.window.close()
        self.window = self.make_window()
        self.open_stage(0)
        self.assertEqual(self.window.source, source)
        self.assertEqual(self.window.original_view.zoom, 2.5)
        self.assertEqual(self.window.cleaned_view.pan, QPointF(31, -22))
        state = json.loads((self.root / "cache" / "工作区位置.json").read_text(encoding="utf-8"))
        self.assertEqual(len([key for key in state if key.endswith("::原图初始化")]), 2)

    def test_extraction_and_ocr_keep_separate_pages_selection_and_view(self):
        self.open_stage(1)
        workspace = self.window.character_workspace
        workspace.load_page(1)
        self.wait_for(lambda: not workspace.busy())
        workspace.panel.result_table.setCurrentCell(2, 0)
        uid = workspace.panel.regions[2].uid
        workspace.panel.preview.zoom, workspace.panel.preview.pan = 2.0, QPointF(18, 27)
        self.window.show_library_home()
        self.open_stage("ocr")
        self.assertEqual(workspace.current_index, 0)
        workspace.load_page(2)
        self.wait_for(lambda: not workspace.busy())
        workspace.panel.preview.zoom, workspace.panel.preview.pan = 3.0, QPointF(-24, 35)
        workspace.panel.confidence_filter.setCurrentIndex(2)
        self.window.show_library_home()
        self.open_stage(1)
        self.assertEqual(workspace.current_index, 1)
        self.assertEqual(workspace.panel.regions[workspace.panel.result_table.currentRow()].uid, uid)
        self.assertEqual(workspace.panel.preview.zoom, 2.0)
        self.assertEqual(workspace.panel.preview.pan, QPointF(18, 27))
        self.assertFalse(workspace.page_dirty)
        self.window.show_library_home()
        self.open_stage("ocr")
        self.assertEqual(workspace.current_index, 2)
        self.assertEqual(workspace.panel.preview.zoom, 3.0)
        self.assertEqual(workspace.panel.confidence_filter.currentIndex(), 2)
        self.assertFalse(workspace.page_dirty)

    def test_coordination_and_export_keep_glyph_and_filters(self):
        self.open_stage(2)
        stage = self.window.library_coordination
        stage.navigate(2)
        stage.select(stage.shown()[2])
        uid = stage.current.uid
        self.window.show_library_home()
        self.open_stage(2)
        self.assertEqual(stage.current.uid, uid)
        self.assertEqual(stage.indices[0], 2)
        self.window.show_library_home()
        self.open_stage(3)
        stage = self.window.library_export
        stage.source.setCurrentIndex(stage.source.findData("extracted"))
        stage.search.setText("法")
        stage.scope.setCurrentIndex(stage.scope.findData("checked"))
        stage.naming_choice.setCurrentIndex(1)
        stage.fields[0].setCurrentIndex(stage.fields[0].findData("page"))
        stage.separator.setText("_")
        stage.grid.item(0).setCheckState(Qt.CheckState.Checked)
        checked = set(stage.checked)
        self.window.show_library_home()
        self.open_stage(3)
        self.assertEqual(stage.search.text(), "法")
        self.assertEqual(stage.source.currentData(), "extracted")
        self.assertEqual(stage.scope.currentData(), "checked")
        self.assertEqual(stage.fields[0].currentData(), "page")
        self.assertEqual(stage.separator.text(), "_")
        self.assertEqual(stage.checked, checked)

    def test_duplicate_keeps_group_candidate_and_filters_without_confirming(self):
        self.open_stage(4)
        stage = self.window.library_duplicate
        self.assertGreater(len(stage.groups), 1)
        stage.same_name_only.setChecked(True)
        stage.pending_only.setChecked(False)
        stage.group_list.setCurrentRow(1)
        stage.candidate_list.setCurrentRow(1)
        state = stage.capture_position()
        decisions = dict(stage.decisions)
        self.window.show_library_home()
        self.open_stage(4)
        self.assertEqual(stage.capture_position()["digest"], state["digest"])
        self.assertEqual(stage.capture_position()["selected"], state["selected"])
        self.assertTrue(stage.same_name_only.isChecked())
        self.assertFalse(stage.pending_only.isChecked())
        self.assertEqual(stage.decisions, decisions)

    def test_algorithm_restores_sample_view_and_discards_trial_results(self):
        self.window.show_algorithm_adjustment()
        stage = self.window.algorithm_adjustment
        stage.set_sample_directory(self.source)
        stage.scan_samples()
        self.wait_for(lambda: stage.trial_worker is None and stage.sample is not None)
        stage._go_to_sample(1)
        self.wait_for(lambda: stage.trial_worker is None and stage.sample_index == 1)
        sample = stage.sample
        stage.original_view.set_view_state(4.0, QPointF(22, -31))
        self.window.show_library_home()
        self.wait_for(lambda: self.window.workspace_stack.currentWidget() is self.window.project_home)
        self.assertIsNone(stage.sample)
        self.window.show_algorithm_adjustment()
        self.wait_for(lambda: stage.trial_worker is None and stage.sample is not None)
        self.assertEqual(stage.sample, sample)
        self.assertEqual(stage.original_view.zoom, 4.0)
        self.assertEqual(stage.original_view.pan, QPointF(22, -31))
        self.assertIsNone(stage.cleaned)
        self.assertIsNone(stage.regions)

    def test_import_restores_scanned_selection_and_synchronized_preview(self):
        home = self.window.project_home
        home.open_import()
        stage = home.import_page
        stage.form.source.setText(str(self.source))
        stage.start_scan()
        self.wait_for(lambda: home.task is None and stage.scan is not None)
        stage.table.selectRow(1)
        self.wait_for(lambda: stage.preview_worker is None and stage.pending_preview is None)
        source = stage.capture_position()["source"]
        for view in stage.views:
            view.set_view_state(2.2, QPointF(9, -18))
        self.window.show_library_home()
        home.open_import()
        self.wait_for(lambda: home.task is None and stage.scan is not None and stage.preview_worker is None)
        self.assertEqual(stage.capture_position()["source"], source)
        self.assertEqual(stage.table.currentRow(), 1)
        self.assertEqual(stage.views[0].zoom, 2.2)
        self.assertEqual(stage.views[1].zoom, 2.2)
        self.assertEqual(stage.views[1].pan, QPointF(9, -18))

    def test_missing_page_falls_back_and_invalid_position_is_ignored(self):
        key = f"{self.project.directory.resolve()}::单字提取"
        self.window._workspace_positions[key] = {"source": "已经删除.png", "index": 999,
                                                 "view": {"zoom": "无效", "pan": [0, 0]}}
        self.open_stage(1)
        self.assertEqual(self.window.character_workspace.current_index, 2)
        self.assertEqual(self.window.character_workspace.panel.preview.zoom, 1)
        self.assertIsNone(decode_view({"zoom": 3, "pan": [float("nan"), 0]}))
        self.assertEqual(position_index("错误", 3), 0)
        self.assertEqual(position_index(999, 3), 2)
        (self.root / "cache").mkdir(exist_ok=True)
        (self.root / "cache" / "工作区位置.json").write_text("{", encoding="utf-8")
        self.assertEqual(self.window._read_workspace_positions(), {})

    def test_cancel_leaving_does_not_save_or_change_workspace(self):
        self.open_stage(0)
        self.window._edited_dirty = True
        self.window.current_saved = False
        state = dict(self.window._workspace_positions)
        def cancel(dialog):
            dialog._chosen = next(button for button in dialog.buttons() if button.text() == "取消")
        with patch.object(QMessageBox, "exec", cancel), patch.object(
                QMessageBox, "clickedButton", lambda dialog: dialog._chosen):
            self.window.show_library_home()
        self.assertEqual(self.window.workspace_stack.currentIndex(), 0)
        self.assertEqual(self.window._workspace_positions, state)
        self.assertTrue(self.window._edited_dirty)
