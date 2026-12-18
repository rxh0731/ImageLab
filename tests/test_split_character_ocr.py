"""验证独立提取、已保存字形识别及旧字库兼容性。"""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from app import character_project, ocr, ocr_models
from app.character_project import (DEFAULT_SETTINGS, CharacterCancelled, analyze_page,
    fingerprint, load_record, ocr_is_complete, pending_ocr_uids,
    recognize_saved_page, save_record, saved_character_paths, sync_exports)
from app.library_project import algorithm_parameters, published_binding
from app.segmentation import CharacterRegion


class SavedGlyphOCRTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(prefix="imagelab_split_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "字帖035.png"
        self.output = self.root / "单字"
        self.image = Image.new("RGBA", (180, 180))
        self.addCleanup(self.image.close)
        self.image.paste((30, 40, 50, 255), (115, 15, 155, 65))
        self.image.paste((30, 40, 50, 255), (115, 105, 155, 155))
        self.image.save(self.source, dpi=(300, 300))
        regions = [CharacterRegion(110, 10, 50, 60, ocr_pending=True),
                   CharacterRegion(110, 100, 50, 60, ocr_pending=True)]
        self.record = {"version": 1, "source": str(self.source), "fingerprint": fingerprint(self.source),
            "dpi": [300, 300], "reading_order": "vertical_rl", "size": [180, 180],
            "regions": [asdict(region) for region in regions], "exports": {},
            "analyzed": True, "glyph_naming": "sequence", "ocr_completed": False}
        self.binding = published_binding("ocr", ocr_models.DEFAULT_MODEL, "测试识别", 
            algorithm_parameters("ocr", ocr_models.DEFAULT_MODEL))
        sync_exports(self.image, self.record, self.output, DEFAULT_SETTINGS)

    def engine(self):
        engine = Mock(batch_size=2)
        engine.recognize.side_effect = lambda images: [("法", .99)] * len(images)
        engine.prediction_cache_info.return_value = {"hits": 0}
        return engine

    def test_extraction_has_no_ocr_and_saves_sequence_names(self):
        with patch.object(character_project, "segment_page_regions",
                return_value=[CharacterRegion(110, 100, 50, 60), CharacterRegion(110, 10, 50, 60)]), patch.object(
                character_project, "recognize_with_model", side_effect=AssertionError("提取阶段不能识别")):
            image, record = analyze_page(self.source, "vertical_rl", recognize=False)
        with image:
            from app.character_order import ordered_character_records
            record["regions"] = ordered_character_records(record)
            paths = sync_exports(image, record, self.root / "新提取", DEFAULT_SETTINGS)
        self.assertEqual([path.name for path in paths], ["字帖035-001.png", "字帖035-002.png"])
        self.assertTrue(all(region["ocr_pending"] for region in record["regions"]))
        self.assertFalse(record["ocr_completed"])
        self.assertNotIn("ocr_model", record)
        self.assertEqual([region["y"] for region in record["regions"]], [10, 100])

    def test_every_model_reads_saved_glyphs_and_retains_original_file_bytes(self):
        paths = saved_character_paths(self.output, self.record)
        original = {path: path.read_bytes() for path in paths}
        for model_id in ocr_models.MODELS:
            binding = published_binding("ocr", model_id, "识别模型", algorithm_parameters("ocr", model_id))
            with self.subTest(model=model_id), patch.object(ocr_models, "get_engine", return_value=self.engine()), patch(
                    "app.ocr.prepare_saved_character", wraps=ocr.prepare_saved_character) as prepare:
                result = recognize_saved_page(self.output, self.record, binding, None)
            self.assertEqual([call.args[0] for call in prepare.call_args_list], paths)
            self.assertTrue(result["ocr_completed"])
            self.assertTrue(all(region["label"] == "法" for region in result["regions"]))
            sync_exports(None, result, self.output, result["export_settings"])
            self.assertEqual({path: path.read_bytes() for path in paths}, original)
        self.assertTrue(all(region["ocr_pending"] for region in self.record["regions"]))

    def test_partial_recognition_retains_other_manual_reviews(self):
        self.record["regions"][1].update(label="語", status="已确认", manually_reviewed=True, ocr_pending=False)
        engine = self.engine()
        with patch.object(ocr_models, "get_engine", return_value=engine):
            result = recognize_saved_page(self.output, self.record, self.binding, None, pending_only=True)
        self.assertEqual(len(engine.recognize.call_args.args[0]), 1)
        self.assertEqual(result["regions"][1], self.record["regions"][1])
        self.assertFalse(result["regions"][0]["manually_reviewed"])
        self.assertTrue(result["ocr_completed"])

    def test_incremental_recognition_includes_unattempted_unrecognized_glyphs(self):
        self.record["regions"][0].update(label="未识别", ocr_pending=False)
        self.record["regions"][1].update(label="", ocr_pending=True)
        self.assertEqual(pending_ocr_uids(self.record),
                         {region["uid"] for region in self.record["regions"]})
        engine = self.engine()
        with patch.object(ocr_models, "get_engine", return_value=engine):
            result = recognize_saved_page(self.output, self.record, self.binding, None, pending_only=True)
        self.assertEqual(len(engine.recognize.call_args.args[0]), 2)
        self.assertTrue(result["ocr_completed"])
        self.assertTrue(ocr_is_complete(result))

    def test_attempted_empty_result_is_not_recognized_repeatedly(self):
        first = self.record["regions"][0]
        first.update(label="未识别", ocr_pending=False)
        first_path = saved_character_paths(self.output, self.record, [
            character_project.regions_from_record(self.record)[0]])[0]
        self.record.setdefault("ocr_sources", {})[first["uid"]] = fingerprint(first_path)
        self.assertEqual(pending_ocr_uids(self.record), {self.record["regions"][1]["uid"]})
        engine = self.engine()
        with patch.object(ocr_models, "get_engine", return_value=engine):
            result = recognize_saved_page(self.output, self.record, self.binding, None, pending_only=True)
        self.assertEqual(len(engine.recognize.call_args.args[0]), 1)
        self.assertEqual(result["regions"][0]["label"], "未识别")
        self.assertTrue(result["ocr_completed"])

    def test_unrecognized_glyph_with_stale_source_keeps_page_incomplete(self):
        region = self.record["regions"][0]
        region.update(label="未识别", ocr_pending=False)
        self.record["regions"][1].update(label="者", ocr_pending=False)
        path = saved_character_paths(self.output, self.record,
                                     [character_project.regions_from_record(self.record)[0]])[0]
        self.record.setdefault("ocr_sources", {})[region["uid"]] = {"size": 0, "mtime_ns": 0}
        self.record["ocr_completed"] = True
        self.assertFalse(ocr_is_complete(self.record))
        self.assertEqual(pending_ocr_uids(self.record), {region["uid"]})
        self.record["ocr_sources"][region["uid"]] = fingerprint(path)
        self.assertTrue(ocr_is_complete(self.record))

    def test_cancel_and_engine_failure_retain_saved_record_and_glyphs(self):
        original = deepcopy(self.record)
        for failure in (CharacterCancelled(), RuntimeError("识别失败")):
            with self.subTest(error=type(failure)), patch.object(ocr_models, "get_engine", side_effect=failure):
                with self.assertRaises(type(failure)):
                    recognize_saved_page(self.output, self.record, self.binding, None)
            self.assertEqual(self.record, original)
            self.assertEqual(load_record(self.output, self.source), original)
        with self.assertRaises(CharacterCancelled):
            recognize_saved_page(self.output, self.record, self.binding, None, cancelled=lambda: True)

    def test_changed_or_missing_saved_glyph_and_changed_box_are_rejected(self):
        path = saved_character_paths(self.output, self.record)[0]
        self.record["regions"][0]["width"] += 1
        with self.assertRaisesRegex(ValueError, "字框"):
            saved_character_paths(self.output, self.record)
        self.record["regions"][0]["width"] -= 1
        path.write_bytes("外部修改".encode("utf-8"))
        with self.assertRaisesRegex(ValueError, "已改变"):
            saved_character_paths(self.output, self.record)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "缺失"):
            saved_character_paths(self.output, self.record)

    def test_legacy_names_are_preserved_when_ocr_result_is_saved(self):
        record = deepcopy(self.record)
        record.pop("glyph_naming")
        record["regions"][0].update(label="語", ocr_pending=False)
        record["regions"][1].update(label="者", ocr_pending=False)
        sync_exports(self.image, record, self.output, DEFAULT_SETTINGS)
        names = [entry["name"] for entry in record["exports"].values()]
        with patch.object(ocr_models, "get_engine", return_value=self.engine()):
            result = recognize_saved_page(self.output, record, self.binding, None)
        sync_exports(None, result, self.output, result["export_settings"])
        self.assertEqual([entry["name"] for entry in result["exports"].values()], names)


class SplitWorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests import test_workspace_layout
        test_workspace_layout.WorkspaceLayoutTests.setUpClass()
        cls.app = test_workspace_layout.WorkspaceLayoutTests.app

    def setUp(self):
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QMessageBox
        from tests import test_workspace_layout
        test_workspace_layout.WorkspaceLayoutTests.setUp(self)
        self.addCleanup(lambda: setattr(self.workspace, "page_dirty", False))
        patch.object(self.workspace, "_message", side_effect=lambda title, message: self.fail(f"{title}：{message}")).start()
        self.unexpected_dialogs = []
        def close_unexpected_dialog():
            dialog = self.app.activeModalWidget()
            if isinstance(dialog, QMessageBox):
                self.unexpected_dialogs.append((dialog.windowTitle(), dialog.text()))
                dialog.reject()
        self.dialog_guard = QTimer(interval=1000)
        self.dialog_guard.timeout.connect(close_unexpected_dialog)
        self.dialog_guard.start()
        self.addCleanup(self.dialog_guard.stop)
        self.addCleanup(lambda: self.assertEqual(self.unexpected_dialogs, []))

    def wait(self):
        from tests import test_workspace_layout
        test_workspace_layout.WorkspaceLayoutTests.wait(self)

    def open_library(self):
        from tests import test_workspace_layout
        return test_workspace_layout.WorkspaceLayoutTests.open_character_library(self, stage="extract")

    def extract(self):
        project = self.open_library()
        workspace = self.workspace
        with patch.object(character_project, "segment_page_regions", side_effect=lambda *_: [
                CharacterRegion(12, 12, 35, 25), CharacterRegion(15, 40, 30, 30)]), patch.object(
                character_project, "recognize_with_model", side_effect=AssertionError("提取时不能运行识别")):
            workspace.analyze_button.click()
            self.wait()
            workspace.panel.confirm_page_button.click()
            self.wait()
            # 审核后工作区会自动进入下一页，后续测试从第一页开始。
            workspace.load_page(0)
            self.wait()
        return project

    def test_extraction_approval_moves_to_next_page_after_save(self):
        project = self.open_library()
        workspace = self.workspace
        with patch.object(character_project, "segment_page_regions", return_value=[
                CharacterRegion(12, 12, 35, 25)]), patch.object(
                character_project, "recognize_with_model", side_effect=AssertionError("提取时不能识别")):
            workspace.analyze_button.click()
            self.wait()
            self.assertEqual(workspace.current_index, 0)
            workspace.panel.confirm_page_button.click()
            self.wait()
        self.assertEqual(workspace.current_index, 1)
        self.assertFalse(workspace.page_dirty)
        saved = load_record(project.characters, workspace.files[0])
        self.assertTrue(saved["regions"][0]["segmentation_reviewed"])

    def test_extract_and_ocr_home_entries_and_independent_save(self):
        from PySide6.QtWidgets import QPushButton
        project = self.extract()
        workspace = self.workspace
        panel = workspace.panel
        self.assertEqual(workspace.workflow_stage, "extract")
        self.assertTrue(panel.confirm_page_button.isVisible())
        self.assertEqual(panel.confirm_page_button.text(), "通过审核")
        self.assertFalse(workspace.reference_checkbox.isVisible())
        self.assertTrue(panel.merge_button.isVisible())
        self.assertIsNone(panel.result_table.cellWidget(0, 2))
        self.assertIn("字帖001-001.png", panel.sequence_filename.text())
        saved = load_record(project.characters, workspace.files[0])
        original = {path: path.read_bytes() for path in saved_character_paths(project.characters, saved)}
        self.window.show_library_home()
        home = self.window.project_home
        self.assertTrue(any("OCR识别" in button.text() for button in home.stage_buttons))
        home.open_stage("ocr")
        self.wait()
        self.assertEqual(workspace.workflow_stage, "ocr")
        self.assertEqual(len(workspace.files), 1)
        self.assertFalse(workspace.panel.merge_button.isVisible())
        self.assertFalse(workspace.panel.preview.editing_enabled)
        self.assertTrue(workspace.reference_checkbox.isVisible())
        self.assertFalse(any(button.text() in ("单字提取", "OCR识别", "进入单字提取", "进入OCR识别")
            for button in workspace.findChildren(QPushButton) if button.isVisible()))
        with patch.object(ocr_models, "get_engine", return_value=SavedGlyphOCRTests.engine(self)):
            workspace.analyze_button.click()
            self.wait()
        self.assertEqual(workspace.panel.result_table.cellWidget(0, 2).text(), "法")
        self.assertTrue(workspace.panel.confirm_page_button.isVisible())
        workspace.panel.confirm_page_button.click()
        workspace.export_button.click()
        self.wait()
        self.assertTrue(all(region["manually_reviewed"] for region in load_record(
            project.characters, workspace.files[0])["regions"]))
        self.assertEqual({path: path.read_bytes() for path in original}, original)

    def test_manual_sequence_and_undo_keep_labels_on_correct_boxes(self):
        project = self.extract()
        panel = self.workspace.panel
        original = [region.uid for region in panel.regions]
        panel.result_table.setCurrentCell(0, 0)
        panel.move_sequence(1)
        self.assertEqual([region.uid for region in panel.regions], list(reversed(original)))
        self.assertEqual(panel.preview.region_numbers, ["1.2", "1.1"])
        self.assertTrue(panel.order_manual)
        panel.undo_review()
        self.assertEqual([region.uid for region in panel.regions], original)
        self.assertFalse(panel.order_manual)
        panel.result_table.setCurrentCell(0, 0)
        panel.move_sequence(1)
        self.workspace.export_button.click()
        self.wait()
        record = load_record(project.characters, self.workspace.files[0])
        self.assertEqual(record["regions"][0]["uid"], original[1])
        self.assertEqual(record["exports"][original[1]]["name"], "字帖001-001.png")
        self.workspace.load_page(0)
        self.wait()
        self.assertEqual([region.uid for region in self.workspace.panel.regions], list(reversed(original)))

    def test_batch_extraction_and_recognition_use_separate_algorithms(self):
        from app import desktop
        project = self.open_library()
        workspace = self.workspace
        with patch.object(desktop, "batch_existing_choice", return_value=False), patch.object(
                character_project, "segment_page_regions", side_effect=lambda *_: [CharacterRegion(10, 10, 45, 70)]), patch.object(
                character_project, "recognize_with_model", side_effect=AssertionError("提取阶段不能运行识别")):
            workspace.batch_button.click()
            self.wait()
        self.assertEqual(len(workspace.records), 2)
        source = workspace.files[0]
        missed = load_record(project.characters, source)
        missed["ocr_completed"] = True
        missed["regions"][0]["ocr_pending"] = False
        save_record(project.characters, missed)
        self.window.open_library_stage(project, "ocr")
        self.wait()
        with patch.object(desktop, "batch_existing_choice", return_value=False), patch.object(
                ocr_models, "get_engine", return_value=SavedGlyphOCRTests.engine(self)), patch.object(
                character_project, "segment_page_regions", side_effect=AssertionError("识别阶段不能分字")):
            workspace.batch_button.click()
            self.wait()
        self.assertTrue(all(character_project.ocr_is_complete(load_record(project.characters, path))
                            for path in workspace.files))
        self.assertEqual(load_record(project.characters, source)["regions"][0]["label"], "法")
        with patch.object(desktop, "batch_existing_choice", return_value=False), patch.object(
                ocr_models, "get_engine", side_effect=AssertionError("已完成页面应跳过")):
            workspace.batch_button.click()
            self.wait()
        self.assertIn("跳过 2 张", workspace.status.text())


if __name__ == "__main__":
    unittest.main()
