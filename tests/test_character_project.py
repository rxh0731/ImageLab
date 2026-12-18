import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QApplication, QAbstractSpinBox, QComboBox
from PySide6.QtTest import QTest

from app.character_project import (CharacterCancelled, analyze_page, fingerprint,
    load_record, page_files, regions_from_record, save_record, source_resolution, sync_exports, needs_export_pixels,
    refresh_record_geometry, write_thumbnails, segment_page_regions)
from app.segmentation import CharacterRegion, effective_character_image, trim_character_transparency
from app.exporting import read_dpi, read_text_image, read_layered_tiff
from app import desktop
from app.widgets import NoWheelComboBox, NoWheelDoubleSpinBox, NoWheelSpinBox


class CharacterProjectTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.image = Image.new("RGBA", (180, 180), (0, 0, 0, 0))
        self.image.paste((32, 42, 52, 255), (60, 60, 100, 110))
        self.image.putpixel((60, 70), (90, 80, 70, 128))
        self.addCleanup(self.image.close)
        self.source = self.root / "字帖001.png"
        self.image.save(self.source, dpi=(300, 300))
        self.out = self.root / "output"
        self.region = CharacterRegion(0, 0, 180, 180, "住", "已确认")
        self.record = {"version": 1, "source": str(self.source.resolve()),
                       "fingerprint": fingerprint(self.source), "dpi": [300, 300],
                       "size": [180, 180], "reading_order": "vertical_rl",
                       "regions": [asdict(self.region)], "exports": {}}

    def test_padding_copies_partial_alpha_exactly(self):
        before = np.array(self.image)
        with trim_character_transparency(self.image, 10) as crop:
            self.assertEqual(crop.size, (48, 60))
            self.assertEqual(crop.getpixel((4, 15)), (90, 80, 70, 128))
        np.testing.assert_array_equal(np.array(self.image), before)

    def test_thumbnail_generation_preserves_ambiguous_boundary_review_flag(self):
        self.record["regions"][0]["needs_review"] = True
        write_thumbnails(self.image, self.record, self.out)
        self.assertTrue(self.record["regions"][0]["needs_review"])

    def test_polygon_upgrade_keeps_review_order_labels_and_manual_boundaries(self):
        automatic = CharacterRegion(15, 20, 60, 100, "今", "已确认", manually_reviewed=True)
        manual = CharacterRegion(85, 20, 60, 100, "何", "已确认", boundary_edited=True)
        self.record["regions"] = [asdict(manual), asdict(automatic)]
        self.record["exports"] = {automatic.uid: {"name": "已导出.png"}}
        new_points = [(15, 20), (74, 20), (74, 90), (44, 119), (15, 119)]
        current = [CharacterRegion(15, 20, 60, 100, boundary_mode="polygon", polygon=new_points),
                   CharacterRegion(85, 20, 60, 100, boundary_mode="polygon")]
        with patch("app.character_project.segment_characters", return_value=current):
            updated = refresh_record_geometry(self.image, self.record)
        self.assertEqual(updated["regions"][0], asdict(manual))
        self.assertEqual(updated["regions"][1]["polygon"], new_points)
        self.assertEqual(updated["regions"][1]["uid"], automatic.uid)
        self.assertEqual(updated["regions"][1]["label"], "今")
        self.assertEqual(updated["regions"][1]["status"], "已确认")
        self.assertTrue(updated["pending_export"])

    def test_invisible_remote_residue_does_not_shift_glyph(self):
        self.image.paste((252, 252, 252, 255), (150, 10, 172, 33))
        self.image.putpixel((8, 140), (30, 40, 50, 2))
        before = np.array(self.image)
        with trim_character_transparency(self.image, 10) as cropped:
            self.assertEqual(cropped.size, (48, 60))
            self.assertEqual(cropped.getchannel("A").getbbox(), (4, 5, 44, 55))
            self.assertEqual(cropped.getpixel((4, 15)), (90, 80, 70, 128))
        np.testing.assert_array_equal(np.array(self.image), before)

    def test_faint_detached_dot_and_connected_fringe_survive(self):
        self.image.paste((232, 226, 220, 255), (62, 42, 70, 49))
        self.image.putpixel((59, 70), (100, 100, 100, 1))
        effective, _ = effective_character_image(self.image)
        try:
            self.assertEqual(effective.getpixel((65, 45)), (232, 226, 220, 255))
            self.assertEqual(effective.getpixel((59, 70)), (100, 100, 100, 1))
        finally:
            effective.close()

    def test_entire_pale_glyph_is_not_removed(self):
        with Image.new("RGBA", (100, 100), (0, 0, 0, 0)) as image:
            image.paste((248, 246, 244, 255), (20, 20, 70, 80))
            with trim_character_transparency(image, 10) as crop:
                self.assertEqual(crop.size, (60, 72))
                self.assertEqual(crop.getpixel((5, 6)), (248, 246, 244, 255))

    def test_ambiguous_remote_mark_is_kept_and_flagged(self):
        self.image.paste((237, 237, 237, 255), (150, 10, 160, 20))
        result, flagged = effective_character_image(self.image)
        try:
            self.assertTrue(flagged)
            self.assertEqual(result.getpixel((155, 15))[3], 255)
        finally:
            result.close()

    def test_native_export_keeps_pixels_and_resampling_changes_dimensions(self):
        path = sync_exports(self.image, self.record, self.out, {"format": "png"})[0]
        with Image.open(path) as image:
            self.assertEqual(image.size, (48, 60))
            self.assertEqual(image.getpixel((4, 15)), (90, 80, 70, 128))
        sync_exports(self.image, self.record, self.out,
                     {"format": "png", "use_output_dpi": True, "dpi": 600})
        with Image.open(path) as image:
            self.assertEqual(image.size, (96, 120))
        np.testing.assert_allclose(read_dpi(path), (600, 600), atol=.01)

    def test_anisotropic_source_dpi_is_preserved_or_resampled_per_axis(self):
        self.record["dpi"] = [600, 300]
        path = sync_exports(self.image, self.record, self.out, {"format": "png"})[0]
        np.testing.assert_allclose(read_dpi(path), (600, 300), atol=.01)
        sync_exports(self.image, self.record, self.out,
                     {"format": "png", "use_output_dpi": True, "dpi": 600})
        with Image.open(path) as image:
            self.assertEqual(image.size, (48, 120))

    def test_missing_dpi_requires_explicit_choice(self):
        self.record["dpi_missing"] = True
        with self.assertRaisesRegex(ValueError, "缺少有效 DPI"):
            sync_exports(self.image, self.record, self.out, {})
        path = sync_exports(self.image, self.record, self.out,
                            {"allow_missing_dpi": True, "fallback_dpi": 450})[0]
        # PNG 按整数像素每米保存分辨率，任意 DPI 值都会量化。
        np.testing.assert_allclose(read_dpi(path), (450, 450), atol=.02)

    def test_label_correction_updates_filename_without_reencoding_png(self):
        path = sync_exports(self.image, self.record, self.out, {})[0]
        original_bytes = path.read_bytes()
        self.record["regions"][0]["label"] = "法"
        with patch("app.character_project.export_image") as export:
            corrected = sync_exports(self.image, self.record, self.out, {})[0]
            export.assert_not_called()
        self.assertFalse(path.exists())
        self.assertEqual(corrected.name, "法-字帖001-001.png")
        self.assertEqual(corrected.read_bytes(), original_bytes)
        self.assertEqual(load_record(self.out, self.source)["regions"][0]["label"], "法")

    def test_repeat_export_needs_no_page_decode_and_changed_dpi_does(self):
        sync_exports(self.image, self.record, self.out, {})
        self.assertFalse(needs_export_pixels(self.record, self.out, {}))
        with patch("app.character_project.export_image") as export:
            paths = sync_exports(None, self.record, self.out, {})
            export.assert_not_called()
        self.assertTrue(paths[0].is_file())
        self.assertTrue(needs_export_pixels(self.record, self.out,
                                           {"use_output_dpi": True, "dpi": 600}))

    def test_layer_name_follows_corrected_filename(self):
        path = sync_exports(self.image, self.record, self.out,
                            {"format": "tif", "white_background": True})[0]
        self.record["regions"][0]["label"] = "法"
        corrected = sync_exports(self.image, self.record, self.out,
                                 {"format": "tif", "white_background": True})[0]
        self.assertFalse(path.exists())
        self.assertEqual(read_layered_tiff(corrected)[-1].name, corrected.stem)
        with read_text_image(corrected) as image:
            self.assertEqual(image.getpixel((4, 15)), (90, 80, 70, 128))

    def test_foreign_file_conflict_does_not_overwrite(self):
        folder = self.out / self.source.stem
        folder.mkdir(parents=True)
        foreign = folder / "住-字帖001-001.png"
        foreign.write_bytes(b"user-owned file")
        with self.assertRaises(FileExistsError):
            sync_exports(self.image, self.record, self.out, {})
        self.assertEqual(foreign.read_bytes(), b"user-owned file")

    def test_external_edit_is_preserved_when_label_is_corrected(self):
        path = sync_exports(self.image, self.record, self.out, {})[0]
        path.write_bytes(b"external correction")
        self.record["regions"][0]["label"] = "法"
        sync_exports(self.image, self.record, self.out, {})
        self.assertEqual(path.read_bytes(), b"external correction")

    def test_cancel_before_commit_keeps_existing_files(self):
        path = sync_exports(self.image, self.record, self.out, {})[0]
        before = path.read_bytes()
        self.record["regions"][0]["label"] = "法"
        calls = []
        def progress(*_):
            calls.append(True)
        with self.assertRaises(CharacterCancelled):
            sync_exports(self.image, self.record, self.out, {}, progress=progress,
                         cancelled=lambda: bool(calls))
        self.assertEqual(path.read_bytes(), before)
        self.assertFalse((path.parent / "法-字帖001-001.png").exists())

    def test_source_replaced_during_staging_does_not_commit(self):
        path = sync_exports(self.image, self.record, self.out, {})[0]
        before = path.read_bytes()
        self.record["regions"][0]["label"] = "法"
        with self.assertRaisesRegex(ValueError, "导出期间输入图片已改变"):
            sync_exports(self.image, self.record, self.out, {},
                         progress=lambda *_: self.source.write_bytes(b"new source"))
        self.assertEqual(path.read_bytes(), before)

    def test_failed_record_commit_restores_replaced_and_retired_glyphs(self):
        other = CharacterRegion(60, 60, 40, 50, "法", "已确认")
        self.record["regions"].append(asdict(other))
        paths = sync_exports(self.image, self.record, self.out, {})
        old_record = load_record(self.out, self.source)
        before = {p.name: (p.read_bytes(), fingerprint(p)) for p in paths}
        self.record["regions"][1]["label"] = "佛"
        with patch("app.character_project.save_record", side_effect=PermissionError("校对记录无法提交")):
            with self.assertRaises(PermissionError):
                sync_exports(self.image, self.record, self.out, {"use_output_dpi": True, "dpi": 450})
        self.assertEqual(load_record(self.out, self.source), old_record)
        self.assertEqual(self.record["exports"], old_record["exports"])
        self.assertEqual({p.name: (p.read_bytes(), fingerprint(p)) for p in paths[0].parent.iterdir()}, before)

    def test_target_created_during_staging_is_not_overwritten(self):
        path = self.out / self.source.stem / "住-字帖001-001.png"
        with self.assertRaises(FileExistsError):
            sync_exports(self.image, self.record, self.out, {}, progress=lambda *_: path.write_bytes(b"external"))
        self.assertEqual(path.read_bytes(), b"external")
        self.assertIsNone(load_record(self.out, self.source))

    def test_second_file_publish_failure_restores_first_file(self):
        other = CharacterRegion(60, 60, 40, 50, "法", "已确认")
        self.record["regions"].append(asdict(other))
        paths = sync_exports(self.image, self.record, self.out, {})
        before = {p.name: (p.read_bytes(), fingerprint(p)) for p in paths}
        old_record = load_record(self.out, self.source)
        original_replace = Path.replace

        def fail_second(path, target):
            if target == paths[1] and path.parent.name.startswith(".imagelab-export-"):
                raise PermissionError("模拟第二张图片无法提交")
            return original_replace(path, target)

        with patch.object(Path, "replace", fail_second):
            with self.assertRaises(PermissionError):
                sync_exports(self.image, self.record, self.out, {"use_output_dpi": True, "dpi": 450})
        self.assertEqual(load_record(self.out, self.source), old_record)
        self.assertEqual({p.name: (p.read_bytes(), fingerprint(p)) for p in paths[0].parent.iterdir()}, before)

    def test_rollback_failure_keeps_backup_and_reports_recovery_location(self):
        path = sync_exports(self.image, self.record, self.out, {})[0]
        before = path.read_bytes()
        original_replace = Path.replace

        def fail_restore(source, target):
            if source.parent.name.startswith(".imagelab-backup-"):
                raise PermissionError("模拟恢复失败")
            return original_replace(source, target)

        with patch.object(Path, "replace", fail_restore), patch(
                "app.character_project.save_record", side_effect=PermissionError("模拟记录写入失败")):
            with self.assertRaisesRegex(OSError, "旧文件备份位于"):
                sync_exports(self.image, self.record, self.out, {"use_output_dpi": True, "dpi": 450})
        backups = list(path.parent.glob(".imagelab-backup-*"))
        self.assertEqual(len(backups), 1)
        self.assertEqual((backups[0] / path.name).read_bytes(), before)

    def test_external_record_update_during_staging_is_preserved(self):
        path = sync_exports(self.image, self.record, self.out, {})[0]
        before = path.read_bytes()
        external = deepcopy(self.record)
        external["regions"][0]["label"] = "經"
        with self.assertRaisesRegex(FileExistsError, "校对记录"):
            sync_exports(self.image, self.record, self.out, {"use_output_dpi": True, "dpi": 450},
                         progress=lambda *_: save_record(self.out, external))
        self.assertEqual(load_record(self.out, self.source), external)
        self.assertEqual(path.read_bytes(), before)

    def test_filtered_exports_keep_original_sequence(self):
        other = CharacterRegion(60, 60, 40, 50, "法", "已确认")
        self.record["regions"][0]["status"] = "待校对"
        self.record["regions"].append(asdict(other))
        paths = sync_exports(self.image, self.record, self.out, {}, include_pending=False)
        self.assertEqual([p.name for p in paths], ["法-字帖001-002.png"])

    def test_deleting_all_regions_removes_only_owned_exports(self):
        path = sync_exports(self.image, self.record, self.out, {})[0]
        unrelated = path.parent / "用户保留.png"
        unrelated.write_bytes(b"keep")
        self.record["regions"] = []
        self.assertEqual(sync_exports(self.image, self.record, self.out, {}), [])
        self.assertFalse(path.exists())
        self.assertEqual(unrelated.read_bytes(), b"keep")

    def test_review_save_updates_existing_pending_export_despite_confirmed_scope(self):
        self.record["regions"][0]["status"] = "待校对"
        path = sync_exports(self.image, self.record, self.out, {}, include_pending=True)[0]
        self.record["regions"][0]["label"] = "法"
        result = sync_exports(self.image, self.record, self.out, {}, include_pending=False)
        self.assertEqual(result[0].name, "法-字帖001-001.png")
        self.assertFalse(path.exists())

    def test_source_changed_invalidates_record_and_export(self):
        save_record(self.out, self.record)
        self.source.write_bytes(b"replaced source")
        self.assertIsNone(load_record(self.out, self.source))
        with self.assertRaisesRegex(ValueError, "输入图片已改变"):
            sync_exports(self.image, self.record, self.out, {})

    def test_file_listing_does_not_descend_into_output(self):
        child = self.root / "subdir"
        child.mkdir()
        self.image.save(child / "ignored.png")
        self.assertEqual(page_files(self.root), [self.source])

    def test_opaque_input_analysis_never_changes_rgb_or_alpha(self):
        with Image.new("RGB", (300, 300), "white") as image:
            image.paste((55, 66, 77), (70, 70, 210, 220))
            source = self.root / "opaque.png"
            image.save(source, dpi=(300, 300))
        with patch("app.character_project.recognize_with_model"):
            image, record = analyze_page(source, "horizontal_lr")
        try:
            with Image.open(source) as original:
                np.testing.assert_array_equal(np.array(image), np.array(original.convert("RGBA")))
            self.assertGreater(len(record["regions"]), 0)
        finally:
            image.close()

    def test_shared_segmentation_merges_split_character_and_preserves_order(self):
        regions = [
            CharacterRegion(0, 0, 100, 100),
            CharacterRegion(0, 120, 100, 100),
            CharacterRegion(0, 240, 100, 100),
            CharacterRegion(110, 0, 100, 100),
            CharacterRegion(110, 120, 100, 100),
            CharacterRegion(110, 240, 100, 42),
            CharacterRegion(115, 287, 90, 48),
            CharacterRegion(220, 0, 100, 100),
            CharacterRegion(220, 120, 100, 100),
            CharacterRegion(220, 240, 100, 100),
        ]
        implementation = SimpleNamespace(segment_characters=lambda *_args, **_kwargs: regions)
        with Image.new("RGBA", (320, 360), (0, 0, 0, 0)) as image:
            result = segment_page_regions(image, "vertical_rl", implementation)

        self.assertEqual(len(result), 9)
        self.assertEqual([(region.x, region.y) for region in result], [
            (0, 0), (0, 120), (0, 240),
            (110, 0), (110, 120), (110, 240),
            (220, 0), (220, 120), (220, 240),
        ])
        self.assertTrue(result[5].needs_review)
        self.assertEqual((result[5].width, result[5].height), (100, 95))


class CharacterWorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.addCleanup(patch.stopall)
        patch.object(desktop, "TEMPLATES", self.root / "templates").start()
        patch.object(desktop, "PREVIEW_CACHE", self.root / "cache").start()
        patch.object(desktop, "show_message").start()
        patch.object(desktop, "ask_message", return_value=True).start()
        self.window = desktop.MainWindow()
        self.addCleanup(self.window.close)
        self.workspace = self.window.character_workspace
        self.inputs = self.root / "inputs"
        self.inputs.mkdir()
        self.workspace.output_root = self.root / "characters"
        for i in (1, 2):
            with Image.new("RGBA", (300, 300), (0, 0, 0, 0)) as image:
                image.paste((30, 40, 50, 255), (80, 75, 220, 225))
                image.save(self.inputs / f"字帖{i:03d}.png", dpi=(300, 300))

    def wait(self):
        started = time.monotonic()
        while self.workspace.busy():
            self.app.processEvents()
            QTest.qWait(5)
            if time.monotonic() - started > 15:
                self.fail("Character worker timed out")
        self.app.processEvents()

    def fake_analyze(self, source, order, progress=None, cancelled=lambda: False):
        image = read_text_image(source)
        region = CharacterRegion(40, 30, 220, 240, "未识别", "待校对")
        return image, {"version": 1, "source": str(source.resolve()), "fingerprint": fingerprint(source),
                       "size": list(image.size), "dpi": [300, 300], "reading_order": order,
                       "regions": [asdict(region)], "exports": {}, "analysis_seconds": .01}

    def test_workspace_switch_and_navigation_never_start_processing_or_ocr(self):
        with patch.object(desktop, "process_image") as cleanup, patch("app.character_workspace.analyze_page") as analysis:
            self.workspace.set_source(self.inputs)
            self.wait()
            self.window.workspace_tabs.setCurrentIndex(1)
            self.workspace.navigate(1)
            self.wait()
            self.window.workspace_tabs.setCurrentIndex(0)
            self.window.workspace_tabs.setCurrentIndex(1)
            cleanup.assert_not_called()
            analysis.assert_not_called()
        self.assertEqual(self.workspace.current_index, 1)
        self.assertIsNone(self.window.source)
        self.assertFalse(hasattr(self.workspace.panel, "region_x"))

    def test_batch_unknown_list_correction_and_full_page_review(self):
        self.workspace.set_source(self.inputs)
        self.wait()
        with patch("app.character_workspace.analyze_page", side_effect=self.fake_analyze) as analyze:
            self.workspace.batch_export()
            self.wait()
            self.assertEqual(analyze.call_count, 2)
        self.assertEqual(self.workspace.pending_table.rowCount(), 2)
        self.assertTrue(self.workspace.pending_button.isChecked())
        self.assertIn("总耗时", self.workspace.batch_summary.text())
        old = self.workspace.output_root / "字帖001" / "未识别-字帖001-001.png"
        self.assertTrue(old.exists())
        self.workspace.panel.region_name.setText("住")
        self.workspace.panel.update_region_detail()
        self.assertEqual(self.workspace.pending_table.rowCount(), 1)
        self.assertTrue(self.workspace.panel.regions[0].manually_reviewed)
        # 翻页前先更新修改过的导出文件，再加载第二页。
        self.workspace.navigate(1)
        self.wait()
        self.assertFalse(old.exists())
        self.assertTrue((old.parent / "住-字帖001-001.png").exists())
        self.workspace.page_filter.setCurrentIndex(0)
        self.workspace.navigate(-1)
        self.wait()
        self.assertEqual(self.workspace.panel.regions[0].label, "住")
        self.assertEqual(self.workspace.panel.regions[0].status, "已确认")
        self.assertEqual(self.workspace.current_index, 0)
        with patch("app.character_workspace.analyze_page") as analyze:
            self.workspace.batch_export()
            self.wait()
            analyze.assert_not_called()

    def test_border_drag_records_and_undo_without_numeric_fields(self):
        self.workspace.set_source(self.inputs)
        self.wait()
        with patch("app.character_workspace.analyze_page", side_effect=self.fake_analyze):
            self.workspace.analyze_current()
            self.wait()
        panel = self.workspace.panel
        original = deepcopy(panel.regions[0])
        self.window.show()
        self.window.workspace_tabs.setCurrentIndex(1)
        self.app.processEvents()
        panel.preview.repaint()
        rect = panel.preview._display_rect(0)
        start = QPointF(rect.right(), rect.center().y()).toPoint()
        end = start + QPointF(-18, 0).toPoint()
        QTest.mousePress(panel.preview, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(panel.preview, end)
        QTest.mouseRelease(panel.preview, Qt.MouseButton.LeftButton, pos=end)
        self.assertLess(panel.regions[0].width, original.width)
        restored = load_record(self.workspace.output_root, self.inputs / "字帖001.png")
        self.assertEqual(restored["regions"][0]["width"], panel.regions[0].width)
        panel.undo_review()
        self.assertEqual(panel.regions[0].width, original.width)

    def test_unexported_border_changes_do_not_load_stale_thumbnail(self):
        self.workspace.set_source(self.inputs)
        self.wait()
        with patch("app.character_workspace.analyze_page", side_effect=self.fake_analyze):
            self.workspace.analyze_current()
            self.wait()
        region = self.workspace.panel.regions[0]
        region.width -= 20
        self.workspace.panel._preview_region_edit_finished(0)
        self.workspace.navigate(1)
        self.wait()
        self.workspace.navigate(-1)
        self.wait()
        self.assertNotIn(region.uid, self.workspace.panel._thumbnail_paths)
        self.assertEqual(self.workspace.panel.regions[0].width, region.width)

    def prepare_export_conflict(self):
        self.workspace.set_source(self.inputs)
        self.wait()
        with patch("app.character_workspace.analyze_page", side_effect=self.fake_analyze):
            self.workspace.analyze_current()
            self.wait()
        # 即使之后改为仅导出已确认字，自动保存仍沿用该页原来导出全部字的范围。
        self.workspace.scope.setCurrentIndex(self.workspace.scope.findData(True))
        self.workspace.export_current()
        self.wait()
        entry = next(iter(self.workspace.record["exports"].values()))
        exported = self.workspace.output_root / self.inputs.joinpath("字帖001.png").stem / entry["name"]
        exported.write_bytes(b"external edit: do not overwrite without confirmation")
        region = self.workspace.panel.regions[0]
        region.width -= 10
        self.workspace.panel._preview_region_edit_finished(0)
        self.workspace.scope.setCurrentIndex(self.workspace.scope.findData(False))
        return exported

    def test_overwrite_retry_continues_navigation_and_preserves_export_scope(self):
        exported = self.prepare_export_conflict()
        with patch.object(desktop, "ask_message", return_value=True) as question:
            self.workspace.navigate(1)
            self.wait()
        question.assert_called_once()
        self.assertEqual(self.workspace.current_index, 1)
        self.assertEqual(Path(self.workspace.record["source"]).name, "字帖002.png")
        self.assertIn("字帖002.png", self.workspace.file_label.text())
        saved = load_record(self.workspace.output_root, self.inputs / "字帖001.png")
        self.assertTrue(saved["include_pending"])
        self.assertFalse(saved["pending_export"])
        with Image.open(exported) as image:
            self.assertEqual(image.mode, "RGBA")

    def test_cancel_overwrite_preserves_edits_and_can_navigate_again(self):
        exported = self.prepare_export_conflict()
        before = exported.read_bytes()
        with patch.object(desktop, "ask_message", return_value=False):
            self.workspace.navigate(1)
            self.wait()
        self.assertEqual(self.workspace.current_index, 0)
        self.assertIsNone(self.workspace._next_index)
        self.assertEqual(exported.read_bytes(), before)
        self.assertEqual(load_record(self.workspace.output_root, self.inputs / "字帖001.png")["regions"][0]["width"], 210)
        self.assertIn("已取消覆盖", self.workspace.status.text())
        with patch.object(desktop, "ask_message", return_value=True):
            self.workspace.navigate(1)
            self.wait()
        self.assertEqual(self.workspace.current_index, 1)

    def test_unchanged_name_focus_loss_does_not_dirty_record_or_export(self):
        self.workspace.set_source(self.inputs)
        self.wait()
        with patch("app.character_workspace.analyze_page", side_effect=self.fake_analyze):
            self.workspace.analyze_current()
            self.wait()
        self.workspace.scope.setCurrentIndex(self.workspace.scope.findData(True))
        self.workspace.export_current()
        self.wait()
        panel = self.workspace.panel
        before = deepcopy(self.workspace.record)
        panel.region_name.editingFinished.emit()
        self.assertEqual(self.workspace.record, before)
        self.assertFalse(panel.regions[0].manually_reviewed)
        with patch("app.character_workspace.sync_exports") as export:
            self.workspace.navigate(1)
            self.wait()
            export.assert_not_called()
        self.assertEqual(self.workspace.current_index, 1)

    def test_same_stem_formats_are_distinct_pages_with_explicit_filenames(self):
        with Image.open(self.inputs / "字帖001.png") as image:
            image.save(self.inputs / "字帖001.tif", dpi=(300, 300))
        self.workspace.set_source(self.inputs)
        self.wait()
        self.workspace.navigate(1)
        self.wait()
        self.assertEqual(Path(self.workspace.record["source"]).name, "字帖001.tif")
        self.assertIn("同名不同格式", self.workspace.file_label.text())
        self.workspace.navigate(1)
        self.wait()
        self.assertEqual(Path(self.workspace.record["source"]).name, "字帖002.png")
        self.assertEqual(self.workspace.page_label.text(), "3 / 3")

    def test_both_workspaces_use_wheel_protected_inputs(self):
        self.workspace.set_source(self.inputs)
        self.wait()
        for control in self.window.findChildren(QAbstractSpinBox):
            self.assertIsInstance(control, (NoWheelSpinBox, NoWheelDoubleSpinBox))
        for control in self.window.findChildren(QComboBox):
            self.assertIsInstance(control, NoWheelComboBox)

    def test_load_failure_retains_matching_page_number_and_allows_retry(self):
        self.workspace.set_source(self.inputs)
        self.wait()
        target = self.inputs / "字帖002.png"
        before = target.read_bytes()
        target.write_bytes(b"invalid image")
        self.workspace.navigate(1)
        self.wait()
        self.assertEqual(self.workspace.current_index, 0)
        self.assertEqual(self.workspace.jump_spin.value(), 1)
        self.assertIn("字帖001.png", self.workspace.file_label.text())
        self.assertIn("任务失败", self.workspace.status.text())
        target.write_bytes(before)
        self.workspace.navigate(1)
        self.wait()
        self.assertEqual(self.workspace.current_index, 1)


if __name__ == "__main__":
    unittest.main()
