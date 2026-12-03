from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from app.character_project import (DEFAULT_SETTINGS, fingerprint, load_record,
                                    save_record, sync_exports)
from app.character_review import save_review_edits
from app.exporting import read_text_image
from app.segmentation import CharacterRegion


class ReviewSavingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix="imagelab_review_")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "characters"
        self.config = {**DEFAULT_SETTINGS, "format": "png", "use_output_dpi": True, "dpi": 600}
        self.records = {}
        self.images = []
        for number in (1, 2):
            source = self.root / f"字帖{number:03d}.png"
            image = Image.new("RGBA", (120, 90))
            image.paste((30, 45, 60, 255), (10, 10, 35, 70))
            image.paste((40, 50, 70, 180), (60, 15, 85, 70))
            image.save(source, dpi=(300, 300))
            self.images.append(image)
            self.addCleanup(image.close)
            regions = [CharacterRegion(5, 5, 35, 70, "未识别", "待校对"),
                       CharacterRegion(55, 5, 35, 70, "字", "已确认")]
            record = {"version": 1, "source": str(source), "fingerprint": fingerprint(source),
                      "dpi": [300, 300], "reading_order": "vertical_rl", "size": [120, 90],
                      "regions": [asdict(r) for r in regions], "exports": {}}
            sync_exports(image, record, self.output, self.config)
            self.records[str(source)] = record

    def change(self, source, index=0, label="住", status="已确认"):
        record = self.records[source]
        return {(source, record["regions"][index]["uid"]): {"label": label, "status": status}}

    def test_multiple_pages_rename_without_decoding_or_changing_pixels_or_dpi(self):
        sources = list(self.records)
        drafts = {**self.change(sources[0], label="衆"), **self.change(sources[1], label="法")}
        before = {}
        for source, record in self.records.items():
            folder = self.output / Path(source).stem
            original = folder / record["exports"][record["regions"][0]["uid"]]["name"]
            before[source] = original.read_bytes()
        # 当前设置改变时，之前导出的字形无需重采样。
        config = {**DEFAULT_SETTINGS, "format": "jpg", "dpi": 150}
        with patch("app.character_review.read_text_image", side_effect=AssertionError("Unnecessary image decode")):
            result = save_review_edits(self.output, self.records, drafts, config)
        self.assertFalse(result["failed"])
        self.assertEqual(set(result["saved"]), set(drafts))
        for (source, uid), change in drafts.items():
            saved = load_record(self.output, Path(source))
            path = self.output / Path(source).stem / saved["exports"][uid]["name"]
            self.assertEqual(path.read_bytes(), before[source])
            self.assertEqual(saved["export_settings"]["dpi"], 600)
            self.assertTrue(saved["regions"][0]["manually_reviewed"])

    def test_unedited_external_files_are_not_overwritten_or_blocked(self):
        source = next(iter(self.records))
        record = self.records[source]
        untouched = self.output / Path(source).stem / record["exports"][record["regions"][1]["uid"]]["name"]
        untouched.write_bytes(b"externally modified; retain these bytes")
        result = save_review_edits(self.output, self.records, self.change(source), self.config)
        self.assertFalse(result["failed"])
        self.assertEqual(untouched.read_bytes(), b"externally modified; retain these bytes")

    def test_status_only_correction_does_not_rewrite_existing_image(self):
        source = next(iter(self.records))
        record = self.records[source]
        uid = record["regions"][1]["uid"]
        path = self.output / Path(source).stem / record["exports"][uid]["name"]
        path.write_bytes(b"external touch-up")
        with patch("app.character_review.sync_exports") as export:
            result = save_review_edits(self.output, self.records,
                self.change(source, index=1, label="字", status="待校对"), self.config)
        self.assertFalse(result["failed"])
        export.assert_not_called()
        self.assertEqual(path.read_bytes(), b"external touch-up")
        self.assertEqual(result["records"][source]["regions"][1]["status"], "待校对")

    def test_conflict_preserves_failed_page_and_successful_page_is_committed(self):
        first, second = list(self.records)
        blocked = self.output / Path(second).stem / "法-字帖002-001.png"
        blocked.write_bytes(b"external image")
        drafts = {**self.change(first), **self.change(second, label="法")}
        result = save_review_edits(self.output, self.records, drafts, self.config)
        self.assertEqual(len(result["saved"]), 1)
        self.assertTrue(result["failed"][0]["conflict"])
        self.assertEqual(blocked.read_bytes(), b"external image")
        self.assertEqual(load_record(self.output, Path(second))["regions"][0]["label"], "未识别")
        retry = save_review_edits(self.output, self.records, self.change(second, label="法"), self.config,
                                 overwrite_sources={second})
        self.assertFalse(retry["failed"])
        with Image.open(blocked) as image:
            self.assertEqual(image.mode, "RGBA")

    def test_mid_batch_cancel_retains_completed_page(self):
        first, second = list(self.records)
        drafts = {**self.change(first), **self.change(second)}
        done = self.output / Path(first).stem / "住-字帖001-001.png"
        result = save_review_edits(self.output, self.records, drafts, self.config,
                                  cancelled=lambda: done.exists())
        self.assertTrue(result["cancelled"])
        self.assertEqual(len(result["saved"]), 1)
        self.assertEqual(load_record(self.output, Path(first))["regions"][0]["label"], "住")
        self.assertEqual(load_record(self.output, Path(second))["regions"][0]["label"], "未识别")

    def test_changed_source_and_deleted_region_are_rejected(self):
        first, second = list(self.records)
        drafts = {**self.change(first), **self.change(second)}
        self.records[second]["regions"].clear()
        with open(first, "ab") as file:
            file.write(b"changed")
        result = save_review_edits(self.output, self.records, drafts, self.config)
        self.assertEqual(len(result["failed"]), 2)
        self.assertFalse(result["saved"])

    def test_pending_unknown_is_not_confirmed_and_can_save_metadata_only(self):
        source = next(iter(self.records))
        record = deepcopy(self.records[source])
        record["exports"] = {}
        record["dpi_missing"] = True
        save_record(self.output, record)
        change = self.change(source, label="", status="已确认")
        with patch("app.character_review.read_text_image") as decode:
            result = save_review_edits(self.output, {source: record}, change, DEFAULT_SETTINGS)
        self.assertFalse(result["failed"])
        decode.assert_not_called()
        self.assertEqual(result["records"][source]["regions"][0]["label"], "未识别")
        self.assertEqual(result["records"][source]["regions"][0]["status"], "待校对")

    def test_layer_name_is_updated_and_rgba_pixels_remain_identical(self):
        from psd_tools import PSDImage
        source = next(iter(self.records))
        record = deepcopy(self.records[source])
        config = {**self.config, "format": "psd", "white_background": True}
        record["exports"] = {}
        sync_exports(self.images[0], record, self.output, config)
        uid = record["regions"][0]["uid"]
        folder = self.output / Path(source).stem
        old = folder / record["exports"][uid]["name"]
        with read_text_image(old) as image:
            before = np.array(image)
        result = save_review_edits(self.output, {source: record}, self.change(source), DEFAULT_SETTINGS)
        self.assertFalse(result["failed"])
        new = folder / result["records"][source]["exports"][uid]["name"]
        with read_text_image(new) as image:
            np.testing.assert_array_equal(before, np.array(image))
        self.assertEqual([layer.name for layer in PSDImage.open(new)], ["白底", new.stem])


if __name__ == "__main__":
    unittest.main()
