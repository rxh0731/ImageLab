"""验证复制字形的微小修整、进度反馈和保留决定。"""
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image, ImageDraw
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app.character_project import fingerprint
from app.duplicate_matching import DuplicateScanCache, scan_duplicate_groups
from app.duplicate_review import DuplicateReviewStage
from app.library_project import Glyph, LibraryProject, write_json


class DuplicateReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        source = root / "原稿"
        source.mkdir()
        with Image.new("RGB", (16, 16), "white") as image:
            image.save(source / "样图.png")
        self.project = LibraryProject.create(root / "字库", "测试字库", source, False,
            {"width": 100, "height": 120, "dpi": 300, "format": "png"},
            {"cleanup": {"algorithm": "imagelab-cleanup-v1", "template": "原图", "params": {}},
             "characters": {"algorithm": "imagelab-characters-v1", "template": "竖排", "params": {}}},
            lambda *_: None)
        self.glyphs = [self.make_glyph(1), self.make_glyph(2, offset=12),
                       self.make_glyph(3, specks=True), self.make_glyph(4, changed_stroke=True)]

    def make_glyph(self, index, offset=0, specks=False, changed_stroke=False):
        path = self.project.characters / f"姓-样图-{index:03d}.png"
        with Image.new("RGBA", (160, 144), (215, 180, 100, 0)) as image:
            draw = ImageDraw.Draw(image)
            ink = (30, 20, 10, 255)
            draw.polygon([(30+offset, 35), (85+offset, 28), (86+offset, 95), (33+offset, 93)], fill=ink)
            draw.rectangle((48+offset, 50, 67+offset, 69), fill=(225, 220, 210, 0))
            if specks:
                draw.point([(7, 16), (138, 115), (90, 81)], fill=ink)
                draw.point((67, 70), fill=(31, 20, 10, 255))
            if changed_stroke:
                draw.rectangle((85, 71, 125, 76), fill=ink)
            image.save(path)
        return Glyph(str(index), "姓", "样图.png", path, "已确认", 10, fingerprint(path), index)

    def wait_for(self, condition):
        for _ in range(400):
            self.app.processEvents()
            if condition():
                return
            QTest.qWait(5)
        self.fail("等待查重工作台更新超时")

    def test_exact_and_touched_copies_group_without_distinct_strokes(self):
        groups, failed = scan_duplicate_groups(self.glyphs[:2], lambda *_: None)
        self.assertFalse(groups[0]["near"])
        self.assertEqual(failed, 0)
        groups, failed = scan_duplicate_groups(self.glyphs, lambda *_: None)
        self.assertEqual((len(groups), failed), (1, 0))
        self.assertTrue(groups[0]["near"])
        self.assertEqual([entry["uid"] for entry in groups[0]["entries"]], ["1", "2", "3"])

    def test_rescan_reuses_unchanged_files_and_rejects_stale_fingerprints(self):
        glyphs = self.glyphs[:2]
        cache = DuplicateScanCache()
        baseline = scan_duplicate_groups(glyphs, lambda *_: None, cache=cache)
        with patch("app.duplicate_matching._read_pixels", side_effect=AssertionError("不应重复解码")):
            self.assertEqual(scan_duplicate_groups(glyphs, lambda *_: None, cache=cache), baseline)
        with Image.new("RGBA", (20, 20), (255, 0, 0, 255)) as changed:
            changed.save(glyphs[1].path)
        groups, failures = scan_duplicate_groups(glyphs, lambda *_: None, cache=cache)
        self.assertEqual((groups, failures), ([], 1))
        refreshed = [glyphs[0], replace(glyphs[1], file_fingerprint=fingerprint(glyphs[1].path))]
        from app.duplicate_matching import _read_pixels
        with patch("app.duplicate_matching._read_pixels", wraps=_read_pixels) as read:
            self.assertEqual(scan_duplicate_groups(refreshed, lambda *_: None, cache=cache), ([], 0))
        self.assertEqual(read.call_count, 1)

    def test_damaged_duplicate_decisions_do_not_silently_restore_excluded_glyphs(self):
        path = self.project.metadata / "重复字形检查.json"
        for text in ('{', '[]', '{"groups": []}', '{"groups": {"一": null}}'):
            with self.subTest(text=text):
                path.write_text(text, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "重复字形检查记录"):
                    self.project.duplicate_excluded_uids()

    def test_damaged_decisions_block_scan_and_preserve_the_original_record(self):
        path = self.project.metadata / "重复字形检查.json"
        path.write_text("{", encoding="utf-8")
        stage = DuplicateReviewStage(None)
        self.addCleanup(stage.close)
        stage.load(self.project)
        self.wait_for(lambda: stage.task is None)
        self.assertIn("检查失败", stage.status.text())
        stage.confirm_group()
        self.assertEqual(path.read_text(encoding="utf-8"), "{")

    def test_scan_progress_and_reviewed_copy_selection(self):
        stage = DuplicateReviewStage(None)
        self.addCleanup(stage.close)
        stage.show()
        release = Event()

        def scan(glyphs, report, **kwargs):
            report(65, "正在比较笔画")
            if not release.wait(4):
                raise RuntimeError("测试等待超时")
            return scan_duplicate_groups(glyphs, report, **kwargs)

        exact, _ = scan_duplicate_groups(self.glyphs[:2], lambda *_: None)
        write_json(self.project.metadata / "重复字形检查.json", {"groups": {
            exact[0]["digest"]: {"status": "confirmed", "keep_uid": "1", "excluded_uids": ["2"]},
        }})
        with (patch.object(self.project, "glyphs", side_effect=lambda *_: iter(self.glyphs)),
              patch("app.duplicate_review.scan_duplicate_groups", side_effect=scan)):
            stage.load(self.project)
            try:
                self.wait_for(lambda: stage.progress.bar.value() == 65)
                self.assertTrue(stage.progress.bar.isVisible())
                self.assertTrue(stage.cancel_scan.isVisible())
            finally:
                release.set()
                self.wait_for(lambda: stage.task is None)
        self.assertFalse(stage.progress.bar.isVisible())
        self.assertFalse(stage.cancel_scan.isVisible())
        self.assertIn("微小差异", stage.group_list.item(0).text())
        self.assertEqual(self.project.duplicate_excluded_uids(), {"2"})
        stage.keep_list.setCurrentRow(1)
        stage.confirm_group()
        self.assertEqual(self.project.duplicate_excluded_uids(), {"1", "3"})
        self.assertEqual(stage.group_list.count(), 0)
        stage.pending_only.setChecked(False)
        stage.keep_all()
        self.assertEqual(self.project.duplicate_excluded_uids(), set())
        self.glyphs[2].path.write_text("已替换", encoding="utf-8")
        self.assertEqual(self.project.duplicate_excluded_uids(), {"2"})
