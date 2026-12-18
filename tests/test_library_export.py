"""验证导出清单、命名冲突和工作台的跨页选择。"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app.character_project import CharacterCancelled, fingerprint
from app.library_export import LibraryExportStage
from app.library_project import Glyph, LibraryProject
from app.library_render import ExportNaming, TRANSFORM, plan_library_export, publish_library_export


class LibraryExportTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        source = root / "资料"
        source.mkdir()
        with Image.new("RGB", (16, 16), "white") as page:
            page.save(source / "原稿.jpg")
        self.project = LibraryProject.create(root / "字库", "导出测试", source, False,
            {"width": 40, "height": 50, "dpi": 300, "format": "png"},
            {"cleanup": {"algorithm": "imagelab-cleanup-v1", "template": "原图", "params": {}},
             "characters": {"algorithm": "imagelab-characters-v1", "template": "竖排", "params": {}}},
            lambda *_: None)
        self.output = root / "成品"
        self.glyphs = [self._glyph("阿", "字帖001", 8), self._glyph("阿", "字帖002", 3),
                       self._glyph("法", "字帖001", 11)]
        with Image.new("RGBA", (46, 54)) as adjusted:
            adjusted.paste((145, 61, 20, 255), (1, 2, 16, 31))
            self.project.save_coordinated(self.glyphs[0], adjusted, {**TRANSFORM, "layout": 2}, (40, 50))

    def _glyph(self, char, page, index):
        path = self.project.characters / page / f"{char}-{page}-{index:03d}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        with Image.new("RGBA", (20, 28)) as image:
            image.paste((40, 30, 20, 255), (3, 4, 18, 24))
            image.save(path)
        return Glyph(f"{page}-{index}", char, page + ".png", path, "已确认", 10, fingerprint(path), index)

    def _plan(self, mode="mixed", layout="character", naming=ExportNaming()):
        return plan_library_export(self.project, self.glyphs, self.output, mode, layout, naming)

    def test_custom_naming_and_mixed_source_write_exact_preview_paths(self):
        naming = ExportNaming(("page", "sequence", "character", "literal"), "_", "泰")
        directory, entries, collisions = self._plan(naming=naming)
        paths = [Path("阿/字帖001_008_阿_泰.png"), Path("阿/字帖002_003_阿_泰.png"), Path("法/字帖001_011_法_泰.png")]
        self.assertEqual([entry.relative for entry in entries], paths)
        self.assertFalse(collisions)
        self.assertEqual([bool(entry.expected_canvas) for entry in entries], [True, False, False])
        self.assertFalse(directory.exists())
        result = publish_library_export(self.project, directory, entries, "skip", lambda *_: None)
        self.assertEqual((result["count"], result["skipped"]), (3, 0))
        with Image.open(directory / paths[0]) as image:
            self.assertEqual(image.size, (46, 54))
            self.assertEqual(image.getpixel((1, 2)), (145, 61, 20, 255))
        with Image.open(directory / paths[1]) as image:
            self.assertEqual(image.size, (40, 50))
        directory, entries, _ = self._plan(naming=naming)
        result = publish_library_export(self.project, directory, entries, "skip", lambda *_: None)
        self.assertEqual((result["count"], result["skipped"]), (0, 3))

    def test_grouping_conflict_and_cancellation(self):
        naming = ExportNaming(("character",))
        _, _, mixed_collisions = self._plan(mode="extracted", layout="flat", naming=naming)
        self.assertEqual(len(mixed_collisions), 1)
        directory, entries, page_collisions = self._plan(mode="extracted", layout="page", naming=naming)
        self.assertFalse(page_collisions)
        self.assertEqual(entries[1].relative, Path("字帖002/阿.png"))

        def cancel(value, _message):
            if value >= 98:
                raise CharacterCancelled()

        with self.assertRaises(CharacterCancelled):
            publish_library_export(self.project, directory, entries, "skip", cancel)
        self.assertEqual(list(directory.iterdir()), [])
        with self.assertRaisesRegex(ValueError, "禁用字符"):
            self._plan(naming=ExportNaming(("page", "literal"), "/", "泰"))

    def wait_for(self, predicate):
        for _ in range(450):
            self.app.processEvents()
            if predicate():
                return
            QTest.qWait(10)
        self.fail("等待导出工作台更新超时")

    def test_stage_preserves_checks_across_pages_and_exports_only_checked_items(self):
        self.glyphs.extend(self._glyph("法", "字帖003", index) for index in range(1, 66))
        stage = LibraryExportStage(None)
        self.addCleanup(stage.close)
        stage.resize(1050, 650)
        stage.show()
        with patch.object(self.project, "glyphs", return_value=iter(self.glyphs)):
            stage.load(self.project)
            self.wait_for(lambda: stage.task is None and stage.navigation.next.isEnabled())
        stage.destination.setText(str(self.output))
        stage.scope.setCurrentIndex(stage.scope.findData("checked"))
        stage.layout_choice.setCurrentIndex(stage.layout_choice.findData("flat"))
        stage.grid.item(0).setCheckState(Qt.CheckState.Checked)
        stage.navigation.next.click()
        second_uid = stage.grid.item(0).data(Qt.ItemDataRole.UserRole)
        stage.grid.item(0).setCheckState(Qt.CheckState.Checked)
        self.assertEqual(stage.checked, {self.glyphs[0].uid, second_uid})
        self.wait_for(lambda: not stage.preview_worker and not stage.grid.item(0).icon().isNull())
        stage.action.click()
        self.wait_for(lambda: stage.task is None and stage.views.currentWidget() is stage.plan_view)
        self.assertEqual(stage.plan_model.rowCount(), 2)
        planned = [entry.relative.name for entry in stage.plan_model.entries]
        stage.publish.click()
        self.wait_for(lambda: stage.task is None and stage.last_directory is not None and not stage.preview_worker)
        self.assertCountEqual([path.name for path in self.output.iterdir()], planned)

    def test_damaged_coordinated_record_skips_only_affected_glyph(self):
        broken = self.project.metadata / "统一记录" / f"{self.glyphs[0].uid}.json"
        broken.write_text("{", encoding="utf-8")
        stage = LibraryExportStage(None)
        self.addCleanup(stage.close)
        with patch.object(self.project, "glyphs", return_value=iter(self.glyphs)):
            stage.load(self.project)
            self.wait_for(lambda: stage.task is None)
        self.assertEqual(stage.items, self.glyphs[1:])
        self.assertEqual(len(stage.issues), 1)
        self.assertIn("统一记录无法读取", stage.issues[0])
