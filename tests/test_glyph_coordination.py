"""验证字形几何、分页草稿和对称画布的导出。"""
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from types import SimpleNamespace
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image, ImageDraw
from PySide6.QtCore import QPoint, QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox, QToolTip

from app.character_project import fingerprint
from app.glyph_canvas import drag_quad
from app.glyph_coordination import GlyphCoordinationStage, character_row_pages, pinyin_pages
from app.library_project import Glyph, LibraryProject
from app.library_render import export_library, render_coordinated_glyph, valid_coordination_quad


class GlyphCoordinationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        source = self.folder / "资料"
        source.mkdir()
        with Image.new("RGB", (120, 120), "white") as image:
            image.save(source / "字帖001.jpg")
            image.putpixel((5, 5), (0,0,0))
            image.save(source / "字帖002.jpg")
        self.project = LibraryProject.create(self.folder / "字库", "测试字库", source, False,
            {"width": 120, "height": 160, "dpi": 300, "format": "png"},
            {"cleanup": {"algorithm":"imagelab-cleanup-v1", "template":"原图", "params":{}},
             "characters": {"algorithm":"imagelab-characters-v1", "template":"竖排", "params":{}}}, lambda *_:None)
        self.glyphs = []
        for i, label in enumerate("語者如所得法住法而亦復然" * 2 + "者阿"):
            page = "字帖001" if i < 25 else "字帖002"
            path = self.project.characters / page / f"{label}-{page}-{i+1:03d}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            with Image.new("RGBA", (80,110)) as image:
                ImageDraw.Draw(image).polygon([(10,20),(30,14),(65,85),(48,95)], fill=(61,37,28,255))
                image.save(path)
            self.glyphs.append(Glyph(str(i), label, page+".png", path, "已确认", 10, fingerprint(path)))
        self.project.glyphs = lambda _issues: iter(self.glyphs)

    def wait_for(self, ready):
        deadline = monotonic() + 12
        while monotonic() < deadline:
            self.app.processEvents()
            if ready():
                return
            sleep(.01)
        self.fail("等待后台任务超时")

    def test_quad_handles_change_only_expected_points(self):
        box = np.array([[-30.,-40.],[30.,-40.],[30.,40.],[-30.,40.]])
        origin = np.zeros(2)
        moved = drag_quad(box,None,origin,np.array([20,3]),False,True,False)
        np.testing.assert_allclose(moved, box+[20,0])
        scale = drag_quad(box,2,box[2],box[2]*1.5,False,False,True)
        np.testing.assert_allclose(scale, box*1.5)
        skewed = drag_quad(box,4,origin,np.array([12,8]),True,False,False)
        np.testing.assert_allclose(skewed[:2],box[:2]+[12,0])
        np.testing.assert_allclose(skewed[2:],box[2:])
        perspective = drag_quad(box,1,origin,np.array([12,8]),True,False,False)
        np.testing.assert_allclose(perspective[[0,2,3]],box[[0,2,3]])
        rotated = drag_quad(box,8,np.array([0,-60]),np.array([60,0]),False,True,False)
        np.testing.assert_allclose(rotated[0],[40,-30])
        self.assertTrue(valid_coordination_quad(perspective))
        self.assertFalse(valid_coordination_quad(box[[0,2,1,3]]))

    def test_symmetric_canvas_and_export_keep_overflow_ink(self):
        glyph = self.glyphs[0]
        grid = (120,160)
        quad = {"quad":[[0,-.4],[.79,-.4],[.86,.35],[.03,.35]]}
        with render_coordinated_glyph(glyph.path,grid,quad,glyph.margin) as image:
            self.assertGreater(image.width,grid[0])
            self.assertEqual((image.width-grid[0])%2,0)
            self.assertEqual(image.height,grid[1])
            self.assertEqual(image.getbbox()[2],image.width)
            self.assertEqual(image.getpixel((0,0)),(0,0,0,0))
            self.assertTrue(np.any(np.all(np.asarray(image)==[61,37,28,255],axis=-1)))
            self.project.save_coordinated(glyph,image,quad,grid)
            saved_size = image.size
        result = export_library(self.project,[glyph],self.project.exported,True,"stop",lambda *_:None)
        self.assertEqual(result["count"],1)
        with Image.open(self.project.exported / glyph.path.name) as result, Image.open(self.project.coordinated_path(glyph)) as saved:
            self.assertEqual(result.size,saved_size)
            self.assertEqual(result.tobytes(),saved.tobytes())
            self.assertAlmostEqual(result.info["dpi"][0],300,delta=.013)

    def test_pinyin_keeps_variants_in_stable_order(self):
        words = [SimpleNamespace(label=s, index=i) for i,s in enumerate("中乙八阿八")]
        items = pinyin_pages(words)[0]
        self.assertEqual([g.label for g in items],list("阿八八乙中"))
        self.assertEqual([g.index for g in items if g.label == "八"],[2,4])

    def test_character_rows_wrap_and_keep_same_character_on_one_page(self):
        glyphs = [SimpleNamespace(label=char) for char in "阿" * 25 + "八八乙中"]
        pages = character_row_pages(glyphs)
        self.assertEqual([[len(line) for line in page] for page in pages], [[8, 8, 8, 1], [2, 1, 1]])
        self.assertEqual([[line[0].label for line in page] for page in pages], [list("阿阿阿阿"), list("八乙中")])

    def test_label_edit_tab_and_group_update_preserve_geometry_and_prompt(self):
        stage = GlyphCoordinationStage(None)
        self.addCleanup(stage.deleteLater)
        stage.resize(1040, 560)
        stage.show()
        stage.activateWindow()
        stage.load(self.project)
        self.wait_for(lambda: stage.task is None and stage.preview_worker is None)
        first, second = self.glyphs[:2]
        stage.wheel_scale(240)
        transform = stage.drafts[first.uid]
        stage.label_edit.setFocus()
        stage.label_edit.setText("八")
        QTest.keyClick(stage.label_edit, Qt.Key.Key_Tab)
        self.assertEqual(stage.current.uid, second.uid)
        self.assertEqual(self.project.glyph_label_corrections()[first.uid]["label"], "八")
        self.assertEqual(stage.drafts[first.uid], transform)
        stage.label_edit.setText("之")

        def click_choice(text):
            dialog = QApplication.activeModalWidget()
            if isinstance(dialog, QMessageBox):
                for button in dialog.buttons():
                    if button.text() == text:
                        button.click()
                        return
                dialog.reject()

        QTimer.singleShot(0, lambda: click_choice("取消"))
        stage.next.click()
        self.assertEqual(stage.current.uid, second.uid)
        self.assertEqual(stage.label_edit.text(), "之")
        QTimer.singleShot(0, lambda: click_choice("保存"))
        stage.all_button.click()
        stage.pinyin_display.setCurrentIndex(1)
        self.wait_for(lambda: stage.preview_worker is None)
        self.assertEqual(stage.mode, 2)
        self.assertIn("八", [line[0].label for line in stage.row_pages[0]])
        stage._select_in_mode(first.uid)
        self.assertEqual(stage.current.label, "八")
        self.assertEqual(stage.original_label.text(), "原识别文字：語")
        stage.label_restore.click()
        self.assertEqual(stage.current.uid, first.uid)
        self.assertEqual(stage.current.label, "語")
        self.assertEqual(stage.drafts[first.uid], transform)
        self.wait_for(lambda: stage.preview_worker is None)
        stage.close()

    def test_large_character_row_group_can_scroll(self):
        from dataclasses import replace
        self.glyphs[:] = [replace(glyph, label="阿") for glyph in self.glyphs]
        stage = GlyphCoordinationStage(None)
        self.addCleanup(stage.deleteLater)
        stage.resize(970, 500)
        stage.show()
        stage.load(self.project)
        self.wait_for(lambda: stage.task is None and stage.preview_worker is None)
        stage.all_button.click()
        stage.pinyin_display.setCurrentIndex(1)
        self.wait_for(lambda: stage.preview_worker is None)
        self.assertEqual(stage.number.text(), "1 / 1")
        self.assertEqual(len(stage.cells), 26)
        self.assertGreater(stage.wall_scroll.verticalScrollBar().maximum(), 0)
        stage._select_in_mode(self.glyphs[-1].uid)
        self.assertGreater(stage.wall_scroll.verticalScrollBar().value(), 0)
        stage.close()

    def test_label_correction_into_large_group_keeps_all_previews_renderable(self):
        source = self.glyphs[0]
        self.glyphs[:] = [replace(source, uid=str(i), label="岩" if i == 0 else "若", sequence=i+1)
                         for i in range(73)]
        stage = GlyphCoordinationStage(None)
        self.addCleanup(stage.deleteLater)
        stage.resize(1100, 650)
        stage.show()
        stage.load(self.project)
        self.wait_for(lambda: stage.task is None and stage.preview_worker is None)
        stage.all_button.click()
        stage.pinyin_display.setCurrentIndex(1)
        stage._select_in_mode(source.uid)
        stage.label_edit.setText("若")
        self.assertTrue(stage.save_label())
        self.wait_for(lambda: stage.preview_worker is None)
        self.assertEqual(stage.current.uid, source.uid)
        self.assertEqual(stage.current.label, "若")
        self.assertEqual(len(stage.cells), 73)
        for uid, cell in stage.cells.items():
            self.assertFalse(cell.image.isNull(), uid)
            self.assertIsNotNone(stage.quad(cell.glyph), uid)
        stage.show_page()
        self.wait_for(lambda: stage.preview_worker is None)
        self.assertTrue(all(stage.quad(cell.glyph) is not None for cell in stage.cells.values()))
        stage.label_restore.click()
        self.wait_for(lambda: stage.preview_worker is None)
        self.assertEqual(stage.current.label, "岩")
        self.assertLessEqual(len(stage.cache), max(60, len(stage.cells)))
        self.assertTrue(all(not cell.image.isNull() and stage.quad(cell.glyph) is not None
                            for cell in stage.cells.values()))
        stage.close()

    def test_preview_overflow_does_not_scale_other_cells(self):
        stage = GlyphCoordinationStage(None)
        self.addCleanup(stage.deleteLater)
        stage.resize(1040,650)
        stage.show()
        stage.load(self.project)
        self.wait_for(lambda: stage.task is None and stage.preview_worker is None)
        edited = stage.current
        cell = stage.cells[edited.uid]
        geometry = {uid: item.geometry() for uid, item in stage.cells.items()}
        units = {uid: item.frame()[1] for uid, item in stage.cells.items()}
        for _ in range(5):
            stage.wheel_scale(480)
        self.app.processEvents()
        self.assertLess(cell.frame()[1], units[edited.uid])
        center, unit, _ = cell.frame()
        for point in cell.screen_points(stage.quad(edited), center, unit):
            self.assertTrue(cell.rect().adjusted(0, 0, 0, -21).contains(point.toPoint()))
        for uid, item in stage.cells.items():
            self.assertEqual(item.geometry(), geometry[uid])
            if uid != edited.uid:
                self.assertEqual(item.frame()[1], units[uid])
        for _ in range(5):
            stage.undo()
        self.assertNotIn(edited.uid, stage.drafts)
        self.assertEqual(cell.frame()[1], units[edited.uid])
        stage.close()

    def test_desktop_drag_help_paging_save_and_batch(self):
        stage = GlyphCoordinationStage(None)
        self.addCleanup(stage.deleteLater)
        stage.resize(1040,650)
        stage.show()
        stage.activateWindow()
        stage.load(self.project)
        self.wait_for(lambda: stage.task is None and stage.preview_worker is None)
        self.assertEqual(stage.number.text(),"1 / 3")
        self.assertEqual(stage.list.currentItem().text(), "字帖001.jpg")
        self.assertIs(stage.source_button.parentWidget(), stage.sidebar)
        self.assertIs(stage.all_button.parentWidget(), stage.sidebar)
        self.assertEqual(len(stage.cells), 24)
        self.assertFalse(stage.empty.isVisible())
        self.assertIs(stage.wall.grid.itemAtPosition(2, 7).widget(), stage.cells[self.glyphs[23].uid])
        for width, height in ((900, 540), (1040, 650)):
            stage.resize(width, height)
            self.app.processEvents()
            for cell in stage.cells.values():
                self.assertTrue(stage.wall.rect().contains(cell.geometry()))
        self.assertIn("Ctrl + 拖边柄",stage.help.toolTip())
        stage.help.click()
        self.assertTrue(QToolTip.isVisible())
        self.assertLess(stage.wall.mapTo(stage, QPoint()).y() + stage.wall.height(), stage.help.mapTo(stage, QPoint()).y())
        self.assertEqual(stage.help.mapTo(stage, stage.help.rect().center()).y(),
                         stage.save.mapTo(stage, stage.save.rect().center()).y())
        QToolTip.hideText()
        glyph = self.glyphs[0]
        cell = stage.cells[glyph.uid]
        initial = stage.quad(glyph).copy()
        center = cell.point(cell.frame()[0]).toPoint()
        cell.setFocus()
        QTest.mousePress(cell,Qt.MouseButton.LeftButton,pos=center)
        QTest.mouseMove(cell,center+QPoint(12,5))
        QTest.mouseRelease(cell,Qt.MouseButton.LeftButton,pos=center+QPoint(12,5))
        self.assertIn(glyph.uid,stage.drafts)
        self.assertEqual(len(stage.past),1)
        QTest.keyClick(cell,Qt.Key.Key_Z,Qt.KeyboardModifier.ControlModifier)
        self.assertNotIn(glyph.uid,stage.drafts)
        np.testing.assert_allclose(stage.quad(glyph),initial)
        QTest.keyClick(cell,Qt.Key.Key_Y,Qt.KeyboardModifier.ControlModifier)
        self.assertIn(glyph.uid,stage.drafts)
        QTest.keyPress(cell,Qt.Key.Key_Space)
        self.assertTrue(stage.space)
        QTest.mousePress(cell,Qt.MouseButton.LeftButton,pos=center)
        QTest.mouseMove(cell,center+QPoint(16,10))
        QTest.mouseRelease(cell,Qt.MouseButton.LeftButton,pos=center)
        QTest.keyRelease(cell,Qt.Key.Key_Space)
        self.assertFalse(stage.space)
        self.assertFalse(stage.wall.pan.isNull())
        self.assertEqual(len(stage.past),1)
        stage.next.click()
        self.wait_for(lambda: stage.preview_worker is None)
        self.assertEqual(stage.number.text(),"2 / 3")
        self.assertEqual(len(stage.cells),1)
        self.assertIn(glyph.uid,stage.drafts)
        self.assertNotIn(glyph.uid,{g.uid for g,_ in stage.batch_targets()})
        stage.prev.click()
        QTest.keyClick(stage.cells[glyph.uid],Qt.Key.Key_S,Qt.KeyboardModifier.ControlModifier)
        self.wait_for(lambda: stage.task is None)
        self.assertNotIn(glyph.uid,stage.drafts)
        self.assertIsNotNone(self.project.coordinated_path(glyph))
        self.assertFalse(stage.progress.bar.isVisible())
        stage.all_button.click()
        self.wait_for(lambda: stage.preview_worker is None)
        self.assertEqual(stage.list_title.text(),"拼音分页")
        self.assertEqual(stage.number.text(), "1 / 2")
        self.assertEqual(len(stage.cells), 24)
        targets = stage.batch_targets()
        self.assertNotIn(glyph.uid,{g.uid for g,_ in targets})
        stage.save_items(targets,True)
        self.wait_for(lambda: stage.task is None)
        self.assertEqual(len(stage.saved),26)
        self.assertTrue(all(self.project.coordinated_path(g) for g in self.glyphs))
        stage.load(self.project)
        self.wait_for(lambda: stage.task is None and stage.preview_worker is None)
        self.assertEqual(len(stage.saved),26)
        stage.close()
