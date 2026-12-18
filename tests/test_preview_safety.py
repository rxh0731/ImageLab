"""覆盖保存后列表对象复用与透明字形白底预览。"""
import gc
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import QApplication

from app import desktop
from app.character_project import thumbnail_path
from app.reference_review_ui import ReferenceReviewList
from app.widgets import white_background_pixmap


class PreviewSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_transparent_glyph_is_centered_on_opaque_white_canvas(self):
        source = QPixmap(10, 20)
        source.fill(Qt.GlobalColor.transparent)
        result = white_background_pixmap(source, QSize(40, 40))
        self.assertEqual(result.size(), QSize(40, 40))
        self.assertEqual(result.toImage().pixelColor(20, 20), QColor("white"))
        self.assertEqual(result.toImage().pixelColor(0, 0), QColor("white"))
        self.assertEqual(source.toImage().pixelColor(0, 0).alpha(), 0)

    def test_reference_list_png_is_white_in_normal_and_selected_states(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "原图.png"
            path = thumbnail_path(root, source, "字形")
            path.parent.mkdir(parents=True)
            with Image.new("RGBA", (24, 30)) as image:
                image.paste((20, 20, 20, 255), (10, 4, 14, 26))
                image.save(path)
            widget = ReferenceReviewList()
            self.addCleanup(widget.close)
            entry = {"key": (str(source), "字形"), "status": "suspect", "code": "1.1",
                     "thumbnail": True, "label": "法", "character": "去"}
            widget.set_results([entry], {}, root, 1)
            item = widget.table.item(0, 1)
            self.assertEqual(item.background().color(), QColor("white"))
            for state in (desktop.QIcon.State.Off, desktop.QIcon.State.On):
                pixmap = item.icon().pixmap(QSize(26, 30), desktop.QIcon.Mode.Normal, state)
                self.assertEqual(pixmap.toImage().pixelColor(0, 0), QColor("white"))
            with Image.open(path) as original:
                self.assertEqual(original.getpixel((0, 0))[3], 0)

    def test_cleanup_refresh_reuses_items_and_preserves_selection_and_filter(self):
        window = desktop.MainWindow()
        self.addCleanup(window.close)
        files = [Path("第一张.png"), Path("第二张.png")]
        window.files = files
        window.current_index = 1
        project = Mock()
        project.cleanup_state.return_value = "待审核"
        window.library = project
        self.addCleanup(setattr, window, "library", None)
        window._refresh_cleanup_project_files()
        listing = window.cleanup_project_files
        items = [listing.item(row) for row in range(2)]
        items[0].setData(listing.THUMBNAIL_READY, True)
        window.cleanup_file_search.setText("第二")
        project.cleanup_state.return_value = "已审核"
        with patch.object(listing, "clear", side_effect=AssertionError("刷新不应销毁现有条目")):
            for _ in range(100):
                window._refresh_cleanup_project_files()
                gc.collect()
                self.app.processEvents()
        self.assertIs(listing.item(0), items[0])
        self.assertIs(listing.item(1), items[1])
        self.assertTrue(items[0].data(listing.THUMBNAIL_READY))
        self.assertEqual(items[1].text(), "第二张.png\n已审核")
        self.assertEqual(listing.currentRow(), 1)
        self.assertTrue(items[0].isHidden())
        window.files = files[:1]
        window.current_index = 0
        window._refresh_cleanup_project_files()
        self.assertEqual(listing.count(), 1)
        self.assertEqual(listing.item(0).toolTip(), files[0].name)

    def test_save_blocks_nested_navigation_and_close(self):
        window = desktop.MainWindow()
        self.addCleanup(window.close)
        window.files = [Path("第一张.png"), Path("第二张.png")]
        window.current_index = 0
        window._update_page_controls()
        window.jump_spin.setValue(2)
        window._saving_current = True
        try:
            self.assertTrue(window.library_busy())
            with patch.object(window, "load_current_file") as load:
                window.change_file(1)
                window.jump_to_file()
                self.assertFalse(window.save_current())
                self.assertEqual(window.current_index, 0)
                load.assert_not_called()
            event = Mock()
            window.closeEvent(event)
            event.ignore.assert_called_once()
        finally:
            window._saving_current = False


if __name__ == "__main__":
    unittest.main()
