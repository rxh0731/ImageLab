"""覆盖预览颜色、笔画保护和桌面导出的回归用例。"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image, ImageDraw
from PySide6.QtWidgets import QApplication, QStyle, QStyleOptionSpinBox
from PySide6.QtCore import QPoint, QPointF, QTimer, Qt
from PySide6.QtTest import QTest

import app.desktop as desktop
from app import taishan_cleanup
from app.library_project import LibraryProject, algorithm_parameters
from app.processing import (_refine_faint_stroke_edges, _remove_white_long_page_background,
                            _restore_source_strokes, process_image)
from app.xiefuping_cleanup import remove_distant_specks


class ImageLabRegressions(unittest.TestCase):
    def test_xiefuping_cleanup_removes_only_small_components_far_from_strokes(self):
        mask = np.zeros((650, 800), dtype=np.uint8)
        mask[80:250, 100:130] = 255
        mask[180:182, 130:143] = 255  # 相连的细笔保留。
        mask[250:257, 145:151] = 255  # 靠近主体的独立笔点保留。
        mask[300:304, 318:360] = 255  # 孤立长横保留。
        mask[430:445, 550:565] = 255
        mask[449:454, 551:557] = 255  # 相邻的两处远端杂点一并清除。
        expected = mask.copy()
        expected[425:460, 540:575] = 0
        remove_distant_specks(mask, (600, 600))
        np.testing.assert_array_equal(mask, expected)

    @classmethod
    def setUpClass(cls):
        cls.qt_app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = TemporaryDirectory(prefix="imagelab_regression_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source_root = self.root / "input"
        self.source_root.mkdir()
        self.cache_patch = patch.object(desktop, "PREVIEW_CACHE", self.root / "cache")
        self.template_patch = patch.object(desktop, "TEMPLATES", self.root / "templates")
        self.cache_patch.start()
        self.template_patch.start()
        self.addCleanup(self.cache_patch.stop)
        self.addCleanup(self.template_patch.stop)

    def make_source(self, name="sample.tif"):
        path = self.source_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        image = Image.new("RGB", (241, 180), (229, 205, 164))
        draw = ImageDraw.Draw(image)
        draw.rectangle((60, 30, 180, 145), fill=(27, 45, 62))
        draw.rectangle((90, 60, 150, 115), fill=(229, 205, 164))
        image.save(path, dpi=(300, 300))
        image.close()
        return path

    def test_high_resolution_loader_retains_color_and_uses_white_only_for_display(self):
        source = self.make_source()
        received, errors = [], []
        worker = desktop.ImageLoadWorker(source)
        worker.loaded.connect(received.append)
        worker.failed.connect(errors.append)
        worker.run()
        self.assertEqual(errors, [])
        self.assertEqual(received[0].pixelColor(70, 40).getRgb()[:3], (27, 45, 62))
        self.assertEqual(received[0].pixelColor(0, 0).getRgb()[:3], (229, 205, 164))
        # 同时检查下采样路径，包括奇数行宽。
        large = self.root / "large.tif"
        with Image.new("RGB", (1025, 1001), (25, 70, 130)) as image:
            image.save(large)
        worker = desktop.ImageLoadWorker(large, max_dimension=1024)
        worker.loaded.connect(received.append)
        worker.failed.connect(errors.append)
        worker.run()
        self.assertEqual(errors, [])
        self.assertEqual(received[-1].pixelColor(0, 0).getRgb()[:3], (25, 70, 130))
        transparent = self.root / "transparent.tif"
        with Image.new("RGBA", (13, 11), (200, 50, 10, 0)) as image:
            image.putpixel((6, 5), (27, 45, 62, 255))
            image.save(transparent)
        worker = desktop.ImageLoadWorker(transparent)
        worker.loaded.connect(received.append)
        worker.failed.connect(errors.append)
        worker.run()
        self.assertEqual(errors, [])
        self.assertEqual(received[-1].pixelColor(0, 0).getRgb()[:3], (255, 255, 255))
        self.assertEqual(received[-1].pixelColor(6, 5).getRgb()[:3], (27, 45, 62))

    def test_zoom_in_either_pane_loads_both_previews(self):
        source = self.make_source()
        result = self.root / "result.png"
        with Image.new("RGBA", (241, 180), (27, 45, 62, 128)) as image:
            image.save(result)
        preview = self.root / "preview.png"
        with Image.new("RGBA", (24, 18), (27, 45, 62, 128)) as image:
            image.save(preview)

        window = desktop.MainWindow()
        self.addCleanup(window.close)
        window.show()
        self.qt_app.processEvents()
        original, cleaned = window.original_view, window.cleaned_view
        original_messages, cleaned_messages = [], []
        original.high_res_status.connect(original_messages.append)
        cleaned.high_res_status.connect(cleaned_messages.append)
        for active in (cleaned, original):
            with self.subTest(active=active.title):
                original_messages.clear()
                cleaned_messages.clear()
                for view, path in ((original, source), (cleaned, result)):
                    view.set_image(preview, high_res_source=path)
                    view.set_coordinate_size(241, 180, 300)
                window.reset_views()
                active.zoom_at(QPointF(active.rect().center()), 120)
                zoom, pan = active.zoom, QPointF(active.pan)
                for _ in range(500):
                    self.assertFalse(original._loaders and cleaned._loaders)
                    if not window._pending_high_res_views and not (original._loaders or cleaned._loaders):
                        break
                    QTest.qWait(10)
                self.assertEqual(original.pixmap.size().toTuple(), (241, 180))
                self.assertEqual(cleaned.pixmap.size().toTuple(), (241, 180))
                self.assertEqual(cleaned.pixmap.toImage().pixelColor(0, 0).alpha(), 128)
                self.assertEqual((original.zoom, original.pan), (zoom, pan))
                self.assertEqual((cleaned.zoom, cleaned.pan), (zoom, pan))
                self.assertIn("高清原图已载入", original_messages[-1])
                self.assertIn("高清去背景结果已载入", cleaned_messages[-1])

    def test_reconstruction_restores_ink_holes_but_keeps_glyph_counters_and_noise_removed(self):
        source = np.full((160, 180), 220, np.uint8)
        source[20:140, 25:155] = 45
        source[55:105, 65:115] = 220  # 真正封闭的字内空白。
        source[5:8, 5:8] = 45  # 缺少墨迹支撑的孤立杂点。
        keep = np.where(source < 100, 255, 0).astype(np.uint8)
        keep[30:48, 45:60] = 0  # 人为在连续原墨内切出的断口。
        keep[5:8, 5:8] = 0
        repaired = _restore_source_strokes(keep, source)
        self.assertTrue(np.all(repaired[30:48, 45:60] == 255))
        self.assertTrue(np.all(repaired[55:105, 65:115] == 0))
        self.assertTrue(np.all(repaired[5:8, 5:8] == 0))

    def test_long_white_page_clears_reintroduced_white_counter_pixels(self):
        source = np.full((9000, 3000), 255, np.uint8)
        source[500:8500, 900:2100] = 45
        source[2500:3500, 1200:1800] = 255
        mask = np.zeros_like(source)
        mask[500:8500, 900:2100] = 255
        mask[2500:3500, 1200:1800] = 255
        cleared = _remove_white_long_page_background(mask, source)
        self.assertEqual(cleared[1000, 1000], 255)
        self.assertEqual(cleared[2800, 1400], 0)
        self.assertEqual(cleared[0, 0], 0)

    def test_colored_rubbing_reconstruction_restores_lighter_ink_texture(self):
        source_rgb = np.full((180, 220, 3), (232, 181, 91), dtype=np.uint8)
        source_rgb[35:145, 35:185] = (42, 70, 48)
        source_gray = np.asarray(Image.fromarray(source_rgb).convert("L"), dtype=np.uint8)
        keep = np.where(source_gray < 110, 255, 0).astype(np.uint8)
        # 模拟连续笔画内部的浅色纹理缺口。
        keep[75:105, 80:140] = 0
        repaired = _restore_source_strokes(keep, source_gray, source_rgb)
        self.assertTrue(np.all(repaired[75:105, 80:140] == 255))

    def test_colored_paper_texture_touching_stroke_is_not_restored(self):
        source_rgb = np.full((180, 220, 3), (232, 181, 91), dtype=np.uint8)
        source_rgb[35:145, 35:185] = (42, 70, 48)
        # 深橙色纸斑与笔画相接，亮度接近墨迹，但可通过色度区分。
        source_rgb[80:110, 185:205] = (140, 100, 45)
        source_gray = np.asarray(Image.fromarray(source_rgb).convert("L"), dtype=np.uint8)
        keep = np.where(source_gray < 110, 255, 0).astype(np.uint8)
        keep[75:105, 80:140] = 0  # 真实笔画缺口仍应修复。
        keep[80:110, 185:205] = 0  # 纸斑应保持透明。
        repaired = _restore_source_strokes(keep, source_gray, source_rgb)
        self.assertTrue(np.all(repaired[75:105, 80:140] == 255))
        self.assertTrue(np.all(repaired[80:110, 185:205] == 0))

    def test_textured_ink_pinholes_are_restored_without_filling_paper_spaces(self):
        paper = (232, 181, 91)
        source_rgb = np.full((240, 320, 3), paper, dtype=np.uint8)
        source_rgb[20:160, 20:200] = (35, 34, 16)
        # 墨色很重时绿色通道阈值会降到 70，这些超过阈值的真实浅墨也须保留。
        source_rgb[40:43, 40:43] = (104, 101, 87)
        source_rgb[50:53, 50:53] = (133, 132, 114)
        source_rgb[60:63, 60:63] = paper  # 真实的微小纸色孔隙。
        source_rgb[90:120, 90:120] = paper  # 封闭的大型字内空白。
        source_rgb[130:133, 20:60] = paper  # 与外部相通的窄笔画缺口。
        source_gray = np.asarray(Image.fromarray(source_rgb).convert("L"), dtype=np.uint8)
        keep = np.where(source_gray < 70, 255, 0).astype(np.uint8)
        before_rgb = source_rgb.copy()
        repaired = _restore_source_strokes(keep, source_gray, source_rgb)
        self.assertTrue(np.all(repaired[40:43, 40:43] == 255))
        self.assertTrue(np.all(repaired[50:53, 50:53] == 255))
        self.assertTrue(np.all(repaired[60:63, 60:63] == 0))
        self.assertTrue(np.all(repaired[90:120, 90:120] == 0))
        self.assertTrue(np.all(repaired[130:133, 20:60] == 0))
        np.testing.assert_array_equal(source_rgb, before_rgb)

    def test_brown_ink_cuts_are_restored_without_recovering_exterior_paper(self):
        paper = (232, 181, 91)
        source_rgb = np.full((240, 320, 3), paper, dtype=np.uint8)
        source_rgb[20:190, 20:220] = (65, 56, 2)
        # 棕墨超过中性墨迹的色度上限。
        # 覆盖较大的内部孔洞和与外部相通的缺口。
        source_rgb[50:70, 60:80] = (122, 90, 20)
        source_rgb[80:90, 195:220] = (122, 90, 20)
        source_rgb[110:140, 220:240] = (140, 100, 45)  # 与字形相接的纸面污迹。
        source_rgb[120:155, 80:115] = paper  # 真实的字内空白。
        source_rgb[160:163, 25:70] = paper  # 与外部相通的细纸缝。
        source_rgb[205:208, 260:263] = (122, 90, 20)  # 孤立颗粒。
        source_rgb[100:120, 140:160] = paper
        source_rgb[108:111, 148:151] = (122, 90, 20)  # 小空白内部的纸面颗粒。
        source_gray = np.asarray(Image.fromarray(source_rgb).convert("L"))
        keep = np.where(source_gray < 70, 255, 0).astype(np.uint8)
        before = source_rgb.copy()
        repaired = _restore_source_strokes(keep, source_gray, source_rgb)
        self.assertTrue(np.all(repaired[50:70, 60:80] == 255))
        self.assertTrue(np.all(repaired[80:90, 195:210] == 255))
        self.assertTrue(np.all(repaired[110:140, 220:240] == 0))
        self.assertTrue(np.all(repaired[120:155, 80:115] == 0))
        self.assertTrue(np.all(repaired[160:163, 25:70] == 0))
        self.assertTrue(np.all(repaired[205:208, 260:263] == 0))
        self.assertTrue(np.all(repaired[100:120, 140:160] == 0))
        self.assertTrue(np.all(repaired[keep > 0] == 255))
        np.testing.assert_array_equal(source_rgb, before)

    def test_faint_edge_refinement_retains_source_fringe_and_rejects_paper(self):
        source = np.full((260, 320, 3), (232, 181, 91), np.uint8)
        source[50:210, 50:230] = (120, 100, 60)
        source[50:210, 228:230] = (163, 147, 100)  # 浅色外缘墨迹。
        source[90:110, 230:240] = (140, 100, 45)  # 紧贴字形的橙色底纹。
        source[120:150, 110:140] = (232, 181, 91)  # 真实的内部空白。
        source[170:172, 50:80] = (232, 181, 91)  # 与外部相通的纸缝。
        source[60:65, 232:234] = (120, 100, 60)  # 附近孤立的深色颗粒。
        keep = np.zeros(source.shape[:2], np.uint8)
        keep[52:208, 52:228] = 255
        keep[120:150, 110:140] = 0
        keep[170:172, 50:80] = 0
        before = source.copy()
        repaired = _refine_faint_stroke_edges(keep.copy(), source)
        self.assertTrue(np.all(repaired[55:85, 228:230] == 255))
        self.assertTrue(np.all(repaired[90:110, 230:240] == 0))
        self.assertTrue(np.all(repaired[120:150, 110:140] == 0))
        self.assertTrue(np.all(repaired[170:172, 50:80] == 0))
        self.assertTrue(np.all(repaired[60:65, 232:234] == 0))
        self.assertTrue(np.all(repaired[keep > 0] == 255))
        self.assertEqual(set(np.unique(repaired)), {0, 255})
        np.testing.assert_array_equal(source, before)

    def test_edge_refinement_does_not_change_clear_dark_strokes_or_blank_pages(self):
        source = np.full((260, 320, 3), (232, 181, 91), np.uint8)
        source[50:210, 50:230] = (25, 20, 8)
        keep = np.zeros(source.shape[:2], np.uint8)
        keep[52:208, 52:228] = 255
        np.testing.assert_array_equal(_refine_faint_stroke_edges(keep.copy(), source), keep)
        blank = np.zeros_like(keep)
        np.testing.assert_array_equal(_refine_faint_stroke_edges(blank.copy(), source), blank)

    def test_dark_stroke_grain_repairs_holes_and_open_cuts_without_restoring_paper(self):
        source = np.full((300, 360, 3), (232, 181, 91), np.uint8)
        texture = np.random.default_rng(640).integers(0, 100, size=(220, 240))
        stroke = np.full((220, 240, 3), (35, 33, 25), np.uint8)
        stroke[texture >= 55] = (70, 67, 52)
        stroke[texture >= 85] = (125, 120, 105)
        source[30:250, 30:270] = stroke
        # 墨色中位数较深的区域过去会略过边缘修复，浅色扫描纹仍可能在笔画内部形成孔洞或在外缘形成缺口。
        source[80:94, 90:104] = (100, 96, 80)
        source[135:155, 30:44] = (100, 96, 80)
        source[170:190, 30:44] = (232, 181, 91)  # 真实的开放纸缝。
        source[110:140, 160:190] = (232, 181, 91)  # 真实的字内空白。
        source[150:160, 270:280] = (140, 100, 45)  # 紧贴笔画的橙色纸面。
        source[55:59, 274:278] = (100, 96, 80)  # 离散的深色颗粒。
        source[210, 270:282] = (100, 96, 80)  # 与字形相接的细背景线。
        source[220:223, 270:290] = (100, 96, 80)  # 宽度为几个像素的扫描细线。
        keep = np.zeros(source.shape[:2], np.uint8)
        keep[30:250, 30:270] = 255
        keep[80:94, 90:104] = 0
        keep[135:155, 30:44] = 0
        keep[170:190, 30:44] = 0
        keep[110:140, 160:190] = 0
        before = source.copy()
        repaired = _refine_faint_stroke_edges(keep.copy(), source)
        self.assertTrue(np.all(repaired[80:94, 90:104] == 255))
        self.assertTrue(np.all(repaired[135:155, 30:44] == 255))
        self.assertTrue(np.all(repaired[170:190, 30:44] == 0))
        self.assertTrue(np.all(repaired[110:140, 160:190] == 0))
        self.assertTrue(np.all(repaired[150:160, 270:280] == 0))
        self.assertTrue(np.all(repaired[55:59, 274:278] == 0))
        self.assertTrue(np.all(repaired[210, 270:282] == 0))
        self.assertTrue(np.all(repaired[220:223, 270:290] == 0))
        self.assertTrue(np.all(repaired[keep > 0] == 255))
        self.assertEqual(set(np.unique(repaired)), {0, 255})
        np.testing.assert_array_equal(source, before)

    def test_textured_faint_tip_repairs_deep_notch_but_preserves_paper_and_components(self):
        source = np.full((280, 340, 3), (232, 181, 91), np.uint8)
        source[::2] = (250, 235, 170)  # 白纸与橙色底纹交替出现。
        texture = np.random.default_rng(331).integers(0, 100, size=(200, 220))
        stroke = np.full((200, 220, 3), (90, 75, 25), np.uint8)
        stroke[texture >= 55] = (120, 100, 60)
        stroke[texture >= 80] = (160, 145, 100)
        stroke[texture >= 98] = (130, 100, 10)
        source[30:230, 30:250] = stroke
        # 与外部相通的缺口深度为 14 像素，超过 3 像素的边缘带。
        source[175:195, 236:250] = (139, 102, 32)
        source[181:183, 241:243] = (247, 230, 174)  # 缺口内部接近白色的墨迹高光。
        source[185:187, 246:248] = (232, 181, 91)  # 真实的纸面小孔仍应保持开放。
        source[190:192, 239:241] = (255, 250, 230)  # 白纸上的真实孔隙。
        source[80:110, 236:250] = (232, 181, 91)  # 真实的开放纸缝。
        source[130:150, 100:130] = (232, 181, 91)  # 真实的内部空白。
        # 孤立纸纹或墨点不能借凸包连到主笔画。
        # 各连通域应独立计算凸包。
        source[180:184, 254:258] = (139, 102, 32)
        keep = np.zeros(source.shape[:2], np.uint8)
        keep[30:230, 30:250] = 255
        keep[175:195, 236:250] = 0
        keep[80:110, 236:250] = 0
        keep[130:150, 100:130] = 0
        before = source.copy()
        repaired = _refine_faint_stroke_edges(keep.copy(), source)
        expected = np.full((20, 14), 255, np.uint8)
        expected[10:12, 10:12] = 0
        expected[15:17, 3:5] = 0
        np.testing.assert_array_equal(repaired[175:195, 236:250], expected)
        self.assertTrue(np.all(repaired[80:110, 236:250] == 0))
        self.assertTrue(np.all(repaired[130:150, 100:130] == 0))
        self.assertTrue(np.all(repaired[180:184, 254:258] == 0))
        self.assertTrue(np.all(repaired[keep > 0] == 255))
        np.testing.assert_array_equal(source, before)

    def test_faint_edge_refinement_is_bounded_and_consistent_at_tile_boundaries(self):
        source = np.full((1100, 1100, 3), (232, 181, 91), np.uint8)
        source[30:1070, 200:515] = (120, 100, 60)
        keep = np.zeros(source.shape[:2], np.uint8)
        keep[30:1070, 200:500] = 255
        repaired = _refine_faint_stroke_edges(keep.copy(), source)
        self.assertTrue(np.all(repaired[80:1020, 500:503] == 255))
        # 检查带以外仍有未纳入的源墨，不应触发反复向外扩张，也不应随分块顺序改变。
        self.assertTrue(np.all(repaired[:, 504:] == 0))
        for row in [511, 512, 513, 1023, 1024]:
            np.testing.assert_array_equal(repaired[row, 495:520], repaired[100, 495:520])

    def test_single_and_batch_exports_are_directly_inside_output_directory(self):
        source = self.make_source("subfolder/first.tif")
        result = process_image(source, self.root / "work", "book", "balanced", True,
                               params={"dpi": 300}, preview_dir=self.root / "preview")
        result["output_dir"] = str(self.root / "work")
        window = desktop.MainWindow()
        self.addCleanup(window.close)
        self.addCleanup(self.qt_app.removeEventFilter, window)
        window.source_root = self.source_root
        window.source = source
        window.output_root = self.root / "manual"
        window.output_root.mkdir()
        unrelated = window.output_root / "first_text.tif"
        unrelated.write_bytes(b"existing user file")
        window.result = result
        window.save_current()
        self.assertEqual(sorted(p.name for p in window.output_root.iterdir()),
                         ["first.tif", "first_text.tif"])
        self.assertEqual(unrelated.read_bytes(), b"existing user file")
        with Image.open(window.output_root / "first.tif") as saved, Image.open(source) as original:
            self.assertEqual(saved.n_frames, 1)
            self.assertEqual(saved.mode, "RGBA")
            self.assertEqual(saved.getpixel((0, 0))[3], 0)
            data = np.array(saved)
            keep = data[:, :, 3] > 0
            self.assertTrue(np.any(keep))
            np.testing.assert_array_equal(data[:, :, :3][keep], np.array(original)[keep])
        second = self.make_source("another/second.tif")
        (self.root / "batch").mkdir()
        unrelated = self.root / "batch" / "first_white.tif"
        unrelated.write_bytes(b"another existing user file")
        summaries = []
        worker = desktop.BatchWorker([source, second], self.source_root, self.root / "batch",
                                     "book", "balanced", True, {"dpi": 600, "use_output_dpi": True})
        worker.completed.connect(summaries.append)
        worker.run()
        self.assertEqual(summaries[0]["succeeded"], 2)
        self.assertEqual(summaries[0]["failed"], [])
        self.assertEqual(sorted(p.name for p in (self.root / "batch").iterdir()),
                         ["first.tif", "first_white.tif", "second.tif"])
        self.assertEqual(unrelated.read_bytes(), b"another existing user file")
        with Image.open(self.root / "batch" / "first.tif") as saved:
            self.assertEqual(saved.n_frames, 1)
            self.assertEqual(saved.mode, "RGBA")
            self.assertEqual(saved.size, (482, 360))
            self.assertEqual(saved.info["dpi"], (600.0, 600.0))

    def test_flat_batch_does_not_overwrite_another_input_with_same_name(self):
        source = self.make_source("first/sample.tif")
        duplicate = self.make_source("second/sample.tif")
        summaries = []
        worker = desktop.BatchWorker([source, duplicate], self.source_root, self.root / "batch",
                                     "book", "conservative", True, {"dpi": 300})
        worker.completed.connect(summaries.append)
        worker.run()
        self.assertEqual(summaries[0]["succeeded"], 1)
        self.assertEqual(summaries[0]["skipped"], 1)
        self.assertEqual(summaries[0]["failed"], [])
        self.assertEqual([p.name for p in (self.root / "batch").iterdir()], ["sample.tif"])

    def test_skipping_unused_preview_preserves_export_pixels_and_resolution(self):
        source = self.make_source()
        params = {"dpi": 600, "use_output_dpi": True}
        normal = process_image(source, self.root / "normal", "book", "balanced", True,
                               params=params, preview_dir=self.root / "shown_preview")
        with patch.object(Image.Image, "thumbnail", side_effect=AssertionError("unused preview generated")):
            batch = process_image(source, self.root / "batch", "book", "balanced", True,
                                  params=params, preview_dir=self.root / "unused_preview", generate_preview=False)
        self.assertFalse((self.root / "unused_preview").exists())
        self.assertEqual(Path(batch["preview_path"]), self.root / "batch" / "sample.tif")
        with Image.open(self.root / "normal" / normal["enhanced"]) as expected, \
                Image.open(self.root / "batch" / batch["enhanced"]) as actual:
            np.testing.assert_array_equal(np.array(actual), np.array(expected))
            self.assertEqual(actual.info["dpi"], expected.info["dpi"])
            self.assertEqual(actual.size, (482, 360))
            self.assertEqual(actual.mode, "RGBA")
            self.assertEqual(actual.n_frames, 1)

    def test_taishan_cleanup_does_not_replace_full_result_with_its_preview(self):
        source = self.make_source()
        output = self.root / "taishan"
        with patch.object(Image.Image, "thumbnail", side_effect=AssertionError("意外生成缩略图")):
            result = taishan_cleanup.process_image(
                source, output, "book", "conservative", True,
                output_format="png", generate_preview=False,
            )
        full = output / result["enhanced"]
        self.assertEqual(Path(result["preview_path"]), full)
        with Image.open(full) as actual, Image.open(source) as original:
            self.assertEqual(actual.size, original.size)
            self.assertEqual(actual.mode, "RGBA")
            self.assertAlmostEqual(actual.info["dpi"][0], result["dpi"], places=1)

    def test_project_batch_saves_finished_pixels_without_a_working_tiff(self):
        self.make_source("原图.jpg")
        identity = "cleanup-shiefuping-v2"
        binding = {"algorithm": identity, "template": "测试", "params": algorithm_parameters("cleanup", identity)}
        bindings = {"cleanup": binding, "characters": {"algorithm": "characters-shiefuping-v1",
                    "template": "测试", "params": {}}}
        project = LibraryProject.create(self.root / "字库", "测试", self.source_root, False,
            {"format": "png", "width": 600, "height": 600, "dpi": 300}, bindings, lambda *_: None)
        source, = project.originals
        params = project.cleanup_parameters(source)
        worker = desktop.BatchWorker([source], project.original, project.initialized,
                                     params["image_type"], params["mode"], params["keep_faint"], params)
        worker.library = project
        summaries = []
        worker.completed.connect(summaries.append)
        with patch("app.processing.export_image", side_effect=AssertionError("批量抠图写入了中间图")):
            worker.run()
        self.assertEqual(summaries[0]["failed"], [])
        self.assertEqual(summaries[0]["succeeded"], 1)
        result = project.result_path(source)
        self.assertEqual(result.suffix, ".png")
        self.assertEqual(list(project.initialized.iterdir()), [result])
        with Image.open(project.working_result(source)) as saved, Image.open(source) as original:
            self.assertEqual(saved.mode, "RGBA")
            self.assertAlmostEqual(saved.info["dpi"][0], original.info["dpi"][0], delta=.0127)
            pixels = np.array(saved)
            ink = pixels[:, :, 3] > 0
            self.assertTrue(ink.any())
            np.testing.assert_array_equal(pixels[:, :, :3][ink], np.array(original)[ink])

    def test_project_batch_runs_images_concurrently_and_reports_each_source(self):
        self.make_source("first.jpg")
        self.make_source("second.tif")
        self.make_source("third.png")
        identity = "cleanup-shiefuping-v2"
        bindings = {"cleanup": {"algorithm": identity, "template": "测试",
                                "params": algorithm_parameters("cleanup", identity)},
                    "characters": {"algorithm": "characters-shiefuping-v1", "template": "测试", "params": {}}}
        project = LibraryProject.create(self.root / "字库", "并行", self.source_root, False,
            {"format": "png", "width": 600, "height": 600, "dpi": 300}, bindings, lambda *_: None)
        first, second, existing = project.originals
        project.result_path(existing).write_bytes(b"existing")
        params = project.cleanup_parameters()
        worker = desktop.BatchWorker([first, second, existing, first], project.original,
                                     project.initialized, params["image_type"], params["mode"],
                                     params["keep_faint"], params)
        worker.library = project
        gate = Barrier(2, timeout=5)
        process = worker._run_library_item

        def run_together(*args):
            gate.wait()
            return process(*args)

        summaries, details, progress = [], [], []
        worker.completed.connect(summaries.append)
        worker.item_finished.connect(lambda name, message: details.append((name, message)))
        worker.overall_progress.connect(lambda index, total, _name: progress.append((index, total)))
        with patch.object(desktop, "_batch_memory_budget", return_value=2**30), \
                patch.object(desktop.os, "cpu_count", return_value=4), \
                patch.object(worker, "_run_library_item", side_effect=run_together):
            worker.run()

        self.assertEqual(summaries[0]["failed"], [])
        self.assertEqual(summaries[0]["succeeded"], 2)
        self.assertEqual(summaries[0]["skipped"], 2)
        self.assertEqual(progress, [(1, 4), (2, 4), (3, 4), (4, 4)])
        self.assertCountEqual([name for name, text in details if "处理完成" in text], [first.name, second.name])
        self.assertCountEqual([name for name, text in details if "已跳过" in text], [existing.name, first.name])
        self.assertEqual(project.result_path(existing).read_bytes(), b"existing")
        self.assertTrue(all(project.cleanup_record(source).get("result") for source in (first, second)))

    def test_project_batch_updates_both_previews_before_the_next_image_finishes(self):
        self.make_source("first.jpg")
        with Image.new("RGB", (333, 222), (238, 217, 172)) as image:
            ImageDraw.Draw(image).rectangle((40, 40, 260, 180), fill=(40, 30, 20))
            image.save(self.source_root / "second.png", dpi=(600, 600))
        identity = "cleanup-shiefuping-v2"
        bindings = {"cleanup": {"algorithm": identity, "template": "测试",
                                "params": algorithm_parameters("cleanup", identity)},
                    "characters": {"algorithm": "characters-shiefuping-v1", "template": "测试", "params": {}}}
        project = LibraryProject.create(self.root / "字库", "同步预览", self.source_root, False,
            {"format": "png", "width": 600, "height": 600, "dpi": 300}, bindings, lambda *_: None)
        first, second = project.originals
        window = desktop.MainWindow()
        self.addCleanup(window.close)
        window.open_library_stage(project, 0)
        self.assertTrue(window.preview_worker.wait(5000))
        window.resize(1280, 720)
        window.show()
        self.qt_app.processEvents()
        self.assertEqual(window.original_filename.text(), first.name)
        self.assertEqual(window.cleaned_filename.text(), "")
        for filename in (window.original_filename, window.cleaned_filename):
            panel = filename.parentWidget()
            self.assertTrue(filename.isVisible())
            self.assertAlmostEqual(filename.mapTo(panel, filename.rect().center()).x(),
                                   panel.rect().center().x(), delta=1)
        buttons = (window.cleanup_delete_button, window.cleanup_review_button,
                   window.cleanup_confirm_button)
        self.assertEqual([button.text() for button in buttons],
                         ["删除当前图片", "保存修改", "通过审核"])
        self.assertFalse(window.reset_view_button.icon().isNull())
        self.assertEqual(window.reset_view_button.toolTip(), "重置视图 · 适合窗口")
        self.assertEqual(window.reset_view_button.accessibleName(), "重置视图")
        toolbar_buttons = (*buttons, window.reset_view_button, window.previous_button,
                           window.next_button, window.jump_spin)
        self.assertTrue(all(button.isVisible() for button in toolbar_buttons))
        centers = [button.mapTo(window, button.rect().center())
                   for button in toolbar_buttons]
        self.assertLessEqual(max(center.y() for center in centers) - min(center.y() for center in centers), 2)
        navigation = window.cleanup_project_navigation
        self.assertEqual(window.cleanup_delete_button.mapTo(navigation,
                         window.cleanup_delete_button.rect().topLeft()).x(), 0)
        self.assertIs(window.cleanup_review_button.parentWidget(), window.cleanup_confirm_button.parentWidget())
        action_group = window.cleanup_review_button.parentWidget()
        self.assertIs(window.reset_view_button.parentWidget(), navigation)
        self.assertLess(action_group.mapTo(navigation, action_group.rect().center()).x(),
                        window.reset_view_button.mapTo(navigation,
                        window.reset_view_button.rect().center()).x())
        self.assertLess(action_group.geometry().right(), window.cleanup_paging.x())
        self.assertEqual(window.cleanup_paging.mapTo(navigation, window.cleanup_paging.rect().topRight()).x(),
                         navigation.rect().right())
        self.assertAlmostEqual(window.reset_view_button.mapTo(navigation,
                               window.reset_view_button.rect().center()).x(),
                               navigation.rect().center().x(), delta=1)
        self.assertAlmostEqual(window.cleaned_view.height(), window.original_view.height(), delta=1)
        self.assertFalse(window.export_button.isVisible())
        self.assertFalse(window.cleanup_pages.tabBar().isVisible())
        release_second = Event()
        process_item = desktop.BatchWorker._run_library_item

        def process(worker, source, binding, params):
            if source == second and not release_second.wait(10):
                raise RuntimeError("等待检查第一张预览超时")
            return process_item(worker, source, binding, params)

        with patch.object(desktop, "_batch_memory_budget", return_value=2**30), \
                patch.object(desktop.os, "cpu_count", return_value=4), \
                patch.object(desktop.BatchWorker, "_run_library_item", process), \
                patch.object(desktop, "show_message"):
            window.batch_button.click()
            try:
                for _ in range(500):
                    self.qt_app.processEvents()
                    if window.cleaned_view._high_res_source == project.result_path(first):
                        break
                    QTest.qWait(10)
                self.assertTrue(window.batch_worker.isRunning())
                self.assertEqual(window.original_view._high_res_source, first)
                self.assertEqual(window.cleaned_view._high_res_source, project.result_path(first))
                self.assertEqual(window.current_index, 0)
                self.assertEqual(window.progress_bar.value(), 50)
                self.assertFalse(window.progress_bar.isHidden())
                self.assertTrue(window.cancel_batch_button.isVisible())
                self.assertTrue(window.cancel_batch_button.isEnabled())
                self.assertLess(window.progress_bar.geometry().right(), window.cancel_batch_button.x())
                self.assertEqual(window.status.geometry().center(), window.progress_bar.geometry().center())
                self.assertEqual(window.progress_bar.x(), 0)
                self.assertEqual(window.cancel_batch_button.geometry().right(),
                                 window.progress_bar.parentWidget().rect().right())
                self.assertFalse(window.cleaned_view.eraser_target)
                self.assertFalse(window.cleanup_review_button.isEnabled())
            finally:
                release_second.set()
                self.assertTrue(window.batch_worker.wait(10000))
                self.qt_app.processEvents()

        self.assertEqual(window.original_view._high_res_source, second)
        self.assertEqual(window.cleaned_view._high_res_source, project.result_path(second))
        self.assertEqual(window.original_view.source_size, (333, 222))
        self.assertEqual(window.cleaned_view.source_size, (333, 222))
        self.assertAlmostEqual(window.cleaned_view.image_dpi, 600, places=1)
        self.assertAlmostEqual(window.original_view.zoom, window.cleaned_view.zoom)
        self.assertEqual(window.current_index, 1)
        self.assertEqual(window.cleanup_project_files.currentRow(), 1)
        self.assertEqual(window.cleanup_log.rowCount(), 0)
        self.assertTrue(window.progress_bar.isHidden())
        self.assertTrue(window.cancel_batch_button.isHidden())
        self.assertFalse(window.cleanup_review_button.isEnabled())
        self.assertTrue(window.current_saved)
        self.assertEqual(window.original_filename.text(), second.name)
        self.assertEqual(window.cleaned_filename.text(), project.result_path(second).name)
        window.original_view.set_view_state(window.original_view.zoom * 2, QPointF(30, 40))
        window.cleaned_view.set_view_state(window.cleaned_view.zoom * 2, QPointF(-20, 50))
        window.reset_view_button.click()
        fit_scale = min(window.original_view.fit_scale(), window.cleaned_view.fit_scale())
        for view in (window.original_view, window.cleaned_view):
            self.assertAlmostEqual(view.zoom, fit_scale)
            self.assertEqual(view.pan, QPointF())
        window.cleanup_review_button.click()
        self.assertFalse(project.cleanup_record(second)["reviewed"])

        window.previous_button.click()
        self.assertEqual(window.original_filename.text(), first.name)
        self.assertTrue(window.progress_bar.isHidden())
        self.assertTrue(window.original_view._loading_timer.isActive())
        self.assertTrue(window.cleaned_view._loading_timer.isActive())
        for worker in tuple(window._cleanup_preview_workers.values()):
            self.assertTrue(worker.wait(5000))
        self.qt_app.processEvents()
        self.assertFalse(window.original_view._loading_timer.isActive())
        self.assertFalse(window.cleaned_view._loading_timer.isActive())
        self.assertTrue(window.progress_bar.isHidden())
        result_name = project.result_path(first).name
        self.assertEqual(window.cleaned_filename.text(), result_name)

        edited = window._ensure_edited_image()
        self.assertIsNotNone(edited)
        ys, xs = np.nonzero(np.asarray(edited.getchannel("A")))
        y, x = ys[len(ys) // 2], xs[len(xs) // 2]
        rect = window.cleaned_view._image_rect()
        point = QPointF(rect.left() + (x + .5) * rect.width() / edited.width,
                        rect.top() + (y + .5) * rect.height() / edited.height)
        window.erase_processed_stroke(point, point)
        self.assertEqual(window.cleaned_filename.text(), f"{result_name}（未保存）")
        with patch.object(desktop, "ask_message", return_value=True):
            self.assertTrue(window.save_current())
        self.assertEqual(window.cleaned_filename.text(), result_name)

    def test_batch_skips_existing_outputs_without_processing_or_overwriting(self):
        source = self.make_source("existing.jpg")
        new_source = self.make_source("new.jpg")
        output = self.root / "batch"
        output.mkdir()
        existing = output / "existing.tif"
        existing.write_bytes(b"leave the existing file untouched")
        before = existing.read_bytes(), existing.stat().st_mtime_ns
        summaries, progress = [], []
        worker = desktop.BatchWorker([source, new_source], self.source_root, output,
                                     "book", "conservative", True, {"dpi": 300})
        worker.completed.connect(summaries.append)
        worker.overall_progress.connect(lambda current, total, name: progress.append((current, total)))
        with patch.object(desktop, "process_image", wraps=process_image) as process:
            worker.run()
        self.assertEqual(process.call_count, 1)
        self.assertEqual(process.call_args.args[0], new_source)
        self.assertFalse(process.call_args.kwargs["generate_preview"])
        self.assertEqual(summaries[0]["succeeded"], 1)
        self.assertEqual(summaries[0]["skipped"], 1)
        self.assertEqual(summaries[0]["failed"], [])
        self.assertEqual(progress, [(1, 2), (2, 2)])
        self.assertEqual((existing.read_bytes(), existing.stat().st_mtime_ns), before)
        self.assertTrue((output / "new.tif").is_file())
        # 重新运行已完成的批次时，应跳过所有已有结果。
        worker = desktop.BatchWorker([source, new_source], self.source_root, output,
                                     "book", "conservative", True, {"dpi": 600})
        worker.completed.connect(summaries.append)
        with patch.object(desktop, "process_image") as process:
            worker.run()
        process.assert_not_called()
        self.assertEqual(summaries[-1]["succeeded"], 0)
        self.assertEqual(summaries[-1]["skipped"], 2)
        self.assertEqual(summaries[-1]["failed"], [])
        self.assertEqual((existing.read_bytes(), existing.stat().st_mtime_ns), before)

    def test_processing_refuses_to_overwrite_the_source_tiff(self):
        source = self.make_source()
        original_bytes = source.read_bytes()
        with self.assertRaises(ValueError):
            process_image(source, source.parent, "book", "balanced", True)
        self.assertEqual(source.read_bytes(), original_bytes)

    def test_ctrl_eraser_makes_processed_pixels_transparent_and_save_uses_edit(self):
        source = self.make_source()
        result = process_image(source, self.root / "work", "book", "conservative", True,
                               params={"dpi": 300}, preview_dir=self.root / "preview")
        result["output_dir"] = str(self.root / "work")
        window = desktop.MainWindow()
        self.addCleanup(window.close)
        self.addCleanup(self.qt_app.removeEventFilter, window)
        window.source_root = self.source_root
        window.source = source
        window.output_root = self.root / "save"
        window.processing_done(result)
        window.cleaned_view.resize(420, 300)
        self.qt_app.processEvents()
        edited = window._ensure_edited_image()
        self.assertIsNotNone(edited)
        alpha = np.array(edited.getchannel("A"))
        ys, xs = np.where(alpha > 0)
        self.assertGreater(len(xs), 0)
        x, y = int(xs[len(xs) // 2]), int(ys[len(ys) // 2])
        rect = window.cleaned_view._image_rect()
        point = QPointF(rect.left() + x / max(1, edited.width - 1) * rect.width(),
                        rect.top() + y / max(1, edited.height - 1) * rect.height())
        window.erase_processed_stroke(point, point)
        self.assertEqual(edited.getpixel((x, y))[3], 0)
        window.finish_erase()
        self.assertTrue(window._edited_dirty)
        self.assertIsNone(window._edited_result_path)  # 每次点击不应写入整张图像文件。

        window.output_root.mkdir()
        destination = window.output_root / "sample.tif"
        destination.write_bytes(b"keep this file")
        before = destination.read_bytes()
        with patch.object(desktop.QMessageBox, "question", return_value=desktop.QMessageBox.StandardButton.No):
            window.save_current()
        self.assertEqual(destination.read_bytes(), before)
        with patch.object(desktop.QMessageBox, "question", return_value=desktop.QMessageBox.StandardButton.Yes):
            window.save_current()
        self.assertNotEqual(destination.read_bytes(), before)
        with Image.open(destination) as saved:
            self.assertEqual(saved.mode, "RGBA")
            self.assertEqual(saved.n_frames, 1)

    def test_eraser_size_changes_cursor_and_ctrl_z_restores_alpha_snapshot(self):
        source = self.make_source()
        result = process_image(source, self.root / "work", "book", "conservative", True,
                               params={"dpi": 300}, preview_dir=self.root / "preview")
        result["output_dir"] = str(self.root / "work")
        window = desktop.MainWindow()
        self.addCleanup(window.close)
        self.addCleanup(self.qt_app.removeEventFilter, window)
        window.source = source
        window.output_root = self.root / "save"
        window.processing_done(result)
        before = np.array(window._ensure_edited_image().getchannel("A"))
        old_size = window.cleaned_view.eraser_size
        window.cleaned_view.set_eraser_modifier_active(True)
        window.cleaned_view.adjust_eraser_size(120)
        self.assertGreater(window.cleaned_view.eraser_size, old_size)
        self.assertEqual(window.cleaned_view.cursor().shape(), desktop.Qt.CursorShape.BlankCursor)
        window.begin_erase()
        image = window._edited_image
        ys, xs = np.where(before > 0)
        x, y = int(xs[len(xs) // 2]), int(ys[len(ys) // 2])
        rect = window.cleaned_view._image_rect()
        point = QPointF(rect.left() + x / max(1, image.width - 1) * rect.width(),
                        rect.top() + y / max(1, image.height - 1) * rect.height())
        window.erase_processed_stroke(point, point)
        window.finish_erase()
        self.assertFalse(np.array_equal(np.array(image.getchannel("A")), before))
        window.undo_erase()
        np.testing.assert_array_equal(np.array(image.getchannel("A")), before)

    def test_existing_result_preview_is_loaded_and_marked_until_manual_refresh(self):
        source = self.make_source()
        existing_dir = self.root / "existing"
        result = process_image(source, existing_dir, "book", "conservative", True,
                               params={"dpi": 600, "use_output_dpi": True}, preview_dir=self.root / "existing_preview")
        window = desktop.MainWindow()
        self.addCleanup(window.close)
        self.addCleanup(self.qt_app.removeEventFilter, window)
        window.source_root = self.source_root
        window.source = source
        window.output_root = existing_dir
        window.files = [source]
        window.current_index = 0
        window._update_page_controls()
        window.original_view.set_image(source, high_res_source=source)
        window.original_view.set_coordinate_size(241, 180, 300)
        window._existing_result_source = existing_dir / "sample.tif"
        window.existing_result_preview_ready(str(self.root / "existing_preview" / "sample_preview.png"),
                                              result["width"], result["height"])
        self.assertIsNotNone(window.result)
        self.assertEqual(window.result["output_dir"], str(existing_dir))
        self.assertIn("已存在", window.status.text())
        self.assertTrue(window.process_button.isEnabled())
        self.assertAlmostEqual(window.original_view.image_dpi, 300)
        self.assertAlmostEqual(window.cleaned_view.image_dpi, 600)

    def test_output_resolution_switch_preserves_source_when_disabled(self):
        source = self.make_source()
        unchanged = process_image(
            source,
            self.root / "unchanged",
            "book",
            "conservative",
            True,
            params={"dpi": 600, "use_output_dpi": False},
        )
        with Image.open(self.root / "unchanged" / "sample.tif") as saved:
            self.assertEqual(saved.size, (241, 180))
            self.assertEqual(saved.info["dpi"], (300.0, 300.0))
        self.assertEqual(unchanged["width"], 241)
        self.assertEqual(unchanged["height"], 180)
        self.assertFalse(unchanged["used_output_dpi"])

        resampled = process_image(
            source,
            self.root / "resampled",
            "book",
            "conservative",
            True,
            params={"dpi": 600, "use_output_dpi": True},
        )
        with Image.open(self.root / "resampled" / "sample.tif") as saved:
            self.assertEqual(saved.size, (482, 360))
            self.assertEqual(saved.info["dpi"], (600.0, 600.0))
        self.assertEqual(resampled["width"], 482)
        self.assertEqual(resampled["height"], 360)
        self.assertTrue(resampled["used_output_dpi"])

    def test_jump_control_targets_requested_index(self):
        window = desktop.MainWindow()
        self.addCleanup(window.close)
        self.addCleanup(self.qt_app.removeEventFilter, window)
        window.files = [self.make_source("one.tif"), self.make_source("two.tif"), self.make_source("three.tif")]
        window.current_index = 0
        window._update_page_controls()
        window.jump_spin.setValue(3)
        with patch.object(window, "load_current_file") as load:
            window.jump_to_file()
        self.assertEqual(window.current_index, 2)
        self.assertFalse(hasattr(window, "_auto_process_after_preview"))
        load.assert_called_once_with()

    def test_project_save_is_enabled_only_for_a_new_result_or_changed_pixels(self):
        self.make_source()
        identity = "cleanup-shiefuping-v2"
        bindings = {"cleanup": {"algorithm": identity, "template": "测试",
                                "params": algorithm_parameters("cleanup", identity)},
                    "characters": {"algorithm": "characters-shiefuping-v1", "template": "测试", "params": {}}}
        project = LibraryProject.create(self.root / "字库", "保存按钮", self.source_root, False,
            {"format": "png", "width": 600, "height": 600, "dpi": 300}, bindings, lambda *_: None)
        source, = project.originals
        window = desktop.MainWindow()
        self.addCleanup(window.close)
        self.addCleanup(self.qt_app.removeEventFilter, window)
        window.library = project
        window.source_root, window.output_root = project.original, project.initialized
        window.files, window.current_index, window.source = [source], 0, source
        window._refresh_cleanup_project_files()
        button = window.cleanup_review_button
        button.ensurePolished()

        def button_background():
            rendered = button.grab().toImage()
            return rendered.pixelColor(8, rendered.height() // 2).name()

        self.assertFalse(button.isEnabled())
        self.assertEqual(button_background(), "#20262d")

        with Image.new("RGBA", (240, 180)) as image:
            image.paste((0, 0, 0, 255), (100, 70, 140, 110))
            result_path = project.save_initialized(source, image, (300, 300), {}, manual=False)
        result = window._existing_result_details(result_path, (240, 180), (300, 300))
        with patch.object(window, "_prepare_edit_image"):
            window.processing_done(result, existing=True)
        self.assertFalse(button.isEnabled())

        window._ensure_edited_image()
        rect = window.cleaned_view._image_rect()
        empty = rect.topLeft() + QPointF(1, 1)
        window.begin_erase()
        window.erase_processed_stroke(empty, empty)
        window.finish_erase()
        self.assertFalse(button.isEnabled())
        window.begin_erase()
        window.erase_processed_stroke(rect.center(), rect.center())
        window.finish_erase()
        self.assertTrue(button.isEnabled())
        self.assertEqual(button_background(), "#287b68")
        window.undo_erase()
        self.assertFalse(button.isEnabled())
        self.assertEqual(button_background(), "#20262d")

        with patch.object(window, "_prepare_edit_image"):
            window.process()
            self.assertFalse(button.isEnabled())
            self.assertTrue(window.worker.wait(10000))
            self.qt_app.processEvents()
        self.assertTrue(button.isEnabled())
        with patch.object(desktop, "ask_message", return_value=True):
            button.click()
        self.assertFalse(button.isEnabled())
        self.assertEqual(button_background(), "#20262d")
        self.assertTrue(project.cleanup_record(source)["reviewed"])

    def test_cleanup_page_jump_arrows_use_their_full_width(self):
        window = desktop.MainWindow()
        self.addCleanup(window.close)
        window._layout_cleanup_library(True)
        window.resize(1280, 720)
        window.show()
        self.qt_app.processEvents()
        spin = window.jump_spin
        spin.setEnabled(True)
        spin.setRange(1, 99)
        option = QStyleOptionSpinBox()
        spin.initStyleOption(option)
        for control, expected in ((QStyle.SubControl.SC_SpinBoxUp, 6),
                                  (QStyle.SubControl.SC_SpinBoxDown, 4)):
            rect = spin.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, option, control, spin)
            self.assertGreaterEqual(rect.width(), 24)
            self.assertLess(spin.lineEdit().geometry().right(), rect.left())
            for x in (rect.left() + 1, rect.center().x(), rect.right() - 1):
                spin.setValue(5)
                QTest.mouseClick(spin, Qt.MouseButton.LeftButton, pos=QPoint(x, rect.center().y()))
                self.assertEqual(spin.value(), expected)

    def test_cleanup_confirm_reviews_saved_pixels_and_saves_dirty_results(self):
        self.make_source()
        bindings = {"cleanup": {"algorithm": "cleanup-shiefuping-v2", "template": "测试", "params": {}},
                    "characters": {"algorithm": "characters-shiefuping-v1", "template": "测试", "params": {}}}
        project = LibraryProject.create(self.root / "字库", "确认审核", self.source_root, False,
            {"format": "png", "width": 600, "height": 600, "dpi": 300}, bindings, lambda *_: None)
        source, = project.originals
        window = desktop.MainWindow()
        self.addCleanup(window.close)
        window.library = project
        window.source_root, window.output_root = project.original, project.initialized
        window.files, window.current_index, window.source = [source], 0, source
        window._refresh_cleanup_project_files()
        self.assertEqual(window.process_button.text(), "初始化当前页")
        self.assertFalse(window.cleanup_confirm_button.isEnabled())
        with Image.new("RGBA", (240, 180), (0, 0, 0, 255)) as image:
            result_path = project.save_initialized(source, image, (300, 300), {}, manual=False)
        result = window._existing_result_details(result_path, (240, 180), (300, 300))
        with patch.object(window, "_prepare_edit_image"):
            window.processing_done(result, existing=True)
        self.assertEqual(window.process_button.text(), "重新初始化当前页")
        before = result_path.read_bytes(), result_path.stat().st_mtime_ns
        self.assertTrue(window.cleanup_confirm_button.isEnabled())
        with patch.object(window, "save_current") as save:
            window.cleanup_confirm_button.click()
            save.assert_not_called()
        self.assertEqual(project.cleanup_state(source), "已审核")
        self.assertEqual((result_path.read_bytes(), result_path.stat().st_mtime_ns), before)
        self.assertFalse(window.cleanup_confirm_button.isEnabled())
        window._edited_dirty = True
        window._update_cleanup_save_button()
        self.assertTrue(window.cleanup_confirm_button.isEnabled())
        with patch.object(window, "save_current", return_value=False) as save:
            window.cleanup_confirm_button.click()
            save.assert_called_once_with(reviewed=True)
        self.assertTrue(window._edited_dirty)
        window._edited_dirty = False

    def test_home_statistics_do_not_block_reopening_and_cannot_overwrite_new_counts(self):
        self.make_source()
        identity = "cleanup-shiefuping-v2"
        bindings = {"cleanup": {"algorithm": identity, "template": "测试",
                                "params": algorithm_parameters("cleanup", identity)},
                    "characters": {"algorithm": "characters-shiefuping-v1", "template": "测试", "params": {}}}
        project = LibraryProject.create(self.root / "字库", "后台统计", self.source_root, False,
            {"format": "png", "width": 600, "height": 600, "dpi": 300}, bindings, lambda *_: None)
        source, = project.originals
        window = desktop.MainWindow()
        self.addCleanup(window.close)
        self.addCleanup(self.qt_app.removeEventFilter, window)
        home = window.project_home
        home.libraries = project.directory.parent
        entered, release = Event(), Event()
        working_result = LibraryProject.working_result

        def wait_for_statistics(library, original):
            if desktop.QThread.currentThread() is home._statistics_task:
                entered.set()
                if not release.wait(5):
                    raise OSError("测试未释放后台统计")
            return working_result(library, original)

        try:
            with patch.object(LibraryProject, "working_result", wait_for_statistics):
                window.show_library_home()
                self.assertTrue(entered.wait(5))
                self.assertFalse(window.library_busy())
                home.stage_buttons[1].click()
                self.assertEqual(window.workspace_stack.currentIndex(), 0)
                self.assertEqual(window.source, source)
                window.show_library_home()
                self.assertIs(window.workspace_stack.currentWidget(), home)
                home.stage_buttons[1].click()
                self.assertEqual(window.workspace_stack.currentIndex(), 0)
                self.assertEqual(window.source, source)
                with Image.new("RGBA", (240, 180), (5, 5, 5, 255)) as result:
                    project.save_initialized(source, result, (300, 300), {}, manual=False)
                home.update_page_counts(project, {source.stem: None})
                home._accept_statistics(project.directory, 0, {})
                self.assertTrue(home.stage_buttons[2].isEnabled())
        finally:
            release.set()

    def test_cleanup_reopen_restores_saved_or_discarded_pixels_and_view(self):
        self.make_source("first.tif")
        self.make_source("second.png")
        identity = "cleanup-shiefuping-v2"
        bindings = {"cleanup": {"algorithm": identity, "template": "测试",
                                "params": algorithm_parameters("cleanup", identity)},
                    "characters": {"algorithm": "characters-shiefuping-v1", "template": "测试", "params": {}}}
        project = LibraryProject.create(self.root / "字库", "恢复预览", self.source_root, False,
            {"format": "png", "width": 600, "height": 600, "dpi": 300}, bindings, lambda *_: None)
        _, source = project.originals
        with Image.new("RGBA", (240, 180), (5, 5, 5, 255)) as result:
            saved = project.save_initialized(source, result, (300, 300), {}, manual=False)
        window = desktop.MainWindow()
        self.addCleanup(window.close)
        self.addCleanup(self.qt_app.removeEventFilter, window)
        home = window.project_home
        home.libraries = project.directory.parent

        def finish_previews():
            for _ in range(4):
                for worker in tuple(window._cleanup_preview_workers.values()):
                    self.assertTrue(worker.wait(5000))
                self.qt_app.processEvents()
                if not window._cleanup_preview_workers:
                    break
            self.assertFalse(window._cleanup_preview_waiting)

        self.addCleanup(setattr, window, "_edited_dirty", False)
        window.show_library_home()
        home.stage_buttons[1].click()
        window.change_file(1)
        finish_previews()
        self.assertEqual(window.source, source)
        self.assertEqual(window.cleaned_view._high_res_source, saved)
        zoom, pan = 620, QPointF(13, -12)
        window.original_view.set_view_state(zoom, pan)
        window.cleaned_view.set_view_state(zoom, pan)

        for action, expected_alpha in (("丢弃", 255), ("保存", 0)):
            edited = window._ensure_edited_image()
            point = window.cleaned_view._image_rect().center()
            window.begin_erase()
            window.erase_processed_stroke(point, point)
            window.finish_erase()
            self.assertEqual(edited.getpixel((120, 90))[3], 0)

            def choose(dialog):
                dialog._chosen = next(button for button in dialog.buttons() if button.text() == action)

            with (
                patch.object(desktop.QMessageBox, "exec", choose),
                patch.object(desktop.QMessageBox, "clickedButton", lambda dialog: dialog._chosen),
                patch.object(desktop, "ask_message", return_value=True),
            ):
                window.show_library_home()
            self.assertIs(window.workspace_stack.currentWidget(), home)
            home.stage_buttons[1].click()
            finish_previews()
            self.assertEqual(window.source, source)
            self.assertEqual(window.original_view.zoom, zoom)
            self.assertEqual(window.cleaned_view.pan, pan)
            self.assertEqual(window._ensure_edited_image().getpixel((120, 90))[3], expected_alpha)
            self.assertFalse(window.cleanup_review_button.isEnabled())

    def test_project_navigation_offers_save_and_stays_when_save_is_cancelled_or_fails(self):
        first = self.make_source("first.tif")
        self.make_source("second.png")
        identity = "cleanup-shiefuping-v2"
        bindings = {"cleanup": {"algorithm": identity, "template": "测试",
                                "params": algorithm_parameters("cleanup", identity)},
                    "characters": {"algorithm": "characters-shiefuping-v1", "template": "测试", "params": {}}}
        project = LibraryProject.create(self.root / "字库", "翻页保存", self.source_root, False,
            {"format": "png", "width": 600, "height": 600, "dpi": 300}, bindings, lambda *_: None)
        source, next_source = project.originals
        window = desktop.MainWindow()
        self.addCleanup(window.close)
        window.library = project
        window.files = project.originals
        window.output_root = project.initialized
        window.current_index, window.source = 0, source
        window._refresh_cleanup_project_files()
        window._update_page_controls()
        result_path = project.result_path(source)
        with Image.open(first) as image:
            project.save_initialized(source, image, (300, 300),
                                     project.cleanup_provenance(project.cleanup_parameters(source), source), manual=False)
        window.result = {"output_dir": str(result_path.parent), "enhanced": result_path.name}
        with Image.open(result_path) as image:
            window._edited_image = image.copy()
        self.addCleanup(window._edited_image.close)
        window._edited_image.putpixel((100, 100), (0, 0, 0, 0))
        window._edited_dirty = True

        actual_exec = desktop.QMessageBox.exec
        choices = iter(("取消", "保存", "取消", "保存", "覆盖", "保存", "覆盖", "丢弃"))
        labels = []

        def click_dialog(dialog):
            buttons = {button.text(): button for button in dialog.buttons()}
            labels.append(set(buttons))
            button = buttons[next(choices)]
            QTimer.singleShot(0, button.click)
            return actual_exec(dialog)

        def check_save_progress(_value, _message):
            self.assertTrue(window._saving_current)
            self.assertFalse(window.cleanup_project_sidebar.isEnabled())
            self.assertFalse(window.cleanup_preview.isEnabled())
            window.change_file(1)
            self.assertEqual(window.current_index, 0)
            self.assertFalse(window.save_current())

        with patch.object(desktop.QMessageBox, "exec", click_dialog), \
                patch.object(window, "_set_progress", side_effect=check_save_progress), \
                patch.object(window, "load_current_file") as load, \
                patch.object(desktop, "show_message") as warning:
            window.next_button.click()
            window.next_button.click()
            with patch.object(project, "save_initialized", side_effect=OSError("模拟保存失败")):
                window.next_button.click()
            warning.assert_called_once()
            self.assertEqual(window.current_index, 0)
            self.assertTrue(window._edited_dirty)
            load.assert_not_called()

            window.next_button.click()
            load.assert_called_once_with()
            self.assertEqual(window.current_index, 1)
            self.assertFalse(window._edited_dirty)
            self.assertTrue(project.cleanup_record(source)["reviewed"])

            window.source = next_source
            window._edited_dirty = True
            load.reset_mock()
            window.previous_button.click()
            load.assert_called_once_with()
            self.assertEqual(window.current_index, 0)
            self.assertFalse(project.result_path(next_source).exists())

        self.assertEqual(labels[0], {"保存", "丢弃", "取消"})
        with Image.open(result_path) as saved:
            self.assertEqual(saved.getpixel((100, 100))[3], 0)


if __name__ == "__main__":
    unittest.main()
