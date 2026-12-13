import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from app import segmentation, taishan_segmentation
from app.exporting import read_text_image
from app.segmentation import (CharacterRegion, crop_character, export_character_regions,
                              segment_characters, trim_character_transparency,
                              _fit_separating_polygon)


class CharacterSegmentationTests(unittest.TestCase):
    def test_taishan_recovered_stroke_padding_stops_at_ink_and_adjacent_box(self):
        for obstruction, expected in (("blank", 64), ("box", 63), ("ink", 62)):
            with self.subTest(obstruction=obstruction):
                mask = np.zeros((120, 145), dtype=np.uint8)
                mask[14:45, 27:70] = 1
                mask[56:61, 28:72] = 1
                mask[68:99, 85:122] = 1
                if obstruction == "ink":
                    mask[62, 64] = 1
                original = [(20, 10, 60, 40), (78 if obstruction == "box" else 81, 63, 55, 40)]
                for reading_order, image, coords in (
                    ("vertical_rl", mask, original),
                    ("horizontal_lr", mask.T.copy(), [(y, x, h, w) for x, y, w, h in original]),
                ):
                    regions = [CharacterRegion(*box) for box in coords]
                    first, second = taishan_segmentation._expand_boundary_strokes(image, regions, reading_order)
                    actual = (first.x, first.y, first.width, first.height)
                    expected_box = (20, 10, 60, expected - 10) if reading_order == "vertical_rl" else (
                        10, 20, expected - 10, 60)
                    self.assertEqual(actual, expected_box)
                    self.assertEqual((second.x, second.y, second.width, second.height), coords[1])

    def assert_whole_glyphs(self, truth, regions):
        """检查每个有标签的字形都被一个裁切结果完整覆盖，且没有混入邻字。"""
        self.assertEqual(len(regions), int(truth.max()))
        used = set()
        for glyph in range(1, int(truth.max()) + 1):
            ys, xs = np.nonzero(truth == glyph)
            matches = [i for i, r in enumerate(regions)
                       if r.x <= xs.min() and r.y <= ys.min()
                       and r.x + r.width > xs.max() and r.y + r.height > ys.max()]
            self.assertEqual(len(matches), 1, f"字形 {glyph} 未被一个框完整包含")
            index = matches[0]
            self.assertNotIn(index, used)
            used.add(index)
            r = regions[index]
            crop = truth[r.y:r.y + r.height, r.x:r.x + r.width]
            self.assertFalse(np.any((crop != 0) & (crop != glyph)), f"字形 {glyph} 混入相邻字")

    def test_thin_connected_tip_outside_projection_band_is_never_clipped(self):
        truth = np.zeros((680, 600), dtype=np.uint8)
        glyph = 0
        for x in (50, 350):
            for y in (40, 340):
                glyph += 1
                truth[y:y + 170, x:x + 160] = glyph
        # 细笔画弱于投影阈值。
        # 旧版外侧半边距在此截断了与主笔画相连的笔尖。
        truth[510:675, 420:422] = 4
        original = truth.copy()
        regions = segment_characters(np.where(truth, 255, 0).astype(np.uint8))
        self.assert_whole_glyphs(truth, regions)
        np.testing.assert_array_equal(truth, original)

    def staggered_columns(self):
        truth = np.zeros((1100, 940), dtype=np.uint8)
        glyph = 0
        for column in range(3):
            for row in range(3):
                glyph += 1
                x = 65 + column * 285 + (row - 1) * 20
                y = 40 + row * 275 + column * 85
                # 独立偏旁，包括狭窄的离散点。
                truth[y:y + 180, x:x + 45] = glyph
                truth[y + 25:y + 180, x + 70:x + 155] = glyph
                truth[y:y + 12, x + 95:x + 107] = glyph
        return truth

    def test_staggered_columns_use_independent_character_positions(self):
        truth = self.staggered_columns()
        regions = segment_characters(np.where(truth, 255, 0).astype(np.uint8))
        self.assert_whole_glyphs(truth, regions)
        # 传统阅读顺序为先右列，再从上到下。
        for r, glyph in zip(regions, (7, 8, 9, 4, 5, 6, 1, 2, 3)):
            self.assertIn(glyph, np.unique(truth[r.y:r.y + r.height, r.x:r.x + r.width]))

    def test_staggered_horizontal_rows_use_independent_character_positions(self):
        truth = self.staggered_columns().T.copy()
        regions = segment_characters(np.where(truth, 255, 0).astype(np.uint8), "horizontal_lr")
        self.assert_whole_glyphs(truth, regions)
        for r, glyph in zip(regions, range(1, 10)):
            self.assertIn(glyph, np.unique(truth[r.y:r.y + r.height, r.x:r.x + r.width]))

    def test_layout_switches_axis_when_staggered_rows_have_no_column_gutter(self):
        truth = np.zeros((1050, 1200), dtype=np.uint8)
        glyph = 0
        for row in range(3):
            for column in range(3):
                glyph += 1
                x, y = 40 + column * 260 + row * 150, 40 + row * 300 + column * 35
                truth[y:y + 160, x:x + 140] = glyph
        regions = segment_characters(np.where(truth, 255, 0).astype(np.uint8))
        self.assert_whole_glyphs(truth, regions)

    def test_scattered_glyphs_without_global_gutters_keep_radicals_together(self):
        truth = np.zeros((560, 560), dtype=np.uint8)
        for glyph, (x, y) in enumerate(((20, 100), (260, 20), (340, 260), (100, 340)), 1):
            truth[y:y + 180, x:x + 70] = glyph
            truth[y + 20:y + 180, x + 100:x + 180] = glyph
        regions = segment_characters(np.where(truth, 255, 0).astype(np.uint8))
        self.assert_whole_glyphs(truth, regions)

    def test_narrow_tall_glyph_keeps_detached_top_radical(self):
        truth = np.zeros((800, 900), dtype=np.uint8)
        for glyph, (x, y) in enumerate(((40, 40), (40, 410), (450, 40)), 1):
            truth[y:y + 230, x:x + 230] = glyph
        truth[410:450, 480:630] = 4
        truth[480:670, 510:600] = 4
        regions = segment_characters(np.where(truth, 255, 0).astype(np.uint8))
        self.assert_whole_glyphs(truth, regions)

    def test_wide_short_glyph_does_not_swallow_next_character(self):
        truth = np.zeros((1100, 1400), dtype=np.uint8)
        glyph = 0
        for column in range(4):
            for row in range(3):
                glyph += 1
                x, y, w, h = 30 + column * 325, 40 + row * 340, 200, 200
                if column == 3 and row == 1:
                    y, w, h = 600, 320, 140
                elif column == 3 and row == 2:
                    y, w, h = 800, 320, 220
                truth[y:y + h, x:x + w] = glyph
        regions = segment_characters(np.where(truth, 255, 0).astype(np.uint8))
        self.assert_whole_glyphs(truth, regions)

    def test_dense_page_is_not_limited_to_144_character_groups(self):
        truth = np.zeros((1240, 640), dtype=np.uint16)
        glyph = 0
        for column in range(10):
            for row in range(20):
                glyph += 1
                x, y = 20 + column * 60, 20 + row * 60
                truth[y:y + 42, x:x + 35] = glyph
        regions = segment_characters(np.where(truth, 255, 0).astype(np.uint8))
        self.assertEqual(len(regions), 200)
        seen = set()
        coverage = np.zeros(truth.shape, dtype=np.uint8)
        for r in regions:
            crop = truth[r.y:r.y + r.height, r.x:r.x + r.width]
            ids = np.unique(crop[crop > 0])
            self.assertEqual(len(ids), 1)
            seen.add(int(ids[0]))
            coverage[r.y:r.y + r.height, r.x:r.x + r.width] += 1
        self.assertEqual(seen, set(range(1, 201)))
        self.assertTrue(np.all(coverage[truth > 0] == 1))

    def test_very_tall_page_splits_each_column_into_glyphs(self):
        """页面长度不能导致整列被裁成一张图。"""
        mask = np.zeros((9000, 3000), dtype=np.uint8)
        for column in range(4):
            for row in range(8):
                x = 180 + column * 700 + (row % 3) * 13
                y = 180 + row * 1050
                if row == 3:
                    # 模拟「一」这样独立的短横。
                    mask[y + 200:y + 250, x:x + 480] = 255
                    continue
                mask[y:y + 620, x:x + 480] = 255
                mask[y + 640:y + 760, x + 80:x + 400] = 255
        regions = segment_characters(mask)
        self.assertEqual(len(regions), 32)
        self.assertLess(max(region.height for region in regions), 1000)
        for i, region in enumerate(regions):
            column, row = 3 - i // 8, i % 8
            x = 180 + column * 700 + (row % 3) * 13
            y = 180 + row * 1050
            top, bottom = (y + 200, y + 250) if row == 3 else (y, y + 760)
            self.assertLessEqual(region.x, x)
            self.assertLessEqual(region.y, top)
            self.assertGreaterEqual(region.x + region.width, x + 480)
            self.assertGreaterEqual(region.y + region.height, bottom)

    def test_groups_detached_strokes_and_orders_vertical_columns(self):
        alpha = np.zeros((220, 180), dtype=np.uint8)
        # 传统竖排阅读顺序从右列开始。
        # 每个字的两段离散笔画必须落在同一裁切框内。
        alpha[10:60, 115:145] = 255
        alpha[66:92, 120:140] = 255
        alpha[10:60, 35:65] = 255
        alpha[66:92, 40:60] = 255
        regions = segment_characters(alpha, "vertical_rl")
        self.assertEqual(len(regions), 2)
        for region, x in zip(regions, (115, 35)):
            self.assertLessEqual(region.x, x)
            self.assertLessEqual(region.y, 10)
            self.assertGreaterEqual(region.x + region.width, x + 30)
            self.assertGreaterEqual(region.y + region.height, 92)

    def test_single_column_keeps_radicals_and_excludes_page_edge_debris(self):
        alpha = np.zeros((1000, 360), dtype=np.uint8)
        # 「一」的字高远小于常见字形，末字的独立左偏旁应与本字合并。
        alpha[180:220, 75:275] = 255
        alpha[430:600, 70:280] = 255
        alpha[730:820, 70:280] = 255
        alpha[830:920, 145:280] = 255
        alpha[850:920, 70:110] = 255
        alpha[350:450, 358:360] = 255
        before = alpha.copy()
        regions = segment_characters(alpha)
        self.assertEqual(len(regions), 3)
        self.assertTrue(all(region.x + region.width < 358 for region in regions))
        self.assertLessEqual(regions[-1].y, 730)
        self.assertGreaterEqual(regions[-1].y + regions[-1].height, 920)
        np.testing.assert_array_equal(alpha, before)

    def test_single_row_keeps_disconnected_left_and_right_radicals(self):
        alpha = np.zeros((360, 1000), dtype=np.uint8)
        for x in (80, 390, 700):
            alpha[80:280, x:x + 60] = 255
            alpha[80:280, x + 95:x + 220] = 255
        regions = segment_characters(alpha, "horizontal_lr")
        self.assertEqual(len(regions), 3)
        for region, x in zip(regions, (80, 390, 700)):
            self.assertLessEqual(region.x, x)
            self.assertGreaterEqual(region.x + region.width, x + 220)

    def test_single_column_uses_character_size_to_join_detached_top_stroke(self):
        alpha = np.zeros((1000, 340), dtype=np.uint8)
        for y in (60, 370, 680):
            alpha[y:y + 40, 70:270] = 255
            # 间距超过旧版按页长合并时的十二像素上限。
            alpha[y + 65:y + 220, 70:270] = 255
        regions = segment_characters(alpha)
        self.assertEqual(len(regions), 3)
        for region, y in zip(regions, (60, 370, 680)):
            self.assertLessEqual(region.y, y)
            self.assertGreaterEqual(region.y + region.height, y + 220)

    def test_near_page_edge_does_not_shrink_opposite_side_safety_margin(self):
        alpha = np.zeros((400, 620), dtype=np.uint8)
        for y in (40, 230):
            alpha[y:y + 120, 50:220] = 255
            alpha[y:y + 120, 390:615] = 255
        # 浅色左笔尖低于投影阈值，仍属于右侧字形。
        # 右侧页面余量较小时也要完整保留。
        alpha[85:89, 365:390] = 255
        regions = segment_characters(alpha)
        self.assertEqual(len(regions), 4)
        coverage = np.zeros_like(alpha, dtype=np.uint8)
        for r in regions:
            coverage[r.y:r.y + r.height, r.x:r.x + r.width] += 1
        self.assertFalse(np.any((alpha > 0) & (coverage != 1)))
        self.assertFalse(np.any(coverage > 1))

    def test_regular_page_grid_merges_disconnected_parts_into_one_character(self):
        alpha = np.zeros((330, 440), dtype=np.uint8)
        for row in range(3):
            for column in range(4):
                x = 20 + column * 105
                y = 20 + row * 105
                alpha[y:y + 38, x:x + 28] = 255
                alpha[y + 45:y + 76, x + 6:x + 22] = 255
        regions = segment_characters(alpha, "vertical_rl")
        self.assertEqual(len(regions), 12)
        self.assertLessEqual(regions[0].x, 335)
        self.assertLessEqual(regions[0].y, 20)
        self.assertLessEqual(regions[-1].x, 20)
        self.assertLessEqual(regions[-1].y, 230)
        # 网格候选应保守留白，使裁切范围大于主墨迹，同时与相邻框分离。
        self.assertTrue(all(region.width >= 28 and region.height >= 76 for region in regions))
        for index, first in enumerate(regions):
            for second in regions[index + 1:]:
                overlap_width = max(0, min(first.x + first.width, second.x + second.width)
                                    - max(first.x, second.x))
                overlap_height = max(0, min(first.y + first.height, second.y + second.height)
                                     - max(first.y, second.y))
                self.assertEqual(overlap_width * overlap_height, 0)

    def test_close_character_columns_are_not_merged_by_stroke_gap_join(self):
        """字形包含离散笔画时仍要保留列间空白。"""
        alpha = np.zeros((300, 460), dtype=np.uint8)
        # 四列的间距较小。
        # 每个字含两段竖向分开的笔画，应在各自的字框内合并。
        for row in range(3):
            for column in range(4):
                x = 20 + column * 110
                y = 20 + row * 90
                alpha[y:y + 42, x:x + 90] = 255
                alpha[y + 49:y + 78, x + 10:x + 80] = 255
        regions = segment_characters(alpha, "vertical_rl")
        self.assertEqual(len(regions), 12)
        for index, first in enumerate(regions):
            for second in regions[index + 1:]:
                overlap_width = max(0, min(first.x + first.width, second.x + second.width)
                                    - max(first.x, second.x))
                overlap_height = max(0, min(first.y + first.height, second.y + second.height)
                                     - max(first.y, second.y))
                self.assertEqual(overlap_width * overlap_height, 0)

    def test_crop_preserves_rgb_and_transparent_margin(self):
        image = Image.new("RGBA", (80, 60), (210, 160, 90, 0))
        image.putpixel((30, 25), (12, 34, 56, 255))
        crop = crop_character(image, CharacterRegion(30, 25, 1, 1), margin=4)
        self.assertEqual(crop.size, (9, 9))
        self.assertEqual(crop.getpixel((4, 4)), (12, 34, 56, 255))
        self.assertEqual(crop.getpixel((0, 0))[3], 0)
        crop.close()
        image.close()

    def test_polygon_boundary_masks_interleaved_neighbor_pixels(self):
        image = Image.new("RGBA", (120, 100), (20, 30, 40, 0))
        for y in range(20, 80):
            for x in range(20, 55):
                image.putpixel((x, y), (10, 20, 30, 255))
        for y in range(20, 80):
            for x in range(65, 100):
                image.putpixel((x, y), (200, 40, 50, 255))
        region = CharacterRegion(
            15, 15, 90, 70, boundary_mode="polygon",
            polygon=[(15, 15), (58, 15), (58, 85), (15, 85)],
        )
        with crop_character(image, region, 0) as crop:
            self.assertEqual(crop.getpixel((25, 40))[3], 255)
            self.assertEqual(crop.getpixel((75, 40))[3], 0)
        image.close()

    def test_automatic_polygon_adds_clearance_at_the_edge_of_the_original_box(self):
        labels = np.zeros((104, 122), dtype=np.int32)
        labels[17:87, 20:52] = 1
        labels[48:56, 52:90] = 1
        labels[24:34, 66:105] = 2
        labels[63:72, 71:105] = 2
        labels[27:31, 64:66] = 2
        labels[28:30, 62:64] = 2
        labels[58, 45] = 3
        owners = np.array([-1, 0, 1, -1])
        for implementation in (segmentation, taishan_segmentation):
            with self.subTest(implementation=implementation.__name__):
                region = implementation.CharacterRegion(14, 12, 76, 80)
                implementation._separate_region(region, labels, owners, 0)
                self.assertEqual(region.boundary_mode, "polygon")
                with implementation._polygon_mask((122, 104), [region.polygon], (0, 0)) as mask:
                    included = np.asarray(mask) > 0
                    np.testing.assert_array_equal(included & (labels > 0), (labels == 1) | (labels == 3))
                    self.assertTrue(included[50, 90:94].all())
                    self.assertTrue(included[44:48, 73].all())
                    self.assertFalse(included[28, 58:62].any())

    def test_polygon_excludes_multiple_edge_intrusions_with_transparent_padding(self):
        # 两个相邻笔尖在不同高度穿入同一条边，本字另有一笔在两处之间伸到边缘。
        rgba = np.zeros((104, 122, 4), dtype=np.uint8)
        rgba[17:87, 20:52] = (17, 25, 38, 180)
        rgba[48:56, 52:90] = (17, 25, 38, 180)
        rgba[24:34, 66:105] = (140, 70, 60, 255)
        rgba[63:72, 71:105] = (140, 70, 60, 255)
        box = rgba[12:92, 14:90]
        points = _fit_separating_polygon(box[:, :, 3] == 180, box[:, :, 3] == 255)
        self.assertIsNotNone(points)
        self.assertGreater(len(points), 6)
        region = CharacterRegion(14, 12, 76, 80, boundary_mode="polygon",
                                 polygon=[(x + 14, y + 12) for x, y in points])
        with Image.fromarray(rgba) as image, crop_character(image, region, 20) as crop:
            with trim_character_transparency(crop, 30) as padded:
                for result in (crop, padded):
                    pixels = np.asarray(result)
                    np.testing.assert_array_equal(pixels[pixels[:, :, 3] > 0],
                                                  rgba[rgba[:, :, 3] == 180])

    def test_export_names_regions_directly_in_selected_directory(self):
        image = Image.new("RGBA", (40, 30), (0, 0, 0, 0))
        image.putpixel((10, 10), (20, 30, 40, 255))
        regions = [CharacterRegion(10, 10, 1, 1, "住"), CharacterRegion(20, 10, 1, 1)]
        with TemporaryDirectory() as directory:
            paths = export_character_regions(image, regions, Path(directory), "字帖001",
                                             "png", margin=1, dpi=(300, 300))
            self.assertEqual([path.name for path in paths], ["住-字帖001-001.png", "未识别-字帖001-002.png"])
            self.assertEqual(sorted(path.name for path in Path(directory).iterdir()),
                             ["住-字帖001-001.png", "未识别-字帖001-002.png"])
            with Image.open(paths[0]) as saved:
                self.assertEqual(saved.getpixel((1, 1)), (20, 30, 40, 255))
        image.close()

    def test_export_trims_outer_alpha_and_keeps_ten_percent_transparent_margin(self):
        image = Image.new("RGBA", (40, 30), (12, 34, 56, 0))
        for y in range(10, 20):
            for x in range(12, 18):
                image.putpixel((x, y), (90, 80, 70, 255))
        image.putpixel((14, 15), (90, 80, 70, 0))
        trimmed = trim_character_transparency(image, 10)
        self.assertEqual(trimmed.size, (8, 12))
        self.assertEqual(trimmed.getpixel((0, 0))[3], 0)
        self.assertEqual(trimmed.getpixel((1, 1)), (90, 80, 70, 255))
        self.assertEqual(trimmed.getpixel((6, 10)), (90, 80, 70, 255))
        self.assertEqual(trimmed.getpixel((3, 6))[3], 0)
        trimmed.close()
        image.close()


if __name__ == "__main__":
    unittest.main()
