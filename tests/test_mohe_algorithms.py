from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image, ImageDraw

from app.character_project import (fingerprint, load_record, segment_page_regions, sync_exports,
                                   thumbnail_path, write_thumbnails)
from app.library_project import algorithm_parameters, bound_algorithm, published_binding
from app.mohe_segmentation import (CharacterRegion, _cell_region, _column_seam, _refine_column_seam, _row_seam,
                                   crop_character, segment_characters)


class MoheAlgorithmsTests(unittest.TestCase):
    def test_cleanup_preserves_colored_stroke_pixels_and_300_dpi(self):
        name = "cleanup-mohe-v1"
        params = algorithm_parameters("cleanup", name)
        binding = published_binding("cleanup", name, "测试", params)
        self.assertEqual(binding["display_name"], "抠图算法-摩诃般若")
        implementation = bound_algorithm("cleanup", binding)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "白底原图.tif"
            with Image.new("RGB", (14, 16), "white") as image:
                image.paste((51, 44, 33), (3, 4, 8, 12))
                image.putpixel((5, 7), (239, 235, 240))
                image.putpixel((0, 0), (253, 253, 253))
                image.save(source, dpi=(300, 300))
            output = root / "处理图"
            metadata = implementation.process_image(source, output, "book", "conservative", True,
                                                     params=params, output_format="png", generate_preview=False)
            with Image.open(output / metadata["enhanced"]) as image:
                self.assertEqual(image.size, (14, 16))
                self.assertEqual(image.getpixel((0, 0))[3], 0)
                self.assertEqual(image.getpixel((3, 4)), (51, 44, 33, 255))
                self.assertEqual(image.getpixel((5, 7)), (239, 235, 240, 255))
            self.assertEqual((metadata["dpi_x"], metadata["dpi_y"]), (300, 300))

    def test_dense_page_keeps_fragments_together_without_merging_neighbors(self):
        name = "characters-mohe-v1"
        params = algorithm_parameters("characters", name)
        binding = published_binding("characters", name, "测试", params)
        self.assertEqual(binding["display_name"], "分字算法-摩诃般若")
        implementation = bound_algorithm("characters", binding)
        with Image.new("L", (300, 480)) as alpha:
            painter = ImageDraw.Draw(alpha)
            for column in range(6):
                for row in range(8):
                    if (column, row) == (2, 3):
                        continue
                    x, y = 20 + 42 * column, 18 + 35 * row
                    painter.rectangle((x + 4, y + 1, x + 27, y + 5), fill=255)
                    painter.rectangle((x + 8, y + 9, x + 23, y + 31), fill=255)
            with Image.new("RGBA", alpha.size) as image:
                image.putalpha(alpha)
                regions = segment_page_regions(image, "vertical_rl", implementation, params)
            self.assertEqual(len(regions), 47)
            self.assertTrue(all(31 <= region.height <= 36 for region in regions))
            self.assertGreater(regions[0].x, regions[-1].x)
            horizontal = implementation.segment_characters(np.array(alpha).T, "horizontal_lr")
            self.assertEqual(len(horizontal), 47)
            self.assertLess(horizontal[0].y, horizontal[-1].y)

    def test_cut_can_bend_around_a_protruding_stroke(self):
        ink = np.zeros((96, 60), dtype=bool)
        ink[8:32, 22:34] = True
        ink[48:72, 27:39] = True
        seam = _column_seam(ink, 30, 7)
        self.assertGreaterEqual(seam[19], 34)
        self.assertLessEqual(seam[61], 27)

    def test_column_cut_moves_off_a_brush_tip_at_source_resolution(self):
        mask = np.zeros((36, 42), dtype=np.uint8)
        mask[10:18, 19] = 255
        mask[17, 19:31] = 255
        seam = _refine_column_seam(mask, np.full(36, 20), 5)
        rows = np.arange(len(seam))
        self.assertTrue(np.all(mask[rows, seam - 1] == 0))
        self.assertTrue(np.all(mask[rows, seam] == 0))
        self.assertLessEqual(np.max(np.abs(seam - 20)), 5)

    def test_interlocking_tips_both_survive_the_actual_crop(self):
        owners = np.zeros((48, 62), dtype=np.uint8)
        owners[8:40, 8:19] = 1
        owners[8:40, 31:43] = 2
        for row in range(17, 26):
            owners[row, 36 - 2 * (row - 17):32] = 2
        for row in range(26, 34):
            owners[row, 18:min(28, 19 + 2 * (row - 26))] = 1
        mask = np.where(owners, 255, 0).astype(np.uint8)
        seam = _refine_column_seam(mask, np.full(len(mask), 25), 8)
        edges = (np.zeros_like(seam), seam, np.full_like(seam, mask.shape[1]))
        with Image.fromarray(np.dstack((owners, owners, owners, mask))) as image:
            for label, (left, right) in enumerate(zip(edges, edges[1:]), 1):
                region = _cell_region(mask, 0, len(mask), left, right, 7)
                with crop_character(image, region, 0) as crop:
                    pixels = np.asarray(crop)
                    included = pixels[:, :, 0][pixels[:, :, 3] != 0]
                    self.assertTrue(np.all(included == label))
                    self.assertEqual(len(included), np.count_nonzero(owners == label))

    def test_staggered_columns_keep_each_glyphs_top_stroke_and_body_together(self):
        owners = np.zeros((760, 470), dtype=np.uint8)
        expected = []
        for column, offset in enumerate((0, 25, 14, -12, 28, 8, -18, 19)):
            for row in range(11):
                y = 38 + offset + row * (49 + column % 3) + (row * 7 + column * 3) % 12
                x = 28 + column * 52 + (row * 3 + column) % 9 - 4
                owner = 1 + column * 11 + row
                owners[y:y + 5, x:x + 30] = owner
                owners[y + 11:y + 39, x + 6:x + 25] = owner
                expected.append(owner)
        alpha = np.where(owners, 255, 0).astype(np.uint8)
        regions = segment_characters(alpha)
        actual = []
        with Image.fromarray(np.dstack((owners, owners, owners, alpha))) as image:
            for region in regions:
                with crop_character(image, region, 0) as crop:
                    pixels = np.asarray(crop)
                    labels = pixels[:, :, 0][pixels[:, :, 3] > 0]
                    self.assertEqual(len(np.unique(labels)), 1)
                    self.assertEqual(len(labels), 5 * 30 + 28 * 19)
                    actual.append(int(labels[0]))
        self.assertEqual(sorted(actual), expected)

    def test_row_seam_separates_interlocking_upper_and_lower_strokes(self):
        mask = np.zeros((90, 78), dtype=np.uint8)
        mask[13:50, 7:28] = 255
        mask[13:34, 40:62] = 255
        mask[40:77, 50:71] = 255
        left = np.zeros(90, dtype=np.int32)
        right = np.full(90, 78, dtype=np.int32)
        seam = _row_seam(mask, 45, 0, 78, 12, left, right)
        self.assertTrue(np.all(seam[7:28] >= 50))
        self.assertTrue(np.all(seam[50:71] <= 40))
        bottom = int(seam.max())
        region = _cell_region(mask, 0, bottom, left[:bottom], right[:bottom], 6,
                              top_edge=0, bottom_edge=seam)
        self.assertEqual(region.boundary_mode, "polygon")
        with Image.fromarray(np.dstack((mask, mask, mask, mask))) as image, crop_character(image, region, 4) as crop:
            self.assertEqual(np.count_nonzero(np.asarray(crop)[:, :, 3]), 37 * 21 + 21 * 22)

    def test_existing_mohe_library_binding_uses_corrected_segmentation(self):
        for digest in (
            "a9e82a2496c2970fb2e2b95b9fb35a0f37a81d923cc5c2a58e3769c4ad362c31",
            "9f66aa26b9494d16c321b258b5dfae38cf7884d4e8cc68771bb4f592464e4156",
        ):
            with self.subTest(digest=digest):
                binding = {"algorithm": "characters-mohe-v1", "implementation_sha256": digest}
                self.assertIs(bound_algorithm("characters", binding).segment_characters, segment_characters)

    def test_existing_mohe_page_can_generate_thumbnail_and_export_glyph(self):
        binding = {"algorithm": "characters-mohe-v1",
                   "implementation_sha256": "c894c0d10a97a31e2ced8e7dd84c73371493960e5f98c1f7d4b71176c9009601",
                   "params": {"margin_percent": 10}}
        with TemporaryDirectory() as directory, Image.new("RGBA", (48, 40)) as image:
            root = Path(directory) / "3-单字"
            source = Path(directory) / "样图.png"
            ink = (35, 46, 57, 255)
            image.paste(ink, (10, 10, 30, 30))
            image.paste((0, 0, 0, 255), (32, 10, 35, 30))
            image.save(source, dpi=(300, 300))
            region = CharacterRegion(8, 8, 23, 24, label="桓", status="已确认")
            record = {"version": 1, "source": str(source), "fingerprint": fingerprint(source),
                      "dpi": [300, 300], "algorithm_binding": binding, "regions": [asdict(region)]}

            write_thumbnails(image, record, root)
            [output] = sync_exports(image, record, root, {})
            self.assertEqual(output.name, "桓-样图-001.png")
            self.assertEqual(load_record(root, source)["regions"][0]["label"], "桓")
            for path in (thumbnail_path(root, source, region.uid), output):
                with Image.open(path) as glyph:
                    self.assertEqual(glyph.size, (24, 24))
                    with glyph.getchannel("A") as alpha:
                        self.assertEqual(alpha.getbbox(), (2, 2, 22, 22))
                    pixels = np.asarray(glyph)
                    self.assertTrue(np.all(pixels[pixels[..., 3] != 0] == ink))

    def test_margin_is_transparent_even_when_neighbor_is_close(self):
        with Image.new("RGBA", (32, 24)) as image:
            image.paste((7, 8, 9, 255), (8, 7, 16, 18))
            image.paste((11, 12, 13, 255), (17, 7, 20, 18))
            with crop_character(image, CharacterRegion(8, 7, 8, 11), 4) as crop:
                self.assertEqual(crop.size, (16, 19))
                self.assertEqual(crop.getpixel((4, 4)), (7, 8, 9, 255))
                self.assertEqual(crop.getpixel((13, 5))[3], 0)

    def test_polygon_cut_removes_foreign_stroke_and_keeps_own_pixels(self):
        mask = np.zeros((48, 52), dtype=np.uint8)
        mask[5:42, 7:24] = 255
        mask[18:29, 24:30] = 255
        left_edge = np.full(48, 5, dtype=np.int32)
        right_edge = np.full(48, 50, dtype=np.int32)
        right_edge[18:29] = 24
        region = _cell_region(mask, 0, 48, left_edge, right_edge, 3)
        self.assertEqual(region.boundary_mode, "polygon")
        with Image.new("RGBA", (52, 48)) as image:
            rgba = Image.new("RGBA", image.size, (15, 20, 25, 0))
            rgba.paste((15, 20, 25, 255), (0, 0, 52, 48), Image.fromarray(mask))
            with crop_character(rgba, region, 8) as crop:
                expanded = region.expanded(8, rgba.width, rgba.height)
                self.assertEqual(crop.getpixel((25 - expanded.x, 20 - expanded.y))[3], 0)
                self.assertEqual(crop.getpixel((22 - expanded.x, 20 - expanded.y)), (15, 20, 25, 255))

    def test_spacing_uses_available_whitespace_and_never_loses_the_stroke_tip(self):
        mask = np.zeros((72, 84), dtype=np.uint8)
        mask[18:53, 19:39] = 255
        mask[17:21, 38:42] = 255
        mask[17:21, 43:48] = 255
        left_edge = np.full(72, 5, dtype=np.int32)
        right_edge = np.full(72, 60, dtype=np.int32)
        right_edge[17:21] = 42
        region = _cell_region(mask, 0, 72, left_edge, right_edge, 9, separation_clearance=6)
        self.assertIsNotNone(region)
        self.assertGreaterEqual(region.y, 7)
        self.assertLessEqual(region.y + region.height, 62)
        self.assertEqual(region.boundary_mode, "polygon")
        with Image.fromarray(np.dstack((mask, mask, mask, mask))) as image, crop_character(image, region, 0) as crop:
            alpha = np.asarray(crop.getchannel("A"))
            self.assertEqual(np.count_nonzero(alpha), 35 * 20 + 4 * 4 - 3)
            self.assertTrue(np.all(alpha[17-region.y:21-region.y, 38-region.x:42-region.x] == 255))
            self.assertEqual(alpha[19-region.y, 42-region.x], 0)
