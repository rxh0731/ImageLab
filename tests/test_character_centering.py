"""验证远处杂点清理不会演变为普通笔画去杂。"""
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from app.character_project import (fingerprint, needs_export_pixels, sync_exports,
                                   write_thumbnails)
from app.segmentation import (CHARACTER_CROP_VERSION, CharacterRegion,
                              effective_character_image, trim_character_transparency)


class CharacterCenteringTests(unittest.TestCase):
    def glyph(self, arrangement):
        image = Image.new("RGBA", (600, 600), (81, 92, 103, 0))
        draw = ImageDraw.Draw(image)
        color = (24, 36, 48, 255)
        if arrangement == "left_right":
            draw.rectangle((140, 150, 190, 430), fill=color)
            draw.rectangle((300, 140, 410, 440), fill=color)
        elif arrangement == "top_bottom":
            draw.rectangle((140, 130, 410, 170), fill=color)
            draw.rectangle((180, 260, 390, 440), fill=color)
        elif arrangement == "enclosure":
            draw.rectangle((140, 140, 440, 440), outline=color, width=30)
            draw.rectangle((240, 220, 340, 350), fill=color)
        elif arrangement == "fragments":
            for x in (140, 250, 360):
                for y in (140, 270, 400):
                    draw.rectangle((x, y, x + 45, y + 75), fill=color)
        elif arrangement == "slender":
            draw.rectangle((100, 270, 490, 330), fill=color)
        return image

    def test_different_structures_and_resolutions_keep_all_glyph_pixels(self):
        for structure in ("left_right", "top_bottom", "enclosure", "fragments", "slender"):
            for scale in (1, 2):
                with self.subTest(structure=structure, scale=scale):
                    image = self.glyph(structure)
                    ink = np.array(image)[:, :, 3] > 0
                    # 保留真正独立的点和浅色离散笔画，以及所有原有偏旁和笔画碎片。
                    image.paste((30, 40, 50, 255), (230, 85, 250, 105))
                    image.paste((232, 226, 220, 255), (240, 38, 248, 50))
                    ink |= np.array(image)[:, :, 3] > 0
                    image.paste((0, 0, 0, 255), (5, 5, 7, 7))
                    if scale != 1:
                        image = image.resize((600 * scale, 600 * scale), Image.Resampling.NEAREST)
                        ink = np.repeat(np.repeat(ink, scale, axis=0), scale, axis=1)
                    before = np.array(image)
                    result, _ = effective_character_image(image)
                    try:
                        after = np.array(result)
                        np.testing.assert_array_equal(after[ink], before[ink])
                        self.assertFalse(np.any(after[5*scale:7*scale, 5*scale:7*scale, 3]))
                        # 调用者的输入应保持原样，包括透明区域的 RGB 和原有远处杂点。
                        np.testing.assert_array_equal(np.array(image), before)
                        np.testing.assert_array_equal(after[:, :, :3], before[:, :, :3])
                    finally:
                        result.close()
                        image.close()

    def test_close_dark_dust_and_close_pale_patch_are_unconditionally_preserved(self):
        image = self.glyph("enclosure")
        image.paste((0, 0, 0, 255), (444, 250, 446, 252))
        image.paste((253, 253, 253, 96), (445, 260, 459, 272))
        image.putpixel((441, 300), (30, 40, 50, 1))
        image.paste((0, 0, 0, 255), (5, 5, 7, 7))
        before = np.array(image)
        result, _ = effective_character_image(image)
        try:
            after = np.array(result)
            np.testing.assert_array_equal(after[249:310, 440:460], before[249:310, 440:460])
            self.assertFalse(np.any(after[5:7, 5:7, 3]))
        finally:
            result.close()
            image.close()

    def test_remote_meaningful_dark_and_pale_dots_are_retained_for_review(self):
        for color in ((0, 0, 0, 255), (234, 230, 226, 255)):
            with self.subTest(color=color):
                image = self.glyph("left_right")
                image.paste(color, (15, 15, 23, 23))
                result, uncertain = effective_character_image(image)
                try:
                    self.assertTrue(uncertain)
                    np.testing.assert_array_equal(np.array(result)[15:23, 15:23], np.array(image)[15:23, 15:23])
                finally:
                    result.close()
                    image.close()

    def test_internal_island_and_real_counters_are_never_erased_or_filled(self):
        image = self.glyph("enclosure")
        image.putpixel((200, 280), (0, 0, 0, 255))
        result, _ = effective_character_image(image)
        try:
            self.assertEqual(result.getpixel((200, 280)), (0, 0, 0, 255))
            self.assertEqual(result.getpixel((200, 281))[3], 0)
        finally:
            result.close()
            image.close()

    def test_long_thin_detached_stroke_is_not_classified_as_dot_dust(self):
        image = self.glyph("left_right")
        image.paste((25, 35, 45, 255), (200, 20, 280, 22))
        result, _ = effective_character_image(image)
        try:
            np.testing.assert_array_equal(np.array(result)[20:22, 200:280], np.array(image)[20:22, 200:280])
        finally:
            result.close()
            image.close()

    def test_remote_dust_is_excluded_before_symmetric_padding(self):
        image = self.glyph("left_right")
        reference = trim_character_transparency(image, 10)
        image.paste((0, 0, 0, 255), (5, 5, 7, 7))
        result = trim_character_transparency(image, 10)
        try:
            self.assertEqual(result.size, reference.size)
            # 去除杂点后全透明像素的 RGB 允许变化。
            # 所有可见像素的 RGBA 和裁切边界保持一致。
            a, b = np.array(result), np.array(reference)
            np.testing.assert_array_equal(a[:, :, 3], b[:, :, 3])
            np.testing.assert_array_equal(a[a[:, :, 3] > 0], b[b[:, :, 3] > 0])
            left, top, right, bottom = result.getchannel("A").getbbox()
            self.assertEqual(left, result.width - right)
            self.assertEqual(top, result.height - bottom)
        finally:
            image.close()
            reference.close()
            result.close()

    def test_old_crop_version_invalidates_export_and_thumbnail_cache(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = self.glyph("left_right")
            source = root / "字帖.png"
            image.save(source, dpi=(300, 300))
            region = CharacterRegion(0, 0, 600, 600, "測", "已确认")
            record = {"version": 1, "source": str(source.resolve()), "fingerprint": fingerprint(source),
                      "size": [600, 600], "dpi": [300, 300], "regions": [asdict(region)], "exports": {}}
            try:
                with patch("app.character_project.CHARACTER_CROP_VERSION", CHARACTER_CROP_VERSION - 1):
                    sync_exports(image, record, root / "out", {})
                    write_thumbnails(image, record, root / "out")
                self.assertNotEqual(record["thumbnail_version"], CHARACTER_CROP_VERSION)
                self.assertTrue(needs_export_pixels(record, root / "out", {}))
                sync_exports(image, record, root / "out", {})
                write_thumbnails(image, record, root / "out")
                self.assertEqual(record["thumbnail_version"], CHARACTER_CROP_VERSION)
                self.assertFalse(needs_export_pixels(record, root / "out", {}))
            finally:
                image.close()


if __name__ == "__main__":
    unittest.main()
