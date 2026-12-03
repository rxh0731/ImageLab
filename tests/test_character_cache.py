from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from app.character_cache import CLEANUP_CACHE, CharacterCleanupCache, CleanupDecision
from app import segmentation
from app.character_project import fingerprint, sync_exports, write_thumbnails
from app.segmentation import CharacterRegion, effective_character_image, trim_character_transparency


class CharacterCacheTests(unittest.TestCase):
    def setUp(self):
        CLEANUP_CACHE.clear()
        self.addCleanup(CLEANUP_CACHE.clear)
        self.image = Image.new("RGBA", (240, 220), (180, 150, 120, 0))
        self.image.paste((25, 45, 65, 255), (70, 65, 180, 170))
        self.image.putpixel((69, 100), (90, 100, 110, 96))
        self.image.putpixel((8, 8), (0, 0, 0, 255))
        self.image.info["icc_profile"] = b"profile for metadata preservation check"
        self.addCleanup(self.image.close)

    def test_cached_cleanup_is_pixel_exact_and_never_shares_mutable_images(self):
        before = np.array(self.image)
        with patch.object(segmentation, "_analyze_character_image", wraps=segmentation._analyze_character_image) as analyze:
            first, flag = effective_character_image(self.image)
            cached, cached_flag = effective_character_image(self.image)
            try:
                self.assertEqual(analyze.call_count, 1)
                np.testing.assert_array_equal(np.array(first), np.array(cached))
                self.assertEqual(first.info, cached.info)
                self.assertEqual(flag, cached_flag)
                cached.putpixel((80, 80), (0, 0, 0, 0))
                self.assertEqual(first.getpixel((80, 80)), (25, 45, 65, 255))
                cached.close()
                cached, _ = effective_character_image(self.image)
                self.assertEqual(cached.getpixel((80, 80)), (25, 45, 65, 255))
            finally:
                first.close()
                cached.close()
        np.testing.assert_array_equal(np.array(self.image), before)

    def test_pixel_edits_and_algorithm_versions_invalidate_cached_decisions(self):
        with patch.object(segmentation, "_analyze_character_image", wraps=segmentation._analyze_character_image) as analyze:
            effective_character_image(self.image)[0].close()
            self.image.putpixel((90, 90), (240, 230, 220, 64))
            effective_character_image(self.image)[0].close()
            with patch.object(segmentation, "CHARACTER_CROP_VERSION", segmentation.CHARACTER_CROP_VERSION + 1):
                effective_character_image(self.image)[0].close()
            self.assertEqual(analyze.call_count, 3)

    def test_margin_changes_reuse_cleanup_and_match_uncached_output(self):
        with patch.object(segmentation, "_analyze_character_image", wraps=segmentation._analyze_character_image) as analyze:
            first = trim_character_transparency(self.image, 10)
            second = trim_character_transparency(self.image, 20)
            self.assertEqual(analyze.call_count, 1)
        CLEANUP_CACHE.clear()
        reference = trim_character_transparency(self.image, 20)
        try:
            np.testing.assert_array_equal(np.array(second), np.array(reference))
            self.assertGreater(second.width, first.width)
        finally:
            first.close(); second.close(); reference.close()

    def test_analysis_thumbnails_and_export_share_one_cleanup_per_glyph(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "字帖.png"
            self.image.info.clear()
            self.image.save(source, dpi=(300, 300))
            region = CharacterRegion(0, 0, *self.image.size, "字", "已确认")
            record = {"source": str(source.resolve()), "fingerprint": fingerprint(source),
                      "version": 1, "dpi": [300, 300], "regions": [asdict(region)], "exports": {}}
            with patch.object(segmentation, "_analyze_character_image", wraps=segmentation._analyze_character_image) as analyze:
                effective_character_image(self.image)[0].close()
                write_thumbnails(self.image, record, root / "out")
                sync_exports(self.image, record, root / "out", {})
                self.assertEqual(analyze.call_count, 1)

    def test_parallel_readers_return_independent_exact_results(self):
        reference, _ = effective_character_image(self.image)
        expected = reference.tobytes()
        reference.close()
        def read(_):
            result, flag = effective_character_image(self.image)
            try:
                return result.tobytes(), flag
            finally:
                result.close()
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(read, range(12)))
        self.assertTrue(all(raw == expected for raw, _ in results))

    def test_lru_enforces_memory_budget_and_entry_limit(self):
        cache = CharacterCleanupCache(max_bytes=600, max_entries=2)
        entry = CleanupDecision(b"alpha", True)
        cache.put("first", entry); cache.put("second", entry)
        self.assertEqual(cache.get("first"), entry)
        cache.put("third", entry)
        self.assertIsNone(cache.get("second"))
        self.assertLessEqual(cache.info()["bytes"], 600)
        cache.put("oversized", CleanupDecision(bytes(1000), False))
        self.assertIsNone(cache.get("oversized"))
        self.assertLessEqual(cache.info()["entries"], 2)


if __name__ == "__main__":
    unittest.main()
