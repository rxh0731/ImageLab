"""验证边缘杂线清理与贴边笔画保护。"""
from hashlib import sha256
from pathlib import Path
import unittest

import cv2
import numpy as np

from app import xiefuping_cleanup, xiefuping_edge_cleanup
from app.library_project import algorithm_parameters, published_binding, running_binding


class EdgeCleanupTests(unittest.TestCase):
    def sample(self):
        mask = np.zeros((1600, 800), dtype=np.uint8)
        mask[400:600, 200:600] = 255
        mask[950:1250, 250:400] = 255
        mask[120:410, 793:798] = 255
        mask[420:430, 794:798] = 96
        mask[700:1010, 796:800] = 255
        mask[1020:1030, 798:800] = 96
        mask[1150:1450, 797:800] = 255
        return mask

    def test_fragmented_lines_on_all_edges_and_resolutions(self):
        for turns in range(4):
            for scale in (.5, 1., 2.):
                with self.subTest(turns=turns, scale=scale):
                    mask = np.rot90(self.sample(), turns).copy()
                    expected = self.sample()
                    expected[:, 790:] = 0
                    expected = np.rot90(expected, turns).copy()
                    size = tuple(round(value * scale) for value in mask.shape[::-1])
                    mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
                    expected = cv2.resize(expected, size, interpolation=cv2.INTER_NEAREST)
                    xiefuping_edge_cleanup.remove_edge_lines(mask, (600 * scale,) * 2)
                    np.testing.assert_array_equal(mask, expected)

    def test_inward_connected_and_nearby_strokes_are_preserved(self):
        for connected in (True, False):
            with self.subTest(connected=connected):
                mask = self.sample()
                mask[200:300, 745:775] = 255
                if connected:
                    mask[250:255, 770:798] = 96
                expected = mask.copy()
                expected[650:, 790:] = 0
                xiefuping_edge_cleanup.remove_edge_lines(mask, (600, 600))
                np.testing.assert_array_equal(mask, expected)

    def test_isolated_stroke_interior_line_and_corner_pixels_are_preserved(self):
        mask = np.zeros((1600, 800), dtype=np.uint8)
        mask[300:600, 794:799] = 255
        mask[150:1500, 500:504] = 255
        mask[0:20, 0:20] = 96
        expected = mask.copy()
        xiefuping_edge_cleanup.remove_edge_lines(mask, (600, 600))
        np.testing.assert_array_equal(mask, expected)

    def test_tiny_remote_specks_do_not_protect_edge_lines(self):
        mask = self.sample()
        mask[200, 780] = 96
        expected = mask.copy()
        expected[:, 790:] = 0
        xiefuping_edge_cleanup.remove_edge_lines(mask, (600, 600))
        np.testing.assert_array_equal(mask, expected)

    def test_continuous_long_edge_line_is_removed(self):
        mask = np.zeros((1600, 800), dtype=np.uint8)
        mask[40:1560, 796:800] = 96
        mask[400:1200, 300:400] = 255
        expected = mask.copy()
        expected[:, 790:] = 0
        xiefuping_edge_cleanup.remove_edge_lines(mask, (600, 600))
        np.testing.assert_array_equal(mask, expected)

    def test_long_horizontal_stroke_near_top_remains_unchanged(self):
        mask = np.zeros((800, 1600), dtype=np.uint8)
        mask[4:10, 150:1450] = 96
        expected = mask.copy()
        xiefuping_edge_cleanup.remove_edge_lines(mask, (600, 600))
        np.testing.assert_array_equal(mask, expected)

    def test_empty_and_tiny_pages_are_unchanged(self):
        for shape in ((0, 0), (1, 1), (10, 1000), (1000, 10), (600, 800)):
            with self.subTest(shape=shape):
                mask = np.zeros(shape, dtype=np.uint8)
                xiefuping_edge_cleanup.remove_edge_lines(mask, (600, 600))
                self.assertFalse(mask.any())

    def test_existing_algorithm_stays_frozen_and_new_binding_can_run(self):
        self.assertEqual(sha256(Path(xiefuping_cleanup.__file__).read_bytes()).hexdigest(),
                         "c971278927c0dc86a2254ad982cb2117da8f59709fe8f40aad9aa6526e50720d")
        identity = "cleanup-shiefuping-v3"
        binding = published_binding("cleanup", identity, "测试", algorithm_parameters("cleanup", identity))
        self.assertEqual(running_binding("cleanup", binding), binding)


if __name__ == "__main__":
    unittest.main()
