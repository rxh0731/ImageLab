"""验证微小散点分级清理与独立笔点、细笔锋保护。"""
from hashlib import sha256
from pathlib import Path
import unittest

import cv2
import numpy as np

from app import xiefuping_cleanup, xiefuping_edge_cleanup, xiefuping_speck_cleanup
from app.library_project import algorithm_parameters, published_binding, running_binding


class SpeckCleanupTests(unittest.TestCase):
    def test_remote_micro_specks_removed_and_nearby_details_preserved(self):
        for scale in (.5, 1., 2.):
            with self.subTest(scale=scale):
                mask = np.zeros((700, 700), dtype=np.uint8)
                mask[200:400, 200:400] = 180
                mask[265:267, 210:450] = 96
                mask[220:222, 420:422] = 80
                mask[240:242, 460:462] = 80
                mask[300:302, 465:467] = 120
                mask[470:478, 300:308] = 96
                expected = mask.copy()
                expected[240:242, 460:462] = 0
                expected[300:302, 465:467] = 0
                size = (round(700 * scale),) * 2
                mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
                expected = cv2.resize(expected, size, interpolation=cv2.INTER_NEAREST)
                xiefuping_speck_cleanup.remove_distant_specks(mask, (600 * scale,) * 2)
                np.testing.assert_array_equal(mask, expected)

    def test_actual_pixel_distance_instead_of_rectangular_neighborhood(self):
        mask = np.zeros((400, 400), dtype=np.uint8)
        mask[200:350, 200:350] = 255
        mask[180, 180] = 96
        mask[180, 260] = 96
        expected = mask.copy()
        expected[180, 180] = 0
        xiefuping_speck_cleanup.remove_distant_specks(mask, (600, 600))
        np.testing.assert_array_equal(mask, expected)

    def test_micro_clusters_cannot_protect_each_other(self):
        mask = np.zeros((700, 700), dtype=np.uint8)
        mask[200:400, 200:400] = 255
        for y in range(220, 400, 10):
            mask[y:y + 2, 450:452] = 96
        expected = mask.copy()
        expected[:, 450:] = 0
        xiefuping_speck_cleanup.remove_distant_specks(mask, (600, 600))
        np.testing.assert_array_equal(mask, expected)

    def test_ordinary_specks_keep_the_existing_clearance(self):
        mask = np.zeros((700, 700), dtype=np.uint8)
        mask[200:400, 200:400] = 255
        mask[420:430, 300:310] = 96
        mask[550:560, 300:310] = 96
        expected = mask.copy()
        expected[550:560, 300:310] = 0
        xiefuping_speck_cleanup.remove_distant_specks(mask, (600, 600))
        np.testing.assert_array_equal(mask, expected)

    def test_pages_without_reliable_strokes_are_preserved(self):
        for shape in ((0, 0), (1, 1), (100, 100)):
            with self.subTest(shape=shape):
                mask = np.zeros(shape, dtype=np.uint8)
                mask[:2, :2] = 96
                expected = mask.copy()
                xiefuping_speck_cleanup.clean_mask(mask, (600, 600))
                np.testing.assert_array_equal(mask, expected)

    def test_existing_algorithms_stay_frozen_and_new_binding_can_run(self):
        for module, digest in (
            (xiefuping_cleanup, "c971278927c0dc86a2254ad982cb2117da8f59709fe8f40aad9aa6526e50720d"),
            (xiefuping_edge_cleanup, "47a6e19dc3449eb41b6d200c2a328547dd04926f11db51c51113bbe60bf1cfe9"),
        ):
            with self.subTest(module=module.__name__):
                self.assertEqual(sha256(Path(module.__file__).read_bytes()).hexdigest(), digest)
        identity = "cleanup-shiefuping-v4"
        binding = published_binding("cleanup", identity, "测试", algorithm_parameters("cleanup", identity))
        self.assertEqual(running_binding("cleanup", binding), binding)


if __name__ == "__main__":
    unittest.main()
