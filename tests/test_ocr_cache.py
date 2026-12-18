from collections import OrderedDict
from threading import Lock
import unittest
from unittest.mock import Mock
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from app.ocr import CharacterRecognizer
from app.ocr_cache import OCRDiskCache


class OCRPredictionCacheTests(unittest.TestCase):
    def setUp(self):
        self.engine = CharacterRecognizer.__new__(CharacterRecognizer)
        self.engine.session = Mock()
        self.engine.lock = Lock()
        self.engine.input_name = "input"
        self.engine.characters = ["blank", "字", "法", " "]
        self.engine.model_name = "测试模型"
        self.engine._prediction_cache = OrderedDict()
        self.engine._prediction_cache_hits = 0
        self.engine.session.run.side_effect = self.predict
        self.images = [np.full((60, 60, 3), color, np.uint8) for color in (25, 70, 180, 230)]

    def predict(self, _, inputs):
        batch = inputs["input"]
        prediction = np.zeros((len(batch), 2, 4), np.float32)
        for i in range(len(batch)):
            prediction[i, 0, 1 + i % 2] = .98
            prediction[i, 1, 0] = .99
        return [prediction]

    def test_identical_normalized_inputs_reuse_exact_predictions(self):
        before = [im.copy() for im in self.images]
        first = self.engine.recognize(self.images)
        second = self.engine.recognize(self.images)
        self.assertEqual(first, second)
        self.assertEqual(self.engine.session.run.call_count, 1)
        self.assertEqual(self.engine.prediction_cache_info()["hits"], 4)
        for a, b in zip(before, self.images):
            np.testing.assert_array_equal(a, b)

    def test_changed_input_runs_full_batch_with_original_order_and_shape(self):
        self.engine.recognize(self.images)
        self.images[1][30, 30] = (0, 40, 100)
        second = self.engine.recognize(self.images)
        self.assertEqual(self.engine.session.run.call_count, 2)
        normalized = self.engine.session.run.call_args.args[1]["input"]
        self.assertEqual(normalized.shape, (4, 3, 48, 320))
        self.assertEqual([p[0] for p in second], ["字", "法", "字", "法"])
        self.engine.recognize(self.images)
        self.assertEqual(self.engine.session.run.call_count, 2)

    def test_batch_length_and_padding_width_are_part_of_cache_identity(self):
        self.engine.recognize(self.images)
        self.engine.recognize(self.images[:2])
        self.assertEqual(self.engine.session.run.call_count, 2)
        wide = np.zeros((12, 200, 3), np.uint8)
        self.engine.recognize([self.images[0], wide])
        self.assertEqual(self.engine.session.run.call_count, 3)
        self.assertGreater(self.engine.session.run.call_args.args[1]["input"].shape[-1], 320)

    def test_entire_batch_identity_prevents_mixing_old_predictions(self):
        self.engine.recognize(self.images)
        self.images[1] = np.zeros((60, 60, 3), np.uint8)
        self.engine.recognize(self.images)
        self.images[2] = np.zeros((60, 60, 3), np.uint8)
        self.engine.recognize(self.images)
        self.images[1] = np.full((60, 60, 3), 70, np.uint8)
        self.engine.recognize(self.images)
        self.assertEqual(self.engine.session.run.call_count, 4)

    def test_persistent_cache_survives_runtime_restart_and_respects_model_version(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "cache.sqlite3"
            cache = OCRDiskCache(path, ("模型一", "版本一"))
            self.engine._disk_cache = cache
            expected = self.engine.recognize(self.images)
            cache.close()
            self.engine.clear_prediction_cache()
            self.engine._disk_cache = OCRDiskCache(path, ("模型一", "版本一"))
            self.assertEqual(self.engine.recognize(self.images), expected)
            self.assertEqual(self.engine.session.run.call_count, 1)
            self.engine._disk_cache.close()
            self.engine.clear_prediction_cache()
            self.engine._disk_cache = OCRDiskCache(path, ("模型二", "版本一"))
            self.engine.recognize(self.images)
            self.assertEqual(self.engine.session.run.call_count, 2)
            self.engine._disk_cache.close()

    def test_corrupt_cache_falls_back_to_inference(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "cache.sqlite3"
            path.write_bytes("损坏缓存".encode())
            self.engine._disk_cache = OCRDiskCache(path, ("模型", "版本"))
            self.assertEqual(len(self.engine.recognize(self.images)), 4)
            self.assertEqual(self.engine.session.run.call_count, 1)
            self.engine._disk_cache.close()

    def test_invalid_persisted_scores_and_wrong_counts_are_not_used(self):
        with TemporaryDirectory() as temporary:
            cache = OCRDiskCache(Path(temporary) / "cache.sqlite3", ("模型",))
            cache.put(b"a", (1, 3, 48, 320), [("字", float("nan"))])
            self.assertIsNone(cache.get(b"a", (1, 3, 48, 320)))
            cache.put(b"a", (1, 3, 48, 320), [("字", .98)])
            with cache._connection:
                cache._connection.execute("UPDATE predictions SET value='[]'")
            self.assertIsNone(cache.get(b"a", (1, 3, 48, 320)))
            cache.close()

    def test_inference_failures_are_not_cached_and_can_be_retried(self):
        self.engine.session.run.side_effect = RuntimeError("推理失败")
        with self.assertRaisesRegex(RuntimeError, "推理失败"):
            self.engine.recognize(self.images)
        self.assertEqual(self.engine.prediction_cache_info()["entries"], 0)
        self.engine.session.run.side_effect = self.predict
        self.assertEqual(len(self.engine.recognize(self.images)), 4)

    def test_prediction_count_mismatch_is_not_cached(self):
        self.engine.session.run.side_effect = None
        self.engine.session.run.return_value = self.predict(None, {"input": np.zeros((1, 3, 48, 320))})
        with self.assertRaisesRegex(RuntimeError, "数量不正确"):
            self.engine.recognize(self.images)
        self.assertEqual(self.engine.prediction_cache_info()["entries"], 0)

    def test_cache_is_bounded_and_can_be_cleared(self):
        self.engine.prediction_cache_limit = 2
        self.engine.recognize(self.images)
        self.assertLessEqual(self.engine.prediction_cache_info()["entries"], 2)
        self.engine.clear_prediction_cache()
        self.assertEqual(self.engine.prediction_cache_info(), {"entries": 0, "hits": 0})


if __name__ == "__main__":
    unittest.main()
