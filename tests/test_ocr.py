import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from app import ocr
from app.segmentation import CharacterRegion, export_character_regions, recognize_regions


class OCRTests(unittest.TestCase):
    def test_ctc_confidence_keeps_native_rare_glyph_and_does_not_halve_scores(self):
        chars = ["blank", "衆", "眾", "𠮷", " "]
        predictions = np.zeros((1, 6, len(chars)), dtype=np.float32)
        for time, index in enumerate([0, 1, 1, 0, 1, 3]):
            predictions[0, time, index] = 0.9
        text, score = ocr.decode_ctc(predictions, chars)[0]
        self.assertEqual(text, "衆衆𠮷")
        self.assertAlmostEqual(score, 0.9, places=5)
        self.assertTrue(ocr.is_single_cjk("𠮷"))
        self.assertFalse(ocr.is_single_cjk("即p"))
        self.assertFalse(ocr.is_single_cjk(""))

    def test_input_padding_preserves_aspect_bgr_and_original_rgba(self):
        image = Image.new("RGBA", (120, 90), (170, 180, 190, 0))
        image.paste((10, 20, 30, 255), (30, 40, 90, 50))
        before = np.asarray(image).copy()
        prepared = ocr.prepare_character(image, CharacterRegion(0, 0, 120, 90))
        self.assertEqual(prepared.shape[:2], (72, 72))
        yy, xx = np.nonzero(np.any(prepared < 255, axis=2))
        self.assertEqual((int(xx.max()-xx.min()+1), int(yy.max()-yy.min()+1)), (60, 10))
        np.testing.assert_array_equal(prepared[yy[0], xx[0]], [30, 20, 10])
        np.testing.assert_array_equal(np.asarray(image), before)
        image.close()

    def test_recognized_characters_auto_confirm_and_default_export_uses_status(self):
        engine = Mock(batch_size=4)
        # 困难字形可由第二种裁切方式改善识别结果，无需字符替换表。
        # 其他两个结果仍须待校对。
        engine.recognize.side_effect = [
            [("衆", 0.76), ("法", 0.99), ("即p", 0.91), ("泉", 0.2)],
            [("眾", 0.78), ("", 0.0), ("泉", 0.3)],
            [("衆", 0.79), ("", 0.0), ("泉", 0.25)],
        ]
        image = Image.new("RGBA", (80, 80), (10, 20, 30, 255))
        before = np.asarray(image).copy()
        regions = [CharacterRegion(5, 5, 20, 30) for _ in range(4)]
        progress = []
        with patch.object(ocr, "get_recognizer", return_value=engine):
            self.assertTrue(recognize_regions(image, regions, progress_callback=lambda v, m: progress.append(v)))
        self.assertEqual([r.label for r in regions], ["衆", "法", "未识别", "未识别"])
        self.assertEqual([r.status for r in regions], ["已确认", "已确认", "待校对", "待校对"])
        self.assertEqual(progress[-1], 100)
        self.assertEqual(progress, sorted(progress))
        np.testing.assert_array_equal(np.asarray(image), before)
        with TemporaryDirectory() as directory:
            paths = export_character_regions(image, regions, Path(directory), "字帖002", "png",
                                             include_pending=False)
            self.assertEqual([p.name for p in paths], ["衆-字帖002-001.png", "法-字帖002-002.png"])
        image.close()

    def test_recognition_errors_are_surfaced_instead_of_silently_using_old_engine(self):
        image = Image.new("RGBA", (30, 30), (1, 2, 3, 255))
        with patch.object(ocr, "get_recognizer", side_effect=RuntimeError("模型校验失败")):
            with self.assertRaisesRegex(RuntimeError, "模型校验失败"):
                recognize_regions(image, [CharacterRegion(0, 0, 30, 30)])
        image.close()

    def test_download_rejects_bad_hash_and_preserves_atomic_install(self):
        with TemporaryDirectory() as directory:
            target = Path(directory) / "model.onnx"
            with patch.object(ocr, "MODEL_PATH", target), patch.object(ocr, "urlopen", return_value=BytesIO(b"bad model")):
                # 保留支持上下文管理的真实数据流，并补充响应头。
                stream = BytesIO(b"bad model")
                stream.headers = {}
                with patch.object(ocr, "urlopen", return_value=stream):
                    with self.assertRaisesRegex(RuntimeError, "校验失败"):
                        ocr.ensure_model()
            self.assertFalse(target.exists())
            self.assertFalse(list(Path(directory).glob("*.download")))

    def test_existing_model_verifies_without_network(self):
        import hashlib
        with TemporaryDirectory() as directory:
            target = Path(directory) / "model.onnx"
            target.write_bytes(b"verified model")
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            with patch.object(ocr, "MODEL_PATH", target), patch.object(ocr, "MODEL_SHA256", digest), \
                    patch.object(ocr, "urlopen") as network:
                self.assertEqual(ocr.ensure_model(), target)
                network.assert_not_called()


if __name__ == "__main__":
    unittest.main()
