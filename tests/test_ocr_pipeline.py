"""验证共享识别入口、原样复核、人工结果保护及取消安全。"""
from copy import deepcopy
from dataclasses import asdict
from threading import get_ident
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from app import ocr, ocr_models, ocr_pipeline
from app.character_project import CharacterCancelled, recognize_for_review, analyze_page
from app.segmentation import CharacterRegion


class OCRPipelineTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGBA", (80, 80), (20, 30, 40, 255))
        self.addCleanup(self.image.close)

    def engine(self, values, batch_size=2):
        engine = Mock(batch_size=batch_size)
        engine.recognize.side_effect = values
        engine.prediction_cache_info.return_value = {"hits": 0}
        return engine

    def test_model_selection_uses_shared_pipeline_for_every_adapter(self):
        for model_id in ocr_models.MODELS:
            with self.subTest(model=model_id), patch("app.ocr_pipeline.recognize_regions") as recognize:
                ocr_models.recognize_regions(self.image, [CharacterRegion(0, 0, 40, 40)], .5,
                                             model_id=model_id)
                self.assertEqual(recognize.call_args.kwargs["retry_low_confidence"],
                                 ocr_models.model_info(model_id).backend == "onnx")
                factory = recognize.call_args.kwargs["engine_factory"]
                with patch.object(ocr_models, "get_engine") as get_engine:
                    factory(None)
                    get_engine.assert_called_once_with(model_id, None)

    def test_default_model_reuses_shared_engine_without_segmentation_dispatch(self):
        with patch.object(ocr, "get_recognizer") as engine:
            self.assertIs(ocr_models.get_engine(), engine.return_value)
            self.assertIs(ocr_models.get_engine(), engine.return_value)
        with patch.object(ocr_models, "get_engine") as engine:
            self.assertTrue(ocr_models.recognize_regions(self.image, [], .5))
            engine.assert_not_called()

    def test_page_analysis_never_dispatches_ocr_through_segmentation_algorithm(self):
        from app.segmentation import crop_character, effective_character_image
        implementation = SimpleNamespace(
            SEGMENTATION_VERSION=7, crop_character=crop_character,
            effective_character_image=effective_character_image,
            recognize_regions=Mock(side_effect=AssertionError("不应调用分字附带的识别实现")))
        with TemporaryDirectory() as temporary:
            source = Path(temporary) / "样图.png"
            self.image.save(source, dpi=(300, 300))
            with patch("app.character_project.segment_page_regions", return_value=[CharacterRegion(0, 0, 25, 30)]), patch(
                    "app.character_project.recognize_with_model") as recognize:
                image, record = analyze_page(source, "vertical_rl", implementation=implementation)
            image.close()
            recognize.assert_called_once()
            implementation.recognize_regions.assert_not_called()
            self.assertEqual(record["ocr_pipeline"], ocr_models.pipeline_info())

    def test_both_review_crops_keep_original_candidates_and_index_mapping(self):
        engine = self.engine([[('泉', .60), ('法', .99)], [('衆', .80)], [('眾', .82)]])
        regions = [CharacterRegion(0, 0, 25, 30), CharacterRegion(30, 0, 25, 30)]
        ocr_pipeline.recognize_regions(self.image, regions, engine=engine)
        self.assertEqual([region.label for region in regions], ['衆', '法'])
        self.assertEqual(engine.recognize.call_count, 3)

    def test_prefetch_matches_serial_input_pixels_order_and_progress(self):
        before = np.asarray(self.image).copy()
        main_thread = get_ident()
        seen_threads = set()
        original = ocr.prepare_character

        def prepare(*args):
            seen_threads.add(get_ident())
            return original(*args)

        batches = []
        def predict(images):
            batches.append([candidate.copy() for candidate in images])
            return [("法", .99)] * len(images)

        engine = self.engine(None)
        engine.recognize.side_effect = predict
        regions = [CharacterRegion(i * 10, 0, 10, 20) for i in range(5)]
        progress = []
        with patch.object(ocr, "prepare_character", side_effect=prepare):
            ocr_pipeline.recognize_regions(self.image, regions, engine=engine,
                progress_callback=lambda value, _: progress.append(value))
        self.assertTrue(seen_threads - {main_thread})
        parallel = batches[:]
        batches.clear()
        ocr_pipeline.recognize_regions(self.image, regions, engine=engine, prefetch=False)
        self.assertEqual(len(parallel), len(batches))
        for first, second in zip(parallel, batches):
            for a, b in zip(first, second):
                np.testing.assert_array_equal(a, b)
        self.assertEqual(progress, sorted(progress))
        self.assertEqual(progress[-1], 100)
        np.testing.assert_array_equal(before, np.asarray(self.image))

    def test_failed_or_cancelled_recognition_does_not_modify_page(self):
        for failing in (True, False):
            regions = [CharacterRegion(0, 0, 25, 30, label="舊", status="已确认", ocr_pending=True)]
            before = [asdict(region) for region in regions]
            engine = self.engine([[('法', .99)]])
            if failing:
                engine.recognize.side_effect = RuntimeError("推理失败")

            def progress(value, _):
                if value >= 66:
                    raise CharacterCancelled()

            with patch.object(ocr_models, "get_engine", return_value=engine):
                with self.assertRaises((RuntimeError, CharacterCancelled)):
                    recognize_for_review(self.image, regions, .5, progress)
            self.assertEqual(before, [asdict(region) for region in regions])

    def test_hand_corrected_characters_are_preserved_except_edited_boundaries(self):
        regions = [CharacterRegion(0, 0, 20, 30, label="眾", manually_reviewed=True),
                   CharacterRegion(20, 0, 20, 30, label="舊", manually_reviewed=True, ocr_pending=True),
                   CharacterRegion(40, 0, 20, 30)]
        manual = deepcopy(asdict(regions[0]))
        engine = self.engine([[('法', .99), ('語', .99)]])
        with patch.object(ocr_models, "get_engine", return_value=engine):
            recognize_for_review(self.image, regions, .5, None)
        self.assertEqual(asdict(regions[0]), manual)
        self.assertEqual([region.label for region in regions], ["眾", "法", "語"])
        self.assertFalse(any(region.ocr_pending for region in regions))


if __name__ == "__main__":
    unittest.main()
