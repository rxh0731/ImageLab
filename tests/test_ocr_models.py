"""验证七种模型的选项、版本标识及专用输出清理。"""
import unittest
from unittest.mock import patch

from app import ocr_models
from app.ocr_model_assets import VISION_ASSETS
from app.ocr_vl import single_character_output


class OCRModelTests(unittest.TestCase):
    def test_all_seven_models_are_library_algorithms(self):
        from app.library_project import ALGORITHMS, published_binding
        self.assertEqual(len(ocr_models.MODELS), 7)
        self.assertEqual(set(ALGORITHMS['ocr']), set(ocr_models.MODELS))
        for key, model in ocr_models.MODELS.items():
            binding = published_binding('ocr', key, '测试识别参数', {})
            self.assertEqual(binding['params']['ocr_model_id'], key)
            self.assertEqual(binding['ocr_pipeline']['model_sha256'], model.sha256)
            self.assertEqual(len(model.sha256), 64)

    def test_new_visual_models_use_pinned_builtin_architectures(self):
        for key, assets in VISION_ASSETS.items():
            self.assertEqual(len(assets.revision), 40)
            self.assertTrue(assets.prompt)
            self.assertIn('config.json', assets.files)
            self.assertTrue(all(len(value) == 64 for value in assets.files.values()))
            self.assertEqual(ocr_models.model_info(key).backend, 'vl')

    def test_visual_models_route_to_the_requested_adapter(self):
        with patch.object(ocr_models, '_engines', {}), patch.object(ocr_models, '_active_vl', None), patch(
                'app.ocr_vl.VLRecognizer') as adapter:
            for key, model in ocr_models.MODELS.items():
                if model.backend != 'vl':
                    continue
                ocr_models.get_engine(key)
                self.assertEqual(adapter.call_args.kwargs['model_id'], key)
                self.assertEqual(adapter.call_args.args[0], model.sha256)

    def test_only_documented_tonggu_relation_markers_are_removed(self):
        for value in ('<left>法', '<far_right|up>法', '法<down>', '法'):
            self.assertEqual(single_character_output(value, 'tongguocr'), '法')
        for value in ('<unknown>法', '<left>法語', '法，', '图片中的文字是法'):
            self.assertEqual(single_character_output(value, 'tongguocr'), '')

    def test_hunyuan_markdown_wrappers_are_accepted_without_guessing_text(self):
        for value in ('法', '## 法', '**法**', '𭾪'):
            self.assertEqual(single_character_output(value, 'hunyuanocr-1.5'), value[-1] if value == '𭾪' else '法')
        for value in ('图片中没有文字。', '图片中的文本内容是：法', '法語', '$$1$$'):
            self.assertEqual(single_character_output(value, 'hunyuanocr-1.5'), '')

    def test_other_models_do_not_strip_undocumented_wrappers(self):
        self.assertEqual(single_character_output('法', 'paddleocr-vl-1.8'), '法')
        self.assertEqual(single_character_output('## 法', 'paddleocr-vl-1.8'), '')


if __name__ == '__main__':
    unittest.main()
