"""保证评测统计保留空输出、异体差异及未完成状态。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tests.benchmark_jgj_ocr import SAMPLES
from tests.report_jgj_ocr import compare, report


class JGJOCRReportTests(unittest.TestCase):
    def test_reference_has_twenty_pages_and_eighty_seven_glyphs(self):
        path = Path(__file__).parent / 'fixtures' / 'jgj_ocr_reference.json'
        pages = json.loads(path.read_text(encoding='utf-8'))['pages']
        self.assertEqual(set(map(int, pages)), set(SAMPLES))
        self.assertEqual(sum(map(len, pages.values())), 87)

    def test_scores_distinguish_misrecognition_and_known_variants(self):
        self.assertEqual(compare('无', '元'), '错字')
        self.assertEqual(compare('法', ''), '无有效输出')
        self.assertEqual(compare('眾', '眾'), '精确匹配')
        self.assertEqual(compare('扵', '於'), '异体')
        self.assertEqual(compare('來', '来'), '简繁')

    def test_report_does_not_publish_missing_models_as_completed(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / '报告.md'
            self.assertFalse(report(root, target))
            self.assertIn('评测尚在进行', target.read_text(encoding='utf-8'))
            self.assertTrue(target.with_suffix('.csv').is_file())


if __name__ == '__main__':
    unittest.main()
