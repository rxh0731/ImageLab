import unittest

from app.reference_text import ReferenceMatcher, group_reference_bands


def bands(*columns):
    return group_reference_bands((f"{column}.{row}", char)
                                 for column, text in enumerate(columns, 1)
                                 for row, char in enumerate(text, 1))


SCRIPTURE = ("須菩提如来是真語者實語者如語者不誑語者不異語者須菩提如来所得法此法无實无虛"
             "須菩提若菩薩心住扵法而行布施如人入闇則无所見若菩薩心不住法而行布施如人有目日光明照見種種色")


class ReferenceTextTests(unittest.TestCase):
    def test_cropped_columns_find_correct_glyph_and_context(self):
        for variant in ("无", "無"):
            matcher = ReferenceMatcher(SCRIPTURE.replace("无", variant))
            found = matcher.match_bands(bands("語者不", "此法元", "布施如", "行布施"))
            self.assertEqual({row: hit["character"] for row, hit in found.items()}, {5: variant})
            self.assertIn(f"此法{variant}實", found[5]["excerpt"])
        self.assertEqual(ReferenceMatcher(SCRIPTURE).match_bands(
            bands("語者如", "所得法", "法而行", "住法而")), {})

    def test_weak_middle_column_can_be_located_by_observed_spacing(self):
        found = ReferenceMatcher(SCRIPTURE).match_bands(bands("不異語", "須菩提", "即元所", "目日光"))
        self.assertEqual({row: hit["character"] for row, hit in found.items()}, {6: "則", 7: "无"})

    def test_page_005_recovers_missing_candidate_when_two_chars_in_a_column_differ(self):
        query = bands("誑語者", "實元虚", "人入暗", "如人有")
        for variant in ("无", "無"):
            found = ReferenceMatcher(SCRIPTURE.replace("无", variant)).match_bands(query)
            self.assertEqual({row: hit["character"] for row, hit in found.items()},
                             {4: variant, 5: "虛", 8: "闇"})
            self.assertIn(f"實{variant}虛", found[4]["excerpt"])

    def test_review_distinguishes_reference_statuses(self):
        matcher = ReferenceMatcher(SCRIPTURE)
        results = matcher.review_bands(bands("誑語者", "實元虚", "人入暗", "如人有"))
        self.assertEqual([results[i]["status"] for i in (3, 4, 5, 8)],
                         ["same", "suspect", "simplified", "variant"])
        short = matcher.review_bands(bands("一切"))
        self.assertEqual({entry["status"] for entry in short.values()}, {"unknown"})

    def test_weak_column_is_not_projected_without_independent_spacing_check(self):
        matcher = ReferenceMatcher(SCRIPTURE)
        self.assertNotIn(4, matcher.match_bands(bands("誑語者", "實元虚", "今夕月", "如人有")))
        shifted = SCRIPTURE.replace("人入闇", "又人入闇")
        found = ReferenceMatcher(shifted).match_bands(bands("誑語者", "實元虚", "人入暗", "如人有"))
        self.assertNotIn(4, found)
        self.assertEqual(found[8]["character"], "闇")

    def test_unrecognized_box_keeps_its_position(self):
        query = bands("語者不", ("此", "法", "未识别"), "布施如", "行布施")
        self.assertEqual(ReferenceMatcher(SCRIPTURE).match_bands(query)[5]["character"], "无")

    def test_short_fragment_without_clear_context_gets_no_guess(self):
        matcher = ReferenceMatcher("甲一切眾乙一切生丙")
        self.assertEqual(matcher.match_bands(bands("一切元")), {})
        self.assertEqual(matcher.match_bands(bands("一切")), {})

    def test_variable_column_spacing_and_verified_neighbor(self):
        first = "春夏秋天地甲乙隔行冬藏風雨雪山河丙丁"
        second = "歲月時天地戊乙餘字嶺岳山河己丁"
        matcher = ReferenceMatcher(first + "分" * 160 + second)
        page = bands("天地元乙", "山河元丁")
        self.assertEqual(matcher.match_bands(page), {})
        found = matcher.match_bands(page, nearby=lambda: (bands("春夏秋", "風雨雪"),))
        self.assertEqual({row: hit["character"] for row, hit in found.items()}, {2: "甲", 6: "丙"})
        self.assertEqual(matcher.match_bands(page, nearby=(bands("風雨雪", "山河丙丁"),)), {})
