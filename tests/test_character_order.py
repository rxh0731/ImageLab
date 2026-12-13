"""验证错落字框仍按阅读方向连续编号。"""

import unittest

from app.character_order import number_character_regions
from app.segmentation import CharacterRegion


class CharacterOrderTests(unittest.TestCase):
    def test_vertical_columns_use_geometry_instead_of_input_order(self):
        regions = [
            CharacterRegion(53, 79, 18, 14, "法"),
            CharacterRegion(77, 47, 18, 16, "者"),
            CharacterRegion(52, 12, 19, 14, "所"),
            CharacterRegion(80, 9, 20, 15, "語"),
            CharacterRegion(52, 51, 18, 14, "得"),
            CharacterRegion(82, 80, 17, 15, "如"),
        ]
        result = number_character_regions(regions, "vertical_rl")
        self.assertEqual([(code, region.label) for region, code in result],
                         [("1.1", "語"), ("1.2", "者"), ("1.3", "如"),
                          ("2.1", "所"), ("2.2", "得"), ("2.3", "法")])
        self.assertIs(result[0][0], regions[3])

    def test_horizontal_rows_keep_reading_direction(self):
        regions = [CharacterRegion(40, 32, 20, 18, "丁"), CharacterRegion(5, 9, 23, 17, "甲"),
                   CharacterRegion(43, 7, 19, 15, "乙"), CharacterRegion(8, 35, 17, 17, "丙")]
        self.assertEqual([(code, region.label) for region, code in number_character_regions(regions, "horizontal_lr")],
                         [("1.1", "甲"), ("1.2", "乙"), ("2.1", "丙"), ("2.2", "丁")])
