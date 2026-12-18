"""根据字框位置计算整页的阅读顺序和编号。"""

from operator import attrgetter, itemgetter
from statistics import median


def number_character_regions(regions, reading_order, *, box=attrgetter("x", "y", "width", "height")):
    """竖排从右至左逐列编号，横排从上至下逐行编号。"""
    if not regions:
        return []
    vertical = reading_order != "horizontal_lr"
    # 横排时交换两轴。用框中心减少笔画形态和字框留白对顺序的影响。
    positions = []
    for region in regions:
        x, y, width, height = box(region)
        if not vertical:
            x, y, width, height = y, x, height, width
        positions.append((x + width / 2, width, y + height / 2, region))
    typical_span = median(span for _, span, _, _ in positions)
    bands = []
    for entry in sorted(positions, key=lambda item: (item[0], item[2])):
        center, span, _, _ = entry
        if bands:
            band = bands[-1]
            band_center = median(item[0] for item in band)
            band_span = min(typical_span, median(item[1] for item in band))
            overlap = min(center + span / 2, band_center + band_span / 2) - max(
                center - span / 2, band_center - band_span / 2)
            if center - band_center <= typical_span * .55 and overlap >= min(span, band_span) * .25:
                band.append(entry)
                continue
        bands.append([entry])

    if vertical:
        bands.reverse()
    return [(entry[3], f"{band_number}.{position}")
            for band_number, band in enumerate(bands, 1)
            for position, entry in enumerate(sorted(band, key=lambda item: (item[2], item[0])), 1)]


def ordered_character_records(record):
    """按页面阅读顺序排列已有记录，保留每个字框的原始字段。"""
    if record.get("order_manual"):
        return list(record["regions"])
    return [region for region, _ in number_character_regions(
        record["regions"], record["reading_order"], box=itemgetter("x", "y", "width", "height"))]
