"""查找像素完全一致或仅有微小修整的复制字形。"""
from collections import defaultdict
from functools import lru_cache
import hashlib

import cv2
import numpy as np
from PIL import Image

from .character_project import fingerprint


def _read_pixels(path):
    with Image.open(path) as source, source.convert("RGBA") as image:
        bounds = image.getbbox(alpha_only=True)
        if bounds is None:
            return None
        with image.crop(bounds) as cropped:
            pixels = np.array(cropped)
    pixels[pixels[:, :, 3] == 0] = 0
    return pixels


def _signature(pixels):
    mask = (pixels[:, :, 3] > 0).astype(np.uint8)
    area = int(cv2.countNonZero(mask))
    if area < 128:
        return None
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    # 极小的独立像素块不参与定位，最终比较时仍计入差异。
    core = stats[1:count]
    core = core[core[:, cv2.CC_STAT_AREA] > min(12, area // 1000)]
    if not len(core):
        return None
    x, y = core[:, :2].min(axis=0).tolist()
    right, bottom = (core[:, :2] + core[:, 2:4]).max(axis=0).tolist()
    width, height = right - x, bottom - y
    if min(width, height) < 4:
        return None
    overview = cv2.resize(mask[y:bottom, x:right].astype(np.float32), (16, 16), interpolation=cv2.INTER_AREA)
    bits = int.from_bytes(np.packbits(overview >= .4).tobytes(), "big")
    return x, y, width, height, area, bits


def _near_match(first, second, left, right):
    x, y, _, _, area_left, _ = first
    u, v, _, _, area_right, _ = second
    # 按原像素比例对齐。允许微小透明度、墨色变化和不到 0.8% 的墨迹差异。
    limit = int(max(area_left, area_right) * .008)
    if abs(area_left - area_right) > limit:
        return False
    for dy, dx in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1),
                   (-1, -1), (-1, 1), (1, -1), (1, 1),
                   (-2, 0), (2, 0), (0, -2), (0, 2)):
        shift_x, shift_y = x - u + dx, y - v + dy
        x1, y1 = max(0, shift_x), max(0, shift_y)
        x2 = min(left.shape[1], shift_x + right.shape[1])
        y2 = min(left.shape[0], shift_y + right.shape[0])
        if x1 >= x2 or y1 >= y2:
            continue
        a = left[y1:y2, x1:x2]
        b = right[y1-shift_y:y2-shift_y, x1-shift_x:x2-shift_x]
        common = (a[:, :, 3] > 0) & (b[:, :, 3] > 0)
        changed = area_left + area_right - 2 * np.count_nonzero(common)
        if changed <= limit:
            different = np.max(cv2.absdiff(a, b), axis=2) > 3
            if changed + np.count_nonzero(common & different) <= limit:
                return True
    return False


def scan_duplicate_groups(glyphs, report):
    """先按裁切后像素精确分组，再比较尺寸和笔画像素高度一致的组。"""
    exact, signatures = {}, {}
    failed = 0
    for index, glyph in enumerate(glyphs):
        if index % 16 == 0:
            report(65 * index // max(1, len(glyphs)), f"正在读取字形 {index+1} / {len(glyphs)}")
        try:
            pixels = _read_pixels(glyph.path)
            if pixels is None:
                continue
            size = pixels.shape[1], pixels.shape[0]
            digest = hashlib.sha256(repr(size).encode() + pixels.tobytes()).hexdigest()
            if digest not in exact:
                signatures[digest] = _signature(pixels)
                exact[digest] = []
            source_stamp = glyph.file_fingerprint or fingerprint(glyph.path)
            exact[digest].append({"uid": glyph.uid, "label": glyph.label, "page": glyph.page,
                                  "sequence": glyph.sequence, "path": str(glyph.path),
                                  "size": list(size), "digest": digest, "source_stamp": source_stamp})
        except (OSError, ValueError, cv2.error):
            failed += 1

    @lru_cache(maxsize=48)
    def read(digest):
        return _read_pixels(exact[digest][0]["path"])

    def matches(current, other):
        a, b = signatures[current], signatures[other]
        if (abs(a[2] - b[2]) > 4 or abs(a[3] - b[3]) > 4
                or abs(a[4] - b[4]) > int(max(a[4], b[4]) * .008)
                or (a[5] ^ b[5]).bit_count() > 30):
            return False
        try:
            left, right = read(current), read(other)
            return left is not None and right is not None and _near_match(a, b, left, right)
        except (OSError, ValueError, cv2.error):
            return False

    buckets = defaultdict(list)
    clusters = []
    for index, (digest, signature) in enumerate(signatures.items()):
        if index % 16 == 0:
            report(65 + 34 * index // max(1, len(signatures)), f"正在比较笔画 {index+1} / {len(signatures)}")
        if signature:
            bx, by = signature[2] // 8, signature[3] // 8
            # 每个新成员都必须和组内已有字形吻合，避免近似关系串联误并。
            target = next((cluster for x in range(bx-1, bx+2) for y in range(by-1, by+2)
                           for cluster in buckets[x, y] if all(matches(digest, other) for other in cluster)), None)
            if target is not None:
                target.append(digest)
                continue
            cluster = [digest]
            buckets[bx, by].append(cluster)
        else:
            cluster = [digest]
        clusters.append(cluster)

    groups = []
    for cluster in clusters:
        entries = [entry for digest in cluster for entry in exact[digest]]
        if len(entries) < 2:
            continue
        key = cluster[0] if len(cluster) == 1 else "near-" + hashlib.sha256(
            "|".join(sorted(cluster)).encode()).hexdigest()
        groups.append({"digest": key, "entries": entries, "labels": sorted({entry["label"] for entry in entries}),
                       "near": len(cluster) > 1})
    groups.sort(key=lambda group: (group["labels"][0], group["entries"][0]["page"], group["entries"][0]["sequence"]))
    report(100, "字形比较完成")
    return groups, failed
