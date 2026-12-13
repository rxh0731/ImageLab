"""泰山金刚经专用抠图算法，在基础处理后修复点状缺口和孤立杂点。"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .baseline_v1 import processing as _base
from .exporting import normalize_format
from .processing import process_image as _process_image

SUPPORTS_RESULT_SINK = True


def _repair_alpha(rgba: Image.Image) -> None:
    """只处理小型封闭缺口和远离笔画的孤立小组件。"""
    with rgba.getchannel("A") as channel:
        alpha = np.array(channel)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.compare(alpha, 0, cv2.CMP_EQ), connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    candidates = areas <= 128
    candidates[0] = False
    candidates[labels[0]] = candidates[labels[-1]] = False
    candidates[labels[:, 0]] = candidates[labels[:, -1]] = False
    if candidates.any():
        dark_counts = np.zeros(count, dtype=np.int64)
        # 仅统计候选小孔内的颜色，分条带限制临时数组的大小。
        for top in range(0, alpha.shape[0], 256):
            label_block = labels[top:top + 256]
            rows, cols = np.nonzero(candidates[label_block])
            if rows.size:
                with rgba.crop((0, top, rgba.width, top + label_block.shape[0])) as block:
                    pixels = np.asarray(block)[rows, cols]
                dark = cv2.cvtColor(pixels[None, :, :], cv2.COLOR_RGBA2GRAY).ravel() < 205
                dark_counts += np.bincount(label_block[rows[dark], cols[dark]], minlength=count)
        enclosed = candidates & (dark_counts / np.maximum(1, areas) >= .35)
        alpha[enclosed[labels]] = 255
    del labels

    count, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.compare(alpha, 0, cv2.CMP_GT), connectivity=8)
    if count > 1:
        areas = stats[:, cv2.CC_STAT_AREA]
        large = (areas >= 256).astype(np.uint8)
        large[0] = 0
        support = cv2.dilate(large[labels], np.ones((31, 31), np.uint8))
        isolated = areas <= 64
        isolated[0] = False
        alpha[isolated[labels] & (support == 0)] = 0

    with Image.fromarray(alpha) as channel:
        rgba.putalpha(channel)


def _process_legacy(*args, **kwargs):
    """保留分层输出和其他旧输出格式的保存流程。"""
    result = _base.process_image(*args, **kwargs)
    output = Path(args[1] if len(args) > 1 else kwargs["output_dir"]) / result["enhanced"]
    with Image.open(output) as opened:
        rgba = opened.convert("RGBA")
        info, image_format = dict(opened.info), opened.format
    with rgba:
        _repair_alpha(rgba)
        rgba.info.update(info)
        save_options = {"dpi": info["dpi"]} if "dpi" in info else {}
        rgba.save(output, format=image_format, **save_options)
    preview_path = result.get("preview_path")
    preview = Path(preview_path) if preview_path else None
    # 未生成独立预览时，预览路径指向全尺寸结果，缩略图不能写回该路径。
    if preview is not None and preview.resolve() != output.resolve() and preview.is_file():
        with Image.open(output) as repaired, Image.open(preview) as previous:
            if "A" in previous.getbands():
                display = repaired.copy()
            else:
                display = Image.new("RGB", repaired.size, "white")
                display.paste(repaired, mask=repaired.getchannel("A"))
            display.thumbnail((6000, 6000), Image.Resampling.LANCZOS)
            display.save(preview, format="PNG", compress_level=3)
            display.close()
    return result


def process_image(source, output_dir, image_type, mode, keep_faint, params=None,
                  preview_dir=None, progress_callback=None, generate_preview=True,
                  output_format="tif", white_background=False, overwrite_output=True,
                  preview_alpha=False, *, result_sink=None):
    """生成最终透明通道后保存结果和预览。"""
    options = dict(params=params, preview_dir=preview_dir, progress_callback=progress_callback,
                   generate_preview=generate_preview, output_format=output_format,
                   white_background=white_background, overwrite_output=overwrite_output, preview_alpha=preview_alpha)
    if result_sink is None and (white_background or normalize_format(output_format) not in {"tif", "png"}):
        return _process_legacy(source, output_dir, image_type, mode, keep_faint, **options)

    def repair(image):
        if progress_callback:
            progress_callback(83, "修正泰山样图的小孔和散点")
        _repair_alpha(image)

    return _process_image(source, output_dir, image_type, mode, keep_faint, **options,
                          image_filter=repair, result_sink=result_sink, preview_composite_first=True)
