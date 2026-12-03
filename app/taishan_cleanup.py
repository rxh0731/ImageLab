"""泰山金刚经专用抠图算法，在基础处理后修复点状缺口和孤立杂点。"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .baseline_v1 import processing as _base


def _repair_alpha(path: Path) -> None:
    """只处理小型封闭缺口和远离笔画的孤立小组件。"""
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as opened:
        rgba = opened.convert("RGBA")
        alpha = np.asarray(rgba.getchannel("A"), dtype=np.uint8).copy()
        rgb = np.asarray(rgba.convert("RGB"), dtype=np.uint8)

        background = (alpha == 0).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(background, connectivity=8)
        if count > 1:
            border = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            areas = stats[:, cv2.CC_STAT_AREA]
            dark_counts = np.bincount(labels.ravel(), weights=(gray.ravel() < 205), minlength=count)
            dark_ratio = dark_counts / np.maximum(1, areas)
            enclosed = (areas <= 128) & (dark_ratio >= 0.35)
            enclosed[0] = False
            enclosed[border] = False
            alpha[enclosed[labels]] = 255

        foreground = (alpha > 0).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
        if count > 1:
            areas = stats[:, cv2.CC_STAT_AREA]
            large = areas >= 256
            large[0] = False
            support = cv2.dilate(np.where(large[labels], 255, 0).astype(np.uint8),
                                 np.ones((31, 31), np.uint8)) > 0
            isolated = (areas <= 64)
            isolated[0] = False
            alpha[(isolated[labels]) & ~support] = 0

        rgba.putalpha(Image.fromarray(alpha, mode="L"))
        info = dict(opened.info)
        rgba.info.update(info)
        rgba.save(path, format=opened.format or path.suffix.lstrip("."), **({"dpi": info["dpi"]} if "dpi" in info else {}))
        rgba.close()


def process_image(*args, **kwargs):
    """运行基础抠图后应用泰山专用的保守掩膜修正。"""
    result = _base.process_image(*args, **kwargs)
    output = Path(args[1] if len(args) > 1 else kwargs["output_dir"]) / result["enhanced"]
    _repair_alpha(output)
    preview = result.get("preview_path")
    if preview and Path(preview).is_file():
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
