
"""按固定物理尺寸渲染字形，并在检查后发布导出文件。"""
from __future__ import annotations

from math import cos, radians, sin
from pathlib import Path
import os
import shutil
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np
from PIL import Image

from .exporting import export_image, read_text_image
from .character_project import fingerprint

TRANSFORM = {"scale": 100, "stretch_x": 100, "stretch_y": 100, "rotation": 0,
             "x": 0, "y": 0, "shear": 0, "perspective": 0}


def render_glyph(path, canvas, grid, transform, margin=10):
    """将完整字形映射到方格内，拒绝会裁断笔画的变换。"""
    with read_text_image(path) as original:
        if path.suffix.lower() in (".jpg", ".jpeg"):
            gray = np.asarray(original.convert("L"))
            yy, xx = np.nonzero(gray < 245)
            bounds = (int(xx.min()), int(yy.min()), int(xx.max()) + 1,
                      int(yy.max()) + 1) if len(xx) else None
        else:
            bounds = original.getchannel("A").getbbox()
        if not bounds:
            raise ValueError(f"没有可用笔画：{path.name}")
        with original.crop(bounds) as cropped:
            if min(cropped.size) == 1:
                # 计算透视矩阵时，每个方向至少需要两个采样点。
                expanded = Image.new("RGBA", (max(2, cropped.width), max(2, cropped.height)))
                expanded.paste(cropped)
                pixels = np.array(expanded)
                expanded.close()
            else:
                pixels = np.array(cropped)
    height, width = pixels.shape[:2]
    fit = min(grid[0] / (width * (1 + margin / 50)),
              grid[1] / (height * (1 + margin / 50)))
    scale = transform["scale"] / 100
    half_w = (width - 1) * fit * scale * transform["stretch_x"] / 200
    half_h = (height - 1) * fit * scale * transform["stretch_y"] / 200
    target = np.array([[-half_w, -half_h], [half_w, -half_h],
                       [half_w, half_h], [-half_w, half_h]], dtype=np.float32)
    target[:2, 0] *= 1 + transform["perspective"] / 100
    target[2:, 0] *= 1 - transform["perspective"] / 100
    target[:, 0] += target[:, 1] * transform["shear"] / 100
    angle = radians(transform["rotation"])
    target = target @ np.array([[cos(angle), -sin(angle)], [sin(angle), cos(angle)]], dtype=np.float32)
    target += [(canvas[0] - 1) / 2 + transform["x"] * grid[0] / 100,
               (canvas[1] - 1) / 2 + transform["y"] * grid[1] / 100]
    if (np.any(target < -.5) or np.any(target > np.array(canvas) - .5)
            or abs(cv2.contourArea(target)) < .1):
        raise ValueError("当前变换会超出字库画布或使字形过小，请调整位置或缩放。")
    corners = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    matrix = cv2.getPerspectiveTransform(corners, target)
    # 使用预乘透明度，避免透明背景中的颜色渗入笔画边缘。
    color = pixels.astype(np.float32)
    color[:, :, :3] *= color[:, :, 3:] / 255
    result = cv2.warpPerspective(color, matrix, tuple(canvas), flags=cv2.INTER_LINEAR)
    np.divide(result[:, :, :3] * 255, result[:, :, 3:], out=result[:, :, :3],
              where=result[:, :, 3:] > 0)
    return Image.fromarray(np.clip(np.rint(result), 0, 255).astype(np.uint8))


def export_library(project, glyphs, destination, coordinated, conflict, report):
    """先暂存全部选中的字形，再统一发布到导出目录。"""
    spec = project.spec
    canvas = (spec["width"], spec["height"])
    destination = destination.resolve()
    if any(destination.is_relative_to(folder) for folder in
           (project.original, project.initialized, project.characters,
            project.directory / "统一字形", project.metadata)):
        raise ValueError("请选择独立的字库导出目录。")
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".导出-", dir=destination) as temp:
        stage = Path(temp)
        planned = []
        for index, glyph in enumerate(glyphs, 1):
            report(round(96 * (index - 1) / len(glyphs)), f"准备 {index}/{len(glyphs)} · {glyph.path.name}")
            if glyph.file_fingerprint and fingerprint(glyph.path) != glyph.file_fingerprint:
                raise ValueError(f"单字图片已改变：{glyph.path.name}")
            target = destination / f"{glyph.path.stem}.{spec['format']}"
            existing = fingerprint(target) if target.exists() else None
            if existing and conflict == "skip":
                continue
            if existing and conflict != "overwrite":
                raise FileExistsError(f"导出文件已存在：{target.name}")
            ready = project.coordinated_path(glyph) if coordinated else None
            if ready:
                with read_text_image(ready) as image:
                    if image.size != canvas or not image.getchannel("A").getbbox():
                        raise ValueError(f"统一字形不可用：{glyph.path.name}")
                    export_image(image, stage / target.name, spec["format"], spec.get("white", False),
                                 (spec["dpi"],) * 2)
            else:
                with render_glyph(glyph.path, canvas, canvas, TRANSFORM, glyph.margin) as image:
                    export_image(image, stage / target.name, spec["format"], spec.get("white", False),
                                 (spec["dpi"],) * 2)
            planned.append((target, existing))
            if glyph.file_fingerprint and fingerprint(glyph.path) != glyph.file_fingerprint:
                raise ValueError(f"单字图片在导出期间已改变：{glyph.path.name}")
        report(98, "正在提交字库文件")
        backups = stage / "备份"
        backups.mkdir()
        for target, existing in planned:
            current = fingerprint(target) if target.exists() else None
            if current != existing:
                raise ValueError(f"目标文件在导出期间已改变：{target.name}")
            if current:
                shutil.copy2(target, backups / target.name)
        committed = []
        try:
            for target, existing in planned:
                staged = stage / target.name
                if existing:
                    staged.replace(target)
                else:
                    os.link(staged, target)
                committed.append((target, existing))
        except OSError:
            for target, existing in reversed(committed):
                if existing:
                    (backups / target.name).replace(target)
                else:
                    target.unlink(missing_ok=True)
            raise
    return {"count": len(planned), "skipped": len(glyphs) - len(planned),
            "folder": str(destination), "time": time.time()}
