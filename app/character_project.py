"""管理独立单字项目、增量导出和持久化校对记录。"""
from __future__ import annotations

from dataclasses import asdict, fields
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time
import uuid

import numpy as np
from PIL import Image

from .exporting import export_image, normalize_format, read_dpi, read_text_image
from .ocr_models import DEFAULT_MODEL, model_info, recognize_regions as recognize_with_model
from .segmentation import (CharacterRegion, crop_character, effective_character_image,
                           recognize_regions, safe_label, segment_characters,
                           trim_character_transparency, CHARACTER_CROP_VERSION,
                           SEGMENTATION_VERSION, is_long_page)
from .timing import write_timing
from .diagnostics import task_checkpoint

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".psd"}
DEFAULT_SETTINGS = {"reading_order": "vertical_rl", "format": "png", "white_background": False,
                    "margin_percent": 10, "use_output_dpi": False, "dpi": 300,
                    "allow_missing_dpi": False, "fallback_dpi": 300}
SEGMENTATION_ADJUSTMENTS = ("projection_gap_scale", "fragment_gap_scale", "minimum_ink_scale")


class CharacterCancelled(Exception):
    pass


def page_files(directory: Path) -> list[Path]:
    return sorted((p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
                  key=lambda p: p.name.casefold())


def fingerprint(path: Path) -> dict:
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def source_key(path: Path) -> str:
    return hashlib.sha256(str(path.resolve()).casefold().encode("utf-8")).hexdigest()[:24]


def record_path(root: Path, source: Path) -> Path:
    return root / ".imagelab-review" / f"{source_key(source)}.json"


def save_record(root: Path, record: dict) -> None:
    path = record_path(root, Path(record["source"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_record(root: Path, source: Path) -> dict | None:
    path = record_path(root, source)
    if not path.exists():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("version") != 1 or record.get("fingerprint") != fingerprint(source):
        return None
    if str(source.resolve()).casefold() != str(record.get("source", "")).casefold():
        return None
    return record


def regions_from_record(record: dict) -> list[CharacterRegion]:
    keys = {item.name for item in fields(CharacterRegion)}
    return [CharacterRegion(**{k: v for k, v in item.items() if k in keys}) for item in record["regions"]]


def source_resolution(source: Path) -> tuple[tuple[float, float], bool]:
    dpi = read_dpi(source, fallback=float("nan"))
    missing = not all(math.isfinite(v) and v > 0 for v in dpi)
    return ((300.0, 300.0) if missing else dpi), missing


def needs_resegmentation(record: dict | None, size: tuple[int, int] | list[int]) -> bool:
    """查找仍使用旧版自动边界的记录。"""
    if not record or record.get("segmentation_version", 1) >= SEGMENTATION_VERSION:
        return False
    width, height = size
    order = record.get("reading_order", "vertical_rl")
    return is_long_page(width, height, order) or any(
        region.get("boundary_mode") == "polygon" and not region.get("boundary_edited")
        for region in record["regions"])


def segment_page_regions(image, reading_order, implementation=None, segmentation_params=None):
    """从透明度或灰度分析图生成字框，保留输入图像。"""
    task_checkpoint("准备分字掩膜", 图片尺寸=image.size)
    with image.getchannel("A") as channel:
        mask = np.asarray(channel)
    if np.all(mask == 255):
        with image.convert("L") as gray:
            mask = np.where(np.asarray(gray) < 245, 255, 0).astype(np.uint8)
    segment = implementation.segment_characters if implementation else segment_characters
    options = {key: segmentation_params[key] for key in SEGMENTATION_ADJUSTMENTS
               if segmentation_params is not None and key in segmentation_params}
    task_checkpoint("进入分字计算", 实现=getattr(segment, "__module__", ""), 阅读顺序=reading_order, 分字参数=options)
    regions = segment(mask, reading_order, **options)
    task_checkpoint("分字计算返回", 字框数=len(regions) if regions is not None else 0)
    return regions


def analyze_page(source: Path, reading_order: str, progress=None, cancelled=lambda: False,
                 implementation=None, ocr_threshold=.50, *, segmentation_params=None,
                 ocr_model_id=DEFAULT_MODEL, keep_low_candidates=False) -> tuple[Image.Image, dict]:
    started = time.perf_counter()

    def report(value, message):
        if cancelled():
            raise CharacterCancelled()
        if progress:
            progress(value, message)

    image = None
    try:
        initial_fingerprint = fingerprint(source)
        report(2, "读取输入图片，不重新去背景")
        task_checkpoint("读取单字提取输入", 图片=source)
        image = read_text_image(source)
        dpi, missing = source_resolution(source)
        report(12, "分析单字区域")
        recognize = implementation.recognize_regions if implementation else recognize_regions
        crop_region = implementation.crop_character if implementation else crop_character
        effective_image = implementation.effective_character_image if implementation else effective_character_image
        regions = segment_page_regions(image, reading_order, implementation, segmentation_params)
        task_checkpoint("开始文字识别", 模型=ocr_model_id, 字框数=len(regions))
        ocr_started = time.perf_counter()
        if keep_low_candidates:
            recognize_for_review(image, regions, ocr_threshold,
                                 lambda v, m: report(20 + int(v * .65), m), ocr_model_id, recognize)
        else:
            recognize_with_model(image, regions, ocr_threshold, lambda v, m: report(20 + int(v * .65), m),
                                 model_id=ocr_model_id, default_recognize=recognize)
        model_name = model_info(ocr_model_id).name
        task_checkpoint("文字识别返回", 模型=model_name)
        write_timing("文字识别", source, time.perf_counter() - ocr_started, algorithm=model_name)
        for region in regions:
            with crop_region(image, region, 0) as crop:
                effective, uncertain = effective_image(crop)
                effective.close()
                region.needs_review |= uncertain
        report(90, "生成单字校对记录")
        if fingerprint(source) != initial_fingerprint:
            raise ValueError("识别期间输入图片已改变，请重新分析。")
        record = {"version": 1, "source": str(source.resolve()), "fingerprint": initial_fingerprint,
                  "size": list(image.size), "dpi": list(dpi), "dpi_missing": missing,
                  "reading_order": reading_order, "segmentation_version":
                      implementation.SEGMENTATION_VERSION if implementation else SEGMENTATION_VERSION,
                  "ocr_model": model_name, "ocr_model_id": ocr_model_id,
                  "regions": [asdict(r) for r in regions],
                  "exports": {}, "analysis_seconds": round(time.perf_counter() - started, 3)}
        return image, record
    except BaseException:
        if image is not None:
            image.close()
        raise


def recognize_for_review(image, regions, threshold, report, model_id=DEFAULT_MODEL,
                         recognize=recognize_regions):
    """保留低置信候选供人工核对，同时维持原有的确认状态语义。"""
    for region in regions:
        region.label, region.status = "未识别", "待校对"
        region.recognition_score = 0.0
        region.manually_reviewed = False
    recognize_with_model(image, regions, 0.0, report, model_id=model_id, default_recognize=recognize)
    for region in regions:
        if region.label == "未识别" or region.recognition_score < threshold:
            region.status = "待校对"
        region.ocr_pending = False


def refresh_record_geometry(image: Image.Image, record: dict) -> dict:
    """
    更新旧校对记录的边界，保留已识别的文字、确认状态和区域标识。
    新版分割仅提供字框和自动多边形。
    """
    if image.mode == "RGBA":
        with image.getchannel("A") as channel:
            alpha = np.asarray(channel)
    else:
        with image.convert("RGBA") as rgba, rgba.getchannel("A") as channel:
            alpha = np.asarray(channel)
    if np.all(alpha == 255):
        with image.convert("L") as gray:
            alpha = np.where(np.asarray(gray) < 245, 255, 0).astype(np.uint8)
    current = segment_characters(alpha, record.get("reading_order", "vertical_rl"))
    previous = regions_from_record(record)

    def intersection_over_union(first, second):
        width = max(0, min(first.x + first.width, second.x + second.width) - max(first.x, second.x))
        height = max(0, min(first.y + first.height, second.y + second.height) - max(first.y, second.y))
        overlap = width * height
        return overlap / (first.area + second.area - overlap) if overlap else 0.

    # 只更新归属明确的空间匹配。
    # 用户可调整顺序、合并或删除字框，因此识别记录须按空间位置匹配。
    matches = {}
    competing = set()
    for index, old in enumerate(previous):
        options = [new_index for new_index, new in enumerate(current)
                   if intersection_over_union(old, new) > .5]
        if len(options) == 1:
            new_index = options[0]
            if new_index in matches:
                competing.add(new_index)
            matches[new_index] = index
    changed = False
    for new_index, old_index in matches.items():
        old, new = previous[old_index], current[new_index]
        if new_index in competing or old.boundary_edited:
            continue
        old.needs_review |= new.needs_review
        if new.boundary_mode != "polygon" and (new.needs_review or old.boundary_mode != "polygon"):
            continue
        geometry = ("x", "y", "width", "height", "boundary_mode", "polygon")
        for key in geometry:
            value = getattr(new, key)
            if value != getattr(old, key):
                changed = True
                setattr(old, key, value)

    record["regions"] = [asdict(region) for region in previous]
    record["segmentation_version"] = SEGMENTATION_VERSION
    if changed:
        record["thumbnail_version"] = 0
        record["thumbnail_boxes"] = {}
        record["pending_export"] = bool(record.get("exports"))
    return record


def _owned(path: Path, entry: dict) -> bool:
    return path.is_file() and entry.get("file_fingerprint") == fingerprint(path)


def _resolutions(record: dict, config: dict):
    source_dpi = tuple(record["dpi"])
    if record.get("dpi_missing"):
        if not config["allow_missing_dpi"]:
            raise ValueError("输入图片缺少有效 DPI，请勾选“缺失 DPI 时使用指定值”并设置分辨率。")
        source_dpi = (float(config["fallback_dpi"]),) * 2
    output_dpi = (float(config["dpi"]),) * 2 if config["use_output_dpi"] else source_dpi
    if any(not math.isfinite(v) or v <= 0 for v in (*source_dpi, *output_dpi)):
        raise ValueError("图片分辨率必须为有效正数。")
    return source_dpi, output_dpi


def _crop_algorithm(record):
    binding = record.get("algorithm_binding")
    if not binding:
        return None
    from .library_project import bound_algorithm
    return bound_algorithm("characters", binding)


def _recipe(record, region, config, name):
    source_dpi, output_dpi = _resolutions(record, config)
    fmt = normalize_format(config["format"])
    recipe = {"box": [region.x, region.y, region.width, region.height],
              "boundary_mode": region.boundary_mode,
              "polygon": region.polygon,
              "source": record["fingerprint"], "margin": config["margin_percent"],
              "source_dpi": source_dpi, "output_dpi": output_dpi,
              "format": fmt, "white": config["white_background"],
              "crop_version": (record.get("algorithm_binding") or CHARACTER_CROP_VERSION)}
    if fmt == "psd" or fmt == "tif" and config["white_background"]:
        recipe["layer_name"] = Path(name).stem
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()


def _export_config(record, settings):
    config = {**DEFAULT_SETTINGS, **settings}
    binding = record.get("algorithm_binding")
    if binding:
        config["margin_percent"] = binding["params"].get("margin_percent", 10)
    return config


def needs_export_pixels(record: dict, root: Path, settings: dict, only_uids: set[str] | None = None) -> bool:
    """批量任务再次运行时，无需解码整页即可检查文件是否仍可复用。"""
    config = _export_config(record, settings)
    _resolutions(record, config)
    source = Path(record["source"])
    for i, region in enumerate(regions_from_record(record), 1):
        if only_uids is not None and region.uid not in only_uids:
            continue
        name = f"{safe_label(region.label)}-{source.stem}-{i:03d}.{normalize_format(config['format'])}"
        previous = record.get("exports", {}).get(region.uid, {})
        if (previous.get("recipe") != _recipe(record, region, config, name)
                or not _owned(root / source.stem / previous.get("name", "__missing__"), previous)):
            return True
    return False


def sync_exports(image: Image.Image | None, record: dict, root: Path, settings: dict,
                 include_pending: bool = True, progress=None, cancelled=lambda: False,
                 overwrite: bool = False, only_uids: set[str] | None = None) -> list[Path]:
    """
    暂存修改的字形，提交后清理已废弃的自有文件。
    只修改名称时沿用原始图像内容。
    覆盖外部文件或被外部修改的文件须明确确认。
    筛选保留原序号。
    """
    config = _export_config(record, settings)
    source = Path(record["source"])
    if record["fingerprint"] != fingerprint(source):
        raise ValueError("输入图片已改变，请重新分字后再导出，避免使用过期字框。")
    source_dpi, output_dpi = _resolutions(record, config)
    fmt = normalize_format(config["format"])
    folder = root / source.stem
    folder.mkdir(parents=True, exist_ok=True)
    old_exports = record.get("exports", {})
    owned = {e["name"] for e in old_exports.values() if _owned(folder / e["name"], e)}
    regions = regions_from_record(record)
    implementation = _crop_algorithm(record)
    crop_region = implementation.crop_character if implementation else crop_character
    trim_region = implementation.trim_character_transparency if implementation else trim_character_transparency
    # 保存校对时也更新已导出的待校对字形，避免导出目录遗留旧文件。
    # 导出范围只限制新增项。
    selected = [(i, r) for i, r in enumerate(regions, 1)
                if (only_uids is None or r.uid in only_uids)
                and (include_pending or r.status == "已确认" or r.uid in old_exports)]
    planned = [(i, r, f"{safe_label(r.label)}-{source.stem}-{i:03d}.{fmt}") for i, r in selected]
    for _, _, name in planned:
        path = folder / name
        if path.resolve() == source.resolve():
            raise ValueError("单字导出路径不能覆盖输入图片。")
        if path.exists() and name not in owned and not overwrite:
            raise FileExistsError(f"目标文件已存在或被外部修改，请确认覆盖：{path}")
    def check():
        if cancelled():
            raise CharacterCancelled()
    output, new_exports, staged = [], dict(old_exports), []
    with tempfile.TemporaryDirectory(prefix=".imagelab-export-", dir=folder) as temporary:
        for done, (i, region, name) in enumerate(planned, 1):
            check()
            path = folder / name
            digest = _recipe(record, region, config, name)
            previous = old_exports.get(region.uid, {})
            old_path = folder / previous.get("name", "__missing__")
            unchanged = previous.get("recipe") == digest and _owned(old_path, previous)
            if unchanged and previous["name"] == name:
                new_exports[region.uid] = previous
            else:
                staged_path = Path(temporary) / name
                if unchanged:
                    # 在提交前复制到暂存区，避免互换名称或重新编号时覆盖其他字形的源文件。
                    import shutil
                    shutil.copyfile(old_path, staged_path)
                else:
                    if image is None:
                        raise ValueError("图片像素尚未载入，无法生成修改后的单字。")
                    with crop_region(image, region, 0) as crop:
                        trimmed = trim_region(crop, config["margin_percent"])
                    try:
                        size = (max(1, round(trimmed.width * output_dpi[0] / source_dpi[0])),
                                max(1, round(trimmed.height * output_dpi[1] / source_dpi[1])))
                        if size != trimmed.size:
                            resized = trimmed.resize(size, Image.Resampling.LANCZOS)
                            trimmed.close()
                            trimmed = resized
                        export_image(trimmed, staged_path, fmt, config["white_background"], output_dpi)
                    finally:
                        trimmed.close()
                staged.append((staged_path, path))
                new_exports[region.uid] = {"name": name, "recipe": digest}
            output.append(path)
            if progress:
                progress(int(done * 100 / max(1, len(planned))), f"导出单字 {done}/{len(planned)}")
        check()
        if fingerprint(source) != record["fingerprint"]:
            raise ValueError("导出期间输入图片已改变，尚未覆盖现有单字文件，请重新分析。")
        # 开始提交后，即使收到取消请求，也要完成该次提交。
        for staged_path, path in staged:
            staged_path.replace(path)
        selected_ids = {r.uid for _, r in selected}
        valid_ids = {r.uid for r in regions}
        new_exports = {uid: entry for uid, entry in new_exports.items()
                       if uid in valid_ids or only_uids is not None and uid not in only_uids}
        live_names = {e["name"] for e in new_exports.values()}
        for uid, previous in old_exports.items():
            if only_uids is not None and uid not in only_uids:
                continue
            if uid not in valid_ids or uid in selected_ids:
                old_path = folder / previous["name"]
                if previous["name"] not in live_names and _owned(old_path, previous):
                    old_path.unlink()
        for _, region, name in planned:
            new_exports[region.uid]["file_fingerprint"] = fingerprint(folder / name)
        record["exports"] = new_exports
        record["export_settings"] = config
        save_record(root, record)
    return output


def write_thumbnails(image: Image.Image, record: dict, root: Path, cancelled=lambda: False,
                     *, reuse=False, changed_uids=()) -> None:
    folder = root / ".imagelab-review" / "thumbs" / source_key(Path(record["source"]))
    folder.mkdir(parents=True, exist_ok=True)
    boxes = {}
    details = {region["uid"]: region for region in record["regions"]}
    implementation = _crop_algorithm(record)
    crop_region = implementation.crop_character if implementation else crop_character
    trim_region = implementation.trim_character_transparency if implementation else trim_character_transparency
    for region in regions_from_record(record):
        if cancelled():
            raise CharacterCancelled()
        box = [region.x, region.y, region.width, region.height]
        path = folder / f"{region.uid}.png"
        if (reuse and record.get("thumbnail_version") == CHARACTER_CROP_VERSION
                and region.uid not in changed_uids and record.get("thumbnail_boxes", {}).get(region.uid) == box
                and path.is_file()):
            boxes[region.uid] = box
            continue
        with crop_region(image, region, 0) as crop:
            trimmed = trim_region(crop, _export_config(record, {})["margin_percent"],
                review_callback=lambda uncertain, uid=region.uid:
                    details[uid].__setitem__("needs_review", details[uid].get("needs_review", False) or uncertain))
        try:
            trimmed.thumbnail((88, 88), Image.Resampling.LANCZOS)
            trimmed.save(path)
            boxes[region.uid] = box
        finally:
            trimmed.close()
    record["thumbnail_boxes"] = boxes
    record["thumbnail_version"] = CHARACTER_CROP_VERSION


def thumbnail_path(root: Path, source: Path, uid: str) -> Path:
    return root / ".imagelab-review" / "thumbs" / source_key(source) / f"{uid}.png"
