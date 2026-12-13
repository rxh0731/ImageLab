"""摩诃般若白底扫描专用抠图，保持文字的原始墨色与像素尺寸。"""
from pathlib import Path
import warnings

from PIL import Image, ImageChops

from .exporting import export_image, output_path, read_dpi


SUPPORTS_RESULT_SINK = True


def process_image(source, output_dir, image_type, mode, keep_faint, params=None,
                  preview_dir=None, progress_callback=None, generate_preview=True, output_format="tif",
                  white_background=False, overwrite_output=True, preview_alpha=False, *,
                  result_sink=None, preview_composite_first=False):
    """对白底扫描使用亮度掩膜，不平滑、不填洞，也不改变保留像素的颜色。"""
    source, output_dir = Path(source), Path(output_dir)
    target = output_path(output_dir, source.stem, output_format)
    if source.resolve() == target.resolve():
        raise ValueError("输出图片与原图路径相同，请选择其他输出目录，以免覆盖原图。")

    def report(value, message):
        if progress_callback:
            progress_callback(value, message)

    params = params or {}
    report(5, "读取白底扫描")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        source_dpi = read_dpi(source)
        with Image.open(source) as original:
            original_size = original.size
            with original.convert("L") as gray:
                limit = {"conservative": 246, "balanced": 234, "strong": 214}.get(mode, 246)
                limit = max(30, min(254, limit + (4 if keep_faint else 0) + int(params.get("threshold_bias", 0))))
                report(35, "区分白色纸面与原始墨迹")
                alpha = gray.point([255 if i <= limit else 0 for i in range(256)])
            result = original.convert("RGBA")
            if "A" in original.getbands() or "transparency" in original.info:
                with result.getchannel("A") as existing, ImageChops.darker(existing, alpha) as combined:
                    result.putalpha(combined)
            else:
                result.putalpha(alpha)
            alpha.close()
    dpi = source_dpi
    preview = None
    try:
        result.info.clear()
        if params.get("use_output_dpi") and "dpi" in params:
            dpi = (max(72., min(2400., float(params["dpi"]))),) * 2
            size = tuple(max(1, round(pixels * new / old)) for pixels, new, old in zip(original_size, dpi, source_dpi))
            if size != result.size:
                resized = result.resize(size, Image.Resampling.LANCZOS)
                result.close()
                result = resized
        width, height = result.size
        report(78, "保存透明文字图")
        if result_sink is not None:
            result_sink(result, dpi)
        else:
            export_image(result, target, output_format, white_background, dpi, overwrite=overwrite_output,
                         progress_callback=lambda value, message: report(78 + int(value * .16), message))
        if generate_preview:
            report(96, "生成预览")
            preview_root = preview_dir or (output_dir.parent / ".imagelab_previews" / output_dir.name)
            preview_root.mkdir(parents=True, exist_ok=True)
            preview = preview_root / f"{source.stem}_preview.png"
            scale = min(1., 6000 / max(result.size))
            with result.resize(tuple(max(1, round(size * scale)) for size in result.size),
                               Image.Resampling.LANCZOS) as reduced:
                if preview_alpha:
                    reduced.save(preview, compress_level=3)
                else:
                    with Image.new("RGB", reduced.size, "white") as display, reduced.getchannel("A") as ink:
                        display.paste(reduced, mask=ink)
                        display.save(preview, compress_level=3)
    finally:
        result.close()
    report(100, "处理完成")
    x_scale, y_scale = (new / old for new, old in zip(dpi, source_dpi))
    return {"enhanced": target.name, "layered_tif": target.name, "transparent": target.name,
            "enhanced_preview": str(preview or target), "preview_path": str(preview or target),
            "dpi": dpi[0], "dpi_x": dpi[0], "dpi_y": dpi[1], "width": width, "height": height,
            "original_width": original_size[0], "original_height": original_size[1],
            "source_dpi": source_dpi[0], "source_dpi_x": source_dpi[0], "source_dpi_y": source_dpi[1],
            "resample_factor": x_scale if abs(x_scale - y_scale) < 1e-9 else None,
            "resample_factor_x": x_scale, "resample_factor_y": y_scale,
            "used_output_dpi": bool(params.get("use_output_dpi") and "dpi" in params)}
