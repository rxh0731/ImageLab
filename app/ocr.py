"""
通过 ONNX Runtime 离线运行经过校验的 PP-OCRv6 字形识别。
模型采用 RapidAI 发布的 PaddlePaddle PP-OCRv6 Medium ONNX 转换版。
输入归一化和 CTC 解码沿用 PaddleOCR 与 RapidOCR 的规范，仅对临时识别裁切图进行变换。
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import math
import os
from pathlib import Path
from threading import Lock
from time import perf_counter
from urllib.request import urlopen

import cv2
import numpy as np
from PIL import Image

MODEL_NAME = "PP-OCRv6 Medium"
ENGINE_NAME = f"{MODEL_NAME} · ONNX Runtime · CPU"
MODEL_FILENAME = "PP-OCRv6_rec_medium.onnx"
MODEL_SHA256 = "eef444829dbbe18d7fea59a3f6eb75647518d2b3a9568d27c92e42940204894b"
MODEL_URL = ("https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/"
             "onnx/PP-OCRv6/rec/PP-OCRv6_rec_medium.onnx")
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "ocr" / MODEL_FILENAME
_engine = None
_engine_lock = Lock()


def _progress(callback, value: int, message: str) -> None:
    if callback:
        callback(value, message)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model(progress_callback=None) -> Path:
    """首次下载后校验模型文件并原子安装，之后可离线运行。"""
    return ensure_model_asset(MODEL_PATH, MODEL_SHA256, MODEL_URL, progress_callback)


def ensure_model_asset(path, checksum, url, progress_callback=None) -> Path:
    """校验本地模型资源，首次下载完成后原子安装。"""
    from .character_project import CharacterCancelled
    _progress(progress_callback, 0, f"正在校验 {path.name}")
    if path.is_file():
        if file_sha256(path) != checksum:
            raise RuntimeError("文字识别模型校验失败，请移走损坏的模型文件后重试：" + str(path))
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.download")
    try:
        _progress(progress_callback, 1, "首次使用正在下载文字识别模型，下载完成后可离线使用")
        with urlopen(url, timeout=60) as response, temporary.open("wb") as destination:
            total = int(response.headers.get("Content-Length", 0))
            received = 0
            previous = -1
            while chunk := response.read(1024 * 1024):
                destination.write(chunk)
                received += len(chunk)
                value = min(95, int(received * 95 / total)) if total else 1
                if value != previous:
                    _progress(progress_callback, value,
                              f"正在下载识别模型：{received / 1048576:.1f} MB")
                    previous = value
        if file_sha256(temporary) != checksum:
            raise RuntimeError("下载的文字识别模型校验失败，请重试")
        temporary.replace(path)
    except CharacterCancelled:
        raise
    except Exception as exc:
        raise RuntimeError(f"无法准备文字识别模型：{exc}。模型路径：{path}") from exc
    finally:
        temporary.unlink(missing_ok=True)
    return path


def decode_ctc(predictions: np.ndarray, characters: list[str]) -> list[tuple[str, float]]:
    """合并相邻重复项，跳过空白标记，仅对输出字符计算平均置信度。"""
    if predictions.ndim != 3 or predictions.shape[2] != len(characters):
        raise RuntimeError("文字识别模型输出与字典不一致")
    result = []
    for sequence in predictions:
        indices = sequence.argmax(axis=1)
        selected = indices != 0
        selected[1:] &= indices[1:] != indices[:-1]
        steps = np.flatnonzero(selected)
        emitted = indices[steps]
        text = "".join(characters[int(index)] for index in emitted).strip()
        # 最大值已由索引确定，只读取保留下来的时间步，避免再扫描整个字典。
        score = float(sequence[steps, emitted].mean()) if steps.size else 0.0
        result.append((text, score))
    return result


def is_single_cjk(text: str) -> bool:
    if len(text) != 1:
        return False
    value = ord(text)
    return (0x3400 <= value <= 0x4DBF or 0x4E00 <= value <= 0x9FFF
            or 0xF900 <= value <= 0xFAFF or 0x20000 <= value <= 0x323AF
            or value == 0x3007)


def prepare_saved_character(path, mode="square"):
    """读取已提取的单字，沿用统一识别预处理和多轮复核。"""
    from .exporting import read_text_image
    from .segmentation import CharacterRegion
    with read_text_image(path) as glyph:
        return prepare_character(glyph, CharacterRegion(0, 0, glyph.width, glyph.height), mode)


def prepare_character(image: Image.Image, region, mode: str = "square") -> np.ndarray | None:
    """生成 BGR 格式的正向识别副本，并按比例留白。"""
    from .segmentation import crop_character

    crop = crop_character(image, region, 0)
    alpha = crop.getchannel("A")
    bounds = alpha.getbbox()
    alpha.close()
    if bounds is None:
        crop.close()
        return None
    if mode != "cell":
        trimmed = crop.crop(bounds)
        crop.close()
        crop = trimmed
    # 合成前仅缩小识别副本，限制超大原图的工作内存，同时保持宽高比例和墨色。
    crop.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    margin = max(2, round(max(crop.size) * 0.10))
    size = ((max(crop.size) + 2 * margin,) * 2 if mode == "square"
            else (crop.width + 2 * margin, crop.height + 2 * margin))
    canvas = Image.new("RGB", size, "white")
    alpha = crop.getchannel("A")
    canvas.paste(crop, ((size[0] - crop.width) // 2, (size[1] - crop.height) // 2), alpha)
    alpha.close()
    crop.close()
    bgr = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
    canvas.close()
    return bgr


class CharacterRecognizer:
    # CPU 批量推理在不改变输入和解码规则的情况下减少模型调用次数。
    batch_size = 8
    prediction_cache_limit = 1024
    model_name = MODEL_NAME
    model_sha256 = MODEL_SHA256

    def __init__(self, model_path: Path, *, model_name=MODEL_NAME, model_sha256=MODEL_SHA256) -> None:
        import onnxruntime as ort
        options = ort.SessionOptions()
        is_v6_medium = model_sha256 == MODEL_SHA256
        options.intra_op_num_threads = min(8 if is_v6_medium else 4, os.cpu_count() or 1)
        self.inference_threads = options.intra_op_num_threads
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self.model_name = model_name
        self.model_sha256 = model_sha256
        self.session = ort.InferenceSession(str(model_path), sess_options=options,
                                           providers=["CPUExecutionProvider"])
        self.model_path = model_path
        self.runtime_version = ort.__version__
        self.lock = Lock()
        if is_v6_medium:
            # 仅缓存识别文字与置信度，保留约两千字大页及其复核结果，不缓存像素。
            self.prediction_cache_limit = 8192
        self._prediction_cache = OrderedDict()
        self._prediction_cache_hits = 0
        from .ocr_cache import OCRDiskCache
        self._disk_cache = OCRDiskCache(
            Path(__file__).resolve().parent.parent / ".preview_cache" / "ocr-results.sqlite3",
            (model_sha256, self.runtime_version, self.inference_threads, "bgr48-ctc-v2"))
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        dictionary = self.session.get_modelmeta().custom_metadata_map.get("character", "")
        if (len(inputs) != 1 or len(inputs[0].shape) != 4
                or inputs[0].shape[1:3] != [3, 48] or not dictionary or len(outputs) != 1):
            raise RuntimeError("文字识别模型输入格式或内置字典不正确")
        self.characters = ["blank"] + dictionary.splitlines() + [" "]
        if outputs[0].shape[-1] != len(self.characters):
            raise RuntimeError("文字识别模型与字典不匹配")
        self.input_name = inputs[0].name

    def recognize(self, images: list[np.ndarray]) -> list[tuple[str, float]]:
        result = []
        for start in range(0, len(images), self.batch_size):
            batch = images[start:start + self.batch_size]
            widths = [max(1, math.ceil(48 * im.shape[1] / im.shape[0])) for im in batch]
            # 遵循官方的 3×48×320 输入预处理和零填充方式。
            # 动态宽度使长横笔画保持原比例。
            width = max(320, max(widths))
            normalized = np.zeros((len(batch), 3, 48, width), np.float32)
            for index, (img, resized_width) in enumerate(zip(batch, widths)):
                resized = cv2.resize(img, (resized_width, 48))
                target = normalized[index, :, :, :resized_width]
                target[:] = resized.transpose(2, 0, 1)
                target /= 127.5
                target -= 1.0
            try:
                with self.lock:
                    # 完整批次共同决定缓存身份，防止更换同批其他字后混用旧结果。
                    batch_digest = hashlib.sha256(memoryview(normalized)).digest()
                    keys = [(normalized.shape, batch_digest, index) for index in range(len(batch))]
                    cached = [self._prediction_cache.get(key) for key in keys]
                    disk = getattr(self, "_disk_cache", None)
                    if not all(value is not None for value in cached) and disk is not None:
                        restored = disk.get(batch_digest, normalized.shape)
                        if restored is not None:
                            cached = restored
                    if all(value is not None for value in cached):
                        decoded = cached
                        self._prediction_cache_hits += len(batch)
                    else:
                        from .diagnostics import task_checkpoint
                        started = perf_counter()
                        predictions = self.session.run(None, {self.input_name: normalized})[0]
                        inference_seconds = perf_counter() - started
                        started = perf_counter()
                        decoded = decode_ctc(predictions, self.characters)
                        if len(decoded) != len(batch):
                            raise RuntimeError("文字识别引擎返回的结果数量不正确")
                        task_checkpoint("识别模型批次完成", 模型=self.model_name, 输入尺寸=normalized.shape,
                                        推理耗时秒=round(inference_seconds, 4),
                                        解码耗时秒=round(perf_counter() - started, 4))
                        if disk is not None:
                            disk.put(batch_digest, normalized.shape, decoded)
                    if all(math.isfinite(item[1]) for item in decoded):
                        for key, value in zip(keys, decoded):
                            self._prediction_cache[key] = value
                    for key in keys:
                        if key in self._prediction_cache:
                            self._prediction_cache.move_to_end(key)
                    while len(self._prediction_cache) > self.prediction_cache_limit:
                        self._prediction_cache.popitem(last=False)
                result.extend(decoded)
            except Exception as exc:
                raise RuntimeError(f"{self.model_name} 文字识别失败：{exc}") from exc
        return result

    def clear_prediction_cache(self):
        with self.lock:
            self._prediction_cache.clear()
            self._prediction_cache_hits = 0

    def prediction_cache_info(self):
        with self.lock:
            return {"entries": len(self._prediction_cache), "hits": self._prediction_cache_hits}

    def info(self) -> dict:
        return {"engine": f"{self.model_name} · ONNX Runtime · CPU", "model_path": str(self.model_path),
                "sha256": self.model_sha256, "dictionary_size": len(self.characters) - 2,
                "runtime_version": self.runtime_version,
                "inference_threads": self.inference_threads,
                "providers": self.session.get_providers()}


def get_recognizer(progress_callback=None) -> CharacterRecognizer:
    global _engine
    with _engine_lock:
        if _engine is None:
            path = ensure_model(progress_callback)
            _progress(progress_callback, 96, f"正在加载 {MODEL_NAME} 识别模型")
            try:
                _engine = CharacterRecognizer(path)
            except Exception as exc:
                raise RuntimeError(f"无法加载文字识别引擎：{exc}") from exc
    _progress(progress_callback, 100, f"已加载 {ENGINE_NAME}")
    return _engine


if __name__ == "__main__":
    try:
        engine = get_recognizer(lambda value, message: print(f"{value}% {message}", flush=True))
        print(json.dumps(engine.info(), ensure_ascii=False, indent=2))
    except Exception as error:
        raise SystemExit(str(error))
