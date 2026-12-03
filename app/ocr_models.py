"""识别模型目录与按需运行入口。"""
from dataclasses import dataclass
from threading import Lock

from . import ocr


@dataclass(frozen=True)
class OCRModel:
    name: str
    sha256: str


DEFAULT_MODEL = "pp-ocrv6-medium"
VL_MODEL = "paddleocr-vl-1.6"
MODELS = {
    DEFAULT_MODEL: OCRModel(ocr.MODEL_NAME, ocr.MODEL_SHA256),
    "pp-ocrv5-server": OCRModel("PP-OCRv5 Server", "e09385400eaaaef34ceff54aeb7c4f0f1fe014c27fa8b9905d4709b65746562a"),
    VL_MODEL: OCRModel("PaddleOCR-VL-1.6", "85a479d506a11e724e7285d395c551be69f41dbc16b6342d3cacfb189aed71db"),
}
_lock = Lock()
_engines = {}


def model_info(model_id):
    try:
        return MODELS[model_id]
    except KeyError as exc:
        raise ValueError(f"找不到文字识别模型：{model_id}") from exc


def recognize_regions(image, regions, min_score, progress_callback, *, model_id=DEFAULT_MODEL, default_recognize):
    """按所选模型识别已有字框，沿用原有结果格式。"""
    model = model_info(model_id)
    if model_id == DEFAULT_MODEL:
        return default_recognize(image, regions, min_score=min_score, progress_callback=progress_callback)
    if not regions:
        return True

    def report(value, message):
        if progress_callback:
            progress_callback(value, message)

    with _lock:
        engine = _engines.get(model_id)
        if engine is None:
            setup_progress = lambda value, message: report(int(value * .18), message)
            if model_id == VL_MODEL:
                from .ocr_vl import VLRecognizer
                engine = VLRecognizer(model.sha256, setup_progress)
            else:
                filename = "ch_PP-OCRv5_rec_server.onnx"
                url = ocr.MODEL_URL.split("/onnx/")[0] + f"/onnx/PP-OCRv5/rec/{filename}"
                path = ocr.ensure_model_asset(ocr.MODEL_PATH.with_name(filename), model.sha256, url, setup_progress)
                report(17, f"正在加载 {model.name}")
                engine = ocr.CharacterRecognizer(path, model_name=model.name, model_sha256=model.sha256)
            _engines[model_id] = engine

    from .segmentation import recognize_regions as recognize
    return recognize(image, regions, min_score=min_score, progress_callback=progress_callback,
                     engine=engine, model_name=model.name, retry_low_confidence=model_id != VL_MODEL)
