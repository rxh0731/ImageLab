"""识别模型目录与所有字库共用的按需运行入口。"""
from dataclasses import dataclass
from threading import Lock

from . import ocr


@dataclass(frozen=True)
class OCRModel:
    name: str
    sha256: str
    backend: str = "onnx"


DEFAULT_MODEL = "pp-ocrv6-medium"
VL_MODEL = "paddleocr-vl-1.6"
MODELS = {
    DEFAULT_MODEL: OCRModel(ocr.MODEL_NAME, ocr.MODEL_SHA256),
    "pp-ocrv5-server": OCRModel("PP-OCRv5 Server", "e09385400eaaaef34ceff54aeb7c4f0f1fe014c27fa8b9905d4709b65746562a"),
    VL_MODEL: OCRModel("PaddleOCR-VL-1.6", "85a479d506a11e724e7285d395c551be69f41dbc16b6342d3cacfb189aed71db", "vl"),
    "pp-ocrv6-small": OCRModel("PP-OCRv6 Small", "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884"),
    "paddleocr-vl-1.8": OCRModel("PaddleOCR-VL-1.8", "f81de9c1db9fa5efcc0e7b330ae139303293706c071bbaeea2b0e8cd21c66b61", "vl"),
    "tongguocr": OCRModel("TongGuOCR", "5c7ddcebdd801c4c8db022b9791a85ef69f1db2e0ed673fce3d5e7f5f71ee3e5", "vl"),
    "hunyuanocr-1.5": OCRModel("HunyuanOCR 1.5", "632a1e082c4dd5a3284cf1ffcdba2fdaa06f435762c58c2f34aff0f3bd6c0249", "vl"),
}
_ONNX_FILES = {"pp-ocrv5-server": "PP-OCRv5/rec/ch_PP-OCRv5_rec_server.onnx",
               "pp-ocrv6-small": "PP-OCRv6/rec/PP-OCRv6_rec_small.onnx"}
_lock = Lock()
_engines = {}
_active_vl = None


def model_info(model_id):
    try:
        return MODELS[model_id]
    except KeyError as exc:
        raise ValueError(f"找不到文字识别模型：{model_id}") from exc


def pipeline_info(model_id=DEFAULT_MODEL):
    """独立记录识别流程与模型版本，不依附于分字算法。"""
    from .ocr_pipeline import PIPELINE_VERSION
    model = model_info(model_id)
    return {"version": PIPELINE_VERSION, "model_id": model_id, "model_sha256": model.sha256,
            "preprocessing": "rgba-1024-margin10-v1", "retry": model.backend == "onnx",
            **({"adapter_version": 2, "inference": "cpu-float32-greedy-384-max12"}
               if model.backend == "vl" else {})}


def get_engine(model_id=DEFAULT_MODEL, progress_callback=None):
    """按模型复用运行实例，所有字库共用同一入口。"""
    global _active_vl
    model = model_info(model_id)
    if model_id == DEFAULT_MODEL:
        return ocr.get_recognizer(progress_callback)

    def report(value, message):
        if progress_callback:
            progress_callback(value, message)

    with _lock:
        engine = _engines.get(model_id)
        if engine is None:
            if model.backend == "vl":
                from .ocr_vl import VLRecognizer
                # 切换大模型时释放旧运行实例，避免多份权重长期占用内存。
                if _active_vl is not None:
                    _engines.pop(_active_vl, None)
                    _active_vl = None
                engine = VLRecognizer(model.sha256, report, model_id=model_id)
                _active_vl = model_id
            else:
                relative = _ONNX_FILES[model_id]
                filename = relative.rsplit("/", 1)[-1]
                url = ocr.MODEL_URL.split("/onnx/")[0] + "/onnx/" + relative
                path = ocr.ensure_model_asset(ocr.MODEL_PATH.with_name(filename), model.sha256, url, report)
                report(96, f"正在加载 {model.name}")
                engine = ocr.CharacterRecognizer(path, model_name=model.name, model_sha256=model.sha256)
            _engines[model_id] = engine

    return engine


def recognize_regions(image, regions, min_score, progress_callback=None, *, model_id=DEFAULT_MODEL,
                      glyph_paths=None):
    """统一调度识别流程；分字算法仅提供字框，不选择识别实现。"""
    model = model_info(model_id)
    if not regions:
        return True
    from .ocr_pipeline import recognize_regions as recognize
    return recognize(image, regions, min_score=min_score, progress_callback=progress_callback,
                     engine_factory=lambda report: get_engine(model_id, report),
                     model_name=model.name, retry_low_confidence=model.backend == "onnx",
                     **({"glyph_paths": glyph_paths} if glyph_paths is not None else {}))
