"""在本机使用视觉语言模型识别单字裁切图。"""
import importlib
from importlib.util import find_spec
import math
import os
import re
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryFile
from threading import Lock

from PIL import Image

from .ocr import MODEL_PATH, ensure_model_asset, is_single_cjk
from .ocr_model_assets import VISION_ASSETS

_ARTIFACT_URL = ("https://www.modelscope.cn/api/v1/models/PaddlePaddle/PaddleOCR-VL-1.6/"
                 "repo?Revision=master&FilePath=")
_CONFIG_DIGESTS = {
    "config.json": "ce7f4565f8b1db78532ad5d1b9ebe55c2139d49bd4cb04778b580a08a598f171",
    "generation_config.json": "a6701d78ab3b4d972307cdec3b69d4c13f46e0d5140514f50ab7d84259324b94",
    "preprocessor_config.json": "111872ab1e8bb7fd040ac5087bfced7ab8f011f02139b088cba294964c3b1d0e",
    "processor_config.json": "1568858960a9760c54431dae693a6152e601ff55cdf6d2eab97a4a99958faea0",
    "tokenizer.json": "c8a215a59183d0d0781adc33bacd3ce6162716f7fd568fb30234a74d69803a7d",
    "tokenizer_config.json": "1f979337347cc0cb72a6282d8a23ed183539aa81a87a906f022aee2bab83c7c5",
    "chat_template.jinja": "2f27812dab7f333e471884e0c803d807f11953d5453140dfb1aaba234f872bc8",
    "added_tokens.json": "f59f889088e0fe21c523e7cf121bb6dca3b0bb148cb7159fbb4572c74dfc5644",
    "special_tokens_map.json": "d3a125c03103deb2acaf7730791bdbbf196f620e5a2213b664511ff9b4b25bab",
    "tokenizer.model": "34ef7db83df785924fb83d7b887b6e822a031c56e15cff40aaf9b982988180df",
}


def _prepare_runtime(progress, name):
    if all(find_spec(module) for module in ("torch", "transformers", "torchvision")):
        return
    requirements = Path(__file__).resolve().parent.parent / "requirements-ocr-vl.txt"
    command = [sys.executable, "-m", "pip", "--disable-pip-version-check", "install", "-r", str(requirements)]
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    progress(0, f"首次使用 {name}，正在安装本地识别运行库")
    with TemporaryFile() as logs, subprocess.Popen(command, stdout=logs, stderr=subprocess.STDOUT,
                                                    creationflags=flags) as installer:
        try:
            while installer.poll() is None:
                try:
                    installer.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    progress(0, f"正在安装 {name} 运行库")
            if installer.returncode:
                logs.seek(0, os.SEEK_END)
                logs.seek(max(0, logs.tell() - 1800))
                detail = logs.read().decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"{name} 运行库安装失败。{detail}")
        finally:
            if installer.poll() is None:
                installer.terminate()
    importlib.invalidate_caches()


def single_character_output(text, model_id):
    """仅清理模型约定的版式标记，拒绝多字、解释性输出和任意猜选。"""
    text = text.strip()
    if model_id == "tongguocr":
        directions = {"left", "right", "far_left", "far_right", "up", "down", "far_up", "far_down"}
        text = re.sub(r"<([^<>]+)>", lambda match: "" if all(
            part in directions for part in match[1].split("|")) else match[0], text).strip()
    if model_id == "hunyuanocr-1.5":
        text = re.sub(r"^#{1,6}\s+", "", text).strip()
        for marker in ("**", "__", "*"):
            if text.startswith(marker) and text.endswith(marker) and len(text) > len(marker) * 2:
                text = text[len(marker):-len(marker)].strip()
    return text if is_single_cjk(text) else ""


class VLRecognizer:
    """使用官方模型和处理器生成逐字识别结果。"""

    batch_size = 1

    def __init__(self, weights_digest, progress, *, model_id="paddleocr-vl-1.6"):
        from .ocr_models import model_info
        name = model_info(model_id).name
        _prepare_runtime(progress, name)
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        assets = VISION_ASSETS.get(model_id)
        self.model_id = model_id
        self.prompt = assets.prompt if assets else "OCR:"
        root = MODEL_PATH.parent / (assets.directory if assets else "PaddleOCR-VL-1.6")
        base = (f"https://huggingface.co/{assets.repository}/resolve/{assets.revision}/"
                if assets else _ARTIFACT_URL)
        for filename, digest in (assets.files if assets else _CONFIG_DIGESTS).items():
            ensure_model_asset(root / filename, digest, base + filename, lambda _, message: progress(0, message))
        filename = "model.safetensors"
        weights_url = assets.weights_source if assets and assets.weights_source else base + filename
        ensure_model_asset(root / filename, weights_digest, weights_url, progress)
        progress(96, f"正在加载 {name}，首次加载可能需要一些时间")
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(
            root, local_files_only=True, trust_remote_code=False,
            **({} if model_id == "tongguocr" else {"backend": "pil"}),
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            root, local_files_only=True, trust_remote_code=False, dtype=torch.float32,
        ).eval()
        self.lock = Lock()
        self.last_outputs = []

    def recognize(self, images):
        results = []
        with self.lock, self.torch.inference_mode():
            self.last_outputs = []
            for bgr in images:
                with Image.fromarray(bgr[..., ::-1].copy()) as image:
                    image.thumbnail((384, 384), Image.Resampling.LANCZOS)
                    messages = [{"role": "user", "content": [
                        {"type": "image", "image": image}, {"type": "text", "text": self.prompt},
                    ]}]
                    inputs = self.processor.apply_chat_template(
                        messages, add_generation_prompt=True, tokenize=True,
                        return_dict=True, return_tensors="pt",
                    )
                output = self.model.generate(
                    **inputs, max_new_tokens=12, do_sample=False,
                    return_dict_in_generate=True, output_scores=True,
                )
                tokens = output.sequences[0, inputs["input_ids"].shape[-1]:]
                raw = self.processor.decode(tokens, skip_special_tokens=True).strip()
                self.last_outputs.append(raw)
                text = single_character_output(raw, self.model_id)
                if not text:
                    results.append(("", 0.0))
                    continue
                special = self.processor.tokenizer.all_special_ids
                log_scores = [scores[0].log_softmax(dim=-1)[token].item()
                              for scores, token in zip(output.scores, tokens.tolist()) if token not in special]
                score = math.exp(sum(log_scores) / len(log_scores)) if log_scores else 0.
                results.append((text, score))
        return results
