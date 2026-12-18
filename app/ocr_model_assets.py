"""固定视觉识别模型的发布版本与资源校验值。"""
from dataclasses import dataclass


@dataclass(frozen=True)
class VisionAssets:
    directory: str
    repository: str
    revision: str
    files: dict
    prompt: str
    weights_source: str = ""


VISION_ASSETS = {
    "paddleocr-vl-1.8": VisionAssets(
        "PaddleOCR-VL-1.8", "PaddlePaddle/PaddleOCR-VL-1.8", "104b2c073daf3dd0fa96d2f1eca46c5002f0e6f5",
        {
            "added_tokens.json": "d6c4f5455c5a5f4fe27fc12fcb48e1823829ace3cf43c64fd9f08199e0c91a73",
            "chat_template.jinja": "2f27812dab7f333e471884e0c803d807f11953d5453140dfb1aaba234f872bc8",
            "config.json": "7dc0128ff592e66934f0894d894fef61a960a9446995801ff98c895b77c0c7f3",
            "generation_config.json": "f688e88f7f102d267e2d4b774b521f019f92ad279ad4b9cfbf7d1fd9f6abd28c",
            "preprocessor_config.json": "111872ab1e8bb7fd040ac5087bfced7ab8f011f02139b088cba294964c3b1d0e",
            "processor_config.json": "1568858960a9760c54431dae693a6152e601ff55cdf6d2eab97a4a99958faea0",
            "special_tokens_map.json": "215bf3a1b155fafe3497f8790bedf280af92d29c2f0286c2f87a5c78baff8f7c",
            "tokenizer.json": "c8a215a59183d0d0781adc33bacd3ce6162716f7fd568fb30234a74d69803a7d",
            "tokenizer.model": "34ef7db83df785924fb83d7b887b6e822a031c56e15cff40aaf9b982988180df",
            "tokenizer_config.json": "60a639c9e6933f4b4f14fa53a57bc15eb3d14ea6909637577582c27975d37c23",
        }, "OCR:", "https://www.modelscope.cn/api/v1/models/PaddlePaddle/PaddleOCR-VL-1.8/"
        "repo?Revision=master&FilePath=model.safetensors",
    ),
    "tongguocr": VisionAssets(
        "TongGuOCR", "jzzh2004/TongGuOCR", "0ead38f11dfcf4bb81aa200f20a413cc027c8575",
        {
            "chat_template.jinja": "062e7ee4cc8defa88a5938b5d456dc60366ffd80647f918946ee747bf09ddc7c",
            "config.json": "54daa949d855602da0aff992a566bc71c15a9bf890b2ce3bf617f70cdd9e95ee",
            "generation_config.json": "c508f7cd4fd470213212f0e2408e023984f9ddff23b118bbd79f0056bac6b6d3",
            "processor_config.json": "f1a065a3eaba45a8b9a9ec1eecbfaba5e60993484edd15818c63c74c1cdbde00",
            "tokenizer.json": "1b650d9e39f2a6a3fc97aec9f2be5f2e9b0571b38f4adf573f6d43e95ba981f6",
            "tokenizer_config.json": "1b38c3d4d8b627fecb2820893eca17d9a1b59d1a1afbb52abbbbb507d18de11d",
        }, "Text Recognition:", "https://modelscope.ai/api/v1/models/jzzh2004/TongGuOCR/"
        "repo?Revision=master&FilePath=model.safetensors",
    ),
    "hunyuanocr-1.5": VisionAssets(
        "HunyuanOCR-1.5", "tencent/HunyuanOCR", "47644ecc4fc854efa4f505155158831f36773ee4",
        {
            "chat_template.jinja": "be3371395b9e67a8f981d86543eb5a93d132a1dc3f54058a2d75b4ed1efc73fe",
            "config.json": "14aeb192e94fbe9c3ec71fb7ed003955397be08eb4b345dd7b923549798b60ba",
            "generation_config.json": "e9f4d443b97de6cb40767d12b5fc045a5ca3fb6d2f911124fce307bfbe1ad585",
            "preprocessor_config.json": "e17baf5f25f542380a3a8231fefa08f359d86db1ac088feb12ecb8b06ddb01c3",
            "special_tokens_map.json": "71442c8c43669f4cedd669f1700f89a741773c49aef55783fbd533f72f050c92",
            "tokenizer.json": "3e2ab46bcc5ed8bce013b245c6daecf19fa1d2a18f48a9c88a1f571dcbf7dfd3",
            "tokenizer_config.json": "804e8a7fb5a129afb19f6ad88c51c5d3c1aa643b6abb9536d10bcdcf633b4d74",
            "video_preprocessor_config.json": "f0b9fba99cdc7d556adb3a9023f961534d46c1b7c84b31c6684d8562cd866b79",
        }, "提取图中的文字。",
        "https://huggingface.co/tencent/HunyuanOCR/resolve/47644ecc4fc854efa4f505155158831f36773ee4/model.safetensors",
    ),
}
