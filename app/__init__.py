
"""为 ImageLab 各运行入口设置共用的图像约定。"""

from PIL import Image


# 高分辨率扫描可能超过 Pillow 的默认上限。
# 统一设置为超过三亿像素警告、超过六亿像素拒绝，并在各模块打开图片前生效。
# 该设置只影响能否读取文件。
Image.MAX_IMAGE_PIXELS = 300_000_000
