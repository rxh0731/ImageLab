"""测试大图读取上限，避免分配整页像素。"""
from io import BytesIO
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
import warnings
import zlib

from PIL import Image

from app.exporting import read_dpi


def png_header(size):
    """Pillow 只需有效的 PNG 文件头即可读取尺寸和分辨率。"""
    def chunk(kind, data):
        checksum = zlib.crc32(kind + data) & 0xffffffff
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", checksum)

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", *size, 8, 6, 0, 0, 0))
            + chunk(b"pHYs", struct.pack(">IIB", 23622, 23622, 1))
            + chunk(b"IDAT", b""))


class LargeImageAdmissionTests(unittest.TestCase):
    def test_reported_pixel_count_opens_without_warning_or_resize(self):
        # 复用报告错误时的像素总数，并采用合理的扫描长宽。
        pixels = 235401350
        width = next(n for n in range(10000, 20000) if pixels % n == 0)
        size = (width, pixels // width)
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(png_header(size))) as image:
                self.assertEqual(image.size, size)
                self.assertEqual(image.width * image.height, pixels)

    def test_character_source_dpi_read_accepts_large_scan(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "scan.png"
            path.write_bytes(png_header((16000, 16000)))
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                dpi = read_dpi(path)
            for axis in dpi:
                self.assertAlmostEqual(axis, 600, delta=0.01)

    def test_extreme_image_still_has_a_finite_hard_limit(self):
        with self.assertRaises(Image.DecompressionBombError):
            Image.open(BytesIO(png_header((30000, 30000))))


if __name__ == "__main__":
    unittest.main()
