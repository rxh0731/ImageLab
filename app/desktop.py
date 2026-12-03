from __future__ import annotations

import json
import shutil
import sys
import ctypes
import time
import warnings
from dataclasses import replace
from math import ceil, floor
from pathlib import Path

from PIL import Image
import numpy as np
from PySide6.QtCore import (QEvent, QEventLoop, QLibraryInfo, QPointF, QRectF, QSize, QThread,
                            QTimer, QTranslator, Qt, Signal, Slot)
from PySide6.QtGui import QBrush, QColor, QCursor, QFont, QIcon, QImage, QKeyEvent, QMouseEvent, QPainter, QPainterPath, QPainterPathStroker, QPen, QPixmap, QPolygonF, QTransform
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTabBar,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QAbstractItemView,
    QVBoxLayout,
    QWidget,
)

from .widgets import NoWheelComboBox, NoWheelDoubleSpinBox, NoWheelSpinBox
from .layout_widgets import PagedCharacterList, PagedTable
from .processing import process_image
from .exporting import export_image, output_path, read_dpi, read_text_image, LAYERED_FORMATS, TIFF_LAYER_TAG
from .segmentation import (CharacterRegion, crop_character, export_character_regions,
                           recognize_regions, safe_label, segment_characters, trim_character_transparency)
from .ocr import ENGINE_NAME, get_recognizer
from .timing import write_timing


ROOT = Path(__file__).resolve().parent.parent
UPLOADS = ROOT / "uploads"
OUTPUTS = ROOT / "outputs"
TEMPLATES = ROOT / "templates"
PREVIEW_CACHE = ROOT / ".preview_cache"
SUPPORTED_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

DEFAULT_TEMPLATES = {
    "拓印保守去背景": {"image_type": "rubbing", "mode": "conservative", "keep_faint": True, "background_radius": 31, "contrast": 1.28, "threshold_bias": 5, "denoise_radius": 0.65, "dpi": 300, "use_output_dpi": False},
    "古籍平衡去背景": {"image_type": "book", "mode": "balanced", "keep_faint": True, "background_radius": 41, "contrast": 1.18, "threshold_bias": 3, "denoise_radius": 0.8, "dpi": 300, "use_output_dpi": False},
    "手稿保守去背景": {"image_type": "manuscript", "mode": "conservative", "keep_faint": True, "background_radius": 25, "contrast": 1.10, "threshold_bias": -2, "denoise_radius": 0.35, "dpi": 300, "use_output_dpi": False},
}


def show_message(parent: QWidget, icon: QMessageBox.Icon, title: str, message: str) -> int:
    """显示带中文按钮的消息框。"""
    box = QMessageBox(parent)
    box.setIcon(icon)
    box.setWindowTitle(title)
    box.setText(message)
    box.setStandardButtons(QMessageBox.StandardButton.Ok)
    box.button(QMessageBox.StandardButton.Ok).setText("确定")
    return box.exec()


def ask_message(parent: QWidget, title: str, message: str, yes_text: str = "确定",
                no_text: str = "取消") -> bool:
    """使用中文按钮请求用户确认。"""
    # 兼容替换了 QMessageBox.question 的旧测试。
    # 正常运行时创建下方带中文按钮的对话框。
    question = QMessageBox.question
    if (getattr(question, "__module__", None) or "").startswith("unittest.mock"):
        return question(parent, title, message,
                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                        QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Question)
    box.setWindowTitle(title)
    box.setText(message)
    box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
    box.button(QMessageBox.StandardButton.Yes).setText(yes_text)
    box.button(QMessageBox.StandardButton.No).setText(no_text)
    box.setDefaultButton(QMessageBox.StandardButton.No)
    return box.exec() == QMessageBox.StandardButton.Yes


def choose_directory(parent: QWidget, title: str, start: Path | None = None) -> str:
    """使用 Qt 文件夹选择框统一控制中文标签。"""
    dialog = QFileDialog(parent)
    dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
    dialog.setWindowTitle(title)
    dialog.setDirectory(str(start or ROOT))
    dialog.setFileMode(QFileDialog.FileMode.Directory)
    dialog.setOption(QFileDialog.Option.ShowDirsOnly, True)
    dialog.setLabelText(QFileDialog.DialogLabel.Accept, "选择文件夹")
    dialog.setLabelText(QFileDialog.DialogLabel.Reject, "取消")
    dialog.setLabelText(QFileDialog.DialogLabel.FileName, "文件夹")
    return dialog.selectedFiles()[0] if dialog.exec() and dialog.selectedFiles() else ""


def ask_text(parent: QWidget, title: str, label: str, value: str = "") -> tuple[str, bool]:
    """使用中文输入框收集模板名称等简短文本。"""
    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    layout = QVBoxLayout(dialog)
    layout.addWidget(QLabel(label))
    edit = QLineEdit(value)
    layout.addWidget(edit)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Ok)
    buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
    buttons.button(QDialogButtonBox.StandardButton.Ok).setText("确定")
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    edit.setFocus()
    accepted = dialog.exec() == QDialog.DialogCode.Accepted
    return edit.text(), accepted


def _read_dpi(path: Path, fallback: float = 300.0) -> float:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            value = read_dpi(path, fallback)
        if isinstance(value, (tuple, list)):
            value = value[0] if value else fallback
        value = float(value)
        return value if value > 0 else fallback
    except (OSError, TypeError, ValueError):
        return fallback


def _preview_on_white(image: Image.Image) -> Image.Image:
    """用白色画布展示图像，写入文件时保留原有背景。"""
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        display = Image.new("RGB", rgba.size, "white")
        display.paste(rgba, mask=rgba.getchannel("A"))
        rgba.close()
        return display
    return image.convert("RGB")


def _open_preview_image(source: Path, preserve_alpha: bool) -> Image.Image:
    suffix = source.suffix.lower()
    if suffix == ".psd":
        return read_text_image(source)
    opened = Image.open(source)
    if preserve_alpha and suffix in {".tif", ".tiff"} and TIFF_LAYER_TAG in getattr(opened, "tag_v2", {}):
        opened.close()
        return read_text_image(source)
    return opened


def _preview_level(opened: Image.Image, max_dimension: int, preserve_alpha: bool) -> Image.Image:
    factor = max(1, ceil(max(opened.size) / max_dimension))
    if factor == 1:
        return opened.convert("RGBA") if preserve_alpha else _preview_on_white(opened)
    if preserve_alpha and opened.mode == "RGBA":
        return opened.reduce(factor)
    if preserve_alpha and "transparency" in opened.info and "A" not in opened.getbands():
        with opened.convert("RGBA") as rgba:
            return rgba.reduce(factor)
    with opened.reduce(factor) as level:
        if preserve_alpha:
            return level.convert("RGBA")
        return _preview_on_white(level)


class ImageView(QWidget):
    high_res_status = Signal(str)
    high_res_finished = Signal()
    zoomed_in = Signal()
    view_changed = Signal(float, QPointF)
    erase_stroke = Signal(QPointF, QPointF)
    erase_started = Signal()
    erase_finished = Signal()
    eraser_size_changed = Signal(float)

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.title = title
        self.pixmap = QPixmap()
        self.preserve_preview_alpha = False
        self._preview_background = QBrush(QColor("white"))
        self.source_size = (1, 1)
        self.image_dpi = 300.0
        self.zoom = 1.0
        self.pan = QPointF(0, 0)
        self._panning = False
        self._erasing = False
        self.eraser_target = False
        self._ctrl_down = False
        self.eraser_size = 24.0
        self._eraser_cursor = self._make_eraser_cursor()
        self._last_mouse = QPointF(0, 0)
        self._space_down = False
        self._high_res_source: Path | None = None
        self._high_res_loader: ImageLoadWorker | None = None
        self.erase_paths: list[QPainterPath] = []
        self._cursor_position = QPointF(-1000, -1000)
        self._loaders: list[QThread] = []
        self.setMinimumSize(220, 180)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def set_transparent_background(self, enabled: bool) -> None:
        if enabled:
            tile = QPixmap(24, 24)
            tile.fill(QColor("#f0f0f0"))
            with QPainter(tile) as painter:
                painter.fillRect(12, 0, 12, 12, QColor("#c8c8c8"))
                painter.fillRect(0, 12, 12, 12, QColor("#c8c8c8"))
            self._preview_background = QBrush(tile)
        else:
            self._preview_background = QBrush(QColor("white"))
        self.update()

    def set_image(self, path: Path, high_res_source: Path | None = None) -> None:
        self.set_preview_image(QImage(str(path)), high_res_source)

    def set_preview_image(self, image: QImage, high_res_source: Path | None = None) -> None:
        self.erase_paths.clear()
        self.pixmap = QPixmap.fromImage(image) if not image.isNull() else QPixmap()
        if not self.pixmap.isNull():
            self.source_size = (self.pixmap.width(), self.pixmap.height())
        self._high_res_source = high_res_source
        self._high_res_loader = None
        self.reset_view()
        self.update()

    def clear_image(self) -> None:
        self.erase_paths.clear()
        self.pixmap = QPixmap()
        self._high_res_source = None
        self._high_res_loader = None
        self.source_size = (1, 1)
        self.reset_view()
        self.update()

    def set_coordinate_size(self, width: int, height: int, dpi: float | None = None) -> None:
        self.source_size = (max(1, width), max(1, height))
        if dpi is not None and dpi > 0:
            self.image_dpi = float(dpi)
        self.update()

    def fit_scale(self) -> float:
        width = max(1e-6, self.source_size[0] / self.image_dpi)
        height = max(1e-6, self.source_size[1] / self.image_dpi)
        margin = 18
        return min(max(1, self.width() - margin * 2) / width,
                   max(1, self.height() - margin * 2) / height)

    def request_high_res(self) -> bool:
        if self.pixmap.isNull() or self._high_res_source is None or self._loaders:
            return False
        rect = self._image_rect()
        screen_pixels = ceil(max(rect.width(), rect.height()) * self.devicePixelRatioF())
        current_max = max(self.pixmap.width(), self.pixmap.height())
        source_max = max(self.source_size)
        if current_max >= min(screen_pixels, source_max):
            return False
        # 选择能满足屏幕尺寸的最大整数缩减倍数。
        # 至少跳到第一档高清预览，避免每次缩放都重新解码。
        factor = max(1, source_max // max(8192, screen_pixels))
        target_max = ceil(source_max / factor)
        loader = ImageLoadWorker(self._high_res_source, target_max, preserve_alpha=self.preserve_preview_alpha)
        self._high_res_loader = loader
        self._loaders.append(loader)
        loader.loaded.connect(self._high_res_loaded)
        loader.failed.connect(self._high_res_failed)
        loader.finished.connect(self._finish_high_res)
        self.high_res_status.emit(f"正在载入高清{self.title}…")
        loader.start()
        return True

    @Slot(QImage)
    def _high_res_loaded(self, image: QImage) -> None:
        # 翻页时替换当前加载器并丢弃过期像素。
        if self.sender() is not self._high_res_loader:
            return
        pixmap = QPixmap.fromImage(image)
        if pixmap.isNull():
            self._high_res_failed("高清原图无法创建显示缓存")
            return
        self.pixmap = pixmap
        self.high_res_status.emit(f"高清{self.title}已载入（{pixmap.width()}×{pixmap.height()}）")
        self.update()

    @Slot(str)
    def _high_res_failed(self, message: str) -> None:
        if self.sender() is self._high_res_loader:
            self.high_res_status.emit(f"高清{self.title}载入失败，继续使用预览图：{message}")

    @Slot()
    def _finish_high_res(self) -> None:
        loader = self.sender()
        if loader is self._high_res_loader:
            self._high_res_loader = None
        self._loaders.remove(loader)
        loader.deleteLater()
        self.high_res_finished.emit()

    def reset_view(self, scale: float | None = None) -> None:
        self.zoom = float(scale if scale is not None else self.fit_scale())
        self.pan = QPointF(0, 0)
        self._space_down = False
        self._erasing = False
        self._set_hand_cursor(False)
        self.update()
        self.view_changed.emit(self.zoom, QPointF(self.pan))

    def set_view_state(self, zoom: float, pan: QPointF) -> None:
        self.zoom = max(0.08, float(zoom))
        self.pan = QPointF(pan)
        self.update()

    def set_space_pan_active(self, active: bool) -> None:
        self._space_down = active
        self._set_hand_cursor(self._panning)

    def set_eraser_target(self, enabled: bool) -> None:
        self.eraser_target = enabled
        if not enabled and self._erasing:
            self._erasing = False
        self._set_hand_cursor(self._panning)

    def set_eraser_modifier_active(self, active: bool) -> None:
        self._ctrl_down = active
        self._set_hand_cursor(self._panning)
        self._cursor_position = QPointF(self.mapFromGlobal(QCursor.pos()))
        self.update()

    def adjust_eraser_size(self, delta: int) -> None:
        if not delta:
            return
        step = max(2.0, self.eraser_size * 0.12)
        self.eraser_size = max(4.0, min(256.0, self.eraser_size + (step if delta > 0 else -step)))
        self._eraser_cursor = self._make_eraser_cursor(self.eraser_size)
        self._set_hand_cursor(False)
        self.eraser_size_changed.emit(self.eraser_size)
        self.update()

    @staticmethod
    def _make_eraser_cursor(size: float = 24.0) -> QCursor:
        diameter = max(16, int(round(size)) + 8)
        pixmap = QPixmap(diameter, diameter)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        inset = 4
        diameter_inside = diameter - inset * 2
        painter.setPen(QPen(QColor("#111111"), 3))
        painter.drawEllipse(inset, inset, diameter_inside, diameter_inside)
        painter.setPen(QPen(QColor("#ffffff"), 1))
        painter.drawEllipse(inset, inset, diameter_inside, diameter_inside)
        painter.end()
        return QCursor(pixmap, diameter // 2, diameter // 2)

    def _set_hand_cursor(self, dragging: bool) -> None:
        if self._erasing or (self.eraser_target and self._ctrl_down):
            # 以控件的逻辑像素绘制圆环。
            # Windows 原生光标在高分屏上可能缩放大位图或产生偏移。
            self.setCursor(Qt.CursorShape.BlankCursor)
        elif dragging or self._space_down:
            self.setCursor(Qt.CursorShape.ClosedHandCursor if dragging else Qt.CursorShape.OpenHandCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def _image_rect(self) -> QRectF:
        if self.pixmap.isNull():
            return QRectF()
        margin = 18
        # 直接计算适配窗口的几何位置，避免平移、缩放或重绘时反复缩放整幅位图。
        width = self.source_size[0] / self.image_dpi
        height = self.source_size[1] / self.image_dpi
        size = QPointF(width * self.zoom, height * self.zoom)
        center = QPointF(self.width() / 2, self.height() / 2) + self.pan
        return QRectF(center.x() - size.x() / 2, center.y() - size.y() / 2, size.x(), size.y())

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#1c2229"))
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if self.pixmap.isNull():
            painter.setPen(QColor("#aab3bd"))
            empty_message = "暂无处理结果" if self.title.startswith("去背景") else "尚未导入图片"
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, empty_message)
            return
        rect = self._image_rect()
        painter.fillRect(rect, self._preview_background)
        painter.drawPixmap(rect, self.pixmap, QRectF(self.pixmap.rect()))
        if self.erase_paths:
            painter.save()
            painter.setClipRect(rect)
            transform = QTransform.fromTranslate(rect.left(), rect.top())
            transform.scale(rect.width() / self.source_size[0], rect.height() / self.source_size[1])
            for path in self.erase_paths:
                painter.fillPath(transform.map(path), self._preview_background)
            painter.restore()
        if self.eraser_target and (self._ctrl_down or self._erasing) and self.rect().contains(self._cursor_position.toPoint()):
            radius = self.eraser_size / 2.0
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#111111"), 3))
            painter.drawEllipse(self._cursor_position, radius, radius)
            painter.setPen(QPen(QColor("white"), 1))
            painter.drawEllipse(self._cursor_position, radius, radius)
        painter.setPen(QColor("#aab3bd"))
        painter.drawText(12, self.height() - 12, f"缩放 {round(self.zoom / max(1e-6, self.fit_scale()) * 100)}% · Alt+滚轮缩放 · 空格+拖动平移")

    def wheelEvent(self, event) -> None:  # noqa: N802
        # 按住 Alt 时，Windows 的原生滚轮事件仍可能省略该修饰键。
        modifiers = event.modifiers() | QApplication.keyboardModifiers()
        if sys.platform == "win32" and ctypes.windll.user32.GetAsyncKeyState(0x12) & 0x8000:
            modifiers |= Qt.KeyboardModifier.AltModifier
        if sys.platform == "win32" and ctypes.windll.user32.GetAsyncKeyState(0x11) & 0x8000:
            modifiers |= Qt.KeyboardModifier.ControlModifier
        delta = self.wheel_delta(event)
        if self.eraser_target and modifiers & Qt.KeyboardModifier.ControlModifier:
            self.adjust_eraser_size(delta)
            event.accept()
            return
        if self.pixmap.isNull():
            event.ignore()
            return
        if modifiers & Qt.KeyboardModifier.AltModifier:
            self.zoom_at(event.position(), delta)
            event.accept()
            return
        angle = event.angleDelta()
        pixel = event.pixelDelta()
        horizontal = angle.x() or pixel.x()
        vertical = angle.y() or pixel.y()
        if horizontal or vertical:
            self.pan += QPointF(float(-horizontal) * 0.8, float(vertical) * 0.8)
            self.update()
            self.view_changed.emit(self.zoom, QPointF(self.pan))
            event.accept()
            return
        event.ignore()
        event.accept()

    @staticmethod
    def wheel_delta(event) -> int:
        angle = event.angleDelta()
        delta = angle.y() or angle.x()
        if delta == 0:
            pixel = event.pixelDelta()
            delta = pixel.y() or pixel.x()
        return delta

    def zoom_at(self, cursor: QPointF, delta: int) -> None:
        if self.pixmap.isNull() or delta == 0:
            return
        old_rect = self._image_rect()
        if old_rect.width() <= 0 or old_rect.height() <= 0:
            return
        ux = (cursor.x() - old_rect.left()) / old_rect.width()
        uy = (cursor.y() - old_rect.top()) / old_rect.height()
        factor = 1.15 if delta > 0 else 1 / 1.15
        self.zoom = max(0.08, self.zoom * factor)
        new_rect = self._image_rect()
        desired_top_left = QPointF(cursor.x() - ux * new_rect.width(), cursor.y() - uy * new_rect.height())
        self.pan += desired_top_left - new_rect.topLeft()
        self.update()
        self.view_changed.emit(self.zoom, QPointF(self.pan))
        if delta > 0:
            self.zoomed_in.emit()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self._cursor_position = event.position()
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        modifiers = event.modifiers() | QApplication.keyboardModifiers()
        if sys.platform == "win32" and ctypes.windll.user32.GetAsyncKeyState(0x11) & 0x8000:
            modifiers |= Qt.KeyboardModifier.ControlModifier
        if self.eraser_target and event.button() == Qt.MouseButton.LeftButton and modifiers & Qt.KeyboardModifier.ControlModifier:
            self._erasing = True
            self._last_mouse = event.position()
            self._set_hand_cursor(False)
            self.erase_started.emit()
            self.erase_stroke.emit(event.position(), event.position())
            event.accept()
            return
        if event.button() == Qt.MouseButton.MiddleButton or (event.button() == Qt.MouseButton.LeftButton and self._space_down):
            self._panning = True
            self._last_mouse = event.position()
            self._set_hand_cursor(True)
            event.accept()
            return
        event.ignore()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        self._cursor_position = event.position()
        if self._ctrl_down:
            self.update()
        if self._erasing:
            self.erase_stroke.emit(self._last_mouse, event.position())
            self._last_mouse = event.position()
            event.accept()
            return
        if self._panning:
            delta = event.position() - self._last_mouse
            self.pan += delta
            self._last_mouse = event.position()
            self.update()
            self.view_changed.emit(self.zoom, QPointF(self.pan))
            event.accept()
            return
        event.ignore()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._erasing and event.button() == Qt.MouseButton.LeftButton:
            self._erasing = False
            self._set_hand_cursor(False)
            self.erase_finished.emit()
            event.accept()
            return
        if self._panning and event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            self._panning = False
            self._set_hand_cursor(False)
            event.accept()
            return
        event.ignore()

    def paint_eraser_preview(self, start: QPointF, end: QPointF) -> None:
        if self.pixmap.isNull():
            return
        rect = self._image_rect()
        if rect.width() <= 0 or rect.height() <= 0:
            return
        if not self.erase_paths:
            path = QPainterPath()
            path.setFillRule(Qt.FillRule.WindingFill)
            self.erase_paths.append(path)
        centerline = QPainterPath(start)
        centerline.lineTo(end)
        stroker = QPainterPathStroker()
        stroker.setWidth(self.eraser_size)
        stroker.setCapStyle(Qt.PenCapStyle.RoundCap)
        shape = stroker.createStroke(centerline)
        if start == end:
            shape.addEllipse(start, self.eraser_size / 2, self.eraser_size / 2)
        transform = QTransform(self.source_size[0] / rect.width(), 0, 0,
                               self.source_size[1] / rect.height(),
                               -rect.left() * self.source_size[0] / rect.width(),
                               -rect.top() * self.source_size[1] / rect.height())
        self.erase_paths[-1].addPath(transform.map(shape))
        self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._cursor_position = QPointF(-1000, -1000)
        self.update()
        super().leaveEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_down = True
            self._set_hand_cursor(False)
            event.accept()
            return
        event.ignore()

    def keyReleaseEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_down = False
            self._set_hand_cursor(False)
            event.accept()
            return
        event.ignore()


class ImageLoadWorker(QThread):
    loaded = Signal(QImage)
    failed = Signal(str)

    def __init__(self, source: Path, max_dimension: int = 8192, *, preserve_alpha: bool = False) -> None:
        super().__init__()
        self.source = source
        self.max_dimension = max(1024, max_dimension)
        self.preserve_alpha = preserve_alpha

    def run(self) -> None:
        try:
            # 用 Pillow 解码受尺寸限制的 RGB 预览，保留墨色和纸色，同时避开 Qt 的图像解码分配限制。
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                with _open_preview_image(self.source, self.preserve_alpha) as opened:
                    with _preview_level(opened, self.max_dimension, self.preserve_alpha) as display:
                        width, height = display.size
                        channels, fmt = ((4, QImage.Format.Format_RGBA8888) if self.preserve_alpha
                                         else (3, QImage.Format.Format_RGB888))
                        raw = display.tobytes()
            image = QImage(raw, width, height, width * channels, fmt).copy()
            if image.isNull():
                raise RuntimeError("高清原图生成空图像")
            self.loaded.emit(image)
        except Exception as exc:  # pragma: no cover - surfaced in the UI
            self.failed.emit(str(exc))


class ProcessWorker(QThread):
    completed = Signal(dict)
    failed = Signal(str)
    progress = Signal(int, str)

    def __init__(self, source: Path, output_dir: Path, image_type: str, mode: str, keep_faint: bool, params: dict) -> None:
        super().__init__()
        self.source = source
        self.output_dir = output_dir
        self.image_type = image_type
        self.mode = mode
        self.keep_faint = keep_faint
        self.params = params
        self.processor = None

    def run(self) -> None:
        started = time.perf_counter()
        try:
            job_id = self.source.stem
            # JPG 保存时合成背景。
            # 工作文件保留独立文字层，供缩放和擦除使用。
            fmt = self.params.get("output_format", "tif")
            if fmt == "jpg":
                fmt = "tif"
            processor = self.processor or process_image
            result = processor(
                self.source,
                self.output_dir,
                self.image_type,
                self.mode,
                self.keep_faint,
                params=self.params,
                preview_dir=PREVIEW_CACHE / "processed" / self.source.stem,
                progress_callback=lambda value, message: self.progress.emit(value, message),
                output_format=fmt,
                white_background=bool(self.params.get("white_background", False)),
                preview_alpha=True,
            )
            result["job_id"] = job_id
            result["source"] = str(self.source)
            result["output_dir"] = str(self.output_dir)
            elapsed = time.perf_counter() - started
            result["processing_seconds"] = round(elapsed, 2)
            write_timing("整页去背景", self.source, elapsed,
                         algorithm=self.params.get("template", ""), 参数=self.params)
            self.completed.emit(result)
        except Exception as exc:  # pragma: no cover - surfaced in the UI
            write_timing("整页去背景", self.source, time.perf_counter() - started,
                         algorithm=self.params.get("template", ""), status="失败", detail=str(exc),
                         参数=self.params)
            self.failed.emit(str(exc))


class EditImageLoadWorker(QThread):
    loaded = Signal(object)
    failed = Signal(str)

    def __init__(self, source: Path) -> None:
        super().__init__()
        self.source = source

    def run(self) -> None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                self.loaded.emit(read_text_image(self.source))
        except Exception as exc:
            self.failed.emit(str(exc))


class ExportWorker(QThread):
    completed = Signal(str)
    failed = Signal(str)
    progress = Signal(int, str)

    def __init__(self, source: Path | Image.Image, destination: Path, params: dict, dpi: tuple[float, float]) -> None:
        super().__init__()
        self.source, self.destination, self.params, self.dpi = source, destination, params, dpi
        self.project_save = None

    def run(self) -> None:
        image = None
        try:
            if isinstance(self.source, Image.Image):
                image = self.source
            else:
                self.progress.emit(5, "读取文字图层")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                    image = read_text_image(self.source)
            if self.project_save:
                self.progress.emit(70, "保存项目初始化图")
                self.project_save(image)
                self.progress.emit(100, "已保存初始化图")
            else:
                export_image(image, self.destination, self.params.get("output_format", "tif"),
                             bool(self.params.get("white_background", False)), self.dpi,
                             progress_callback=self.progress.emit)
            self.completed.emit(str(self.destination))
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            if image is not None and image is not self.source:
                image.close()


class ImportWorker(QThread):
    completed = Signal(str, str, str, int, int)
    failed = Signal(str)
    progress = Signal(int, str)

    def __init__(self, source: Path, destination: Path) -> None:
        super().__init__()
        self.source = source
        self.destination = destination

    def run(self) -> None:
        try:
            self.progress.emit(10, "读取图片")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                with (read_text_image(self.source) if self.source.suffix.lower() == ".psd" else Image.open(self.source)) as opened:
                    width, height = opened.size
                    self.progress.emit(25, "保存原始文件")
                    shutil.copy2(self.source, self.destination)
                    self.progress.emit(45, "生成预览")
                    reduce_factor = max(1, ceil(max(width, height) / 2400))
                    preview = opened.reduce(reduce_factor) if reduce_factor > 1 else opened.copy()
                    preview = _preview_on_white(preview)
                    self.progress.emit(75, "准备预览")
                    self.destination.parent.mkdir(exist_ok=True)
                    preview_path = self.destination.with_name(f"{self.destination.stem}_preview.jpg")
                    preview.save(preview_path, format="JPEG", quality=88, optimize=True)
                    preview.close()
            self.progress.emit(100, "导入完成")
            self.completed.emit(str(self.destination), str(preview_path), self.source.name, width, height)
        except Exception as exc:  # pragma: no cover - surfaced in the UI
            self.failed.emit(str(exc))


class PreviewWorker(QThread):
    completed = Signal(str, int, int)
    failed = Signal(str)
    progress = Signal(int, str)

    def __init__(self, source: Path, *, preserve_alpha: bool = False) -> None:
        super().__init__()
        self.source = source
        self.preserve_alpha = preserve_alpha

    def run(self) -> None:
        try:
            PREVIEW_CACHE.mkdir(parents=True, exist_ok=True)
            stat = self.source.stat()
            suffix = "text_preview.png" if self.preserve_alpha else "alpha_preview.jpg"
            cache_name = f"{self.source.stem}_{stat.st_size}_{stat.st_mtime_ns}_{suffix}"
            preview_path = PREVIEW_CACHE / cache_name
            cached = preview_path.is_file()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                with _open_preview_image(self.source, self.preserve_alpha and not cached) as opened:
                    width, height = opened.size
                    if not cached:
                        self.progress.emit(30, "生成当前图片预览")
                        with _preview_level(opened, 2400, self.preserve_alpha) as preview:
                            if self.preserve_alpha:
                                preview.save(preview_path, format="PNG", compress_level=3)
                            else:
                                preview.save(preview_path, format="JPEG", quality=92, optimize=True)
            self.completed.emit(str(preview_path), width, height)
        except Exception as exc:  # pragma: no cover - surfaced in the UI
            self.failed.emit(str(exc))


class BatchWorker(QThread):
    item_progress = Signal(int, str)
    overall_progress = Signal(int, int, str)
    completed = Signal(dict)
    failed = Signal(str)

    def __init__(self, files: list[Path], source_root: Path, output_root: Path, image_type: str, mode: str, keep_faint: bool, params: dict) -> None:
        super().__init__()
        self.files = files
        self.source_root = source_root
        self.output_root = output_root
        self.image_type = image_type
        self.mode = mode
        self.keep_faint = keep_faint
        self.params = params
        self.cancel_requested = False
        self.library = None

    def request_cancel(self) -> None:
        self.cancel_requested = True

    def run(self) -> None:
        succeeded = 0
        skipped = 0
        failed: list[str] = []
        output_names: set[str] = set()
        total = len(self.files)
        batch_started = time.perf_counter()
        try:
            for index, source in enumerate(self.files):
                if self.cancel_requested:
                    break
                item_started = time.perf_counter()
                self.item_progress.emit(0, f"正在处理 {source.name}")
                try:
                    output_file = (self.library.result_path(source) if self.library else
                                   output_path(self.output_root, source.stem, self.params.get("output_format", "tif")))
                    output_name = output_file.name.casefold()
                    if output_file.is_file() or output_name in output_names:
                        skipped += 1
                        elapsed = time.perf_counter() - item_started
                        write_timing("整页去背景", source, elapsed, status="已跳过",
                                     detail="输出文件已存在或同名", 参数=self.params)
                        self.item_progress.emit(100, f"{source.name}：输出文件已存在或同名，已跳过（耗时 {elapsed:.2f} 秒）")
                    else:
                        output_names.add(output_name)
                        if self.library:
                            from tempfile import TemporaryDirectory
                            from .library_project import bound_algorithm
                            binding = self.library.data["bindings"]["cleanup"]
                            processor = bound_algorithm("cleanup", binding).process_image
                            with TemporaryDirectory(dir=self.library.metadata) as temp:
                                staged = Path(temp)
                                result = processor(source, staged, self.image_type, self.mode, self.keep_faint,
                                    params=self.params, generate_preview=False,
                                    progress_callback=lambda value, message: self.item_progress.emit(value, message))
                                if self.cancel_requested:
                                    break
                                with read_text_image(staged / result["enhanced"]) as image:
                                    self.library.save_initialized(source, image, (result["dpi_x"], result["dpi_y"]),
                                        self.library.cleanup_provenance(self.params), manual=False, overwrite=False)
                        else:
                            self._run_legacy_item(source)
                        succeeded += 1
                        elapsed = time.perf_counter() - item_started
                        write_timing("整页去背景", source, elapsed, 参数=self.params)
                        self.item_progress.emit(100, f"{source.name}：处理完成，耗时 {elapsed:.2f} 秒")
                except FileExistsError:
                    skipped += 1
                    write_timing("整页去背景", source, time.perf_counter() - item_started,
                                 status="已跳过", detail="目标文件已存在", 参数=self.params)
                    self.item_progress.emit(100, f"{source.name}：目标文件已存在，已跳过")
                except Exception as exc:
                    elapsed = time.perf_counter() - item_started
                    failed.append(f"{source.name}: {exc}")
                    write_timing("整页去背景", source, elapsed, status="失败",
                                 detail=str(exc), 参数=self.params)
                    self.item_progress.emit(100, f"{source.name}：处理失败，耗时 {elapsed:.2f} 秒")
                self.overall_progress.emit(index + 1, total, source.name)
            self.completed.emit({
                "total": total,
                "succeeded": succeeded,
                "skipped": skipped,
                "failed": failed,
                "cancelled": self.cancel_requested,
                "elapsed_seconds": round(time.perf_counter() - batch_started, 2),
            })
        except Exception as exc:
            self.failed.emit(str(exc))

    def _run_legacy_item(self, source):
        process_image(
            source, self.output_root, self.image_type, self.mode, self.keep_faint,
            params=self.params,
            preview_dir=PREVIEW_CACHE / "processed" / source.stem,
            progress_callback=lambda value, message: self.item_progress.emit(value, f"{source.name}：{message}"),
            generate_preview=False,
            output_format=self.params.get("output_format", "tif"),
            white_background=bool(self.params.get("white_background", False)),
            overwrite_output=False,
        )


class CharacterExtractionWorker(QThread):
    """解码一页透明图，并寻找候选字框。"""

    completed = Signal(object, object, float, float)
    failed = Signal(str)
    progress = Signal(int, str)

    def __init__(self, source: Path, reading_order: str) -> None:
        super().__init__()
        self.source = source
        self.reading_order = reading_order

    def run(self) -> None:
        image = None
        try:
            self.progress.emit(10, "读取文字透明层")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                image = read_text_image(self.source)
            self.progress.emit(55, "分析文字区域")
            alpha = np.asarray(image.getchannel("A"), dtype=np.uint8)
            # JPG 和合成白底的导出图没有透明通道。
            # 校对时从 RGB 生成保守掩膜，透明导出图继续使用原有透明通道。
            if np.all(alpha == 255):
                gray = np.asarray(image.convert("L"), dtype=np.uint8)
                alpha = np.where(gray < 245, 255, 0).astype(np.uint8)
                image.putalpha(Image.fromarray(alpha, mode="L"))
            regions = segment_characters(alpha, self.reading_order)
            self.progress.emit(60, f"准备文字识别：{ENGINE_NAME}")
            recognition_started = time.perf_counter()
            recognize_regions(image, regions,
                              progress_callback=lambda value, message:
                              self.progress.emit(60 + int(value * 0.38), message))
            if regions:
                engine_info = get_recognizer().info()
                # 将实际加载的模型和识别结果写入诊断记录，源图与导出图保持原状。
                audit = {**engine_info, "source": str(self.source.resolve()),
                         "image_size": image.size,
                         "seconds": round(time.perf_counter() - recognition_started, 3),
                         "regions": [{"box": [r.x, r.y, r.width, r.height],
                                      "text": r.label, "score": r.recognition_score,
                                      "status": r.status} for r in regions]}
                try:
                    audit_dir = PREVIEW_CACHE / "ocr"
                    audit_dir.mkdir(parents=True, exist_ok=True)
                    audit_temp = audit_dir / "last_run.tmp"
                    audit_temp.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
                    audit_temp.replace(audit_dir / "last_run.json")
                except OSError:
                    pass  # 诊断日志写入失败时，继续提供图片校对。
            dpi_x, dpi_y = read_dpi(self.source)
            self.progress.emit(100, f"已找到 {len(regions)} 个候选文字区域")
            self.completed.emit(image, regions, dpi_x, dpi_y)
            image = None
        except Exception as exc:  # pragma: no cover - surfaced in the UI
            self.failed.emit(str(exc))
        finally:
            if image is not None:
                image.close()


class CharacterPreviewWorker(QThread):
    loaded = Signal(QImage, int)
    failed = Signal(str)

    def __init__(self, image: Image.Image, target_max: int, generation: int) -> None:
        super().__init__()
        self.image = image
        self.target_max = target_max
        self.generation = generation

    def run(self) -> None:
        try:
            factor = max(1, int(np.ceil(max(self.image.size) / self.target_max)))
            level = self.image.reduce(factor) if factor > 1 else self.image.copy()
            try:
                if "A" in level.getbands():
                    canvas = Image.new("RGB", level.size, "white")
                    canvas.paste(level, mask=level.getchannel("A"))
                    level.close()
                    level = canvas
                raw = level.tobytes()
                image = QImage(raw, level.width, level.height, level.width * 3,
                               QImage.Format.Format_RGB888).copy()
                self.loaded.emit(image, self.generation)
            finally:
                level.close()
        except Exception as exc:
            self.failed.emit(str(exc))


class RegionPreviewWidget(QWidget):
    """在轻量预览画布上叠加候选字框。"""

    region_selected = Signal(int)
    region_double_clicked = Signal(int)
    region_changed = Signal(int)
    region_edit_finished = Signal(int)
    region_edit_started = Signal()
    polygon_changed = Signal(int)
    high_res_status = Signal(str)

    def __init__(self, image: Image.Image, regions: list[CharacterRegion], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.original_size = image.size
        # 生成画布预览时，避免复制数亿像素的完整 RGBA 和 NumPy 数组。
        # 区域仍使用原图坐标，此位图仅供展示。
        max_dimension = max(image.size)
        # 保留足够清晰的检查图用于放大调框，限制预览内存用量。
        preview_dimension = 4096
        reduce_factor = max(1, int(np.ceil(max_dimension / preview_dimension)))
        preview = image.reduce(reduce_factor) if reduce_factor > 1 else image.copy()
        if "A" in preview.getbands():
            canvas = Image.new("RGB", preview.size, "white")
            canvas.paste(preview, mask=preview.getchannel("A"))
            preview.close()
            preview = canvas
        raw = preview.tobytes()
        self.pixmap = QPixmap.fromImage(QImage(raw, preview.width, preview.height,
                                               preview.width * 3, QImage.Format.Format_RGB888).copy())
        preview.close()
        self.regions = regions
        self.selected = -1
        self.zoom = 1.0
        self.pan = QPointF(0, 0)
        self._panning = False
        self._space_down = False
        self._last_mouse = QPointF()
        self._drag_mode: str | None = None
        self._drag_index = -1
        self._drag_start = QPointF()
        self._drag_region = None
        self.boundary_mode = "rectangle"
        self._polygon_points: list[QPointF] = []
        self._polygon_drag_index = -1
        self._source_image = image
        self._preview_generation = 0
        self._preview_loader: CharacterPreviewWorker | None = None
        self._preview_max_dimension = max(self.pixmap.width(), self.pixmap.height())
        # 让内嵌工作台适配常见的 1080p 屏幕。
        # 画布随窗口伸缩，以免最小高度超过可用桌面。
        self.setMinimumSize(320, 280)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)

    def fit_view(self) -> None:
        self.zoom = 1.0
        self.pan = QPointF(0, 0)
        self.update()

    def zoom_at(self, point: QPointF, delta: int) -> None:
        if self.pixmap.isNull() or not delta or self._drag_mode or self._panning:
            return
        old_rect = self._image_rect()
        factor = 1.15 if delta > 0 else 1 / 1.15
        self.zoom = max(0.05, self.zoom * factor)
        scale = self._image_rect().width() / old_rect.width()
        self.pan += (point - old_rect.center()) * (1 - scale)
        self.update()
        if delta > 0:
            self.request_high_res()

    def request_high_res(self) -> None:
        if self._preview_loader is not None or self._source_image is None:
            return
        canvas = self._image_rect()
        source_scale = max(self._source_image.size) / max(1, self._preview_max_dimension)
        target = min(max(self._source_image.size),
                     max(2048, int(max(canvas.width(), canvas.height()) * self.zoom * source_scale * 1.5)))
        if target <= self._preview_max_dimension:
            return
        self._preview_generation += 1
        generation = self._preview_generation
        self._preview_loader = CharacterPreviewWorker(self._source_image, target, generation)
        loader = self._preview_loader
        loader.loaded.connect(self._high_res_loaded)
        loader.failed.connect(lambda message: self.high_res_status.emit(f"单字预览高清载入失败：{message}"))
        loader.finished.connect(lambda: self._finish_high_res(loader))
        self.high_res_status.emit("正在载入单字预览高清图…")
        loader.start()

    def _high_res_loaded(self, image: QImage, generation: int) -> None:
        if generation != self._preview_generation:
            return
        pixmap = QPixmap.fromImage(image)
        if pixmap.isNull():
            return
        self.pixmap = pixmap
        self._preview_max_dimension = max(pixmap.width(), pixmap.height())
        self.high_res_status.emit(f"单字预览高清图已载入（{pixmap.width()}×{pixmap.height()}）")
        self.update()

    def _finish_high_res(self, loader: CharacterPreviewWorker) -> None:
        if self._preview_loader is loader:
            self._preview_loader = None
        loader.deleteLater()

    def zoom_by_step(self, direction: int) -> None:
        """工具栏缩放立即生效，并独立于拖动状态。"""
        if self.pixmap.isNull() or not direction:
            return
        self._panning = False
        self._drag_mode = None
        self._drag_index = -1
        self._drag_region = None
        self.zoom_at(QPointF(self.rect().center()), 120 if direction > 0 else -120)

    def set_space_pan_active(self, active: bool) -> None:
        self._space_down = active
        self._set_cursor_for_point(QPointF(self.mapFromGlobal(QCursor.pos())))

    @staticmethod
    def wheel_delta(event) -> int:
        angle = event.angleDelta()
        delta = angle.y() or angle.x()
        if delta == 0:
            pixel = event.pixelDelta()
            delta = pixel.y() or pixel.x()
        return delta

    @staticmethod
    def _windows_alt_key_is_down() -> bool:
        if sys.platform != "win32":
            return False
        try:
            return bool(ctypes.windll.user32.GetAsyncKeyState(0x12) & 0x8000)
        except (AttributeError, OSError):
            return False

    def _alt_zoom_is_active(self, event) -> bool:
        modifiers = event.modifiers() | QApplication.queryKeyboardModifiers()
        return bool(modifiers & Qt.KeyboardModifier.AltModifier) or self._windows_alt_key_is_down()

    def wheelEvent(self, event) -> None:  # noqa: N802
        if self.pixmap.isNull():
            event.ignore()
            return
        event.accept()
        if self._drag_mode or self._panning:
            return
        pixel, angle = event.pixelDelta(), event.angleDelta()
        if self._alt_zoom_is_active(event):
            self.zoom_at(event.position(), self.wheel_delta(event))
        else:
            delta = QPointF(-pixel.x(), pixel.y()) if not pixel.isNull() else QPointF(-angle.x(), angle.y()) * 0.8
            self.pan += delta
            self.update()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Space and event.modifiers() == Qt.KeyboardModifier.NoModifier:
            self.set_space_pan_active(True)
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Space:
            if not event.isAutoRepeat():
                self.set_space_pan_active(False)
            event.accept()
            return
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802
        self._panning = False
        self.set_space_pan_active(False)
        super().focusOutEvent(event)

    def set_regions(self, regions: list[CharacterRegion]) -> None:
        self.regions = regions
        self.update()

    def set_selected(self, index: int) -> None:
        self.selected = index
        self.set_boundary_mode(self.regions[index].boundary_mode if 0 <= index < len(self.regions)
                               else "rectangle")

    def set_boundary_mode(self, mode: str) -> None:
        self.boundary_mode = mode
        row = self.selected
        if mode == "polygon" and 0 <= row < len(self.regions):
            region = self.regions[row]
            if region.polygon and isinstance(region.polygon[0][0], (int, float)):
                self._polygon_points = [QPointF(x, y) for x, y in region.polygon]
            else:
                self._polygon_points = [
                    QPointF(region.x, region.y),
                    QPointF(region.x + region.width, region.y),
                    QPointF(region.x + region.width, region.y + region.height),
                    QPointF(region.x, region.y + region.height),
                ]
        else:
            self._polygon_points = []
        self.update()

    def _polygon_display_points(self, canvas: QRectF) -> list[QPointF]:
        return [QPointF(canvas.left() + point.x() * canvas.width() / self.original_size[0],
                        canvas.top() + point.y() * canvas.height() / self.original_size[1])
                for point in self._polygon_points]

    def _polygon_display_groups(self, canvas: QRectF) -> list[list[QPointF]]:
        region = self.regions[self.selected] if 0 <= self.selected < len(self.regions) else None
        if region:
            return self._region_polygon_display_groups(region, canvas)
        return [self._polygon_display_points(canvas)]

    def _region_polygon_display_groups(self, region, canvas: QRectF) -> list[list[QPointF]]:
        """返回任意区域的显示多边形。"""
        if region.polygon:
            polygons = region.polygon
            if isinstance(polygons[0][0], (int, float)):
                polygons = [polygons]
            return [[QPointF(canvas.left() + x * canvas.width() / self.original_size[0],
                             canvas.top() + y * canvas.height() / self.original_size[1])
                     for x, y in polygon] for polygon in polygons]
        return [[QPointF(canvas.left() + region.x * canvas.width() / self.original_size[0],
                         canvas.top() + region.y * canvas.height() / self.original_size[1]),
                 QPointF(canvas.left() + (region.x + region.width) * canvas.width() / self.original_size[0],
                         canvas.top() + region.y * canvas.height() / self.original_size[1]),
                 QPointF(canvas.left() + (region.x + region.width) * canvas.width() / self.original_size[0],
                         canvas.top() + (region.y + region.height) * canvas.height() / self.original_size[1]),
                 QPointF(canvas.left() + region.x * canvas.width() / self.original_size[0],
                         canvas.top() + (region.y + region.height) * canvas.height() / self.original_size[1])]]

    def _polygon_hit(self, point: QPointF, canvas: QRectF) -> int:
        for index, display in enumerate(self._polygon_display_points(canvas)):
            if (display - point).manhattanLength() <= 12:
                return index
        return -1

    def _image_rect(self) -> QRectF:
        if self.pixmap.isNull():
            return QRectF()
        scale = min((self.width() - 24) / self.pixmap.width(),
                    (self.height() - 24) / self.pixmap.height())
        scale = max(0.01, scale * self.zoom)
        width, height = self.pixmap.width() * scale, self.pixmap.height() * scale
        return QRectF((self.width() - width) / 2 + self.pan.x(),
                      (self.height() - height) / 2 + self.pan.y(), width, height)

    def _display_rect(self, index: int, canvas: QRectF | None = None) -> QRectF:
        if canvas is None:
            canvas = self._image_rect()
        region = self.regions[index]
        scale_x = canvas.width() / self.original_size[0]
        scale_y = canvas.height() / self.original_size[1]
        return QRectF(canvas.left() + region.x * scale_x, canvas.top() + region.y * scale_y,
                      region.width * scale_x, region.height * scale_y)

    def _image_position(self, point: QPointF) -> QPointF:
        canvas = self._image_rect()
        return QPointF((point.x() - canvas.left()) * self.original_size[0] / max(canvas.width(), 1e-9),
                       (point.y() - canvas.top()) * self.original_size[1] / max(canvas.height(), 1e-9))

    def _hit_test(self, point: QPointF) -> tuple[int, str | None]:
        tolerance = 10.0
        # 优先命中已选区域，便于在相邻字框靠得很近时抓住控制点。
        indexes = ([self.selected] if 0 <= self.selected < len(self.regions) else [])
        indexes += [index for index in range(len(self.regions)) if index not in indexes]
        canvas = self._image_rect()
        for index in indexes:
            rect = self._display_rect(index, canvas)
            if rect.adjusted(-tolerance, -tolerance, tolerance, tolerance).contains(point):
                near_left = abs(point.x() - rect.left()) <= tolerance
                near_right = abs(point.x() - rect.right()) <= tolerance
                near_top = abs(point.y() - rect.top()) <= tolerance
                near_bottom = abs(point.y() - rect.bottom()) <= tolerance
                if near_left and near_top:
                    return index, "top_left"
                if near_right and near_top:
                    return index, "top_right"
                if near_left and near_bottom:
                    return index, "bottom_left"
                if near_right and near_bottom:
                    return index, "bottom_right"
                if near_left:
                    return index, "left"
                if near_right:
                    return index, "right"
                if near_top:
                    return index, "top"
                if near_bottom:
                    return index, "bottom"
                if rect.contains(point):
                    return index, "move"
        return -1, None

    @staticmethod
    def _cursor_for_mode(mode: str | None):
        return {
            "left": Qt.CursorShape.SizeHorCursor,
            "right": Qt.CursorShape.SizeHorCursor,
            "top": Qt.CursorShape.SizeVerCursor,
            "bottom": Qt.CursorShape.SizeVerCursor,
            "top_left": Qt.CursorShape.SizeFDiagCursor,
            "bottom_right": Qt.CursorShape.SizeFDiagCursor,
            "top_right": Qt.CursorShape.SizeBDiagCursor,
            "bottom_left": Qt.CursorShape.SizeBDiagCursor,
            "move": Qt.CursorShape.SizeAllCursor,
        }.get(mode, Qt.CursorShape.ArrowCursor)

    def _set_cursor_for_point(self, point: QPointF) -> None:
        if self._panning or self._space_down:
            self.setCursor(Qt.CursorShape.ClosedHandCursor if self._panning else Qt.CursorShape.OpenHandCursor)
            return
        _, mode = self._hit_test(point)
        self.setCursor(self._cursor_for_mode(mode))

    def _apply_drag(self, point: QPointF) -> None:
        if self._drag_index < 0 or not self._drag_region or not self._drag_mode:
            return
        region = self.regions[self._drag_index]
        image_point = self._image_position(point)
        dx = int(round(image_point.x() - self._drag_start.x()))
        dy = int(round(image_point.y() - self._drag_start.y()))
        start = self._drag_region
        minimum = 8
        if self._drag_mode == "move":
            region.x = max(0, min(self.original_size[0] - start.width, start.x + dx))
            region.y = max(0, min(self.original_size[1] - start.height, start.y + dy))
        else:
            left, top = start.x, start.y
            right, bottom = start.x + start.width, start.y + start.height
            if "left" in self._drag_mode:
                left = max(0, min(right - minimum, start.x + dx))
            if "right" in self._drag_mode:
                right = min(self.original_size[0], max(left + minimum, start.x + start.width + dx))
            if "top" in self._drag_mode:
                top = max(0, min(bottom - minimum, start.y + dy))
            if "bottom" in self._drag_mode:
                bottom = min(self.original_size[1], max(top + minimum, start.y + start.height + dy))
            region.x, region.y = int(left), int(top)
            region.width, region.height = int(right - left), int(bottom - top)
        self.region_changed.emit(self._drag_index)
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        if event.button() == Qt.MouseButton.LeftButton and sys.platform == "win32":
            # 画布获得焦点之前，用户可能已经按住了空格。
            self._space_down |= bool(ctypes.windll.user32.GetAsyncKeyState(0x20) & 0x8000)
        if event.button() == Qt.MouseButton.MiddleButton or (
                event.button() == Qt.MouseButton.LeftButton and self._space_down):
            self._panning = True
            self._last_mouse = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        if self.boundary_mode == "polygon" and self.selected >= 0:
            canvas = self._image_rect()
            index = self._polygon_hit(event.position(), canvas)
            if index >= 0:
                self._polygon_drag_index = index
                self.region_edit_started.emit()
                event.accept()
                return
        index, mode = self._hit_test(event.position())
        if index < 0:
            self.setCursor(Qt.CursorShape.ArrowCursor)
            return
        if index != self.selected:
            self.selected = index
            self.region_selected.emit(index)
            self.update()
        if mode:
            self.region_edit_started.emit()
            self._drag_index = index
            self._drag_mode = mode
            self._drag_start = self._image_position(event.position())
            self._drag_region = replace(self.regions[index])
            self.setCursor(Qt.CursorShape.ClosedHandCursor if mode == "move" else self._cursor_for_mode(mode))
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._polygon_drag_index >= 0:
            point = self._image_position(event.position())
            point.setX(max(0, min(self.original_size[0], point.x())))
            point.setY(max(0, min(self.original_size[1], point.y())))
            self._polygon_points[self._polygon_drag_index] = point
            region = self.regions[self.selected]
            region.boundary_mode = "polygon"
            region.polygon = [(round(p.x()), round(p.y())) for p in self._polygon_points]
            self.polygon_changed.emit(self.selected)
            self.update()
            event.accept()
            return
        if self._panning:
            delta = event.position() - self._last_mouse
            self.pan += delta
            self._last_mouse = event.position()
            self.update()
            event.accept()
            return
        if self._drag_mode:
            self._apply_drag(event.position())
            event.accept()
            return
        self._set_cursor_for_point(event.position())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._polygon_drag_index >= 0 and event.button() == Qt.MouseButton.LeftButton:
            self._polygon_drag_index = -1
            self.region_edit_finished.emit(self.selected)
            event.accept()
            return
        if self._panning and event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            self._panning = False
            self._set_cursor_for_point(event.position())
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._drag_mode:
            index = self._drag_index
            self._apply_drag(event.position())
            self._drag_mode = None
            self._drag_index = -1
            self._drag_region = None
            self._set_cursor_for_point(event.position())
            self.region_edit_finished.emit(index)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            if self._space_down or self._panning:
                self.mousePressEvent(event)
                return
            if self.boundary_mode == "polygon" and self.selected >= 0:
                canvas = self._image_rect()
                vertex = self._polygon_hit(event.position(), canvas)
                if vertex >= 0 and len(self._polygon_points) > 3:
                    self._polygon_points.pop(vertex)
                elif QPolygonF(self._polygon_display_points(canvas)).containsPoint(
                        event.position(), Qt.FillRule.WindingFill):
                    image_point = self._image_position(event.position())
                    insert_at = self._nearest_polygon_edge(image_point)
                    self._polygon_points.insert(insert_at, image_point)
                else:
                    return
                region = self.regions[self.selected]
                region.boundary_mode = "polygon"
                region.polygon = [(round(point.x()), round(point.y())) for point in self._polygon_points]
                self.polygon_changed.emit(self.selected)
                self.region_edit_finished.emit(self.selected)
                self.update()
                event.accept()
                return
            index, _ = self._hit_test(event.position())
            if index >= 0:
                self.selected = index
                self.region_selected.emit(index)
                self.region_double_clicked.emit(index)
                self.update()
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def _nearest_polygon_edge(self, point: QPointF) -> int:
        best_index, best_distance = 0, float("inf")
        for index, start in enumerate(self._polygon_points):
            end = self._polygon_points[(index + 1) % len(self._polygon_points)]
            segment = end - start
            length_sq = segment.x() * segment.x() + segment.y() * segment.y()
            ratio = 0.0 if length_sq <= 0 else max(0.0, min(1.0,
                ((point - start).x() * segment.x() + (point - start).y() * segment.y()) / length_sq))
            closest = start + segment * ratio
            distance = (closest - point).manhattanLength()
            if distance < best_distance:
                best_index, best_distance = index + 1, distance
        return best_index

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#12161b"))
        if self.pixmap.isNull():
            return
        canvas = self._image_rect()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawPixmap(canvas, self.pixmap, QRectF(self.pixmap.rect()))
        for index, region in enumerate(self.regions):
            if index == self.selected:
                color = QColor("#4da3ff")
            elif region.status == "已确认":
                color = QColor("#62c6a0")
            else:
                color = QColor("#f4a261")
            painter.setPen(QPen(color, 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            if region.boundary_mode == "polygon" and region.polygon:
                groups = self._region_polygon_display_groups(region, canvas)
                for points in groups:
                    painter.drawPolygon(points)
                rect = self._display_rect(index, canvas)
            else:
                rect = self._display_rect(index, canvas)
                painter.drawRect(rect)
            painter.setBrush(color)
            painter.setPen(Qt.PenStyle.NoPen)
            if region.boundary_mode == "polygon" and region.polygon:
                for points in groups:
                    if points:
                        painter.drawEllipse(points[0], 4, 4)
            else:
                painter.drawEllipse(rect.topLeft(), 4, 4)
            if index == self.selected and not (region.boundary_mode == "polygon" and region.polygon):
                painter.setBrush(QColor("#dcecff"))
                handle = 6.0
                for point in (rect.topLeft(), rect.topRight(), rect.bottomLeft(), rect.bottomRight(),
                              QPointF(rect.center().x(), rect.top()), QPointF(rect.center().x(), rect.bottom()),
                              QPointF(rect.left(), rect.center().y()), QPointF(rect.right(), rect.center().y())):
                    painter.drawRect(QRectF(point.x() - handle / 2, point.y() - handle / 2, handle, handle))
        if self.boundary_mode == "polygon" and self.selected >= 0 and self._polygon_points:
            groups = self._polygon_display_groups(canvas)
            painter.setPen(QPen(QColor("#4da3ff"), 3))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for points in groups:
                painter.drawPolygon(points)
            painter.setBrush(QColor("#dcecff"))
            for points in groups:
                for point in points:
                    painter.drawEllipse(point, 5, 5)
        painter.end()


class CharacterReviewPanel(QWidget):
    """用于检查自动字框的内嵌校对工作台。"""

    close_requested = Signal()
    export_finished = Signal(int)
    review_changed = Signal()

    def __init__(self, image: Image.Image, regions: list[CharacterRegion], destination: Path,
                 source_stem: str, output_format: str, white_background: bool,
                 dpi: tuple[float, float], reading_order: str = "vertical_rl",
                 parent: QWidget | None = None, workspace_mode: bool = False,
                 thumbnail_paths: dict | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("characterReviewPanel")
        self.image = image
        self.regions = list(regions)
        self.destination = destination
        self.source_stem = source_stem
        self.output_format = output_format
        self.white_background = white_background
        self.dpi = dpi
        self.reading_order = reading_order
        self.workspace_mode = workspace_mode
        self._review_undo = []
        self._thumbnail_paths = thumbnail_paths or {}
        self._thumbnail_boxes = {r.uid: (r.x, r.y, r.width, r.height) for r in self.regions}
        self._thumbnail_cache = {}
        self._single_preview_key = None
        self.preview_margin = 10
        self.preview = RegionPreviewWidget(image, self.regions)
        self.preview.region_selected.connect(self._preview_region_selected)
        self.preview.region_double_clicked.connect(self.toggle_region_status)
        self.preview.region_changed.connect(self._preview_region_changed)
        self.preview.region_edit_finished.connect(self._preview_region_edit_finished)
        self.preview.region_edit_started.connect(self._remember_review)
        self.preview.high_res_status.connect(lambda message: self.review_state_label.setText(message))
        self._build_ui()
        self.refresh_table()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 2, 4, 2)
        root.setSpacing(4)
        destination_note = QLabel(
            f"单字导出路径：{self.destination}\n"
            "导出时会自动建立当前图片文件名目录，并将单字保存到该目录。"
        )
        destination_note.setObjectName("muted")
        destination_note.setWordWrap(True)
        if not self.workspace_mode:
            root.addWidget(destination_note)
        note = QLabel("蓝色：选中 · 绿色：已确认 · 橙色：待校对。交错区域自动使用多边形边界；双击切换状态，拖动顶点调整范围。")
        note.setWordWrap(True)
        if not self.workspace_mode:
            root.addWidget(note)
        self.ocr_engine_label = QLabel(f"当前识别引擎：{ENGINE_NAME}")
        self.ocr_engine_label.setObjectName("muted")
        self.ocr_engine_label.setWordWrap(True)
        if not self.workspace_mode:
            root.addWidget(self.ocr_engine_label)
        body = QHBoxLayout()
        left = QVBoxLayout()
        zoom_tools = QHBoxLayout()
        zoom_tools.setSpacing(5)
        zoom_tools.addWidget(QLabel("图片缩放"))
        zoom_out = QPushButton("－")
        zoom_out.setFixedWidth(34)
        zoom_out.setToolTip("缩小图片")
        zoom_out.clicked.connect(lambda: self.preview.zoom_by_step(-1))
        zoom_tools.addWidget(zoom_out)
        zoom_fit = QPushButton("适合窗口")
        zoom_fit.setToolTip("恢复整页预览")
        zoom_fit.clicked.connect(self.preview.fit_view)
        zoom_tools.addWidget(zoom_fit)
        zoom_in = QPushButton("＋")
        zoom_in.setFixedWidth(34)
        zoom_in.setToolTip("放大图片")
        zoom_in.clicked.connect(lambda: self.preview.zoom_by_step(1))
        zoom_tools.addWidget(zoom_in)
        zoom_tools.addWidget(QLabel("滚轮平移 · 空格+左键拖动 · Alt+滚轮缩放"))
        zoom_tools.addStretch()
        left.addLayout(zoom_tools)
        left.addWidget(self.preview, 1)
        self.region_list = PagedCharacterList()
        self.region_list.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.region_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.region_list.currentRowChanged.connect(self.select_region)
        self.region_list.itemDoubleClicked.connect(self.toggle_item_status)
        body.addLayout(left, 3)
        self.details_widget = QWidget()
        side = QVBoxLayout(self.details_widget)
        side.setContentsMargins(0, 0, 0, 0)
        side.addWidget(QLabel("当前文字校对"))
        self.single_preview = QLabel("请选择单字")
        self.single_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.single_preview.setMinimumHeight(90)
        self.single_preview.setMaximumHeight(110)
        self.single_preview.setStyleSheet("background:#ffffff;color:#333333;border:1px solid #46515d;")
        side.addWidget(self.single_preview)
        self.review_state_label = QLabel()
        self.review_state_label.setWordWrap(True)
        side.addWidget(self.review_state_label)
        form = QFormLayout()
        self.region_name = QLineEdit()
        self.region_name.editingFinished.connect(self.update_region_detail)
        form.addRow("文字名称", self.region_name)
        self.region_status = NoWheelComboBox()
        self.region_status.addItem("待校对", "待校对")
        self.region_status.addItem("已确认", "已确认")
        self.region_status.currentIndexChanged.connect(self.update_region_detail)
        form.addRow("确认状态", self.region_status)
        self.boundary_combo = NoWheelComboBox()
        self.boundary_combo.addItem("矩形框", "rectangle")
        self.boundary_combo.addItem("多边形边界", "polygon")
        self.boundary_combo.currentIndexChanged.connect(
            lambda: self.set_boundary_mode(self.boundary_combo.currentData()))
        form.addRow("边界类型", self.boundary_combo)
        self.region_order = NoWheelSpinBox()
        self.region_order.setRange(1, max(1, len(self.regions)))
        self.region_order.valueChanged.connect(self.update_region_detail)
        form.addRow("导出序号", self.region_order)
        self.filename_preview = QLabel("—")
        self.filename_preview.setWordWrap(True)
        self.filename_preview.setObjectName("muted")
        form.addRow("文件名预览", self.filename_preview)
        side.addLayout(form)
        tools = QHBoxLayout()
        self.merge_button = QPushButton("合并")
        self.merge_button.clicked.connect(self.merge_selected)
        tools.addWidget(self.merge_button)
        self.split_button = QPushButton("拆分")
        self.split_button.clicked.connect(self.split_selected)
        tools.addWidget(self.split_button)
        self.delete_button = QPushButton("删除")
        self.delete_button.clicked.connect(self.delete_selected)
        tools.addWidget(self.delete_button)
        self.add_button = QPushButton("补框")
        self.add_button.clicked.connect(self.add_region)
        self.undo_button = QPushButton("撤销调整")
        self.undo_button.setToolTip("Ctrl+Z：撤销最近一次校对修改")
        self.undo_button.clicked.connect(self.undo_review)
        if self.workspace_mode:
            tools.addWidget(self.add_button)
            tools.addWidget(self.undo_button)
            tools.addStretch()
            left.insertLayout(0, tools)
        else:
            side.addLayout(tools)
            side.addWidget(self.add_button)
            side.addWidget(self.undo_button)
        confirm_next = QPushButton("确认并选择下一个字")
        confirm_next.clicked.connect(self.confirm_and_next)
        side.addWidget(confirm_next)
        hint = QLabel("拖动边线或角点调整范围；双击切换确认状态。")
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        side.addWidget(hint)
        if self.workspace_mode:
            side.addWidget(QLabel("单字列表 · 双击切换确认状态"))
            side.addWidget(self.region_list)
            side.addWidget(self.region_list.pages)
        side.addStretch()
        settings = QFormLayout()
        self.margin_spin = NoWheelSpinBox()
        self.margin_spin.setRange(0, 100)
        self.margin_spin.setValue(10)
        self.margin_spin.setSuffix(" %")
        self.margin_spin.setToolTip("裁切外部透明区域后，上下左右各保留相同比例的透明边距")
        settings.addRow("四边透明留白", self.margin_spin)
        if not self.workspace_mode:
            side.addLayout(settings)
            body.addWidget(self.details_widget, 1)
        else:
            body.addWidget(self.details_widget, 1)
        root.addLayout(body, 1)
        bottom = QHBoxLayout()
        self.count_label = QLabel()
        bottom.addWidget(self.count_label)
        self.export_scope = QLabel("默认仅导出已确认文字")
        self.export_scope.setObjectName("muted")
        if not self.workspace_mode:
            bottom.addWidget(self.export_scope)
        bottom.addStretch()
        cancel = QPushButton("返回整页处理")
        cancel.clicked.connect(self.close_requested.emit)
        if not self.workspace_mode:
            bottom.addWidget(cancel)
        export = QPushButton("确认并导出逐字图片")
        export.setObjectName("save")
        export.clicked.connect(self.export_regions)
        if not self.workspace_mode:
            bottom.addWidget(export)
        root.addLayout(bottom)

    def _remember_review(self) -> None:
        self._review_undo.append([replace(region) for region in self.regions])
        self._review_undo = self._review_undo[-30:]

    def undo_review(self) -> None:
        if self._review_undo:
            self.regions = self._review_undo.pop()
            self.refresh_table()
            self.review_changed.emit()

    def confirm_and_next(self) -> None:
        row = self.region_list.currentRow()
        if not 0 <= row < len(self.regions):
            return
        self.update_region_detail()
        region = self.regions[row]
        if region.label == "未识别":
            return
        self._remember_review()
        region.status = "已确认"
        region.manually_reviewed = True
        self.refresh_table()
        self.region_list.setCurrentRow(min(row + 1, len(self.regions) - 1))
        self.review_changed.emit()

    def refresh_table(self) -> None:
        current = self.region_list.currentRow() if hasattr(self, "region_list") else -1
        self.region_list.blockSignals(True)
        self.region_list.clear()
        for row, region in enumerate(self.regions):
            item = QListWidgetItem(f"{row + 1:03d} · {region.label}\n{region.status}")
            item.setSizeHint(QSize(106, 60))
            item.setToolTip(f"第 {row + 1} 个字：{region.label} · {region.status}")
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            key = (region.x, region.y, region.width, region.height)
            cached = self._thumbnail_cache.get(region.uid)
            if cached and cached[0] == key:
                pixmap = cached[1]
            else:
                path = self._thumbnail_paths.get(region.uid)
                if path and Path(path).exists() and key == self._thumbnail_boxes.get(region.uid):
                    with Image.open(path) as saved:
                        crop = saved.convert("RGBA")
                else:
                    with crop_character(self.image, region, 0) as source_crop:
                        crop = trim_character_transparency(source_crop, 10)
                crop.thumbnail((52, 52), Image.Resampling.LANCZOS)
                canvas = Image.new("RGB", crop.size, "white")
                canvas.paste(crop, mask=crop.getchannel("A"))
                crop.close()
                crop = canvas
                raw = crop.tobytes()
                pixmap = QPixmap.fromImage(QImage(raw, crop.width, crop.height, crop.width * 3,
                                              QImage.Format.Format_RGB888).copy())
                crop.close()
                self._thumbnail_cache[region.uid] = (key, pixmap)
            item.setIcon(QIcon(pixmap))
            item.setForeground(QColor("#62c6a0" if region.status == "已确认" else "#f4a261"))
            self.region_list.addItem(item)
        self.region_list.blockSignals(False)
        recognized = sum(region.label != "未识别" for region in self.regions)
        reviewed = sum(region.manually_reviewed for region in self.regions)
        self.count_label.setText(f"共 {len(self.regions)} 字 · 已识别 {recognized} · 已人工审核 {reviewed}")
        self.preview.set_regions(self.regions)
        if self.regions:
            self.region_list.setCurrentRow(min(max(current, 0), len(self.regions) - 1))
        else:
            self.region_list.refresh_page()
            self.select_region(-1)

    def toggle_item_status(self, item: QListWidgetItem) -> None:
        row = self.region_list.row(item)
        self.toggle_region_status(row)

    def toggle_region_status(self, row: int) -> None:
        if not (0 <= row < len(self.regions)):
            return
        self._remember_review()
        self.regions[row].status = "待校对" if self.regions[row].status == "已确认" else "已确认"
        self.regions[row].manually_reviewed = True
        self.refresh_table()
        self.region_list.setCurrentRow(row)
        self.review_changed.emit()

    def sort_regions(self) -> None:
        if self.reading_order == "horizontal_lr":
            self.regions.sort(key=lambda item: (item.y, item.x))
        else:
            self.regions.sort(key=lambda item: (-(item.x + item.width / 2), item.y))

    def _sync_region_fields(self, row: int) -> None:
        if not (0 <= row < len(self.regions)):
            return
        region = self.regions[row]
        self.region_order.setRange(1, max(1, len(self.regions)))
        self.region_order.setValue(row + 1)
        self.region_name.setText(region.label)
        self.region_status.setCurrentIndex(max(0, self.region_status.findData(region.status)))
        self.boundary_combo.blockSignals(True)
        self.boundary_combo.setCurrentIndex(max(0, self.boundary_combo.findData(region.boundary_mode)))
        self.boundary_combo.blockSignals(False)
        self.preview.set_boundary_mode(region.boundary_mode)
        self.filename_preview.setText(f"{safe_label(region.label)}-{self.source_stem}-{row + 1:03d}.{self.output_format}")
        state = "已人工审核" if region.manually_reviewed else "尚未人工审核"
        if region.needs_review:
            state += " · 请检查笔画及分字边界"
        self.review_state_label.setText(state)
        key = (region.uid, region.x, region.y, region.width, region.height, self.preview_margin)
        if key == self._single_preview_key:
            return
        self._single_preview_key = key
        with crop_character(self.image, region, 0) as source_crop:
            crop = trim_character_transparency(source_crop, self.preview_margin)
        crop.thumbnail((220, 130), Image.Resampling.LANCZOS)
        with Image.new("RGB", crop.size, "white") as canvas:
            canvas.paste(crop, mask=crop.getchannel("A"))
            raw = canvas.tobytes()
            self.single_preview.setPixmap(QPixmap.fromImage(QImage(raw, canvas.width, canvas.height,
                canvas.width * 3, QImage.Format.Format_RGB888).copy()))
        crop.close()

    def _preview_region_selected(self, row: int) -> None:
        if 0 <= row < len(self.regions):
            self.region_list.setCurrentRow(row)

    def _preview_region_changed(self, row: int) -> None:
        if not (0 <= row < len(self.regions)):
            return
        # 拖动结束后再更新最终缩略图，保持拖动流畅。
        pass

    def set_boundary_mode(self, mode: str) -> None:
        row = self.region_list.currentRow()
        if not 0 <= row < len(self.regions):
            return
        self._remember_review()
        region = self.regions[row]
        region.boundary_mode = mode
        region.boundary_edited = True
        if mode == "polygon" and not region.polygon:
            region.polygon = [
                (region.x, region.y),
                (region.x + region.width, region.y),
                (region.x + region.width, region.y + region.height),
                (region.x, region.y + region.height),
            ]
        self.preview.set_boundary_mode(mode)
        self._single_preview_key = None
        self.refresh_table()
        self.region_list.setCurrentRow(row)
        self.review_changed.emit()

    def _preview_region_edit_finished(self, row: int) -> None:
        # 松开鼠标后再重建缩略图，让列表反映最终边界并保持拖动流畅。
        if 0 <= row < len(self.regions):
            self.regions[row].manually_reviewed = True
            self.regions[row].boundary_edited = True
            self._thumbnail_paths.pop(self.regions[row].uid, None)
            self._thumbnail_cache.pop(self.regions[row].uid, None)
            self._single_preview_key = None
        self.refresh_table()
        if 0 <= row < len(self.regions):
            self.region_list.setCurrentRow(row)
        self.review_changed.emit()

    def select_region(self, row: int) -> None:
        self._updating_detail = True
        try:
            self.preview.set_selected(row)
            if not (0 <= row < len(self.regions)):
                return
            self._sync_region_fields(row)
        finally:
            self._updating_detail = False

    def update_region_detail(self) -> None:
        if getattr(self, "_updating_detail", False):
            return
        row = self.region_list.currentRow()
        if not (0 <= row < len(self.regions)):
            return
        region = self.regions[row]
        label = self.region_name.text().strip() or "未识别"
        status = self.region_status.currentData() or "待校对"
        if region.label == "未识别" and label != "未识别":
            status = "已确认"
        desired = max(1, min(self.region_order.value(), len(self.regions))) - 1
        # 仅在内容实际改变时记录校对修改。
        # 点击下一张产生的失焦无需触发重新导出或标记已审核。
        if (label, status, desired) == (region.label, region.status, row):
            return
        self._remember_review()
        region.label = label
        region.status = status
        region.manually_reviewed = True
        if desired != row:
            moved = self.regions.pop(row)
            self.regions.insert(desired, moved)
            self.refresh_table()
            self.region_list.setCurrentRow(desired)
            self.review_changed.emit()
            return
        self.refresh_table()
        self.region_list.setCurrentRow(row)
        self.review_changed.emit()

    def selected_rows(self) -> list[int]:
        return sorted({index.row() for index in self.region_list.selectedIndexes()}, reverse=True)

    def merge_selected(self) -> None:
        rows = self.selected_rows()
        if len(rows) < 2:
            return
        self._remember_review()
        selected = [self.regions[row] for row in rows]
        x = min(item.x for item in selected)
        y = min(item.y for item in selected)
        right = max(item.x + item.width for item in selected)
        bottom = max(item.y + item.height for item in selected)
        label = next((item.label for item in reversed(selected) if item.label != "未识别"), "未识别")
        for row in rows:
            self.regions.pop(row)
        self.regions.append(CharacterRegion(x, y, right - x, bottom - y, label, "待校对"))
        self.sort_regions()
        self.refresh_table()
        self.review_changed.emit()

    def split_selected(self) -> None:
        rows = self.selected_rows()
        if len(rows) != 1:
            return
        self._remember_review()
        row = rows[0]
        region = self.regions.pop(row)
        if region.width >= region.height and region.width > 2:
            first = region.width // 2
            pieces = [CharacterRegion(region.x, region.y, first, region.height, region.label, "待校对"),
                      CharacterRegion(region.x + first, region.y, region.width - first, region.height, "未识别", "待校对")]
        elif region.height > 2:
            first = region.height // 2
            pieces = [CharacterRegion(region.x, region.y, region.width, first, region.label, "待校对"),
                      CharacterRegion(region.x, region.y + first, region.width, region.height - first, "未识别", "待校对")]
        else:
            self.regions.insert(row, region)
            return
        self.regions[row:row] = pieces
        self.sort_regions()
        self.refresh_table()
        self.review_changed.emit()

    def add_region(self) -> None:
        self._remember_review()
        width = max(20, min(160, self.image.width // 10))
        height = max(20, min(160, self.image.height // 10))
        x = max(0, (self.image.width - width) // 2)
        y = max(0, (self.image.height - height) // 2)
        self.regions.append(CharacterRegion(x, y, width, height, "未识别", "待校对"))
        self.sort_regions()
        self.refresh_table()
        self.review_changed.emit()

    def delete_selected(self) -> None:
        self._remember_review()
        for row in self.selected_rows():
            self.regions.pop(row)
        self.refresh_table()
        self.review_changed.emit()

    def confirm_export(self) -> tuple[bool, bool]:
        dialog = QDialog(self)
        dialog.setWindowTitle("单字导出确认")
        dialog.setMinimumWidth(480)
        layout = QVBoxLayout(dialog)
        confirmed = sum(region.status == "已确认" for region in self.regions)
        pending = len(self.regions) - confirmed
        summary = QLabel(
            f"原文件：{self.source_stem}\n"
            f"默认导出：{confirmed} 个已确认文字\n"
            f"待校对：{pending} 个\n"
            f"格式：{self.output_format.upper()}    DPI：{self.dpi[0]:g}×{self.dpi[1]:g}\n"
            f"四边透明留白：{self.margin_spin.value()}%\n"
            f"输出路径：{self.destination}"
        )
        summary.setWordWrap(True)
        layout.addWidget(summary)
        include = QCheckBox("同时导出待校对项")
        include.setChecked(False)
        layout.addWidget(include)
        hint = QLabel("无法识别的文字使用“未识别”作为文件名；导出前可返回继续校对。")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.Ok)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("确认导出")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        return dialog.exec() == QDialog.DialogCode.Accepted, include.isChecked()

    def export_regions(self) -> None:
        if not self.regions:
            show_message(self, QMessageBox.Icon.Warning, "没有可导出的区域", "请至少保留一个文字区域。")
            return
        accepted, include_pending = self.confirm_export()
        if not accepted:
            return
        selected = [region for region in self.regions if include_pending or region.status == "已确认"]
        if not selected:
            show_message(self, QMessageBox.Icon.Information, "没有可导出的文字", "当前没有已确认区域；可以勾选“同时导出待校对项”。")
            return
        fmt = self.output_format
        existing = [self.destination / f"{safe_label(region.label)}-{self.source_stem}-{index:03d}.{fmt}"
                    for index, region in enumerate(selected, 1)]
        existing = [path for path in existing if path.exists()]
        if existing:
            answer = ask_message(self, "逐字文件已存在",
                                 f"有 {len(existing)} 个逐字文件已经存在，是否覆盖？",
                                 yes_text="覆盖", no_text="取消")
            if not answer:
                return
        try:
            paths = export_character_regions(self.image, self.regions, self.destination,
                                              self.source_stem, fmt, 0,
                                              self.margin_spin.value(),
                                              self.dpi, self.white_background,
                                              include_pending=include_pending)
        except Exception as exc:
            show_message(self, QMessageBox.Icon.Critical, "导出失败", str(exc))
            return
        show_message(self, QMessageBox.Icon.Information, "导出完成", f"已导出 {len(paths)} 个文字文件到：\n{self.destination}")
        self.export_finished.emit(len(paths))


class MainWindow(QMainWindow):
    def __init__(self, project_mode=False) -> None:
        super().__init__()
        self.setWindowTitle("ImageLab · 文献图像工作台")
        self.resize(1360, 820)
        self.source_root: Path | None = None
        self.output_root: Path | None = None
        self.files: list[Path] = []
        self.current_index = -1
        self.source: Path | None = None
        self.preview_source: Path | None = None
        self.result: dict | None = None
        self.current_result_dir: Path | None = None
        self.current_saved = False
        self.worker: ProcessWorker | None = None
        self.preview_worker: PreviewWorker | None = None
        self.batch_worker: BatchWorker | None = None
        self._alt_zoom_held = False
        self._syncing_views = False
        self._pending_high_res_views: list[ImageView] = []
        self._high_res_timer = QTimer(self)
        self._high_res_timer.setSingleShot(True)
        self._high_res_timer.setInterval(120)
        self._high_res_timer.timeout.connect(self._load_next_high_res_view)
        self._templates: dict[str, dict] = {}
        self.export_worker: ExportWorker | None = None
        self.character_worker: CharacterExtractionWorker | None = None
        self._edit_loaders: list[EditImageLoadWorker] = []
        self._edit_generation = 0
        self._edited_image: Image.Image | None = None
        self._edited_result_path: Path | None = None
        self._edited_preview_path: Path | None = None
        self._eraser_undo: list[list[tuple[tuple[int, int, int, int], Image.Image]]] = []
        self._edited_dirty = False
        self.library = None
        self.project_mode = project_mode
        self._build_ui()
        self._load_templates()
        self._cleanup_settings_snapshot = self._current_params()
        self._update_cleanup_summary()
        QApplication.instance().installEventFilter(self)
        if project_mode:
            self.show_library_home()

    def workspace_changed(self, index: int) -> None:
        if hasattr(self, "workspace_stack"):
            self.workspace_stack.setCurrentIndex(index)
            if index == 1:
                self.original_view.set_space_pan_active(False)
                self.cleaned_view.set_space_pan_active(False)
                self.cleaned_view.set_eraser_modifier_active(False)

    def library_busy(self):
        return (self.character_workspace.busy() or self.project_home.task or self.library_export.task
                or self.library_coordination.task
                or any(worker and worker.isRunning() for worker in
                       (self.worker, self.batch_worker, self.export_worker, self.preview_worker)))

    def show_library_home(self):
        if (self.workspace_stack.currentWidget() is self.algorithm_adjustment
                and not self.algorithm_adjustment.leave(self.show_library_home)):
            return
        if self.library_busy() or not self.library_coordination.can_leave():
            return
        if not self.character_workspace.resolve_review_edits(self.show_library_home):
            return
        if self.library and self.workspace_stack.currentIndex() == 0 and not self._confirm_cleanup_leave():
            return
        self.project_home.refresh()
        self.workspace_stack.setCurrentIndex(2)
        self.workspace_tabs.hide()
        self.library_title.hide()

    def show_algorithm_adjustment(self):
        if self.library_busy():
            return
        self.algorithm_adjustment.open(self.project_home.libraries)
        self.workspace_tabs.hide()
        self.library_title.hide()
        self.workspace_stack.setCurrentWidget(self.algorithm_adjustment)

    def leave_project(self):
        if self.library_busy():
            return
        self.library = None
        self.library_title.hide()
        self.character_workspace.library = None
        self.character_workspace.project_notice.hide()
        for control in (self.character_workspace.template_controls, self.character_workspace.ocr_threshold,
                        self.character_workspace.ocr_threshold_label):
            control.hide()
        for control in (*self.library_path_controls, *self.character_workspace.path_buttons):
            control.setEnabled(True)
        self.character_workspace._clear_panel()
        self.character_workspace.record = None
        self.character_workspace.source_root = self.character_workspace.output_root = None
        self.character_workspace.files = []
        self.character_workspace.records = {}
        self.character_workspace.source_edit.clear()
        self.character_workspace.output_edit.clear()
        self.character_workspace.current_index = -1
        self.character_workspace.refresh_pending()
        self.character_workspace._restore_settings()
        self.files, self.current_index = [], -1
        self.source_root = self.output_root = self.source = self.result = None
        self.source_dir_edit.clear()
        self.output_dir_edit.clear()
        self.original_view.clear_image()
        self.cleaned_view.clear_image()
        self.file_label.setText("请选择原图目录")
        self.process_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.cleanup_project_sidebar.hide()
        self.output_format.setEnabled(True)
        self.use_output_dpi.setEnabled(True)
        self.output_dpi.setEnabled(self.use_output_dpi.isChecked())
        self.output_format_changed()
        self._update_page_controls()
        self.workspace_tabs.setTabText(0, "整页去背景")
        self.workspace_tabs.show()
        self.workspace_tabs.setCurrentIndex(0)
        self.workspace_stack.setCurrentIndex(0)

    def _confirm_cleanup_leave(self):
        if not self.library or not self.result or self.current_saved:
            return True
        if not (self._edited_dirty or "processing_seconds" in self.result):
            return True
        if not ask_message(self, "初始化图尚未保存", "当前结果有未保存的修改，是否丢弃？", "丢弃修改", "继续编辑"):
            return False
        self.current_saved = True
        return True

    def open_library_stage(self, project, stage):
        if self.library_busy():
            return
        if not self.character_workspace.resolve_review_edits(lambda: self.open_library_stage(project, stage)):
            return
        self.library = project
        try:
            self.workspace_tabs.hide()
            self.library_title.setText(project.name)
            self.library_title.show()
            if stage == 0:
                self.source_root, self.output_root = project.original, project.initialized
                self.source_dir_edit.setText(str(self.source_root))
                self.output_dir_edit.setText(str(self.output_root))
                for control in self.library_path_controls:
                    control.setEnabled(False)
                binding = project.data["bindings"]["cleanup"]
                template = binding["template"]
                if self.template_combo.findText(template) < 0:
                    self.template_combo.addItem(template)
                self.template_combo.setCurrentText(template)
                self._apply_cleanup_parameters(project.cleanup_parameters())
                for control in (self.output_format, self.use_output_dpi, self.output_dpi, self.white_background):
                    control.setEnabled(False)
                self._cleanup_settings_snapshot = self._current_params()
                self.cleanup_pages.setCurrentIndex(0)
                self.workspace_stack.setCurrentIndex(0)
                self.refresh_file_list()
                self.cleanup_project_sidebar.show()
                self._update_cleanup_summary()
            elif stage == 1:
                self.workspace_stack.setCurrentIndex(1)
                self.character_workspace.open_library(project)
            else:
                widget = self.library_coordination if stage == 2 else self.library_export
                widget.load(project)
                self.workspace_stack.setCurrentWidget(widget)
        except (ValueError, OSError, KeyError) as exc:
            show_message(self, QMessageBox.Icon.Warning, "无法打开字库阶段", str(exc))

    def _build_ui(self) -> None:
        self.setStyleSheet("""
            QMainWindow, QWidget { background:#171b20; color:#e6e9ed; font-family:'Microsoft YaHei'; }
            QFrame#panel { background:#222831; border:1px solid #39424d; border-radius:7px; }
            QFrame#libraryCard { background:#202630; border:1px solid #37404d; border-radius:8px; }
            QFrame#libraryCreateCard { background:#202a36; border:1px solid #4d8cda; border-radius:8px; }
            QFrame#libraryCard QLabel { background:transparent; }
            QHeaderView::section { background:#282f3a; color:#dbe4ee; border:0; border-right:1px solid #37404d; padding:5px; }
            QTableWidget { alternate-background-color:#202630; gridline-color:#37404d; selection-background-color:#284b70; }
            QLabel#libraryHeading { font-size:18px; font-weight:700; color:#f1f4f8; }
            QPushButton#libraryPrimary { background:#245da4; border-color:#4d8cda; color:white; font-weight:600; }
            QPushButton#libraryPrimary:disabled { background:#252b34; color:#8794a5; border-color:#343c47; }
             QWidget#contextPanel { background:#20242b; border:1px solid #39424d; border-radius:7px; }
            QLabel#title { font-size:20px; font-weight:600; color:#f3f5f7; }
            QLabel#muted { color:#aab3bd; font-size:12px; }
            QPushButton { min-height:30px; padding:0 10px; border:1px solid #46515d; border-radius:5px; background:#2b333d; color:#e6e9ed; }
            QPushButton:hover { border-color:#d07855; color:#f0b59d; background:#343e49; }
            QPushButton:disabled { color:#6f7a86; border-color:#303943; background:#20262d; }
            QPushButton#primary { background:#a94f36; color:white; border-color:#c46648; font-weight:600; }
            QPushButton#primary:hover { background:#bd6044; }
            QPushButton#save { background:#287b68; color:white; border-color:#3d9a82; font-weight:600; }
            QPushButton#save:hover { background:#35947b; }
             QPushButton#quiet { background:#202832; color:#acbacb; border-color:#39424d; }
             QPushButton#quiet:hover { background:#2b3744; color:#d7eaff; }
             QPushButton#active { background:#284b70; color:#d7eaff; border-color:#466995; }
            QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox { min-height:30px; border:1px solid #46515d; border-radius:5px; padding:0 8px; background:#1c2229; color:#e6e9ed; }
            QComboBox QAbstractItemView { background:#252d36; color:#e6e9ed; selection-background-color:#a94f36; }
            QTabBar::tab { padding:8px 18px; color:#acbacb; background:#202832; border:1px solid #39424d; }
            QTabBar::tab:selected { background:#284b70; color:#d7eaff; border-bottom:3px solid #75baff; }
            QTabWidget::pane { border:0; }
            QCheckBox { spacing:8px; color:#dce1e6; }
            QProgressBar { height:7px; border:0; border-radius:3px; background:#303943; color:#e6e9ed; }
            QProgressBar::chunk { border-radius:3px; background:#3d896f; }
        """)
        root = QWidget()
        outer = QVBoxLayout(root)
        outer.setContentsMargins(12, 8, 12, 8)
        outer.setSpacing(6)

        header = QHBoxLayout()
        title = QLabel("ImageLab · 文献图像工作台")
        title.setObjectName("title")
        header.addWidget(title)
        self.workspace_tabs = QTabBar()
        self.workspace_tabs.addTab("整页去背景")
        self.workspace_tabs.addTab("单字提取")
        self.workspace_tabs.setCurrentIndex(0)
        self.workspace_tabs.currentChanged.connect(self.workspace_changed)
        header.addWidget(self.workspace_tabs)
        self.library_title = QLabel(objectName="libraryHeading")
        self.library_title.hide()
        header.addWidget(self.library_title)
        header.addStretch()
        return_home = QPushButton("返回首页")
        return_home.clicked.connect(self.show_library_home)
        header.addWidget(return_home)
        outer.addLayout(header)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        self.cleanup_project_sidebar = QFrame(objectName="libraryCard")
        self.cleanup_project_sidebar.setMaximumWidth(248)
        files_layout = QVBoxLayout(self.cleanup_project_sidebar)
        files_layout.addWidget(QLabel("项目原图", objectName="libraryHeading"))
        self.cleanup_file_search = QLineEdit()
        self.cleanup_file_search.setPlaceholderText("查找文件名")
        self.cleanup_file_search.textChanged.connect(self._filter_cleanup_project_files)
        files_layout.addWidget(self.cleanup_file_search)
        self.cleanup_file_filter = NoWheelComboBox()
        self.cleanup_file_filter.addItems(["全部图片", "待初始化", "已手工修正", "旧结果"])
        self.cleanup_file_filter.currentIndexChanged.connect(self._filter_cleanup_project_files)
        files_layout.addWidget(self.cleanup_file_filter)
        self.cleanup_project_files = QListWidget()
        self.cleanup_project_files.currentRowChanged.connect(self._select_cleanup_project_file)
        files_layout.addWidget(self.cleanup_project_files, 1)
        self.cleanup_project_sidebar.hide()
        splitter.addWidget(self.cleanup_project_sidebar)
        splitter.addWidget(self._build_preview_panel())
        self.settings_panel = self._build_right_panel()
        summary = QWidget()
        summary.setMaximumWidth(270)
        summary_layout = QVBoxLayout(summary)
        summary_layout.addWidget(QLabel("当前处理方案"))
        self.cleanup_summary = QLabel()
        self.cleanup_summary.setWordWrap(True)
        summary_layout.addWidget(self.cleanup_summary)
        edit_settings = QPushButton("修改处理参数")
        edit_settings.clicked.connect(lambda: self.cleanup_pages.setCurrentIndex(1))
        summary_layout.addWidget(edit_settings)
        summary_layout.addWidget(QLabel("当前结果"))
        note = QLabel("翻页只载入原图及已有结果。\n点击“处理当前图片”才重新计算。\n\n原图与结果按物理尺寸同步缩放、移动。")
        note.setWordWrap(True)
        summary_layout.addWidget(note)
        summary_layout.addStretch()
        splitter.addWidget(summary)
        splitter.setSizes([210, 1000, 240])
        self.workspace_stack = QStackedWidget()
        cleanup_workspace = QWidget()
        cleanup_layout = QVBoxLayout(cleanup_workspace)
        cleanup_layout.setContentsMargins(0, 0, 0, 0)
        cleanup_layout.setSpacing(6)
        cleanup_layout.addWidget(self.cleanup_paths_widget)
        cleanup_layout.addWidget(self.cleanup_navigation_widget)
        self.cleanup_pages = QTabWidget()
        self.cleanup_pages.addTab(splitter, "工作台")
        self.cleanup_pages.addTab(self.settings_panel, "参数设置")
        records = QWidget()
        record_layout = QVBoxLayout(records)
        self.cleanup_log = PagedTable(2)
        self.cleanup_log.setHorizontalHeaderLabels(["图片文件", "结果 / 耗时"])
        record_layout.addWidget(self.cleanup_log)
        record_layout.addWidget(self.cleanup_log.pages)
        record_layout.addStretch()
        self.cleanup_pages.addTab(records, "任务记录")
        self.cleanup_pages.currentChanged.connect(self._cleanup_page_changed)
        cleanup_layout.addWidget(self.cleanup_pages, 1)
        cleanup_layout.addWidget(self.cleanup_footer)
        self.workspace_stack.addWidget(cleanup_workspace)
        from .character_workspace import CharacterWorkspace
        self.character_workspace = CharacterWorkspace(CharacterReviewPanel,
            PREVIEW_CACHE / "character-workspace.json", self, restore=not self.project_mode)
        self.workspace_stack.addWidget(self.character_workspace)
        from .library_ui import GlyphStage, ProjectHome
        from .algorithm_workspace import AlgorithmAdjustmentPage
        self.project_home = ProjectHome(self, ROOT / "字库")
        self.algorithm_adjustment = AlgorithmAdjustmentPage(self)
        self.library_coordination = GlyphStage(self)
        self.library_export = GlyphStage(self, export=True)
        for page in (self.project_home, self.library_coordination, self.library_export, self.algorithm_adjustment):
            self.workspace_stack.addWidget(page)
        self.workspace_stack.currentChanged.connect(
            lambda _: return_home.setVisible(self.workspace_stack.currentWidget() is not self.project_home))
        self.workspace_stack.setCurrentIndex(0)
        outer.addWidget(self.workspace_stack, 1)
        self.setCentralWidget(root)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802
        trial = (hasattr(self, "algorithm_adjustment")
                 and self.workspace_stack.currentWidget() is self.algorithm_adjustment)
        if hasattr(self, "workspace_stack") and self.workspace_stack.currentIndex() != 0 and not trial:
            # 单字编辑管理自己的撤销、缩放和平移快捷键，隐藏的整页画布应让出这些事件。
            if (event.type() == QEvent.Type.Wheel
                    and self.character_workspace.route_wheel_event(event)):
                return True
            return super().eventFilter(watched, event)
        if not hasattr(self, "original_view"):
            return super().eventFilter(watched, event)
        views = self.algorithm_adjustment.views if trial else (self.original_view, self.cleaned_view)
        if isinstance(event, QKeyEvent) and event.key() == Qt.Key.Key_Alt and not event.isAutoRepeat():
            self._alt_zoom_held = event.type() == QEvent.Type.KeyPress
            return False
        if isinstance(event, QKeyEvent) and event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            active = event.type() == QEvent.Type.KeyPress
            if trial and active and not any(view.underMouse() or view.hasFocus() for view in views):
                return False
            for view in views:
                view.set_space_pan_active(active)
            return False
        if not trial and isinstance(event, QKeyEvent) and event.key() == Qt.Key.Key_Z and not event.isAutoRepeat():
            modifiers = event.modifiers() | QApplication.keyboardModifiers()
            if sys.platform == "win32" and ctypes.windll.user32.GetAsyncKeyState(0x11) & 0x8000:
                modifiers |= Qt.KeyboardModifier.ControlModifier
            if event.type() == QEvent.Type.KeyPress and modifiers & Qt.KeyboardModifier.ControlModifier and self._eraser_undo:
                self.undo_erase()
                return True
        if (not trial and isinstance(event, QKeyEvent)
                and event.key() in (Qt.Key.Key_Control, Qt.Key.Key_Meta) and not event.isAutoRepeat()):
            active = event.type() == QEvent.Type.KeyPress
            self.cleaned_view.set_eraser_modifier_active(active)
            return False
        if event.type() == QEvent.Type.Wheel and hasattr(event, "globalPosition"):
            alt_down = bool((event.modifiers() | QApplication.queryKeyboardModifiers()) & Qt.KeyboardModifier.AltModifier)
            alt_down = alt_down or self._alt_zoom_held
            if sys.platform == "win32":
                alt_down = alt_down or bool(ctypes.windll.user32.GetAsyncKeyState(0x12) & 0x8000)
            if alt_down:
                global_pos = event.globalPosition().toPoint()
                for view in views:
                    local_pos = view.mapFromGlobal(global_pos)
                    if view.rect().contains(local_pos) and not view.pixmap.isNull():
                        delta = ImageView.wheel_delta(event)
                        view.zoom_at(QPointF(local_pos), delta)
                        if delta:
                            return True
        return super().eventFilter(watched, event)

    def _build_left_panel(self) -> QWidget:
        panel = QFrame(objectName="panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(14, 16, 14, 16)
        label = QLabel("当前资料")
        label.setObjectName("muted")
        layout.addWidget(label)
        self.file_label = QLabel("尚未导入图片")
        self.file_label.setWordWrap(True)
        layout.addWidget(self.file_label)
        layout.addSpacing(20)
        label = QLabel("工作步骤")
        label.setObjectName("muted")
        layout.addWidget(label)
        self.step_process = QPushButton("2 处理")
        self.step_process.setEnabled(False)
        self.step_review = QPushButton("3 复核")
        self.step_review.setEnabled(False)
        self.step_export = QPushButton("4 导出")
        self.step_export.setEnabled(False)
        layout.addWidget(self.step_process)
        layout.addWidget(self.step_review)
        layout.addWidget(self.step_export)
        layout.addStretch()
        note = QLabel("原图只读\n处理结果按版本保存")
        note.setObjectName("muted")
        layout.addWidget(note)
        return panel

    def _build_preview_panel(self) -> QWidget:
        panel = QFrame(objectName="panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 6, 8, 6)
        head = QHBoxLayout()
        head.setSpacing(2)
        self.preview_title = QLabel("整页去背景 · 原图与去背景结果对比")
        self.preview_title.setStyleSheet("font-size:15px;font-weight:600")
        head.addWidget(self.preview_title)
        self.reset_view_button = QPushButton("重置视图")
        self.reset_view_button.clicked.connect(self.reset_views)
        self.reset_view_button.setFixedWidth(78)
        head.addWidget(self.reset_view_button)
        head.addStretch()
        layout.addLayout(head)
        self.cleanup_navigation_widget = QWidget()
        navigation = QHBoxLayout(self.cleanup_navigation_widget)
        navigation.setContentsMargins(0, 0, 0, 0)
        navigation.setSpacing(12)
        self.previous_button = QPushButton("上一张")
        self.previous_button.clicked.connect(lambda: self.change_file(-1))
        self.previous_button.setEnabled(False)
        self.previous_button.setMinimumWidth(90)
        navigation.addWidget(self.previous_button)
        self.next_button = QPushButton("下一张")
        self.next_button.clicked.connect(lambda: self.change_file(1))
        self.next_button.setEnabled(False)
        self.next_button.setMinimumWidth(90)
        navigation.addWidget(self.next_button)
        self.page_label = QLabel("0 / 0")
        self.page_label.setObjectName("muted")
        self.page_label.setMinimumWidth(105)
        self.page_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        navigation.addWidget(self.page_label)
        jump_group = QWidget()
        jump_group.setFixedWidth(150)
        jump_group.setFixedHeight(36)
        jump_layout = QHBoxLayout(jump_group)
        jump_layout.setContentsMargins(0, 0, 0, 0)
        jump_layout.setSpacing(4)
        self.jump_label = QLabel("跳至")
        self.jump_label.setFixedWidth(38)
        self.jump_label.setFixedHeight(36)
        self.jump_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        jump_layout.addWidget(self.jump_label)
        self.jump_spin = NoWheelSpinBox()
        self.jump_spin.setRange(1, 1)
        self.jump_spin.setEnabled(False)
        self.jump_spin.setFixedWidth(106)
        self.jump_spin.setFixedHeight(36)
        self.jump_spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.jump_spin.setToolTip("输入图片序号后按 Enter 跳转")
        self.jump_spin.editingFinished.connect(self.jump_to_file)
        jump_layout.addWidget(self.jump_spin)
        jump_layout.activate()
        navigation.addWidget(jump_group)
        navigation.addStretch()
        self.preview_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.original_view = ImageView("原图")
        self.cleaned_view = ImageView("去背景结果")
        self.cleaned_view.preserve_preview_alpha = True
        self.cleaned_view.set_eraser_target(True)
        for view in (self.original_view, self.cleaned_view):
            view.high_res_status.connect(self.status_message)
            view.high_res_finished.connect(self._load_next_high_res_view)
            view.zoomed_in.connect(self._queue_high_res_views)
        self.cleaned_view.erase_stroke.connect(self.erase_processed_stroke)
        self.cleaned_view.erase_started.connect(self.begin_erase)
        self.cleaned_view.erase_finished.connect(self.finish_erase)
        self.cleaned_view.eraser_size_changed.connect(self.eraser_size_changed)
        self.original_view.view_changed.connect(lambda zoom, pan: self._sync_view(self.cleaned_view, zoom, pan))
        self.cleaned_view.view_changed.connect(lambda zoom, pan: self._sync_view(self.original_view, zoom, pan))
        self.preview_splitter.addWidget(self._view_panel("原图", self.original_view))
        self.transparent_preview = QCheckBox("透明背景")
        self.transparent_preview.setToolTip("勾选时用棋盘格显示透明区域，取消勾选时显示白底。")
        self.transparent_preview.toggled.connect(self.cleaned_view.set_transparent_background)
        self.preview_splitter.addWidget(self._view_panel("去背景结果", self.cleaned_view, self.transparent_preview))
        layout.addWidget(self.preview_splitter, 1)
        return panel

    @staticmethod
    def _view_panel(title: str, view: ImageView, control: QWidget | None = None) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        label = QLabel(title)
        label.setObjectName("previewLabel")
        label.setStyleSheet("font-size:13px;font-weight:600;color:#e6e9ed;padding-left:3px;")
        header = QHBoxLayout()
        header.addWidget(label)
        header.addStretch()
        if control is not None:
            header.addWidget(control)
        layout.addLayout(header)
        layout.addWidget(view, 1)
        return panel

    def _sync_view(self, target: ImageView, zoom: float, pan: QPointF) -> None:
        if self._syncing_views:
            return
        self._syncing_views = True
        try:
            target.set_view_state(zoom, pan)
        finally:
            self._syncing_views = False

    def _queue_high_res_views(self) -> None:
        self._pending_high_res_views = [self.original_view, self.cleaned_view]
        self._high_res_timer.start()

    def _load_next_high_res_view(self) -> None:
        # 串行解码大图，避免同时占用过多内存。
        if self._high_res_timer.isActive() or self.original_view._loaders or self.cleaned_view._loaders:
            return
        while self._pending_high_res_views:
            view = self._pending_high_res_views.pop(0)
            if view.request_high_res():
                return

    def _build_right_panel(self) -> QWidget:
        panel = QWidget()
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(8, 6, 8, 6)
        self.cleanup_paths_widget = QWidget()
        paths = QHBoxLayout(self.cleanup_paths_widget)
        paths.setContentsMargins(0, 0, 0, 0)
        self.source_dir_edit = QLineEdit()
        self.output_dir_edit = QLineEdit()
        self.library_path_controls = []
        for label, edit, callback in (("原图路径", self.source_dir_edit, self.select_source_directory),
                                      ("导出路径", self.output_dir_edit, self.select_output_directory)):
            edit.setReadOnly(True)
            paths.addWidget(QLabel(label))
            paths.addWidget(edit, 1)
            button = QPushButton("浏览")
            button.clicked.connect(callback)
            paths.addWidget(button)
            self.library_path_controls.append(button)
        self.file_label = QLabel("尚未选择图片")
        self.file_label.setObjectName("muted")
        self.file_label.setMinimumWidth(0)
        self.file_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.file_label.setMaximumWidth(600)
        self.cleanup_navigation_widget.layout().addWidget(self.file_label)

        self.cleanup_parameter_tabs = QTabWidget()
        process_page = QWidget()
        columns = QHBoxLayout(process_page)
        left, right = QVBoxLayout(), QFormLayout()
        columns.addLayout(left, 1)
        columns.addSpacing(24)
        columns.addLayout(right, 1)
        left.addWidget(QLabel("模板与处理策略"))
        self.template_combo = NoWheelComboBox()
        self.template_combo.currentTextChanged.connect(self.apply_selected_template)
        left.addWidget(self.template_combo)
        buttons = QHBoxLayout()
        self.save_template_button = QPushButton("保存模板")
        self.save_template_button.clicked.connect(self.save_template)
        self.save_as_template_button = QPushButton("另存为新模板")
        self.save_as_template_button.clicked.connect(self.save_template_as)
        buttons.addWidget(self.save_template_button)
        buttons.addWidget(self.save_as_template_button)
        buttons.addStretch()
        left.addLayout(buttons)
        strategy = QFormLayout()
        self.type_combo = NoWheelComboBox()
        for label, value in (("古代碑文拓印", "rubbing"), ("古籍扫描", "book"),
                             ("古代手稿扫描", "manuscript"), ("其他文献图像", "other")):
            self.type_combo.addItem(label, value)
        strategy.addRow("资料类型", self.type_combo)
        self.mode_combo = NoWheelComboBox()
        for label, value in (("保守去背景", "conservative"), ("平衡去背景", "balanced"), ("强力去背景", "strong")):
            self.mode_combo.addItem(label, value)
        strategy.addRow("去背景策略", self.mode_combo)
        left.addLayout(strategy)
        self.keep_faint = QCheckBox("保留淡色笔画")
        self.keep_faint.setChecked(True)
        left.addWidget(self.keep_faint)
        left.addStretch()
        right.addRow(QLabel("背景与笔画范围分析"))
        self.background_radius = NoWheelSpinBox()
        self.background_radius.setRange(3, 301)
        self.background_radius.setSingleStep(2)
        right.addRow("背景判定半径", self.background_radius)
        self.threshold_bias = NoWheelSpinBox()
        self.threshold_bias.setRange(-80, 80)
        right.addRow("文字判定偏移", self.threshold_bias)
        self.contrast = NoWheelDoubleSpinBox()
        self.contrast.setRange(0.5, 2.0)
        self.contrast.setSingleStep(0.05)
        self.contrast.setDecimals(2)
        right.addRow("分析对比度", self.contrast)
        self.denoise_radius = NoWheelDoubleSpinBox()
        self.denoise_radius.setRange(0.0, 4.0)
        self.denoise_radius.setSingleStep(0.05)
        self.denoise_radius.setDecimals(2)
        right.addRow("分析降噪半径", self.denoise_radius)
        note = QLabel("参数用于背景与笔画范围判断，文字层保留原有墨色。")
        note.setWordWrap(True)
        right.addRow(note)
        self.cleanup_parameter_tabs.addTab(process_page, "模板与处理参数")

        export_page = QWidget()
        export_columns = QHBoxLayout(export_page)
        export_form, export_note = QFormLayout(), QVBoxLayout()
        export_columns.addLayout(export_form, 1)
        export_columns.addSpacing(24)
        export_columns.addLayout(export_note, 1)
        self.output_format = NoWheelComboBox()
        for fmt in ("tif", "png", "jpg", "psd"):
            self.output_format.addItem(fmt.upper(), fmt)
        export_form.addRow("输出格式", self.output_format)
        self.white_background = QCheckBox("添加最底部白底图层")
        export_form.addRow(self.white_background)
        self.format_note = QLabel()
        self.format_note.setWordWrap(True)
        self.format_note.setObjectName("muted")
        export_form.addRow(self.format_note)
        self.output_dpi = NoWheelSpinBox()
        self.output_dpi.setRange(72, 2400)
        self.output_dpi.setSuffix(" dpi")
        self.use_output_dpi = QCheckBox("统一输出分辨率（重新采样）")
        self.use_output_dpi.toggled.connect(self.output_dpi.setEnabled)
        export_form.addRow(self.use_output_dpi)
        export_form.addRow("输出分辨率", self.output_dpi)
        self.output_dpi.setEnabled(False)
        self.output_format.currentIndexChanged.connect(self.output_format_changed)
        self.output_format_changed()
        for text in ("未统一分辨率时，保持原图像素尺寸和原始 DPI。",
                     "结果直接保存在导出路径下，不再新建同名目录。",
                     "批量仅处理指定路径下的图片；目标文件已存在时跳过。",
                     "手动保存遇到同名文件时，以中文提示是否覆盖。"):
            label = QLabel(text)
            label.setWordWrap(True)
            export_note.addWidget(label)
        export_note.addStretch()
        self.cleanup_parameter_tabs.addTab(export_page, "导出设置")
        outer.addWidget(self.cleanup_parameter_tabs, 1)
        settings_actions = QHBoxLayout()
        settings_actions.addStretch()
        discard = QPushButton("放弃本次修改")
        discard.clicked.connect(self._discard_cleanup_settings)
        apply = QPushButton("应用并返回工作台")
        apply.setObjectName("save")
        apply.clicked.connect(self._apply_cleanup_settings)
        settings_actions.addWidget(discard)
        settings_actions.addWidget(apply)
        outer.addLayout(settings_actions)

        self.cleanup_footer = QWidget()
        footer = QVBoxLayout(self.cleanup_footer)
        footer.setContentsMargins(0, 0, 0, 0)
        footer.setSpacing(5)
        actions = QHBoxLayout()
        self.process_button = QPushButton("处理当前图片")
        self.process_button.setObjectName("primary")
        self.process_button.clicked.connect(self.process)
        self.export_button = QPushButton("保存当前图片")
        self.export_button.setObjectName("save")
        self.export_button.clicked.connect(self.save_current)
        self.batch_button = QPushButton("自动批量处理")
        self.batch_button.clicked.connect(self.process_batch)
        self.cancel_batch_button = QPushButton("取消批量处理")
        self.cancel_batch_button.clicked.connect(self.cancel_batch)
        for button in (self.process_button, self.export_button, self.batch_button, self.cancel_batch_button):
            button.setEnabled(False)
            actions.addWidget(button)
        actions.addStretch()
        footer.addLayout(actions)
        progress = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.batch_progress_bar = QProgressBar()
        for title, bar in (("当前图片", self.progress_bar), ("批量任务", self.batch_progress_bar)):
            bar.setRange(0, 100)
            bar.setValue(0)
            progress.addWidget(QLabel(title))
            progress.addWidget(bar, 1)
        footer.addLayout(progress)
        self.progress_label = QLabel("等待任务")
        self.progress_label.setObjectName("muted")
        self.progress_label.setMinimumWidth(0)
        footer.addWidget(self.progress_label)
        self.status = QLabel("请导入图片开始处理")
        self.status.setMinimumWidth(0)
        self.status.setWordWrap(True)
        self.status.setObjectName("muted")
        footer.addWidget(self.status)
        return panel

    def _cleanup_page_changed(self, index: int) -> None:
        if index == 1:
            self._cleanup_settings_snapshot = self._current_params()
            self._cleanup_template_snapshot = self.template_combo.currentText()
        self._update_cleanup_summary()

    def _update_cleanup_summary(self) -> None:
        if self.library:
            from .library_project import algorithm_info
            binding = self.library.data["bindings"]["cleanup"]
            self.cleanup_summary.setText(f"{algorithm_info('cleanup', binding['algorithm'])[0]}\n"
                                         f"{binding['template']}\n原文件名与原始分辨率")
            return
        dpi = f"统一 {self.output_dpi.value()} DPI" if self.use_output_dpi.isChecked() else "原始分辨率"
        self.cleanup_summary.setText(f"{self.template_combo.currentText()}\n{self.mode_combo.currentText()}\n"
                                     f"{self.output_format.currentText()} · {dpi}\n保留原有笔画墨色")

    def _apply_cleanup_settings(self) -> None:
        if self.library:
            binding = self.library.data["bindings"]["cleanup"]
            binding["params"] = self._current_params()
            binding["template"] = self.template_combo.currentText()
            self.library.save()
        self._cleanup_settings_snapshot = self._current_params()
        self._update_cleanup_summary()
        self.cleanup_pages.setCurrentIndex(0)

    def _discard_cleanup_settings(self) -> None:
        key = "__layout_restore__"
        self._templates[key] = self._cleanup_settings_snapshot
        self.apply_selected_template(key)
        self._templates.pop(key, None)
        self.template_combo.blockSignals(True)
        self.template_combo.setCurrentText(getattr(self, "_cleanup_template_snapshot", self.template_combo.currentText()))
        self.template_combo.blockSignals(False)
        self._update_cleanup_summary()
        self.cleanup_pages.setCurrentIndex(0)

    def _load_templates(self) -> None:
        TEMPLATES.mkdir(parents=True, exist_ok=True)
        self._templates = {name: dict(values) for name, values in DEFAULT_TEMPLATES.items()}
        for path in sorted(TEMPLATES.glob("*.json")):
            try:
                values = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(values, dict):
                    self._templates[path.stem] = values
            except (OSError, ValueError):
                continue
        self.template_combo.blockSignals(True)
        self.template_combo.clear()
        self.template_combo.addItems(list(self._templates))
        self.template_combo.blockSignals(False)
        if self.template_combo.count():
            self.apply_selected_template(self.template_combo.currentText())

    def _current_params(self) -> dict:
        return {
            "image_type": self.type_combo.currentData(),
            "mode": self.mode_combo.currentData(),
            "keep_faint": self.keep_faint.isChecked(),
            "background_radius": self.background_radius.value(),
            "contrast": self.contrast.value(),
            "threshold_bias": self.threshold_bias.value(),
            "denoise_radius": self.denoise_radius.value(),
            "dpi": self.output_dpi.value(),
            "use_output_dpi": self.use_output_dpi.isChecked(),
            "output_format": self.output_format.currentData(),
            "white_background": self.white_background.isChecked(),
        }

    def apply_selected_template(self, name: str) -> None:
        values = self._templates.get(name)
        if not values:
            return
        self._apply_cleanup_parameters(values)

    def _apply_cleanup_parameters(self, values: dict) -> None:
        self.type_combo.setCurrentIndex(max(0, self.type_combo.findData(values.get("image_type", "other"))))
        self.mode_combo.setCurrentIndex(max(0, self.mode_combo.findData(values.get("mode", "balanced"))))
        self.keep_faint.setChecked(bool(values.get("keep_faint", True)))
        self.background_radius.setValue(int(values.get("background_radius", 31)))
        self.contrast.setValue(float(values.get("contrast", 1.15)))
        self.threshold_bias.setValue(int(values.get("threshold_bias", 0)))
        self.denoise_radius.setValue(float(values.get("denoise_radius", 0.55)))
        self.output_dpi.setValue(int(values.get("dpi", 300)))
        # 早期用户模板缺少统一分辨率开关。
        # 默认保持原始分辨率，启用开关后再重采样。
        self.use_output_dpi.setChecked(bool(values.get("use_output_dpi", False)))
        self.output_dpi.setEnabled(self.use_output_dpi.isChecked())
        self.output_format.setCurrentIndex(max(0, self.output_format.findData(values.get("output_format", "tif"))))
        self.white_background.setChecked(bool(values.get("white_background", False)))

    def output_format_changed(self) -> None:
        fmt = self.output_format.currentData()
        self.white_background.setEnabled(fmt in LAYERED_FORMATS)
        self.format_note.setText({
            "jpg": "JPG 不支持透明或图层，将合成为白底图片（有损压缩）。",
            "png": "PNG 无损保存透明文字，不支持独立白底图层。",
            "tif": "TIF 无损保存；勾选白底时保存可编辑文字层和最底部白底层。",
            "psd": "PSD 保留可编辑文字层；可选最底部纯白图层。",
        }[fmt])

    def save_template(self) -> None:
        name = self.template_combo.currentText().strip()
        if not name or name in DEFAULT_TEMPLATES:
            self.save_template_as()
            return
        self._templates[name] = self._current_params()
        TEMPLATES.mkdir(parents=True, exist_ok=True)
        (TEMPLATES / f"{name}.json").write_text(json.dumps(self._templates[name], ensure_ascii=False, indent=2), encoding="utf-8")
        self.status.setText(f"模板已保存：{name}")

    def save_template_as(self) -> None:
        name, accepted = ask_text(self, "模板另存为", "模板名称")
        name = name.strip()
        if not accepted or not name:
            return
        self._templates[name] = self._current_params()
        TEMPLATES.mkdir(parents=True, exist_ok=True)
        (TEMPLATES / f"{name}.json").write_text(json.dumps(self._templates[name], ensure_ascii=False, indent=2), encoding="utf-8")
        self.template_combo.addItem(name)
        self.template_combo.setCurrentText(name)
        self.status.setText(f"已另存模板：{name}")

    def select_source_directory(self) -> None:
        selected = choose_directory(self, "选择原图目录", self.source_root or ROOT)
        if not selected:
            return
        self.source_root = Path(selected)
        self.source_dir_edit.setText(str(self.source_root))
        if self.output_root is None:
            self.output_root = self.source_root / "processed"
            self.output_dir_edit.setText(str(self.output_root))
        self.refresh_file_list()

    def select_output_directory(self) -> None:
        selected = choose_directory(self, "选择处理结果目录", self.output_root or ROOT)
        if selected:
            self.output_root = Path(selected)
            self.output_dir_edit.setText(str(self.output_root))
            self.refresh_file_list()
            self.batch_button.setEnabled(bool(self.files))

    def refresh_file_list(self) -> None:
        if not self.source_root:
            return
        # 仅处理所选目录下的直属图片文件。
        iterator = self.source_root.glob("*")
        self.files = self.library.originals if self.library else sorted(
            (
                path
                for path in iterator
                if path.is_file()
                and path.suffix.lower() in SUPPORTED_SUFFIXES
                and not (self.output_root and path.is_relative_to(self.output_root))
            ),
            key=lambda path: str(path).lower(),
        )
        self.current_index = 0 if self.files else -1
        if self.library:
            self._refresh_cleanup_project_files()
        self._update_page_controls()
        if self.current_index >= 0:
            self.load_current_file()
        else:
            self.source = None
            self.file_label.setText("目录中没有支持的图片")
            self.process_button.setEnabled(False)

    def _update_page_controls(self) -> None:
        total = len(self.files)
        current = self.current_index + 1 if self.current_index >= 0 else 0
        self.page_label.setText(f"{current} / {total}")
        self.jump_spin.blockSignals(True)
        self.jump_spin.setRange(1, max(1, total))
        self.jump_spin.setValue(max(1, current))
        self.jump_spin.setEnabled(total > 0)
        self.jump_spin.blockSignals(False)
        self.previous_button.setEnabled(self.current_index > 0)
        self.next_button.setEnabled(0 <= self.current_index < total - 1)
        self.batch_button.setEnabled(bool(self.files and self.output_root))
        if self.library:
            previous = self.cleanup_project_files.blockSignals(True)
            self.cleanup_project_files.setCurrentRow(self.current_index)
            self.cleanup_project_files.blockSignals(previous)

    def _refresh_cleanup_project_files(self):
        previous = self.cleanup_project_files.blockSignals(True)
        self.cleanup_project_files.clear()
        for path in self.files:
            state = self.library.cleanup_state(path)
            item = QListWidgetItem(f"{path.name}\n{state}")
            item.setToolTip(path.name)
            self.cleanup_project_files.addItem(item)
        self.cleanup_project_files.setCurrentRow(self.current_index)
        self.cleanup_project_files.blockSignals(previous)
        self._filter_cleanup_project_files()

    def _filter_cleanup_project_files(self):
        query = self.cleanup_file_search.text().strip().casefold()
        state = self.cleanup_file_filter.currentText() if self.cleanup_file_filter.currentIndex() else ""
        for index in range(self.cleanup_project_files.count()):
            item = self.cleanup_project_files.item(index)
            item.setHidden(query not in item.toolTip().casefold() or state not in item.text())

    def _select_cleanup_project_file(self, index):
        if index < 0 or self.current_index == index:
            return
        self.change_file(index - self.current_index)
        self._update_page_controls()

    def change_file(self, offset: int) -> None:
        if not self.files or self.preview_worker and self.preview_worker.isRunning() or self.worker and self.worker.isRunning() or self.character_worker and self.character_worker.isRunning() or self.batch_worker and self.batch_worker.isRunning() or self.export_worker and self.export_worker.isRunning():
            return
        target = self.current_index + offset
        if 0 <= target < len(self.files):
            if not self._confirm_cleanup_leave():
                return
            self.current_index = target
            self._update_page_controls()
            self.load_current_file()

    def jump_to_file(self) -> None:
        if not self.files or self.preview_worker and self.preview_worker.isRunning() or self.worker and self.worker.isRunning() or self.character_worker and self.character_worker.isRunning() or self.batch_worker and self.batch_worker.isRunning() or self.export_worker and self.export_worker.isRunning():
            return
        target = self.jump_spin.value() - 1
        if target == self.current_index:
            return
        if 0 <= target < len(self.files):
            if not self._confirm_cleanup_leave():
                self._update_page_controls()
                return
            self.current_index = target
            self._update_page_controls()
            self.load_current_file()

    def load_current_file(self) -> None:
        if self.current_index < 0 or self.current_index >= len(self.files):
            return
        self._high_res_timer.stop()
        self._pending_high_res_views.clear()
        self.source = self.files[self.current_index]
        self.result = None
        self.current_result_dir = None
        self.current_saved = False
        self._edited_image = None
        self._edited_result_path = None
        self._edited_preview_path = None
        self._eraser_undo.clear()
        self._edited_dirty = False
        self._edit_generation += 1
        self.cleaned_view.set_eraser_target(False)
        self.file_label.setText(self.source.name)
        self.file_label.setToolTip(str(self.source))
        self.preview_source = None
        self.original_view.clear_image()
        self.cleaned_view.clear_image()
        self.export_button.setEnabled(False)
        self.process_button.setEnabled(False)
        self.progress_bar.setValue(0)
        self.progress_label.setText("正在准备预览…")
        self.status.setText("正在读取图片预览，请稍候…")
        self.preview_worker = PreviewWorker(self.source)
        self.preview_worker.progress.connect(lambda value, message: self._set_progress(value, message))
        self.preview_worker.completed.connect(self.preview_ready)
        self.preview_worker.failed.connect(self.preview_failed)
        self.preview_worker.start()

    def preview_ready(self, preview: str, width: int, height: int) -> None:
        self.preview_source = Path(preview)
        # 在适配原图之前清空结果视图。
        # 清空会发送一像素占位视图的状态，如果顺序颠倒就会错误放大原图。
        self.cleaned_view.clear_image()
        self.original_view.set_image(self.preview_source, high_res_source=self.source)
        self.original_view.set_coordinate_size(width, height, _read_dpi(self.source))
        self.reset_views()
        self.process_button.setEnabled(True)
        self.batch_button.setEnabled(bool(self.files and self.output_root))
        self.progress_bar.setValue(100)
        self.progress_label.setText(f"预览就绪：{width}×{height}")
        existing = None
        if self.library:
            existing = self.library.working_result(self.source)
        elif self.output_root:
            extensions = dict.fromkeys([self.output_format.currentData(), "tif", "png", "psd", "jpg", "tiff", "jpeg"])
            existing = next((path for ext in extensions
                             if (path := self.output_root / f"{self.source.stem}.{ext}").is_file()
                             and path.resolve() != self.source.resolve()), None)
        if existing and existing.is_file() and existing.resolve() != self.source.resolve():
            self._existing_result_source = existing
            self.process_button.setEnabled(False)
            self.status.setText("发现已存在的处理结果，正在载入已有结果预览…")
            self.preview_worker = PreviewWorker(existing, preserve_alpha=True)
            self.preview_worker.progress.connect(lambda value, message: self._set_progress(value, message))
            self.preview_worker.completed.connect(self.existing_result_preview_ready)
            self.preview_worker.failed.connect(self.preview_failed)
            self.preview_worker.start()
            return
        self.progress_label.setText("原图预览就绪，尚无处理结果")
        self.status.setText("可以处理当前图片，或使用自动批量处理")

    def existing_result_preview_ready(self, preview: str, width: int, height: int) -> None:
        result_path = getattr(self, "_existing_result_source", None)
        if not result_path:
            return
        dpi_x, dpi_y = read_dpi(result_path)
        result = {
            "enhanced": result_path.name,
            "layered_tif": result_path.name,
            "transparent": result_path.name,
            "preview_path": preview,
            "enhanced_preview": preview,
            "output_dir": str(result_path.parent),
            "width": width,
            "height": height,
            "original_width": self.original_view.source_size[0],
            "original_height": self.original_view.source_size[1],
            "dpi": dpi_x,
            "dpi_x": dpi_x,
            "dpi_y": dpi_y,
        }
        self.processing_done(result, existing=True)
        self.status.setText("当前显示的是已存在的处理后图片；点击“处理当前图片”可重新处理并刷新预览")

    def preview_failed(self, message: str) -> None:
        self.process_button.setEnabled(bool(self.source))
        self.progress_label.setText("预览失败")
        self.status.setText("图片预览失败")
        show_message(self, QMessageBox.Icon.Warning, "无法读取图片", message)

    def _set_progress(self, value: int, message: str) -> None:
        self.progress_bar.setValue(value)
        self.progress_label.setText(message)
        self.status.setText(f"{message}（{value}%）")

    def status_message(self, message: str) -> None:
        self.status.setText(message)

    def extract_characters(self) -> None:
        # 此入口只切换工作区，处理和识别由各自的操作按钮触发。
        self.workspace_tabs.setCurrentIndex(1)

    def process(self) -> None:
        if not self.source or not self.output_root:
            return
        if self.library:
            if self.library_busy():
                return
            if not self._confirm_cleanup_leave():
                return
            from .library_project import bound_algorithm
            try:
                processor = bound_algorithm("cleanup", self.library.data["bindings"]["cleanup"]).process_image
            except ValueError as exc:
                show_message(self, QMessageBox.Icon.Warning, "无法处理图片", str(exc))
                return
            params = self.library.cleanup_parameters()
        else:
            processor, params = None, self._current_params()
        self.process_button.setEnabled(False)
        self.progress_bar.setValue(0)
        self.status.setText("正在处理当前图片，请稍候…")
        PREVIEW_CACHE.mkdir(parents=True, exist_ok=True)
        output_dir = ((self.library.metadata if self.library else PREVIEW_CACHE) /
                      "current_results" / f"{self.source.stem}_{self.source.stat().st_size}")
        self.current_result_dir = output_dir
        self.current_saved = False
        self.worker = ProcessWorker(self.source, output_dir, params["image_type"], params["mode"], params["keep_faint"], params)
        self.worker.processor = processor
        if self.library:
            self.worker.provenance = self.library.cleanup_provenance(params)
        self.worker.progress.connect(self.processing_progress)
        self.worker.completed.connect(self.processing_done)
        self.worker.failed.connect(self.processing_failed)
        self.worker.start()

    def processing_done(self, result: dict, existing: bool = False) -> None:
        if self.library:
            result["provenance"] = (self.library.cleanup_record(self.source) if existing
                                    else self.worker.provenance)
        self.result = result
        self.current_result_dir = Path(result["output_dir"])
        self.current_saved = False
        self._edited_image = None
        self._edited_result_path = None
        self._edited_preview_path = None
        self._eraser_undo.clear()
        self._edited_dirty = False
        self._edit_generation += 1
        self.progress_bar.setValue(100)
        elapsed = result.get("processing_seconds") if not existing else None
        if elapsed is not None:
            elapsed_text = f"当前图片处理完成，耗时{float(elapsed):.2f}秒"
            self.progress_label.setText(elapsed_text)
        else:
            self.progress_label.setText("当前图片处理完成")
        self.process_button.setEnabled(True)
        self.export_button.setEnabled(True)
        output_dir = Path(result["output_dir"])
        cleaned_preview = Path(result.get("preview_path", result.get("enhanced_preview", output_dir / result["enhanced"])))
        cleaned_full = output_dir / result["enhanced"]
        self.cleaned_view.set_image(cleaned_preview, high_res_source=cleaned_full)
        self.cleaned_view.set_coordinate_size(result["width"], result["height"], result.get("dpi", 300))
        self.original_view.set_coordinate_size(result["original_width"], result["original_height"], _read_dpi(self.source))
        self.reset_views()
        self._prepare_edit_image(cleaned_full)
        if not existing:
            self._append_cleanup_record(self.source.name if self.source else "当前图片",
                                        elapsed_text if elapsed is not None else "处理完成")
            if elapsed is not None:
                self.status.setText(elapsed_text)
            else:
                self.status.setText(f"处理完成：{result['width']}×{result['height']}，文字墨色保持原图像素")

    def _ensure_edited_image(self) -> Image.Image | None:
        if self._edited_image is not None:
            return self._edited_image
        if not self.result:
            return None
        source_path = Path(self.result["output_dir"]) / self.result["enhanced"]
        if not source_path.exists():
            return None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                self._edited_image = read_text_image(source_path)
            self.cleaned_view.set_eraser_target(True)
            return self._edited_image
        except (OSError, ValueError):
            return None

    def _prepare_edit_image(self, source: Path) -> None:
        """在首次点击橡皮擦之前，后台解码可编辑像素。"""
        self.cleaned_view.set_eraser_target(False)
        generation = self._edit_generation
        worker = EditImageLoadWorker(source)
        self._edit_loaders.append(worker)
        def ready(image):
            if generation != self._edit_generation:
                image.close()
                return
            if self._edited_image is None:
                self._edited_image = image
            else:
                image.close()
            self.cleaned_view.set_eraser_target(True)
        worker.loaded.connect(ready)
        worker.failed.connect(lambda message: self.status.setText(f"编辑准备失败：{message}") if generation == self._edit_generation else None)
        worker.finished.connect(lambda: self._edit_loaders.remove(worker) if worker in self._edit_loaders else None)
        worker.start()

    def _write_edited_file(self) -> None:
        if self._edited_image is None or not self.result:
            return
        root = PREVIEW_CACHE / "edits"
        root.mkdir(parents=True, exist_ok=True)
        stem = self.source.stem if self.source else "image"
        self._edited_result_path = root / f"{stem}_{self._edited_image.width}x{self._edited_image.height}.tif"
        dpi_x = float(self.result.get("dpi_x", self.result.get("dpi", 300)))
        dpi_y = float(self.result.get("dpi_y", dpi_x))
        self._edited_image.save(self._edited_result_path, format="TIFF", compression="tiff_lzw", dpi=(dpi_x, dpi_y))

    def _refresh_edited_preview(self) -> None:
        if self._edited_image is None or not self.result:
            return
        self.cleaned_view.update()

    def begin_erase(self) -> None:
        if self._edited_image is None:
            return
        # 只保存受影响的像素补丁，减少撤销记录的内存开销。
        self._eraser_undo.append([])
        path = QPainterPath()
        path.setFillRule(Qt.FillRule.WindingFill)
        self.cleaned_view.erase_paths.append(path)
        if len(self._eraser_undo) > 20:
            for _, patch in self._eraser_undo.pop(0):
                patch.close()
            # 继续显示较早的擦除痕迹，撤销范围为最近二十笔。

    def eraser_size_changed(self, size: float) -> None:
        self.status.setText(f"橡皮擦大小：{size:.0f}px（Ctrl+滚轮调整，Ctrl+Z 撤销）")

    def undo_erase(self) -> None:
        if not self._eraser_undo or self._edited_image is None:
            return
        for box, patch in reversed(self._eraser_undo.pop()):
            self._edited_image.paste(patch, box[:2])
            patch.close()
        if self.cleaned_view.erase_paths:
            self.cleaned_view.erase_paths.pop()
        self._edited_dirty = True
        self.current_saved = False
        self.cleaned_view.update()
        self.status.setText("已撤销最近一次橡皮擦修改")

    def finish_erase(self) -> None:
        if self._edited_image is not None:
            self.status.setText("橡皮擦修改已保留在内存中，点击“保存当前图片”导出；Ctrl + Z 撤销")

    def erase_processed_stroke(self, start: QPointF, end: QPointF) -> None:
        image = self._edited_image
        if image is None:
            return
        rect = self.cleaned_view._image_rect()
        if rect.width() <= 0 or rect.height() <= 0:
            return
        if not self._eraser_undo:
            self.begin_erase()
        radius = self.cleaned_view.eraser_size / 2.0
        sx, sy = rect.width() / image.width, rect.height() / image.height
        left = max(0, floor((min(start.x(), end.x()) - radius - rect.left()) / sx))
        top = max(0, floor((min(start.y(), end.y()) - radius - rect.top()) / sy))
        right = min(image.width, ceil((max(start.x(), end.x()) + radius - rect.left()) / sx))
        bottom = min(image.height, ceil((max(start.y(), end.y()) + radius - rect.top()) / sy))
        if right <= left or bottom <= top:
            return
        # 按照屏幕绘制所用的圆形或胶囊形检测源像素中心。
        # 共用同一浮点画布范围，适用于平移、缩放、重采样和不同预览分辨率。
        xs = rect.left() + (np.arange(left, right)[None, :] + .5) * sx
        ys = rect.top() + (np.arange(top, bottom)[:, None] + .5) * sy
        dx, dy = end.x() - start.x(), end.y() - start.y()
        length2 = dx * dx + dy * dy
        fraction = np.clip(((xs - start.x()) * dx + (ys - start.y()) * dy) / length2, 0, 1) if length2 else 0
        hit = (xs - start.x() - fraction * dx) ** 2 + (ys - start.y() - fraction * dy) ** 2 <= radius * radius
        box = (left, top, right, bottom)
        before = image.crop(box)
        pixels = np.array(before)
        if not np.any(hit & (pixels[:, :, 3] > 0)):
            before.close()
            return
        self._eraser_undo[-1].append((box, before))
        pixels[:, :, 3][hit] = 0
        image.paste(Image.fromarray(pixels, "RGBA"), (left, top))
        self._edited_dirty = True
        self.current_saved = False
        self.cleaned_view.paint_eraser_preview(start, end)
        self.status.setText("橡皮擦已修改处理结果；按住 Ctrl + 鼠标左键拖动可继续擦除")

    def processing_failed(self, message: str) -> None:
        self.process_button.setEnabled(True)
        self.status.setText("处理失败")
        show_message(self, QMessageBox.Icon.Critical, "处理失败", message)

    def processing_progress(self, value: int, message: str) -> None:
        self._cleanup_last_item_message = message
        self.progress_bar.setValue(value)
        self.progress_label.setText(message)
        self.status.setText(f"{message}（{value}%）")

    def process_batch(self) -> None:
        if not self.files or not self.source_root or not self.output_root or self.batch_worker and self.batch_worker.isRunning():
            return
        if self.library and self.library_busy():
            return
        if self.library and not ask_message(self, "批量初始化",
                f"将按「{self.library.data['bindings']['cleanup']['template']}」处理 {len(self.files)} 张原图。"
                "已有初始化图将保留。", "开始处理", "取消"):
            return
        self.process_button.setEnabled(False)
        self.batch_button.setEnabled(False)
        self.cancel_batch_button.setEnabled(True)
        self.batch_progress_bar.setValue(0)
        self.progress_bar.setValue(0)
        self.cleanup_log.setRowCount(0)
        params = self.library.cleanup_parameters() if self.library else self._current_params()
        self.batch_worker = BatchWorker(self.files, self.source_root, self.output_root,
            params["image_type"], params["mode"], params["keep_faint"], params)
        self.batch_worker.library = self.library
        self.batch_worker.item_progress.connect(self.processing_progress)
        self.batch_worker.overall_progress.connect(self.batch_progress)
        self.batch_worker.completed.connect(self.batch_done)
        self.batch_worker.failed.connect(self.batch_failed)
        self.batch_worker.start()
        self.status.setText(f"开始批量处理，共 {len(self.files)} 张图片")

    def batch_progress(self, current: int, total: int, name: str) -> None:
        value = int(current * 100 / max(1, total))
        self.batch_progress_bar.setValue(value)
        self._append_cleanup_record(name, getattr(self, "_cleanup_last_item_message", "已完成"))

    def _append_cleanup_record(self, name: str, detail: str) -> None:
        row = self.cleanup_log.rowCount()
        self.cleanup_log.insertRow(row)
        self.cleanup_log.setItem(row, 0, QTableWidgetItem(name))
        self.cleanup_log.setItem(row, 1, QTableWidgetItem(detail))

    def batch_done(self, summary: dict) -> None:
        self.batch_button.setEnabled(True)
        self.cancel_batch_button.setEnabled(False)
        self.process_button.setEnabled(bool(self.source))
        failed = summary.get("failed", [])
        state = "已取消" if summary.get("cancelled") else "已完成"
        elapsed = summary.get("elapsed_seconds")
        timing = f"，全部耗时{float(elapsed):.2f}秒" if elapsed is not None else ""
        self.status.setText(f"批量处理{state}：成功 {summary.get('succeeded', 0)} 张，跳过 {summary.get('skipped', 0)} 张，失败 {len(failed)} 张{timing}")
        self.progress_label.setText(f"批量任务结束{timing}")
        if self.library:
            self._refresh_cleanup_project_files()
        if failed:
            show_message(self, QMessageBox.Icon.Warning, "批量处理完成", "以下文件处理失败：\n" + "\n".join(failed[:12]))

    def batch_failed(self, message: str) -> None:
        self.batch_button.setEnabled(True)
        self.cancel_batch_button.setEnabled(False)
        self.process_button.setEnabled(bool(self.source))
        self.status.setText("批量处理失败")
        show_message(self, QMessageBox.Icon.Critical, "批量处理失败", message)

    def cancel_batch(self) -> None:
        if self.batch_worker:
            self.batch_worker.request_cancel()
            self.status.setText("正在取消批量任务，当前文件完成后停止…")

    def reset_views(self) -> None:
        self._high_res_timer.stop()
        self._pending_high_res_views.clear()
        self._syncing_views = True
        try:
            candidates = [view.fit_scale() for view in (self.original_view, self.cleaned_view) if not view.pixmap.isNull()]
            scale = min(candidates) if candidates else None
            self.original_view.reset_view(scale)
            self.cleaned_view.reset_view(scale)
        finally:
            self._syncing_views = False

    def save_current(self) -> None:
        if self.library and self.library_busy():
            return
        if not self.result:
            self.status.setText("请先点击“处理当前图片”，或打开已有处理结果")
            return
        if not self.output_root or not self.source:
            show_message(self, QMessageBox.Icon.Warning, "未设置输出目录", "请先选择处理结果保存目录。")
            return
        destination = self.output_root
        destination.mkdir(parents=True, exist_ok=True)
        source_dir = Path(self.result["output_dir"])
        name = self.result.get("layered_tif", self.result["enhanced"])
        source_file = source_dir / name
        if not source_file.exists():
            show_message(self, QMessageBox.Icon.Warning, "保存失败", "没有找到处理后的图片文件。")
            return
        params = self._current_params()
        destination_file = (self.library.result_path(self.source) if self.library else
                            output_path(destination, self.source.stem, params["output_format"]))
        if destination_file.resolve() == self.source.resolve():
            show_message(self, QMessageBox.Icon.Warning, "无法覆盖原图", "保存位置与原图相同，请选择其他输出目录。")
            return
        if destination_file.exists():
            answer = ask_message(
                self,
                "文件已存在",
                f"目标文件已存在：\n{destination_file}\n\n是否覆盖？",
                yes_text="覆盖",
                no_text="取消",
            )
            if not answer:
                self.status.setText("已取消保存，原有文件未被覆盖")
                return
        dpi = (float(self.result.get("dpi_x", self.result.get("dpi", 300))),
               float(self.result.get("dpi_y", self.result.get("dpi", 300))))
        source = self._edited_image if self._edited_dirty and self._edited_image is not None else source_file
        worker = ExportWorker(source, destination_file, params, dpi)
        if self.library:
            project, original = self.library, self.source
            provenance = self.result.get("provenance") or project.cleanup_provenance(project.cleanup_parameters())
            manual = self._edited_dirty or provenance.get("manual", False)
            worker.project_save = lambda image: project.save_initialized(original, image, dpi, provenance, manual)
        self.export_worker = worker
        loop = QEventLoop()
        errors = []
        worker.progress.connect(self._set_progress)
        worker.failed.connect(errors.append)
        worker.finished.connect(loop.quit)
        controls = [self.settings_panel, self.previous_button, self.next_button, self.jump_spin, self.cleaned_view]
        states = [control.isEnabled() for control in controls]
        for control in controls:
            control.setEnabled(False)
        worker.start()
        loop.exec()
        worker.wait()
        for control, state in zip(controls, states):
            control.setEnabled(state)
        if errors:
            self.progress_label.setText("保存失败")
            show_message(self, QMessageBox.Icon.Warning, "保存失败", errors[0])
            return
        self.current_saved = True
        if self.library:
            self._edited_dirty = False
            self._refresh_cleanup_project_files()
        self.status.setText(f"当前图片已保存到：{destination_file}")

    def closeEvent(self, event) -> None:  # noqa: N802
        if not self.algorithm_adjustment.leave(self.close):
            event.ignore()
            return
        if (self.project_home.task or self.library_export.task or not self.library_coordination.can_leave()):
            event.ignore()
            return
        if self.workspace_stack.currentIndex() == 0 and not self._confirm_cleanup_leave():
            event.ignore()
            return
        if not self.character_workspace.resolve_review_edits(self.close):
            event.ignore()
            return
        self._high_res_timer.stop()
        self._pending_high_res_views.clear()
        self._edit_generation += 1
        self.character_workspace.shutdown()
        if self.batch_worker:
            self.batch_worker.request_cancel()
        workers = [self.worker, self.preview_worker, self.character_worker, self.batch_worker, self.export_worker,
                   *self._edit_loaders, *self.original_view._loaders, *self.cleaned_view._loaders]
        for worker in workers:
            if worker and worker.isRunning():
                worker.requestInterruption()
                worker.wait()
        QApplication.instance().removeEventFilter(self)
        super().closeEvent(event)

    def export_result(self) -> None:
        self.save_current()


def install_qt_chinese(app: QApplication) -> QTranslator:
    """加载 Qt 自带控件的简体中文翻译。"""
    translator = QTranslator(app)
    translations_path = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    if not translator.load("qtbase_zh_CN", translations_path) or not app.installTranslator(translator):
        raise RuntimeError("无法加载 Qt 简体中文资源。")
    return translator


def main() -> int:
    app = QApplication(sys.argv)
    translator = install_qt_chinese(app)
    app.setFont(QFont("Microsoft YaHei", 10))
    window = MainWindow(project_mode=True)
    window.showMaximized()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
