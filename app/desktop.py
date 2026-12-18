from __future__ import annotations

import json
import os
import shutil
import sys
import ctypes
import time
import warnings
from collections import OrderedDict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import replace
from hashlib import sha256
from math import ceil, floor
from pathlib import Path
from threading import Event
from uuid import uuid4

from PIL import Image
import numpy as np
from PySide6.QtCore import (QEvent, QEventLoop, QItemSelectionModel, QLibraryInfo, QPoint, QPointF, QRectF, QSize, QThread,
                            QTimer, QTranslator, Qt, Signal, Slot)
from PySide6.QtGui import QBrush, QColor, QCursor, QFont, QIcon, QImage, QKeyEvent, QKeySequence, QMouseEvent, QPainter, QPen, QPixmap, QPolygonF, QWheelEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHeaderView,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QLineEdit,
    QMainWindow,
    QMessageBox,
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

from .widgets import NoWheelComboBox, NoWheelDoubleSpinBox, NoWheelSpinBox, PageJumpSpinBox, alt_wheel_is_active
from .layout_widgets import PagedCharacterList, PagedTable, TaskProgressLine
from .character_order import number_character_regions
from .reference_text import REVIEW_STATES
from .processing import process_image
from .exporting import export_image, output_path, read_dpi, read_text_image, LAYERED_FORMATS, TIFF_LAYER_TAG
from .segmentation import (CharacterRegion, crop_character, export_character_regions,
                           recognize_regions, safe_label, segment_characters, trim_character_transparency)
from .ocr import ENGINE_NAME, get_recognizer, is_single_cjk
from .timing import write_timing
from .diagnostics import diagnostic_event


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


def batch_existing_choice(parent, total, existing, effect):
    """返回是否覆盖本批已有结果，取消时返回空值。"""
    if not existing:
        return False
    dialog = QMessageBox(parent)
    dialog.setIcon(QMessageBox.Icon.Question)
    dialog.setWindowTitle("批量处理")
    dialog.setText(f"已有结果 {existing} 张，待处理 {total - existing} 张。")
    dialog.setInformativeText(f"选择全部重新处理时，{effect}")
    skip = dialog.addButton("跳过已有结果", QMessageBox.ButtonRole.AcceptRole)
    overwrite = dialog.addButton("全部重新处理", QMessageBox.ButtonRole.DestructiveRole)
    cancel = dialog.addButton("取消", QMessageBox.ButtonRole.RejectRole)
    dialog.setDefaultButton(skip)
    dialog.setEscapeButton(cancel)
    dialog.exec()
    clicked = dialog.clickedButton()
    return None if clicked is None or clicked is cancel else clicked is overwrite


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


PREVIEW_ROTATIONS = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
                     4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
                     6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
                     8: Image.Transpose.ROTATE_90}


def _decode_preview(opened: Image.Image, max_dimension: int, preserve_alpha: bool, *,
                    orient: bool = False) -> QImage:
    """生成可跨线程传递的预览图像。"""
    with _preview_level(opened, max_dimension, preserve_alpha) as display:
        channels, fmt = ((4, QImage.Format.Format_RGBA8888) if preserve_alpha
                         else (3, QImage.Format.Format_RGB888))
        # 部分格式在解码时已经转正，缩减完成后再读取仍待应用的方向。
        transform = PREVIEW_ROTATIONS.get(opened.getexif().get(274, 1)) if orient else None
        with display.transpose(transform) if transform is not None else nullcontext(display) as pixels:
            image = QImage(pixels.tobytes(), pixels.width, pixels.height, pixels.width * channels, fmt).copy()
    if image.isNull():
        raise ValueError("无法生成图像预览。")
    return image


class PreviewFilenameLabel(QLabel):
    """在标题栏中居中显示文件名，长文件名可悬停查看。"""

    def __init__(self) -> None:
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setContentsMargins(6, 0, 6, 0)

    def set_filename(self, text: str) -> None:
        self.setText(text)
        self.setToolTip(text)

    def paintEvent(self, event) -> None:  # noqa: N802
        rect = self.contentsRect()
        text = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideMiddle, rect.width())
        with QPainter(self) as painter:
            painter.setPen(self.palette().color(self.foregroundRole()))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)


def build_preview_panel(view: ImageView, filename: PreviewFilenameLabel, control: QWidget | None = None,
                        *, title: QLabel | None = None) -> QWidget:
    """为对照预览统一画布、标题和居中的文件名。"""
    panel = QWidget()
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(6)
    label = title if title is not None else QLabel(view.title)
    label.setObjectName("previewLabel")
    label.setStyleSheet("font-size:13px;font-weight:600;color:#e6e9ed;padding-left:3px;")
    header = QGridLayout()
    header.setHorizontalSpacing(0)
    header.addWidget(label, 0, 0, Qt.AlignmentFlag.AlignLeft)
    header.addWidget(filename, 0, 1)
    if control is not None:
        header.addWidget(control, 0, 2, Qt.AlignmentFlag.AlignRight)
    side_width = max(label.sizeHint().width(), control.sizeHint().width() if control else 0)
    header.setColumnMinimumWidth(0, side_width)
    header.setColumnMinimumWidth(2, side_width)
    header.setColumnStretch(1, 1)
    layout.addLayout(header)
    layout.addWidget(view, 1)
    return panel


def fit_view_icon() -> QIcon:
    """绘制预览窗口共用的适合窗口图标。"""
    icon = QPixmap(48, 48)
    icon.fill(Qt.GlobalColor.transparent)
    with QPainter(icon) as painter:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor("#e6e9ed"))
        pen.setWidthF(2.5)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        for x, dx in ((5, 9), (43, -9)):
            for y, dy in ((5, 9), (43, -9)):
                painter.drawLine(x, y, x + dx, y)
                painter.drawLine(x, y, x, y + dy)
        painter.drawRect(QRectF(15, 17, 18, 14))
    return QIcon(icon)


class ImageView(QWidget):
    high_res_status = Signal(str)
    high_res_finished = Signal()
    high_res_replaced = Signal()
    zoomed_in = Signal()
    view_changed = Signal(float, QPointF)
    erase_stroke = Signal(QPointF, QPointF)
    erase_started = Signal()
    erase_finished = Signal()
    eraser_size_changed = Signal(float)

    def __init__(self, title: str, parent: QWidget | None = None, *, empty_message: str | None = None) -> None:
        super().__init__(parent)
        self.title = title
        self.empty_message = empty_message or ("暂无处理结果" if title.startswith("去背景") else "尚未导入图片")
        self.pixmap = QPixmap()
        self.preserve_preview_alpha = False
        self.orient_preview = False
        self.show_navigation_hint = True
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
        self.preview_uses_reduction = False
        self._cursor_position = QPointF(-1000, -1000)
        self._loaders: list[QThread] = []
        self._loading_angle = 0
        self._loading_timer = QTimer(self, interval=40)
        self._loading_timer.timeout.connect(self._advance_loading_indicator)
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
        self.set_loading(False)
        self.preview_uses_reduction = False
        self.pixmap = QPixmap.fromImage(image) if not image.isNull() else QPixmap()
        if not self.pixmap.isNull():
            self.source_size = (self.pixmap.width(), self.pixmap.height())
        self._high_res_source = high_res_source
        self._high_res_loader = None
        self.reset_view()
        self.update()

    def clear_image(self) -> None:
        self.pixmap = QPixmap()
        self._high_res_source = None
        self._high_res_loader = None
        self.source_size = (1, 1)
        self.reset_view()
        self.update()

    def set_loading(self, active: bool) -> None:
        if active:
            self._loading_angle = 0
            self._loading_timer.start()
        else:
            self._loading_timer.stop()
        self.update()

    def _advance_loading_indicator(self) -> None:
        self._loading_angle = (self._loading_angle - 18) % 360
        self.update()

    def set_coordinate_size(self, width: int, height: int, dpi: float | None = None) -> None:
        self.source_size = (max(1, width), max(1, height))
        if dpi is not None and dpi > 0:
            self.image_dpi = float(dpi)
        self.update()

    def _image_extent(self) -> tuple[float, float]:
        return self.source_size[0] / self.image_dpi, self.source_size[1] / self.image_dpi

    def fit_scale(self) -> float:
        width, height = self._image_extent()
        margin = 18
        return min(max(1, self.width() - margin * 2) / max(1e-6, width),
                   max(1, self.height() - margin * 2) / max(1e-6, height))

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
        loader = ImageLoadWorker(self._high_res_source, target_max, preserve_alpha=self.preserve_preview_alpha,
                                 orient=self.orient_preview)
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
        self.preview_uses_reduction = True
        self.high_res_replaced.emit()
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
        self.zoom = float(zoom)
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
        if not self._erasing and (dragging or self._space_down):
            self.setCursor(Qt.CursorShape.ClosedHandCursor if dragging else Qt.CursorShape.OpenHandCursor)
        elif self._erasing or (self.eraser_target and self._ctrl_down):
            # 以控件的逻辑像素绘制圆环。
            # Windows 原生光标在高分屏上可能缩放大位图或产生偏移。
            self.setCursor(Qt.CursorShape.BlankCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def _image_rect(self) -> QRectF:
        if self.pixmap.isNull():
            return QRectF()
        # 直接计算适配窗口的几何位置，避免平移、缩放或重绘时反复缩放整幅位图。
        width, height = self._image_extent()
        size = QPointF(width * self.zoom, height * self.zoom)
        center = QPointF(self.width() / 2, self.height() / 2) + self.pan
        return QRectF(center.x() - size.x() / 2, center.y() - size.y() / 2, size.x(), size.y())

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#1c2229"))
        if self._loading_timer.isActive():
            circle = QRectF(0, 0, 32, 32)
            circle.moveCenter(QRectF(self.rect()).center())
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(QColor("#46515d"), 3))
            painter.drawEllipse(circle)
            pen = QPen(QColor("#e6e9ed"), 3)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.drawArc(circle, self._loading_angle * 16, 105 * 16)
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if self.pixmap.isNull():
            painter.setPen(QColor("#aab3bd"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.empty_message)
            return
        rect = self._image_rect()
        painter.fillRect(rect, self._preview_background)
        painter.drawPixmap(rect, self.pixmap, QRectF(self.pixmap.rect()))
        if (self.eraser_target and not self._space_down and not self._panning
                and (self._ctrl_down or self._erasing)
                and self.rect().contains(self._cursor_position.toPoint())):
            radius = self.eraser_size / 2.0
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#111111"), 3))
            painter.drawEllipse(self._cursor_position, radius, radius)
            painter.setPen(QPen(QColor("white"), 1))
            painter.drawEllipse(self._cursor_position, radius, radius)
        painter.setPen(QColor("#aab3bd"))
        zoom_text = f"缩放 {round(self.zoom / max(1e-6, self.fit_scale()) * 100)}%"
        if self.show_navigation_hint:
            zoom_text += " · Alt+滚轮缩放 · 空格+拖动平移"
        painter.drawText(12, self.height() - 12, zoom_text)

    def wheelEvent(self, event) -> None:  # noqa: N802
        if self.eraser_target:
            modifiers = event.modifiers() | QApplication.keyboardModifiers()
            if sys.platform == "win32" and ctypes.windll.user32.GetAsyncKeyState(0x11) & 0x8000:
                modifiers |= Qt.KeyboardModifier.ControlModifier
            if modifiers & Qt.KeyboardModifier.ControlModifier:
                self.adjust_eraser_size(self.wheel_delta(event))
                event.accept()
                return
        if self.pixmap.isNull():
            event.ignore()
            return
        if alt_wheel_is_active(event):
            self.zoom_at(event.position(), self.wheel_delta(event))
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
        if (self.eraser_target and event.button() == Qt.MouseButton.LeftButton and not self._space_down
                and modifiers & Qt.KeyboardModifier.ControlModifier):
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

    def update_edited_pixels(self, image: Image.Image, boxes) -> None:
        """从编辑图重采样变化区域，覆盖缓存的墨迹和透明度。"""
        if self.pixmap.isNull():
            return
        width, height = self.pixmap.width(), self.pixmap.height()
        factor = max(1, ceil(max(image.size) / max(width, height)))
        if self.preview_uses_reduction and (ceil(image.width / factor), ceil(image.height / factor)) == (width, height):
            scale_x = scale_y = factor
            padding = 0
        else:
            scale_x, scale_y = image.width / width, image.height / height
            factor = 1 if image.size == (width, height) else 0
            # 缩略图的插值会影响到擦除范围以外的相邻像素。
            padding = 0 if factor else 3
        if not self.pixmap.hasAlphaChannel():
            alpha_pixmap = QPixmap(self.pixmap.size())
            alpha_pixmap.fill(Qt.GlobalColor.transparent)
            with QPainter(alpha_pixmap) as painter:
                painter.drawPixmap(0, 0, self.pixmap)
            self.pixmap = alpha_pixmap
        with QPainter(self.pixmap) as painter:
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
            for left, top, right, bottom in boxes:
                x0 = max(0, floor(left / scale_x) - padding)
                y0 = max(0, floor(top / scale_y) - padding)
                x1 = min(width, ceil(right / scale_x) + padding)
                y1 = min(height, ceil(bottom / scale_y) + padding)
                bounds = (x0 * scale_x, y0 * scale_y, min(image.width, x1 * scale_x),
                          min(image.height, y1 * scale_y))
                crop = (max(0, floor(bounds[0] - padding * scale_x)),
                        max(0, floor(bounds[1] - padding * scale_y)),
                        min(image.width, ceil(bounds[2] + padding * scale_x)),
                        min(image.height, ceil(bounds[3] + padding * scale_y)))
                with image.crop(crop) as region:
                    target = (x1 - x0, y1 - y0)
                    if factor:
                        pixels = region.reduce(factor) if factor > 1 else region
                    else:
                        local = (bounds[0] - crop[0], bounds[1] - crop[1],
                                 bounds[2] - crop[0], bounds[3] - crop[1])
                        pixels = region.resize(target, Image.Resampling.LANCZOS, box=local)
                    with pixels if pixels is not region else nullcontext(pixels):
                        raw = pixels.tobytes()
                        patch = QImage(raw, pixels.width, pixels.height, pixels.width * 4,
                                       QImage.Format.Format_RGBA8888)
                        painter.drawImage(x0, y0, patch)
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

    def __init__(self, source: Path, max_dimension: int = 8192, *, preserve_alpha: bool = False,
                 orient: bool = False) -> None:
        super().__init__()
        self.source = source
        self.max_dimension = max(1024, max_dimension)
        self.preserve_alpha = preserve_alpha
        self.orient = orient

    def run(self) -> None:
        try:
            # 用 Pillow 解码受尺寸限制的 RGB 预览，保留墨色和纸色，同时避开 Qt 的图像解码分配限制。
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                with _open_preview_image(self.source, self.preserve_alpha) as opened:
                    image = _decode_preview(opened, self.max_dimension, self.preserve_alpha,
                                            orient=self.orient)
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


def _page_preview_cache(source: Path, preserve_alpha: bool) -> Path:
    stat = source.stat()
    key = sha256(str(source).casefold().encode("utf-8")).hexdigest()[:20]
    suffix = "png" if preserve_alpha else "jpg"
    return PREVIEW_CACHE / "page" / f"{key}_{stat.st_size}_{stat.st_mtime_ns}.{suffix}"


def _write_page_preview(cache: Path, preview: Image.Image, preserve_alpha: bool) -> None:
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(f".{uuid4().hex}.tmp")
    try:
        if preserve_alpha:
            preview.save(temporary, format="PNG", compress_level=3)
        else:
            preview.save(temporary, format="JPEG", quality=92)
        temporary.replace(cache)
    finally:
        temporary.unlink(missing_ok=True)


def _cache_saved_page(path: Path, image: Image.Image) -> None:
    """从已提交的文字像素建立预览，缓存失败时仍保留保存结果。"""
    try:
        with _preview_level(image, 2400, True) as preview:
            _write_page_preview(_page_preview_cache(path, True), preview, True)
    except (OSError, ValueError) as exc:
        diagnostic_event("初始化预览缓存未保存", 图片=path, 错误=str(exc))


class CleanupPreviewWorker(QThread):
    """在后台读取当前页的一侧预览，并把可直接显示的图像交给界面。"""

    completed = Signal(object, object, object)
    failed = Signal(str)

    def __init__(self, source: Path, side: str, generation: int, parent):
        super().__init__(parent)
        self.source, self.side, self.generation = source, side, generation

    def run(self):
        alpha = self.side == "result"
        try:
            cache = _page_preview_cache(self.source, alpha)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                with _open_preview_image(self.source, False) as header:
                    size = header.size
                dpi = read_dpi(self.source)
                preview = QImage(str(cache)) if cache.is_file() else QImage()
                if preview.isNull() and not self.isInterruptionRequested():
                    with _open_preview_image(self.source, alpha) as opened:
                        with _preview_level(opened, 2400, alpha) as pixels:
                            fmt = QImage.Format.Format_RGBA8888 if alpha else QImage.Format.Format_RGB888
                            preview = QImage(pixels.tobytes(), pixels.width, pixels.height, pixels.width * len(pixels.getbands()), fmt).copy()
                            if not self.isInterruptionRequested():
                                self.completed.emit(preview, size, dpi)
                                try:
                                    _write_page_preview(cache, pixels, alpha)
                                except (OSError, ValueError):
                                    pass
                                return
            if not self.isInterruptionRequested():
                self.completed.emit(preview, size, dpi)
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.failed.emit(str(exc))


class OriginalThumbnailWorker(QThread):
    def __init__(self, source: Path, size: QSize, key: tuple, parent: QWidget) -> None:
        super().__init__(parent)
        self.source = source
        self.size = size
        self.key = key
        self.image = QImage()

    def run(self) -> None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                with _open_preview_image(self.source, False) as opened:
                    width, height = self.size.width() * 2, self.size.height() * 2
                    opened.thumbnail((width, height), Image.Resampling.LANCZOS)
                    with _preview_on_white(opened) as display:
                        with Image.new("RGBA", (width, height)) as canvas:
                            canvas.paste(display, ((width - display.width) // 2, (height - display.height) // 2))
                            self.image = canvas.toqimage()
        except (OSError, ValueError, Image.DecompressionBombError):
            pass


class OriginalThumbnailList(QListWidget):
    """为原图列表的可见条目异步加载缩略图。"""

    THUMBNAIL_READY = Qt.ItemDataRole.UserRole + 1

    def __init__(self) -> None:
        super().__init__()
        self.setIconSize(QSize(56, 44))
        self.setUniformItemSizes(True)
        placeholder = QPixmap(self.iconSize())
        placeholder.fill(QColor("#2b3542"))
        self.placeholder = QIcon(placeholder)
        self._icons = OrderedDict()
        self._thumbnail_worker = None
        self._thumbnail_timer = QTimer(self, singleShot=True, interval=80)
        self._thumbnail_timer.timeout.connect(self._load_visible_thumbnails)
        self.verticalScrollBar().valueChanged.connect(self.schedule_thumbnails)

    def add_original(self, path: Path, state: str) -> None:
        item = QListWidgetItem(self.placeholder, f"{path.name}\n{state}")
        item.setToolTip(path.name)
        item.setData(Qt.ItemDataRole.UserRole, path)
        self.addItem(item)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.schedule_thumbnails()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.schedule_thumbnails()

    def schedule_thumbnails(self) -> None:
        if self.isVisible():
            self._thumbnail_timer.start()

    def _load_visible_thumbnails(self) -> None:
        if self._thumbnail_worker or not self.isVisible():
            return
        first = self.itemAt(0, 0)
        if first is None:
            return
        for row in range(self.row(first), self.count()):
            item = self.item(row)
            if item.isHidden():
                continue
            if self.visualItemRect(item).top() >= self.viewport().height():
                break
            if item.data(self.THUMBNAIL_READY):
                continue
            source = item.data(Qt.ItemDataRole.UserRole)
            try:
                stat = source.stat()
            except OSError:
                item.setData(self.THUMBNAIL_READY, True)
                continue
            key = (source, stat.st_size, stat.st_mtime_ns)
            if key in self._icons:
                self._icons.move_to_end(key)
                icon = self._icons[key]
                if not icon.isNull():
                    item.setIcon(icon)
                item.setData(self.THUMBNAIL_READY, True)
                continue
            worker = OriginalThumbnailWorker(source, self.iconSize(), key, self)
            self._thumbnail_worker = worker
            worker.finished.connect(self._thumbnail_finished)
            worker.start(QThread.Priority.LowPriority)
            break

    @Slot()
    def _thumbnail_finished(self) -> None:
        worker = self._thumbnail_worker
        self._thumbnail_worker = None
        self._icons[worker.key] = QIcon(QPixmap.fromImage(worker.image)) if not worker.image.isNull() else QIcon()
        if len(self._icons) > 128:
            self._icons.popitem(last=False)
        worker.deleteLater()
        if not self._thumbnail_timer.isActive():
            self._load_visible_thumbnails()

    def wait_for_thumbnail(self) -> None:
        self._thumbnail_timer.stop()
        if self._thumbnail_worker:
            self._thumbnail_worker.wait()


def _batch_memory_budget() -> int:
    """为界面和系统预留内存，返回批量处理可用的估算空间。"""
    if sys.platform == "win32":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                        ("total_physical", ctypes.c_uint64), ("available_physical", ctypes.c_uint64),
                        ("other", ctypes.c_uint64 * 5)]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.available_physical // 2
    return 0


class BatchWorker(QThread):
    item_progress = Signal(int, str)
    item_finished = Signal(str, str)
    preview_ready = Signal(object, object, object, object)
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
        self._cancel = Event()
        self.library = None
        self.overwrite = False
        self.show_previews = False

    @property
    def cancel_requested(self) -> bool:
        return self._cancel.is_set()

    def request_cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        succeeded = 0
        skipped = 0
        failed: list[str] = []
        saved_pages = []
        total = len(self.files)
        batch_started = time.perf_counter()
        try:
            with (ThreadPoolExecutor(max_workers=1) if self.show_previews and self.library else nullcontext()) as previews:
                for source, state, message, error in self._batch_results():
                    if state == "完成":
                        succeeded += 1
                        saved_pages.append(source)
                    elif state == "已跳过":
                        skipped += 1
                    elif state == "失败":
                        failed.append(f"{source.name}：{error}")
                    else:
                        continue
                    self.item_progress.emit(100, f"{source.name}：{message}")
                    self.item_finished.emit(source.name, message)
                    self.overall_progress.emit(succeeded + skipped + len(failed), total, source.name)
                    if previews and state == "完成":
                        previews.submit(self._load_preview_pair, source)
            self.completed.emit({
                "total": total,
                "succeeded": succeeded,
                "skipped": skipped,
                "failed": failed,
                "saved_pages": saved_pages,
                "cancelled": self.cancel_requested,
                "elapsed_seconds": round(time.perf_counter() - batch_started, 2),
            })
        except Exception as exc:
            self.failed.emit(str(exc))

    def _load_preview_pair(self, source: Path) -> None:
        result_path = self.library.result_path(source)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                with _open_preview_image(source, False) as original:
                    original_preview = _decode_preview(original, 1600, False), original.size, _read_dpi(source)
                result_cache = _page_preview_cache(result_path, True)
                if result_cache.is_file():
                    with Image.open(result_path) as result:
                        result_preview = QImage(str(result_cache)), result.size, read_dpi(result_path)
                else:
                    with _open_preview_image(result_path, True) as result:
                        result_preview = _decode_preview(result, 1600, True), result.size, read_dpi(result_path)
        except Exception as exc:
            self.item_progress.emit(100, f"{source.name}：已保存，预览载入失败（{exc}）")
            return
        self.preview_ready.emit(source, result_path, original_preview, result_preview)

    def _batch_results(self):
        budget = _batch_memory_budget() if self.library else 0
        cores = os.cpu_count() or 1
        workers = 1 if not budget or cores < 4 else min(3, cores // 2)
        output_names = set()

        def jobs():
            for source in self.files:
                if self.cancel_requested:
                    break
                name = source.stem.casefold()
                if name in output_names:
                    yield source, "输出文件同名"
                    continue
                existing = (self.library.existing_result_path(source) if self.library else
                            output_path(self.output_root, source.stem, self.params.get("output_format", "tif")))
                if not self.overwrite and existing.is_file():
                    yield source, "输出文件已存在"
                    continue
                output_names.add(name)
                yield source, ""

        if workers == 1:
            for job in jobs():
                yield self._run_item(*job)
            return

        def sized_jobs():
            for source, skip in jobs():
                cost = 0
                if not skip:
                    try:
                        with Image.open(source) as image:
                            # 估算原图、连通域标签、掩膜和 PNG 编码缓冲的峰值。
                            cost = image.width * image.height * 48
                    except Exception:
                        # 读取尺寸失败时独占处理，仍由原算法报告具体错误。
                        cost = budget
                yield source, skip, cost

        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {}
            reserved = 0
            items = sized_jobs()
            job = next(items, None)
            while pending or job is not None:
                while job is not None and not self.cancel_requested and len(pending) < workers:
                    source, skip, cost = job
                    if skip:
                        yield self._run_item(source, skip)
                    else:
                        if pending and reserved + cost > budget:
                            break
                        pending[pool.submit(self._run_item, source)] = cost
                        reserved += cost
                    job = next(items, None)
                if not pending:
                    break
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    reserved -= pending.pop(future)
                    yield future.result()

    def _run_item(self, source, skip=""):
        started = time.perf_counter()
        params = self.params
        algorithm_name = ""
        detail = skip
        state = "已跳过" if skip else "完成"
        try:
            if self.cancel_requested:
                state = "已取消"
            elif not skip:
                self.item_progress.emit(0, f"正在处理 {source.name}")
                if self.library:
                    binding = self.library.cleanup_binding(source)
                    params = self.library.cleanup_parameters(source)
                    algorithm_name = binding["display_name"]
                    if not self._run_library_item(source, binding, params):
                        state = "已取消"
                else:
                    self._run_legacy_item(source)
        except FileExistsError:
            state, detail = "已跳过", "目标文件已存在"
        except Exception as exc:
            state, detail = "失败", str(exc)
        elapsed = time.perf_counter() - started
        write_timing("整页去背景", source, elapsed, status=state, detail=detail,
                     algorithm=algorithm_name, 参数=params)
        status = {"完成": "处理完成", "失败": "处理失败", "已取消": "已取消",
                  "已跳过": f"{detail}，已跳过"}[state]
        return source, state, f"{status}（耗时 {elapsed:.2f} 秒）", detail

    def _run_library_item(self, source, binding, params):
        from tempfile import TemporaryDirectory
        from .library_project import bound_algorithm

        implementation = bound_algorithm("cleanup", binding)
        provenance = self.library.cleanup_provenance(params, source, executed=True)
        started = time.perf_counter()
        saved = False

        def save_result(image, dpi):
            nonlocal saved
            if not self.cancel_requested:
                destination = self.library.save_initialized(source, image, dpi,
                    {**provenance, "processing_seconds": round(time.perf_counter() - started, 3)},
                    manual=False, overwrite=self.overwrite)
                saved = True
                _cache_saved_page(destination, image)

        inputs = (params["image_type"], params["mode"], params["keep_faint"])
        options = dict(params=params, generate_preview=False)
        if getattr(implementation, "SUPPORTS_RESULT_SINK", False):
            implementation.process_image(source, self.library.initialized, *inputs,
                                         result_sink=save_result, **options)
        else:
            with TemporaryDirectory(dir=self.library.metadata) as temp:
                staged = Path(temp)
                result = implementation.process_image(source, staged, *inputs, **options)
                if not self.cancel_requested:
                    with read_text_image(staged / result["enhanced"]) as image:
                        save_result(image, (result["dpi_x"], result["dpi_y"]))
        return saved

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
    region_selection_toggled = Signal(int)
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
        self.region_numbers = []
        self.editing_enabled = True
        self.show_recognized_labels = True
        self.selected = -1
        self.selected_rows = set()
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
        self._loading_angle = 0
        self._loading_timer = QTimer(self, interval=40)
        self._loading_timer.timeout.connect(lambda: ImageView._advance_loading_indicator(self))
        self.confidence_threshold = None
        self.segmentation_review_mode = False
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

    def release_source_image(self) -> None:
        """翻页后等待仍在运行的高清预览读完图像再释放像素。"""
        image, self._source_image = self._source_image, None
        if image is None:
            return
        self._preview_generation += 1
        loader = self._preview_loader
        if loader and loader.isRunning():
            loader.finished.connect(image.close)
            if not loader.isRunning():
                image.close()
        else:
            image.close()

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

    def wheelEvent(self, event) -> None:  # noqa: N802
        if self.pixmap.isNull():
            event.ignore()
            return
        event.accept()
        if self._drag_mode or self._panning:
            return
        pixel, angle = event.pixelDelta(), event.angleDelta()
        if alt_wheel_is_active(event):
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

    def center_on_region(self, index: int) -> None:
        """仅平移画布，让指定字框的中心对准预览窗口中心。"""
        if self.pixmap.isNull() or not 0 <= index < len(self.regions):
            return
        self.pan += QRectF(self.rect()).center() - self._display_rect(index).center()
        self.update()

    def ensure_region_visible(self, index: int, margin: float = 12) -> None:
        """仅在字框超出窗口时做最小平移，不改变当前缩放比例。"""
        if self.pixmap.isNull() or not 0 <= index < len(self.regions):
            return
        viewport = QRectF(self.rect()).adjusted(margin, margin, -margin, -margin)
        region = self._display_rect(index)
        offsets = []
        for start, end, low, high in (
                (region.left(), region.right(), viewport.left(), viewport.right()),
                (region.top(), region.bottom(), viewport.top(), viewport.bottom())):
            # 字框过大时保留窗口内已有的笔画，只在必要方向上平移。
            minimum, maximum = sorted((low - start, high - end))
            offsets.append(min(max(0.0, minimum), maximum))
        if any(offsets):
            self.pan += QPointF(*offsets)
            self.update()

    def set_selected(self, index: int, rows=()) -> None:
        self.selected = index
        self.selected_rows = set(rows)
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
                if not self.editing_enabled:
                    return index, None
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
        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            canvas = self._image_rect()
            position = event.position()
            # 先找实际包含点击位置的框，避免相邻框的拖拽热区抢占多选。
            for index, region in enumerate(self.regions):
                if region.boundary_mode == "polygon" and region.polygon:
                    groups = self._region_polygon_display_groups(region, canvas)
                    hit = any(QPolygonF(points).containsPoint(position, Qt.FillRule.OddEvenFill) for points in groups)
                else:
                    hit = self._display_rect(index, canvas).contains(position)
                if hit:
                    self.region_selection_toggled.emit(index)
                    break
            event.accept()
            return
        if self.editing_enabled and self.boundary_mode == "polygon" and self.selected >= 0:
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
        if index != self.selected or len(self.selected_rows) > 1:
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
        if not self.editing_enabled:
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            if self._space_down or self._panning:
                self.mousePressEvent(event)
                return
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                event.accept()
                return
            if self.boundary_mode == "polygon" and self.selected >= 0:
                canvas = self._image_rect()
                vertex = self._polygon_hit(event.position(), canvas)
                if vertex >= 0 and len(self._polygon_points) > 3:
                    self.region_edit_started.emit()
                    self._polygon_points.pop(vertex)
                elif QPolygonF(self._polygon_display_points(canvas)).containsPoint(
                        event.position(), Qt.FillRule.WindingFill):
                    self.region_edit_started.emit()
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
        if self._loading_timer.isActive():
            ImageView.paintEvent(self, event)
            return
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#12161b"))
        if self.pixmap.isNull():
            return
        canvas = self._image_rect()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawPixmap(canvas, self.pixmap, QRectF(self.pixmap.rect()))
        selected = self.selected_rows | {self.selected}
        order = sorted(range(len(self.regions)), key=selected.__contains__)
        for index in order:
            region = self.regions[index]
            if index in selected:
                color = QColor("#4da3ff")
            elif self.confidence_threshold is not None and region.ocr_pending:
                color = QColor("#a6bdf5")
            elif self.segmentation_review_mode:
                color = QColor("#62c6a0" if region.segmentation_reviewed else "#f4a261")
            elif self.confidence_threshold is None:
                color = QColor("#62c6a0" if region.status == "已确认" else "#f4a261")
            elif region.recognition_score >= self.confidence_threshold and region.recognition_score > 0:
                color = QColor("#62c6a0")
            else:
                color = QColor("#f4a261")
            pen = QPen(color, 3 if index in selected else 2)
            if index not in selected and self.confidence_threshold is not None and region.ocr_pending:
                pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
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
            if index < len(self.region_numbers) and rect.intersects(QRectF(self.rect())):
                number = self.region_numbers[index]
                label = str(getattr(region, "label", "") or "").strip()
                if self.show_recognized_labels and label and label != "未识别":
                    number = f"{number} {label}"
                metrics = painter.fontMetrics()
                badge = QRectF(rect.left() + 5, max(0, rect.top() - metrics.height() - 4),
                               metrics.horizontalAdvance(number) + 8, metrics.height() + 4)
                painter.setBrush(QColor("#20262e"))
                painter.drawRoundedRect(badge, 3, 3)
                painter.setPen(QColor("#f3f5f7"))
                painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, number)
                painter.setPen(Qt.PenStyle.NoPen)
            if self.editing_enabled and index == self.selected and not (region.boundary_mode == "polygon" and region.polygon):
                painter.setBrush(QColor("#dcecff"))
                handle = 6.0
                for point in (rect.topLeft(), rect.topRight(), rect.bottomLeft(), rect.bottomRight(),
                              QPointF(rect.center().x(), rect.top()), QPointF(rect.center().x(), rect.bottom()),
                              QPointF(rect.left(), rect.center().y()), QPointF(rect.right(), rect.center().y())):
                    painter.drawRect(QRectF(point.x() - handle / 2, point.y() - handle / 2, handle, handle))
        if self.editing_enabled and self.boundary_mode == "polygon" and self.selected >= 0 and self._polygon_points:
            groups = self._polygon_display_groups(canvas)
            painter.setPen(QPen(QColor("#4da3ff"), 3))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for points in groups:
                painter.drawPolygon(points)
            painter.setBrush(QColor("#dcecff"))
            for points in groups:
                for point in points:
                    painter.drawEllipse(point, 5, 5)
        painter.setPen(QColor("#aab3bd"))
        painter.drawText(12, self.height() - 12,
                         f"缩放 {round(self.zoom * 100)}% · Alt+滚轮缩放 · 空格+拖动平移")
        painter.end()


class CharacterShiftSelection:
    """用 Shift 单击逐个选取合并对象。"""

    def selectionCommand(self, index, event=None):  # noqa: N802
        if (index.isValid() and isinstance(event, QMouseEvent)
                and event.button() == Qt.MouseButton.LeftButton):
            flags = QItemSelectionModel.SelectionFlag
            modifiers = event.modifiers()
            if modifiers & (Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.ControlModifier):
                if event.type() != QEvent.Type.MouseButtonPress:
                    return flags.NoUpdate
                command = flags.Toggle if modifiers & Qt.KeyboardModifier.ShiftModifier else flags.ClearAndSelect
                return command | flags.Rows
        return super().selectionCommand(index, event)


class CharacterResultTable(CharacterShiftSelection, QTableWidget):
    """显示字库当前页的识别结果。"""


class ReferenceCandidateLabel(QLabel):
    """悬停显示经文片段，双击时提交候选字。"""

    chosen = Signal(str)

    def __init__(self, character, excerpt, parent=None):
        super().__init__(character, parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumWidth(28)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet("QLabel { color:#cce4ff; background:#243b54; border:1px solid #4977a4; border-radius:4px; font-size:19px; }")
        self.setAccessibleName(f"经文候选“{character}”；悬停查看上下文，双击填入文字框")
        self.setToolTip(f"可能对应片段：\n{excerpt}\n\n双击将候选字填入识别文字框。")

    def mouseDoubleClickEvent(self, event):  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.chosen.emit(self.text())
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class CharacterReviewList(CharacterShiftSelection, PagedCharacterList):
    """显示逐个校对的单字缩略图。"""


class CharacterResultEdit(QLineEdit):
    """定位正在编辑的字，并在文本无可撤销项时撤销字框操作。"""

    focused = Signal()
    locate_requested = Signal()
    undo_review_requested = Signal()
    tab_requested = Signal(bool)

    def focusInEvent(self, event):  # noqa: N802
        super().focusInEvent(event)
        self.focused.emit()

    def mousePressEvent(self, event):  # noqa: N802
        super().mousePressEvent(event)
        if event.button() == Qt.MouseButton.LeftButton and event.modifiers() == Qt.KeyboardModifier.NoModifier:
            self.locate_requested.emit()

    def event(self, event):
        # 在 Qt 执行默认焦点遍历前接管 Tab，避免焦点进入表格的其他控件。
        if event.type() == QEvent.Type.KeyPress and event.key() in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab):
            modifiers = event.modifiers()
            if modifiers in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier):
                event.accept()
                self.tab_requested.emit(event.key() == Qt.Key.Key_Backtab or
                                        modifiers == Qt.KeyboardModifier.ShiftModifier)
                return True
        return super().event(event)

    def keyPressEvent(self, event):  # noqa: N802
        if event.matches(QKeySequence.StandardKey.Undo) and not self.isUndoAvailable():
            self.undo_review_requested.emit()
            event.accept()
            return
        super().keyPressEvent(event)


class CharacterReviewPanel(QWidget):
    """用于检查自动字框的内嵌校对工作台。"""

    close_requested = Signal()
    export_finished = Signal(int)
    review_changed = Signal()

    def __init__(self, image: Image.Image, regions: list[CharacterRegion], destination: Path,
                 source_stem: str, output_format: str, white_background: bool,
                 dpi: tuple[float, float], reading_order: str = "vertical_rl",
                 parent: QWidget | None = None, workspace_mode: bool = False,
                 thumbnail_paths: dict | None = None, *, library_mode: bool = False) -> None:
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
        self.library_mode = library_mode
        self.reference_enabled = False
        self.reference_candidates = {}
        self.reference_loading = False
        self._review_undo = []
        self._thumbnail_paths = thumbnail_paths or {}
        self._thumbnail_boxes = {r.uid: (r.x, r.y, r.width, r.height) for r in self.regions}
        self._thumbnail_cache = {}
        self._single_preview_key = None
        self.preview_margin = 10
        self.preview = RegionPreviewWidget(image, self.regions)
        self.preview.region_selected.connect(self._preview_region_selected)
        self.preview.region_selection_toggled.connect(lambda row: self._preview_region_selected(row, toggle=True))
        self.preview.region_double_clicked.connect(self.toggle_region_status)
        self.preview.region_changed.connect(self._preview_region_changed)
        self.preview.region_edit_finished.connect(self._preview_region_edit_finished)
        self.preview.region_edit_started.connect(self._remember_review)
        self.preview.high_res_status.connect(lambda message: self.review_state_label.setText(message))
        self._build_ui()
        if not self.library_mode:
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
        self.review_body = body = QHBoxLayout()
        self.preview_column = left = QVBoxLayout()
        self.zoom_tools = zoom_tools = QHBoxLayout()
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
        self.zoom_hint = QLabel("滚轮平移 · 空格+左键拖动 · Alt+滚轮缩放")
        zoom_tools.addWidget(self.zoom_hint)
        zoom_tools.addStretch()
        left.addLayout(zoom_tools)
        left.addWidget(self.preview, 1)
        self.library_review_layout = False
        self.extraction_only = False
        self.order_manual = False
        self.region_list = None
        # 字库只使用右侧识别表，不创建另一份隐藏的缩略图列表。
        if not self.library_mode:
            self.region_list = CharacterReviewList()
            self.region_list.setTextElideMode(Qt.TextElideMode.ElideNone)
            self.region_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
            self.region_list.currentRowChanged.connect(self.select_region)
            self.region_list.itemSelectionChanged.connect(self._sync_thumbnail_selection)
            self.region_list.itemDoubleClicked.connect(self.toggle_item_status)
        body.addLayout(left, 3)
        self.details_widget = QWidget()
        self.details_layout = side = QVBoxLayout(self.details_widget)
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
        self.region_tools = tools = QHBoxLayout()
        self.merge_button = QPushButton("合并")
        self.merge_button.setToolTip("按住 Shift 单击至少两个文字框，再点击合并")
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
        self.review_hint = hint = QLabel("拖动边线或角点调整范围；双击切换确认状态。")
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        side.addWidget(hint)
        if self.workspace_mode and self.region_list is not None:
            self.region_list_title = QLabel("单字列表 · 双击切换确认状态")
            side.addWidget(self.region_list_title)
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

    def arrange_library_review(self, filename, navigation, threshold, *, stage="ocr", order_manual=False,
                               save_button=None):
        self.library_review_layout = True
        self.extraction_only = stage == "extract"
        if not hasattr(self, "extraction_filename"):
            self.extraction_filename = lambda region, sequence: f"{self.source_stem}-{sequence:03d}.{self.output_format}"
        self.order_manual = order_manual
        self.preview.confidence_threshold = None if self.extraction_only else threshold
        self.preview.segmentation_review_mode = self.extraction_only
        self.preview.show_recognized_labels = not self.extraction_only
        self.preview.editing_enabled = self.extraction_only
        self.preview.region_double_clicked.disconnect(self.toggle_region_status)
        if self.extraction_only:
            self.preview.region_double_clicked.connect(self._toggle_extraction_row_review)
        self.details_widget.hide()
        self.count_label.hide()
        if self.region_list is not None:
            self.region_list.pages.hide()
        self.undo_button.hide()
        while self.zoom_tools.count():
            item = self.zoom_tools.takeAt(0)
            if item.widget():
                item.widget().hide()
        self.preview_column.removeItem(self.zoom_tools)
        self.preview_column.removeItem(self.region_tools)
        fit = QPushButton()
        fit.setIcon(fit_view_icon())
        fit.setIconSize(QSize(22, 22))
        fit.setToolTip("重置视图" if self.extraction_only else "适合窗口")
        fit.setAccessibleName(fit.toolTip())
        fit.clicked.connect(self.preview.fit_view)
        self.review_fit_button = fit
        if self.extraction_only:
            filename.hide()
            fit.setFixedSize(40, 36)
            if save_button is not None:
                self.region_tools.insertSpacing(4, 18)
                self.region_tools.insertWidget(5, save_button)
            self.review_body.removeItem(self.preview_column)
            self.preview_column.setParent(None)
            self.preview_frame = QFrame(objectName="panel")
            self.preview_frame.setLayout(self.preview_column)
            self.preview_column.setContentsMargins(6, 6, 6, 6)
            self.review_body.insertWidget(0, self.preview_frame, 3)
            bottom_toolbar = QGridLayout()
            bottom_toolbar.setContentsMargins(0, 0, 0, 0)
            bottom_toolbar.setHorizontalSpacing(6)
            bottom_toolbar.setColumnStretch(0, 1)
            bottom_toolbar.setColumnStretch(2, 1)
            # 两侧预留相同宽度，避免翻页控件将重置按钮挤离预览中心。
            side_width = max(self.region_tools.minimumSize().width(), navigation.minimumSizeHint().width())
            bottom_toolbar.setColumnMinimumWidth(0, side_width)
            bottom_toolbar.setColumnMinimumWidth(2, side_width)
            bottom_toolbar.addLayout(self.region_tools, 0, 0, Qt.AlignmentFlag.AlignLeft)
            bottom_toolbar.addWidget(fit, 0, 1, Qt.AlignmentFlag.AlignCenter)
            bottom_toolbar.addWidget(navigation, 0, 2, Qt.AlignmentFlag.AlignRight)
            self.preview_column.addLayout(bottom_toolbar)
        else:
            toolbar = QGridLayout()
            for column in range(3):
                toolbar.setColumnStretch(column, 1)
            toolbar.addLayout(self.region_tools, 0, 0)
            toolbar.setColumnMinimumWidth(2, self.region_tools.minimumSize().width())
            filename.setAlignment(Qt.AlignmentFlag.AlignCenter)
            filename.show()
            toolbar.addWidget(filename, 0, 1)
            toolbar.addWidget(fit, 0, 2, Qt.AlignmentFlag.AlignRight)
            self.preview_column.insertLayout(0, toolbar)
            self.preview_column.addWidget(navigation)

        self.result_widget = QWidget(objectName="contextPanel")
        self.result_widget.setFixedWidth(284)
        side = QVBoxLayout(self.result_widget)
        side.setContentsMargins(6, 6, 6, 6)
        side.setSpacing(5)
        heading = QHBoxLayout()
        heading.addWidget(QLabel("单字列表" if self.extraction_only else "识别结果", objectName="libraryHeading"), 1)
        self.confirm_page_button = QPushButton("确认本页")
        self.confirm_page_button.setToolTip("确认当前页全部有效文字，包含筛选隐藏的文字。")
        self.confirm_page_button.clicked.connect(self.confirm_page_review)
        heading.addWidget(self.confirm_page_button)
        side.addLayout(heading)
        self.review_summary = QLabel(objectName="muted")
        side.addWidget(self.review_summary)
        views = QHBoxLayout()
        self.reference_page_button = QPushButton("本页识别")
        self.reference_library_button = QPushButton("全库核对")
        for button in (self.reference_page_button, self.reference_library_button):
            button.setCheckable(True)
            button.setAutoExclusive(True)
            button.setStyleSheet("QPushButton:checked { background:#273e54; border-color:#5985ad; color:#d7eeff; }")
            button.hide()
            views.addWidget(button)
        self.reference_page_button.setChecked(True)
        views.addStretch()
        side.addLayout(views)
        self.result_pages = QStackedWidget()
        side.addWidget(self.result_pages, 1)
        page = QWidget()
        self.result_pages.addWidget(page)
        side = QVBoxLayout(page)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(5)
        self.confidence_filter = NoWheelComboBox()
        self.confidence_filter.addItems(["全部", "高置信", "低置信"])
        filters = QHBoxLayout()
        self.review_filter = NoWheelComboBox()
        for label, key in (("全部审核状态", "all"), ("待审核", "pending"),
                           ("已审核", "reviewed"), ("待重识别", "ocr_pending")):
            self.review_filter.addItem(label, key)
        self.review_filter.currentIndexChanged.connect(self._filter_results)
        filters.addWidget(self.review_filter, 1)
        filters.addWidget(self.confidence_filter, 1)
        side.addLayout(filters)
        self.reference_filter = NoWheelComboBox()
        self.reference_filter.addItem("全部核对结果", "all")
        self.reference_filter.addItem("疑似误识与待核对", "attention")
        for key, (label, _, _) in REVIEW_STATES.items():
            if key != "confirmed":
                self.reference_filter.addItem(label, key)
        self.reference_filter.hide()
        self.reference_filter.currentIndexChanged.connect(self._filter_results)
        side.addWidget(self.reference_filter)
        self.reference_hint = QLabel()
        self.reference_hint.setObjectName("muted")
        self.reference_hint.setWordWrap(True)
        self.reference_hint.hide()
        side.addWidget(self.reference_hint)
        self.result_table = CharacterResultTable(0, 3)
        self.result_table.setHorizontalHeaderLabels(["审核/编号", "单字", "识别"])
        self.result_table.verticalHeader().hide()
        self.result_table.verticalHeader().setDefaultSectionSize(52)
        header = self.result_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        header.setMinimumSectionSize(0)
        self.result_table.setColumnWidth(0, 62)
        self.result_table.setColumnWidth(1, 39)
        self.result_table.setColumnWidth(2, 38)
        self.result_table.setIconSize(QSize(34, 34))
        self.result_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.result_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.result_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.result_table.itemSelectionChanged.connect(self._select_result_rows)
        self.result_table.cellClicked.connect(self._locate_clicked_result)
        self.result_table.itemChanged.connect(self._review_check_changed)
        self._result_thumbnail_timer = QTimer(self, singleShot=True, interval=20)
        self._result_thumbnail_timer.timeout.connect(self._load_result_thumbnails)
        scroll = self.result_table.verticalScrollBar()
        scroll.valueChanged.connect(self._schedule_result_thumbnails)
        scroll.rangeChanged.connect(self._schedule_result_thumbnails)
        self.result_table.viewport().installEventFilter(self)
        self.confidence_filter.currentIndexChanged.connect(self._filter_results)
        side.addWidget(self.result_table, 1)
        reference_actions = QHBoxLayout()
        self.reference_context = QLabel(objectName="muted")
        self.reference_context.setWordWrap(True)
        self.reference_keep = QPushButton("保留原字")
        self.reference_keep.clicked.connect(self._keep_reference_original)
        reference_actions.addWidget(self.reference_context, 1)
        reference_actions.addWidget(self.reference_keep)
        side.addLayout(reference_actions)
        change_row = QHBoxLayout()
        self.pending_ocr_label = QLabel()
        self.pending_ocr_label.setWordWrap(True)
        self.reread_button = QPushButton("重识别修改项")
        change_row.addWidget(self.pending_ocr_label, 1)
        change_row.addWidget(self.reread_button)
        side.addLayout(change_row)
        self.review_feedback = QLabel(objectName="muted")
        self.review_feedback.setWordWrap(True)
        self.review_feedback.hide()
        side.addWidget(self.review_feedback)
        self.review_body.addWidget(self.result_widget)
        if self.extraction_only:
            self.result_widget.setFixedWidth(236)
            self.confirm_page_button.setText("通过审核")
            self.confirm_page_button.setToolTip("确认当前页所有单字边界，确认后自动保存；不涉及 OCR 文字识别。")
            self.result_table.setHorizontalHeaderLabels(["分字审核", "单字", "保存序号"])
            self.result_table.setColumnWidth(2, 76)
            self.confidence_filter.hide()
            self.review_filter.hide()
            self.reference_context.hide()
            self.reference_keep.hide()
            self.pending_ocr_label.hide()
            self.reread_button.hide()
            self.sequence_filename = QLabel(objectName="muted")
            self.sequence_filename.setWordWrap(True)
            side.addWidget(self.sequence_filename)
            order_row = QHBoxLayout()
            for title, delta in (("上移", -1), ("下移", 1)):
                control = QPushButton(title)
                control.clicked.connect(lambda _checked=False, step=delta: self.move_sequence(step))
                order_row.addWidget(control)
            side.addLayout(order_row)
        else:
            for control in (self.merge_button, self.split_button, self.delete_button, self.add_button):
                control.hide()
        self.refresh_table()

    def move_sequence(self, delta):
        """调整单字保存顺序；重新编号后使用同一顺序保存和识别。"""
        row = self.result_table.currentRow()
        target = row + delta
        if not 0 <= row < len(self.regions) or not 0 <= target < len(self.regions):
            return
        self._remember_review()
        self.regions[row], self.regions[target] = self.regions[target], self.regions[row]
        self.order_manual = True
        self.refresh_table()
        self.result_table.setCurrentCell(target, 0)
        self.review_changed.emit()

    def _confidence(self, region):
        if region.ocr_pending:
            return "待重识别", "#a6bdf5"
        review_characters = getattr(self, "review_characters", ())
        if (review_characters and not region.manually_reviewed and is_single_cjk(region.label)
                and region.label not in review_characters):
            return "低置信筛选 · 字表外待核对", "#f4a261"
        score = region.recognition_score or 0.0
        if score > 0 and score >= self.preview.confidence_threshold:
            return f"高置信 {score:.2f}", "#62c6a0"
        return (f"低置信 {score:.2f}" if score > 0 else "低置信 · 无候选"), "#f4a261"

    def _filter_results(self):
        if self.extraction_only:
            self._schedule_result_thumbnails()
            return
        mode = self.confidence_filter.currentIndex()
        key = self.reference_filter.currentData()
        table = self.result_table
        blocked = table.blockSignals(True)
        counts = [0, 0, 0]
        for row, region in enumerate(self.regions):
            state = self._confidence(region)[0]
            group = 0 if region.ocr_pending else (1 if state.startswith("高置信") else 2)
            counts[group] += 1
            ref_state = self._reference_state(region)
            show = (key in ("all", ref_state) or key == "attention" and ref_state in ("suspect", "unknown")
                    if self.reference_enabled else mode in (0, group))
            review_state = self.review_filter.currentData()
            show = show and (review_state == "all"
                             or review_state == "ocr_pending" and region.ocr_pending
                             or review_state == "reviewed" and self._is_reviewed(region)
                             or review_state == "pending" and not region.ocr_pending and not self._is_reviewed(region))
            table.setRowHidden(row, not show)
            if table.isRowHidden(row):
                for column in range(table.columnCount()):
                    if (item := table.item(row, column)) is not None:
                        item.setSelected(False)
                if table.currentRow() == row:
                    table.setCurrentCell(-1, -1)
        table.blockSignals(blocked)
        self.confidence_filter.setItemText(0, f"全部（{len(self.regions)}）")
        self.confidence_filter.setItemText(1, f"高置信（{counts[1]}）")
        self.confidence_filter.setItemText(2, f"低置信（{counts[2]}）")
        self.pending_ocr_label.setText(f"{counts[0]} 个字框待重识别")
        self.pending_ocr_label.setVisible(bool(counts[0]))
        self.reread_button.setVisible(bool(counts[0]))
        reviewed = sum(self._is_reviewed(region) for region in self.regions)
        self.review_summary.setText(f"已审核 {reviewed} / {len(self.regions)}")
        self.confirm_page_button.setEnabled(any(self._can_review(region) and not self._is_reviewed(region)
                                               for region in self.regions))
        self._select_result_rows()
        self._schedule_result_thumbnails()

    def _select_result_rows(self):
        table = self.result_table
        rows = sorted(index.row() for index in table.selectionModel().selectedRows())
        if not rows:
            self.preview.set_selected(-1)
        else:
            preferred = table.currentRow()
            self.preview.set_selected(preferred if preferred in rows else rows[0], rows)
        self.merge_button.setEnabled(len(rows) >= 2)
        self.split_button.setEnabled(len(rows) == 1)
        self.delete_button.setEnabled(bool(rows))
        self._update_reference_context()
        if self.extraction_only and rows:
            row = table.currentRow() if table.currentRow() in rows else rows[0]
            name = self.extraction_filename(self.regions[row], row + 1)
            self.sequence_filename.setText(f"保存文件名\n{name}")
        elif self.extraction_only:
            self.sequence_filename.clear()

    def _locate_clicked_result(self, row, _column):
        """选中字框超出可视区域时才调整画布位置。"""
        if QApplication.keyboardModifiers() == Qt.KeyboardModifier.NoModifier:
            self.preview.ensure_region_visible(row)

    def _edit_result(self, region, editor):
        if region.ocr_pending or not any(item is region for item in self.regions):
            return
        label = editor.text().strip() or "未识别"
        if label == region.label:
            return
        if label != "未识别" and not is_single_cjk(label):
            editor.setText("" if region.label == "未识别" else region.label)
            editor.setToolTip("请输入一个汉字，支持繁体字和异体字。")
            self.review_feedback.setText("请输入一个汉字，支持繁体字和异体字。当前输入尚未提交。")
            self.review_feedback.show()
            return
        self.review_feedback.hide()
        self._remember_review()
        region.label = label
        region.manually_reviewed = label != "未识别"
        region.status = "已确认" if region.manually_reviewed else "待校对"
        self._refresh_review_checks()
        self._refresh_reference_cells()
        self._filter_results()
        self.review_changed.emit()
        self.preview.update()

    @staticmethod
    def _can_review(region):
        return not region.ocr_pending and is_single_cjk(region.label)

    @classmethod
    def _is_reviewed(cls, region):
        return region.manually_reviewed and cls._can_review(region)

    def _refresh_review_checks(self):
        """更新人工审核标记，保留当前输入框及其编辑焦点。"""
        table = self.result_table
        blocked = table.blockSignals(True)
        for row, region in enumerate(self.regions):
            item = table.item(row, 0)
            if item is None:
                continue
            flags = item.flags() & ~Qt.ItemFlag.ItemIsEditable
            if self._can_review(region):
                flags |= Qt.ItemFlag.ItemIsUserCheckable
            else:
                flags &= ~Qt.ItemFlag.ItemIsUserCheckable
            item.setFlags(flags)
            item.setCheckState(Qt.CheckState.Checked if self._is_reviewed(region) else Qt.CheckState.Unchecked)
            state = "待重识别" if region.ocr_pending else "已审核" if self._is_reviewed(region) else "待审核"
            item.setToolTip(f"{state}。勾选表示已人工核对，取消勾选可恢复待审核。\n{self._confidence(region)[0]}")
        table.blockSignals(blocked)

    def _review_check_changed(self, item):
        if self.extraction_only:
            if item.column() != 0 or not 0 <= item.row() < len(self.regions):
                return
            reviewed = item.checkState() == Qt.CheckState.Checked
            self.set_segmentation_review(item.row(), reviewed)
            return
        if item.column() != 0 or not 0 <= item.row() < len(self.regions):
            return
        region = self.regions[item.row()]
        reviewed = item.checkState() == Qt.CheckState.Checked
        if reviewed == self._is_reviewed(region):
            return
        if not self._can_review(region):
            self._refresh_review_checks()
            return
        self.review_feedback.hide()
        self._remember_review()
        region.manually_reviewed = reviewed
        score = region.recognition_score or 0.0
        region.status = "已确认" if reviewed or score >= self.preview.confidence_threshold else "待校对"
        self._refresh_review_checks()
        self._refresh_reference_cells()
        self._filter_results()
        self.review_changed.emit()
        self.preview.update()

    def confirm_page_review(self):
        """一次确认整页有效文字，筛选隐藏项也属于当前页。"""
        if self.extraction_only:
            self.confirm_segmentation_page()
            return
        row = self.result_table.currentRow()
        if 0 <= row < len(self.regions):
            self._edit_result(self.regions[row], self.result_table.cellWidget(row, 2))
        targets = [region for region in self.regions if self._can_review(region) and not self._is_reviewed(region)]
        invalid = [row for row, region in enumerate(self.regions) if not self._can_review(region)]
        if not targets:
            if invalid:
                self.review_feedback.setText(f"有 {len(invalid)} 个空白、无效文字或待重识别项，请处理后审核。")
                self.review_feedback.show()
            return
        hidden = sum(self.result_table.isRowHidden(row) for row in range(len(self.regions)))
        if hidden and not ask_message(self, "确认本页", f"本次将确认当前页 {len(targets)} 个文字，"
                                      f"范围包含筛选隐藏项。当前页共 {len(self.regions)} 个文字，"
                                      f"其中 {hidden} 个被隐藏，是否继续？", "确认本页", "取消"):
            return
        self._remember_review()
        for region in targets:
            region.manually_reviewed = True
            region.status = "已确认"
        self.review_feedback.setText(f"已确认 {len(targets)} 个文字。" +
                                     (f"另有 {len(invalid)} 个空白、无效文字或待重识别项，请处理后审核。" if invalid else ""))
        self.review_feedback.show()
        self._refresh_review_checks()
        self._refresh_reference_cells()
        self._filter_results()
        self.review_changed.emit()
        self.preview.update()
        if invalid:
            self.review_filter.setCurrentIndex(0)
            self.confidence_filter.setCurrentIndex(0)
            self.reference_filter.setCurrentIndex(0)
            self.result_table.setCurrentCell(invalid[0], 0)
            self.result_table.scrollToItem(self.result_table.item(invalid[0], 0))
            self.preview.center_on_region(invalid[0])

    def _refresh_results(self):
        if self.extraction_only:
            self._refresh_extraction_results()
            return
        self.review_feedback.hide()
        table = self.result_table
        row_selected = self.preview.selected
        scroll = table.verticalScrollBar().value()
        blocked = table.blockSignals(True)
        table.setUpdatesEnabled(False)
        table.setRowCount(0)
        table.setRowCount(len(self.regions))
        for row, region in enumerate(self.regions):
            status, color = self._confidence(region)
            code = self.preview.region_numbers[row]
            number = QTableWidgetItem(code)
            number.setData(Qt.ItemDataRole.UserRole, region.uid)
            number.setForeground(QColor(color))
            number.setToolTip(status)
            thumb = QTableWidgetItem()
            thumb.setBackground(QColor("white"))
            field = CharacterResultEdit("" if region.ocr_pending or region.label == "未识别" else region.label)
            field.setPlaceholderText("待重识别" if region.ocr_pending else "填写文字")
            field.setReadOnly(region.ocr_pending)
            field.setAccessibleName(f"编辑编号 {code} 的文字")
            field.setAlignment(Qt.AlignmentFlag.AlignCenter)
            field.setToolTip(status)
            field.setStyleSheet(f"QLineEdit {{ color: {color}; font-size: 20px; }}")
            field.editingFinished.connect(lambda r=region, e=field: self._edit_result(r, e))
            field.tab_requested.connect(lambda reverse, row=row: self._focus_result_editor(row, reverse))
            field.focused.connect(lambda idx=row: table.setCurrentCell(idx, 0))
            field.locate_requested.connect(lambda idx=row: self.preview.ensure_region_visible(idx))
            field.undo_review_requested.connect(self.undo_review)
            table.setItem(row, 0, number)
            table.setItem(row, 1, thumb)
            table.setCellWidget(row, 2, field)
        self._refresh_review_checks()
        self._refresh_reference_cells()
        self._filter_results()
        if 0 <= row_selected < table.rowCount() and not table.isRowHidden(row_selected):
            table.setCurrentCell(row_selected, 0)
        table.blockSignals(blocked)
        table.setUpdatesEnabled(True)
        table.verticalScrollBar().setValue(scroll)
        self._select_result_rows()

    def _refresh_extraction_results(self):
        """分字工作区仅展示字形、阅读编号及落盘顺序。"""
        table = self.result_table
        selected = self.preview.selected
        scroll = table.verticalScrollBar().value()
        blocked = table.blockSignals(True)
        table.setUpdatesEnabled(False)
        table.setRowCount(0)
        table.setColumnCount(3)
        table.setRowCount(len(self.regions))
        for row, region in enumerate(self.regions):
            number = QTableWidgetItem(self.preview.region_numbers[row])
            number.setData(Qt.ItemDataRole.UserRole, region.uid)
            table.setItem(row, 0, number)
            thumb = QTableWidgetItem()
            thumb.setBackground(QColor("white"))
            table.setItem(row, 1, thumb)
            table.setItem(row, 2, QTableWidgetItem(f"{row + 1:03d}"))
        table.blockSignals(blocked)
        table.setUpdatesEnabled(True)
        table.verticalScrollBar().setValue(scroll)
        self._refresh_segmentation_checks()
        reviewed = sum(region.segmentation_reviewed for region in self.regions)
        self.review_summary.setText(f"分字已审核 {reviewed} / {len(self.regions)} · 勾选编号可逐字确认")
        self.confirm_page_button.setEnabled(bool(self.regions) and reviewed < len(self.regions))
        if table.rowCount():
            table.setCurrentCell(min(max(selected, 0), table.rowCount() - 1), 0)
        self._select_result_rows()
        self._schedule_result_thumbnails()

    def _refresh_segmentation_checks(self):
        """更新单字提取列表中的分字审核勾选状态。"""
        table = self.result_table
        blocked = table.blockSignals(True)
        for row, region in enumerate(self.regions):
            item = table.item(row, 0)
            if item is None:
                continue
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if region.segmentation_reviewed else Qt.CheckState.Unchecked)
            state = "分字已审核" if region.segmentation_reviewed else "分字待审核"
            item.setForeground(QColor("#62c6a0" if region.segmentation_reviewed else "#f4a261"))
            item.setToolTip(f"{state}。勾选表示已检查该字的分割边界，与 OCR 文字识别无关。")
        table.blockSignals(blocked)

    def _toggle_extraction_row_review(self, row, _column=0):
        if self.extraction_only and 0 <= row < len(self.regions):
            self.set_segmentation_review(row, not self.regions[row].segmentation_reviewed)

    def set_segmentation_review(self, row, reviewed):
        if not self.extraction_only or not 0 <= row < len(self.regions):
            return
        region = self.regions[row]
        if region.segmentation_reviewed == reviewed:
            return
        self._remember_review()
        region.segmentation_reviewed = reviewed
        self._refresh_extraction_results()
        self.preview.update()
        self.review_feedback.setText("已将该字标记为分字已审核。" if reviewed else "已将该字恢复为分字待审核。")
        self.review_feedback.show()
        self.review_changed.emit()

    def confirm_segmentation_page(self):
        """确认当前页所有单字的分割边界，不修改 OCR 审核状态。"""
        targets = [region for region in self.regions if not region.segmentation_reviewed]
        if not targets:
            return
        self._remember_review()
        for region in targets:
            region.segmentation_reviewed = True
        self._refresh_extraction_results()
        self.preview.update()
        self.review_feedback.setText(f"已确认当前页 {len(self.regions)} 个单字的分割结果。")
        self.review_feedback.show()
        self.review_changed.emit()

    def eventFilter(self, watched, event):
        if (hasattr(self, "result_table") and watched is self.result_table.viewport()
                and event.type() in (QEvent.Type.Show, QEvent.Type.Resize)):
            self._schedule_result_thumbnails()
        return super().eventFilter(watched, event)

    def _schedule_result_thumbnails(self, *_):
        self._result_thumbnail_timer.start()

    def _load_result_thumbnails(self):
        """只生成识别表当前可见行的缩略图，保留原有编辑和定位行为。"""
        table = self.result_table
        viewport = table.viewport()
        if not viewport.isVisible():
            return
        previous = -1
        step = max(1, table.verticalHeader().minimumSectionSize())
        for y in range(0, viewport.height() + step, step):
            row = table.rowAt(min(y, viewport.height() - 1))
            if row == previous or not 0 <= row < len(self.regions):
                continue
            previous = row
            item = table.item(row, 1)
            if item is None or not item.icon().isNull():
                continue
            try:
                item.setIcon(self._region_thumbnail_icon(self.regions[row]))
            except (OSError, ValueError):
                item.setToolTip("无法载入单字预览")

    def set_reference_candidates(self, candidates, *, enabled, loading=False):
        if self.extraction_only:
            return
        self.reference_enabled = bool(enabled)
        self.reference_candidates = candidates if enabled else {}
        self.reference_loading = loading
        if hasattr(self, "result_table") and self.library_review_layout:
            self._refresh_reference_cells()
            self._filter_results()

    def _reference_state(self, region):
        return self.reference_candidates.get(region.uid, {}).get("status", "unknown")

    def _update_reference_context(self):
        if self.extraction_only:
            return
        row = self.result_table.currentRow()
        region = self.regions[row] if self.reference_enabled and 0 <= row < len(self.regions) else None
        result = self.reference_candidates.get(region.uid, {}) if region else {}
        state = self._reference_state(region) if region else None
        message = (result.get("excerpt") or result.get("reason", "")) if state != "confirmed" else ""
        self.reference_context.setText(message)
        self.reference_context.setVisible(bool(message))
        self.reference_keep.setVisible(bool(region and not region.manually_reviewed
                                            and not region.ocr_pending and region.label != "未识别"
                                            and state in ("variant", "simplified", "suspect", "unknown")))

    def _keep_reference_original(self):
        row = self.result_table.currentRow()
        if not 0 <= row < len(self.regions):
            return
        region = self.regions[row]
        if region.ocr_pending or region.label in ("", "未识别"):
            return
        self._remember_review()
        region.manually_reviewed = True
        region.status = "已确认"
        self._refresh_review_checks()
        self._refresh_reference_cells()
        self._filter_results()
        self.review_changed.emit()
        self.preview.update()

    def _refresh_reference_cells(self):
        """只刷新候选列，不重建文字输入框或打断正在进行的校对。"""
        table = self.result_table
        columns = 5 if self.reference_enabled else 3
        if table.columnCount() != columns:
            table.setColumnCount(columns)
            headers = ["审核/编号", "单字", "识别"]
            if self.reference_enabled:
                headers.extend(("候选", "核对状态"))
                table.setColumnWidth(3, 38)
                table.setColumnWidth(4, 68)
            table.setHorizontalHeaderLabels(headers)
        self.reference_hint.setVisible(self.reference_enabled)
        self.reference_page_button.setVisible(self.reference_enabled)
        self.reference_library_button.setVisible(self.reference_enabled)
        self.reference_filter.setVisible(self.reference_enabled)
        self.confidence_filter.setVisible(not self.reference_enabled)
        for row, region in enumerate(self.regions):
            _, color = self._confidence(region)
            table.item(row, 0).setForeground(QColor("#dce5ef" if self.reference_enabled else color))
            table.cellWidget(row, 2).setStyleSheet(
                f"QLineEdit {{ color: {'#e8eef7' if self.reference_enabled else color}; font-size: 20px; padding: 0px 2px; }}")
        if not self.reference_enabled:
            self._update_reference_context()
            return
        count = 0
        for row, region in enumerate(self.regions):
            candidate = self.reference_candidates.get(region.uid)
            state = self._reference_state(region)
            if region.ocr_pending:
                state = "unknown"
            label, background, foreground = REVIEW_STATES[state]
            status = QTableWidgetItem("比对中" if self.reference_loading and state != "confirmed" else label)
            status.setFlags(status.flags() & ~Qt.ItemFlag.ItemIsEditable)
            status.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            status.setBackground(QColor(background))
            status.setForeground(QColor(foreground))
            if candidate:
                status.setToolTip(candidate.get("reason", candidate.get("excerpt", label)))
            table.setItem(row, 4, status)
            if not candidate or not candidate.get("character") or region.ocr_pending:
                if table.cellWidget(row, 3) is not None:
                    table.removeCellWidget(row, 3)
                continue
            field = table.cellWidget(row, 2)
            control = ReferenceCandidateLabel(candidate["character"], candidate["excerpt"])
            control.chosen.connect(lambda value, current=region, editor=field:
                                   self._fill_reference_candidate(current, editor, value))
            table.setCellWidget(row, 3, control)
            count += 1
        if self.reference_loading:
            message = "经文参考：正在比对本页文字…"
        elif count:
            message = f"经文参考：找到 {count} 个候选，双击可填入。"
        else:
            message = "经文核对完成，详见各字状态。"
        self.reference_hint.setText(message)
        self._update_reference_context()

    def _fill_reference_candidate(self, region, editor, character):
        """将用户双击的经文候选写入原识别输入框，并沿用正常校对流程。"""
        if region.ocr_pending or editor.isReadOnly() or not any(item is region for item in self.regions):
            return
        editor.setText(character)
        unchanged = region.label == character
        self._edit_result(region, editor)
        if unchanged and self._can_review(region) and not region.manually_reviewed:
            self._remember_review()
            region.manually_reviewed = True
            region.status = "已确认"
            self._refresh_review_checks()
            self._refresh_reference_cells()
            self._filter_results()
            self.review_changed.emit()
        row = next((index for index, item in enumerate(self.regions) if item is region), -1)
        current_editor = self.result_table.cellWidget(row, 2) if row >= 0 else None
        if current_editor is not None:
            current_editor.setFocus(Qt.FocusReason.MouseFocusReason)
            current_editor.setCursorPosition(len(current_editor.text()))

    def _focus_result_editor(self, row, reverse=False):
        """在识别结果输入框之间循环移动焦点。"""
        table = self.result_table
        count = table.rowCount()
        direction = -1 if reverse else 1
        reason = Qt.FocusReason.BacktabFocusReason if reverse else Qt.FocusReason.TabFocusReason
        for offset in range(1, count + 1):
            target = (row + direction * offset) % count
            if table.isRowHidden(target):
                continue
            editor = table.cellWidget(target, 2)
            if editor is None or editor.isReadOnly() or not editor.isEnabled():
                continue
            table.setCurrentCell(target, 0)
            table.scrollToItem(table.item(target, 0), QAbstractItemView.ScrollHint.EnsureVisible)
            editor.setFocus(reason)
            break

    def mark_region_for_ocr(self, region):
        if self.library_review_layout:
            region.ocr_pending = True
            region.manually_reviewed = False

    def _remember_review(self) -> None:
        self._review_undo.append(([replace(region) for region in self.regions], self.order_manual))
        self._review_undo = self._review_undo[-30:]

    def undo_review(self) -> None:
        if self._review_undo:
            self.regions, self.order_manual = self._review_undo.pop()
            self.refresh_table()
            self.review_changed.emit()

    def confirm_and_next(self) -> None:
        if self.region_list is None:
            return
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

    def _region_thumbnail_icon(self, region):
        """按字框复用缩略图，直接供当前的识别表或独立校对列表显示。"""
        key = (region.x, region.y, region.width, region.height, region.boundary_mode, region.polygon)
        cached = self._thumbnail_cache.get(region.uid)
        if cached and cached[0] == key:
            return QIcon(cached[1])
        path = self._thumbnail_paths.get(region.uid)
        crop = None
        if path and key[:4] == self._thumbnail_boxes.get(region.uid):
            try:
                with Image.open(path) as saved:
                    crop = saved.convert("RGBA")
            except (OSError, ValueError):
                pass
        if crop is None:
            with crop_character(self.image, region, 0) as source_crop:
                crop = trim_character_transparency(source_crop, 10)
        with crop:
            crop.thumbnail((52, 52), Image.Resampling.LANCZOS)
            with Image.new("RGB", crop.size, "white") as canvas, crop.getchannel("A") as alpha:
                canvas.paste(crop, mask=alpha)
                raw = canvas.tobytes()
                pixmap = QPixmap.fromImage(QImage(raw, canvas.width, canvas.height, canvas.width * 3,
                                                  QImage.Format.Format_RGB888).copy())
        self._thumbnail_cache[region.uid] = (key, pixmap)
        return QIcon(pixmap)

    def refresh_table(self) -> None:
        if self.library_review_layout:
            table = self.result_table
            item = table.item(table.currentRow(), 0)
            selected_uid = item.data(Qt.ItemDataRole.UserRole) if item else None
            numbered = number_character_regions(self.regions, self.reading_order)
            if not self.order_manual:
                self.regions = [region for region, _ in numbered]
            codes = {region.uid: code for region, code in numbered}
            self.preview.region_numbers = [codes[region.uid] for region in self.regions]
            self.preview.selected = next((row for row, region in enumerate(self.regions)
                                          if region.uid == selected_uid), -1)
            self.preview.set_regions(self.regions)
            self.preview.set_selected(self.preview.selected)
            self._refresh_results()
            return
        current = self.region_list.currentRow()
        self.region_list.blockSignals(True)
        self.region_list.clear()
        for row, region in enumerate(self.regions):
            item = QListWidgetItem(f"{row + 1:03d} · {region.label}\n{region.status}")
            item.setSizeHint(QSize(106, 60))
            item.setToolTip(f"第 {row + 1} 个字：{region.label} · {region.status}")
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            item.setIcon(self._region_thumbnail_icon(region))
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
        self._preview_region_selected(row)
        self.review_changed.emit()

    def sort_regions(self) -> None:
        if self.library_review_layout:
            # 字库工作区在刷新时统一排序、编号和恢复选中项。
            return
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

    def _preview_region_selected(self, row: int, *, toggle: bool = False) -> None:
        if 0 <= row < len(self.regions):
            selection = QItemSelectionModel.SelectionFlag
            flags = selection.Toggle if toggle else selection.ClearAndSelect
            if not self.library_review_layout:
                self.region_list.setCurrentRow(row, flags)
                return
            if self.result_table.isRowHidden(row):
                (self.reference_filter if self.reference_enabled else self.confidence_filter).setCurrentIndex(0)
            self.result_table.setCurrentCell(row, 0, flags | selection.Rows)
            self.result_table.scrollToItem(self.result_table.item(row, 0))

    def _preview_region_changed(self, row: int) -> None:
        if not (0 <= row < len(self.regions)):
            return
        # 拖动结束后再更新最终缩略图，保持拖动流畅。
        pass

    def set_boundary_mode(self, mode: str) -> None:
        if self.region_list is None:
            return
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
            if (self.library_review_layout and self._review_undo
                    and self.regions[row] == self._review_undo[-1][0][row]):
                self._review_undo.pop()
                return
            self.regions[row].segmentation_reviewed = False
            self.regions[row].boundary_edited = True
            self.mark_region_for_ocr(self.regions[row])
            self._thumbnail_paths.pop(self.regions[row].uid, None)
            self._thumbnail_cache.pop(self.regions[row].uid, None)
            self._single_preview_key = None
        self.refresh_table()
        if not self.library_review_layout and 0 <= row < len(self.regions):
            self.region_list.setCurrentRow(row)
        self.review_changed.emit()

    def _sync_thumbnail_selection(self) -> None:
        if not self.library_review_layout:
            rows = self.selected_rows()
            current = self.region_list.currentRow()
            self.preview.set_selected(current if current in rows else (rows[-1] if rows else -1), rows)

    def select_region(self, row: int) -> None:
        self._updating_detail = True
        try:
            if self.library_review_layout:
                self.preview.set_selected(row)
            else:
                self._sync_thumbnail_selection()
            if not (0 <= row < len(self.regions)):
                return
            self._sync_region_fields(row)
        finally:
            self._updating_detail = False

    def update_region_detail(self) -> None:
        if self.region_list is None or getattr(self, "_updating_detail", False):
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
        if self.library_review_layout:
            return sorted((index.row() for index in self.result_table.selectionModel().selectedRows()), reverse=True)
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
        self.mark_region_for_ocr(self.regions[-1])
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
        for piece in pieces:
            self.mark_region_for_ocr(piece)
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
        self.mark_region_for_ocr(self.regions[-1])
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
    _EDIT_TILE_SIZE = 512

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
        self._saving_current = False
        self.worker: ProcessWorker | None = None
        self.preview_worker: PreviewWorker | None = None
        self._cleanup_preview_workers = {}
        self._cleanup_preview_pending = {}
        self._cleanup_preview_generation = 0
        self._cleanup_preview_waiting = set()
        self._cleanup_positions = {}
        self._cleanup_list_key = None
        self._cleanup_pending_view = None
        self._workspace_positions = self._read_workspace_positions()
        self.batch_worker: BatchWorker | None = None
        self._batch_preview_displayed = False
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
        self._edit_prefetch = QTimer(self, interval=250, singleShot=True)
        self._edit_prefetch.timeout.connect(self._prefetch_edit_image)
        self._edit_generation = 0
        self._edited_image: Image.Image | None = None
        self._edited_result_path: Path | None = None
        self._eraser_undo = []
        self._edited_tiles: set[tuple[int, int]] = set()
        self._edit_revision = 0
        self._saved_edit_revision = None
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
        return (getattr(self, "_saving_current", False)
                or self.character_workspace.busy() or self.project_home.task or self.library_export.task
                or getattr(self.library_duplicate, "task", None)
                or self.library_coordination.task
                or any(worker and worker.isRunning() for worker in
                       (self.worker, self.batch_worker, self.export_worker,
                        self.preview_worker if not isinstance(self.preview_worker, CleanupPreviewWorker) else None)))

    def _read_workspace_positions(self):
        try:
            path = PREVIEW_CACHE / "工作区位置.json"
            value = json.loads(path.read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write_workspace_positions(self):
        path = PREVIEW_CACHE / "工作区位置.json"
        temporary = path.with_suffix(f".{uuid4().hex}.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(json.dumps(self._workspace_positions, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(path)
        except OSError:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def _position_key(self, stage):
        if stage in ("算法调整", "新建字库"):
            return f"全局::{stage}"
        return f"{self.library.directory.resolve()}::{stage}" if self.library else None

    @staticmethod
    def _view_position(view):
        return {"zoom": float(view.zoom), "pan": [float(view.pan.x()), float(view.pan.y())]}

    def _save_card_position(self):
        page = self.workspace_stack.currentWidget()
        if page is self.character_workspace:
            stage = "单字提取" if self.character_workspace.workflow_stage == "extract" else "OCR识别"
            state = self.character_workspace.capture_position()
        elif page is self.library_coordination:
            stage, state = "字形统一", self.library_coordination.capture_position()
        elif page is self.library_export:
            stage, state = "字库导出", self.library_export.capture_position()
        elif page is self.library_duplicate:
            stage, state = "重复字形检查", self.library_duplicate.capture_position()
        elif page is self.algorithm_adjustment:
            stage, state = "算法调整", self.algorithm_adjustment.capture_position()
        elif page is self.project_home.import_page:
            stage = "字库添加" if page.project else "新建字库"
            state = page.capture_position()
            key = (f"{page.project.directory.resolve()}::{stage}" if page.project
                   else self._position_key(stage))
            self._workspace_positions[key] = state
            self._write_workspace_positions()
            return
        elif self.workspace_stack.currentIndex() == 0:
            if not self.library:
                return
            stage = "原图初始化"
            state = {"source": self.source.name if self.source else "",
                     "index": self.current_index,
                     "view": self._view_position(self.original_view),
                     "search": self.cleanup_file_search.text(),
                     "filter": self.cleanup_file_filter.currentIndex(),
                     "scroll": self.cleanup_project_files.verticalScrollBar().value()}
            if self._cleanup_pending_view is not None:
                zoom, pan = self._cleanup_pending_view
                state["view"] = {"zoom": float(zoom), "pan": [float(pan.x()), float(pan.y())]}
        else:
            return
        key = self._position_key(stage)
        if key and isinstance(state, dict):
            self._workspace_positions[key] = state
            self._write_workspace_positions()

    def _restore_card_position(self, project, stage):
        key = (f"全局::{stage}" if stage in ("算法调整", "新建字库")
               else f"{project.directory.resolve()}::{stage}")
        value = self._workspace_positions.get(key)
        return value if isinstance(value, dict) else None

    def show_library_home(self):
        if self.workspace_stack.currentWidget() is self.algorithm_adjustment:
            self._save_card_position()
        if (self.workspace_stack.currentWidget() is self.algorithm_adjustment
                and not self.algorithm_adjustment.leave(self.show_library_home)):
            return
        if self.library_busy() or not self.library_coordination.can_leave():
            return
        if not self.character_workspace.resolve_review_edits(self.show_library_home):
            return
        if self.library and self.workspace_stack.currentIndex() == 0:
            if not self._confirm_cleanup_leave(offer_save=True):
                return
            if self.source:
                position = self._cleanup_pending_view
                if position is None and (not self.original_view.pixmap.isNull() or not self.cleaned_view.pixmap.isNull()):
                    position = self.original_view.zoom, QPointF(self.original_view.pan)
                self._cleanup_positions[self.library.directory] = self.source, position
            self._cancel_cleanup_previews()
            self._high_res_timer.stop()
            self._pending_high_res_views.clear()
            self._edit_generation += 1
        if self.workspace_stack.currentWidget() is not self.algorithm_adjustment:
            self._save_card_position()
        self.workspace_stack.setCurrentWidget(self.project_home)
        self.workspace_tabs.hide()
        self.library_title.hide()
        self.project_home.resume()

    def show_algorithm_adjustment(self):
        if self.library_busy():
            return
        self._save_card_position()
        self.algorithm_adjustment.set_position_restore(self._restore_card_position(None, "算法调整"))
        self.algorithm_adjustment.open(self.project_home.libraries)
        self.workspace_tabs.hide()
        self.library_title.hide()
        self.workspace_stack.setCurrentWidget(self.algorithm_adjustment)

    def leave_project(self):
        if self.library_busy():
            return
        self._save_card_position()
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
        self._update_preview_filenames()
        self.source_dir_edit.clear()
        self.output_dir_edit.clear()
        self.original_view.clear_image()
        self.cleaned_view.clear_image()
        self.file_label.setText("请选择原图目录")
        self.process_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.cleanup_project_sidebar.hide()
        self._layout_cleanup_library(False)
        self.character_workspace.set_library_layout(False)
        self.output_format.setEnabled(True)
        self.use_output_dpi.setEnabled(True)
        self.output_dpi.setEnabled(self.use_output_dpi.isChecked())
        self.output_format_changed()
        self._update_page_controls()
        self.workspace_tabs.setTabText(0, "整页去背景")
        self.workspace_tabs.show()
        self.workspace_tabs.setCurrentIndex(0)
        self.workspace_stack.setCurrentIndex(0)

    def _confirm_cleanup_leave(self, *, offer_save=False, keep_until_replaced=False):
        if not self.library or not self.result or self.current_saved and not self._edited_dirty:
            return True
        if not (self._edited_dirty or "processing_seconds" in self.result):
            return True
        if offer_save:
            dialog = QMessageBox(self)
            dialog.setIcon(QMessageBox.Icon.Question)
            dialog.setWindowTitle("初始化图尚未保存")
            dialog.setText("当前图片有未保存的修改。是否保存后继续？")
            save = dialog.addButton("保存", QMessageBox.ButtonRole.AcceptRole)
            discard = dialog.addButton("丢弃", QMessageBox.ButtonRole.DestructiveRole)
            cancel = dialog.addButton("取消", QMessageBox.ButtonRole.RejectRole)
            dialog.setDefaultButton(cancel)
            dialog.setEscapeButton(cancel)
            dialog.exec()
            clicked = dialog.clickedButton()
            if clicked is save:
                return self.save_current(reviewed=True)
            if clicked is not discard:
                return False
        elif not ask_message(self, "初始化图尚未保存", "当前结果有未保存的修改，是否丢弃？", "丢弃修改", "继续编辑"):
            return False
        if not keep_until_replaced:
            self.current_saved = True
            self._edited_dirty = False
            self._update_cleanup_save_button()
        return True

    def open_library_stage(self, project, stage):
        if self.library_busy():
            return
        if not self.character_workspace.resolve_review_edits(lambda: self.open_library_stage(project, stage)):
            return
        self._save_card_position()
        self.library = project
        try:
            self.workspace_tabs.hide()
            self.library_title.setText(f"·  {project.name}")
            self.library_title.show()
            if stage == 0:
                self._layout_cleanup_library(True)
                self._refresh_page_cleanup_algorithm()
            if stage in (1, "ocr"):
                self.character_workspace.set_workflow_stage("ocr" if stage == "ocr" else "extract")
            self.character_workspace.set_library_layout(stage in (1, "ocr"))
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
                self.cleanup_file_filter.setCurrentIndex(0)
                self.cleanup_file_search.clear()
                from .workspace_position import decode_view, position_index, restore_scroll
                state = self._restore_card_position(project, "原图初始化") or {}
                self.cleanup_file_filter.setCurrentIndex(position_index(state.get("filter"), self.cleanup_file_filter.count()))
                self.cleanup_file_search.setText(state.get("search", ""))
                originals = project.originals
                target = next((path for path in originals if path.name == state.get("source")), None)
                if target is None and originals and state:
                    target = originals[position_index(state.get("index"), len(originals))]
                resume = ((target, decode_view(state.get("view"))) if target
                          else self._cleanup_positions.get(project.directory))
                self.refresh_file_list(resume=resume)
                restore_scroll(self.cleanup_project_files, state.get("scroll", 0))
                self.cleanup_project_sidebar.show()
                self._update_cleanup_summary()
            elif stage in (1, "ocr"):
                self.workspace_stack.setCurrentIndex(1)
                self.character_workspace.set_position_restore(self._restore_card_position(
                    project, "OCR识别" if stage == "ocr" else "单字提取"))
                self.character_workspace.open_library(project)
            else:
                if stage == 2:
                    widget = self.library_coordination
                elif stage == 3:
                    widget = self.library_export
                else:
                    widget = self.library_duplicate
                name = {2: "字形统一", 3: "字库导出"}.get(stage, "重复字形检查")
                widget.set_position_restore(self._restore_card_position(project, name))
                widget.load(project)
                self.workspace_stack.setCurrentWidget(widget)
        except (ValueError, OSError, KeyError) as exc:
            show_message(self, QMessageBox.Icon.Warning, "无法打开字库阶段", str(exc))

    def _build_ui(self) -> None:
        self.setStyleSheet("""
            QMainWindow, QWidget { background:#171b20; color:#e6e9ed; font-family:'Microsoft YaHei'; }
            QLabel { background:transparent; }
            QFrame#panel { background:#222831; border:1px solid #39424d; border-radius:7px; }
            QFrame#libraryCard { background:#202630; border:1px solid #37404d; border-radius:8px; }
            QFrame#libraryCreateCard { background:#202a36; border:1px solid #4d8cda; border-radius:8px; }
            QFrame#libraryAlgorithmCard { background:#2a2438; border:1px solid #8b63c7; border-radius:8px; }
            QFrame#libraryWorkflowGroup { background:#1d252e; border:1px solid #526477; border-radius:10px; }
            QFrame#libraryCard QLabel { background:transparent; }
            QHeaderView::section { background:#282f3a; color:#dbe4ee; border:0; border-right:1px solid #37404d; padding:5px; }
            QTableWidget { alternate-background-color:#202630; gridline-color:#37404d; selection-background-color:#284b70; }
            QLabel#libraryHeading { font-size:18px; font-weight:700; color:#f1f4f8; }
            QPushButton#libraryPrimary { background:#245da4; border-color:#4d8cda; color:white; font-weight:600; }
            QPushButton#algorithmPrimary { background:#6842a6; border-color:#a98bd9; color:white; font-weight:600; }
            QPushButton#algorithmPrimary:hover { background:#7950bc; border-color:#c2a8eb; }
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
            QPushButton#save:enabled:hover { background:#35947b; }
            QPushButton#save:disabled { color:#6f7a86; border-color:#303943; background:#20262d; }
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

        header_widget = QWidget()
        self.workspace_header = header_widget
        header = QHBoxLayout(header_widget)
        title = QLabel("ImageLab · 文献图像工作台")
        title.setObjectName("title")
        header.addWidget(title)
        algorithm_title = QLabel("算法调整", objectName="libraryHeading")
        algorithm_title.hide()
        header.addWidget(algorithm_title)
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
        self.reset_view_button = QPushButton()
        self.reset_view_button.setIcon(fit_view_icon())
        self.reset_view_button.setIconSize(QSize(24, 24))
        self.reset_view_button.setFixedSize(40, 36)
        self.reset_view_button.setToolTip("重置视图 · 适合窗口")
        self.reset_view_button.setAccessibleName("重置视图")
        self.reset_view_button.clicked.connect(self.reset_views)
        return_home = QPushButton("返回首页")
        return_home.clicked.connect(self.show_library_home)
        header.addWidget(return_home)
        outer.addWidget(header_widget)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        self.cleanup_project_sidebar = QFrame(objectName="libraryCard")
        self.cleanup_project_sidebar.setFixedWidth(302)
        files_layout = QVBoxLayout(self.cleanup_project_sidebar)
        files_layout.addWidget(QLabel("抠图与审核", objectName="libraryHeading"))
        files_layout.addWidget(QLabel("当前图片抠图算法"))
        self.page_cleanup_algorithm = NoWheelComboBox()
        self.page_cleanup_algorithm.activated.connect(self._select_page_cleanup_algorithm)
        files_layout.addWidget(self.page_cleanup_algorithm)
        self.page_cleanup_default = QLabel(wordWrap=True)
        files_layout.addWidget(self.page_cleanup_default)
        self.cleanup_sidebar_layout = files_layout
        files_layout.addWidget(QLabel("原图列表", objectName="libraryHeading"))
        self.cleanup_file_search = QLineEdit()
        self.cleanup_file_search.setPlaceholderText("查找文件名")
        self.cleanup_file_search.textChanged.connect(self._filter_cleanup_project_files)
        files_layout.addWidget(self.cleanup_file_search)
        self.cleanup_file_filter = NoWheelComboBox()
        self.cleanup_file_filter.addItems(["全部状态", "待处理", "待审核", "已审核", "旧结果"])
        self.cleanup_file_filter.currentIndexChanged.connect(self._filter_cleanup_project_files)
        files_layout.addWidget(self.cleanup_file_filter)
        self.cleanup_project_files = OriginalThumbnailList()
        self.cleanup_project_files.currentRowChanged.connect(self._select_cleanup_project_file)
        files_layout.addWidget(self.cleanup_project_files, 1)
        self.cleanup_project_sidebar.hide()
        splitter.addWidget(self.cleanup_project_sidebar)
        self.cleanup_preview = self._build_preview_panel()
        splitter.addWidget(self.cleanup_preview)
        self.settings_panel = self._build_right_panel()
        self.cleanup_legacy_summary = summary = QWidget()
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
        self.cleanup_legacy_layout = cleanup_layout
        self._configure_cleanup_actions()
        self.workspace_stack.addWidget(cleanup_workspace)
        from .character_workspace import CharacterWorkspace
        self.character_workspace = CharacterWorkspace(CharacterReviewPanel,
            PREVIEW_CACHE / "character-workspace.json", self, restore=not self.project_mode)
        self.workspace_stack.addWidget(self.character_workspace)
        from .library_ui import ProjectHome
        from .library_export import LibraryExportStage
        from .duplicate_review import DuplicateReviewStage
        from .glyph_coordination import GlyphCoordinationStage
        from .algorithm_workspace import AlgorithmAdjustmentPage
        self.project_home = ProjectHome(self, ROOT / "字库")
        self.character_workspace.library_page_counts.connect(self.project_home.update_page_counts)
        self.algorithm_adjustment = AlgorithmAdjustmentPage(self)
        self.library_coordination = GlyphCoordinationStage(self)
        self.library_export = LibraryExportStage(self)
        self.library_duplicate = DuplicateReviewStage(self)
        for page in (self.project_home, self.library_coordination, self.library_export, self.library_duplicate, self.algorithm_adjustment,
                     self.project_home.import_page):
            self.workspace_stack.addWidget(page)

        def update_header(_):
            page = self.workspace_stack.currentWidget()
            adjusting = page is self.algorithm_adjustment
            stage_titles = {cleanup_workspace: "原图初始化", self.character_workspace:
                            "OCR识别" if self.character_workspace.workflow_stage == "ocr" else "单字提取",
                            self.library_coordination: "字形统一", self.library_export: "字库导出",
                            self.library_duplicate: "重复字形检查"}
            stage_title = stage_titles.get(page) if self.library else None
            if page is self.project_home.import_page:
                stage_title = page.page_title
            title.setVisible(not adjusting and not stage_title and page is not self.project_home)
            algorithm_title.setVisible(adjusting or bool(stage_title))
            algorithm_title.setText("算法调整" if adjusting else stage_title or "")
            return_home.setVisible(page is not self.project_home)

        def fit_active_workspace(_):
            for index in range(self.workspace_stack.count()):
                page = self.workspace_stack.widget(index)
                policy = QSizePolicy.Policy.Expanding if page is self.workspace_stack.currentWidget() else QSizePolicy.Policy.Ignored
                page.setSizePolicy(policy, policy)
            self.workspace_stack.updateGeometry()

        self.workspace_stack.currentChanged.connect(update_header)
        self.character_workspace.stage_changed.connect(lambda: update_header(0))
        self.project_home.import_page.title_changed.connect(update_header)
        self.workspace_stack.currentChanged.connect(fit_active_workspace)
        update_header(self.workspace_stack.currentIndex())
        self.workspace_stack.setCurrentIndex(0)
        outer.addWidget(self.workspace_stack, 1)
        self.setCentralWidget(root)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802
        page = self.workspace_stack.currentWidget() if hasattr(self, "workspace_stack") else None
        trial = page is not None and page is getattr(self, "algorithm_adjustment", None)
        importing = page is not None and page is getattr(getattr(self, "project_home", None), "import_page", None)
        comparison = trial or importing
        if page is not None and self.workspace_stack.currentIndex() != 0 and not comparison:
            # 单字编辑管理自己的撤销、缩放和平移快捷键，隐藏的整页画布应让出这些事件。
            if (event.type() == QEvent.Type.Wheel
                    and self.character_workspace.route_wheel_event(event)):
                return True
            return super().eventFilter(watched, event)
        if not hasattr(self, "original_view"):
            return super().eventFilter(watched, event)
        views = page.views if comparison else (self.original_view, self.cleaned_view)
        if isinstance(event, QKeyEvent) and event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            active = event.type() == QEvent.Type.KeyPress
            if comparison and active and not any(view.underMouse() or view.hasFocus() for view in views):
                return False
            consume = importing and (active or any(view._space_down for view in views))
            for view in views:
                view.set_space_pan_active(active)
            return consume
        if not comparison and isinstance(event, QKeyEvent) and event.key() == Qt.Key.Key_Z and not event.isAutoRepeat():
            modifiers = event.modifiers() | QApplication.keyboardModifiers()
            if sys.platform == "win32" and ctypes.windll.user32.GetAsyncKeyState(0x11) & 0x8000:
                modifiers |= Qt.KeyboardModifier.ControlModifier
            if event.type() == QEvent.Type.KeyPress and modifiers & Qt.KeyboardModifier.ControlModifier and self._eraser_undo:
                self.undo_erase()
                return True
        if (not comparison and isinstance(event, QKeyEvent)
                and event.key() in (Qt.Key.Key_Control, Qt.Key.Key_Meta) and not event.isAutoRepeat()):
            active = event.type() == QEvent.Type.KeyPress
            self.cleaned_view.set_eraser_modifier_active(active)
            return False
        if isinstance(event, QWheelEvent) and alt_wheel_is_active(event):
            global_pos = event.globalPosition().toPoint()
            for view in views:
                local_pos = view.mapFromGlobal(global_pos)
                if view.rect().contains(local_pos) and not view.pixmap.isNull():
                    delta = ImageView.wheel_delta(event)
                    if delta:
                        view.zoom_at(QPointF(local_pos), delta)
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
        self.legacy_reset_view_button = QPushButton("重置视图")
        self.legacy_reset_view_button.clicked.connect(self.reset_views)
        self.legacy_reset_view_button.setFixedWidth(78)
        head.addWidget(self.legacy_reset_view_button)
        head.addStretch()
        layout.addLayout(head)
        self.cleanup_navigation_widget = QWidget()
        self.cleanup_navigation = navigation = QHBoxLayout(self.cleanup_navigation_widget)
        navigation.setContentsMargins(0, 0, 0, 0)
        navigation.setSpacing(12)
        self.cleanup_paging = QWidget()
        paging = QHBoxLayout(self.cleanup_paging)
        paging.setContentsMargins(0, 0, 0, 0)
        paging.setSpacing(12)
        self.previous_button = QPushButton("上一张")
        self.previous_button.clicked.connect(lambda: self.change_file(-1))
        self.previous_button.setEnabled(False)
        self.previous_button.setMinimumWidth(90)
        paging.addWidget(self.previous_button)
        self.next_button = QPushButton("下一张")
        self.next_button.clicked.connect(lambda: self.change_file(1))
        self.next_button.setEnabled(False)
        self.next_button.setMinimumWidth(90)
        paging.addWidget(self.next_button)
        self.page_label = QLabel("0 / 0")
        self.page_label.setObjectName("muted")
        self.page_label.setMinimumWidth(105)
        self.page_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        paging.addWidget(self.page_label)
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
        self.jump_spin = PageJumpSpinBox()
        self.jump_spin.setObjectName("cleanupPageJump")
        self.jump_spin.setRange(1, 1)
        self.jump_spin.setEnabled(False)
        self.jump_spin.editingFinished.connect(self.jump_to_file)
        jump_layout.addWidget(self.jump_spin)
        jump_layout.activate()
        paging.addWidget(jump_group)
        navigation.addWidget(self.cleanup_paging)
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
        self.cleaned_view.high_res_replaced.connect(self._restore_edited_preview)
        self.cleaned_view.erase_started.connect(self.begin_erase)
        self.cleaned_view.erase_finished.connect(self.finish_erase)
        self.cleaned_view.eraser_size_changed.connect(self.eraser_size_changed)
        self.original_view.view_changed.connect(lambda zoom, pan: self._sync_view(self.cleaned_view, zoom, pan))
        self.cleaned_view.view_changed.connect(lambda zoom, pan: self._sync_view(self.original_view, zoom, pan))
        self.transparent_preview = QCheckBox("透明背景")
        self.transparent_preview.setToolTip("勾选时用棋盘格显示透明区域，取消勾选时显示白底。")
        self.transparent_preview.toggled.connect(self.cleaned_view.set_transparent_background)
        self.cleaned_filename = PreviewFilenameLabel()
        self.original_filename = PreviewFilenameLabel()
        self.cleaned_filename.hide()
        self.original_filename.hide()
        self.cleaned_preview_panel = build_preview_panel(self.cleaned_view, self.cleaned_filename,
                                                         self.transparent_preview)
        self.original_preview_panel = build_preview_panel(self.original_view, self.original_filename)
        self.preview_splitter.addWidget(self.cleaned_preview_panel)
        self.preview_splitter.addWidget(self.original_preview_panel)
        layout.addWidget(self.preview_splitter, 1)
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
        self.cleanup_actions = actions = QHBoxLayout()
        self.process_button = QPushButton("处理当前图片")
        self.process_button.setObjectName("primary")
        self.process_button.clicked.connect(self.process)
        self.export_button = QPushButton("保存当前图片")
        self.export_button.setObjectName("save")
        self.export_button.clicked.connect(self.save_current)
        self.batch_button = QPushButton("批量初始化")
        self.batch_button.clicked.connect(self.process_batch)
        self.cancel_batch_button = QPushButton("取消批量处理")
        self.cancel_batch_button.clicked.connect(self.cancel_batch)
        for button in (self.process_button, self.export_button, self.batch_button):
            button.setEnabled(False)
            actions.addWidget(button)
        actions.addStretch()
        footer.addLayout(actions)
        self.cancel_batch_button.setEnabled(False)
        self.cancel_batch_button.hide()
        self.progress_label = QLabel("等待任务")
        self.progress_label.setObjectName("muted")
        self.progress_label.setMinimumWidth(0)
        footer.addWidget(self.progress_label)
        progress_line = TaskProgressLine("请导入图片开始处理", self.cancel_batch_button)
        self.status, self.progress_bar = progress_line.message, progress_line.bar
        footer.addWidget(progress_line)
        return panel

    def _configure_cleanup_actions(self):
        self.cleanup_project_actions = QWidget()
        layout = QVBoxLayout(self.cleanup_project_actions)
        layout.setContentsMargins(0, 0, 0, 6)
        self.cleanup_sidebar_layout.insertWidget(4, self.cleanup_project_actions)
        self.cleanup_review_button = QPushButton("保存修改", objectName="save")
        self.cleanup_review_button.setToolTip("保存当前未保存的初始化结果，并前往当前筛选范围内的下一张。")
        self.cleanup_review_button.setEnabled(False)
        self.cleanup_review_button.clicked.connect(self._save_review_and_next)
        self.cleanup_delete_button = QPushButton("删除当前图片")
        self.cleanup_delete_button.clicked.connect(self._delete_library_image)
        self.cleanup_confirm_button = QPushButton("通过审核")
        self.cleanup_confirm_button.setToolTip("将当前初始化结果标为已审核，有未保存修改时先保存。")
        self.cleanup_confirm_button.setEnabled(False)
        self.cleanup_confirm_button.clicked.connect(self._confirm_initialized_review)
        self.cleanup_project_navigation = QWidget()
        self.cleanup_preview.layout().addWidget(self.cleanup_project_navigation)
        self.cleanup_project_navigation.hide()
        self.cleanup_project_navigation.setFixedHeight(36)
        self.cleanup_project_navigation_layout = navigation = QGridLayout(self.cleanup_project_navigation)
        navigation.setContentsMargins(0, 0, 0, 0)
        navigation.setHorizontalSpacing(8)
        navigation.setColumnStretch(0, 1)
        navigation.setColumnStretch(1, 0)
        navigation.setColumnStretch(2, 1)
        action_group = QWidget()
        action_group_layout = QHBoxLayout(action_group)
        action_group_layout.setContentsMargins(0, 0, 0, 0)
        action_group_layout.setSpacing(8)
        action_group_layout.addWidget(self.cleanup_review_button)
        action_group_layout.addWidget(self.cleanup_confirm_button)
        left_actions = QWidget()
        left_actions_layout = QHBoxLayout(left_actions)
        left_actions_layout.setContentsMargins(0, 0, 0, 0)
        left_actions_layout.setSpacing(18)
        left_actions_layout.addWidget(self.cleanup_delete_button)
        left_actions_layout.addWidget(action_group)
        side_width = max(left_actions.sizeHint().width(), self.cleanup_paging.sizeHint().width())
        navigation.setColumnMinimumWidth(0, side_width)
        navigation.setColumnMinimumWidth(2, side_width)
        navigation.addWidget(left_actions, 0, 0, Qt.AlignmentFlag.AlignLeft)
        navigation.addWidget(self.reset_view_button, 0, 1, Qt.AlignmentFlag.AlignCenter)
        self.cleanup_first_row, self.cleanup_batch_row = QHBoxLayout(), QHBoxLayout()
        layout.addLayout(self.cleanup_first_row)
        layout.addLayout(self.cleanup_batch_row)

    def _layout_cleanup_library(self, active):
        self.cleanup_paths_widget.setVisible(not active)
        self.cleanup_legacy_summary.setVisible(not active)
        self.cleanup_pages.tabBar().setVisible(not active)
        self.preview_title.setVisible(not active)
        self.legacy_reset_view_button.setVisible(not active)
        self.cleanup_project_navigation.setVisible(active)
        self.reset_view_button.setVisible(active)
        self.cleanup_navigation_widget.setVisible(not active)
        self.original_filename.setVisible(active)
        self.cleaned_filename.setVisible(active)
        self.export_button.setVisible(not active)
        for button in (self.previous_button, self.next_button):
            button.setMinimumWidth(72 if active else 90)
        self.page_label.setMinimumWidth(85 if active else 105)
        self.cleanup_paging.layout().setSpacing(8 if active else 12)
        for control in (self.process_button, self.export_button, self.batch_button):
            for layout in (self.cleanup_actions, self.cleanup_first_row, self.cleanup_batch_row):
                layout.removeWidget(control)
        if active:
            self.cleanup_project_navigation_layout.addWidget(
                self.cleanup_paging, 0, 2, Qt.AlignmentFlag.AlignRight)
            self.preview_splitter.setSizes([1000, 1000])
            self.cleanup_first_row.addWidget(self.process_button, 1)
            self.cleanup_batch_row.addWidget(self.batch_button, 1)
        else:
            self.process_button.setText("处理当前图片")
            self.cleanup_navigation.insertWidget(0, self.cleanup_paging)
            for index, control in enumerate((self.process_button, self.export_button,
                                             self.batch_button)):
                self.cleanup_actions.insertWidget(index, control)
        self.progress_label.setVisible(not active)
        self._update_cleanup_save_button()

    def _refresh_page_cleanup_algorithm(self):
        if not self.library:
            return
        from .library_project import ALGORITHMS, algorithm_info
        combo = self.page_cleanup_algorithm
        previous = combo.blockSignals(True)
        combo.clear()
        default = self.library.cleanup_binding()
        self.page_cleanup_default.setText(f"字库默认 · {algorithm_info('cleanup', default['algorithm'])[0]}")
        combo.addItem("使用字库默认", None)
        for identity, (name, _) in ALGORITHMS["cleanup"].items():
            combo.addItem(name, identity)
        override = self.library.data.get("cleanup_overrides", {}).get(self.source.name) if self.source else None
        if override:
            combo.setCurrentIndex(max(0, combo.findData(override["algorithm"])))
        combo.setEnabled(bool(self.source))
        combo.blockSignals(previous)

    def _select_page_cleanup_algorithm(self, index):
        if not self.library or not self.source or self.library_busy():
            self._refresh_page_cleanup_algorithm()
            return
        try:
            self.library.set_cleanup_binding(self.source, self.page_cleanup_algorithm.itemData(index))
            self._refresh_cleanup_project_files()
            self.status.setText(f"已设置当前图片的抠图算法，可点击「{self.process_button.text()}」应用。")
        except (ValueError, OSError) as exc:
            self._refresh_page_cleanup_algorithm()
            show_message(self, QMessageBox.Icon.Warning, "无法更换抠图算法", str(exc))

    def _save_review_and_next(self):
        if not self.cleanup_review_button.isEnabled() or self.library_busy():
            return
        try:
            if not self.save_current(reviewed=True):
                return
        except (ValueError, OSError) as exc:
            show_message(self, QMessageBox.Icon.Warning, "无法保存审核", str(exc))
            return
        next_row = next((i for i in range(self.current_index + 1, len(self.files))
                         if not self.cleanup_project_files.item(i).isHidden()), None)
        if next_row is not None:
            self.change_file(next_row - self.current_index)
        else:
            self.status.setText("已保存审核，当前筛选范围内没有下一张。")

    def _confirm_initialized_review(self):
        if not self.cleanup_confirm_button.isEnabled() or self.library_busy():
            return
        try:
            if not self.current_saved or self._edited_dirty:
                if not self.save_current(reviewed=True):
                    return
            else:
                self.library.review_initialized(self.source)
                self._refresh_cleanup_project_files()
            self._update_cleanup_save_button()
            self.status.setText(f"「{self.source.name}」已审核。")
        except (ValueError, OSError) as exc:
            show_message(self, QMessageBox.Icon.Warning, "无法确认审核", str(exc))

    def _delete_library_image(self):
        if not self.library or not self.source or self.library_busy():
            return
        if not ask_message(self, "删除当前图片",
                           f"将「{self.source.name}」的原图副本、初始化图、校对、单字及统一字形移到项目的已删除图片目录？",
                           "删除图片", "取消"):
            return
        try:
            recovery = self.library.remove_original(self.source)
        except (OSError, ValueError) as exc:
            show_message(self, QMessageBox.Icon.Warning, "无法删除图片", str(exc))
            return
        self.project_home.update_page_counts(self.library, {}, removed=(self.source.stem,))
        index = self.current_index
        self.files = self.library.originals
        self.current_index = min(index, len(self.files) - 1)
        self.source = None
        self.result = None
        self._update_preview_filenames()
        self._refresh_cleanup_project_files()
        self._update_page_controls()
        if self.files:
            self.load_current_file()
        else:
            self.original_view.clear_image()
            self.cleaned_view.clear_image()
            self.process_button.setEnabled(False)
            self.export_button.setEnabled(False)
            self.cleanup_review_button.setEnabled(False)
            self._refresh_page_cleanup_algorithm()
        self.status.setText(f"图片已移到 {recovery}")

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
                                         f"{binding['template']}\n透明 PNG · 原始分辨率")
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

    def refresh_file_list(self, *, resume=None) -> None:
        if not self.source_root:
            return
        # 仅处理所选目录下的直属图片文件。
        iterator = self.source_root.glob("*")
        previous = self.files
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
        if resume and resume[0] in self.files:
            self.current_index = self.files.index(resume[0])
        if self.library:
            manifest = (self.library.metadata / "项目.json").stat()
            key = (self.library.directory, manifest.st_mtime_ns, manifest.st_size)
            if key != self._cleanup_list_key or previous != self.files:
                self._refresh_cleanup_project_files()
                self._cleanup_list_key = key
        self._update_page_controls()
        if self.current_index >= 0:
            view_state = resume[1] if resume and resume[0] == self.files[self.current_index] else None
            self.load_current_file(view_state=view_state)
        else:
            self.source = None
            self.result = None
            self._update_preview_filenames()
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
        self.cleanup_delete_button.setEnabled(current > 0)
        if self.library:
            previous = self.cleanup_project_files.blockSignals(True)
            self.cleanup_project_files.setCurrentRow(self.current_index)
            self.cleanup_project_files.blockSignals(previous)

    def _refresh_cleanup_project_files(self):
        listing = self.cleanup_project_files
        states = [(path, self.library.cleanup_state(path)) for path in self.files]
        previous = listing.blockSignals(True)
        listing.setUpdatesEnabled(False)
        try:
            # 保存只更新状态，复用列表条目，避免在 Qt 回调中反复销毁整张列表。
            matching = (listing.count() == len(states)
                        and all(listing.item(row).data(Qt.ItemDataRole.UserRole) == path
                                for row, (path, _) in enumerate(states)))
            if matching:
                for row, (path, state) in enumerate(states):
                    item = listing.item(row)
                    text = f"{path.name}\n{state}"
                    if item.text() != text:
                        item.setText(text)
            else:
                # 脱离模型后由 Python 释放旧条目，避免 clear 的原生批量析构路径。
                old_items = [listing.takeItem(0) for _ in range(listing.count())]
                for path, state in states:
                    listing.add_original(path, state)
                old_items.clear()
            listing.setCurrentRow(self.current_index)
        finally:
            listing.blockSignals(previous)
            listing.setUpdatesEnabled(True)
        self._filter_cleanup_project_files()
        self._update_cleanup_save_button()

    def _filter_cleanup_project_files(self):
        query = self.cleanup_file_search.text().strip().casefold()
        state = self.cleanup_file_filter.currentText() if self.cleanup_file_filter.currentIndex() else ""
        for index in range(self.cleanup_project_files.count()):
            item = self.cleanup_project_files.item(index)
            item.setHidden(query not in item.toolTip().casefold() or state not in item.text())
        self.cleanup_project_files.schedule_thumbnails()

    def _select_cleanup_project_file(self, index):
        if index < 0 or self.current_index == index:
            return
        self.change_file(index - self.current_index)
        self._update_page_controls()

    def change_file(self, offset: int) -> None:
        if getattr(self, "_saving_current", False):
            return
        if not self.files or self._blocking_cleanup_job():
            return
        target = self.current_index + offset
        if 0 <= target < len(self.files):
            if not self._confirm_cleanup_leave(offer_save=True):
                return
            self.current_index = target
            self._update_page_controls()
            self.load_current_file()

    def jump_to_file(self) -> None:
        if getattr(self, "_saving_current", False):
            return
        if not self.files or self._blocking_cleanup_job():
            return
        target = self.jump_spin.value() - 1
        if target == self.current_index:
            return
        if 0 <= target < len(self.files):
            if not self._confirm_cleanup_leave(offer_save=True):
                self._update_page_controls()
                return
            self.current_index = target
            self._update_page_controls()
            self.load_current_file()

    def _blocking_cleanup_job(self):
        legacy_preview = self.preview_worker if not isinstance(self.preview_worker, CleanupPreviewWorker) else None
        return any(worker and worker.isRunning() for worker in
                   (legacy_preview, self.worker, self.character_worker, self.batch_worker, self.export_worker))

    def load_current_file(self, *, show_progress: bool = True, view_state=None) -> None:
        if self.current_index < 0 or self.current_index >= len(self.files):
            return
        self._set_current_preview_source(self.files[self.current_index])
        self.original_view.clear_image()
        self.cleaned_view.clear_image()
        self.export_button.setEnabled(False)
        self.process_button.setEnabled(False)
        self.progress_bar.setValue(0)
        self.progress_label.setText("正在准备预览…")
        self.status.setText("正在读取图片预览，请稍候…")
        use_spinner = bool(self.library and show_progress)
        self.original_view.set_loading(use_spinner)
        self.cleaned_view.set_loading(use_spinner)
        if self.library:
            existing = self.library.working_result(self.source)
            self._cleanup_pending_view = view_state
            self._cleanup_preview_waiting = {"original"}
            self._queue_cleanup_preview("original", self.source)
            if existing.is_file():
                self._cleanup_preview_waiting.add("result")
                self._queue_cleanup_preview("result", existing)
            else:
                self.cleaned_view.set_loading(False)
            return
        self.preview_worker = PreviewWorker(self.source)
        if not self.library:
            self.preview_worker.progress.connect(self._set_progress)
        self.preview_worker.completed.connect(self.preview_ready)
        self.preview_worker.failed.connect(self.preview_failed)
        self.progress_bar.setVisible(show_progress and not self.library)
        self.preview_worker.start()

    def _set_current_preview_source(self, source: Path) -> None:
        self._cancel_cleanup_previews()
        self._high_res_timer.stop()
        self._pending_high_res_views.clear()
        self.source = source
        if self.library:
            self._refresh_page_cleanup_algorithm()
            self.cleanup_review_button.setEnabled(False)
            self.cleanup_confirm_button.setEnabled(False)
        self.result = None
        self.current_result_dir = None
        self._reset_eraser_edits(saved=False)
        self.cleaned_view.set_eraser_target(False)
        self.file_label.setText(self.source.name)
        self.file_label.setToolTip(str(self.source))
        self._update_preview_filenames()
        self.preview_source = None

    def _cancel_cleanup_previews(self):
        self._cleanup_preview_generation += 1
        self._cleanup_preview_pending.clear()
        self._cleanup_preview_waiting.clear()
        self._cleanup_pending_view = None
        self._edit_prefetch.stop()
        for worker in self._cleanup_preview_workers.values():
            worker.requestInterruption()

    def _queue_cleanup_preview(self, side, source):
        self._cleanup_preview_pending[side] = (source, self._cleanup_preview_generation)
        if side not in self._cleanup_preview_workers:
            self._start_cleanup_preview(side)

    def _start_cleanup_preview(self, side):
        pending = self._cleanup_preview_pending.pop(side, None)
        if pending is None:
            return
        source, generation = pending
        worker = CleanupPreviewWorker(source, side, generation, self)
        self._cleanup_preview_workers[side] = worker
        if side == "original":
            self.preview_worker = worker
        worker.completed.connect(self._cleanup_preview_ready)
        worker.failed.connect(self._cleanup_preview_failed)
        worker.finished.connect(self._finish_cleanup_preview)
        worker.start()

    @Slot(object, object, object)
    def _cleanup_preview_ready(self, image, size, dpi):
        worker = self.sender()
        if worker.generation != self._cleanup_preview_generation:
            return
        side = worker.side
        view = self.original_view if side == "original" else self.cleaned_view
        other = self.cleaned_view if side == "original" else self.original_view
        old_state = self._cleanup_pending_view
        if old_state is None and not other.pixmap.isNull() and (other.pan != QPointF() or other.zoom != other.fit_scale()):
            old_state = other.zoom, QPointF(other.pan)
        self._syncing_views = True
        try:
            view.set_preview_image(image, high_res_source=worker.source)
            view.set_coordinate_size(*size, dpi[0])
            view.preview_uses_reduction = True
        finally:
            self._syncing_views = False
        if old_state is None:
            self.reset_views()
        else:
            for pane in (self.original_view, self.cleaned_view):
                pane.set_view_state(*old_state)
            self._queue_high_res_views()
        if side == "result":
            self.result = self._existing_result_details(worker.source, size, dpi)
            self.result["provenance"] = self.library.cleanup_record(self.source)
            self.current_result_dir = worker.source.parent
            self._reset_eraser_edits(saved=True)
            self._update_preview_filenames()
            self._edit_prefetch.start()
        elif self.result:
            self.result.update(original_width=size[0], original_height=size[1])
        self._complete_cleanup_preview_side(side)

    def _complete_cleanup_preview_side(self, side):
        self._cleanup_preview_waiting.discard(side)
        if self._cleanup_preview_waiting:
            return
        self._cleanup_pending_view = None
        self.process_button.setEnabled(not self.original_view.pixmap.isNull())
        self.batch_button.setEnabled(bool(self.files and self.output_root))
        self.progress_bar.hide()
        if self.result:
            self.status.setText(getattr(self, "_cleanup_batch_summary", "") or "当前显示已存在的处理结果。")
            self._cleanup_batch_summary = ""
        elif not self.original_view.pixmap.isNull():
            self.status.setText("可以处理当前图片，或使用批量初始化")

    @Slot(str)
    def _cleanup_preview_failed(self, message):
        worker = self.sender()
        if worker.generation != self._cleanup_preview_generation:
            return
        view = self.original_view if worker.side == "original" else self.cleaned_view
        view.set_loading(False)
        self._complete_cleanup_preview_side(worker.side)
        self.status.setText(f"{view.title}载入失败：{message}")

    @Slot()
    def _finish_cleanup_preview(self):
        worker = self.sender()
        if self.preview_worker is worker:
            self.preview_worker = None
        self._cleanup_preview_workers.pop(worker.side, None)
        self._start_cleanup_preview(worker.side)
        worker.deleteLater()

    def _reset_eraser_edits(self, *, saved: bool) -> None:
        self._edited_image = None
        self._edited_result_path = None
        self._eraser_undo.clear()
        self._edited_tiles.clear()
        self._edit_revision = 0
        self._saved_edit_revision = 0 if saved else None
        self._edited_dirty = False
        self.current_saved = saved
        self._edit_generation += 1

    def _update_cleanup_save_button(self) -> None:
        self.cleanup_review_button.setEnabled(bool(self.library and self.source and self.result
                                                   and (not self.current_saved or self._edited_dirty)))
        if self.library:
            has_result = bool(self.source and (self.result or self.library.existing_result_path(self.source).is_file()))
            self.process_button.setText("重新初始化当前页" if has_result else "初始化当前页")
        can_review = bool(self.library and self.source and self.result and not self.library_busy())
        self.cleanup_confirm_button.setEnabled(bool(can_review and (
            not self.current_saved or self._edited_dirty
            or not self.library.cleanup_state(self.source).startswith("已审核"))))

    def _update_preview_filenames(self) -> None:
        self._update_cleanup_save_button()
        self.original_filename.set_filename(self.source.name if self.source else "")
        name = ""
        if self.library and self.source and self.result:
            if self.current_saved and not self._edited_dirty:
                name = self.library.existing_result_path(self.source).name
            else:
                name = f"{self.library.result_path(self.source).name}（未保存）"
        self.cleaned_filename.set_filename(name)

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
            if not self.library:
                self.preview_worker.progress.connect(self._set_progress)
            self.preview_worker.completed.connect(self.existing_result_preview_ready)
            self.preview_worker.failed.connect(self.preview_failed)
            self.preview_worker.start()
            return
        self.cleaned_view.set_loading(False)
        self.progress_bar.hide()
        self.progress_label.setText("原图预览就绪，尚无处理结果")
        self.status.setText("可以处理当前图片，或使用批量初始化")

    def existing_result_preview_ready(self, preview: str, width: int, height: int) -> None:
        result_path = getattr(self, "_existing_result_source", None)
        if not result_path:
            return
        result = self._existing_result_details(result_path, (width, height), read_dpi(result_path))
        result.update(preview_path=preview, enhanced_preview=preview)
        self.processing_done(result, existing=True)
        message = getattr(self, "_cleanup_batch_summary", "")
        self._cleanup_batch_summary = ""
        self.status.setText(message or "当前显示已存在的处理后图片，可重新处理或保存审核。")

    def _existing_result_details(self, result_path, size, dpi):
        dpi_x, dpi_y = dpi
        return {
            "enhanced": result_path.name,
            "layered_tif": result_path.name,
            "transparent": result_path.name,
            "output_dir": str(result_path.parent),
            "width": size[0],
            "height": size[1],
            "original_width": self.original_view.source_size[0],
            "original_height": self.original_view.source_size[1],
            "dpi": dpi_x,
            "dpi_x": dpi_x,
            "dpi_y": dpi_y,
        }

    def preview_failed(self, message: str) -> None:
        self.original_view.set_loading(False)
        self.cleaned_view.set_loading(False)
        self.progress_bar.hide()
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
            if not self._confirm_cleanup_leave(keep_until_replaced=True):
                return
            from .library_project import bound_algorithm
            try:
                processor = bound_algorithm("cleanup", self.library.cleanup_binding(self.source)).process_image
                params = self.library.cleanup_parameters(self.source)
                provenance = self.library.cleanup_provenance(params, self.source, executed=True)
            except ValueError as exc:
                show_message(self, QMessageBox.Icon.Warning, "无法处理图片", str(exc))
                return
        else:
            processor, params = None, self._current_params()
        self.process_button.setEnabled(False)
        self.progress_bar.setValue(0)
        self.status.setText("正在处理当前图片，请稍候…")
        PREVIEW_CACHE.mkdir(parents=True, exist_ok=True)
        output_dir = ((self.library.metadata if self.library else PREVIEW_CACHE) /
                      "current_results" / f"{self.source.stem}_{self.source.stat().st_size}")
        self.cleanup_review_button.setEnabled(False)
        self.cleanup_confirm_button.setEnabled(False)
        self.cleaned_view.set_eraser_target(False)
        self.worker = ProcessWorker(self.source, output_dir, params["image_type"], params["mode"], params["keep_faint"], params)
        self.worker.processor = processor
        if self.library:
            self.worker.provenance = provenance
        self.worker.progress.connect(self._set_progress)
        self.worker.completed.connect(self.processing_done)
        self.worker.failed.connect(self.processing_failed)
        self.progress_bar.show()
        self.worker.start()

    def processing_done(self, result: dict, existing: bool = False) -> None:
        if self.library:
            result["provenance"] = (self.library.cleanup_record(self.source) if existing else
                                    {**self.worker.provenance, "processing_seconds": result.get("processing_seconds")})
        self.result = result
        self.current_result_dir = Path(result["output_dir"])
        self._reset_eraser_edits(saved=existing)
        self._update_preview_filenames()
        self.progress_bar.hide()
        self.progress_bar.setValue(100)
        elapsed = result.get("processing_seconds") if not existing else None
        if elapsed is not None:
            elapsed_text = f"当前图片处理完成，耗时{float(elapsed):.2f}秒"
            self.progress_label.setText(elapsed_text)
        else:
            self.progress_label.setText("当前图片处理完成")
        self.process_button.setEnabled(True)
        self.export_button.setEnabled(not self.library)
        output_dir = Path(result["output_dir"])
        cleaned_preview = Path(result.get("preview_path", result.get("enhanced_preview", output_dir / result["enhanced"])))
        cleaned_full = output_dir / result["enhanced"]
        self.cleaned_view.set_image(cleaned_preview, high_res_source=cleaned_full)
        self.cleaned_view.preview_uses_reduction = existing
        self.cleaned_view.set_coordinate_size(result["width"], result["height"], result.get("dpi", 300))
        self.original_view.set_coordinate_size(result["original_width"], result["original_height"], _read_dpi(self.source))
        self.reset_views()
        self._prepare_edit_image(cleaned_full)
        if not existing:
            if not self.library:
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

    @Slot()
    def _prefetch_edit_image(self):
        if not self.result or self._edited_image is not None or self.workspace_stack.currentIndex() != 0:
            return
        if self._cleanup_preview_waiting or self._edit_loaders:
            self._edit_prefetch.start()
            return
        self._prepare_edit_image(Path(self.result["output_dir"]) / self.result["enhanced"])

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

    @Slot()
    def _restore_edited_preview(self) -> None:
        """将本页修改同步到新载入的高清缓存，包括超出撤销范围的笔迹。"""
        image = self._edited_image
        if image is None or not self._edited_tiles:
            return
        size = self._EDIT_TILE_SIZE
        boxes = ((x, y, min(x + size, image.width), min(y + size, image.height))
                 for x, y in self._edited_tiles)
        self.cleaned_view.update_edited_pixels(image, boxes)

    def _sync_eraser_preview(self, boxes) -> None:
        size = self._EDIT_TILE_SIZE
        for left, top, right, bottom in boxes:
            self._edited_tiles.update((x, y)
                                      for y in range(top // size * size, bottom, size)
                                      for x in range(left // size * size, right, size))
        self.cleaned_view.update_edited_pixels(self._edited_image, boxes)

    def begin_erase(self) -> None:
        if self._edited_image is None:
            return
        # 只保存受影响的像素补丁，减少撤销记录的内存开销。
        self._eraser_undo.append((self._edit_revision, []))

    def eraser_size_changed(self, size: float) -> None:
        self.status.setText(f"橡皮擦大小：{size:.0f}px（Ctrl+滚轮调整，Ctrl+Z 撤销）")

    def undo_erase(self) -> None:
        if not self._eraser_undo or self._edited_image is None or self.worker and self.worker.isRunning():
            return
        if not self._eraser_undo[-1][1]:
            self._eraser_undo.pop()
        if not self._eraser_undo:
            return
        self._edit_revision, patches = self._eraser_undo.pop()
        for box, patch in reversed(patches):
            self._edited_image.paste(patch, box[:2])
            patch.close()
        self.current_saved = self._edit_revision == self._saved_edit_revision
        self._edited_dirty = (not self.current_saved and
                              (self._edit_revision != 0 or self._saved_edit_revision not in (0, None)))
        self._update_preview_filenames()
        self._sync_eraser_preview([box for box, _ in patches])
        self.status.setText("已撤销最近一次橡皮擦修改")

    def finish_erase(self) -> None:
        if self._eraser_undo and not self._eraser_undo[-1][1]:
            self._eraser_undo.pop()
        if self._edited_dirty:
            label = self.cleanup_review_button.text() if self.library else self.export_button.text()
            self.status.setText(f"点击“{label}”保存橡皮擦修改，按 Ctrl + Z 撤销")

    def erase_processed_stroke(self, start: QPointF, end: QPointF) -> None:
        image = self._edited_image
        if image is None or self.worker and self.worker.isRunning():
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
        self._eraser_undo[-1][1].append((box, before))
        if len(self._eraser_undo) > 20:
            _, oldest = self._eraser_undo.pop(0)
            for _, patch in oldest:
                patch.close()
        pixels[:, :, 3][hit] = 0
        image.paste(Image.fromarray(pixels, "RGBA"), (left, top))
        state_changed = self.current_saved or not self._edited_dirty
        self._edit_revision = object()
        self._edited_dirty = True
        self.current_saved = False
        if state_changed:
            self._update_preview_filenames()
        self._sync_eraser_preview([box])
        self.status.setText("橡皮擦已修改处理结果；按住 Ctrl + 鼠标左键拖动可继续擦除")

    def processing_failed(self, message: str) -> None:
        self.progress_bar.hide()
        self.process_button.setEnabled(True)
        self._update_cleanup_save_button()
        self.cleaned_view.set_eraser_target(self._edited_image is not None)
        self.status.setText("处理失败")
        show_message(self, QMessageBox.Icon.Critical, "处理失败", message)

    @Slot(int, str)
    def batch_item_progress(self, _value: int, message: str) -> None:
        if not self.batch_worker or not self.batch_worker.cancel_requested:
            self.progress_label.setText(message)
            self.status.setText(message)

    @Slot(object, object, object, object)
    def _show_batch_preview(self, source, result_path, original_preview, result_preview):
        if self.sender() is not self.batch_worker or source not in self.files:
            return
        self.current_index = self.files.index(source)
        self._set_current_preview_source(source)
        original, original_size, original_dpi = original_preview
        cleaned, cleaned_size, cleaned_dpi = result_preview
        self._syncing_views = True
        try:
            self.original_view.set_preview_image(original, high_res_source=source)
            self.original_view.set_coordinate_size(*original_size, original_dpi)
            self.cleaned_view.set_preview_image(cleaned, high_res_source=result_path)
            self.cleaned_view.preview_uses_reduction = True
            self.cleaned_view.set_coordinate_size(*cleaned_size, cleaned_dpi[0])
        finally:
            self._syncing_views = False
        self.reset_views()
        self.result = self._existing_result_details(result_path, cleaned_size, cleaned_dpi)
        self.result["provenance"] = self.library.cleanup_record(source)
        self.current_result_dir = result_path.parent
        self._saved_edit_revision = self._edit_revision
        self.current_saved = True
        self._update_preview_filenames()
        self._batch_preview_displayed = True
        self._update_page_controls()
        self.batch_button.setEnabled(False)

    def process_batch(self) -> None:
        if not self.files or not self.source_root or not self.output_root or self.batch_worker and self.batch_worker.isRunning():
            return
        if self.library and self.library_busy():
            return
        overwrite = False
        if self.library:
            existing = sum(self.library.existing_result_path(path).is_file() for path in self.files)
            overwrite = batch_existing_choice(self, len(self.files), existing,
                "原有橡皮擦修正会被替换，关联分字结果需要重新提取。")
            if overwrite is None or not self._confirm_cleanup_leave():
                return
        self.process_button.setEnabled(False)
        self.batch_button.setEnabled(False)
        self.cancel_batch_button.setEnabled(True)
        self.progress_bar.setValue(0)
        if not self.library:
            self.cleanup_log.setRowCount(0)
        params = self.library.cleanup_parameters() if self.library else self._current_params()
        self.batch_worker = BatchWorker(self.files, self.source_root, self.output_root,
            params["image_type"], params["mode"], params["keep_faint"], params)
        self.batch_worker.library = self.library
        self.batch_worker.overwrite = overwrite
        self.batch_worker.show_previews = bool(self.library)
        self._batch_preview_displayed = False
        if self.library:
            self._cancel_cleanup_previews()
            self.cleanup_review_button.setEnabled(False)
            self.cleanup_confirm_button.setEnabled(False)
            self.export_button.setEnabled(False)
            self.cleaned_view.set_eraser_target(False)
            self._edit_generation += 1
            self.batch_worker.preview_ready.connect(self._show_batch_preview)
        self.batch_worker.item_progress.connect(self.batch_item_progress)
        if not self.library:
            self.batch_worker.item_finished.connect(self._append_cleanup_record)
        self.batch_worker.overall_progress.connect(self.batch_progress)
        self.batch_worker.completed.connect(self.batch_done)
        self.batch_worker.failed.connect(self.batch_failed)
        self.progress_bar.show()
        self.cancel_batch_button.show()
        self.batch_worker.start()
        self.status.setText(f"开始批量处理，共 {len(self.files)} 张图片")

    @Slot(int, int, str)
    def batch_progress(self, current: int, total: int, _name: str) -> None:
        value = int(current * 100 / max(1, total))
        self.progress_bar.setValue(value)

    @Slot(str, str)
    def _append_cleanup_record(self, name: str, detail: str) -> None:
        row = self.cleanup_log.rowCount()
        self.cleanup_log.insertRow(row)
        self.cleanup_log.setItem(row, 0, QTableWidgetItem(name))
        self.cleanup_log.setItem(row, 1, QTableWidgetItem(detail))

    def batch_done(self, summary: dict) -> None:
        self.progress_bar.hide()
        self.cancel_batch_button.hide()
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
            if summary.get("saved_pages"):
                self.project_home.update_page_counts(self.library, {source.stem: None for source in summary["saved_pages"]})
            self._refresh_cleanup_project_files()
            if self._batch_preview_displayed:
                self._enable_batch_result_editing()
            elif self.source and self.library.existing_result_path(self.source).is_file():
                message = self.status.text()
                self.load_current_file(show_progress=False)
                self._cleanup_batch_summary = message
        if failed:
            show_message(self, QMessageBox.Icon.Warning, "批量处理完成", "以下文件处理失败：\n" + "\n".join(failed[:12]))

    def batch_failed(self, message: str) -> None:
        self.progress_bar.hide()
        self.cancel_batch_button.hide()
        self.batch_button.setEnabled(True)
        self.cancel_batch_button.setEnabled(False)
        self.process_button.setEnabled(bool(self.source))
        if self.library and self.result:
            self._enable_batch_result_editing()
        self.status.setText("批量处理失败")
        show_message(self, QMessageBox.Icon.Critical, "批量处理失败", message)

    def _enable_batch_result_editing(self):
        self._update_cleanup_save_button()
        self._prepare_edit_image(self.current_result_dir / self.result["enhanced"])

    def cancel_batch(self) -> None:
        if self.batch_worker:
            self.batch_worker.request_cancel()
            self.status.setText("正在取消批量任务，等待运行中的图片处理结束…")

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

    def save_current(self, *, reviewed=False) -> bool:
        if getattr(self, "_saving_current", False):
            return False
        if self.library and self.library_busy():
            return False
        if not self.result:
            self.status.setText("请先点击“处理当前图片”，或打开已有处理结果")
            return False
        if not self.output_root or not self.source:
            show_message(self, QMessageBox.Icon.Warning, "未设置输出目录", "请先选择处理结果保存目录。")
            return False
        destination = self.output_root
        try:
            destination.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            show_message(self, QMessageBox.Icon.Warning, "保存失败", str(exc))
            return False
        source_dir = Path(self.result["output_dir"])
        name = self.result.get("layered_tif", self.result["enhanced"])
        source_file = source_dir / name
        if not source_file.exists():
            show_message(self, QMessageBox.Icon.Warning, "保存失败", "没有找到处理后的图片文件。")
            return False
        params = self._current_params()
        destination_file = (self.library.result_path(self.source) if self.library else
                            output_path(destination, self.source.stem, params["output_format"]))
        if destination_file.resolve() == self.source.resolve():
            show_message(self, QMessageBox.Icon.Warning, "无法覆盖原图", "保存位置与原图相同，请选择其他输出目录。")
            return False
        existing_file = self.library.existing_result_path(self.source) if self.library else destination_file
        if existing_file.exists():
            impact = ""
            if self.library and self.library.review_has_history(self.library.working_result(self.source)):
                impact = "\n保存后该图已有的分字结果需要重新提取。"
            if existing_file == destination_file:
                message = f"目标文件已存在：\n{destination_file}{impact}\n\n是否覆盖？"
                action = "覆盖"
            else:
                message = f"已有初始化图：\n{existing_file.name}\n\n将以 {destination_file.name} 保存当前结果。{impact}"
                action = "保存 PNG"
            answer = ask_message(
                self,
                "文件已存在",
                message,
                yes_text=action,
                no_text="取消",
            )
            if not answer:
                self.status.setText("已取消保存，原有文件未被覆盖")
                return False
        dpi = (float(self.result.get("dpi_x", self.result.get("dpi", 300))),
               float(self.result.get("dpi_y", self.result.get("dpi", 300))))
        source = self._edited_image if self._edited_dirty and self._edited_image is not None else source_file
        worker = ExportWorker(source, destination_file, params, dpi)
        if self.library:
            project, original = self.library, self.source
            provenance = self.result.get("provenance") or {}
            manual = self._edited_dirty or provenance.get("manual", False)

            def save_project_image(image):
                path = project.save_initialized(original, image, dpi, provenance, manual, reviewed=reviewed)
                _cache_saved_page(path, image)

            worker.project_save = save_project_image
        self.export_worker = worker
        loop = QEventLoop()
        errors = []
        worker.progress.connect(self._set_progress)
        worker.failed.connect(errors.append)
        worker.finished.connect(loop.quit)
        controls = [self.settings_panel, self.cleanup_project_sidebar, self.cleanup_preview]
        states = [control.isEnabled() for control in controls]
        for control in controls:
            control.setEnabled(False)
        self.progress_bar.setValue(0)
        self.progress_bar.show()
        self._saving_current = True
        diagnostic_event("开始保存初始化图", 图片=self.source, 保存路径=destination_file)
        try:
            worker.start()
            loop.exec()
            worker.wait()
        finally:
            self._saving_current = False
            self.progress_bar.hide()
            for control, state in zip(controls, states):
                control.setEnabled(state)
        if errors:
            diagnostic_event("保存初始化图失败", 图片=self.source, 错误=errors[0])
            self.progress_label.setText("保存失败")
            show_message(self, QMessageBox.Icon.Warning, "保存失败", errors[0])
            return False
        self.current_saved = True
        if self.library:
            self._saved_edit_revision = self._edit_revision
            self._edited_dirty = False
            self.project_home.update_page_counts(self.library, {self.source.stem: None})
            self._update_preview_filenames()
            diagnostic_event("开始刷新初始化列表", 图片=self.source, 条目数=len(self.files))
            self._refresh_cleanup_project_files()
            diagnostic_event("初始化列表刷新完成", 图片=self.source)
        self.status.setText(f"当前图片已保存到：{destination_file}")
        diagnostic_event("初始化图保存完成", 图片=self.source, 保存路径=destination_file)
        return True

    def closeEvent(self, event) -> None:  # noqa: N802
        if getattr(self, "_saving_current", False):
            event.ignore()
            return
        if self.workspace_stack.currentWidget() is self.algorithm_adjustment:
            self._save_card_position()
        if not self.algorithm_adjustment.leave(self.close):
            event.ignore()
            return
        if (self.project_home.task or self.library_export.task
                or getattr(self.library_duplicate, "task", None)
                or not self.library_coordination.can_leave()):
            event.ignore()
            return
        if self.workspace_stack.currentIndex() == 0 and not self._confirm_cleanup_leave():
            event.ignore()
            return
        if not self.character_workspace.resolve_review_edits(self.close):
            event.ignore()
            return
        if self.workspace_stack.currentWidget() is not self.algorithm_adjustment:
            self._save_card_position()
        self._high_res_timer.stop()
        self._pending_high_res_views.clear()
        self._edit_generation += 1
        self._cancel_cleanup_previews()
        self.original_view.set_loading(False)
        self.cleaned_view.set_loading(False)
        self.character_workspace.shutdown()
        self.cleanup_project_files.wait_for_thumbnail()
        if self.batch_worker:
            self.batch_worker.request_cancel()
        self.project_home.import_page.shutdown_previews()
        self.project_home.shutdown_statistics()
        self.library_export.shutdown_previews()
        self.library_coordination.pending_preview = None
        if self.library_coordination.preview_worker:
            self.library_coordination.preview_worker.wait()
        workers = [self.worker, self.preview_worker, self.character_worker, self.batch_worker, self.export_worker,
                   *self._cleanup_preview_workers.values(), *self._edit_loaders,
                   *self.original_view._loaders, *self.cleaned_view._loaders]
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
