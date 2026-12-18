"""处理输入控件与预览画布的滚轮操作。"""

import ctypes
import sys

from PySide6.QtCore import QEvent, QPointF, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPixmap, QWheelEvent
from PySide6.QtWidgets import (QApplication, QAbstractScrollArea, QComboBox, QDoubleSpinBox,
                               QSpinBox, QStyle, QStyleOptionSpinBox)


def white_background_pixmap(pixmap: QPixmap, size: QSize) -> QPixmap:
    """将字形缩放并居中合成到白底预览，保留源文件的透明通道。"""
    canvas = QPixmap(size)
    canvas.fill(QColor("white"))
    if not pixmap.isNull():
        scaled = pixmap.scaled(size, Qt.AspectRatioMode.KeepAspectRatio,
                               Qt.TransformationMode.SmoothTransformation)
        painter = QPainter(canvas)
        painter.drawPixmap((size.width() - scaled.width()) // 2,
                           (size.height() - scaled.height()) // 2, scaled)
        painter.end()
    return canvas


def alt_wheel_is_active(event: QWheelEvent) -> bool:
    """判断滚轮触发时是否按住 Alt。"""
    if sys.platform == "win32":
        # Windows 滚轮消息可能遗漏 Alt，也可能携带过期状态，以当前按键状态为准。
        try:
            return bool(ctypes.windll.user32.GetAsyncKeyState(0x12) & 0x8000)
        except (AttributeError, OSError):
            pass
    return bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)


def _scroll_container(widget, event):
    parent = widget.parentWidget()
    while parent is not None:
        if isinstance(parent, QAbstractScrollArea):
            viewport = parent.viewport()
            forwarded = QWheelEvent(QPointF(viewport.mapFromGlobal(event.globalPosition().toPoint())),
                event.globalPosition(), event.pixelDelta(), event.angleDelta(), event.buttons(),
                event.modifiers(), event.phase(), event.inverted(), event.source(), event.pointingDevice())
            QApplication.sendEvent(viewport, forwarded)
            event.accept()
            return
        parent = parent.parentWidget()
    event.ignore()


class NoWheelSpinBox(QSpinBox):
    def wheelEvent(self, event) -> None:  # noqa: N802
        _scroll_container(self, event)


class NoWheelDoubleSpinBox(QDoubleSpinBox):
    def wheelEvent(self, event) -> None:  # noqa: N802
        _scroll_container(self, event)


class PageJumpSpinBox(NoWheelSpinBox):
    """为加宽的页码按钮绘制清晰箭头，点击范围由样式统一管理。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(106, 36)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setKeyboardTracking(False)
        self.setToolTip("输入图片序号后按 Enter 跳转")
        self.setProperty("pageJump", True)
        self.setStyleSheet("""
            QSpinBox[pageJump="true"],
            QSpinBox[pageJump="true"] QLineEdit {
                padding:0 0 0 6px;
                background:#2b333d;
                color:#e6e9ed;
                selection-background-color:#46627e;
                selection-color:#ffffff;
            }
            QSpinBox[pageJump="true"]::up-button {
                subcontrol-origin:border; subcontrol-position:top right;
                width:26px; height:17px;
                background:#2b333d; border-left:1px solid #46515d;
            }
            QSpinBox[pageJump="true"]::down-button {
                subcontrol-origin:border; subcontrol-position:bottom right;
                width:26px; height:17px;
                background:#2b333d; border-left:1px solid #46515d;
            }
            QSpinBox[pageJump="true"]::up-button:hover,
            QSpinBox[pageJump="true"]::down-button:hover { background:#35404c; }
            QSpinBox[pageJump="true"]::up-button:pressed,
            QSpinBox[pageJump="true"]::down-button:pressed { background:#405264; }
        """)

    def paintEvent(self, event):
        super().paintEvent(event)
        option = QStyleOptionSpinBox()
        self.initStyleOption(option)
        with QPainter(self) as painter:
            for control, step, direction in (
                (QStyle.SubControl.SC_SpinBoxUp, self.StepEnabledFlag.StepUpEnabled, -1),
                (QStyle.SubControl.SC_SpinBoxDown, self.StepEnabledFlag.StepDownEnabled, 1),
            ):
                rect = self.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, option, control, self)
                enabled = self.isEnabled() and bool(self.stepEnabled() & step)
                painter.setPen(QColor("#e6e9ed" if enabled else "#6f7a86"))
                center = QPointF(rect.center())
                tip = center + QPointF(0, 2 * direction)
                painter.drawLine(center + QPointF(-4, -2 * direction), tip)
                painter.drawLine(tip, center + QPointF(4, -2 * direction))


class NoWheelComboBox(QComboBox):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.view().viewport().installEventFilter(self)

    def wheelEvent(self, event) -> None:  # noqa: N802
        _scroll_container(self, event)

    def eventFilter(self, watched, event):  # noqa: N802
        # 弹出列表打开时也要避免滚轮改变当前高亮项。
        if watched is self.view().viewport() and event.type() == QEvent.Type.Wheel:
            event.accept()
            return True
        return super().eventFilter(watched, event)
