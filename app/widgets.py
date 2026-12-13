"""处理输入控件与预览画布的滚轮操作。"""

import ctypes
import sys

from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication, QAbstractScrollArea, QComboBox, QDoubleSpinBox, QSpinBox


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
