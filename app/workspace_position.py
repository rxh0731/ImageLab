"""保存和恢复工作区浏览位置所需的容错工具。"""
from math import isfinite

from PySide6.QtCore import QPointF, QTimer


def position_index(value, count=None, default=0):
    """将失效或越界的历史序号限制在当前可用范围内。"""
    try:
        value = max(0, int(value))
    except (ValueError, TypeError, OverflowError):
        value = default
    return min(value, max(0, count - 1)) if count is not None else value


def view_position(view):
    return {"zoom": float(view.zoom), "pan": [float(view.pan.x()), float(view.pan.y())]}


def decode_view(state):
    """忽略损坏的视图记录，避免影响图片载入。"""
    if not isinstance(state, dict):
        return None
    try:
        zoom = float(state["zoom"])
        x, y = map(float, state["pan"])
        if zoom > 0 and all(isfinite(value) for value in (zoom, x, y)):
            return zoom, QPointF(x, y)
    except (KeyError, TypeError, ValueError, OverflowError):
        pass
    return None


def restore_view(view, state):
    position = decode_view(state)
    if position:
        if hasattr(view, "set_view_state"):
            view.set_view_state(*position)
        else:
            view.zoom, view.pan = position
            view.update()
        view.request_high_res()


def restore_scroll(widget, value):
    """布局完成后再次设置滚动位置，以适配刚建立的列表和画布。"""
    value = position_index(value)
    widget.verticalScrollBar().setValue(value)
    QTimer.singleShot(0, widget, lambda: widget.verticalScrollBar().setValue(value))
