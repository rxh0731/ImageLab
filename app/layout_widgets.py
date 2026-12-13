"""用于桌面工作台的分页和进度控件。"""
from math import ceil

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (QAbstractItemView, QGridLayout, QHBoxLayout, QHeaderView,
    QLabel, QListWidget, QProgressBar, QPushButton, QSizePolicy, QTableWidget, QWidget)


class TaskProgressMessage(QLabel):
    """居中显示单行进度提示，长消息可悬停查看。"""

    def setText(self, text):  # noqa: N802
        super().setText(text)
        self.setToolTip(text)

    def paintEvent(self, event):  # noqa: N802
        rect = self.contentsRect().adjusted(8, 0, -8, 0)
        text = " ".join(self.text().splitlines())
        text = self.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, max(0, rect.width()))
        with QPainter(self) as painter:
            painter.setPen(self.palette().color(self.foregroundRole()))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)


class TaskProgressLine(QWidget):
    """让任务提示与进度条共用一行，取消按钮放在右侧。"""

    def __init__(self, message, cancel=None):
        super().__init__()
        row = QGridLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setHorizontalSpacing(8)
        row.setColumnStretch(0, 1)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setFixedHeight(26)
        self.bar.setTextVisible(False)
        self.bar.setStyleSheet("QProgressBar::chunk { background:#286451; }")
        row.addWidget(self.bar, 0, 0)
        self.bar.hide()
        self.message = TaskProgressMessage()
        self.message.setText(message)
        self.message.setStyleSheet("background:transparent;")
        self.message.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        row.addWidget(self.message, 0, 0)
        if cancel is not None:
            row.addWidget(cancel, 0, 1)


class PageControls(QWidget):
    def __init__(self, callback, parent=None):
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        self.summary = QLabel()
        row.addWidget(self.summary)
        row.addStretch()
        self.previous = QPushButton("上一页")
        self.next = QPushButton("下一页")
        self.number = QLabel("1 / 1")
        self.number.setMinimumWidth(65)
        self.number.setAlignment(Qt.AlignmentFlag.AlignCenter)
        for widget in (self.previous, self.number, self.next):
            row.addWidget(widget)
        self.previous.clicked.connect(lambda: callback(-1))
        self.next.clicked.connect(lambda: callback(1))

    def update_page(self, page, size, total):
        pages = max(1, ceil(total / size))
        self.summary.setText(f"共 {total} 项 · 每页 {size} 项")
        self.number.setText(f"{page + 1} / {pages}")
        self.previous.setEnabled(page > 0)
        self.next.setEnabled(page + 1 < pages)


class PagedTable(QTableWidget):
    """固定表格模型的全局行号，只显示当页条目。"""
    def __init__(self, columns, parent=None, page_size=5):
        super().__init__(0, columns, parent)
        self.page_size = page_size
        self.page = 0
        self.pages = PageControls(self.change_page)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(42)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.setMinimumHeight(0)
        self.setFixedHeight(32 + 42 * page_size + 4)

    def setRowCount(self, rows):  # noqa: N802
        super().setRowCount(rows)
        self.refresh_page()

    def insertRow(self, row):  # noqa: N802
        super().insertRow(row)
        self.refresh_page()

    def setItem(self, row, column, item):  # noqa: N802
        if not item.toolTip():
            item.setToolTip(item.text())
        super().setItem(row, column, item)

    def refresh_page(self):
        self.page = min(self.page, max(0, ceil(self.rowCount() / self.page_size) - 1))
        start = self.page * self.page_size
        for row in range(self.rowCount()):
            self.setRowHidden(row, not start <= row < start + self.page_size)
        self.pages.update_page(self.page, self.page_size, self.rowCount())
        self.verticalScrollBar().setValue(0)

    def change_page(self, offset):
        self.page = max(0, min(max(0, ceil(self.rowCount() / self.page_size) - 1), self.page + offset))
        self.refresh_page()

    def wheelEvent(self, event):  # noqa: N802
        event.ignore()


class PagedCharacterList(QListWidget):
    """切换可见分组时沿用全局单字序号。"""
    def __init__(self, parent=None):
        super().__init__(parent)
        # 工作台每行显示十二字。
        # 普通十二字页可一次看完，较长页面可切换分组。
        self.page_size = 12
        self.page = 0
        self.hide_single_page_controls = False
        self.pages = PageControls(self.change_page)
        self.pages.previous.setText("上一组")
        self.pages.next.setText("下一组")
        self.setViewMode(QListWidget.ViewMode.IconMode)
        self.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.setMovement(QListWidget.Movement.Static)
        self.setFlow(QListWidget.Flow.LeftToRight)
        self.setWrapping(False)
        self.setUniformItemSizes(True)
        self.setIconSize(QSize(36, 36))
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFixedHeight(68)

    def refresh_page(self):
        self.page = min(self.page, max(0, ceil(self.count() / self.page_size) - 1))
        start = self.page * self.page_size
        for row in range(self.count()):
            self.item(row).setHidden(not start <= row < start + self.page_size)
        width = max(1, (self.viewport().width() - 6) // self.page_size)
        self.setGridSize(QSize(width, 58))
        for row in range(start, min(self.count(), start + self.page_size)):
            self.item(row).setSizeHint(QSize(width, 58))
        self.pages.update_page(self.page, self.page_size, self.count())
        if self.hide_single_page_controls:
            self.pages.setVisible(self.count() > self.page_size)
        self.horizontalScrollBar().setValue(0)

    def setCurrentRow(self, row, *args):  # noqa: N802
        if row >= 0:
            self.page = row // self.page_size
        self.refresh_page()
        super().setCurrentRow(row, *args)

    def change_page(self, offset):
        self.page = max(0, min(max(0, ceil(self.count() / self.page_size) - 1), self.page + offset))
        self.refresh_page()

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        self.refresh_page()

    def wheelEvent(self, event):  # noqa: N802
        event.ignore()
