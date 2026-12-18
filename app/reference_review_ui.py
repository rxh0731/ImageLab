"""单字提取右栏的全库经文核对清单。"""
from pathlib import Path

from PySide6.QtCore import Qt, QSize, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QPushButton, QStyledItemDelegate, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from .character_project import thumbnail_path
from .reference_text import REVIEW_STATES
from .widgets import NoWheelComboBox, white_background_pixmap


class _GlyphEdit(QStyledItemDelegate):
    """在表格里直接编辑一个字形。"""

    def createEditor(self, parent, option, index):
        editor = QLineEdit(parent)
        editor.setAlignment(Qt.AlignmentFlag.AlignCenter)
        return editor


class ReferenceReviewList(QWidget):
    """过滤并分页显示跨图片的经文核对结果和待保存修改。"""

    locate = Signal(str, str)
    edited = Signal(object, str)
    save_requested = Signal()
    discard_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.entries = []
        self.visible_entries = []
        self.drafts = {}
        self.page = 0
        self.page_size = 40
        self.root = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        self.summary = QLabel(objectName="muted")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.filter = NoWheelComboBox()
        self.filter.addItem("疑似误识与待核对", "attention")
        self.filter.addItem("全部核对结果", "all")
        for key, (label, _, _) in REVIEW_STATES.items():
            self.filter.addItem(label, key)
        self.filter.currentIndexChanged.connect(self._filter_changed)
        layout.addWidget(self.filter)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["图片／编号", "字形", "识别", "候选", "状态"])
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(42)
        self.table.setIconSize(QSize(26, 30))
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setItemDelegateForColumn(2, _GlyphEdit(self.table))
        header = self.table.horizontalHeader()
        header.setMinimumSectionSize(0)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        for col, width in enumerate((67, 28, 34, 34, 71)):
            self.table.setColumnWidth(col, width)
        self.table.itemChanged.connect(self._item_changed)
        self.table.itemDoubleClicked.connect(self._double_clicked)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        layout.addWidget(self.table, 1)
        nav = QHBoxLayout()
        self.previous = QPushButton("上一组")
        self.next = QPushButton("下一组")
        self.page_label = QLabel()
        self.previous.clicked.connect(lambda: self._turn(-1))
        self.next.clicked.connect(lambda: self._turn(1))
        nav.addWidget(self.previous)
        nav.addWidget(self.page_label, 1, Qt.AlignmentFlag.AlignCenter)
        nav.addWidget(self.next)
        layout.addLayout(nav)
        self.context = QLabel(objectName="muted")
        self.context.setWordWrap(True)
        layout.addWidget(self.context)
        actions = QHBoxLayout()
        self.locate_button = QPushButton("定位")
        self.keep_button = QPushButton("保留原字")
        self.discard = QPushButton("丢弃修改")
        self.locate_button.clicked.connect(self._locate_selected)
        self.keep_button.clicked.connect(self._keep_selected)
        self.discard.clicked.connect(self.discard_requested.emit)
        actions.addWidget(self.locate_button)
        actions.addWidget(self.keep_button)
        actions.addWidget(self.discard)
        actions.addStretch()
        layout.addLayout(actions)
        bottom = QHBoxLayout()
        self.draft_label = QLabel(objectName="muted")
        self.save = QPushButton("保存全部修改", objectName="save")
        self.save.clicked.connect(self.save_requested.emit)
        bottom.addWidget(self.draft_label, 1)
        bottom.addWidget(self.save)
        layout.addLayout(bottom)
        self._render()

    def set_results(self, entries, drafts, root, page_count, summary=""):
        self.entries, self.drafts, self.root = entries, drafts, root
        self.summary.setText(summary or f"已核对 {page_count} 张 · {len(entries)} 个字")
        self._render()

    def update_drafts(self, drafts, *, refresh=False):
        self.drafts = drafts
        if refresh:
            self._render()
            return
        row = self.table.currentRow()
        if 0 <= row < len(self.visible_entries):
            blocked = self.table.blockSignals(True)
            self._paint_state(row, self.visible_entries[row])
            self.table.blockSignals(blocked)
        self._selection_changed()

    def _filter_changed(self):
        self.page = 0
        self._render()

    def _turn(self, step):
        self.page += step
        self._render()

    def _render(self):
        key = self.filter.currentData()
        def included(entry):
            state = entry["status"]
            if key == "confirmed" and entry["key"] in self.drafts:
                return True
            return key in ("all", state) or key == "attention" and state in ("suspect", "unknown")

        selected = self._selected()
        selection_key = selected["key"] if selected else None
        filtered = [entry for entry in self.entries if included(entry)]
        page_count = max(1, (len(filtered) + self.page_size - 1) // self.page_size)
        self.page = min(max(0, self.page), page_count - 1)
        start = self.page * self.page_size
        self.visible_entries = filtered[start:start + self.page_size]
        self.page_label.setText(f"{self.page + 1}/{page_count} · {len(filtered)} 条")
        self.previous.setEnabled(self.page > 0)
        self.next.setEnabled(self.page + 1 < page_count)
        blocked = self.table.blockSignals(True)
        self.table.setUpdatesEnabled(False)
        self.table.setRowCount(0)
        self.table.setRowCount(len(self.visible_entries))
        selected_row = 0
        for row, entry in enumerate(self.visible_entries):
            source, uid = entry["key"]
            name = Path(source).stem
            source_item = QTableWidgetItem(f"{name}\n{entry['code']}")
            source_item.setToolTip(f"{Path(source).name} · {entry['code']}（双击定位）")
            thumb = QTableWidgetItem()
            thumb.setBackground(QColor("white"))
            if self.root and entry.get("thumbnail"):
                icon_path = thumbnail_path(self.root, Path(source), uid)
                if icon_path.is_file():
                    thumb.setIcon(QIcon(white_background_pixmap(QPixmap(str(icon_path)), self.table.iconSize())))
            label = self.drafts.get(entry["key"], {}).get("label", entry["label"])
            editor_item = QTableWidgetItem("" if label == "未识别" else label)
            candidate = QTableWidgetItem(entry.get("character", ""))
            candidate.setForeground(QColor("#a4d7ff"))
            if entry.get("character"):
                candidate.setToolTip(f"{entry.get('excerpt', '')}\n双击填入")
            for col, item in enumerate((source_item, thumb, editor_item, candidate)):
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if col != 2 or entry.get("pending"):
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(row, col, item)
            self._paint_state(row, entry)
            if entry["key"] == selection_key:
                selected_row = row
        if self.visible_entries:
            self.table.setCurrentCell(selected_row, 0)
        self.table.setUpdatesEnabled(True)
        self.table.blockSignals(blocked)
        self._selection_changed()

    def _paint_state(self, row, entry):
        draft = entry["key"] in self.drafts
        label, background, foreground = REVIEW_STATES["confirmed" if draft else entry["status"]]
        text = "待保存" if draft else "已核对" if entry["status"] == "confirmed" else label
        item = QTableWidgetItem(text)
        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        item.setBackground(QColor(background))
        item.setForeground(QColor(foreground))
        self.table.setItem(row, 4, item)

    def _selected(self):
        row = self.table.currentRow()
        return self.visible_entries[row] if 0 <= row < len(self.visible_entries) else None

    def _selection_changed(self):
        entry = self._selected()
        self.locate_button.setEnabled(bool(entry))
        self.keep_button.setEnabled(bool(entry and not entry.get("pending") and entry["label"] != "未识别"
                                         and entry["status"] not in ("confirmed", "same")))
        self.context.setText((entry.get("excerpt") or entry.get("reason") or "") if entry else "")
        self.context.setVisible(bool(self.context.text()))
        self.draft_label.setText(f"待保存 {len(self.drafts)} 条")
        self.save.setEnabled(bool(self.drafts))
        self.discard.setEnabled(bool(self.drafts))

    def _item_changed(self, item):
        if item.column() == 2 and 0 <= item.row() < len(self.visible_entries):
            entry = self.visible_entries[item.row()]
            self.edited.emit(entry, item.text())

    def _double_clicked(self, item):
        entry = self._selected()
        if not entry:
            return
        if item.column() in (0, 1):
            self._locate_selected()
        elif item.column() == 3 and entry.get("character") and not entry.get("pending"):
            editor = self.table.item(item.row(), 2)
            if editor.text() != entry["character"]:
                editor.setText(entry["character"])

    def _locate_selected(self):
        if entry := self._selected():
            self.locate.emit(*entry["key"])

    def _keep_selected(self):
        if entry := self._selected():
            editor = self.table.item(self.table.currentRow(), 2)
            if editor.text() == entry["label"]:
                self.edited.emit(entry, entry["label"])
            else:
                editor.setText(entry["label"])
