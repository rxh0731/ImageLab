"""支持显式提交及键盘导航的行内校对控件。"""
from PySide6.QtCore import QEvent, QModelIndex, QPersistentModelIndex, Qt, QTimer, Signal
from PySide6.QtWidgets import QAbstractItemDelegate, QAbstractItemView, QLineEdit, QStyledItemDelegate
from shiboken6 import isValid

from .layout_widgets import PagedTable
from .widgets import NoWheelComboBox


class ReviewDelegate(QStyledItemDelegate):
    def createEditor(self, parent, option, index):  # noqa: N802
        if index.column() == 5:
            editor = NoWheelComboBox(parent)
            editor.addItems(["待校对", "已确认"])
            editor.activated.connect(lambda: self.commitData.emit(editor))
        else:
            editor = QLineEdit(parent)
        self.parent()._review_editor = editor
        self.parent()._review_editor_index = QPersistentModelIndex(index)
        return editor

    def setEditorData(self, editor, index):  # noqa: N802
        value = index.data(Qt.ItemDataRole.EditRole) or ""
        if isinstance(editor, NoWheelComboBox):
            editor.setCurrentText(value)
        else:
            editor.setText(value)

    def setModelData(self, editor, model, index):  # noqa: N802
        value = editor.currentText() if isinstance(editor, NoWheelComboBox) else editor.text()
        model.setData(index, value, Qt.ItemDataRole.EditRole)

    def destroyEditor(self, editor, index):  # noqa: N802
        if self.parent()._review_editor is editor:
            self.parent()._review_editor = None
        super().destroyEditor(editor, index)

    def eventFilter(self, editor, event):  # noqa: N802
        if event.type() == QEvent.Type.KeyPress and event.key() in (
                Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Tab, Qt.Key.Key_Backtab):
            table = self.parent()
            index = table._review_editor_index
            row, col = index.row(), index.column()
            key = event.key()
            table.commit_editor()
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                row += 1
            elif key == Qt.Key.Key_Backtab:
                row, col = (row, 4) if col == 5 else (row - 1, 5)
            else:
                row, col = (row, 5) if col == 4 else (row + 1, 4)
            QTimer.singleShot(0, lambda: table.edit_cell(row, col))
            return True
        return super().eventFilter(editor, event)


class ReviewTable(PagedTable):
    page_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(7, parent)
        self._review_editor = None
        self._review_editor_index = QPersistentModelIndex()
        self.setItemDelegate(ReviewDelegate(self))
        self.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked |
                             QAbstractItemView.EditTrigger.EditKeyPressed |
                             QAbstractItemView.EditTrigger.AnyKeyPressed)
        self.cellClicked.connect(self._edit_clicked)

    def _edit_clicked(self, row, column):
        if column in (4, 5):
            self.edit_cell(row, column)

    def edit_cell(self, row, column):
        if not self.isEnabled() or not 0 <= row < self.rowCount():
            return
        self.commit_editor()
        self.page = row // self.page_size
        self.refresh_page()
        self.setCurrentCell(row, column)
        self.editItem(self.item(row, column))

    def commit_editor(self):
        editor = self._review_editor
        if editor is not None and isValid(editor) and self._review_editor_index.isValid():
            self._review_editor = None
            self.itemDelegate().setModelData(editor, self.model(), QModelIndex(self._review_editor_index))
            self.closeEditor(editor, QAbstractItemDelegate.EndEditHint.NoHint)

    def change_page(self, offset):
        self.commit_editor()
        super().change_page(offset)

    def refresh_page(self):
        super().refresh_page()
        self.page_changed.emit()
