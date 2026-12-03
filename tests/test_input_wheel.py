import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import unittest

from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QScrollArea, QVBoxLayout, QWidget

from app.widgets import NoWheelComboBox, NoWheelDoubleSpinBox, NoWheelSpinBox


class InputWheelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def wheel(self, widget, delta):
        point = widget.rect().center()
        event = QWheelEvent(QPointF(point), QPointF(widget.mapToGlobal(point)),
                            QPoint(), QPoint(0, delta), Qt.MouseButton.NoButton,
                            Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
        self.app.sendEvent(widget, event)
        return event

    def test_focused_and_unfocused_inputs_ignore_both_wheel_directions(self):
        for control in (NoWheelSpinBox(), NoWheelDoubleSpinBox(), NoWheelComboBox()):
            with self.subTest(control=type(control).__name__):
                if isinstance(control, NoWheelComboBox):
                    control.addItems(["甲", "乙", "丙"])
                    control.setCurrentIndex(1)
                    value = control.currentIndex
                else:
                    control.setValue(50)
                    value = control.value
                control.show()
                try:
                    for focused in (False, True):
                        control.setFocus() if focused else control.clearFocus()
                        for delta in (120, -120):
                            before = value()
                            self.wheel(control, delta)
                            self.assertEqual(value(), before)
                finally:
                    control.close()

    def test_dropdown_wheel_cannot_change_selection_but_keyboard_can(self):
        combo = NoWheelComboBox()
        combo.addItems(["甲", "乙", "丙"])
        combo.setCurrentIndex(1)
        combo.show()
        try:
            combo.showPopup()
            before = combo.view().currentIndex().row()
            self.wheel(combo.view().viewport(), -120)
            self.assertEqual(combo.view().currentIndex().row(), before)
            combo.hidePopup()
            self.assertEqual(combo.currentIndex(), 1)
            QTest.keyClick(combo, Qt.Key.Key_Down)
            self.assertEqual(combo.currentIndex(), 2)
        finally:
            combo.close()

    def test_wheel_over_input_scrolls_settings_panel(self):
        scroll = QScrollArea()
        content = QWidget()
        layout = QVBoxLayout(content)
        control = NoWheelSpinBox()
        control.setValue(50)
        layout.addWidget(control)
        layout.addStretch()
        content.setMinimumHeight(1000)
        scroll.setWidget(content)
        scroll.setWidgetResizable(True)
        scroll.resize(240, 200)
        scroll.show()
        self.app.processEvents()
        try:
            before = scroll.verticalScrollBar().value()
            self.wheel(control, -120)
            self.assertEqual(control.value(), 50)
            self.assertGreater(scroll.verticalScrollBar().value(), before)
        finally:
            scroll.close()


if __name__ == "__main__":
    unittest.main()
