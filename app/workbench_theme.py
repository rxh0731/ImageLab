"""桌面工作区配色，取自八个功能的界面设计稿。"""

SHELL = "#19232d"
PANEL = "#222e39"
PREVIEW = "#0e141a"
LINE = "#40505f"
TEXT = "#eff5fb"
MUTED = "#9eabb8"
BLUE = "#6db8f4"
GREEN = "#63c49b"
AMBER = "#efb15d"
SIDEBAR_WIDTH = 255

WORKBENCH_STYLE = f"""
    QMainWindow, QWidget#workbench {{ background:{SHELL}; }}
    QWidget {{ color:{TEXT}; font-family:'Microsoft YaHei UI','Microsoft YaHei'; }}
    QLabel, QCheckBox {{ background:transparent; }}
    QWidget#workbenchHeader {{ background:#222e39; border-bottom:1px solid #2f3d4a; }}
    QFrame#panel, QFrame#libraryCard, QWidget#contextPanel, QWidget#previewPane {{
        background:{PANEL}; border:1px solid {LINE}; border-radius:7px;
    }}
    QFrame#libraryCreateCard {{ background:#2b455b; border:1px solid #76b9ea; border-radius:8px; }}
    QFrame#libraryAlgorithmCard {{ background:#342a20; border:1px solid #dfa050; border-radius:8px; }}
    QFrame#libraryWorkflowGroup {{ background:#202c37; border:1px solid #485866; border-radius:10px; }}
    QLabel#libraryHeading {{ font-size:15px; font-weight:700; }}
    QLabel#title {{ font-size:19px; font-weight:700; }}
    QLabel#muted {{ color:{MUTED}; font-size:11px; }}
    QLabel#previewLabel {{ color:{TEXT}; font-size:13px; font-weight:600; padding-left:3px; }}
    QLabel[notice="info"], QLabel[notice="good"], QLabel[notice="warn"] {{
        padding:7px 8px; border:1px solid #3c5971; border-radius:5px; background:#1a3041; color:#cce6fb;
    }}
    QLabel[notice="good"] {{ border-color:#315f4e; background:#1d382d; color:#bde9d3; }}
    QLabel[notice="warn"] {{ border-color:#6f5638; background:#342a20; color:#f7d29a; }}
    QDialog, QMessageBox {{ background:{SHELL}; }}
    QDialog#embeddedImportForm {{ background:transparent; }}
    QMenu, QToolTip {{ background:{PANEL}; color:{TEXT}; border:1px solid {LINE}; }}
    QMenu::item:selected {{ background:#2b455b; }}
    QAbstractItemView {{ background:#283542; alternate-background-color:#222e39;
        border:1px solid {LINE}; border-radius:5px; selection-background-color:#2a4257;
        selection-color:{TEXT}; gridline-color:#2f3d4a; }}
    QAbstractItemView#pageList::item {{ background:#283542; border:1px solid {LINE};
        border-radius:5px; margin:2px; padding:2px 4px; }}
    QAbstractItemView#pageList::item:selected {{ background:#2b455b; border-color:#76b9ea; }}
    QAbstractItemView#glyphBrowser {{ background:{PREVIEW}; }}
    QAbstractItemView#glyphBrowser::item {{ background:{PANEL}; border:1px solid {LINE}; border-radius:4px; }}
    QAbstractItemView#glyphBrowser::item:selected {{ background:#2b4358; border-color:#75b9ee; }}
    QWidget#glyphWall {{ background:{PREVIEW}; }}
    QHeaderView::section {{ background:#2a3744; color:{MUTED}; border:0;
        border-right:1px solid #2f3d4a; padding:5px; }}
    QPushButton {{ min-height:28px; padding:0 10px; border:1px solid {LINE};
        border-radius:5px; background:#2a3845; color:{TEXT}; }}
    QPushButton#primary:enabled, QPushButton#libraryPrimary:enabled {{ background:#255f8d; border-color:#76b9ea; font-weight:600; }}
    QPushButton#save:enabled, QPushButton#glyphSave:enabled {{ background:#24553f; border-color:#67c79e; font-weight:600; }}
    QPushButton#algorithmPrimary:enabled, QPushButton#glyphBatch:enabled {{ background:#68461e; border-color:#dfa050; }}
    QPushButton#danger:enabled {{ background:#65332f; border-color:#d9766d; }}
    QPushButton#primary:enabled:hover, QPushButton#libraryPrimary:enabled:hover {{ background:#2b6c9f; }}
    QPushButton#save:enabled:hover, QPushButton#glyphSave:enabled:hover {{ background:#2b644b; }}
    QPushButton#algorithmPrimary:enabled:hover, QPushButton#glyphBatch:enabled:hover {{ background:#765229; }}
    QPushButton#danger:enabled:hover {{ background:#753d38; }}
    QPushButton#quiet {{ background:#202c37; }}
    QPushButton#active, QPushButton:checked {{ background:#2b455b; border-color:#76b9ea; }}
    QPushButton:hover, QPushButton:focus {{ border-color:{BLUE}; }}
    QPushButton:pressed {{ background:#2a4257; }}
    QPushButton:disabled {{ color:#778594; border-color:#2f3d4a; background:#202c37; }}
    QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {{ min-height:28px; border:1px solid {LINE};
        border-radius:5px; padding:0 7px; background:#2a3845; color:{TEXT}; selection-background-color:#2a4257; }}
    QLineEdit[glyphEntry="true"] {{ background:#1b242c; padding:0 2px; }}
    QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border-color:{BLUE}; }}
    QComboBox QAbstractItemView {{ background:#283542; selection-background-color:#2b455b; }}
    QTabBar::tab {{ padding:8px 18px; color:{MUTED}; background:#202c37; border:1px solid {LINE}; }}
    QTabBar::tab:selected {{ background:#2b455b; color:{TEXT}; border-bottom:3px solid {BLUE}; }}
    QTabWidget::pane {{ border:0; }}
    QCheckBox {{ spacing:7px; color:#d6e0ea; }}
    QCheckBox::indicator {{ width:13px; height:13px; border:1px solid {LINE}; border-radius:3px; background:#2a3845; }}
    QCheckBox::indicator:checked {{ background:#255f8d; border:3px solid {BLUE}; }}
    QProgressBar {{ border:0; border-radius:4px; background:#2f3d4a; color:{TEXT}; }}
    QProgressBar::chunk {{ border-radius:4px; background:#24553f; }}
    QScrollBar:vertical {{ width:11px; background:{PREVIEW}; margin:0; }}
    QScrollBar:horizontal {{ height:11px; background:{PREVIEW}; margin:0; }}
    QScrollBar::handle {{ background:{LINE}; border-radius:4px; min-height:24px; min-width:24px; }}
    QScrollBar::handle:hover {{ background:#536675; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ width:0; height:0; }}
    QScrollBar::add-page, QScrollBar::sub-page {{ background:transparent; }}
"""
