"""在主窗口中用独立样图调试抠图、分字与文字识别。"""
from copy import deepcopy
import json
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QCheckBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
                               QLineEdit, QProgressBar, QScrollArea, QSizePolicy, QVBoxLayout, QWidget)

from .character_project import segment_page_regions
from .character_workspace import CharacterTask
from .desktop import ImageView, _open_preview_image, _preview_level
from .exporting import read_dpi, read_text_image
from .library_project import (ALGORITHMS, SUFFIXES, algorithm, algorithm_info, algorithm_parameters,
                              algorithm_users, register_algorithm, save_algorithm_parameters)
from .library_ui import button, card, heading, spin
from .ocr_models import DEFAULT_MODEL, MODELS, model_info, recognize_regions as recognize_with_model
from .timing import write_timing
from .widgets import NoWheelComboBox, NoWheelDoubleSpinBox

STAGES = ("cleanup", "characters", "ocr")
NAMES = {"cleanup": "抠图", "characters": "分字", "ocr": "文字识别"}
ACTIONS = {"cleanup": "去除背景", "characters": "划分单字", "ocr": "识别文字"}
PARAMETERS = {
    "cleanup": (
        ("image_type", "资料类型", "未指定分析参数时，按资料类型选择基础参数。",
         (("古代碑文拓印", "rubbing"), ("古籍扫描", "book"), ("古代手稿扫描", "manuscript"), ("其他文献图像", "other"))),
        ("mode", "去背景策略", "选择不同的掩膜筛选及去杂流程。",
         (("保守去背景", "conservative"), ("平衡去背景", "balanced"), ("强力去背景", "strong"))),
        ("background_radius", "背景判定半径", "背景变化缓慢时可适当调大。", (3, 301, 2)),
        ("contrast", "分析对比度", "调节分析时的明暗差异，保留原始墨色。", (.5, 2., .05)),
        ("threshold_bias", "文字判定偏移", "调大可纳入更多较浅的候选像素，也可能带回背景杂点。", (-80, 80, 1)),
        ("denoise_radius", "分析降噪半径", "平滑分析图。数值过大可能影响细笔画。", (0., 4., .05)),
        ("keep_faint", "保留淡色笔画", "启用保留淡色笔画的阈值策略，实际效果可用样图检查。", None),
    ),
    "characters": (
        ("reading_order", "阅读顺序", "决定布局分析方向和单字编号。",
         (("竖排：从右到左", "vertical_rl"), ("横排：从左到右", "horizontal_lr"))),
        ("projection_gap_scale", "行列间隙合并倍率", "相邻行列挤成一框时可调小。默认 1.00。", (.5, 1.5, .05)),
        ("fragment_gap_scale", "偏旁断笔合并倍率", "偏旁被拆开可调大，邻字被合并可调小。默认 1.00。", (.5, 1.5, .05)),
        ("minimum_ink_scale", "最小字形墨迹倍率", "小字漏检可调小，杂点独立成框可调大。默认 1.00。", (.5, 1.5, .05)),
    ),
    "ocr": (
        ("ocr_threshold", "识别最低置信度", "达到阈值的有效单字会自动确认，低分结果显示为未识别。默认 0.50。",
         (0., 1., .05)),
    ),
}


def load_preview(path, alpha=False):
    """解码适配窗口的首帧，保留完整像素尺寸供后续高清加载。"""
    with _open_preview_image(path, alpha) as opened:
        size = opened.size
        with _preview_level(opened, 1600, alpha) as pixels:
            image_format = QImage.Format.Format_RGBA8888 if alpha else QImage.Format.Format_RGB888
            image = QImage(pixels.tobytes(), pixels.width, pixels.height,
                           pixels.width * (4 if alpha else 3), image_format).copy()
    if image.isNull():
        raise ValueError("无法生成图像预览。")
    return image, size, read_dpi(path)[0]


class TrialResultView(ImageView):
    """在只读结果画布上绘制字框和识别标注。"""

    def __init__(self):
        super().__init__("去背景结果")
        self.preserve_preview_alpha = True
        self.regions = []
        self.recognized = False
        self.region_source_size = (1, 1)

    def show_regions(self, regions, recognized=False):
        self.regions = regions
        self.recognized = recognized
        self.region_source_size = tuple(self.source_size)
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.pixmap.isNull() or not self.regions:
            return
        image = self._image_rect()
        source_width, source_height = self.region_source_size
        scale_x = image.width() / max(1, source_width)
        scale_y = image.height() / max(1, source_height)
        viewport = QRectF(self.rect()).adjusted(0, 0, 0, -25)
        with QPainter(self) as painter:
            painter.setClipRect(viewport)
            metrics = painter.fontMetrics()
            blue = QColor("#235ba6")
            for index, region in enumerate(self.regions, 1):
                box = QRectF(image.left() + region.x * scale_x, image.top() + region.y * scale_y,
                             region.width * scale_x, region.height * scale_y)
                if not box.intersects(viewport):
                    continue
                painter.setPen(QPen(blue, 1.25))
                if region.boundary_mode == "polygon" and region.polygon:
                    polygons = region.polygon
                    if isinstance(polygons[0][0], (float, int)):
                        polygons = [polygons]
                    for polygon in polygons:
                        painter.drawPolygon(QPolygonF([QPointF(image.left() + x * scale_x,
                                                               image.top() + y * scale_y) for x, y in polygon]))
                else:
                    painter.drawRect(box)
                label = f"{index:03d} {region.label}" if self.recognized else f"{index:03d}"
                height = metrics.height() + 2
                # 标签始终以字框上边为锚点并限制在可视区域内，避免平移后把顶部字框的标签画到字框下方。
                top = max(viewport.top(), min(box.top() - height, viewport.bottom() - height))
                width = metrics.horizontalAdvance(label) + 8
                left = max(viewport.left(), min(box.left(), viewport.right() - width))
                tag = QRectF(left, top, width, height)
                painter.fillRect(tag, blue)
                painter.setPen(QColor("white"))
                painter.drawText(tag, Qt.AlignmentFlag.AlignCenter, label)


class AlgorithmAdjustmentPage(QWidget):
    """管理独立样图的三步试运行和算法参数保存。"""

    timing_log_path = Path(__file__).resolve().parent.parent / "logs" / "算法调整.log"

    def __init__(self, parent):
        super().__init__(parent)
        self.libraries = None
        self.temporary = None
        self.trial_worker = None
        self.active = None
        self.leave_callback = None
        self.sample = None
        self.sample_directory = None
        self.sample_files = []
        self.sample_index = -1
        self.cleaned = None
        self.regions = None
        self.recognized = None
        self.retired = set()
        self.dirty = set()
        self.pending_high_res = []
        self.stage_cache = {stage: {} for stage in STAGES}
        self.active_run = None
        self.controls, self.algorithms, self.panels = {}, {}, {}
        self.run_buttons, self.save_buttons, self.step_status, self.details = {}, {}, {}, {}
        self.original_view, self.result_view = ImageView("原图"), TrialResultView()
        self.views = (self.original_view, self.result_view)
        self.high_res_timer = QTimer(self, singleShot=True, interval=120)
        self.high_res_timer.timeout.connect(self._load_high_res)
        for view, peer in zip(self.views, reversed(self.views)):
            view.view_changed.connect(peer.set_view_state)
            view.zoomed_in.connect(self._queue_high_res)
            view.high_res_finished.connect(self._after_high_res)

        root = QVBoxLayout(self)
        toolbar = QHBoxLayout()
        toolbar.addWidget(heading("算法调整"))
        toolbar.addStretch()
        self.reset_button = button("重置视图", self.reset_views)
        root.addLayout(toolbar)
        self._build_save_panel(root)

        body = QHBoxLayout()
        settings = QWidget()
        settings.setStyleSheet(
            "QPushButton, QComboBox, QSpinBox, QDoubleSpinBox { min-height: 22px; }")
        settings_layout = QVBoxLayout(settings)
        settings_layout.setContentsMargins(0, 0, 6, 0)
        for stage in STAGES:
            settings_layout.addWidget(self._build_stage(stage))
        settings_layout.addStretch()
        scroll = QScrollArea()
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedWidth(300)
        scroll.setWidget(settings)
        body.addWidget(scroll)

        preview_area = QWidget()
        preview_layout = QVBoxLayout(preview_area)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_toolbar = QHBoxLayout()
        preview_toolbar.setContentsMargins(0, 0, 0, 0)

        self.choose_button = button("选择样图目录", self.choose_sample_directory)
        self.sample_path_label = QLabel("未选择样图目录")
        self.sample_path_label.setObjectName("muted")
        self.sample_path_label.setToolTip("样图目录")
        self.recursive_samples = QCheckBox("遍历子目录")
        self.recursive_samples.toggled.connect(self._sample_scope_changed)
        self.previous_sample_button = button("上一张", lambda: self._navigate_sample(-1))
        self.next_sample_button = button("下一张", lambda: self._navigate_sample(1))

        original_controls = QWidget()
        original_controls_layout = QHBoxLayout(original_controls)
        original_controls_layout.setContentsMargins(0, 0, 0, 0)
        original_controls_layout.addWidget(self.choose_button)
        original_controls_layout.addWidget(self.sample_path_label, 1)
        original_controls_layout.addWidget(self.recursive_samples)
        original_controls_layout.addWidget(self.previous_sample_button)
        original_controls_layout.addWidget(self.next_sample_button)

        result_controls = QWidget()
        result_controls_layout = QHBoxLayout(result_controls)
        result_controls_layout.setContentsMargins(0, 0, 0, 0)
        result_controls_layout.addStretch()
        result_controls_layout.addWidget(self.reset_button)
        result_controls_layout.addStretch()

        preview_toolbar.addWidget(original_controls, 1)
        preview_toolbar.addWidget(result_controls, 1)
        preview_layout.addLayout(preview_toolbar)

        self.original_title = QLabel("原图")
        self.result_title = QLabel("处理效果")
        preview_row = QHBoxLayout()
        preview_row.setContentsMargins(0, 0, 0, 0)
        original_frame, original_layout = card()
        original_layout.setContentsMargins(5, 5, 5, 5)
        original_layout.addWidget(self.original_title)
        original_layout.addWidget(self.original_view, 1)
        preview_row.addWidget(original_frame, 1)

        result_frame, result_layout = card()
        result_layout.setContentsMargins(5, 5, 5, 5)
        result_layout.addWidget(self.result_title)
        result_layout.addWidget(self.result_view, 1)
        preview_row.addWidget(result_frame, 1)
        preview_layout.addLayout(preview_row, 1)
        body.addWidget(preview_area, 1)
        root.addLayout(body, 1)
        self.status = QLabel("请先选择样图目录。", wordWrap=True)
        root.addWidget(self.status)
        progress_row = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.cancel_button = button("取消执行", self.cancel)
        progress_row.addWidget(self.progress, 1)
        progress_row.addWidget(self.cancel_button)
        root.addLayout(progress_row)
        self._refresh()

    def _build_stage(self, stage):
        panel, layout = card()
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(3)
        self.panels[stage] = panel
        title = QHBoxLayout()
        title.addWidget(heading(NAMES[stage]))
        title.addStretch()
        self.step_status[stage] = QLabel(objectName="muted")
        title.addWidget(self.step_status[stage])
        layout.addLayout(title)
        if stage != "ocr":
            combo = NoWheelComboBox()
            combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            self.algorithms[stage] = combo
            layout.addWidget(combo)
        form_panel = QWidget()
        form = QFormLayout(form_panel)
        form.setContentsMargins(0, 0, 0, 0)
        form.setVerticalSpacing(3)
        self.controls[stage] = {}
        if stage == "ocr":
            engine = NoWheelComboBox()
            for model_id, model in MODELS.items():
                engine.addItem(model.name, model_id)
            engine.setToolTip("PaddleOCR-VL-1.6 在本机逐字识别，耗时较长。")
            engine.currentIndexChanged.connect(lambda _: self._changed("ocr"))
            self.controls[stage]["ocr_model_id"] = engine
            layout.addWidget(engine)
        for key, label, description, options in PARAMETERS[stage]:
            if options is None:
                control = QCheckBox(label)
                signal = control.toggled
                form.addRow(control)
            elif isinstance(options[0], tuple):
                control = NoWheelComboBox()
                for display, value in options:
                    control.addItem(display, value)
                signal = control.currentIndexChanged
                form.addRow(label, control)
            else:
                minimum, maximum, increment = options
                if isinstance(minimum, int):
                    control = spin(minimum, maximum, minimum)
                else:
                    control = NoWheelDoubleSpinBox()
                    control.setDecimals(2)
                    control.setRange(minimum, maximum)
                control.setSingleStep(increment)
                signal = control.valueChanged
                form.addRow(label, control)
            control.setToolTip(description)
            self.controls[stage][key] = control
            signal.connect(lambda _, step=stage: self._changed(step))
        if stage != "ocr":
            self.algorithms[stage].currentIndexChanged.connect(lambda _: self._select_algorithm(stage))
        toggle = button(f"{NAMES[stage]}参数", lambda checked: self._expand(stage, checked))
        toggle.setObjectName("quiet")
        toggle.setCheckable(True)
        self.details[stage] = (toggle, form_panel)
        layout.addWidget(toggle)
        layout.addWidget(form_panel)
        form_panel.hide()
        actions = QHBoxLayout()
        run = button(ACTIONS[stage], lambda: self.run(stage), True)
        save = button(f"保存{NAMES[stage]}算法", lambda: self._show_save(stage))
        save.setObjectName("quiet")
        self.run_buttons[stage] = run
        self.save_buttons[stage] = save
        actions.addWidget(run, 1)
        actions.addWidget(save)
        layout.addLayout(actions)
        return panel

    def _expand(self, stage, expanded):
        for current, (toggle, form) in self.details.items():
            visible = current == stage and expanded
            toggle.setChecked(visible)
            form.setVisible(visible)

    def open(self, libraries):
        self.libraries = Path(libraries)
        for stage in self.algorithms:
            self._populate_algorithms(stage)
        self._expand("cleanup", True)
        self._refresh()

    def _populate_algorithms(self, stage, identity=None):
        combo = self.algorithms[stage]
        with QSignalBlocker(combo):
            combo.clear()
            for key, (name, _) in ALGORITHMS[stage].items():
                combo.addItem(name, key)
            combo.setCurrentIndex(max(0, combo.findData(identity)))
        self._select_algorithm(stage, changed=False)

    def _select_algorithm(self, stage, *, changed=True):
        params = algorithm_parameters(stage, self.algorithms[stage].currentData())
        targets = (stage, "ocr") if stage == "characters" else (stage,)
        for target in targets:
            for key, control in self.controls[target].items():
                if key not in params:
                    continue
                with QSignalBlocker(control):
                    if isinstance(control, NoWheelComboBox):
                        control.setCurrentIndex(max(0, control.findData(params[key])))
                    elif isinstance(control, QCheckBox):
                        control.setChecked(params[key])
                    else:
                        control.setValue(params[key])
        if changed:
            self._changed(stage)
            if self.save_panel.isVisible() and (
                    stage == self.save_stage.currentData()
                    or stage == "characters" and self.save_stage.currentData() == "ocr"):
                self._save_notice()

    def _parameters(self, stage):
        values = {}
        for key, control in self.controls[stage].items():
            if isinstance(control, NoWheelComboBox):
                values[key] = control.currentData()
            elif isinstance(control, QCheckBox):
                values[key] = control.isChecked()
            else:
                values[key] = control.value()
        return values

    @staticmethod
    def _file_signature(path):
        path = Path(path)
        try:
            stat = path.stat()
            return (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
        except OSError:
            return (str(path.resolve()), None, None)

    def _cache_key(self, stage, source, values):
        payload = {"stage": stage, "source": self._file_signature(source), "values": values}
        return json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)

    @staticmethod
    def _region_signature(regions):
        return tuple((region.x, region.y, region.width, region.height,
                      region.boundary_mode, repr(region.polygon)) for region in regions)

    def _is_cached_path(self, path):
        target = Path(path).resolve()
        return any(Path(item["path"]).resolve() == target
                   for item in self.stage_cache["cleanup"].values()
                   if Path(item["path"]).exists())

    def _clear_stage_cache(self):
        # 临时目录统一在离开页面时清理，避免切换图片时删除仍在高清加载的文件。
        self.stage_cache = {stage: {} for stage in STAGES}

    def _write_timing_log(self, status, detail=""):
        run = self.active_run
        self.active_run = None
        if run is None:
            return 0.0
        elapsed = time.perf_counter() - run["started"]
        record = {
            "时间": time.strftime("%Y-%m-%d %H:%M:%S"),
            "图片": str(run["source"]),
            "步骤": NAMES.get(run["stage"], "图片载入"),
            "算法": run.get("algorithm", ""),
            "耗时秒": round(elapsed, 3),
            "缓存复用": bool(run.get("cache_hit", False)),
            "状态": status,
            "说明": detail,
            "参数": run.get("parameters", {}),
        }
        try:
            self.timing_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.timing_log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except OSError:
            pass
        write_timing(record["步骤"], record["图片"], elapsed,
                     algorithm=record["算法"], status=status, detail=detail,
                     缓存复用=record["缓存复用"], 参数=record["参数"])
        return elapsed

    def _changed(self, stage):
        self._invalidate(stage)
        self.dirty.add(stage)
        self.status.setText(f"{NAMES[stage]}参数已修改，请重新点击「{ACTIONS[stage]}」。")
        self._refresh()

    def _invalidate(self, stage):
        self.recognized = None
        if stage != "ocr":
            self.regions = None
        if stage == "cleanup" and self.cleaned is not None:
            if not self._is_cached_path(self.cleaned):
                self.retired.add(self.cleaned)
            self.cleaned = None
            with QSignalBlocker(self.result_view):
                self.result_view.clear_image()
        self.result_view.show_regions(self.regions or [])
        self._clear_retired()

    def _refresh(self):
        busy = self.trial_worker is not None
        available = (self.sample is not None, self.cleaned is not None, bool(self.regions))
        completed = (self.cleaned is not None, self.regions is not None, self.recognized is not None)
        waiting = ("等待样图目录", "等待抠图", "等待分字")
        for stage, allowed, done, wait in zip(STAGES, available, completed, waiting):
            self.run_buttons[stage].setEnabled(allowed and not busy)
            self.step_status[stage].setText(
                "执行中" if self.active == stage else "已完成" if done else
                "待重新处理" if stage in self.dirty else "可执行" if allowed else wait)
            for control in self.controls[stage].values():
                control.setEnabled(not busy)
        for combo in self.algorithms.values():
            combo.setEnabled(not busy)
        self.choose_button.setEnabled(not busy)
        self.recursive_samples.setEnabled(not busy)
        for save_button in self.save_buttons.values():
            save_button.setEnabled(not busy)
        self.save_panel.setEnabled(not busy)
        self.reset_button.setEnabled(self.sample is not None)
        self.previous_sample_button.setEnabled(not busy and self.sample_index > 0)
        self.next_sample_button.setEnabled(
            not busy and 0 <= self.sample_index < len(self.sample_files) - 1)
        self.progress.setVisible(busy)
        self.cancel_button.setVisible(busy)
        self.result_title.setText("处理效果 · " + ("识别结果" if completed[2] else "单字边界" if completed[1]
                                                    else "去背景结果" if completed[0] else "暂无结果"))

    def choose_sample_directory(self):
        if self.trial_worker:
            return
        dialog = QFileDialog(self)
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        dialog.setWindowTitle("选择样图目录")
        dialog.setFileMode(QFileDialog.FileMode.Directory)
        dialog.setOption(QFileDialog.Option.ShowDirsOnly, True)
        dialog.setLabelText(QFileDialog.DialogLabel.Accept, "选择目录")
        dialog.setLabelText(QFileDialog.DialogLabel.Reject, "取消")
        dialog.setLabelText(QFileDialog.DialogLabel.LookIn, "目录")
        if dialog.exec() and dialog.selectedFiles():
            self.set_sample_directory(Path(dialog.selectedFiles()[0]))

    def _sample_scope_changed(self, checked):
        if self.trial_worker or self.sample_directory is None:
            return
        self._refresh_sample_files(keep_current=True)

    def _refresh_sample_files(self, keep_current=False):
        directory = self.sample_directory
        if directory is None or not directory.is_dir():
            self.sample_files = []
            self.sample_index = -1
            return
        current = self.sample
        iterator = directory.rglob("*") if self.recursive_samples.isChecked() else directory.iterdir()
        self.sample_files = sorted(
            (path for path in iterator if path.is_file() and path.suffix.casefold() in SUFFIXES),
            key=lambda path: (str(path.relative_to(directory)).casefold(), str(path)),
        )
        if not self.sample_files:
            self.sample_index = -1
            self._clear_sample_preview("样图目录中没有可读取的图片。")
            return
        if keep_current and current is not None:
            try:
                index = self.sample_files.index(current)
            except ValueError:
                index = 0
        else:
            index = 0
        self.load_sample(self.sample_files[index], index=index)

    def set_sample_directory(self, directory):
        if self.trial_worker:
            return
        directory = Path(directory)
        if not directory.is_dir():
            self._clear_sample_preview("所选路径不是有效目录。")
            return
        self.sample_directory = directory
        self.sample_path_label.setText(str(directory))
        self.sample_path_label.setToolTip(str(directory))
        self._refresh_sample_files()

    def _clear_sample_preview(self, message):
        self._invalidate("cleanup")
        self.original_view.clear_image()
        self.sample = None
        self.sample_index = -1
        self.dirty.clear()
        self.status.setText(message)
        self._refresh()

    def _navigate_sample(self, offset):
        if self.trial_worker or not self.sample_files:
            return
        index = self.sample_index + offset
        if 0 <= index < len(self.sample_files):
            self.load_sample(self.sample_files[index], index=index)

    def load_sample(self, path, *, index=None):
        if self.trial_worker:
            return
        path = Path(path)
        if self.sample is not None and path.resolve() != Path(self.sample).resolve():
            self._clear_stage_cache()
        if index is None:
            self.sample_directory = path.parent
            self.sample_files = [path]
            self.sample_index = 0
            self.sample_path_label.setText(str(path.parent))
            self.sample_path_label.setToolTip(str(path.parent))
        else:
            self.sample_index = index
        self._invalidate("cleanup")
        self.original_view.clear_image()
        self.sample = None
        self.dirty.clear()

        def job(task):
            task.report(5, "正在读取样图")
            return path, load_preview(path)

        self._start("sample", job, source=path, algorithm_name="图片载入")

    def run(self, stage):
        if (self.trial_worker or not self.sample or (stage != "cleanup" and not self.cleaned)
                or (stage == "ocr" and not self.regions)):
            return

        source = Path(self.sample)
        params = self._parameters(stage)
        algorithm_id = self.algorithms[stage].currentData() if stage != "ocr" else None
        algorithm_name = (algorithm_info(stage, algorithm_id)[0]
                          if algorithm_id else model_info(params.get("ocr_model_id", DEFAULT_MODEL)).name)
        cache_values = {"algorithm": algorithm_id, **params}
        if stage == "ocr":
            cache_values["characters_algorithm"] = self.algorithms["characters"].currentData()
            cache_values["regions"] = self._region_signature(self.regions)
        cache_key = self._cache_key(stage, source if stage == "cleanup" else self.cleaned, cache_values)
        cached = self.stage_cache[stage].get(cache_key)
        if cached and ((stage == "cleanup" and Path(cached["path"]).is_file())
                       or stage != "cleanup"):
            self._invalidate(stage)

            def cached_job(task):
                task.report(95, f"正在复用{NAMES[stage]}缓存结果")
                if stage == "cleanup":
                    cached_path = Path(cached["path"])
                    return cached_path, load_preview(cached_path, alpha=True)
                return deepcopy(cached["result"])

            self._start(stage, cached_job, source=source, algorithm_name=algorithm_name,
                        parameters=params, cache_key=cache_key, cache_hit=True)
            return

        self._invalidate(stage)
        if stage == "cleanup":
            if self.temporary is None:
                self.temporary = TemporaryDirectory(prefix="imagelab-algorithm-")
            output = Path(self.temporary.name) / (
                "抠图-" + hashlib.sha1(cache_key.encode("utf-8")).hexdigest()[:12])
            implementation = algorithm(stage, algorithm_id)

            def job(task):
                result = implementation.process_image(
                    source, output, params["image_type"], params["mode"], params["keep_faint"],
                    params=params, generate_preview=False, output_format="png", progress_callback=task.report)
                cleaned = output / result["enhanced"]
                return cleaned, load_preview(cleaned, alpha=True)
        else:
            path = self.cleaned
            implementation = algorithm("characters", self.algorithms["characters"].currentData())
            regions = deepcopy(self.regions) if stage == "ocr" else None

            def job(task):
                task.report(2, "正在读取去背景样图")
                with read_text_image(path) as image:
                    if stage == "characters":
                        task.report(15, "正在划分单字")
                        return segment_page_regions(image, params["reading_order"], implementation, params) or []
                    recognize_with_model(image, regions, params["ocr_threshold"], task.report,
                                         model_id=params.get("ocr_model_id", DEFAULT_MODEL),
                                         default_recognize=implementation.recognize_regions)
                    return regions
        self._start(stage, job, source=source, algorithm_name=algorithm_name,
                    parameters=params, cache_key=cache_key)

    def _start(self, stage, job, *, source=None, algorithm_name="", parameters=None,
               cache_key=None, cache_hit=False):
        self.save_panel.hide()
        self.active = stage
        self.active_run = {
            "stage": stage,
            "source": Path(source) if source is not None else Path(""),
            "started": time.perf_counter(),
            "algorithm": algorithm_name,
            "parameters": deepcopy(parameters or {}),
            "cache_key": cache_key,
            "cache_hit": cache_hit,
        }
        worker = self.trial_worker = CharacterTask(job, self)
        worker.progress.connect(self._progress)
        worker.completed.connect(self._completed)
        worker.failed.connect(self._failed)
        worker.finished.connect(self._finished)
        worker.finished.connect(worker.deleteLater)
        self.progress.setValue(0)
        self.cancel_button.setEnabled(True)
        self.status.setText("正在读取样图……" if stage == "sample" else f"正在执行「{ACTIONS[stage]}」……")
        self._refresh()
        worker.start()

    def _progress(self, value, message):
        self.progress.setValue(value)
        self.status.setText(message)

    def _completed(self, result):
        if self.trial_worker.isInterruptionRequested():
            elapsed = self._write_timing_log("已取消执行")
            self.status.setText(f"已取消执行，已耗时 {elapsed:.2f} 秒。")
            return
        stage = self.active
        run = self.active_run
        elapsed = self._write_timing_log("完成")
        if stage in ("sample", "cleanup"):
            path, (image, size, dpi) = result
            view = self.original_view if stage == "sample" else self.result_view
            zoom, pan = self.original_view.zoom, QPointF(self.original_view.pan)
            with QSignalBlocker(view):
                view.set_preview_image(image, path)
                view.set_coordinate_size(*size, dpi)
            if stage == "sample":
                self.sample = path
                self.reset_views()
                position = f"第 {self.sample_index + 1} / {len(self.sample_files)} 张" \
                    if self.sample_index >= 0 else ""
                relative = path.relative_to(self.sample_directory) \
                    if self.sample_directory and path.is_relative_to(self.sample_directory) else path.name
                self.status.setText(f"已载入样图「{relative}」{position}，载入耗时 {elapsed:.2f} 秒，"
                                    "请点击「去除背景」。")
            else:
                self.cleaned = path
                if run and run.get("cache_key") and not run.get("cache_hit"):
                    self.stage_cache["cleanup"][run["cache_key"]] = {"path": str(path)}
                view.set_view_state(zoom, pan)
                self._queue_high_res()
                self.status.setText(f"去背景已完成，耗时 {elapsed:.2f} 秒，可以划分单字。")
        elif stage == "characters":
            self.regions = result
            if run and run.get("cache_key") and not run.get("cache_hit"):
                self.stage_cache["characters"][run["cache_key"]] = {"result": deepcopy(result)}
            self.result_view.show_regions(result)
            self.status.setText(f"已划分 {len(result)} 个字，可以识别文字。" if result
                                else "未找到单字，请调整分字参数后重试。")
            self.status.setText(f"{self.status.text()} 耗时 {elapsed:.2f} 秒。")
        else:
            self.recognized = result
            if run and run.get("cache_key") and not run.get("cache_hit"):
                self.stage_cache["ocr"][run["cache_key"]] = {"result": deepcopy(result)}
            self.result_view.show_regions(result, recognized=True)
            recognized = sum(region.label != "未识别" for region in result)
            pending = sum(region.status == "待校对" for region in result)
            self.status.setText(f"识别完成。共 {len(result)} 字，{recognized} 字有识别结果，"
                                f"{pending} 字待校对，耗时 {elapsed:.2f} 秒。")
        self.dirty.discard(stage)

    def _failed(self, error):
        elapsed = self._write_timing_log("失败", str(error))
        status = (f"已取消执行，已耗时 {elapsed:.2f} 秒。"
                  if self.trial_worker.isInterruptionRequested()
                  else f"执行失败，耗时 {elapsed:.2f} 秒。{error}")
        self.status.setText(status)

    def _finished(self):
        self.trial_worker = None
        self.active = None
        self._refresh()
        if self.leave_callback:
            self.leave_callback()

    def cancel(self):
        if self.trial_worker:
            self.trial_worker.requestInterruption()
            self.cancel_button.setEnabled(False)
            self.status.setText("正在取消，等待当前计算结束……")

    def reset_views(self):
        if not self.sample:
            return
        scale = min(view.fit_scale() for view in self.views if not view.pixmap.isNull())
        with QSignalBlocker(self.original_view):
            self.original_view.reset_view(scale)
        self.result_view.set_view_state(self.original_view.zoom, self.original_view.pan)
        self._queue_high_res()

    def _queue_high_res(self):
        self.pending_high_res = list(self.views)
        self.high_res_timer.start()

    def _load_high_res(self):
        if self.high_res_timer.isActive() or any(view._loaders for view in self.views):
            return
        while self.pending_high_res:
            if self.pending_high_res.pop(0).request_high_res():
                return

    def _after_high_res(self):
        self._clear_retired()
        if self.leave_callback:
            self.leave_callback()
        else:
            self._load_high_res()

    def _clear_retired(self):
        if self.trial_worker or self.result_view._loaders:
            return
        for path in tuple(self.retired):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                continue
            self.retired.remove(path)

    def leave(self, callback):
        self.pending_high_res.clear()
        self.high_res_timer.stop()
        if self.trial_worker or any(view._loaders for view in self.views):
            self.leave_callback = callback
            self.cancel()
            return False
        self.leave_callback = None
        self._invalidate("cleanup")
        self.original_view.clear_image()
        self.sample = None
        self.sample_directory = None
        self.sample_files = []
        self.sample_index = -1
        self.sample_path_label.setText("未选择样图目录")
        self.sample_path_label.setToolTip("样图目录")
        self.dirty.clear()
        self.save_panel.hide()
        if self.temporary:
            self.temporary.cleanup()
            self.temporary = None
        self.stage_cache = {stage: {} for stage in STAGES}
        self.active_run = None
        self.retired.clear()
        self.status.setText("请先选择样图目录。")
        self._refresh()
        return True

    def _build_save_panel(self, root):
        self.save_panel, layout = card()
        row = QHBoxLayout()
        self.save_stage = NoWheelComboBox()
        self.save_stage.addItem("抠图算法", "cleanup")
        self.save_stage.addItem("分字算法", "characters")
        self.save_stage.addItem("文字识别算法", "ocr")
        self.save_stage.currentIndexChanged.connect(self._save_notice)
        row.addWidget(QLabel("保存对象"))
        row.addWidget(self.save_stage)
        row.addStretch()
        row.addWidget(button("更新当前算法", lambda: self._save_algorithm(False)))
        row.addWidget(button("另存为新算法", self._show_copy))
        row.addWidget(button("取消", self.save_panel.hide))
        layout.addLayout(row)
        self.save_notice = QLabel(wordWrap=True)
        layout.addWidget(self.save_notice)
        self.copy_row = QWidget()
        fields = QHBoxLayout(self.copy_row)
        fields.setContentsMargins(0, 0, 0, 0)
        self.copy_name = QLineEdit()
        self.copy_name.setPlaceholderText("新算法名称")
        fields.addWidget(self.copy_name, 1)
        fields.addWidget(button("确定另存", lambda: self._save_algorithm(True)))
        layout.addWidget(self.copy_row)
        self.save_panel.hide()
        root.addWidget(self.save_panel)

    def _show_save(self, stage=None):
        if stage is not None:
            with QSignalBlocker(self.save_stage):
                self.save_stage.setCurrentIndex(max(0, self.save_stage.findData(stage)))
        self.copy_row.hide()
        self._save_notice()
        self.save_panel.show()

    def _show_copy(self):
        if not self.trial_worker:
            self.copy_name.clear()
            self.copy_row.show()
            self.copy_name.setFocus()

    def _save_notice(self):
        stage = self.save_stage.currentData()
        target_stage = "characters" if stage == "ocr" else stage
        identity = self.algorithms[target_stage].currentData()
        if not identity:
            self.save_notice.setText("请先打开算法调整页面并选择对应算法。")
            return
        name = algorithm_info(target_stage, identity)[0]
        users = algorithm_users(self.libraries, target_stage, identity)
        if users:
            if stage == "cleanup":
                action = "保存后可能需要重新执行原图初始化。"
            elif stage == "characters":
                action = "保存后可能需要重新执行单字提取。"
            else:
                action = "保存后可能需要重新执行文字识别。"
            self.save_notice.setText(f"「{name}」使用中的字库 {'、'.join(users)}。{action}")
        else:
            label = NAMES[stage]
            self.save_notice.setText(f"目前没有字库使用「{name}」的{label}设置。")

    def _save_algorithm(self, copy):
        if self.trial_worker:
            return
        stage = self.save_stage.currentData()
        target_stage = "characters" if stage == "ocr" else stage
        identity = self.algorithms[target_stage].currentData()
        if not identity:
            self.save_notice.setText("请先打开算法调整页面并选择对应算法。")
            return
        params = {**algorithm_parameters(target_stage, identity)}
        if stage == "ocr":
            params.update(self._parameters("ocr"))
        else:
            params.update(self._parameters(stage))
        if stage == "characters":
            params.update(self._parameters("ocr"))
        try:
            if copy:
                identity = register_algorithm(target_stage, self.copy_name.text(), identity, params)
                self._populate_algorithms(target_stage, identity)
            else:
                save_algorithm_parameters(target_stage, identity, params)
        except (OSError, ValueError) as exc:
            self.save_notice.setText(f"保存失败。{exc}")
            return
        self.save_panel.hide()
        self.status.setText(f"已保存「{algorithm_info(target_stage, identity)[0]}」的{NAMES[stage]}参数。")
