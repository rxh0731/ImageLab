"""字库重复字形检查工作台。"""
from pathlib import Path
from PIL import Image
from PySide6.QtCore import QSignalBlocker,QSize,Qt
from PySide6.QtGui import QIcon,QImage,QPixmap
from PySide6.QtWidgets import QAbstractItemView,QCheckBox,QHBoxLayout,QLabel,QListWidget,QListWidgetItem,QSplitter,QVBoxLayout,QWidget
from .character_workspace import CharacterTask
from .duplicate_matching import DuplicateScanCache, scan_duplicate_groups
from .layout_widgets import TaskProgressLine
from .library_project import write_json
from .library_ui import button,card

class DuplicateReviewStage(QWidget):
    """检查完全相同或仅有微小差异的复制字形并交由用户确认。"""
    def __init__(self,window):
        super().__init__(window); self.window=window; self.project=None; self.task=None; self.groups=[]; self.group_index=0; self.decisions={}; self._build_ui()
        self.label_corrections = {}
        self.scan_cache = DuplicateScanCache()
        self._position_restore = None

    def set_position_restore(self, state):
        self._position_restore = state if isinstance(state, dict) else None

    def capture_position(self):
        group = self._current_group()
        item = self.candidate_list.currentItem()
        return {"digest": group['digest'] if group else "", "index": self.group_index,
                "selected": item.data(Qt.ItemDataRole.UserRole) if item else "",
                "same_name": self.same_name_only.isChecked(), "pending": self.pending_only.isChecked(),
                "scroll": self.group_list.verticalScrollBar().value(),
                "candidate_scroll": self.candidate_list.verticalScrollBar().value()}

    def _restore_position_after_scan(self):
        from .workspace_position import position_index, restore_scroll
        state, self._position_restore = self._position_restore, None
        if not state:
            return
        with QSignalBlocker(self.same_name_only), QSignalBlocker(self.pending_only):
            self.same_name_only.setChecked(bool(state.get("same_name", False)))
            self.pending_only.setChecked(bool(state.get("pending", True)))
        visible = self._visible_groups()
        self.group_index = next((i for i, group in enumerate(visible) if group['digest'] == state.get("digest")),
                                position_index(state.get("index"), len(visible)))
        self._filter_groups()
        for row in range(self.candidate_list.count()):
            if self.candidate_list.item(row).data(Qt.ItemDataRole.UserRole) == state.get("selected"):
                self.candidate_list.setCurrentRow(row)
                break
        restore_scroll(self.group_list, state.get("scroll", 0))
        restore_scroll(self.candidate_list, state.get("candidate_scroll", 0))
    def _build_ui(self):
        root=QVBoxLayout(self); root.setContentsMargins(8,6,8,8)
        body=self.body=QSplitter(Qt.Orientation.Horizontal)
        lf,left=card(); lf.setMinimumWidth(220); lf.setMaximumWidth(290); left.addWidget(QLabel('检查设置',objectName='libraryHeading')); left.addWidget(QLabel('忽略四周透明留白，对齐后比较原始像素。少量去杂差异列为待确认。',objectName='muted',wordWrap=True)); self.summary=QLabel(wordWrap=True); left.addWidget(self.summary)
        self.same_name_only=QCheckBox('只显示文字名称一致的重复组'); self.same_name_only.toggled.connect(self._filter_groups); left.addWidget(self.same_name_only)
        self.pending_only=QCheckBox('只显示未确认组'); self.pending_only.setChecked(True); self.pending_only.toggled.connect(self._filter_groups); left.addWidget(self.pending_only); left.addWidget(QLabel('重复组列表',objectName='libraryHeading')); self.group_list=QListWidget(); self.group_list.currentRowChanged.connect(self._select_group); left.addWidget(self.group_list,1); self.scan_button=button('重新扫描已修改图片',self.scan); left.addWidget(self.scan_button); left.addWidget(button('导出重复检查报告',self.export_report)); body.addWidget(lf)
        cf,center=card(); top=QHBoxLayout(); top.addWidget(QLabel('重复字形候选',objectName='libraryHeading')); top.addStretch(); self.group_label=QLabel(objectName='muted'); top.addWidget(self.group_label); center.addLayout(top); self.compare_note=QLabel(wordWrap=True); self.compare_note.setObjectName('muted'); center.addWidget(self.compare_note); self.candidate_list=QListWidget(); self.candidate_list.setViewMode(QListWidget.ViewMode.IconMode); self.candidate_list.setResizeMode(QListWidget.ResizeMode.Adjust); self.candidate_list.setMovement(QListWidget.Movement.Static); self.candidate_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection); self.candidate_list.setIconSize(QSize(116,116)); self.candidate_list.setGridSize(QSize(150,160)); self.candidate_list.currentRowChanged.connect(self._select_candidate); center.addWidget(self.candidate_list,1); center.addWidget(QLabel('蓝色边框为当前保留图片，橙色边框为重复候选。',objectName='muted')); body.addWidget(cf)
        rf,right=card(); rf.setMinimumWidth(245); rf.setMaximumWidth(310); self.detail_title=QLabel(objectName='libraryHeading'); right.addWidget(self.detail_title); self.detail=QLabel(wordWrap=True); right.addWidget(self.detail); right.addWidget(QLabel('保留图片',objectName='libraryHeading')); self.keep_list=QListWidget(); self.keep_list.setMaximumHeight(150); self.keep_list.currentRowChanged.connect(self._select_candidate); right.addWidget(self.keep_list); right.addWidget(button('确认本组只保留一张',self.confirm_group,True)); right.addWidget(button('本组全部保留',self.keep_all)); right.addWidget(button('标记为不同字形',self.mark_different)); right.addStretch(); body.addWidget(rf); root.addWidget(body,1)
        footer=QHBoxLayout(); footer.addStretch(1); self.previous=button('上一组',lambda:self._move_group(-1)); self.next=button('下一组',lambda:self._move_group(1)); footer.addWidget(self.previous); footer.addWidget(self.next)
        self.continue_button = button('完成检查，进入字形统一', self.open_coordination, True)
        footer.addWidget(self.continue_button)
        root.addLayout(footer)
        self.cancel_scan = button('取消检查', self._cancel_scan)
        self.cancel_scan.hide()
        self.progress = TaskProgressLine('', self.cancel_scan)
        self.status = self.progress.message
        root.addWidget(self.progress)

    def load(self, project):
        self.project = project
        self.groups, self.group_index = [], 0
        self._filter_groups()
        self.scan()
    def _decision_path(self): return self.project.metadata/'重复字形检查.json'
    def scan(self):
        if self.task or not self.project:return
        project=self.project

        def job(task):
            glyphs, issues = [], []
            decisions = project.duplicate_decisions()
            for index, glyph in enumerate(project.glyphs(issues)):
                if index % 32 == 0:
                    task.report(0, f'正在整理待检查字形 · 已找到 {index+1} 张')
                glyphs.append(glyph)
            corrections = project.glyph_label_corrections()
            groups, failed = scan_duplicate_groups(glyphs, task.report, cache=self.scan_cache)
            return {'groups': groups, 'corrections': corrections, 'issues': issues, 'failed': failed,
                    'decisions': decisions}

        self.body.setEnabled(False)
        self.continue_button.setEnabled(False)
        self.cancel_scan.setEnabled(True)
        self.cancel_scan.show()
        self.status.setToolTip('')
        self._show_progress(0, '正在整理待检查字形…')
        self.progress.bar.show()
        worker = self.task = CharacterTask(job, self)
        worker.progress.connect(self._show_progress, Qt.ConnectionType.QueuedConnection)
        worker.completed.connect(self._finish_scan, Qt.ConnectionType.QueuedConnection)
        worker.failed.connect(self._scan_failed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _show_progress(self, value, message):
        self.progress.bar.setValue(value)
        self.status.setText(message)

    def _cancel_scan(self):
        if self.task:
            self.task.requestInterruption()
            self.cancel_scan.setEnabled(False)

    def _scan_failed(self, message):
        self._finish_scan({'error': message})

    def _finish_scan(self, result):
        self.task.wait()
        self.task = None
        self.progress.bar.hide()
        self.cancel_scan.hide()
        self.body.setEnabled(True)
        self.continue_button.setEnabled(True)
        if result.get('cancelled'): self.status.setText('检查已取消'); return
        if result.get('error'): self.status.setText(f'检查失败 · {result["error"]}'); return
        self.label_corrections = result['corrections']
        self.decisions = result['decisions']
        self.groups=result['groups']; self.group_index=0; self._filter_groups()
        self._restore_position_after_scan()
        message = f'检查完成 · 找到 {len(self.groups)} 组候选'
        count = len(result['issues']) + result['failed']
        if count:
            message += f' · {count} 项来源或图片无法读取'
            if result['issues']:
                message += f' · {result["issues"][0]}'
        self.status.setText(message)
        if result['issues']:
            self.status.setToolTip('\n'.join([message, *result['issues']]))

    def _decision_state(self, group):
        decision = self.decisions.get(group['digest'])
        if not decision:
            return '待确认'
        members = [entry['uid'] for entry in group['entries']]
        if group['near']:
            stamps = {entry['uid']: entry['source_stamp'] for entry in group['entries']}
            if stamps != {uid: source['stamp'] for uid, source in decision.get('near_sources', {}).items()}:
                return '待复核'
        if self.project.duplicate_decision_current(decision, self.label_corrections, members):
            return '已确认'
        return '待复核'
    def _visible_groups(self):
        groups=self.groups
        if self.same_name_only.isChecked(): groups=[g for g in groups if len(g['labels'])==1]
        if self.pending_only.isChecked(): groups=[g for g in groups if self._decision_state(g) != '已确认']
        return groups
    def _filter_groups(self):
        visible=self._visible_groups(); self.group_list.blockSignals(True); self.group_list.clear()
        for g in visible:
            label = '、'.join(g['labels'])
            kind = '微小差异' if g['near'] else '完全一致'
            item = QListWidgetItem(f'{label} · {len(g["entries"])} 张 · {kind} · {self._decision_state(g)}')
            item.setData(Qt.ItemDataRole.UserRole, g['digest'])
            self.group_list.addItem(item)
        self.group_list.blockSignals(False); self.group_index=min(self.group_index,max(0,len(visible)-1));
        if visible:self.group_list.setCurrentRow(self.group_index)
        else:self._clear_group()
        self.summary.setText(f'查重候选 {len(self.groups)} 组\n当前显示 {len(visible)} 组')
    def _select_group(self,row):
        visible=self._visible_groups()
        if not 0<=row<len(visible): self._clear_group(); return
        self.group_index=row; self._show_group(visible[row])
    def _show_group(self,g):
        entries=g['entries']; decision=self.decisions.get(g['digest'],{}); keep_uid=decision.get('keep_uid',entries[0]['uid']); self.candidate_list.blockSignals(True); self.keep_list.blockSignals(True); self.candidate_list.clear(); self.keep_list.clear()
        for e in entries:
            item=QListWidgetItem(f'{e["label"]}\n{Path(e["path"]).stem}'); item.setData(Qt.ItemDataRole.UserRole,e['uid']); item.setToolTip(f'{e["page"]} · 第 {e["sequence"]} 字\n{e["path"]}'); item.setIcon(self._thumbnail(Path(e['path']))); self.candidate_list.addItem(item); k=QListWidgetItem(f'{e["page"]} · 第 {e["sequence"]} 字 · {e["label"]}'); k.setData(Qt.ItemDataRole.UserRole,e['uid']); self.keep_list.addItem(k)
        self.candidate_list.blockSignals(False)
        self.keep_list.blockSignals(False)
        selected = next((i for i, e in enumerate(entries) if e['uid'] == keep_uid), 0)
        self.candidate_list.setCurrentRow(selected)
        self.keep_list.setCurrentRow(selected)
        same = len(g['labels']) == 1
        self.group_label.setText(f'{self.group_index+1} / {len(self._visible_groups())} · {"名称一致" if same else "名称不一致"}')
        self.detail_title.setText(f'重复组 · {"、".join(g["labels"])}')
        kind = '对齐后仅有微小差异' if g['near'] else '完全一致'
        self.detail.setText(f'像素比较：{kind}\n图片数量：{len(entries)} 张\n文字名称：{"一致" if same else "不一致"}')
        note = ('笔画像素高度一致，请核对少量差异是否来自去杂或修整。' if g['near']
                else '去除四周透明区后，像素完全一致。')
        if not same:
            note += ' 本组文字名称不同，请同时核对文字。'
        self.compare_note.setText(note)
        self.status.setText(self._decision_state(g))
        self.previous.setEnabled(self.group_index > 0)
        self.next.setEnabled(self.group_index + 1 < len(self._visible_groups()))
    def _thumbnail(self,path):
        try:
            with Image.open(path) as source:
                image=source.convert('RGBA'); alpha=image.getchannel('A'); box=alpha.getbbox(); alpha.close();
                if box: cropped=image.crop(box); image.close(); image=cropped
                image.thumbnail((116,116),Image.Resampling.LANCZOS); bg=Image.new('RGB',image.size,'white'); bg.paste(image,mask=image.getchannel('A')); raw=bg.tobytes(); result=QPixmap.fromImage(QImage(raw,bg.width,bg.height,bg.width*3,QImage.Format.Format_RGB888).copy()); bg.close(); image.close(); return QIcon(result)
        except (OSError,ValueError): return QIcon()
    def _select_candidate(self,row):
        if row<0:return
        with QSignalBlocker(self.candidate_list),QSignalBlocker(self.keep_list): self.candidate_list.setCurrentRow(row); self.keep_list.setCurrentRow(row)
    def confirm_group(self):
        g=self._current_group()
        if not g:return
        keep_uid = g['entries'][max(0, self.keep_list.currentRow())]['uid']
        self._record_decision(g, 'confirmed', keep_uid)
    def keep_all(self):
        g=self._current_group()
        if g:
            self._record_decision(g, 'keep_all')

    def _record_decision(self, group, status, keep_uid=None):
        members = [entry['uid'] for entry in group['entries']]
        decision = {
            'status': status, 'keep_uid': keep_uid,
            'excluded_uids': [uid for uid in members if uid != keep_uid] if keep_uid is not None else [],
            'label_revisions': {uid: self.label_corrections.get(uid, {}).get('revision') for uid in members},
        }
        if group['near']:
            decision['near_sources'] = {
                entry['uid']: {'path': Path(entry['path']).relative_to(self.project.characters).as_posix(),
                               'stamp': entry['source_stamp']} for entry in group['entries']
            }
        decisions = self.decisions.copy()
        decisions.pop(group['digest'], None)
        decisions[group['digest']] = decision
        try:
            if self.project.duplicate_decisions() != self.decisions:
                raise ValueError('查重记录已改变，请重新扫描后再保存。')
            write_json(self._decision_path(), {'version': 1, 'groups': decisions})
        except (OSError, ValueError) as exc:
            self.status.setText(f'无法保存查重决定 · {exc}')
            return
        self.decisions = decisions
        self._filter_groups()
    def mark_different(self): self.keep_all()
    def _current_group(self):
        v=self._visible_groups(); return v[self.group_index] if 0<=self.group_index<len(v) else None
    def _move_group(self,offset): self.group_index=max(0,min(len(self._visible_groups())-1,self.group_index+offset)); self.group_list.setCurrentRow(self.group_index)
    def _clear_group(self): self.candidate_list.clear(); self.keep_list.clear(); self.group_label.clear(); self.detail_title.setText('请选择重复组'); self.detail.clear(); self.compare_note.clear(); self.previous.setEnabled(False); self.next.setEnabled(False)
    def export_report(self):
        if self.project: write_json(self.project.metadata/'重复字形检查报告.json',{'version':1,'groups':self.groups,'decisions':self.decisions}); self.status.setText('重复检查报告已保存')
    def open_coordination(self):
        if self.project:self.window.open_library_stage(self.project,2)
    def shutdown(self):
        if self.task and self.task.isRunning(): self.task.requestInterruption(); self.task.wait()
