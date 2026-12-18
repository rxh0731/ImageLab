"""字形比较画布与变换手柄。"""
from math import atan2, cos, pi, sin

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF, QTransform
from PySide6.QtWidgets import QGridLayout, QSizePolicy, QWidget

from .library_render import valid_coordination_quad


def drag_quad(quad, handle, start, end, ctrl, shift, alt):
    """按修饰键与手柄改变同一组控制点。"""
    delta = end - start
    center = quad.mean(axis=0)
    if handle is None:
        if shift:
            delta[np.argmin(abs(delta))] = 0
        return quad + delta
    if handle == 8:
        a, b = start-center, end-center
        angle = atan2(b[1], b[0]) - atan2(a[1], a[0])
        if shift:
            edge = quad[1] - quad[0]
            before = atan2(edge[1], edge[0])
            angle = round((before+angle)/(pi/12))*(pi/12)-before
        return (quad-center) @ [[cos(angle), sin(angle)], [-sin(angle), cos(angle)]] + center
    points = quad.copy()
    if handle < 4:
        if ctrl:
            points[handle] += delta
            return points
        anchor = center if alt else quad[(handle+2)%4]
        axis = quad[handle] - anchor
        scale = np.clip(1+np.dot(delta, axis)/np.dot(axis, axis), .05, 20)
        return anchor + (quad-anchor)*scale
    i = handle-4
    j = (i+1)%4
    edge = quad[j] - quad[i]
    edge /= np.linalg.norm(edge)
    normal = np.array([edge[1], -edge[0]])
    if ctrl:
        points[[i, j]] += np.dot(delta, edge)*edge
    elif shift:
        anchor = center if alt else (quad[(i+2)%4]+quad[(i+3)%4])/2
        distance = np.dot((quad[i]+quad[j])/2-anchor, normal)
        scale = np.clip(1+np.dot(delta, normal)/max(1e-6,distance), .05, 20)
        return anchor + (quad-anchor)*scale
    else:
        points[[i, j]] += np.dot(delta, normal)*normal
    return points


class GlyphWall(QWidget):
    """平移整个比较区，不改变字形。"""

    COLUMNS, ROWS = 8, 3

    def __init__(self):
        super().__init__(objectName="glyphWall")
        self.inner = QWidget(self)
        self.grid = QGridLayout(self.inner)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(7)
        for i in range(self.COLUMNS):
            self.grid.setColumnStretch(i, 1)
        for i in range(self.ROWS):
            self.grid.setRowStretch(i, 1)
        cell_w, cell_h = GlyphCell.MINIMUM_SIZE
        gap = self.grid.spacing()
        self.setMinimumSize(self.COLUMNS * cell_w + (self.COLUMNS - 1) * gap,
                            self.ROWS * cell_h + (self.ROWS - 1) * gap)
        self.pan = QPointF()

    def set_pan(self, point):
        self.pan = QPointF(np.clip(point.x(), -self.width()/3, self.width()/3),
                           np.clip(point.y(), -self.height()/3, self.height()/3))
        self.inner.setGeometry(round(self.pan.x()), round(self.pan.y()), self.width(), self.height())

    def resizeEvent(self, event):
        self.set_pan(self.pan)
        super().resizeEvent(event)


class GlyphCell(QWidget):
    """用和保存端一致的四边形实时绘制字形。"""

    MINIMUM_SIZE = (70, 74)

    def __init__(self, stage, glyph):
        super().__init__()
        self.stage = stage
        self.image = QImage()
        self.error = ""
        self.drag = None
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setMinimumSize(*self.MINIMUM_SIZE)
        self.set_glyph(glyph)

    def set_glyph(self, glyph):
        self.glyph = glyph
        self.setToolTip(f"{glyph.label} · {glyph.path.name}")
        self.setAccessibleName(f"{glyph.label}，{glyph.path.name}")
        self.update()

    def frame(self, quad=None):
        bounds = np.asarray(self.stage.grid_size)*.6
        if quad is None:
            quad = self.stage.quad(self.glyph)
        # 越界时只扩大本卡片的预览范围，不改变其他字形的显示比例。
        extent = bounds if quad is None else np.maximum(bounds, np.abs(quad).max(axis=0))
        unit = min(max(1,self.width()-12)/(extent[0]*2), max(1,self.height()-50)/(extent[1]*2))
        return np.array([self.width()/2, (self.height()-21)/2]), unit, bounds

    @staticmethod
    def point(xy):
        return QPointF(*map(float, xy))

    def screen_points(self, quad, center, unit):
        corners = quad*unit+center
        mid = (corners+np.roll(corners,-1,axis=0))/2
        normal = mid[0]-corners.mean(axis=0)
        turn = mid[0]+normal*(11/max(np.linalg.norm(normal),1e-6))
        return [self.point(p) for p in [*corners,*mid,turn]]

    def paintEvent(self, event):
        active = self.stage.current == self.glyph
        quad = self.drag.get("preview") if self.drag and "preview" in self.drag else self.stage.quad(self.glyph)
        center, unit, bounds = self.drag["frame"] if self.drag and "frame" in self.drag else self.frame(quad)
        gx, gy = self.stage.grid_size
        x, y = center
        paper = QRectF(x-bounds[0]*unit, y-bounds[1]*unit, *(bounds*2*unit))
        square = QRectF(x-gx*unit/2,y-gy*unit/2,gx*unit,gy*unit)
        with QPainter(self) as p:
            p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
            p.setPen(QPen(QColor("#75b9ee" if active else "#40505f"),1))
            p.setBrush(QColor("#2b4358" if active else "#202c36"))
            p.drawRoundedRect(QRectF(self.rect()).adjusted(.5,.5,-.5,-.5),4,4)
            p.fillRect(paper,QColor("#ebe4d6"))
            p.setPen(QPen(QColor("#bc9190"),1))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(square)
            p.setPen(QPen(QColor("#bc9190"),1,Qt.PenStyle.DashLine))
            p.drawLine(QPointF(square.left(),y),QPointF(square.right(),y))
            p.drawLine(QPointF(x,square.top()),QPointF(x,square.bottom()))
            if quad is not None and not self.image.isNull():
                points = self.screen_points(quad,center,unit)
                w,h = self.image.width(),self.image.height()
                source = QPolygonF([QPointF(0,0),QPointF(w,0),QPointF(w,h),QPointF(0,h)])
                target = QPolygonF(points[:4])
                p.save()
                p.setClipRect(QRectF(1,1,self.width()-2,self.height()-22))
                if (matrix := QTransform.quadToQuad(source,target)) is not None:
                    p.save()
                    p.setTransform(matrix)
                    p.drawImage(QPointF(),self.image)
                    p.restore()
                if active:
                    p.setPen(QPen(QColor("#326bb0"),1.2))
                    p.drawPolygon(target)
                    p.drawLine(points[4],points[8])
                    p.setBrush(QColor("#f7f9fc"))
                    for point in points[:8]:
                        p.drawRect(QRectF(point.x()-3.5,point.y()-3.5,7,7))
                    p.drawEllipse(points[8],4,4)
                p.restore()
            else:
                p.setPen(QColor("#5b524b"))
                p.drawText(paper,Qt.AlignmentFlag.AlignCenter,"无法预览" if self.error else "正在载入")
            band = QRectF(6,self.height()-21,max(1,self.width()-12),20)
            p.setPen(QColor("#bfc9d5"))
            p.drawText(band,Qt.AlignmentFlag.AlignVCenter,f"{self.stage.numbers[self.glyph.uid]:02d}")
            text,color = self.stage.glyph_status(self.glyph)
            if self.glyph.label and band.width() >= 79:
                p.drawText(band, Qt.AlignmentFlag.AlignCenter, self.glyph.label)
            p.setPen(QColor(color))
            p.drawText(band,Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,text)

    def hit(self, position, quad, center, unit):
        points = self.screen_points(quad,center,unit)
        distance = lambda i: (points[i]-position).manhattanLength()
        near = min(range(len(points)),key=distance)
        if distance(near)<=8:
            return near,True
        return None,QPolygonF(points[:4]).containsPoint(position,Qt.FillRule.OddEvenFill)

    def mousePressEvent(self, event):
        if event.button()!=Qt.MouseButton.LeftButton or self.stage.task:
            return
        if self.stage.space:
            self.drag = {"pan":QPointF(self.stage.wall.pan),"start":event.globalPosition()}
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if not self.stage.select(self.glyph):
            return
        if (quad := self.stage.quad(self.glyph)) is None:
            return
        frame = self.frame(quad)
        center,unit,_ = frame
        handle,inside = self.hit(event.position(),quad,center,unit)
        if inside:
            start = (np.array([event.position().x(),event.position().y()])-center)/unit
            self.drag = {"frame":frame,"start":start,"handle":handle,"initial":quad,"preview":quad,
                         "ctrl":bool(event.modifiers()&Qt.KeyboardModifier.ControlModifier)}

    def mouseMoveEvent(self, event):
        if self.drag and "pan" in self.drag:
            self.stage.wall.set_pan(self.drag["pan"]+event.globalPosition()-self.drag["start"])
            return
        if self.drag:
            center,unit,_ = self.drag["frame"]
            position = (np.array([event.position().x(),event.position().y()])-center)/unit
            m = event.modifiers()
            points = drag_quad(self.drag["initial"],self.drag["handle"],self.drag["start"],position,
                               self.drag["ctrl"],bool(m&Qt.KeyboardModifier.ShiftModifier),bool(m&Qt.KeyboardModifier.AltModifier))
            if valid_coordination_quad(points) and (np.abs(points)<=np.array(self.stage.grid_size)*5).all():
                self.drag["preview"] = points
                self.update()
            return
        if self.stage.space:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        elif self.stage.current==self.glyph and (quad := self.stage.quad(self.glyph)) is not None:
            center,unit,_ = self.frame(quad)
            handle,inside = self.hit(event.position(),quad,center,unit)
            names = ("SizeFDiag","SizeBDiag","SizeFDiag","SizeBDiag","SizeVer","SizeHor","SizeVer","SizeHor","Cross")
            self.setCursor(getattr(Qt.CursorShape,names[handle]+"Cursor") if handle is not None else
                           Qt.CursorShape.SizeAllCursor if inside else Qt.CursorShape.ArrowCursor)
        else:
            self.unsetCursor()

    def mouseReleaseEvent(self, event):
        if event.button()!=Qt.MouseButton.LeftButton or not self.drag:
            return
        drag,self.drag = self.drag,None
        if "preview" in drag:
            self.stage.commit(self.glyph,drag["preview"])
        self.update()
        if self.stage.space:
            self.setCursor(Qt.CursorShape.OpenHandCursor)

    def wheelEvent(self, event):
        delta = event.angleDelta().y() or event.pixelDelta().y()
        if delta and event.modifiers()&Qt.KeyboardModifier.ControlModifier:
            self.stage.wheel_scale(delta)
            event.accept()
        else:
            event.ignore()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return,Qt.Key.Key_Enter):
            self.stage.select(self.glyph)
            event.accept()
        else:
            super().keyPressEvent(event)
