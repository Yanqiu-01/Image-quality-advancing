from __future__ import annotations

from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QSizePolicy, QWidget

from .visuals import ACCENT, symbol


class Preview(QWidget):
    ORIGINAL, SPLIT, RESULT = range(3)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(220, 170)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAccessibleName("图片预览")
        self.hovered = False
        self.clear()

    def clear(self):
        self.set_images(QPixmap(), QPixmap())

    def set_images(self, original: QPixmap, result: QPixmap):
        self.original = original
        self.result = result
        self.position = 0.5
        if result.isNull():
            self.set_mode(self.ORIGINAL)
        elif original.isNull():
            self.set_mode(self.RESULT)
        else:
            self.set_mode(self.SPLIT)

    def set_mode(self, mode: int):
        self.mode = mode
        split = mode == self.SPLIT
        self.setCursor(Qt.SplitHCursor if split else Qt.ArrowCursor)
        self.setFocusPolicy(Qt.StrongFocus if split else Qt.NoFocus)
        self.setToolTip("左右拖动或按方向键对比，双击居中" if split else "")
        self.update()

    def image_rect(self) -> QRect:
        # A reduced preview may be rounded up a pixel. Use the same aspect for both sides.
        pixmap = self.original if not self.original.isNull() else self.result
        if pixmap.isNull():
            return QRect()
        size = pixmap.size().scaled(self.size(), Qt.KeepAspectRatio)
        rect = QRect(self.rect().topLeft(), size)
        rect.moveCenter(self.rect().center())
        return rect

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        canvas = QPainterPath()
        canvas.addRoundedRect(QRectF(self.rect()), 12, 12)
        painter.fillPath(canvas, QColor("#f0eff6"))
        painter.setClipPath(canvas)
        target = self.image_rect()
        if target.isEmpty():
            painter.setPen(QColor("#6a647d"))
            painter.drawText(self.rect(), Qt.AlignCenter, "暂时无法预览这张图片")
        elif self.mode == self.SPLIT:
            x = target.left() + round(target.width() * self.position)
            left = QRect(target.left(), target.top(), x - target.left(), target.height())
            right = QRect(x, target.top(), target.width() - left.width(), target.height())
            for region, image in ((left, self.original), (right, self.result)):
                painter.save()
                painter.setClipRect(region, Qt.IntersectClip)
                painter.drawPixmap(target, image)
                painter.restore()
            self._draw_divider(painter, target, x)
        else:
            painter.drawPixmap(target, self.original if self.mode == self.ORIGINAL else self.result)
        if self.hovered:
            painter.fillPath(canvas, QColor(106, 76, 231, 48))
            painter.setPen(QPen(QColor(ACCENT), 2, Qt.DashLine))
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(self.rect().adjusted(2, 2, -2, -2), 10, 10)

    def _draw_divider(self, painter: QPainter, target: QRect, x: int):
        center = QPointF(x, target.center().y())
        painter.setPen(QPen(QColor(24, 18, 56, 75), 4))
        painter.drawLine(x, target.top(), x, target.bottom())
        painter.setPen(QPen(Qt.white, 2))
        painter.drawLine(x, target.top(), x, target.bottom())
        painter.setBrush(QColor(ACCENT))
        painter.drawEllipse(center, 16, 16)
        symbol("chevrons-left-right", "#ffffff").paint(painter, x - 10, target.center().y() - 10, 20, 20)
        if target.height() < 100:
            return
        painter.setBrush(QColor(24, 19, 39, 178))
        labels = (
            ("原图", target.left() + 10, x - target.left()),
            ("4×", target.right() - 56, target.right() - x),
        )
        for label, left, available in labels:
            if available >= 65:
                tag = QRect(left, target.top() + 10, 46, 24)
                painter.setPen(Qt.NoPen)
                painter.drawRoundedRect(tag, 7, 7)
                painter.setPen(Qt.white)
                painter.drawText(tag, Qt.AlignCenter, label)

    def _slide(self, x: float):
        target = self.image_rect()
        if target.width():
            self.position = min(1.0, max(0.0, (x - target.left()) / target.width()))
            self.update()

    def mousePressEvent(self, event):
        if self.mode == self.SPLIT and event.button() == Qt.LeftButton:
            self._slide(event.position().x())
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.mode == self.SPLIT and event.buttons() & Qt.LeftButton:
            self._slide(event.position().x())
        else:
            super().mouseMoveEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self.mode == self.SPLIT and event.button() == Qt.LeftButton:
            self.position = 0.5
            self.update()
        else:
            super().mouseDoubleClickEvent(event)

    def keyPressEvent(self, event):
        if self.mode == self.SPLIT and event.key() in (Qt.Key_Left, Qt.Key_Right):
            step = 0.05 if event.key() == Qt.Key_Right else -0.05
            self.position = min(1.0, max(0.0, self.position + step))
            self.update()
        else:
            super().keyPressEvent(event)
