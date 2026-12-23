from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QRect, QRectF, QSize, Qt
from PySide6.QtGui import (
    QColor, QFont, QFontDatabase, QFontMetrics, QIcon, QImageReader, QLinearGradient,
    QPainter, QPainterPath, QPen, QPixmap,
)
from PySide6.QtWidgets import (
    QApplication, QHBoxLayout, QLabel, QLineEdit, QSizePolicy, QSpacerItem, QStyle,
    QStyledItemDelegate, QWidget,
)

ASSETS = Path(__file__).resolve().parents[1] / "assets"
ACCENT = "#6945df"
INK = "#352f50"
FONT_FAMILY = "Anthropic Serif SC"
_fonts_loaded = False


def load_fonts() -> None:
    global _fonts_loaded
    if _fonts_loaded:
        return
    font_dir = ASSETS / "fonts"
    if font_dir.is_dir():
        for path in sorted(font_dir.glob("*.ttf")):
            QFontDatabase.addApplicationFont(str(path))
    _fonts_loaded = True


@lru_cache(maxsize=48)
def symbol(name: str, color: str = INK) -> QIcon:
    data = (ASSETS / "icons" / f"{name}.svg").read_bytes()
    data = data.replace(b"currentColor", color.encode("ascii")).replace(b'="24"', b'="48"', 2)
    pixmap = QPixmap()
    pixmap.loadFromData(data, "SVG")
    return QIcon(pixmap)


def wordmark(size: int) -> QHBoxLayout:
    layout = QHBoxLayout()
    layout.setSpacing(10)
    mark = QLabel()
    mark.setPixmap(QApplication.windowIcon().pixmap(QSize(size, size), mark.devicePixelRatioF()))
    layout.addWidget(mark)
    title = QLabel("Anime Face Upscaler")
    title.setObjectName("brand")
    layout.addWidget(title)
    layout.addStretch()
    return layout


class Welcome(QWidget):
    """Anchor the portrait on the right and keep the left side readable at any aspect ratio."""

    def __init__(self):
        super().__init__()
        self.cover = QPixmap(str(ASSETS / "cover.png"))
        self.hovered = False
        self.portrait = False
        self.top_gap = QSpacerItem(0, 0)

    def resizeEvent(self, event):
        self.portrait = self.height() > self.width() * 0.78
        gap = round(min(0.44 * self.height(), 0.6 * self.width())) if self.portrait else 0
        if gap != self.top_gap.sizeHint().height():
            self.top_gap.changeSize(0, gap, QSizePolicy.Fixed, QSizePolicy.Preferred)
            self.layout().invalidate()
        super().resizeEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHints(QPainter.SmoothPixmapTransform | QPainter.Antialiasing)
        width, height = self.width(), self.height()
        painter.fillRect(self.rect(), QColor("#f7f5ff"))
        if not self.cover.isNull():
            ratio = self.cover.width() / self.cover.height()
            art_width = width * 1.06 if self.portrait else max(width * 0.84, height * ratio)
            art_height = art_width / ratio
            left = width * 0.70 - art_width * 0.61
            target = QRectF(left, 0, art_width, art_height)
            painter.drawPixmap(target, self.cover, QRectF(self.cover.rect()))
            if self.portrait:
                fade = QLinearGradient(0, art_height * 0.56, 0, art_height - 2)
                fade.setColorAt(0, QColor(247, 245, 255, 0))
                fade.setColorAt(1, QColor("#f7f5ff"))
                painter.fillRect(self.rect(), fade)
        veil = QLinearGradient(0, 0, max(462, width * 0.57), 0)
        veil.setColorAt(0, QColor("#faf9ff"))
        veil.setColorAt(0.34, QColor("#f7f5ff"))
        veil.setColorAt(0.59, QColor(248, 246, 255, 223))
        veil.setColorAt(0.80, QColor(248, 246, 255, 118))
        veil.setColorAt(1, QColor(248, 246, 255, 0))
        painter.fillRect(self.rect(), veil)
        if self.hovered:
            painter.fillRect(self.rect(), QColor(112, 81, 240, 20))
            painter.setPen(QPen(QColor(ACCENT), 2, Qt.DashLine))
            painter.drawRoundedRect(self.rect().adjusted(13, 13, -13, -13), 20, 20)


class CompactLabel(QLabel):
    """Keep the full label accessible when a narrow panel needs a shorter caption."""

    def __init__(self, name: str):
        super().__init__()
        self.setObjectName(name)
        self.setTextFormat(Qt.PlainText)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.compact = ""

    def paintEvent(self, event):
        metrics = self.fontMetrics()
        if metrics.horizontalAdvance(self.text()) <= self.width():
            super().paintEvent(event)
            return
        visible = metrics.elidedText(self.compact or self.text(), Qt.ElideRight, self.width())
        painter = QPainter(self)
        painter.setPen(self.palette().windowText().color())
        painter.drawText(self.rect(), Qt.AlignLeft | Qt.AlignVCenter, visible)


class PathField(QLineEdit):
    """Show a compact path until the user focuses the field to select or copy it."""

    def __init__(self, label: str):
        super().__init__()
        self.setReadOnly(True)
        self.setAcceptDrops(False)
        self.setAccessibleName(label)
        self.setMinimumWidth(48)

    def paintEvent(self, event):
        if self.hasFocus():
            super().paintEvent(event)
            return
        painter = QPainter(self)
        painter.setPen(self.palette().text().color())
        shown = self.text()
        metrics = self.fontMetrics()
        width = self.width() - 4
        if metrics.horizontalAdvance(shown) > width:
            path = Path(shown)
            base = Path(path.anchor) / "…"
            shown = str(base / path.parent.name / path.name)
            if metrics.horizontalAdvance(shown) > width:
                shown = metrics.elidedText(str(base / path.name), Qt.ElideMiddle, width)
        painter.drawText(self.rect().adjusted(2, 0, -2, 0), Qt.AlignVCenter | Qt.AlignLeft, shown)


def read_preview(path: Path, limit: int) -> tuple[QPixmap, QSize]:
    reader = QImageReader(str(path))
    reader.setAutoTransform(True)
    size = reader.size()
    if max(size.width(), size.height()) > limit:
        reader.setScaledSize(size.scaled(QSize(limit, limit), Qt.KeepAspectRatio))
    preview = QPixmap.fromImage(reader.read())
    if not preview.isNull() and (size.width() > size.height()) != (preview.width() > preview.height()):
        size.transpose()
    return preview, size


@lru_cache(maxsize=64)
def thumbnail(path: str) -> QPixmap:
    pixmap, _ = read_preview(Path(path), 128)
    if pixmap.isNull():
        return symbol("image", "#9d99b2").pixmap(28, 28)
    side = min(pixmap.width(), pixmap.height())
    return pixmap.copy((pixmap.width() - side) // 2, (pixmap.height() - side) // 2, side, side)


class QueueDelegate(QStyledItemDelegate):
    """Load thumbnails for visible rows only, even when importing an entire folder."""

    COLORS = {"已完成": "#12745f", "处理中": ACCENT, "失败": "#be334f", "待处理": "#6b647f"}

    def sizeHint(self, option, index):
        return QSize(100, 64)

    def paint(self, painter, option, index):
        data = index.data(Qt.UserRole)
        if not data:
            return
        path, name, status = data
        painter.save()
        painter.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        rect = option.rect.adjusted(1, 2, -1, -2)
        painter.setPen(Qt.NoPen)
        if option.state & QStyle.State_Selected:
            painter.setBrush(QColor("#f0ecff"))
            painter.drawRoundedRect(rect, 10, 10)
        elif option.state & QStyle.State_MouseOver:
            painter.setBrush(QColor("#f7f6fc"))
            painter.drawRoundedRect(rect, 10, 10)

        icon_box = QRect(rect.left() + 9, rect.top() + 9, 42, 42)
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(icon_box), 7, 7)
        painter.save()
        painter.setClipPath(clip)
        painter.fillRect(icon_box, QColor("#e8e5f2"))
        painter.drawPixmap(icon_box, thumbnail(path))
        painter.restore()

        name_box = rect.adjusted(62, 8, -10, -30)
        font = QFont(option.font)
        font.setWeight(QFont.DemiBold)
        painter.setFont(font)
        painter.setPen(QColor("#2b253e"))
        display = QFontMetrics(font).elidedText(name, Qt.ElideMiddle, name_box.width())
        painter.drawText(name_box, Qt.AlignLeft | Qt.AlignVCenter, display)
        color = self.COLORS[status]
        status_rect = rect.adjusted(62, 30, -10, -8)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(color))
        painter.drawEllipse(status_rect.left() + 1, status_rect.top() + 8, 6, 6)
        font.setWeight(QFont.Normal)
        font.setPixelSize(13)
        painter.setFont(font)
        painter.setPen(QColor(color))
        painter.drawText(status_rect.adjusted(12, 0, 0, 0), Qt.AlignLeft | Qt.AlignVCenter, status)
        painter.restore()
