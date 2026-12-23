from __future__ import annotations

import logging
import re
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

from PySide6.QtCore import QObject, QSignalBlocker, QSize, Qt, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QFileDialog, QFrame, QHBoxLayout, QLabel,
    QListWidget, QListWidgetItem, QMainWindow, QProgressBar, QPushButton,
    QSplitter, QStackedWidget, QVBoxLayout, QWidget,
)

from animeupscale.output import run_to_output, suggest_output
from .preview import Preview
from .visuals import (
    ACCENT, ASSETS, INK, CompactLabel, PathField, QueueDelegate, Welcome,
    load_fonts, read_preview, symbol, thumbnail, wordmark,
)

if TYPE_CHECKING:
    from infer_anime_sr import AnimeSRRunner


IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".jfif")
IMAGE_FILTER = "图片 (" + " ".join("*" + suffix for suffix in IMAGE_TYPES) + ")"
PREVIEW_SIZE = 1280


@dataclass
class ImageJob:
    source: Path
    destination: Path
    done: bool = False
    error: str = ""
    preview_file: BinaryIO | None = None
    output_size: tuple[int, int] | None = None

    def close_preview(self) -> None:
        if self.preview_file is not None:
            self.preview_file.close()
            self.preview_file = None


class WorkerSignals(QObject):
    progress = Signal(int)
    active = Signal(int)
    done = Signal(int, object)
    error = Signal(int, str)
    finished = Signal()


class ImageWorker:
    def __init__(self, jobs: list[ImageJob], checkpoint: Path, runner: AnimeSRRunner | None = None):
        self.pending = [(row, job) for row, job in enumerate(jobs) if not job.done]
        self.checkpoint = checkpoint
        self.runner = runner
        self.signals = WorkerSignals()
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def cancelled(self) -> bool:
        return self._cancelled

    def run(self) -> None:
        try:
            from PIL import UnidentifiedImageError

            if self.runner is None:
                from infer_anime_sr import AnimeSRRunner

                self.runner = AnimeSRRunner(self.checkpoint, preview_size=PREVIEW_SIZE)
            count = len(self.pending)
            for index, (row, job) in enumerate(self.pending):
                if self._cancelled:
                    break
                self.signals.active.emit(row)

                def report(completed: int, total: int) -> None:
                    if self._cancelled:
                        raise InterruptedError
                    value = (index + completed / total * 0.95) * 100 / count
                    self.signals.progress.emit(int(value))

                try:
                    result = run_to_output(
                        self.runner, job.source, job.destination, report, cancelled=self.cancelled
                    )
                    self.signals.progress.emit(int((index + 1) * 100 / count))
                    self.signals.done.emit(row, result)
                except InterruptedError:
                    break
                except UnidentifiedImageError:
                    self.signals.error.emit(row, "无法识别图片，请检查文件是否损坏。")
                except Exception as error:
                    self.signals.error.emit(row, str(error) or type(error).__name__)
        except Exception as error:
            self.signals.error.emit(-1, str(error) or type(error).__name__)
        finally:
            try:
                if self.runner is not None:
                    self.runner.offload()
            except Exception:
                self.runner = None
                logging.exception("Failed to offload the upscaling model")
            finally:
                self.signals.finished.emit()


class MainWindow(QMainWindow):
    def __init__(self, checkpoint: Path) -> None:
        super().__init__()
        self.checkpoint = checkpoint
        self.setWindowTitle("Anime Face Upscaler  ·  4× 图片放大")
        self.resize(QSize(1040, 650).boundedTo(QApplication.primaryScreen().availableSize() - QSize(64, 80)))
        self.setMinimumSize(736, 458)
        # Keep a Python-owned thread alive across batches. Re-entering PyTorch
        # from a recycled Qt worker can crash on the second model load on Windows.
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="anime-sr")
        self.jobs: list[ImageJob] = []
        self.closing = False
        self.worker: ImageWorker | None = None
        self.cached_runner: AnimeSRRunner | None = None
        load_fonts()
        self.setStyleSheet((ASSETS / "app.qss").read_text(encoding="utf-8"))
        self.pages = QStackedWidget()
        self.setCentralWidget(self.pages)
        self._build_home()
        self._build_workspace()
        self.setAcceptDrops(True)
        self._notice("")
        self._update_controls()

    @staticmethod
    def _button(text, slot, name="", icon=None, color=INK) -> QPushButton:
        button = QPushButton(" " + text if icon else text)
        button.setAccessibleName(text)
        button.setObjectName(name)
        button.clicked.connect(slot)
        button.setCursor(Qt.PointingHandCursor)
        if icon:
            button.setIcon(symbol(icon, color))
            button.setIconSize(QSize(18, 18))
        return button

    @staticmethod
    def _icon_label(name: str, color: str, size=17) -> QLabel:
        label = QLabel()
        label.setPixmap(symbol(name, color).pixmap(QSize(size, size), label.devicePixelRatioF()))
        return label

    def _build_home(self) -> None:
        self.landing = Welcome()
        self.pages.addWidget(self.landing)
        intro = QVBoxLayout(self.landing)
        intro.setContentsMargins(52, 36, 24, 34)
        intro.setSpacing(0)
        intro.addLayout(wordmark(46))
        intro.addItem(self.landing.top_gap)
        intro.addStretch(5)
        self.headline = QLabel("把图片拖到这里")
        self.headline.setObjectName("headline")
        intro.addWidget(self.headline, 0, Qt.AlignLeft)
        intro.addSpacing(12)
        hint = QLabel("批量放大 4 倍，支持图片和文件夹")
        hint.setObjectName("hint")
        intro.addWidget(hint, 0, Qt.AlignLeft)
        intro.addSpacing(30)
        actions = QHBoxLayout()
        actions.setSpacing(12)
        self.pick_images = self._button("选择图片", self.open_image, "primary", "image-plus", "#ffffff")
        self.pick_folder = self._button("选择文件夹", self.open_folder, "secondary", "folder-open")
        for button in (self.pick_images, self.pick_folder):
            button.setMinimumSize(142, 48)
            button.setIconSize(QSize(20, 20))
            actions.addWidget(button)
        actions.addStretch()
        intro.addLayout(actions)
        self.landing_error = QLabel()
        self.landing_error.setObjectName("landingError")
        self.landing_error.setTextFormat(Qt.PlainText)
        self.landing_error.setWordWrap(True)
        self.landing_error.setMaximumWidth(322)
        self.landing_error.setContentsMargins(0, 12, 0, 0)
        intro.addWidget(self.landing_error)
        intro.addStretch(6)
        foot = QHBoxLayout()
        foot.setSpacing(8)
        foot.addWidget(self._icon_label("arrow-down-to-line", "#655785"))
        note = QLabel("放大后的 PNG 将保存在原图目录")
        note.setObjectName("saveHint")
        foot.addWidget(note)
        foot.addStretch()
        intro.addLayout(foot)

    def _build_workspace(self) -> None:
        workspace = QWidget()
        workspace.setObjectName("workspace")
        self.pages.addWidget(workspace)
        layout = QVBoxLayout(workspace)
        layout.setContentsMargins(20, 16, 20, 20)
        layout.setSpacing(16)
        header = QHBoxLayout()
        header.setSpacing(10)
        header.addLayout(wordmark(38), 1)
        self.add_images = self._button("添加图片", self.open_image, "addImages", "image-plus", ACCENT)
        self.add_folder = self._button("添加文件夹", self.open_folder, "", "folder-open")
        header.addWidget(self.add_images)
        header.addWidget(self.add_folder)
        layout.addLayout(header)
        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(16)
        splitter.addWidget(self._preview_panel())
        splitter.addWidget(self._queue_panel())
        splitter.setSizes([644, 340])
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter, 1)

    def _preview_panel(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(15, 12, 15, 13)
        layout.setSpacing(12)
        header = QHBoxLayout()
        self.preview_caption = CompactLabel("dimensions")
        self.preview_caption.setMinimumWidth(112)
        header.addWidget(self.preview_caption, 1)
        self.preview = Preview()
        self.modes = QFrame()
        self.modes.setObjectName("modes")
        tabs = QHBoxLayout(self.modes)
        tabs.setContentsMargins(3, 3, 3, 3)
        tabs.setSpacing(1)
        self.mode_group = QButtonGroup(self)
        for mode, text in enumerate(("原图", "对比", "放大图")):
            tab = QPushButton(text)
            tab.setObjectName("mode")
            tab.setCheckable(True)
            tab.setCursor(Qt.PointingHandCursor)
            self.mode_group.addButton(tab, mode)
            tabs.addWidget(tab)
        self.mode_group.idClicked.connect(self.preview.set_mode)
        header.addWidget(self.modes)
        layout.addLayout(header)
        layout.addWidget(self.preview, 1)
        path_row = QHBoxLayout()
        path_row.addWidget(self._icon_label("image", "#827a9f"))
        self.input_edit = PathField("输入图片")
        path_row.addWidget(self.input_edit, 1)
        layout.addLayout(path_row)
        return panel

    def _queue_panel(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("panel")
        panel.setMinimumWidth(286)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 13, 16, 16)
        layout.setSpacing(10)
        header = QHBoxLayout()
        header.setSpacing(6)
        self.heading = QLabel("图片队列")
        self.heading.setObjectName("heading")
        header.addWidget(self.heading)
        self.count = QLabel()
        self.count.setObjectName("count")
        header.addWidget(self.count)
        header.addStretch()
        self.remove = self._button("移除", self._remove_selected, "subtle")
        self.clear = self._button("清空", self._clear, "subtle", "trash-2", "#726b86")
        self.clear.setIconSize(QSize(15, 15))
        header.addWidget(self.remove)
        header.addWidget(self.clear)
        layout.addLayout(header)
        self.queue = QListWidget()
        self.queue.setItemDelegate(QueueDelegate(self.queue))
        self.queue.setMinimumHeight(64)
        self.queue.setAcceptDrops(False)
        self.queue.setUniformItemSizes(True)
        self.queue.setMouseTracking(True)
        self.queue.setVerticalScrollMode(QListWidget.ScrollPerPixel)
        self.queue.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.queue.setAccessibleName("图片队列")
        self.queue.currentRowChanged.connect(self._select_row)
        layout.addWidget(self.queue, 1)
        save_row = QHBoxLayout()
        title = QLabel("保存到")
        title.setObjectName("fieldLabel")
        save_row.addWidget(title)
        save_row.addStretch()
        self.save_as = self._button("另存为…", self.choose_output, "link")
        save_row.addWidget(self.save_as)
        layout.addLayout(save_row)
        path_box = QFrame()
        path_box.setObjectName("path")
        path_row = QHBoxLayout(path_box)
        path_row.setContentsMargins(10, 9, 9, 9)
        path_row.addWidget(self._icon_label("folder", "#827a9f"))
        self.output_edit = PathField("保存到")
        path_row.addWidget(self.output_edit, 1)
        layout.addWidget(path_box)
        status_row = QHBoxLayout()
        status_row.setSpacing(6)
        self.status_icon = QLabel()
        status_row.addWidget(self.status_icon, 0, Qt.AlignVCenter)
        self.status = CompactLabel("status")
        status_row.addWidget(self.status, 1)
        self.percent = QLabel()
        self.percent.setObjectName("percent")
        status_row.addWidget(self.percent)
        layout.addLayout(status_row)
        self.progress = QProgressBar()
        self.progress.valueChanged.connect(lambda value: self.percent.setText(f"{value}%"))
        self.progress.setFixedHeight(6)
        self.progress.setTextVisible(False)
        layout.addWidget(self.progress)
        self.start = self._button("", self.process_image, "run")
        self.start.setIconSize(QSize(19, 19))
        self.start.setMinimumHeight(46)
        layout.addWidget(self.start)
        return panel

    def _notice(self, message: str, *, error=False, success=False) -> None:
        self.status_icon.setVisible(error or success)
        if error or success:
            icon = symbol("circle-alert", "#bc3652") if error else symbol("circle-check", "#15826a")
            self.status_icon.setPixmap(icon.pixmap(QSize(16, 16), self.devicePixelRatioF()))
        self.status.setText(" ".join(message.splitlines()))
        self.status.setToolTip(message)
        self.status.setVisible(bool(message))
        self.landing_error.setText(message if not self.jobs else "")
        self.landing_error.setVisible(not self.jobs and bool(message))

    def _highlight_drop(self, active: bool) -> None:
        target = self.preview if self.jobs else self.landing
        target.hovered = active
        target.update()
        self.headline.setText("松开即可导入" if active else "把图片拖到这里")

    def dragEnterEvent(self, event) -> None:
        if self.worker is None and any(url.isLocalFile() for url in event.mimeData().urls()):
            self._highlight_drop(True)
            event.setDropAction(Qt.CopyAction)
            event.accept()

    def dragLeaveEvent(self, event) -> None:
        self._highlight_drop(False)
        event.accept()

    def dropEvent(self, event) -> None:
        self._highlight_drop(False)
        images = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        if self.add_paths(images):
            event.setDropAction(Qt.CopyAction)
            event.accept()

    def open_image(self) -> None:
        filenames, _ = QFileDialog.getOpenFileNames(self, "选择图片", "", IMAGE_FILTER)
        if filenames:
            self.add_paths([Path(name) for name in filenames])

    def open_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择图片文件夹")
        if folder:
            self.add_paths([Path(folder)])

    def add_paths(self, paths: list[Path]) -> bool:
        if self.worker is not None:
            return False
        sources = []
        outputs = {job.destination for job in self.jobs if job.done}
        try:
            for path in paths:
                if path.is_dir():
                    images = sorted(
                        image for image in path.absolute().iterdir()
                        if image.is_file() and image.suffix.lower() in IMAGE_TYPES
                        and not image.name.startswith(".animeupscale-")
                    )
                    stems = {image.stem.casefold() for image in images}
                    for image in images:
                        match = re.fullmatch(r"(.+)_x4(?:_\d+)?\.png", image.name, re.I)
                        if image in outputs or (match and match[1].casefold() in stems):
                            continue
                        sources.append(image)
                elif path.is_file() and path.suffix.lower() in IMAGE_TYPES:
                    sources.append(path)
        except OSError as error:
            self._notice(str(error), error=True)
            return False
        if not sources:
            self._notice("请选择 JPG、PNG、WebP、BMP 或 TIFF 图片。", error=True)
            return False
        self._set_sources(sources)
        return True

    def _set_sources(self, sources: list[Path]) -> None:
        if self.jobs and all(job.done for job in self.jobs):
            self._clear()
        existing = {job.source: row for row, job in enumerate(self.jobs)}
        reserved = {job.destination for job in self.jobs}
        for path in sources:
            source = path.absolute()
            if source in existing:
                continue
            destination = suggest_output(source, reserved)
            reserved.add(destination)
            existing[source] = len(self.jobs)
            self.jobs.append(ImageJob(source, destination))
            self.queue.addItem(QListWidgetItem())
        self._update_controls()
        self.queue.setCurrentRow(existing[sources[0].absolute()])
        message = self.jobs[self.queue.currentRow()].error
        self._notice(message, error=bool(message))

    def _clear(self) -> None:
        for job in self.jobs:
            job.close_preview()
        self.jobs.clear()
        self.queue.clear()
        self.preview.clear()
        thumbnail.cache_clear()
        self._notice("")
        self._update_controls()

    def _remove_selected(self) -> None:
        row = self.queue.currentRow()
        if len(self.jobs) == 1:
            self._clear()
        elif row >= 0:
            with QSignalBlocker(self.queue):
                self.jobs.pop(row).close_preview()
                self.queue.takeItem(row)
                self.queue.setCurrentRow(min(row, len(self.jobs) - 1))
            self._select_row(self.queue.currentRow())
            self._update_controls()

    def choose_output(self) -> None:
        row = self.queue.currentRow()
        job = self.jobs[row]
        selected, _ = QFileDialog.getSaveFileName(
            self, "选择新的 PNG 文件名", str(job.destination), "PNG 图片 (*.png)",
            options=QFileDialog.DontConfirmOverwrite,
        )
        if not selected:
            return
        destination = Path(selected).with_suffix(".png")
        if destination.exists() or any(other is not job and other.destination == destination for other in self.jobs):
            self._notice("该文件名已被使用，请换一个名称。", error=True)
            return
        job.destination = destination
        self._select_row(row)
        self._notice("")

    def _select_row(self, row: int) -> None:
        if not 0 <= row < len(self.jobs):
            return
        job = self.jobs[row]
        for field, path in ((self.input_edit, job.source), (self.output_edit, job.destination)):
            field.setText(str(path))
            field.end(False)
            field.setToolTip(str(path))
        self.save_as.setEnabled(not job.done and self.worker is None)
        original, size = read_preview(job.source, PREVIEW_SIZE)
        result = QPixmap()
        if job.preview_file is not None:
            job.preview_file.seek(0)
            result.loadFromData(job.preview_file.read(), "PNG")
        elif job.done:
            result, _ = read_preview(job.destination, PREVIEW_SIZE)
        self.preview.set_images(original, result)
        self.modes.setVisible(not original.isNull() and not result.isNull())
        self.mode_group.button(self.preview.mode).setChecked(True)
        if size.isValid():
            width, height = size.width(), size.height()
            out_w, out_h = job.output_size or (width * 4, height * 4)
            dimensions = f"{width} × {height}   →   {out_w} × {out_h}"
        elif job.output_size:
            dimensions = f"{job.output_size[0]} × {job.output_size[1]}"
        else:
            dimensions = job.source.suffix.lstrip(".").upper()
        self.preview_caption.compact = dimensions.rsplit("→", 1)[-1].strip()
        self.preview_caption.setText(dimensions)
        self.preview_caption.setToolTip(dimensions)
        if self.worker is None and not all(item.done for item in self.jobs):
            self._notice(job.error, error=bool(job.error))

    def _update_row(self, row: int, *, active=False) -> None:
        job = self.jobs[row]
        item = self.queue.item(row)
        name = job.source.name
        if self.name_counts[name.casefold()] > 1:
            folder = job.source.parent.name or job.source.anchor
            name = f"{name}    ·    {folder}"
        if active:
            status = "处理中"
        elif job.done:
            status = "已完成"
        elif job.error:
            status = "失败"
        else:
            status = "待处理"
        item.setText(f"{status}    {name}")
        item.setData(Qt.UserRole, (str(job.source), name, status))
        item.setToolTip(job.error or str(job.source))

    def _update_controls(self) -> None:
        busy = self.worker is not None
        self.pages.setCurrentIndex(1 if self.jobs else 0)
        self.count.setText(str(len(self.jobs)))
        self.name_counts = Counter(job.source.name.casefold() for job in self.jobs)
        for index in range(len(self.jobs)):
            self._update_row(index)
        self.progress.setVisible(busy)
        self.percent.setVisible(busy)
        for button in (self.add_images, self.add_folder, self.remove, self.clear):
            button.setEnabled(not busy)
        row = self.queue.currentRow()
        self.save_as.setEnabled(not busy and row >= 0 and not self.jobs[row].done)
        self.start.setEnabled(True)
        if busy:
            label = "取消处理"
            icon = "square"
        elif self.jobs and all(job.done for job in self.jobs):
            label = "打开结果文件夹"
            icon = "folder-open"
        else:
            label = "开始 4× 放大"
            icon = "sparkles"
        self.start.setText(" " + label)
        self.start.setAccessibleName(label)
        self.start.setIcon(symbol(icon, "#ffffff"))

    def process_image(self) -> None:
        if self.worker is not None:
            self.cancel_processing()
            return
        if not self.jobs:
            return
        if all(job.done for job in self.jobs):
            directory = self.jobs[self.queue.currentRow()].destination.parent
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory)))
            return
        if not self.checkpoint.is_file():
            self._notice(f"请将 {self.checkpoint.name} 放回程序所在文件夹。", error=True)
            return
        if any(job.error for job in self.jobs):
            thumbnail.cache_clear()
        for job in self.jobs:
            job.error = ""
        self.progress.setValue(0)
        self._notice("正在加载 4× 模型…")
        self.worker = ImageWorker(self.jobs, self.checkpoint, self.cached_runner)
        self.worker.signals.active.connect(self._on_active)
        self.worker.signals.progress.connect(self.progress.setValue)
        self.worker.signals.done.connect(self._on_done)
        self.worker.signals.error.connect(self._on_error)
        self.worker.signals.finished.connect(self._on_finished)
        self._update_controls()
        try:
            self.pool.submit(self.worker.run)
        except RuntimeError as error:
            self.worker = None
            self._update_controls()
            self._notice(f"无法开始处理，{error}", error=True)
        else:
            self.cached_runner = None

    def cancel_processing(self) -> None:
        if self.worker:
            self.worker.cancel()
            self.start.setEnabled(False)
            self._notice("正在完成当前分块，随后停止。")

    def closeEvent(self, event) -> None:
        if self.worker is not None:
            self.closing = True
            self.cancel_processing()
            event.ignore()
        else:
            self.pool.shutdown(wait=False)
            for job in self.jobs:
                job.close_preview()
            super().closeEvent(event)

    @Slot(int)
    def _on_active(self, row: int) -> None:
        job = self.jobs[row]
        self._update_row(row, active=True)
        if not self.worker.cancelled():
            self._notice(f"正在放大 {row + 1}/{len(self.jobs)}    {job.source.name}")

    @Slot(int, object)
    def _on_done(self, row: int, result: dict) -> None:
        job = self.jobs[row]
        job.destination = Path(result["output"])
        if preview := result.get("preview_png"):
            try:
                job.preview_file = tempfile.TemporaryFile()
                job.preview_file.write(preview)
            except OSError:
                job.close_preview()
        job.output_size = tuple(result["output_size"])
        job.done = True
        self._update_row(row)
        if self.queue.currentRow() == row:
            self._select_row(row)

    @Slot(int, str)
    def _on_error(self, row: int, message: str) -> None:
        if row < 0:
            self._notice(f"模型加载失败，{message}", error=True)
            return
        job = self.jobs[row]
        job.error = f"{job.source.name} 处理失败，{message}"
        self._update_row(row)
        self._notice(job.error, error=True)

    @Slot()
    def _on_finished(self) -> None:
        cancelled = self.worker.cancelled()
        self.cached_runner = self.worker.runner
        self.worker = None
        self._update_controls()
        if self.closing:
            self.close()
            return
        if all(job.done for job in self.jobs):
            self._notice(f"已保存 {len(self.jobs)} 张图片。", success=True)
        elif cancelled:
            completed = sum(job.done for job in self.jobs)
            self._notice(f"处理已取消，已保存 {completed} 张图片。")
        elif failed := [job.error for job in self.jobs if job.error]:
            self._notice(failed[0], error=True)
