import ctypes
import os
import random
import shutil
import sys
import threading
import tempfile
import time
import urllib.request
import warnings

import cv2  # 调试截图、摄像头帧
import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt, QTimer
from PySide6.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QFont,
    QImage,
    QPainter,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
import mediapipe as mp
from ultralytics import YOLO

import resources_rc


def _get_runtime_base_dir() -> str:
    """
    兼容 PyInstaller 打包：
    - 打包后 __file__ 可能指向临时解压目录/内部 bundle 路径
    - 你把 `models/` 单独放在 exe 同级时，需要优先用 exe 所在目录
    """
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def _hand_landmarker_task_path() -> str:
    """
    MediaPipe hand_landmarker.task 的绝对路径。
    优先脚本/Exe 旁的 models/；若不存在则兼容旧版「当前工作目录下的 models/」。
    若两处都没有，则返回将要下载到的路径（runtime/models/）。
    """
    name = "hand_landmarker.task"
    runtime_dir = os.path.join(_get_runtime_base_dir(), "models")
    path_runtime = os.path.join(runtime_dir, name)
    path_cwd = os.path.join(os.getcwd(), "models", name)

    if os.path.isfile(path_runtime):
        return os.path.abspath(path_runtime)
    if os.path.isfile(path_cwd):
        return os.path.abspath(path_cwd)

    os.makedirs(runtime_dir, exist_ok=True)
    return os.path.abspath(path_runtime)


def _mediapipe_ascii_cache_dir_win() -> str:
    """挑一个整段路径都可 ASCII 编码的缓存目录（避免用户名含中文时仍无法 fopen）。"""
    system_root = os.environ.get("SystemRoot", r"C:\Windows")
    candidates = [
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "HandLandmarkerCache"),
        os.path.join(tempfile.gettempdir(), "HandLandmarkerCache"),
        os.path.join(system_root, "Temp", "HandLandmarkerCache"),
    ]
    for cache_dir in candidates:
        if not cache_dir or not os.path.isabs(cache_dir):
            continue
        try:
            cache_dir.encode("ascii")
        except UnicodeEncodeError:
            continue
        try:
            os.makedirs(cache_dir, exist_ok=True)
            return cache_dir
        except OSError:
            continue
    # 极少见：上述路径均不可写时退回系统盘根目录（纯 ASCII）
    fallback = r"C:\HandLandmarkerCache"
    os.makedirs(fallback, exist_ok=True)
    return fallback


def _mediapipe_hand_task_load_path(logical_path: str) -> str:
    """
    MediaPipe Tasks 在 Windows 上用 C 运行时打开模型文件，路径含中文等非 ASCII 时会失败
    （Unable to open file）。此时复制到仅 ASCII 的用户缓存目录再交给 MediaPipe。
    """
    if sys.platform != "win32":
        return logical_path
    try:
        logical_path.encode("ascii")
        return logical_path
    except UnicodeEncodeError:
        pass

    cache_dir = _mediapipe_ascii_cache_dir_win()
    cached = os.path.join(cache_dir, "hand_landmarker.task")

    if os.path.isfile(logical_path):
        try:
            if not os.path.isfile(cached) or os.path.getmtime(
                logical_path
            ) > os.path.getmtime(cached):
                shutil.copy2(logical_path, cached)
        except OSError:
            return logical_path

    return cached if os.path.isfile(cached) else logical_path


ULTRALYTICS_AVAILABLE = True
OPENCV_AVAILABLE = True
MEDIA_PIPE_AVAILABLE = True

class BubbleWidget(QWidget):
    """挂件上方的对话气泡：随机文本，鼠标穿透。"""

    def __init__(self, sticker: "StickerWidget", texts: list[str], *, interval_ms: int = 2000):
        super().__init__()
        self.sticker = sticker
        self.texts = [t for t in texts if t.strip()]
        if not self.texts:
            self.texts = ["..."]

        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setWindowFlags(
            Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.Tool
            | Qt.WindowTransparentForInput
        )
        self.setAttribute(Qt.WA_TranslucentBackground)

        self.label = QLabel(self)
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setStyleSheet(
            """
            QLabel {
                color: #111111;
                background: rgba(255, 255, 255, 220);
                border: 2px solid rgba(0, 0, 0, 80);
                border-radius: 12px;
                padding: 8px 12px;
                font-size: 14px;
            }
            """
        )
        self.set_text(random.choice(self.texts))

        self.timer = QTimer(self)
        self.timer.setInterval(interval_ms)
        self.timer.timeout.connect(self._next_text)
        self.timer.start()

    def set_text(self, text: str):
        self.label.setText(text)
        self.label.adjustSize()

        # 设定一个最小宽度，避免太窄；最大宽度按屏幕算，避免过宽
        screen = QApplication.primaryScreen()
        screen_geo = screen.availableGeometry() if screen else QRect(0, 0, 800, 600)
        max_w = max(200, int(screen_geo.width() * 0.45))
        w = min(max_w, max(180, self.label.width()))
        h = self.label.height()

        self.resize(w, h)
        self.label.setFixedSize(w, h)

        self.reposition()

    def _next_text(self):
        self.set_text(random.choice(self.texts))

    def reposition(self):
        # 放在挂件上方，水平居中
        sticker_geo = self.sticker.frameGeometry()
        x = sticker_geo.center().x() - self.width() // 2
        y = sticker_geo.top() - self.height() - 12
        self.move(QPoint(x, y))


class StickerWidget(QWidget):
    """只负责显示/拖动挂件图片（小窗口，不影响桌面其它区域鼠标）。"""

    def __init__(self, image_path: str):
        super().__init__()
        self.overlay: "OverlayWidget | None" = None
        self.bubble: BubbleWidget | None = None
        self.camera_index = 0
        self.yolo_model_path = os.path.join(_get_runtime_base_dir(), "yolo26s.pt")
        normal_src = QPixmap(image_path)

        screen = QApplication.primaryScreen()
        screen_geo = screen.availableGeometry() if screen else QRect(0, 0, 800, 600)
        target_h = max(1, screen_geo.height() // 3)

        self.normal_pixmap = normal_src.scaledToHeight(target_h, Qt.SmoothTransformation)
        if self.normal_pixmap.isNull():
            print(f"错误：无法加载图片 {image_path}")
            raise SystemExit(1)

        pressed_path = r":/res/resources/拽起来了.png"
        pressed_src = QPixmap(pressed_path)
        self.pressed_pixmap = (
            pressed_src.scaledToHeight(target_h, Qt.SmoothTransformation)
            if not pressed_src.isNull()
            else QPixmap()
        )

        self.dragging = False
        self.drag_offset = QPoint()

        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)

        self.label = QLabel(self)
        self._apply_pixmap(self.normal_pixmap)

        # 左侧“屏幕识别”按钮：点击切换 YOLO 全屏检测开/关
        self.recognition_btn = QPushButton("屏幕识别", self)
        self.recognition_btn.setFixedSize(110, 28)
        self.recognition_btn.setCheckable(True)
        self.recognition_btn.setChecked(False)
        # 让按钮在透明窗口上更清晰一些
        self.recognition_btn.setStyleSheet(
            """
            QPushButton {
                background: rgba(20, 20, 20, 170);
                color: #ffffff;
                border: 1px solid rgba(255, 255, 255, 140);
                border-radius: 6px;
                padding: 2px 8px;
                font-size: 13px;
            }
            QPushButton:checked {
                background: rgba(0, 140, 0, 190);
            }
            """
        )
        self.recognition_btn.raise_()

        # 左侧“手势识别”按钮：点击切换摄像头识别开/关
        self.gesture_btn = QPushButton("手势识别", self)
        self.gesture_btn.setFixedSize(110, 28)
        self.gesture_btn.setCheckable(True)
        self.gesture_btn.setChecked(False)
        self.gesture_btn.raise_()
        self.gesture_btn.setStyleSheet(
            """
            QPushButton {
                background: rgba(20, 20, 20, 170);
                color: #ffffff;
                border: 1px solid rgba(255, 255, 255, 140);
                border-radius: 6px;
                padding: 2px 8px;
                font-size: 13px;
            }
            QPushButton:checked {
                background: rgba(140, 0, 200, 190);
            }
            """
        )

        # 右上角齿轮：调试配置（摄像头编号 + YOLO 模型路径）
        self.settings_btn = QPushButton("⚙", self)
        self.settings_btn.setFixedSize(24, 24)
        self.settings_btn.setStyleSheet(
            """
            QPushButton {
                background: rgba(20, 20, 20, 170);
                color: #ffffff;
                border: 1px solid rgba(255, 255, 255, 140);
                border-radius: 12px;
                font-size: 14px;
                font-weight: bold;
                padding: 0;
            }
            QPushButton:hover {
                background: rgba(60, 60, 60, 200);
            }
            """
        )
        self.settings_btn.clicked.connect(self._open_settings_dialog)
        self.settings_btn.raise_()

        x = max(0, (screen_geo.width() - self.width()) // 2)
        y = max(0, (screen_geo.height() - self.height()) // 3)
        self.move(screen_geo.topLeft() + QPoint(x, y))

        # 侧边按钮放到挂件左下角附近
        self._layout_side_buttons()

    def _layout_side_buttons(self):
        """把侧边按钮布局到挂件左下角附近。"""
        # 可能在按钮创建前就触发（例如 _apply_pixmap 内调用），因此要先做存在性判断。
        if not hasattr(self, "recognition_btn") or self.recognition_btn is None:
            return
        if not hasattr(self, "gesture_btn") or self.gesture_btn is None:
            return

        margin_x = 5
        margin_bottom = 5
        btn_gap = 6

        # 两个按钮自上而下堆叠，贴近底边
        gy = max(0, self.height() - self.gesture_btn.height() - margin_bottom)
        ry = max(0, gy - self.recognition_btn.height() - btn_gap)

        self.recognition_btn.move(margin_x, ry)
        self.gesture_btn.move(margin_x, gy)
        if hasattr(self, "settings_btn") and self.settings_btn is not None:
            self.settings_btn.move(max(0, self.width() - self.settings_btn.width() - 5), 5)

    def _open_settings_dialog(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("调试设置")
        dlg.setModal(True)

        form = QFormLayout()
        cam_edit = QLineEdit(str(self.camera_index), dlg)
        model_edit = QLineEdit(self.yolo_model_path, dlg)
        form.addRow("摄像头编号:", cam_edit)
        form.addRow("YOLO模型路径:", model_edit)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, parent=dlg)
        layout = QVBoxLayout(dlg)
        layout.addLayout(form)
        layout.addWidget(buttons)

        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)

        if dlg.exec() != QDialog.Accepted:
            return

        try:
            cam_idx = int(cam_edit.text().strip())
        except Exception:
            QMessageBox.warning(self, "输入错误", "摄像头编号必须是整数。")
            return

        yolo_path = model_edit.text().strip()
        if not yolo_path:
            QMessageBox.warning(self, "输入错误", "YOLO模型路径不能为空。")
            return

        self.camera_index = cam_idx
        self.yolo_model_path = yolo_path

    def _apply_pixmap(self, pixmap: QPixmap):
        self.label.setPixmap(pixmap)
        self.label.resize(pixmap.size())
        self.resize(pixmap.size())
        if self.bubble is not None:
            self.bubble.reposition()
        # 维持按钮在左下角附近
        if hasattr(self, "_layout_side_buttons"):
            self._layout_side_buttons()

    def top_center_global(self) -> QPoint:
        # 挂件上边缘中点（全局坐标系）
        return self.mapToGlobal(QPoint(self.width() // 2, 0))

    def bottom_center_global(self) -> QPoint:
        # 挂件下边缘中点（全局坐标系）
        return self.mapToGlobal(QPoint(self.width() // 2, self.height()))

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.dragging = True
            self.drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            self.setCursor(QCursor(Qt.OpenHandCursor))
            if not self.pressed_pixmap.isNull():
                self._apply_pixmap(self.pressed_pixmap)
            event.accept()
            return
        super().mousePressEvent(event)

    def contextMenuEvent(self, event):
        menu = QMenu(self)
        close_action = menu.addAction("关闭")
        chosen = menu.exec(event.globalPos())
        if chosen == close_action:
            if self.overlay is not None:
                self.overlay.close()
            if self.bubble is not None:
                self.bubble.close()
            self.close()
            QApplication.quit()
        event.accept()

    def mouseMoveEvent(self, event):
        if self.dragging and (event.buttons() & Qt.LeftButton):
            self.move(event.globalPosition().toPoint() - self.drag_offset)
            if self.bubble is not None:
                self.bubble.reposition()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def moveEvent(self, event):
        if self.bubble is not None:
            self.bubble.reposition()
        super().moveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.dragging:
            self.dragging = False
            self.drag_offset = QPoint()
            self.setCursor(QCursor(Qt.ArrowCursor))
            self._apply_pixmap(self.normal_pixmap)
            event.accept()
            return
        super().mouseReleaseEvent(event)


TRAIL_MAX_FRAMES = 15  # 红色拖尾最多保留 30 帧


class OverlayWidget(QWidget):
    """全屏透明画线层：鼠标穿透，不抢任何输入。"""

    def __init__(self, sticker: StickerWidget):
        super().__init__()
        self.sticker = sticker
        self.line_end = QPoint()
        self.trail: list[QPoint] = []  # 红色拖尾点列，最多 TRAIL_MAX_FRAMES 个点
        self.detections: list[dict] = []  # {"x1","y1","x2","y2","label","conf"}
        self._det_lock = threading.Lock()

        # 手势识别绘制数据（关键点 + 骨骼连线）
        self._gest_lock = threading.Lock()
        self.gesture_points: list[QPoint] = []
        self.gesture_lines: list[tuple[QPoint, QPoint]] = []
        self.gesture_hot_indices: frozenset[int] = frozenset()
        self.gesture_palm_poly: list[QPoint] = []
        self.gesture_right_poly: list[QPoint] = []
        self.gesture_palm_highlight = False
        self.gesture_right_highlight = False
        # 拇指相对全手最高/最低时触发滚轮：在拇指尖外圈画高亮（"up" / "down"）
        self.gesture_thumb_scroll_hl: str | None = None
        # 拇指在掌心触发左键按住时：食指尖处通屏虚线十字（辅助对齐鼠标）
        self.gesture_left_hold_cross = False
        self.gesture_left_hold_cross_at: QPoint | None = None

        # 关键：让这个全屏窗体完全不吃鼠标事件（鼠标会穿透到桌面/其它程序）
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setWindowFlags(
            Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.Tool
            | Qt.WindowTransparentForInput
        )
        self.setAttribute(Qt.WA_TranslucentBackground)

        # 你的环境是“单屏且无缩放”，因此直接使用 primaryScreen，避免坐标换算偏差。
        primary = QApplication.primaryScreen()
        pg = primary.geometry() if primary else QRect(0, 0, 800, 600)
        self.setGeometry(pg)
        self.screen_left = pg.left()
        self.screen_top = pg.top()
        self.screen_w = pg.width()
        self.screen_h = pg.height()

        # Qt 坐标通常是“逻辑像素”，抓屏得到的像素可能与 dpr 有差异。
        # 用 dpr/缩放因子对齐，确保绘制到 overlay 的位置一致。
        try:
            self.dpr = float(primary.devicePixelRatio()) if primary else 1.0
        except Exception:
            self.dpr = 1.0
        if self.dpr <= 0:
            self.dpr = 1.0

        # overlay 在“物理像素坐标系”的几何（用于把截图框映射到这里）
        self.physical_left = int(self.screen_left * self.dpr)
        self.physical_top = int(self.screen_top * self.dpr)
        self.physical_w = int(self.screen_w * self.dpr)
        self.physical_h = int(self.screen_h * self.dpr)

        self.cursor_timer = QTimer(self)
        self.cursor_timer.setInterval(11)  # ~90 FPS，与手势采集目标帧率相近
        self.cursor_timer.timeout.connect(self._tick)
        self.cursor_timer.start()

    def set_detections(self, dets: list[dict]):
        with self._det_lock:
            self.detections = dets

    def set_gesture(
        self,
        points: list[QPoint],
        lines: list[tuple[QPoint, QPoint]],
        *,
        palm_polygon: list[QPoint] | None = None,
        right_polygon: list[QPoint] | None = None,
        palm_highlight: bool = False,
        right_highlight: bool = False,
        hot_indices: frozenset[int] | set[int] | None = None,
        thumb_scroll_highlight: str | None = None,
        left_hold_crosshair: bool = False,
        left_hold_cross_center: QPoint | None = None,
    ):
        with self._gest_lock:
            self.gesture_points = points
            self.gesture_lines = lines
            self.gesture_hot_indices = frozenset(hot_indices) if hot_indices else frozenset()
            self.gesture_palm_poly = list(palm_polygon) if palm_polygon else []
            self.gesture_right_poly = list(right_polygon) if right_polygon else []
            self.gesture_palm_highlight = bool(palm_highlight)
            self.gesture_right_highlight = bool(right_highlight)
            self.gesture_thumb_scroll_hl = thumb_scroll_highlight
            self.gesture_left_hold_cross = bool(left_hold_crosshair)
            if left_hold_cross_center is not None:
                p = left_hold_cross_center
                self.gesture_left_hold_cross_at = QPoint(p.x(), p.y())
            else:
                self.gesture_left_hold_cross_at = None
        # 不直接调用 update()，让已有 cursor_timer 的刷新来完成绘制（避免跨线程 UI 操作风险）

    def _tick(self):
        pos = self.mapFromGlobal(QCursor.pos())
        self.line_end = pos
        self.trail.append(QPoint(pos.x(), pos.y()))
        while len(self.trail) > TRAIL_MAX_FRAMES:
            self.trail.pop(0)  # 每帧从尾部消耗一帧
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)

        start = self.mapFromGlobal(self.sticker.top_center_global())
        start_bottom = self.mapFromGlobal(self.sticker.bottom_center_global())

        # 蓝色：挂件上缘中点 -> 当前鼠标
        # 透明度调整为 50%
        pen = QPen(QColor(0, 180, 255, 128))
        pen.setWidth(3)
        pen.setCapStyle(Qt.RoundCap)
        painter.setPen(pen)
        painter.drawLine(start, self.line_end)
        painter.drawLine(start_bottom, self.line_end)

        # 红色拖尾：鼠标划过轨迹，最多 30 帧，每帧从尾部消耗
        if len(self.trail) >= 2:
            # 透明度调整为 50%
            pen = QPen(QColor(220, 60, 60, 128))
            pen.setWidth(4)
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            painter.setPen(pen)
            for i in range(len(self.trail) - 1):
                painter.drawLine(self.trail[i], self.trail[i + 1])

        # YOLO 检测框：det 的坐标存的是 overlay 的“局部坐标”（基于截图帧左上角）
        with self._det_lock:
            dets = list(self.detections)

        if dets:
            font = QFont("Microsoft YaHei", 12)
            painter.setFont(font)

            for det in dets:
                # detections 存在 overlay 的“物理像素坐标系”，这里换算回逻辑像素坐标绘制
                x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
                x1 = x1 / self.dpr
                y1 = y1 / self.dpr
                x2 = x2 / self.dpr
                y2 = y2 / self.dpr
                x_min = min(x1, x2)
                y_min = min(y1, y2)
                x_max = max(x1, x2)
                y_max = max(y1, y2)
                label = det.get("label", "")
                conf = det.get("conf", 0.0)

                # 颜色：按类别做一个简单区分（加深不透明度 + 线条更粗更醒目）
                cls = det.get("cls", 0)
                c = QColor.fromRgb(255 - (cls * 37) % 255, (cls * 61) % 255, (cls * 91) % 255, 220)

                pen = QPen(c, 3)
                pen.setCapStyle(Qt.RoundCap)
                painter.setPen(pen)
                painter.setBrush(Qt.NoBrush)

                painter.drawRect(x_min, y_min, x_max - x_min, y_max - y_min)

                text = f"{label} {conf:.2f}"
                # 文本背景（半透明）
                metrics = painter.fontMetrics()
                tw = metrics.horizontalAdvance(text)
                th = metrics.height()
                tx = x_min
                ty = max(0, y_min - th)

                bg = QColor(0, 0, 0, 120)
                painter.setBrush(bg)
                painter.setPen(Qt.NoPen)
                painter.drawRect(tx, ty, tw + 6, th + 4)

                painter.setPen(QPen(QColor(255, 255, 255, 210), 1))
                painter.drawText(tx + 3, ty + th, text)

                painter.setBrush(Qt.NoBrush)

        # 手势左键按住：食指尖通屏虚线十字（半透明红，在手势骨架下层绘制）
        with self._gest_lock:
            g_left_cross = self.gesture_left_hold_cross
            g_left_cross_at = self.gesture_left_hold_cross_at
        if g_left_cross and g_left_cross_at is not None:
            cx = int(g_left_cross_at.x())
            cy = int(g_left_cross_at.y())
            ww = max(1, self.width())
            hh = max(1, self.height())
            cross_pen = QPen(QColor(220, 60, 60, 165))
            cross_pen.setWidth(3)
            cross_pen.setStyle(Qt.DashLine)
            cross_pen.setDashPattern([8, 6])
            cross_pen.setCapStyle(Qt.FlatCap)
            painter.setPen(cross_pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawLine(cx, 0, cx, hh - 1)
            painter.drawLine(0, cy, ww - 1, cy)

        # 手势识别：关键点和骨骼连线（QPen 方式）
        with self._gest_lock:
            gpts = list(self.gesture_points)
            glines = list(self.gesture_lines)
            ghot = self.gesture_hot_indices
            gpalm = list(self.gesture_palm_poly)
            gright = list(self.gesture_right_poly)
            gpalm_hl = self.gesture_palm_highlight
            gright_hl = self.gesture_right_highlight
            g_thumb_scroll = self.gesture_thumb_scroll_hl

        if gpts:
            # 区域高亮：拇指在掌心/右键区时显示，撤出即消失
            if gpalm_hl and len(gpalm) >= 3:
                painter.setPen(QPen(QColor(255, 230, 120, 220), 2))
                painter.setBrush(QBrush(QColor(255, 230, 120, 70)))
                painter.drawPolygon(gpalm)
                painter.setBrush(Qt.NoBrush)
            if gright_hl and len(gright) >= 3:
                painter.setPen(QPen(QColor(120, 255, 180, 220), 2))
                painter.setBrush(QBrush(QColor(120, 255, 180, 70)))
                painter.drawPolygon(gright)
                painter.setBrush(Qt.NoBrush)

            # 骨骼连线加粗
            pen_line = QPen(QColor(255, 182, 193, 190), 5)  # 淡粉色
            pen_line.setCapStyle(Qt.RoundCap)
            painter.setPen(pen_line)
            painter.setBrush(Qt.NoBrush)
            for p1, p2 in glines:
                painter.drawLine(p1, p2)

            # 关节点：拇指尖(4)、食指尖(8)保持较大；其余略小
            r_tip = 7
            r_other = 5
            col_blue = QColor(40, 120, 255, 230)
            col_red = QColor(230, 30, 30, 235)
            for i, p in enumerate(gpts):
                r = r_tip if i in (4, 8) else r_other
                pw = 3 if i in (4, 8) else 2
                if i in ghot:
                    painter.setPen(QPen(col_red, pw))
                    painter.setBrush(QBrush(col_red))
                else:
                    painter.setPen(QPen(col_blue, pw))
                    painter.setBrush(QBrush(col_blue))
                painter.drawEllipse(p, r, r)
            painter.setBrush(Qt.NoBrush)

            # 拇指触发滚轮时：在拇指尖外再画一圈高亮（向上/向下同一套样式）
            if g_thumb_scroll and len(gpts) > 4:
                p4 = gpts[4]
                r_ring = r_tip + 10
                ring_col = QColor(255, 200, 80, 240)
                ring_pen = QPen(ring_col, 4)
                ring_pen.setCapStyle(Qt.RoundCap)
                painter.setPen(ring_pen)
                painter.setBrush(Qt.NoBrush)
                painter.drawEllipse(p4, r_ring, r_ring)

def _wheel_scroll(delta: int) -> None:
    """Windows 鼠标滚轮：delta=+WHEEL_DELTA 向上 / 负值向下。"""
    try:
        MOUSEEVENTF_WHEEL = 0x0800
        ctypes.windll.user32.mouse_event(MOUSEEVENTF_WHEEL, 0, 0, int(delta), 0)
    except Exception:
        pass


def _set_cursor_pos(x: int, y: int) -> None:
    try:
        ctypes.windll.user32.SetCursorPos(int(x), int(y))
    except Exception:
        pass


def _mouse_left_down() -> None:
    try:
        MOUSEEVENTF_LEFTDOWN = 0x0002
        ctypes.windll.user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
    except Exception:
        pass


def _mouse_left_up() -> None:
    try:
        MOUSEEVENTF_LEFTUP = 0x0004
        ctypes.windll.user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
    except Exception:
        pass


def _mouse_right_down() -> None:
    try:
        MOUSEEVENTF_RIGHTDOWN = 0x0008
        ctypes.windll.user32.mouse_event(MOUSEEVENTF_RIGHTDOWN, 0, 0, 0, 0)
    except Exception:
        pass


def _mouse_right_up() -> None:
    try:
        MOUSEEVENTF_RIGHTUP = 0x0010
        ctypes.windll.user32.mouse_event(MOUSEEVENTF_RIGHTUP, 0, 0, 0, 0)
    except Exception:
        pass


def _point_in_polygon(px: float, py: float, poly: list[tuple[float, float]]) -> bool:
    """射线法判断点是否在多边形内（poly 为顶点序列）。"""
    n = len(poly)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        dy = yj - yi
        if abs(dy) < 1e-12:
            dy = 1e-12 if dy >= 0 else -1e-12
        intersect = ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / dy + xi)
        if intersect:
            inside = not inside
        j = i
    return inside


if __name__ == "__main__":
    # 资源路径（Qt 资源前缀 :/）
    image_path = r":/res/resources/哎呀妈呀.png"

    # 尽量禁用 Qt 高 DPI 缩放，避免截图像素与 Qt 画布坐标不一致（Qt 6.8+ 会弃用该枚举，仅抑制告警）
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        QApplication.setAttribute(Qt.AA_DisableHighDpiScaling, True)
    app = QApplication(sys.argv)
    sticker = StickerWidget(image_path)
    overlay = OverlayWidget(sticker)
    sticker.overlay = overlay
    bubble = BubbleWidget(
        sticker,
        ["你先听我说","有事call我VX: LMLtoo","师夷长技以制夷"],
        interval_ms=2000,
    )
    sticker.bubble = bubble

    overlay.show()
    bubble.show()
    sticker.show()

    # -------------------------
    # YOLOv8n：20 FPS 全屏截图检测 + 画框
    # -------------------------
    if not ULTRALYTICS_AVAILABLE:
        print("缺少 ultralytics 或 numpy，跳过检测。")
        print("建议安装：pip install ultralytics numpy")
        sys.exit(app.exec())

    stop_event = threading.Event()
    detect_enabled = threading.Event()
    detect_enabled.clear()  # 默认关闭：只有点击“屏幕识别”才激活

    def _on_recognition_toggled(checked: bool):
        if checked:
            detect_enabled.set()
        else:
            detect_enabled.clear()
            overlay.set_detections([])

    sticker.recognition_btn.toggled.connect(_on_recognition_toggled)

    gesture_enabled = threading.Event()
    gesture_enabled.clear()  # 默认关闭：不启动摄像头识别

    def _on_gesture_toggled(checked: bool):
        if checked:
            if not MEDIA_PIPE_AVAILABLE or not OPENCV_AVAILABLE:
                print("缺少 mediapipe 或 opencv，无法启用手势识别。")
                print("建议安装：pip install mediapipe opencv-python")
                # 取消勾选
                sticker.gesture_btn.blockSignals(True)
                sticker.gesture_btn.setChecked(False)
                sticker.gesture_btn.blockSignals(False)
                return
            gesture_enabled.set()
        else:
            gesture_enabled.clear()
            overlay.set_gesture([], [])

    sticker.gesture_btn.toggled.connect(_on_gesture_toggled)

    def detect_loop():
        imgsz = 416
        conf_thres = 0.15  # 先放宽阈值方便验证检出效果
        interval = 1 / 30.0  # 30 FPS 截图 + 推理

        model = None
        model_path_loaded = ""
        names = {}
        primary = QApplication.primaryScreen()
        if primary is None:
            return

        # Qt 抓屏：抓主屏区域（与 overlay 的几何保持一致）
        cap_left = overlay.screen_left
        cap_top = overlay.screen_top
        cap_w = overlay.screen_w
        cap_h = overlay.screen_h

        debug_dir = os.path.join(_get_runtime_base_dir(), "debug")
        os.makedirs(debug_dir, exist_ok=True)
        last_debug_save = 0.0
        while not stop_event.is_set():
            if not detect_enabled.is_set():
                overlay.set_detections([])
                time.sleep(0.1)
                continue

            # 每次开启识别时按当前设置加载/切换模型
            desired_model_path = sticker.yolo_model_path.strip()
            if (model is None) or (desired_model_path != model_path_loaded):
                try:
                    model = YOLO(desired_model_path)
                    model_path_loaded = desired_model_path
                    names = model.names if hasattr(model, "names") else {}
                    print(f"YOLO模型已加载: {model_path_loaded}")
                except Exception as e:
                    overlay.set_detections([])
                    print(f"YOLO模型加载失败: {desired_model_path}")
                    print(e)
                    time.sleep(0.5)
                    continue

            t0 = time.perf_counter()

            pixmap = primary.grabWindow(0, cap_left, cap_top, cap_w, cap_h)
            if pixmap.isNull():
                time.sleep(0.01)
                continue

            # QPixmap -> QImage -> numpy：得到 RGBA，然后转成 BGR 喂给 YOLO
            qimg = pixmap.toImage().convertToFormat(QImage.Format_RGBA8888)
            w = qimg.width()
            h = qimg.height()
            ptr = qimg.bits()
            # PySide6 不同版本：qimg.bits() 可能是 sip.voidptr(有 setsize) 或 memoryview(无 setsize)。
            # 另外，QImage 可能每行有对齐填充，用 bytesPerLine 截断到 w*4。
            bytes_per_line = qimg.bytesPerLine()
            if hasattr(ptr, "setsize"):
                ptr.setsize(qimg.byteCount())

            buf = np.frombuffer(ptr, np.uint8)
            expected = bytes_per_line * h
            if buf.size < expected:
                # 尝试退化：用实际可用大小，但必须能 reshape 到 (h, w, 4)
                expected = buf.size - (buf.size % (w * 4))
            buf = buf[:expected]
            rgba = buf.reshape((h, bytes_per_line))[:, : w * 4].reshape((h, w, 4))

            # RGBA -> BGR（cv2 / ultralytics 常见输入习惯）
            frame_bgr = rgba[:, :, [2, 1, 0]]
            frame_bgr = np.ascontiguousarray(frame_bgr)

            results = model.predict(frame_bgr, imgsz=imgsz, conf=conf_thres, verbose=False) if model is not None else []
            dets = []

            if results:
                r = results[0]
                if r.boxes is not None and len(r.boxes) > 0:
                    boxes = r.boxes.xyxy.cpu().numpy()
                    clss = r.boxes.cls.cpu().numpy().astype(int)
                    confs = r.boxes.conf.cpu().numpy()

                    # 将 YOLO 输出（基于当前截图像素尺寸）映射回 overlay 的“物理像素坐标系”
                    sx = overlay.physical_w / float(w) if w else 1.0
                    sy = overlay.physical_h / float(h) if h else 1.0

                    for (x1, y1, x2, y2), cls_id, cf in zip(boxes, clss, confs):
                        ix1 = int(x1 * sx)
                        iy1 = int(y1 * sy)
                        ix2 = int(x2 * sx)
                        iy2 = int(y2 * sy)
                        if ix2 <= ix1 or iy2 <= iy1:
                            continue

                        label = names.get(cls_id, str(cls_id))
                        dets.append(
                            {
                                "x1": ix1,
                                "y1": iy1,
                                "x2": ix2,
                                "y2": iy2,
                                "cls": cls_id,
                                "label": label,
                                "conf": float(cf),
                            }
                        )

            # 调试：每 2 秒保存一次带框的截图（用 opencv 生成更直观）
            if OPENCV_AVAILABLE:
                now = time.time()
                if now - last_debug_save > 2.0:
                    last_debug_save = now
                    try:
                        debug = frame_bgr.copy()  # BGR
                        if dets:
                            for d in dets:
                                cv2.rectangle(
                                    debug,
                                    (d["x1"], d["y1"]),
                                    (d["x2"], d["y2"]),
                                    (0, 0, 255),
                                    2,
                                )
                                txt = f'{d.get("label","")} {d.get("conf",0):.2f}'
                                cv2.putText(
                                    debug,
                                    txt,
                                    (d["x1"], max(0, d["y1"] - 5)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5,
                                    (255, 255, 255),
                                    1,
                                    cv2.LINE_AA,
                                )
                        cv2.imwrite(
                            os.path.join(debug_dir, "debug_yolo_boxes.png"), debug
                        )
                    except Exception:
                        pass

            elif not dets:
                # 每 2 秒最多保存一次，避免磁盘刷爆
                now = time.time()
                if now - last_debug_save > 2.0:
                    last_debug_save = now
                    try:
                        # 保存为 BGR -> RGB 以便 Windows 画图更直观
                        rgb = frame_bgr[:, :, ::-1]
                        from PIL import Image

                        Image.fromarray(rgb).save(
                            os.path.join(debug_dir, "debug_yolo.png")
                        )
                    except Exception:
                        pass

            overlay.set_detections(dets)

            dt = time.perf_counter() - t0
            sleep_s = interval - dt
            if sleep_s > 0:
                time.sleep(sleep_s)

    th = threading.Thread(target=detect_loop, daemon=True)
    th.start()

    def gesture_loop():
        if not MEDIA_PIPE_AVAILABLE or not OPENCV_AVAILABLE:
            return

        cap = None
        cap_index: int | None = None

        # mediapipe 的手部关键点为 21 个：连接对照（从 hands_connections.py 的 HAND_CONNECTIONS）
        connections = [
            (0, 1), (0, 5), (9, 13), (13, 17), (5, 9), (0, 17),
            (1, 5),
            (1, 2), (2, 3), (3, 4),
            (5, 6), (6, 7), (7, 8),
            (9, 10), (10, 11), (11, 12),
            (13, 14), (14, 15), (15, 16),
            (17, 18), (18, 19), (19, 20),
        ]

        # 掌心多边形：拇指入内 → 延迟后按住右键；5→6→10→9：拇指入内立即按住左键
        PALM_POLYGON_IDX = (0, 1, 5, 9, 13, 17)
        THUMB_RIGHT_ZONE_IDX = (5, 6, 10, 9)
        INDEX_TIP_IDX = 8
        THUMB_TIP_IDX = 4
        PALM_RIGHT_CLICK_DELAY_S = 0.3  # 掌心内触发右键前的延迟

        # 优先使用 Tasks HandLandmarker（对应你贴的最新 MediaPipe 内部 C API 迁移方向）
        hand_landmarker = None
        model_path = ""
        mp_asset_path = ""
        try:
            hand_landmarker_task_url = (
                "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/"
                "float16/1/hand_landmarker.task"
            )
            model_path = _hand_landmarker_task_path()
            if not os.path.isfile(model_path):
                print(f"手势识别：正在下载模型到 {model_path} …")
                urllib.request.urlretrieve(hand_landmarker_task_url, model_path)

            mp_asset_path = _mediapipe_hand_task_load_path(model_path)
            if mp_asset_path != model_path:
                print(f"手势识别：已复制模型到 ASCII 缓存路径（供 MediaPipe 打开）: {mp_asset_path}")

            # mediapipe.tasks.vision.HandLandmarker
            HandLandmarker = mp.tasks.vision.HandLandmarker
            # 显式设置 Tasks 参数（更稳：阈值更高；代价：更“挑手”一点）
            try:
                BaseOptions = mp.tasks.BaseOptions
                HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
                VisionRunningMode = mp.tasks.vision.RunningMode
                options = HandLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=mp_asset_path),
                    running_mode=VisionRunningMode.IMAGE,
                    num_hands=1,
                    min_hand_detection_confidence=0.75,
                    min_hand_presence_confidence=0.75,
                    min_tracking_confidence=0.85,
                )
                hand_landmarker = HandLandmarker.create_from_options(options)
            except Exception:
                hand_landmarker = HandLandmarker.create_from_model_path(mp_asset_path)
        except Exception as e:
            hand_landmarker = None
            detail = mp_asset_path or model_path or "(未知)"
            print(f"手势识别：HandLandmarker 模型加载失败（MediaPipe 路径: {detail}）: {e}")

        # 回退：如果 Tasks 不可用，仍尝试使用旧 solutions API
        hands = None
        if hand_landmarker is None:
            try:
                mp_hands = mp.solutions.hands
                hands = mp_hands.Hands(
                    static_image_mode=False,
                    max_num_hands=1,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
            except Exception:
                hands = None

        gesture_left_down = False
        gesture_right_down = False
        palm_right_enter_t: float | None = None  # 掌心区：延迟后触发右键
        # 拇指滚轮：进入姿态瞬时滚一次 → 间隔 FIRST_GAP → 再按 REPEAT 连续滚（便于 PPT 翻页）
        prev_thumb_scroll_mode: str | None = None
        next_thumb_wheel_t = 0.0
        THUMB_SCROLL_FIRST_GAP_S = 0.6
        THUMB_SCROLL_REPEAT_S = 0.15
        # EMA 平滑：降低关键点颤抖（alpha 越小越稳但延迟越大）
        ema_alpha = 0.45
        ema_norm: list[tuple[float, float]] | None = None

        def _is_palm_open(norm: list[tuple[float, float]]) -> bool:
            """四指掌指到指尖比掌指到腕更远 → 视为手掌摊开（用于食指绑鼠标）。"""
            if len(norm) < 21:
                return False
            w = norm[0]

            def finger_extended(tip: int, pip: int, mcp: int) -> bool:
                def d2(a: tuple[float, float], b: tuple[float, float]) -> float:
                    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2

                return d2(norm[tip], w) > d2(norm[pip], w) + 0.0012

            return (
                finger_extended(8, 6, 5)
                and finger_extended(12, 10, 9)
                and finger_extended(16, 14, 13)
                and finger_extended(20, 18, 17)
            )

        def _ema_update_from_landmarks(lms) -> None:
            nonlocal ema_norm
            cur = [(float(lms[i].x), float(lms[i].y)) for i in range(21)]
            if ema_norm is None or len(ema_norm) != 21:
                ema_norm = cur
                return
            a = float(ema_alpha)
            ema_norm = [
                (a * cx + (1.0 - a) * px, a * cy + (1.0 - a) * py)
                for (cx, cy), (px, py) in zip(cur, ema_norm)
            ]

        def _qpoints_from_landmarks(lms) -> list[QPoint]:
            # 使用 EMA 后的归一化坐标（更稳定）
            if ema_norm is not None and len(ema_norm) == 21:
                norm = ema_norm
                return [
                    QPoint(
                        max(0, min(overlay.screen_w - 1, int(nx * overlay.screen_w))),
                        max(0, min(overlay.screen_h - 1, int(ny * overlay.screen_h))),
                    )
                    for (nx, ny) in norm
                ]
            # 退化：不使用 EMA
            out: list[QPoint] = []
            for i in range(21):
                x = int(float(lms[i].x) * overlay.screen_w)
                y = int(float(lms[i].y) * overlay.screen_h)
                out.append(
                    QPoint(
                        max(0, min(overlay.screen_w - 1, x)),
                        max(0, min(overlay.screen_h - 1, y)),
                    )
                )
            return out

        # 手势采集目标帧率（上限节拍；实际帧率受摄像头/MediaPipe 耗时限制；可调）
        gesture_target_fps = 90.0
        gesture_frame_interval = 1.0 / gesture_target_fps

        while not stop_event.is_set():
            if not gesture_enabled.is_set():
                if gesture_left_down:
                    _mouse_left_up()
                    gesture_left_down = False
                if gesture_right_down:
                    _mouse_right_up()
                    gesture_right_down = False
                palm_right_enter_t = None
                prev_thumb_scroll_mode = None
                next_thumb_wheel_t = 0.0
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cap = None
                overlay.set_gesture([], [])
                time.sleep(0.1)
                continue

            if cap is None:
                cap_index = int(sticker.camera_index)
                cap = cv2.VideoCapture(cap_index)
                # 缓冲区=1：尽量读“最新帧”，减少在手部停顿后画面“跟不上”的拖影感
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
                if not cap.isOpened():
                    overlay.set_gesture([], [])
                    cap.release()
                    cap = None
                    cap_index = None
                    time.sleep(1.0)
                    continue
            elif cap_index != int(sticker.camera_index):
                try:
                    cap.release()
                except Exception:
                    pass
                cap = None
                cap_index = None
                time.sleep(0.05)
                continue

            frame_t0 = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.002)
                continue

            # 镜像更符合人眼习惯；你若不想镜像可删除这一行
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            pts: list[QPoint] = []
            lines: list[tuple[QPoint, QPoint]] = []
            hand_landmarks = None
            thumb_in_palm = False
            thumb_in_right_zone = False
            palm_open = False
            thumb_scroll_mode: str | None = None
            palm_poly_points: list[QPoint] = []
            right_poly_points: list[QPoint] = []

            if hand_landmarker is not None:
                # Tasks API：同步 detect
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                try:
                    res = hand_landmarker.detect(mp_image)
                except RuntimeError as e:
                    # 某些环境下，MediaPipe Tasks 的内部 executor 可能在关闭/退出流程中被销毁，
                    # 导致无法再提交新 future。此时禁用 Tasks 并尽量回退到 solutions。
                    if "cannot schedule new futures after shutdown" in str(e):
                        hand_landmarker = None
                        if hands is None:
                            try:
                                mp_hands = mp.solutions.hands
                                hands = mp_hands.Hands(
                                    static_image_mode=False,
                                    max_num_hands=1,
                                    min_detection_confidence=0.5,
                                    min_tracking_confidence=0.5,
                                )
                            except Exception:
                                hands = None
                        # 下一帧继续尝试 solutions
                        continue
                    raise

                if getattr(res, "hand_landmarks", None):
                    hand_landmarks = res.hand_landmarks[0]

            elif hands is not None:
                # Solutions API 回退
                res = hands.process(rgb)
                if res.multi_hand_landmarks:
                    hand_landmarks = res.multi_hand_landmarks[0].landmark

            # 没有手：重置 EMA，避免下一次出现“惯性漂移”
            if hand_landmarks is None:
                ema_norm = None
                if gesture_left_down:
                    _mouse_left_up()
                    gesture_left_down = False
                if gesture_right_down:
                    _mouse_right_up()
                    gesture_right_down = False
                palm_right_enter_t = None
                prev_thumb_scroll_mode = None
                next_thumb_wheel_t = 0.0
            else:
                try:
                    _ema_update_from_landmarks(hand_landmarks)
                except Exception:
                    pass
                pts = _qpoints_from_landmarks(hand_landmarks)
                lines = [(pts[a], pts[b]) for a, b in connections]

                if ema_norm is not None and len(ema_norm) == 21:
                    palm_open = _is_palm_open(ema_norm)
                    palm_poly = [ema_norm[i] for i in PALM_POLYGON_IDX]
                    if len(pts) > max(PALM_POLYGON_IDX):
                        palm_poly_points = [pts[i] for i in PALM_POLYGON_IDX]
                    thumb_in_palm = _point_in_polygon(
                        ema_norm[THUMB_TIP_IDX][0],
                        ema_norm[THUMB_TIP_IDX][1],
                        palm_poly,
                    )
                    right_zone_poly = [ema_norm[i] for i in THUMB_RIGHT_ZONE_IDX]
                    if len(pts) > max(THUMB_RIGHT_ZONE_IDX):
                        right_poly_points = [pts[i] for i in THUMB_RIGHT_ZONE_IDX]
                    thumb_in_right_zone = _point_in_polygon(
                        ema_norm[THUMB_TIP_IDX][0],
                        ema_norm[THUMB_TIP_IDX][1],
                        right_zone_poly,
                    )

                    # 拇指尖 y 低于所有其它关节 → 在画面上更靠上 → 向上滚轮；高于所有其它 → 向下滚轮
                    ty = ema_norm[THUMB_TIP_IDX][1]
                    others_y = [ema_norm[i][1] for i in range(21) if i != THUMB_TIP_IDX]
                    mn_y = min(others_y)
                    mx_y = max(others_y)
                    eps = 1e-5
                    if ty < mn_y - eps:
                        thumb_scroll_mode = "up"
                    elif ty > mx_y + eps:
                        thumb_scroll_mode = "down"

                    # 手掌摊开：食指指尖绑定鼠标（与画面一致用 EMA）
                    if palm_open:
                        nx, ny = ema_norm[INDEX_TIP_IDX]
                        lx_local = nx * overlay.screen_w
                        ly_local = ny * overlay.screen_h
                        lgx = float(overlay.screen_left) + lx_local
                        lgy = float(overlay.screen_top) + ly_local
                        dpr = float(overlay.dpr)
                        if abs(dpr - 1.0) > 0.01:
                            gx = int(round(lgx * dpr))
                            gy = int(round(lgy * dpr))
                        else:
                            gx = int(round(lgx))
                            gy = int(round(lgy))
                        _set_cursor_pos(gx, gy)

                    # 左键区优先：5,6,10,9 内立即按下左键，离开则松开
                    if thumb_in_right_zone:
                        palm_right_enter_t = None
                        if gesture_right_down:
                            _mouse_right_up()
                            gesture_right_down = False
                        if not gesture_left_down:
                            _mouse_left_down()
                            gesture_left_down = True
                    else:
                        if gesture_left_down:
                            _mouse_left_up()
                            gesture_left_down = False
                        # 大拇指尖在掌心（且不在左键区）：右键延迟 PALM_RIGHT_CLICK_DELAY_S 后按住，离开掌心松开
                        if thumb_in_palm:
                            if palm_right_enter_t is None:
                                palm_right_enter_t = time.time()
                            if (not gesture_right_down) and (
                                time.time() - palm_right_enter_t >= PALM_RIGHT_CLICK_DELAY_S
                            ):
                                _mouse_right_down()
                                gesture_right_down = True
                        else:
                            palm_right_enter_t = None
                            if gesture_right_down:
                                _mouse_right_up()
                                gesture_right_down = False

            # 拇指滚轮：新手势/换方向 → 立即滚一次；0.6s 后按 0.15s 连续滚
            if thumb_scroll_mode is not None:
                now_tw = time.time()
                if thumb_scroll_mode != prev_thumb_scroll_mode:
                    _wheel_scroll(120 if thumb_scroll_mode == "up" else -120)
                    prev_thumb_scroll_mode = thumb_scroll_mode
                    next_thumb_wheel_t = now_tw + THUMB_SCROLL_FIRST_GAP_S
                elif now_tw >= next_thumb_wheel_t:
                    _wheel_scroll(120 if thumb_scroll_mode == "up" else -120)
                    next_thumb_wheel_t = now_tw + THUMB_SCROLL_REPEAT_S
            else:
                prev_thumb_scroll_mode = None

            hot: set[int] = set()
            if pts:
                if palm_open:
                    hot.add(INDEX_TIP_IDX)
                if thumb_in_palm or thumb_in_right_zone:
                    hot.add(THUMB_TIP_IDX)
                if thumb_scroll_mode is not None:
                    hot.add(THUMB_TIP_IDX)

            # 左键按住：食指尖通屏十字（与 pts[8] 同坐标系）
            cross_center = None
            if gesture_left_down and len(pts) > INDEX_TIP_IDX:
                cross_center = pts[INDEX_TIP_IDX]

            if pts:
                overlay.set_gesture(
                    pts,
                    lines,
                    palm_polygon=palm_poly_points,
                    right_polygon=right_poly_points,
                    palm_highlight=thumb_in_palm,
                    right_highlight=thumb_in_right_zone,
                    hot_indices=frozenset(hot),
                    thumb_scroll_highlight=thumb_scroll_mode,
                    left_hold_crosshair=gesture_left_down,
                    left_hold_cross_center=cross_center,
                )
            else:
                overlay.set_gesture(
                    [],
                    [],
                    palm_polygon=[],
                    right_polygon=[],
                    palm_highlight=False,
                    right_highlight=False,
                    hot_indices=frozenset(),
                    thumb_scroll_highlight=None,
                    left_hold_crosshair=False,
                    left_hold_cross_center=None,
                )

            # 按目标 FPS 节拍休眠（处理越快，休眠越长，避免无谓占用；处理慢则不休眠赶进度）
            elapsed = time.perf_counter() - frame_t0
            sleep_s = gesture_frame_interval - elapsed
            if sleep_s > 0:
                time.sleep(sleep_s)

        # 停止前清理
        if gesture_left_down:
            _mouse_left_up()
            gesture_left_down = False
        if gesture_right_down:
            _mouse_right_up()
            gesture_right_down = False
        palm_right_enter_t = None
        try:
            if cap is not None:
                cap.release()
        except Exception:
            pass
        try:
            if hands is not None:
                hands.close()
        except Exception:
            pass
        try:
            if hand_landmarker is not None:
                hand_landmarker.close()
        except Exception:
            pass

    gt = threading.Thread(target=gesture_loop, daemon=True)
    gt.start()

    def _on_quit():
        stop_event.set()

    app.aboutToQuit.connect(_on_quit)
    sys.exit(app.exec())