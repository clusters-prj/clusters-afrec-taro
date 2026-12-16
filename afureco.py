#!/usr/bin/env python3
"""アフレコソフト (Ubuntu / PySide6)"""
import sys
import threading
import time
from pathlib import Path

import cv2
import soundfile as sf
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout,
    QLabel, QMainWindow, QMenu, QMessageBox, QPushButton, QScrollArea, QSizePolicy,
    QSlider, QSpinBox, QVBoxLayout, QWidget)

from core import SR, Engine, Project, load_guide

AHEAD = 5.0  # 先出し秒数


class FrameReader(threading.Thread):
    """指定されたフレーム番号を裏で読み、最新の1枚を保持する。"""

    def __init__(self, path, max_width):
        super().__init__(daemon=True)
        self.cap = cv2.VideoCapture(str(path))
        self.max_width = max_width
        self.want = 0
        self.image = None
        self.alive = True
        self.event = threading.Event()

    def request(self, index):
        if index != self.want:
            self.want = index
            self.event.set()

    def run(self):
        nxt, shown = 0, -1
        while self.alive:
            want = self.want
            if want == shown:
                self.event.wait(0.05)
                self.event.clear()
                continue
            shown = want
            if want < 0:
                self.image = None
                continue
            if want < nxt or want > nxt + 90:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, want)
                nxt = want
            while nxt < want and self.cap.grab():
                nxt += 1
            ok, frame = self.cap.read()
            if not ok:
                self.image = None
                continue
            nxt += 1
            h, w = frame.shape[:2]
            if w > self.max_width:
                frame = cv2.resize(frame, (self.max_width, h * self.max_width // w),
                                   interpolation=cv2.INTER_AREA)
            h, w = frame.shape[:2]
            self.image = QImage(frame.data, w, h, w * 3, QImage.Format_BGR888).copy()
        self.cap.release()

    def close(self):
        self.alive = False
        self.event.set()
        self.join(timeout=2)


class VideoView(QWidget):
    def __init__(self, title, min_w, min_h):
        super().__init__()
        self.title, self.image, self.overlay, self.note = title, None, "", ""
        self.setMinimumSize(min_w, min_h)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("black"))
        if self.image:
            s = self.image.size().scaled(self.size(), Qt.KeepAspectRatio)
            r = QRectF((self.width() - s.width()) / 2, (self.height() - s.height()) / 2,
                       s.width(), s.height())
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.drawImage(r, self.image)
        else:
            p.setPen(QColor("#777"))
            p.drawText(self.rect(), Qt.AlignCenter, self.note)
        p.fillRect(0, 0, 76, 24, QColor(0, 0, 0, 170))
        p.setPen(QColor("white"))
        p.drawText(QRectF(0, 0, 76, 24), Qt.AlignCenter, self.title)
        if self.overlay:
            f = QFont(self.font())
            f.setPixelSize(max(40, self.height() // 3))
            f.setBold(True)
            p.setFont(f)
            p.setPen(QColor("#ffd400"))
            p.drawText(self.rect(), Qt.AlignCenter, self.overlay)


class Meter(QWidget):
    """アタックは即時、リリースはゆっくり。ピークは1秒保持してから落とす。"""
    FALL_DB = 24.0   # 1秒あたりの下がり幅
    HOLD = 1.0       # ピークマークの保持秒数

    def __init__(self):
        super().__init__()
        self.db, self.peak_db, self.peak_at = -90.0, -90.0, 0.0
        self.last = time.monotonic()
        self.clip = False
        self.setFixedHeight(18)

    def feed(self, level):
        import math
        now = time.monotonic()
        dt, self.last = now - self.last, now
        db = 20 * math.log10(max(level, 1e-6))
        self.db = db if db > self.db else max(db, self.db - self.FALL_DB * dt)
        if db >= self.peak_db or now - self.peak_at > self.HOLD:
            self.peak_db, self.peak_at = (db, now) if db >= self.peak_db else (self.db, now)

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#222"))

        def pos(db):
            return self.width() * min(1.0, max(0.0, (db + 60) / 60))

        color = "#e53935" if self.db > -3 else "#fdd835" if self.db > -12 else "#43a047"
        p.fillRect(QRectF(0, 0, pos(self.db), self.height()), QColor(color))
        p.fillRect(QRectF(pos(self.peak_db) - 2, 0, 2, self.height()), QColor("white"))
        p.setPen(QColor("white"))
        p.drawText(self.rect(), Qt.AlignCenter, "CLIP!" if self.clip else "MIC")


class Timeline(QWidget):
    """テイクセレクター。1テイク1段。緑が採用中の区間。"""
    seek = Signal(int)
    changed = Signal()
    audition = Signal(int)
    LEFT, TOP, ROW = 90, 24, 30

    def __init__(self, engine):
        super().__init__()
        self.engine = engine
        self.drag = None  # (take_id or None, start, end)
        self.zoom, self.area = 1.0, None  # areaはスクロールエリア（Mainが設定）
        self.setMouseTracking(True)

    def hbar(self):
        return self.area.horizontalScrollBar()

    def set_zoom(self, z, anchor=None):
        """anchor=(サンプル, 表示内のx)を指定すると、その点を動かさずに拡大縮小する。"""
        z = min(400.0, max(1.0, z))
        if anchor is None:
            anchor = (self.engine.pos, self.x_of(self.engine.pos) - self.hbar().value())
        self.zoom = z
        self.setMinimumWidth(int(self.area.viewport().width() * z) if z > 1 else 0)
        self.resize(max(self.minimumWidth(), self.area.viewport().width()), self.height())
        sample, vx = anchor
        QTimer.singleShot(0, lambda: (self.hbar().setValue(int(self.x_of(sample) - vx)),
                                      self.update()))

    def follow(self):
        """再生位置が画面の外に出そうなら、ページ送りする。"""
        if self.zoom <= 1:
            return
        bar, vw = self.hbar(), self.area.viewport().width()
        x = self.x_of(self.engine.pos)
        if x > bar.value() + vw - 30 or x < bar.value() + self.LEFT:
            bar.setValue(int(x - self.LEFT - 20))

    def wheelEvent(self, e):
        if e.modifiers() & Qt.ControlModifier:
            x = e.position().x()
            self.set_zoom(self.zoom * (1.25 if e.angleDelta().y() > 0 else 0.8),
                          (self.sample_at(x), x - self.hbar().value()))
            e.accept()
        else:
            e.ignore()

    def x_of(self, s):
        return self.LEFT + (self.width() - self.LEFT - 8) * s / max(1, self.engine.length)

    def sample_at(self, x):
        v = (x - self.LEFT) / max(1, self.width() - self.LEFT - 8)
        return int(min(1.0, max(0.0, v)) * self.engine.length)

    def refresh(self):
        n = len(self.engine.project.takes) if self.engine.project else 0
        self.setMinimumHeight(self.TOP + self.ROW * (n + 1))
        self.update()

    def take_at(self, y):
        pr = self.engine.project
        i = int((y - self.TOP) // self.ROW) - 1  # 0段目は「採用」
        if pr and y >= self.TOP and 0 <= i < len(pr.takes):
            return pr.takes[i]["id"]
        return None

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#1b1d22"))
        pr, W = self.engine.project, self.width()
        if not pr:
            return
        sec = self.engine.length / SR
        step = next((s for s in (0.1, 0.2, 0.5, 1, 2, 5, 10, 30, 60, 120, 300, 600)
                     if sec / s <= (W - self.LEFT) / 60), 900)
        p.setPen(QColor("#888"))
        for k in range(int(sec / step) + 1):
            t = k * step
            x = self.x_of(round(t * SR))
            p.drawLine(QPointF(x, self.TOP - 6), QPointF(x, self.TOP))
            m, sc = divmod(t, 60)
            p.drawText(QPointF(x + 3, self.TOP - 8),
                       f"{int(m)}:{sc:04.1f}" if step < 1 else f"{int(m)}:{int(sc):02d}")

        def bar(row, s, e, color):
            y = self.TOP + row * self.ROW + 4
            p.fillRect(QRectF(self.x_of(s), y, max(2.0, self.x_of(e) - self.x_of(s)),
                              self.ROW - 8), QColor(color))

        off = self.hbar().value() if self.area else 0
        labels = []

        def label(row, text):
            labels.append((row, text))

        label(0, "採用")
        for s, e, tid in pr.segments:
            bar(0, s, e, "#2e9d57")
            p.setPen(QColor("white"))
            p.drawText(QRectF(self.x_of(s), self.TOP, self.x_of(e) - self.x_of(s), self.ROW),
                       Qt.AlignCenter, f"T{tid}")
        for i, t in enumerate(pr.takes, 1):
            label(i, f"テイク {t['id']}")
            end = t["start"] + t["length"]
            bar(i, t["start"], t["cue"], "#3a3f4a")  # プリロール部分
            bar(i, t["cue"], end, "#5c6f91")
            for s, e, tid in pr.segments:
                if tid == t["id"]:
                    bar(i, s, e, "#2e9d57")
        if self.drag and self.drag[0] is not None and self.drag[1] != self.drag[2]:
            tid, a, b = self.drag
            row = next(i for i, t in enumerate(pr.takes, 1) if t["id"] == tid)
            bar(row, min(a, b), max(a, b), "#ffd40099")
        x = self.x_of(self.engine.pos)
        p.setPen(QColor("#ff5252"))
        p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
        p.fillRect(QRectF(off, 0, self.LEFT - 4, self.height()), QColor("#1b1d22"))
        p.setPen(QColor("#ddd"))
        for row, text in labels:
            p.drawText(QRectF(off + 8, self.TOP + row * self.ROW, self.LEFT - 12, self.ROW),
                       Qt.AlignVCenter, text)

    def mousePressEvent(self, e):
        if not self.engine.project or self.engine.recording or e.button() != Qt.LeftButton:
            return
        s = self.sample_at(e.position().x())
        tid = self.take_at(e.position().y())
        self.drag = (tid, s, s)
        if tid is None:
            self.seek.emit(s)

    def mouseMoveEvent(self, e):
        if self.drag:
            tid, a, _ = self.drag
            s = self.sample_at(e.position().x())
            self.drag = (tid, a, s)
            if tid is None:
                self.seek.emit(s)
            self.update()

    def mouseReleaseEvent(self, e):
        if not self.drag or e.button() != Qt.LeftButton:
            return
        tid, a, b = self.drag
        self.drag = None
        if tid is None:
            return
        if abs(self.x_of(a) - self.x_of(b)) < 4:  # クリック：テイク全体を採用
            self.engine.project.adopt(tid)
        else:                                     # ドラッグ：その区間だけ採用
            self.engine.project.adopt(tid, min(a, b), max(a, b))
        self.changed.emit()

    def contextMenuEvent(self, e):
        tid = self.take_at(e.pos().y())
        if tid is None or self.engine.recording:
            return
        m = QMenu(self)
        listen = m.addAction(f"テイク{tid}を試聴")
        adopt = m.addAction("全体を採用")
        off = m.addAction("採用を外す")
        m.addSeparator()
        delete = m.addAction("削除（trashフォルダへ移動）")
        a = m.exec(e.globalPos())
        if a == listen:
            self.audition.emit(tid)
        elif a == adopt:
            self.engine.project.adopt(tid)
        elif a == off:
            self.engine.project.unadopt(tid)
        elif a == delete:
            with self.engine.lock:
                self.engine.playing = False
                self.engine.project.delete(tid)
        self.changed.emit()


class Main(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("アフレコ")
        self.engine = Engine()
        self.readers = []
        self.fps, self.frames = 30.0, 0
        self.build()
        self.timer = QTimer(self, timeout=self.tick)
        self.timer.start(15)
        self.was_playing = False

    def build(self):
        root = QWidget()
        self.setCentralWidget(root)
        v = QVBoxLayout(root)

        top = QHBoxLayout()
        self.status = QLabel()
        self.status.setAlignment(Qt.AlignCenter)
        self.status.setMinimumWidth(260)
        self.tc = QLabel("00:00:00:00")
        self.tc.setStyleSheet("font: bold 44px monospace; color: #fff; background:#000;"
                              "padding: 2px 16px;")
        top.addWidget(self.status)
        top.addStretch()
        top.addWidget(self.tc)
        v.addLayout(top)

        mid = QHBoxLayout()
        self.main_view = VideoView("メイン", 480, 270)
        self.main_view.note = "「動画を開く」で素材を選んでください"
        self.ahead_view = VideoView("5s後", 240, 135)
        side = QVBoxLayout()
        side.addWidget(self.ahead_view, 1)
        self.meter = Meter()
        side.addWidget(self.meter)
        mid.addWidget(self.main_view, 3)
        mid.addLayout(side, 1)
        v.addLayout(mid, 3)

        def button(layout, text, fn):
            b = QPushButton(text)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(fn)
            layout.addWidget(b)
            return b

        ctl = QHBoxLayout()
        button(ctl, "動画を開く", self.open_dialog)
        button(ctl, "再生/停止 [Space]", self.toggle)
        button(ctl, "● 録音 [R]", self.record)
        button(ctl, "◀ 5秒 [←]", lambda: self.jump(-5))
        button(ctl, "5秒 ▶ [→]", lambda: self.jump(5))
        ctl.addStretch()
        ctl.addWidget(QLabel("プリロール"))
        self.preroll = QDoubleSpinBox(suffix=" 秒", minimum=0, maximum=10, value=3, decimals=1)
        self.preroll.setFocusPolicy(Qt.ClickFocus)
        self.preroll.editingFinished.connect(self.preroll.clearFocus)
        ctl.addWidget(self.preroll)
        button(ctl, "音声を書き出し", self.export_wav)
        button(ctl, "動画を書き出し", self.export_video)
        v.addLayout(ctl)

        opt = QHBoxLayout()
        self.in_dev, self.out_dev = QComboBox(), QComboBox()
        for label, box in (("入力", self.in_dev), ("出力", self.out_dev)):
            opt.addWidget(QLabel(label))
            box.setFocusPolicy(Qt.NoFocus)
            box.setMaximumWidth(230)
            opt.addWidget(box)

        def slider(text, value, fn):
            opt.addWidget(QLabel(text))
            s = QSlider(Qt.Horizontal, maximum=150, value=value)
            s.setFocusPolicy(Qt.NoFocus)
            s.setMaximumWidth(100)
            s.valueChanged.connect(lambda x: fn(x / 100))
            opt.addWidget(s)

        slider("元音声", 80, lambda x: setattr(self.engine, "guide_gain", x))
        slider("テイク音量", 100, lambda x: setattr(self.engine, "take_gain", x))
        hear = QCheckBox("採用テイクを聞く", checked=True)
        hear.setFocusPolicy(Qt.NoFocus)
        hear.toggled.connect(lambda x: setattr(self.engine, "hear_takes", x))
        opt.addWidget(hear)
        opt.addStretch()
        opt.addWidget(QLabel("遅延補正"))
        lat = QSpinBox(suffix=" ms", minimum=-500, maximum=500)
        lat.setFocusPolicy(Qt.ClickFocus)
        lat.editingFinished.connect(lat.clearFocus)
        lat.valueChanged.connect(
            lambda ms: setattr(self.engine, "manual_latency", ms * SR // 1000))
        opt.addWidget(lat)
        v.addLayout(opt)

        self.timeline = Timeline(self.engine)
        self.timeline.seek.connect(self.engine.seek)
        self.timeline.changed.connect(self.timeline.refresh)
        self.timeline.audition.connect(self.audition)
        scroll = QScrollArea(widgetResizable=True)
        scroll.setWidget(self.timeline)
        scroll.setMinimumHeight(170)
        self.timeline.area = scroll
        scroll.horizontalScrollBar().valueChanged.connect(lambda _: self.timeline.update())
        zoom = QHBoxLayout()
        zoom.addWidget(QLabel("タイムライン"))
        button(zoom, "－", lambda: self.timeline.set_zoom(self.timeline.zoom / 1.5))
        button(zoom, "＋", lambda: self.timeline.set_zoom(self.timeline.zoom * 1.5))
        button(zoom, "全体", lambda: self.timeline.set_zoom(1))
        zoom.addWidget(QLabel("（Ctrl+ホイールでも拡大縮小。再生位置が画面外に出ると自動で追従）"))
        zoom.addStretch()
        v.addLayout(zoom)
        v.addWidget(scroll, 1)
        v.addWidget(QLabel("テイク行をクリック＝全体を採用 ／ ドラッグ＝その区間だけ採用 "
                           "／ 右クリック＝試聴・削除"))

        for key, fn in (("Space", self.toggle), ("R", self.record),
                        ("Left", lambda: self.jump(-5)), ("Right", lambda: self.jump(5)),
                        (",", lambda: self.jump(-1 / self.fps)),
                        (".", lambda: self.jump(1 / self.fps)),
                        ("Home", lambda: self.engine.seek(0)),
                        ("=", lambda: self.timeline.set_zoom(self.timeline.zoom * 1.5)),
                        ("+", lambda: self.timeline.set_zoom(self.timeline.zoom * 1.5)),
                        ("-", lambda: self.timeline.set_zoom(self.timeline.zoom / 1.5)),
                        ("0", lambda: self.timeline.set_zoom(1))):
            QShortcut(QKeySequence(key), self, activated=fn)

    # ---- デバイス ----
    def init_audio(self):
        try:
            import sounddevice as sd
            for box, key in ((self.in_dev, "max_input_channels"),
                             (self.out_dev, "max_output_channels")):
                box.addItem("システム既定", None)
                need = 1 if box is self.in_dev else 2
                for i, d in enumerate(sd.query_devices()):
                    if d[key] >= need:
                        box.addItem(d["name"], i)
                box.currentIndexChanged.connect(self.open_stream)
        except Exception as ex:
            QMessageBox.warning(self, "オーディオ", str(ex))
            return
        self.open_stream()

    def open_stream(self):
        self.stop()
        try:
            self.engine.open(self.in_dev.currentData(), self.out_dev.currentData())
        except Exception as ex:
            self.engine.stream = None
            QMessageBox.warning(self, "オーディオを開けません", str(ex))

    # ---- 動画 ----
    def open_dialog(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "動画を開く", "", "動画 (*.mp4 *.mov *.mkv *.webm *.avi);;すべて (*)")
        if path:
            self.load(path)

    def load(self, path):
        self.stop()
        cap = cv2.VideoCapture(str(path))
        fps, frames = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if fps <= 0 or frames <= 0:
            QMessageBox.warning(self, "エラー", "この動画は読み込めません")
            return
        try:
            project, guide = Project(path), load_guide(path)
        except Exception as ex:
            QMessageBox.warning(self, "エラー", str(ex))
            return
        for r in self.readers:
            r.close()
        self.fps, self.frames = fps, frames
        with self.engine.lock:
            self.engine.project, self.engine.guide = project, guide
            self.engine.length = int(frames / fps * SR)
            self.engine.pos = 0
        self.readers = [FrameReader(path, 1280), FrameReader(path, 640)]
        for r in self.readers:
            r.start()
        self.main_view.note = self.ahead_view.note = ""
        self.setWindowTitle(f"アフレコ - {Path(path).name}")
        self.timeline.refresh()

    # ---- 操作 ----
    def ready(self):
        if not self.engine.project:
            return False
        if not self.engine.stream:
            QMessageBox.warning(self, "オーディオ", "入出力デバイスを選び直してください")
            return False
        return True

    def stop(self):
        if self.engine.stop():
            self.timeline.refresh()

    def toggle(self):
        if not self.ready():
            return
        if self.engine.playing:
            self.stop()
        else:
            self.engine.play()

    def record(self):
        if not self.ready():
            return
        if self.engine.recording:
            self.stop()
        else:
            self.stop()
            self.engine.record(self.preroll.value())

    def jump(self, sec):
        self.engine.seek(self.engine.pos + round(sec * SR))

    def audition(self, take_id):
        if self.ready():
            self.stop()
            self.engine.play(self.engine.project.take(take_id)["cue"], solo=take_id)

    # ---- 書き出し ----
    def export_wav(self):
        self._export("音声を書き出し", "アフレコ.wav", lambda dest: sf.write(
            dest, self.engine.project.render(self.engine.length), SR, subtype="PCM_24"))

    def export_video(self):
        self._export("動画を書き出し", "アフレコ.mp4", lambda dest:
                     self.engine.project.export_video(self.engine.length, dest))

    def _export(self, title, name, fn):
        pr = self.engine.project
        if not pr:
            return
        self.stop()
        dest, _ = QFileDialog.getSaveFileName(self, title, str(pr.video.parent / name))
        if not dest:
            return
        if Path(dest).resolve() == pr.video:
            QMessageBox.warning(self, title, "元の動画には上書きできません")
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            fn(dest)
            error = None
        except Exception as ex:
            error = str(ex)
        QApplication.restoreOverrideCursor()
        QMessageBox.information(self, title, error or f"書き出しました\n{dest}")

    # ---- 表示更新 ----
    def timecode(self, t):
        rate = max(1, round(self.fps))
        f = int(t * self.fps + 1e-6)
        sec, ff = divmod(f, rate)
        return f"{sec // 3600:02d}:{sec // 60 % 60:02d}:{sec % 60:02d}:{ff:02d}"

    def tick(self):
        e = self.engine
        playing = e.playing
        if e.recording and not playing:  # 動画の最後まで録った
            self.stop()
        # 表示は出力の遅れぶん戻して、耳で聞こえる音に合わせる
        delay = int(e.stream.latency[1] * SR) if playing and e.stream else 0
        t = max(0, e.pos - delay) / SR
        if self.readers:
            idx = min(int(t * self.fps + 1e-6), self.frames - 1)
            ahead = int((t + AHEAD) * self.fps + 1e-6)
            self.readers[0].request(idx)
            self.readers[1].request(ahead if ahead < self.frames else -1)
            self.main_view.image = self.readers[0].image
            self.ahead_view.image = self.readers[1].image
            self.ahead_view.note = "" if ahead < self.frames else "終端"
        self.tc.setText(self.timecode(t))

        counting = e.recording and e.pos < e.cue
        if counting:
            text, bg = f"録音まで {(e.cue - e.pos) / SR:.1f}", "#f9a825"
        elif e.recording:
            text, bg = "● 録音中", "#d32f2f" if int(time.time() * 2) % 2 else "#a31515"
        elif playing:
            text, bg = (f"▶ 試聴 テイク{e.solo}" if e.solo else "▶ 再生中"), "#2e7d32"
        else:
            text, bg = "■ 停止", "#555"
        self.status.setText(text)
        self.status.setStyleSheet(f"font: bold 28px; color: white; background:{bg};"
                                  "padding: 8px; border-radius: 6px;")
        self.main_view.overlay = str(int((e.cue - e.pos) / SR) + 1) if counting else ""
        self.meter.feed(e.take_level())
        self.meter.clip = e.peak_hold >= 0.999
        for w in (self.main_view, self.ahead_view, self.meter):
            w.update()
        if playing:
            self.timeline.follow()
        if playing or self.was_playing or self.timeline.drag is None:
            self.timeline.update()
        self.was_playing = playing

    def closeEvent(self, ev):
        self.stop()
        self.engine.close()
        for r in self.readers:
            r.close()
        ev.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    w = Main()
    w.resize(1280, 800)
    w.show()
    w.init_audio()
    if len(sys.argv) > 1:
        w.load(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
