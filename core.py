"""音声エンジンとテイク管理（GUIに依存しない部分）"""
import json
import subprocess
import threading
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000
FADE = int(SR * 0.005)  # テイクの切れ目のプチノイズ防止（5ms）


def assign(segments, start, end, take_id):
    """区間[start, end)の採用テイクをtake_idにする。take_id=Noneで採用解除。"""
    out = []
    for s, e, t in segments:
        if e <= start or s >= end:
            out.append([s, e, t])
            continue
        if s < start:
            out.append([s, start, t])
        if e > end:
            out.append([end, e, t])
    if take_id is not None and end > start:
        out.append([start, end, take_id])
    return sorted(out)


def mix_into(out, pos, take, audio, start, end):
    """タイムライン位置posから始まるバッファoutに、takeの[start, end)を足し込む。"""
    off = take["start"]  # テイクの先頭サンプルのタイムライン位置
    a = max(pos, start, off)
    b = min(pos + len(out), end, off + len(audio))
    if b <= a:
        return
    chunk = audio[a - off:b - off].copy()
    n = np.arange(a, b)
    gain = np.minimum((n - start + 1) / FADE, (end - n) / FADE)
    chunk *= np.clip(gain, 0.0, 1.0).astype(np.float32)
    out[a - pos:b - pos] += chunk


class Project:
    def __init__(self, video):
        self.video = Path(video).resolve()
        self.dir = self.video.parent / (self.video.name + ".afureco")
        self.dir.mkdir(exist_ok=True)
        self.takes = []     # {id, start, cue, length}  単位はサンプル
        self.segments = []  # [start, end, take_id]  重ならない
        self.audio = {}     # id -> float32 1ch
        self.next_id = 1
        self.load()

    def path(self, take_id):
        return self.dir / f"take_{take_id:03d}.wav"

    def load(self):
        f = self.dir / "project.json"
        if not f.exists():
            return
        d = json.loads(f.read_text(encoding="utf-8"))
        for t in d["takes"]:
            if self.path(t["id"]).exists():
                self.takes.append(t)
                self.audio[t["id"]] = sf.read(self.path(t["id"]), dtype="float32")[0]
        ids = set(self.audio)
        self.segments = [s for s in d["segments"] if s[2] in ids]
        self.next_id = d["next_id"]

    def save(self):
        tmp = self.dir / "project.json.tmp"
        tmp.write_text(json.dumps({"takes": self.takes, "segments": self.segments,
                                   "next_id": self.next_id}), encoding="utf-8")
        tmp.replace(self.dir / "project.json")

    def add_take(self, data, start, cue):
        """録音結果を保存し、キュー位置以降を自動で採用する。"""
        end = start + len(data)
        if end <= cue:  # 本番が始まる前に止めた
            return None
        t = {"id": self.next_id, "start": int(start), "cue": int(cue), "length": len(data)}
        sf.write(self.path(t["id"]), data, SR, subtype="PCM_24")
        self.next_id += 1
        self.takes.append(t)
        self.audio[t["id"]] = data
        self.segments = assign(self.segments, t["cue"], end, t["id"])
        self.save()
        return t

    def take(self, take_id):
        return next(t for t in self.takes if t["id"] == take_id)

    def adopt(self, take_id, start=None, end=None):
        t = self.take(take_id)
        lo, hi = max(0, t["start"]), t["start"] + t["length"]
        s = t["cue"] if start is None else max(lo, start)
        e = hi if end is None else min(hi, end)
        if e > s:
            self.segments = assign(self.segments, s, e, take_id)
            self.save()

    def unadopt(self, take_id):
        self.segments = [s for s in self.segments if s[2] != take_id]
        self.save()

    def delete(self, take_id):
        """ファイルは消さず trash/ に移す。"""
        self.unadopt(take_id)
        trash = self.dir / "trash"
        trash.mkdir(exist_ok=True)
        self.path(take_id).replace(trash / self.path(take_id).name)
        self.takes.remove(self.take(take_id))
        del self.audio[take_id]
        self.save()

    def mix(self, out, pos, segments, takes):
        for s, e, tid in segments:
            if s < pos + len(out) and e > pos:
                mix_into(out, pos, takes[tid], self.audio[tid], s, e)

    def render(self, length):
        out = np.zeros(length, dtype=np.float32)
        self.mix(out, 0, self.segments, {t["id"]: t for t in self.takes})
        return np.clip(out, -1.0, 1.0)

    def export_video(self, length, dest):
        wav = self.dir / "mix.wav"
        sf.write(wav, self.render(length), SR, subtype="PCM_24")
        r = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(self.video), "-i", str(wav),
             "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
             "-b:a", "192k", str(dest)], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stderr[-800:])


def load_guide(video):
    """動画の元音声を48kHzモノラルで取り出す。音声が無ければNone。"""
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:a:0?", "-ac", "1",
         "-ar", str(SR), "-f", "f32le", "-"], capture_output=True)
    if r.returncode or not r.stdout:
        return None
    return np.frombuffer(r.stdout, dtype=np.float32)


class Engine:
    """再生と録音を1つの全二重ストリームで行う。再生位置（サンプル数）が時計になる。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.stream = None
        self.project = None
        self.guide = None
        self.length = 0
        self.pos = 0
        self.playing = False
        self.recording = False
        self.guide_gain = 0.8
        self.take_gain = 1.0
        self.hear_takes = True
        self.solo = None          # 試聴中のテイクid
        self.latency = 0          # 録音位置の補正（サンプル）
        self.manual_latency = 0
        self.level = 0.0
        self.peak_hold = 0.0
        self.chunks = []
        self.rec_start = 0
        self.cue = 0

    def open(self, in_dev=None, out_dev=None):
        import sounddevice as sd
        self.close()
        self.stream = sd.Stream(samplerate=SR, blocksize=512, device=(in_dev, out_dev),
                                channels=(1, 2), dtype="float32", callback=self.callback)
        self.stream.start()
        self.latency = int(sum(self.stream.latency) * SR)

    def close(self):
        if self.stream:
            self.stream.close()
            self.stream = None

    def callback(self, indata, outdata, frames, time_info, status):
        mono = np.zeros(frames, dtype=np.float32)
        peak = float(np.abs(indata).max()) if len(indata) else 0.0
        self.level = max(self.level, peak)  # 画面が読み取るまでの最大値
        self.peak_hold = max(self.peak_hold, peak)
        with self.lock:
            if self.playing:
                p = self.pos
                if self.recording:
                    self.chunks.append(indata[:, 0].copy())
                if self.guide is not None:
                    g = self.guide[p:p + frames]
                    mono[:len(g)] += g * self.guide_gain
                if self.project and not self.recording:
                    self._mix_takes(mono, p)
                self.pos += frames
                if self.pos >= self.length:
                    self.pos = self.length
                    self.playing = False
        outdata[:] = np.clip(mono, -1.0, 1.0)[:, None]

    def _mix_takes(self, mono, p):
        takes = {t["id"]: t for t in self.project.takes}
        if self.solo in takes:
            t = takes[self.solo]
            segs = [[t["start"], t["start"] + t["length"], self.solo]]
        elif self.hear_takes:
            segs = self.project.segments
        else:
            return
        buf = np.zeros_like(mono)
        self.project.mix(buf, p, segs, takes)
        mono += buf * self.take_gain

    def take_level(self):
        """前回読み取り以降のピークを返してリセットする。"""
        v, self.level = self.level, 0.0
        return v

    def play(self, pos=None, solo=None):
        with self.lock:
            if pos is not None:
                self.pos = max(0, min(int(pos), self.length))
            if self.pos >= self.length:
                self.pos = 0
            self.solo = solo
            self.playing = True

    def record(self, preroll):
        """現在位置がキュー。preroll秒手前から再生し、録音も同時に始める。"""
        with self.lock:
            self.cue = self.pos
            self.pos = self.rec_start = max(0, self.pos - int(preroll * SR))
            self.chunks = []
            self.peak_hold = 0.0
            self.solo = None
            self.recording = self.playing = True

    def stop(self):
        """停止する。録音していた場合は保存して新しいテイクを返す。"""
        with self.lock:
            self.playing = False
            was_rec, self.recording = self.recording, False
            chunks, self.chunks = self.chunks, []
            self.solo = None
        if not (was_rec and chunks):
            return None
        data = np.concatenate(chunks)
        # 演者が音を聞いて声を出し、それが届くまでの遅れぶん前にずらす
        start = self.rec_start - self.latency - self.manual_latency
        if start < 0:
            data, start = data[-start:], 0
        take = self.project.add_take(data, start, self.cue)
        self.pos = self.cue
        return take

    def seek(self, pos):
        with self.lock:
            if not self.recording:
                self.pos = max(0, min(int(pos), self.length))
