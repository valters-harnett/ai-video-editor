"""Optional (experimental): keep script read-downs out of the cut.

When a speaker reads from notes, their eyes drop to the script between lines. `--gaze` ends each clip
before the eyes drop and starts it after they have looked back up, never moving a cut into a word.

Score = how closely the eye band of a frame matches the speaker's OWN on-camera eyes (template =
median eye band of frames taken mid-sentence, where they look at the lens). Roughly 0.85-1.0 is on
camera, under ~0.78 is lids down / reading.

Needs OpenCV:  pip install "ai-video-editor[gaze]"
"""
from __future__ import annotations

import subprocess
from typing import Dict, List, Sequence, Tuple

import numpy as np

ANALYSIS_W = 640   # frames are analysed at this width (height follows the source aspect)
BW, BH = 160, 40   # eye band size after normalising by face width


def _cv2():
    try:
        import cv2  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise SystemExit('--gaze needs OpenCV: pip install "ai-video-editor[gaze]"') from e
    return cv2


class Gaze:
    def __init__(self, src, sample_times: Sequence[float], width: int, height: int):
        cv2 = _cv2()
        self.src = str(src)
        self.w = ANALYSIS_W
        self.h = int(round(height * ANALYSIS_W / width / 2) * 2)
        self.fc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.box = None
        bands = []
        for t in sample_times:
            fr = self._frames(t, 0.04)
            if fr:
                b = self.band(fr[0])
                if b is not None:
                    bands.append(b.astype(np.float32))
        if len(bands) < 5:
            raise SystemExit("gaze: not enough face samples for a template (is a face in frame?)")
        self.tpl = np.median(np.stack(bands), axis=0).astype(np.uint8)

    def _frames(self, t0: float, dur: float, fps: int = 30) -> List[np.ndarray]:
        p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0, t0):.3f}", "-t", f"{dur:.3f}", "-i", self.src,
                            "-vf", f"scale={self.w}:{self.h},fps={fps}", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                           capture_output=True, check=True).stdout
        size = self.w * self.h
        return [np.frombuffer(p[i * size:(i + 1) * size], np.uint8).reshape(self.h, self.w)
                for i in range(len(p) // size)]

    def band(self, g: np.ndarray, pad: int = 0):
        cv2 = _cv2()
        min_face = max(40, self.w // 10)
        f = self.fc.detectMultiScale(cv2.equalizeHist(g), 1.1, 5, minSize=(min_face, min_face))
        if len(f):
            self.box = max(f, key=lambda r: r[2] * r[3])
        if self.box is None:
            return None
        x, y, w, h = self.box
        s = 200 / w
        g2 = cv2.resize(g, None, fx=s, fy=s)
        x, y, w, h = [int(v * s) for v in (x, y, w, h)]
        y0, y1 = y + int(h * 0.30), y + int(h * 0.50)
        x0, x1 = x + int(w * 0.12), x + int(w * 0.88)
        if pad:
            return g2[max(0, y0 - pad): y1 + pad, max(0, x0 - pad): x1 + pad]
        return cv2.resize(g2[y0:y1, x0:x1], (BW, BH))

    def score_frame(self, g: np.ndarray) -> float:
        cv2 = _cv2()
        b = self.band(g, pad=8)
        if b is None:
            return 0.0
        x, y, w, h = self.box
        s = 200 / w
        bw, bh = int(w * s * 0.76), int(h * s * 0.20)
        tpl = cv2.resize(self.tpl, (bw, bh))
        if b.shape[0] < tpl.shape[0] or b.shape[1] < tpl.shape[1]:
            return 0.0
        return float(cv2.matchTemplate(b, tpl, cv2.TM_CCOEFF_NORMED).max())

    def scores(self, t0: float, t1: float, fps: int = 30) -> List[Tuple[float, float]]:
        fr = self._frames(t0, max(0.04, t1 - t0), fps)
        return [(t0 + i / fps, self.score_frame(g)) for i, g in enumerate(fr)]


def gaze_trim(spans, islands: Sequence[Dict], src, width: int, height: int):
    """Trim span heads/tails where the speaker looks down at the script; never into a word."""
    allw = [w for x in islands for w in x.get("words", [])]
    if not allw:
        print("  gaze: islands have no words (transcribe first); skipped")
        return spans

    def words_in(s, e):
        return [w for w in allw if s <= (w["s"] + w["e"]) / 2 <= e]

    mids: List[float] = []
    for s, e, _ in spans:
        ws = words_in(s, e)
        mids += [(w["s"] + w["e"]) / 2 for w in ws[2:-2:3]]
    g = Gaze(src, mids[:: max(1, len(mids) // 60)], width, height)
    out = []
    for s, e, lab in spans:
        ws = words_in(s, e)
        if not ws:
            out.append((s, e, lab))
            continue
        fw, lw = ws[0]["s"], ws[-1]["e"]
        # speech really ends where the audio island ends (word times are rough): never cut before that
        ie = [x["e"] for x in islands if s < x["e"] <= e + 0.01]
        lw = max([lw] + ie)
        talk = [v for _, v in g.scores(max(fw, lw - 0.5), lw)]
        base = float(np.median(talk)) if talk else 0.88
        tail = g.scores(lw, e)
        ne = e
        for i in range(len(tail) - 2):
            if tail[i][0] < lw + 0.05:
                continue
            if all(v < base - 0.05 for _, v in tail[i:i + 3]):
                ne = max(lw + 0.10, tail[i][0] - 0.08)  # before the lids start to drop
                break
        # never end on a closing-eye frame
        for t_, v_ in reversed([x for x in tail if x[0] < ne][-4:]):
            if v_ < base - 0.04 and t_ - 0.03 >= lw + 0.02:
                ne = t_ - 0.03
        talk = [v for _, v in g.scores(fw, min(lw, fw + 0.5))]
        base = float(np.median(talk)) if talk else 0.88
        head = g.scores(s, fw)
        ns = s
        bad = [t for t, v in head if v < base - 0.05]
        if bad:
            ns = min(max(s, bad[-1] + 0.10), fw - 0.05)
        if "@" in str(lab):  # a hand-set end (N@a-b) was chosen by ear: never trim its tail
            ne = e
        if (ns, ne) != (s, e):
            print(f"  gaze: {lab:>10}  {s:.2f}-{e:.2f} -> {ns:.2f}-{ne:.2f}")
        out.append((ns, ne, lab))
    return out
