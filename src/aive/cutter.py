"""Step 3: cut the chosen takes out of the raw recording, cutting ONLY inside silence.

Every span starts a little before its first sound (and before any in-breath, never on a click) and
ends after the last word has fully decayed plus a short landing pause, always clamped to the silence
before the neighbouring islands. Joins therefore fall in room tone and are inaudible.

All placement logic works on the 10 ms loudness envelope and is pure (see `Cutter`, `plan_spans`,
`tighten`), so it is unit-tested without any media. `render_cut` does the ffmpeg work.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .audio import FPS, room_floor
from .takes import SENTENCE_END, parse_take

MAXGAP = 0.7  # longest natural pause kept inside a continuous N-M span
Spans = List[Tuple[float, float, str]]


class Cutter:
    """Finds cut points in real quiet stretches of an envelope.

    breath_db: level over the room floor that counts as a breath / lip noise (anything louder is
               not a safe place to cut).
    speech_db: level over the room floor that is certainly speech.
    """

    def __init__(self, env: np.ndarray, breath_db: float = 22.0, speech_db: float = 38.0):
        self.env = np.asarray(env, dtype=float)
        self.n = len(self.env)
        floor = room_floor(self.env)
        self.floor = floor
        self.breath = floor + breath_db
        self.speech = floor + speech_db

    @property
    def duration(self) -> float:
        return self.n / FPS

    def _i(self, t: float) -> int:
        return max(0, min(self.n - 1, int(t * FPS)))

    def quietest(self, t: float, lo: float, hi: float, reach: float = 0.12) -> float:
        """The quietest 10 ms frame within `reach` s of t, kept inside [lo, hi]."""
        a, b = max(lo, t - reach), min(hi, t + reach)
        i0 = self._i(a)
        i1 = min(self.n, max(i0 + 1, int(b * FPS)))
        return (i0 + int(np.argmin(self.env[i0:i1]))) / FPS

    def quiet_run(self, t0: float, t1: float, frames: int = 6) -> Optional[int]:
        """First frame index in [t0, t1) that starts >= `frames` frames under breath level."""
        i, run = max(0, int(t0 * FPS)), 0
        while i < int(t1 * FPS) and i < self.n:
            run = run + 1 if self.env[i] < self.breath else 0
            if run >= frames:
                return i - frames + 1
            i += 1
        return None

    def place(self, s: float, e: float, pre: float, post: float, lo: float, hi: float) -> Tuple[float, float]:
        """Cut points for speech s..e that sit in real quiet: never inside a word, a word tail or a breath.
        lo / hi bound how far the cut may reach (the silence before the neighbouring islands)."""
        env, breath = self.env, self.breath
        # start: the quietest point a little before the first sound, inside room tone
        st = self.quietest(s - pre - 0.06, max(lo, s - 0.34), max(lo + 0.01, s - 0.12))
        # an in-breath before the line: start before the breath, never halfway through it
        i, run = self._i(s - 0.06), 0
        while i > int(max(lo, s - 0.9) * FPS):
            run = run + 1 if env[i] < breath else 0
            if run >= 5:
                st = min(st, (i + 2) / FPS)
                break
            i -= 1
        # never open on a sound (click, breath): back up into quiet if the first 40 ms aren't
        i = self._i(st)
        if env[i:i + 4].max() > breath:
            j, run = i, 0
            while j > int(lo * FPS):
                run = run + 1 if env[j] < breath else 0
                if run >= 5:
                    st = (j + 2) / FPS
                    break
                j -= 1
        st = max(st, lo, 0.0)
        # end: first quiet stretch after the speech (the word has fully decayed) ...
        q = self.quiet_run(e - 0.05, min(hi, e + 0.8))
        if q is None:  # no quiet before the neighbour: the quietest point we can reach
            return st, self.quietest(min(hi, e + post), e, hi)
        qt = q / FPS
        tgt = max(qt + 0.06, e + post)
        # ... then hold for the landing pause, but stop before any new sound (the next take's breath)
        j = int((qt + 0.06) * FPS)
        while j < int(min(hi, tgt) * FPS) and j < self.n:
            if env[j] > breath:
                if j / FPS - qt >= 0.25:
                    return st, self.quietest(j / FPS - 0.05, qt + 0.03, j / FPS - 0.02)
                # too little room: keep it whole if it is only a breath, then end in the quiet after
                q2 = self.quiet_run(j / FPS, min(hi, j / FPS + 0.7), 8)
                if q2 is not None and env[j:q2].max() < self.speech:
                    return st, min(hi, q2 / FPS + 0.15)
                return st, self.quietest(j / FPS - 0.05, qt + 0.03, j / FPS - 0.02)
            j += 1
        return st, min(hi, tgt, self.duration)


def plan_spans(items: Sequence[str], islands: Sequence[Dict], cutter: Cutter, pre: float = 0.15,
               post: float = 0.45, mid: float = 0.28, maxgap: float = MAXGAP) -> Spans:
    """Turn a takes list into raw-time spans (start, end, label), in play order."""
    spans: Spans = []
    n_isl = len(islands)
    for item in items:
        tk = parse_take(item)
        if tk.last >= n_isl:
            raise ValueError(f"take '{item}': there are only {n_isl} islands (0..{n_isl - 1})")
        ids = tk.ids
        first, last = islands[ids[0]], islands[ids[-1]]
        prev_e = islands[ids[0] - 1]["e"] if ids[0] > 0 else 0.0
        next_s = islands[ids[-1] + 1]["s"] if ids[-1] + 1 < n_isl else cutter.duration
        lo, hi = prev_e + 0.05, next_s - 0.05  # never reach into a neighbouring island
        if tk.partial:
            s, e = tk.start, tk.end
            # a cut inside an island happens exactly at the quietest point near the given time,
            # and the word before / after it can never be reached
            if s > first["s"] + 0.05:
                s = cutter.quietest(s, first["s"], first["e"])
                lo = s
                s += 0.12  # place() leads in from the quiet point
            else:
                s = first["s"]
            if e < first["e"] - 0.05:
                e = cutter.quietest(e, first["s"], first["e"])
                hi = e + 0.03  # end in the quiet, never run into the restart after it
            else:
                e = first["e"]
            ends_sentence = True
        else:
            s, e = first["s"], last["e"]
            ends_sentence = bool(SENTENCE_END.search(last.get("text", ""))) or not last.get("text")
        start, end = cutter.place(s, e, pre, post if ends_sentence else mid, lo, hi)
        # inside multi-island spans, shorten pauses longer than maxgap by cutting in their middle
        cur = start
        for a, b in zip(ids, ids[1:]):
            ga, gb = islands[a]["e"], islands[b]["s"]
            if gb - ga > maxgap:
                spans.append((cur, ga + maxgap / 2, tk.label))
                cur = gb - maxgap / 2
        spans.append((cur, end, tk.label))
    return _no_overlap(spans, cutter)


def _no_overlap(spans: Spans, cutter: Cutter) -> Spans:
    """Back-to-back takes of neighbouring islands can each pad into the same pause; when they would
    overlap, meet at the quietest point between them so no audio plays twice."""
    out = list(spans)
    for k in range(1, len(out)):
        (s1, e1, l1), (s2, e2, l2) = out[k - 1], out[k]
        if s1 < s2 < e1:
            m = cutter.quietest((s2 + e1) / 2, s2, e1)
            out[k - 1], out[k] = (s1, m, l1), (m, e2, l2)
    return out


def speech_bounds(env: np.ndarray, s: float, e: float, thr: float) -> Tuple[float, float]:
    """First and last audible-speech moments inside s..e (envelope above thr)."""
    i0, i1 = int(s * FPS), int(e * FPS)
    i = i1 - 1
    while i > i0 and env[min(i, len(env) - 1)] < thr:
        i -= 1
    end = (i + 1) / FPS
    j = i0
    while j < i1 and env[min(j, len(env) - 1)] < thr:
        j += 1
    return j / FPS, end


def tighten(spans: Spans, env: np.ndarray, target: float, speed: float = 1.0,
            breath_db: float = 22.0, min_gap: float = 0.07,
            islands: Optional[Sequence[Sequence[float]]] = None) -> Spans:
    """Make lines flow: total silence across each cut ~= `target` seconds of OUTPUT time.
    Trims the silent tail first, then the lead-in, never closer than `min_gap` s (raw) to speech.
    With `islands` ([(s, e), ...] raw times), a cut also never moves inside an island edge, so soft
    word endings ('...s', '...f') that sit under the loudness threshold are never clipped."""
    env = np.asarray(env, dtype=float)
    breath = room_floor(env) + breath_db
    loud = env[env > breath]
    thr = float(np.percentile(loud, 50)) - 12 if len(loud) else breath + 10
    T = target * speed
    new = [list(x) for x in spans]
    for k in range(len(new) - 1):
        s1, e1, _ = new[k]
        s2, e2, _ = new[k + 1]
        _, se = speech_bounds(env, s1, e1, thr)
        ss, _ = speech_bounds(env, s2, e2, thr)
        if islands:
            se = max([se] + [ie for is_, ie in islands if s1 < ie <= e1 + 1e-6 and is_ < e1])
            ss = min([ss] + [is_ for is_, ie in islands if s2 - 1e-6 <= is_ < e2 and ie > s2])
        tail, lead = e1 - se, ss - s2
        if tail + lead <= T:
            continue
        lead_new = min(lead, max(min_gap, T * 0.45))
        tail_new = min(tail, max(min_gap, T - lead_new))
        new[k][1] = round(se + tail_new, 3)
        new[k + 1][0] = round(ss - lead_new, 3)
    return [(float(a), float(b), str(c)) for a, b, c in new]


def join_times(segments: Sequence[Sequence[float]], speed: float = 1.0) -> List[float]:
    """Output-time positions of the joins between consecutive segments."""
    out, t = [], 0.0
    for s, e in list(segments)[:-1]:
        t += (e - s) / speed
        out.append(round(t, 3))
    return out


def describe(spans: Spans, islands: Sequence[Dict]) -> List[str]:
    rows = []
    for s, e, lab in spans:
        txt = " | ".join(x.get("text", "") for x in islands if x["s"] < e and x["e"] > s)
        rows.append(f"  {lab:>12}  {s:8.2f}-{e:8.2f} ({e - s:4.1f}s)  {txt}")
    return rows


def _video_filter(flip: bool, size: Optional[str], speed: float, fps: float) -> str:
    vf = "hflip," if flip else ""
    if size:
        w, h = re.split(r"[x:]", size)
        vf += (f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h},")
    else:
        vf += "scale=trunc(iw/2)*2:trunc(ih/2)*2:flags=lanczos,"  # keep size, just make it even
    return vf + f"setpts=PTS/{speed},fps={fps},format=yuv420p"


def render_cut(src: str | Path, segments: Sequence[Sequence[float]], out: str | Path, speed: float = 1.0,
               flip: bool = False, size: Optional[str] = None, fps: float = 30.0,
               loudnorm: Optional[float] = -16.0, has_video: bool = True) -> List[float]:
    """Render each segment frame-exact (picture AND sound the same length), then concatenate.
    Returns the real join times (output seconds), measured from the rendered clips."""
    if not 0.5 <= speed <= 2.0:
        raise ValueError("--speed must be between 0.5 and 2.0")
    out = Path(out)
    tmp = out.parent / "_segs"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    vf = _video_filter(flip, size, speed, fps)
    tempo = f"atempo={speed}," if speed != 1 else ""
    lst, real = [], []
    try:
        for i, (s, e) in enumerate(segments):
            p = tmp / f"s{i:03d}.mkv"
            d = e - s
            nfr = max(1, round(d / speed * fps))  # this clip is exactly nfr frames long
            dd = nfr / fps
            af = (f"{tempo}aresample=48000,apad,atrim=0:{dd:.6f},afade=t=in:d=0.015,"
                  f"afade=t=out:st={max(0, dd - 0.04):.6f}:d=0.04")
            cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{s:.3f}", "-t", f"{d + 0.2:.3f}", "-i", str(src)]
            if has_video:
                cmd += ["-vf", vf, "-frames:v", str(nfr), "-c:v", "libx264", "-preset", "medium", "-crf", "16",
                        "-bf", "0", "-g", str(int(fps))]
            else:
                cmd += ["-vn"]
            cmd += ["-af", af, "-c:a", "pcm_s16le", "-ac", "2", str(p)]
            subprocess.run(cmd, check=True)
            lst.append(f"file '{p.resolve().as_posix()}'")
            real.append(dd)
        (tmp / "list.txt").write_text("\n".join(lst), encoding="utf-8")
        af = (f"loudnorm=I={loudnorm}:TP=-1.5:LRA=11," if loudnorm is not None else "") + "aresample=48000"
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(tmp / "list.txt")]
        if has_video:
            cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "17", "-bf", "0", "-g", str(int(fps)),
                    "-r", str(fps)]
        cmd += ["-af", af, "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out)]
        subprocess.run(cmd, check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    acc, joins = 0.0, []
    for d in real[:-1]:
        acc += d
        joins.append(round(acc, 3))
    return joins
