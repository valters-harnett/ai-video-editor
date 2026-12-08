"""Step 4: check the cut twice before anything goes on top of it.

Pass 1 (timing, from the cut file's own audio):
  - every join sits in room tone (level at the cut well under speech)
  - every line has room to land: last word -> cut >= 0.20 s, cut -> next word >= 0.10 s
  - no pause inside the cut longer than 0.9 s (dead air)
Pass 2 (independent re-transcription):
  - split the CUT into islands again and transcribe each alone (disfluency prompt), plus one plain
    full-file pass
  - flag fillers (um / uh / hmm), cut-off words ("the mar-"), immediate repeats ("the the",
    "inside the inside the"), and any difference from the planned script (the words of the kept takes)

Run it again on the final render (`--src final.mp4`) to be sure nothing moved.
"""
from __future__ import annotations

import difflib
import re
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .audio import FPS

FILLERS = {"um", "uh", "erm", "hmm", "mm", "ah", "eh", "uhh", "umm"}
# words that are fine doubled ("that that", "had had", "very very", "no no")
OK_DOUBLES = {"that", "had", "very", "no", "so", "bye"}


def norm(text: str) -> List[str]:
    return re.findall(r"[a-z0-9$%']+", text.lower().replace(",", ""))


def repeats(ws: Sequence[str]) -> List[str]:
    """Immediate repeats of 1-3 words: 'the the', 'in the in the'."""
    out = []
    for n in (1, 2, 3):
        for i in range(len(ws) - 2 * n + 1):
            if list(ws[i:i + n]) == list(ws[i + n:i + 2 * n]) and not (n == 1 and ws[i] in OK_DOUBLES):
                out.append(" ".join(ws[i:i + 2 * n]))
    return out


def has_cutoff(text: str) -> bool:
    return bool(re.search(r"\w-(\s|$)", text)) or text.strip().endswith("-")


def line_issues(text: str, probs: Sequence[Tuple[str, float]] = (), unsure_below: float = 0.35) -> List[str]:
    """Problems in one re-transcribed line. 'unsure: ...' alone is informational, not a failure."""
    n = norm(text)
    issues = []
    if any(x in FILLERS for x in n):
        issues.append("filler")
    if has_cutoff(text):
        issues.append("cut-off word")
    r = repeats(n)
    if r:
        issues.append("repeat: " + "; ".join(r))
    low = [w.strip() for w, p in probs if p < unsure_below]
    if low:
        issues.append("unsure: " + ", ".join(low))
    return issues


def is_failure(issues: Sequence[str]) -> bool:
    return any(not i.startswith("unsure") for i in issues)


def speech_threshold(env: np.ndarray) -> float:
    """Well under the speaking level, above breaths: median of the cut minus 14 dB."""
    return float(np.percentile(env, 50)) - 14


def join_report(env: np.ndarray, joins: Sequence[float], speech: float, min_tail: float = 0.2,
                min_lead: float = 0.1) -> List[Dict]:
    """For each join: silence before it (tail), after it (lead), level right at it, and ok/flag."""
    env = np.asarray(env, dtype=float)
    out = []
    for t in joins:
        i = max(0, min(len(env) - 1, int(round(t * FPS))))
        b = i
        while b > 0 and env[b - 1] < speech:
            b -= 1
        a = i
        while a < len(env) and env[a] < speech:
            a += 1
        level = float(env[max(0, i - 2): i + 2].max())
        tail, lead = (i - b) / FPS, (a - i) / FPS
        out.append({"t": float(t), "tail": tail, "lead": lead, "level": level,
                    "ok": not (level > speech or tail < min_tail or lead < min_lead)})
    return out


def join_limits(tight: float = 0.0) -> Tuple[float, float]:
    """Minimum silence before / after a join (output seconds). Normal cuts need 0.20 / 0.10 s so each
    line lands; a --tight cut asks for less on purpose (its target split ~55 / 45 around the join)."""
    if tight and tight > 0:
        return min(0.2, 0.5 * tight), min(0.1, 0.4 * tight)
    return 0.2, 0.1


def dead_air(env: np.ndarray, quiet: float, max_pause: float = 0.9) -> List[float]:
    """Start times of pauses longer than max_pause seconds (envelope under `quiet`)."""
    limit = int(round(max_pause * FPS)) + 1
    out, run = [], 0
    for i, v in enumerate(env):
        run = run + 1 if v < quiet else 0
        if run == limit:
            out.append((i - limit + 1) / FPS)
    return out


def script_diff(planned: Sequence[str], heard: Sequence[str]) -> List[Tuple[str, str, bool]]:
    """Differences between planned and heard word lists: (planned, heard, is_problem).
    Extra words that are fillers, or more words than planned, count as problems; a word heard
    differently (homophones, numbers) is listed but not failed."""
    out = []
    sm = difflib.SequenceMatcher(a=list(planned), b=list(heard), autojunk=False)
    for op, a1, a2, b1, b2 in sm.get_opcodes():
        if op == "equal":
            continue
        pa, pb = list(planned[a1:a2]), list(heard[b1:b2])
        bad = op in ("insert", "replace") and (bool(set(pb) & FILLERS) or len(pb) > len(pa))
        out.append((" ".join(pa), " ".join(pb), bad))
    return out


def planned_words(segments: Sequence[Sequence[float]], islands: Sequence[Dict]) -> List[str]:
    """The words of the raw islands that fall inside the kept segments (the 'script' of the cut)."""
    words = []
    for s, e in segments:
        for x in islands:
            for w in x.get("words", []):
                c = (w["s"] + w["e"]) / 2
                if s <= c <= e:
                    words.append(w["w"])
    return norm(" ".join(words))


def run_check(src, cut: Dict, islands: Dict, model=None, prompt=None, language="en",
              label: str = "cut") -> Tuple[List[str], int]:
    """Run pass 1 (always) and pass 2 (when a model is given). Returns (report lines, problems)."""
    from .audio import find_islands, load_audio

    audio = load_audio(src)
    spans, env, _ = find_islands(audio, 0.18, vad="silero" if model is not None else "energy")
    floor = float(np.percentile(env, 5))
    quiet = floor + 12
    speech = speech_threshold(env)
    rep: List[str] = []
    bad = 0

    def line(s, flag=False):
        nonlocal bad
        bad += int(flag)
        rep.append(("  !! " if flag else "     ") + s)

    rep.append(f"PASS 1  {label}: {len(cut['segments'])} segments, {len(env) / FPS:.1f} s, floor {floor:.1f} dB")
    min_tail, min_lead = join_limits(cut.get("tight", 0.0))
    for k, j in enumerate(join_report(env, cut["joins"], speech, min_tail, min_lead)):
        line(f"join {k + 1:2d} @ {j['t']:7.2f}s  last word -> cut {j['tail']:.2f}s   "
             f"cut -> next word {j['lead']:.2f}s   level at cut {j['level']:6.1f} dB", not j["ok"])
    for t in dead_air(env, quiet):
        line(f"pause over 0.9 s at {t:.2f}s", True)

    if model is not None:
        from .asr import DISFLUENCY_PROMPT, transcribe_file, transcribe_span
        rep.append("PASS 2  independent re-transcription of the cut")
        got: List[str] = []
        for s, e in spans:
            ws, _ = transcribe_span(model, audio, s, e, prompt=prompt or DISFLUENCY_PROMPT, language=language)
            txt = "".join(w["w"] for w in ws).strip()
            got += [w["w"] for w in ws]
            issues = line_issues(txt, [(w["w"], w["p"]) for w in ws])
            line(f"{s:7.2f}-{e:7.2f}  {txt}" + (f"   <-- {' | '.join(issues)}" if issues else ""), is_failure(issues))
        plain = transcribe_file(model, src, language=language)
        planned = planned_words(cut["segments"], islands["islands"])
        if planned:
            for name, heard in (("island pass", norm(" ".join(got))), ("plain pass", norm(plain))):
                for pa, pb, flag in script_diff(planned, heard):
                    line(f"[{name}] planned '{pa}'  heard '{pb}'", flag)
    rep.append(f"RESULT: {bad} problem(s) flagged")
    return rep, bad
