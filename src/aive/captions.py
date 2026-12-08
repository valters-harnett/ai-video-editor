"""Step 5: word-by-word captions for the cut.

Words are transcribed one spoken line (speech island) at a time, so a sentence is never split across
fixed-length chunks (which drops lines and doubles words at the chunk edges). The words are then
grouped into short caption lines and written as:

  - captions.srt   plain subtitles (one caption line per group)
  - captions.ass   word-by-word: the line stays up and the word being spoken is highlighted
                   (or, with mode="word", one word on screen at a time)

`coverage_gaps` is the caption check: every stretch of speech must have caption words on it.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from .audio import SR

SENTENCE_END = re.compile(r"[.?!]['\")\]]*$")


# ---------------------------------------------------------------- transcription

def transcribe_lines(audio, spans, model, prompt: Optional[str] = None, language: Optional[str] = "en",
                     pad: float = 0.2) -> List[Dict]:
    """Caption words for every speech island of `audio`, each island transcribed alone."""
    from .asr import transcribe_span

    words: List[Dict] = []
    for s, e in spans:
        raw, _ = transcribe_span(model, audio, s, e, pad=pad, prompt=prompt or "", language=language)
        for w in raw:
            t = w["w"].strip()
            if not t:
                continue
            ws, we = max(w["s"], s - 0.05), min(w["e"], e + 0.05)  # keep words on the speech they belong to
            if words and not w["w"].startswith(" ") and words[-1]["e"] >= ws - 0.05:
                words[-1]["w"] += t  # a word piece ("4" ",200")
                words[-1]["e"] = round(we, 3)
            else:
                words.append({"w": t, "s": round(ws, 3), "e": round(max(we, ws + 0.05), 3)})
    return merge_fragments(words)


def merge_fragments(words: Sequence[Dict]) -> List[Dict]:
    """Whisper splits '$1,560' into '$1' ',560' and '30%' into '30' '%'; glue them back."""
    out: List[Dict] = []
    for w in words:
        t = w["w"]
        glue = t[:1] in (",", "%", "'", "&") or (t[:1] == "-" and t != "-")
        glue = glue or (len(t) > 1 and t[0] == "." and t[1].isdigit() and bool(out) and out[-1]["w"][-1:].isdigit())
        if out and glue:
            out[-1]["w"] += t
            out[-1]["e"] = w["e"]
        else:
            out.append(dict(w))
    return out


def apply_fixes(words: Sequence[Dict], fixes: Dict[str, str]) -> List[Dict]:
    """Replace misheard words (case-insensitive, punctuation kept): {"wisper": "Whisper"}."""
    low = {k.lower(): v for k, v in fixes.items()}
    out = []
    for w in words:
        m = re.fullmatch(r"(\W*)(.*?)(\W*)", w["w"])
        pre, core, post = m.groups() if m else ("", w["w"], "")
        if core.lower() in low:
            w = {**w, "w": pre + low[core.lower()] + post}
        out.append(dict(w))
    return out


# ---------------------------------------------------------------- grouping

def group_words(words: Sequence[Dict], max_words: int = 4, max_chars: int = 22,
                max_gap: float = 0.45) -> List[List[Dict]]:
    """Short caption lines: break at sentence ends, at pauses, and at the word / character limits."""
    groups: List[List[Dict]] = []
    cur: List[Dict] = []
    for w in words:
        if cur:
            chars = len(" ".join(x["w"] for x in cur + [w]))
            if (len(cur) >= max_words or chars > max_chars or w["s"] - cur[-1]["e"] > max_gap
                    or SENTENCE_END.search(cur[-1]["w"])):
                groups.append(cur)
                cur = []
        cur.append(w)
    if cur:
        groups.append(cur)
    return groups


# ---------------------------------------------------------------- writers

def srt_time(t: float) -> str:
    ms = int(round(max(0.0, t) * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def ass_time(t: float) -> str:
    cs = int(round(max(0.0, t) * 100))
    h, cs = divmod(cs, 360_000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def ass_color(hex_rgb: str) -> str:
    """'#FFD400' -> '&H0000D4FF' (ASS is &HAABBGGRR)."""
    h = hex_rgb.lstrip("#")
    if len(h) != 6 or not re.fullmatch(r"[0-9a-fA-F]{6}", h):
        raise ValueError(f"colour must look like #RRGGBB, got {hex_rgb!r}")
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"&H00{b}{g}{r}".upper()


def ass_escape(text: str) -> str:
    return text.replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", " ")


def group_times(groups: Sequence[Sequence[Dict]], hold: float = 0.4) -> List[Tuple[float, float]]:
    """On-screen time of each group: first word start -> last word end + hold (never over the next)."""
    out = []
    for k, g in enumerate(groups):
        end = g[-1]["e"] + hold
        if k + 1 < len(groups):
            end = min(end, groups[k + 1][0]["s"])
        out.append((g[0]["s"], max(end, g[-1]["e"])))
    return out


def to_srt(groups: Sequence[Sequence[Dict]], upper: bool = False) -> str:
    rows = []
    for n, ((s, e), g) in enumerate(zip(group_times(groups), groups), 1):
        text = " ".join(w["w"] for w in g)
        rows.append(f"{n}\n{srt_time(s)} --> {srt_time(e)}\n{text.upper() if upper else text}\n")
    return "\n".join(rows)


def to_ass(groups: Sequence[Sequence[Dict]], width: int, height: int, mode: str = "highlight",
           font: str = "Arial", size: Optional[int] = None, color: str = "#FFFFFF",
           highlight: str = "#FFD400", outline: float = 3.0, margin_v: Optional[int] = None,
           upper: bool = False) -> str:
    """ASS subtitles. mode: highlight (line stays, spoken word coloured), word (one word at a time),
    line (plain lines)."""
    if mode not in ("highlight", "word", "line"):
        raise ValueError("mode must be highlight, word or line")
    size = size or max(18, int(round(min(width, height) * 0.065)))
    margin_v = margin_v if margin_v is not None else int(round(height * 0.08))
    base, hi = ass_color(color), ass_color(highlight)
    head = (
        "[Script Info]\nScriptType: v4.00+\nWrapStyle: 0\nScaledBorderAndShadow: yes\n"
        f"PlayResX: {width}\nPlayResY: {height}\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{font},{size},{base},{base},&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,"
        f"{outline},0,2,{int(width * 0.06)},{int(width * 0.06)},{margin_v},1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    ev = []

    def word(w):
        t = ass_escape(w["w"])
        return t.upper() if upper else t

    for (gs, ge), g in zip(group_times(groups), groups):
        if mode == "line":
            ev.append((gs, ge, " ".join(word(w) for w in g)))
            continue
        for i, w in enumerate(g):
            s = gs if i == 0 else w["s"]
            e = g[i + 1]["s"] if i + 1 < len(g) else ge
            if e <= s:
                continue
            if mode == "word":
                text = word(w)
            else:
                text = " ".join(("{\\c" + hi + "&}" + word(x) + "{\\c" + base + "&}") if j == i else word(x)
                                for j, x in enumerate(g))
            ev.append((s, e, text))
    lines = [f"Dialogue: 0,{ass_time(s)},{ass_time(e)},Default,,0,0,0,,{t}" for s, e, t in ev]
    return head + "\n".join(lines) + "\n"


# ---------------------------------------------------------------- caption check

def coverage_gaps(spans: Sequence[Sequence[float]], words: Sequence[Dict], min_len: float = 0.4,
                  min_cov: float = 0.5) -> List[Tuple[float, float, float]]:
    """Speech stretches longer than min_len whose caption-word coverage is under min_cov.
    Returns (start, end, coverage) for each gap."""
    bad = []
    for s, e in spans:
        if e - s <= min_len:
            continue
        cov = sum(max(0.0, min(e, w["e"]) - max(s, w["s"])) for w in words) / (e - s)
        if cov < min_cov:
            bad.append((s, e, cov))
    return bad


def audio_seconds(audio) -> float:
    return len(audio) / SR
