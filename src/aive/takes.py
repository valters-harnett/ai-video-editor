"""Step 2: choose which takes to keep.

A takes list names islands in the order they should play:

    N        island N whole
    N-M      islands N..M as one continuous span (natural pauses between them kept, long ones capped)
    N@a-b    only raw time a..b of island N (to drop a false start inside an island)

`suggest_takes` makes a first pick automatically with the rule a human editor uses:
keep the LAST clean, complete take of each line. It drops islands that are only fillers, end on a
cut-off word, are chatter between takes ("let me start again"), or are restarted by a later island.
Always read the report: it is a suggestion, not a verdict.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

FILLERS = {"um", "uh", "erm", "hmm", "mm", "ah", "eh", "uhh", "umm", "mhm"}
CHATTER = ("let me start again", "start again", "one more time", "from the top", "take two",
           "let me try that again", "try that again", "let me redo", "scratch that", "hold on")
SENTENCE_END = re.compile(r"[.?!]['\")\]]*\s*$")


@dataclass
class Take:
    first: int
    last: int
    start: Optional[float] = None  # only for N@a-b
    end: Optional[float] = None
    label: str = ""

    @property
    def ids(self) -> List[int]:
        return list(range(self.first, self.last + 1))

    @property
    def partial(self) -> bool:
        return self.start is not None


def parse_take(item: str) -> Take:
    """Parse one takes-list item: '7', '2-5' or '4@12.5-15.25'."""
    item = item.strip()
    m = re.fullmatch(r"(\d+)@([\d.]+)-([\d.]+)", item)
    if m:
        s, e = float(m[2]), float(m[3])
        if e <= s:
            raise ValueError(f"take '{item}': end must be after start")
        return Take(int(m[1]), int(m[1]), s, e, item)
    m = re.fullmatch(r"(\d+)(?:-(\d+))?", item)
    if not m:
        raise ValueError(f"bad take '{item}' (use N, N-M or N@start-end)")
    a, b = int(m[1]), int(m[2] or m[1])
    if b < a:
        raise ValueError(f"take '{item}': range runs backwards")
    return Take(a, b, label=item)


def read_takes(text: str) -> List[str]:
    """Takes from a file's text: whitespace / newline separated, '#' starts a comment."""
    items: List[str] = []
    for line in text.splitlines():
        items += line.split("#", 1)[0].split()
    return items


def read_takes_file(path: str | Path) -> List[str]:
    return read_takes(Path(path).read_text(encoding="utf-8"))


def norm_words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9$%']+", text.lower().replace(",", ""))


def content_words(text: str) -> List[str]:
    return [w for w in norm_words(text) if w not in FILLERS]


def is_cut_off(text: str) -> bool:
    """Ends on a broken word: 'the mar-' or a trailing dash."""
    t = text.strip()
    return bool(t) and t.endswith(("-", "—", "–"))


LEAD_INS = {"so", "and", "okay", "ok", "right", "now", "well", "but", "like"}


def _strip_lead(ws: List[str]) -> List[str]:
    i = 0
    while i < len(ws) - 1 and ws[i] in LEAD_INS:
        i += 1
    return ws[i:]


def _restarted_by(a: List[str], b: List[str]) -> bool:
    """True if line b looks like a new attempt at line a (same opening, similar wording).
    Lead-in words ('so', 'and', 'okay') are ignored: 'So today I-' is restarted by 'Today I want...'."""
    a, b = _strip_lead(a), _strip_lead(b)
    if not a or not b:
        return False
    if len(a) == 1:
        return b[0] == a[0]
    if a[:2] != b[:2]:
        return False
    ratio = difflib.SequenceMatcher(a=a, b=b[: len(a) + 2], autojunk=False).ratio()
    return ratio >= 0.5


def suggest_takes(islands: Sequence[Dict], lookahead: int = 6) -> Tuple[List[str], List[str]]:
    """Pick the last clean take of each line. Returns (takes items, report lines)."""
    keep: List[int] = []
    report: List[str] = []
    for i, isl in enumerate(islands):
        text = isl.get("text", "")
        cw = content_words(text)
        why = None
        if not cw:
            why = "only fillers / no words"
        elif all(w in LEAD_INS | {"alright", "all", "yeah", "yes"} for w in cw):
            why = "lead-in word only"
        elif any(c in " ".join(norm_words(text)) for c in CHATTER):
            why = "chatter between takes"
        elif is_cut_off(text):
            why = "ends on a cut-off word"
        else:
            for j in range(i + 1, min(len(islands), i + 1 + lookahead)):
                if _restarted_by(cw, content_words(islands[j].get("text", ""))):
                    why = f"retaken at #{j:03d}"
                    break
        if why:
            report.append(f"drop #{i:03d}  {why:28s} {text}")
        else:
            keep.append(i)
            report.append(f"keep #{i:03d}  {'':28s} {text}")
    return group_takes(keep, islands), report


def group_takes(keep: Sequence[int], islands: Sequence[Dict]) -> List[str]:
    """Join consecutive kept islands into N-M spans while the sentence runs on, so a line that
    pauses mid-sentence plays as one continuous piece."""
    items: List[str] = []
    run: List[int] = []
    for i in keep:
        if run and i == run[-1] + 1 and not SENTENCE_END.search(islands[run[-1]].get("text", "")):
            run.append(i)
            continue
        if run:
            items.append(str(run[0]) if len(run) == 1 else f"{run[0]}-{run[-1]}")
        run = [i]
    if run:
        items.append(str(run[0]) if len(run) == 1 else f"{run[0]}-{run[-1]}")
    return items
