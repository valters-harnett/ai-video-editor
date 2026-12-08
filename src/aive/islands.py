"""Step 1: split a raw recording into speech islands and transcribe each island on its own.

Whisper run over a whole file smooths away false starts ("inside... inside the") and stretches word
times across pauses. Transcribing each island alone, with a prompt that primes it to write
disfluencies, keeps every false start, stutter and restart visible as its own numbered line, which
is what makes picking the right take possible.

Writes <work>/islands.json and a readable <work>/islands.txt.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from .audio import FPS, find_islands, load_audio
from .util import save_json


def format_line(i: int, s: float, e: float, gap_before: float, text: str) -> str:
    return f"#{i:03d} {s:8.2f}-{e:8.2f} ({e - s:4.1f}s, gap {gap_before:4.2f})  {text}"


def run_islands(src: str | Path, work: Path, gap: float = 0.18, vad: str = "silero",
                model=None, prompt: Optional[str] = None, language: Optional[str] = "en",
                out_name: str = "islands", quiet: bool = False) -> Dict:
    """Detect and (if `model` is given) transcribe the islands of `src`. Returns the islands dict."""
    from .asr import DISFLUENCY_PROMPT, transcribe_span

    src = Path(src).resolve()
    audio = load_audio(src)
    spans, env, floor = find_islands(audio, gap=gap, vad=vad)
    if not quiet:
        print(f"{len(spans)} islands, room floor {floor:.1f} dBFS", flush=True)
    res: List[Dict] = []
    lines: List[str] = []
    for i, (s, e) in enumerate(spans):
        words, lp = ([], -9.0)
        if model is not None:
            words, lp = transcribe_span(model, audio, s, e, prompt=prompt or DISFLUENCY_PROMPT, language=language)
        text = "".join(w["w"] for w in words).strip()
        seg = env[int(s * FPS): int(e * FPS)]
        res.append({"id": i, "s": round(s, 3), "e": round(e, 3), "text": text, "words": words,
                    "logprob": round(lp, 2), "peak": round(float(seg.max()) if len(seg) else -99.0, 1)})
        line = format_line(i, s, e, s - spans[i - 1][1] if i else s, text)
        lines.append(line)
        if not quiet:
            print(line, flush=True)
    data = {"src": str(src), "floor": round(float(floor), 2), "gap": gap, "islands": res,
            "duration": round(len(audio) / 16000, 3)}
    save_json(work / f"{out_name}.json", data)
    (work / f"{out_name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return data

