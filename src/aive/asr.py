"""faster-whisper loading and per-clip transcription.

Defaults to CPU with int8 weights: it runs everywhere, and the CUDA path often fails on machines
that have a GPU but are missing the cuBLAS / cuDNN libraries. Pass device="cuda" (or "auto") to use
a GPU when it is set up.
"""
from __future__ import annotations

import os
import site
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .audio import SR

DEFAULT_MODEL = os.environ.get("AIVE_MODEL", "small")

# Primes Whisper to WRITE disfluencies instead of cleaning them up, so false starts and stutters
# show up in the text and the bad takes can be found.
DISFLUENCY_PROMPT = ("Um, uh, so, I- I mean, like, the- the thing, you know. Hmm. Okay so, so basically, uh, "
                     "right.")


def _add_cuda_dlls() -> None:
    """pip's nvidia-cublas / nvidia-cudnn wheels ship DLLs Windows won't find on its own."""
    if os.name != "nt":
        return
    try:
        bases = site.getsitepackages() + [site.getusersitepackages()]
    except AttributeError:  # some virtualenvs
        bases = []
    for base in bases:
        for sub in ("nvidia/cublas/bin", "nvidia/cudnn/bin"):
            p = Path(base) / sub
            if p.is_dir():
                os.add_dll_directory(str(p))
                os.environ["PATH"] = str(p) + os.pathsep + os.environ.get("PATH", "")


def load_model(name: str = DEFAULT_MODEL, device: str = "cpu", compute_type: Optional[str] = None,
               download_root: Optional[str] = None):
    """Load a faster-whisper model. device: cpu (default), cuda, or auto (try cuda, fall back to cpu)."""
    from faster_whisper import WhisperModel

    def make(dev):
        ct = compute_type or ("float16" if dev == "cuda" else "int8")
        return WhisperModel(name, device=dev, compute_type=ct, download_root=download_root)

    if device == "cpu":
        return make("cpu")
    _add_cuda_dlls()
    if device == "cuda":
        return make("cuda")
    try:
        return make("cuda")
    except Exception as e:  # no GPU / missing CUDA libraries
        print(f"  GPU unavailable ({e.__class__.__name__}), using CPU int8", flush=True)
        return make("cpu")


def transcribe_span(model, audio: np.ndarray, s: float, e: float, pad: float = 0.15,
                    prompt: str = DISFLUENCY_PROMPT, language: Optional[str] = "en",
                    beam_size: int = 5) -> Tuple[List[Dict], float]:
    """Transcribe audio[s-pad : e+pad] on its own (no context from neighbouring lines).
    Returns (words with absolute times, mean avg_logprob)."""
    lo, hi = max(0, int((s - pad) * SR)), min(len(audio), int((e + pad) * SR))
    segs, _ = model.transcribe(audio[lo:hi], language=language, word_timestamps=True, vad_filter=False,
                               condition_on_previous_text=False, initial_prompt=prompt or None,
                               beam_size=beam_size)
    words, lp = [], []
    for sg in segs:
        lp.append(sg.avg_logprob)
        for w in sg.words or []:
            words.append({"w": w.word, "s": round(lo / SR + w.start, 3), "e": round(lo / SR + w.end, 3),
                          "p": round(w.probability, 2)})
    return words, (float(np.mean(lp)) if lp else -9.0)


def transcribe_file(model, path: str, language: Optional[str] = "en", beam_size: int = 5) -> str:
    """One plain pass over a whole file (used as the second, independent read in `check`)."""
    segs, _ = model.transcribe(str(path), language=language, vad_filter=False,
                               condition_on_previous_text=False, beam_size=beam_size)
    return " ".join(sg.text.strip() for sg in segs)
