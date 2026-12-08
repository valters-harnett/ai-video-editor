"""aive - AI video editor command line.

    aive edit raw.mov                    # everything: islands -> takes -> cut -> check x2 -> captions -> render
    aive islands raw.mov                 # 1. speech islands, each transcribed alone  -> work/raw/islands.txt
    aive takes work/raw                  # 2. suggest the last clean take of each line -> work/raw/takes.txt
    aive cut work/raw                    # 3. cut only in silence                     -> work/raw/cut.mp4
    aive check work/raw                  # 4. pass 1 joins + pass 2 re-transcription  -> work/raw/check.txt
    aive captions work/raw               # 5. word-by-word captions                   -> captions.ass / .srt
    aive render work/raw                 # 6. burn captions                           -> work/raw/final.mp4

Every command takes either the raw media file or its work folder.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .util import load_json, probe, save_json, workdir_for


# ---------------------------------------------------------------- shared options

def _asr_args(p: argparse.ArgumentParser) -> None:
    from .asr import DEFAULT_MODEL
    g = p.add_argument_group("transcription (faster-whisper)")
    g.add_argument("--model", default=DEFAULT_MODEL,
                   help=f"whisper model name or local path (default {DEFAULT_MODEL}; large-v3 catches the most "
                        "stutters; env AIVE_MODEL sets the default)")
    g.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"],
                   help="cpu (default, int8), cuda (float16) or auto (try cuda, fall back to cpu)")
    g.add_argument("--compute-type", default=None, help="override, e.g. int8, int8_float16, float16, float32")
    g.add_argument("--language", default="en", help="spoken language code (default en); 'auto' to detect")
    g.add_argument("--prompt", default=None, help="extra words to prime Whisper with (names, jargon)")
    g.add_argument("--model-dir", default=None, help="where to download / look for models")


def _work_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("target", help="raw media file or its work folder")
    p.add_argument("--work-root", default="work", help="parent folder for work folders (default ./work)")


def _model(a):
    from .asr import load_model
    print(f"  loading whisper '{a.model}' on {a.device} ...", flush=True)
    return load_model(a.model, device=a.device, compute_type=a.compute_type, download_root=a.model_dir)


def _lang(a) -> Optional[str]:
    return None if a.language == "auto" else a.language


def _prompt(a, base: str) -> str:
    return (base + " " + a.prompt).strip() if a.prompt else base


def _wd(a) -> Path:
    return workdir_for(a.target, a.work_root)


def _need(path: Path, hint: str) -> Path:
    if not path.exists():
        raise SystemExit(f"missing {path} - run `{hint}` first")
    return path


# ---------------------------------------------------------------- commands

def cmd_islands(a) -> int:
    from .asr import DISFLUENCY_PROMPT
    from .islands import run_islands
    src = Path(a.target)
    if not src.is_file():
        raise SystemExit(f"{src} is not a file")
    wd = _wd(a)
    model = None if a.no_asr else _model(a)
    run_islands(src, wd, gap=a.gap, vad=a.vad, model=model, prompt=_prompt(a, DISFLUENCY_PROMPT),
                language=_lang(a))
    print(f"-> {wd / 'islands.txt'}")
    return 0


def cmd_takes(a) -> int:
    from .takes import suggest_takes
    wd = _wd(a)
    isl = load_json(_need(wd / "islands.json", "aive islands"))["islands"]
    items, report = suggest_takes(isl)
    (wd / "takes_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    out = wd / "takes.txt"
    if out.exists() and not a.force:
        print("\n".join(report))
        print(f"\nsuggested: {' '.join(items)}")
        print(f"{out} exists (your own pick?) - not overwritten. Use --force to replace it.")
        return 0
    out.write_text("# suggested by `aive takes` - edit freely. N | N-M | N@start-end\n" + " ".join(items) + "\n",
                   encoding="utf-8")
    print("\n".join(report))
    print(f"\n{len(items)} takes -> {out}")
    return 0


def cmd_cut(a) -> int:
    from .audio import envelope, load_audio
    from .cutter import Cutter, describe, join_times, plan_spans, render_cut, tighten
    from .takes import read_takes_file

    wd = _wd(a)
    isl = load_json(_need(wd / "islands.json", "aive islands"))
    if a.take:
        items = a.take
    else:
        tf = Path(a.takes_file) if a.takes_file else wd / "takes.txt"
        items = read_takes_file(_need(tf, "aive takes"))
    if not items:
        raise SystemExit("no takes given")
    src = Path(isl["src"])
    env = envelope(load_audio(src))
    cutter = Cutter(env)
    spans = plan_spans(items, isl["islands"], cutter, pre=a.pre, post=a.post, mid=a.mid)
    info = probe(src)
    if a.gaze:
        from .gaze import gaze_trim
        if not info["width"]:
            raise SystemExit("--gaze needs a video")
        spans = gaze_trim(spans, isl["islands"], src, info["width"], info["height"])
    if a.tight:
        spans = tighten(spans, env, a.tight, speed=a.speed,
                        islands=[(x["s"], x["e"]) for x in isl["islands"]])
    print("\n".join(describe(spans, isl["islands"])))
    segs = [[round(s, 3), round(e, 3)] for s, e, _ in spans]
    total = sum(e - s for s, e in segs) / a.speed
    print(f"{len(segs)} segments, {total:.1f} s")
    cut = {"src": str(src), "segments": segs, "joins": join_times(segs, a.speed), "take": items,
           "speed": a.speed, "tight": a.tight, "flip": a.flip}
    save_json(wd / "cut.json", cut)
    if a.dry:
        return 0
    has_video = bool(info["width"])
    out = wd / ("cut.mp4" if has_video else "cut.m4a")
    fps = a.fps or (round(info["fps"]) if info["fps"] else 30)
    cut["joins"] = render_cut(src, segs, out, speed=a.speed, flip=a.flip, size=a.size, fps=fps,
                              loudnorm=None if a.no_loudnorm else a.loudnorm, has_video=has_video)
    cut["out"] = out.name
    save_json(wd / "cut.json", cut)
    print(f"-> {out}")
    return 0


def _cut_media(wd: Path) -> Path:
    cut = load_json(_need(wd / "cut.json", "aive cut"))
    return _need(wd / cut.get("out", "cut.mp4"), "aive cut")


def cmd_check(a) -> int:
    from .asr import DISFLUENCY_PROMPT
    from .check import run_check
    wd = _wd(a)
    cut = load_json(_need(wd / "cut.json", "aive cut"))
    isl = load_json(_need(wd / "islands.json", "aive islands"))
    src = Path(a.src) if a.src else _cut_media(wd)
    model = None if a.fast else _model(a)
    rep, bad = run_check(src, cut, isl, model=model, prompt=_prompt(a, DISFLUENCY_PROMPT), language=_lang(a),
                         label=src.name)
    out = wd / ("check_final.txt" if a.src else "check.txt")
    out.write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))
    print(f"-> {out}")
    return 1 if bad and a.strict else 0


def cmd_captions(a) -> int:
    from .audio import find_islands, load_audio
    from .captions import apply_fixes, coverage_gaps, group_words, to_ass, to_srt, transcribe_lines
    wd = _wd(a)
    src = Path(a.src) if a.src else _cut_media(wd)
    audio = load_audio(src)
    spans, _, _ = find_islands(audio, 0.18)  # every pause: each line transcribed on its own
    if a.reuse and (wd / "words.json").exists():
        words = load_json(wd / "words.json")["words"]
    else:
        words = transcribe_lines(audio, spans, _model(a), prompt=a.prompt, language=_lang(a))
    if a.fixes:
        words = apply_fixes(words, load_json(a.fixes))
    save_json(wd / "words.json", {"words": words, "duration": round(len(audio) / 16000, 3)})
    groups = group_words(words, max_words=a.max_words, max_chars=a.max_chars)
    info = probe(src)
    w, h = (info["width"], info["height"]) if info["width"] else (1920, 1080)
    (wd / "captions.srt").write_text(to_srt(groups, upper=a.upper), encoding="utf-8")
    (wd / "captions.ass").write_text(
        to_ass(groups, w, h, mode=a.mode, font=a.font, size=a.font_size, color=a.color, highlight=a.highlight,
               upper=a.upper), encoding="utf-8")
    print(" ".join(x["w"] for x in words))
    gaps = coverage_gaps(spans, words)
    for s, e, cov in gaps:
        print(f"  !! speech {s:.2f}-{e:.2f} has captions over only {cov:.0%}")
    print(f"{len(words)} words in {len(groups)} caption lines; {len(spans)} speech stretches, "
          f"{len(gaps)} without captions")
    print(f"-> {wd / 'captions.ass'}  {wd / 'captions.srt'}")
    return 1 if gaps and a.strict else 0


def cmd_render(a) -> int:
    from .render import burn_captions
    wd = _wd(a)
    video = _cut_media(wd)
    ass = _need(wd / "captions.ass", "aive captions")
    out = Path(a.out) if a.out else wd / "final.mp4"
    burn_captions(video, ass, out)
    print(f"-> {out}")
    return 0


def cmd_edit(a) -> int:
    """The whole method in one go. Stops after the takes when --review is given."""
    wd = _wd(a)
    src = Path(a.target)
    if not src.is_file():
        raise SystemExit(f"{src} is not a file")
    ns = argparse.Namespace(**vars(a))
    if not (wd / "islands.json").exists() or a.redo:
        ns.no_asr, ns.vad = False, a.vad
        cmd_islands(ns)
    if a.takes:
        (wd / "takes.txt").write_text(Path(a.takes).read_text(encoding="utf-8"), encoding="utf-8")
    elif not (wd / "takes.txt").exists() or a.redo:
        ns.force = True
        cmd_takes(ns)
    if a.review:
        print(f"\nReview {wd / 'takes.txt'} against {wd / 'islands.txt'}, then run `aive edit {src}` again.")
        return 0
    ns.take, ns.takes_file, ns.dry = None, None, False
    cmd_cut(ns)
    ns.src, ns.fast = None, a.fast_check
    cmd_check(ns)
    ns.src, ns.reuse = None, False
    cmd_captions(ns)
    cmd_render(ns)
    # check twice: the final file's joins again (timing only)
    final = Path(a.out) if a.out else wd / "final.mp4"
    ns.src, ns.fast = str(final), True
    cmd_check(ns)
    print(f"\nDone: {final}\nRead {wd / 'check.txt'} and {wd / 'check_final.txt'} before you publish.")
    return 0


# ---------------------------------------------------------------- parser

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="aive", description="AI video editor: best takes only, cuts only in silence, "
                                 "every join checked twice, word-by-word captions.")
    ap.add_argument("--version", action="version", version=f"aive {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def cut_opts(p):
        g = p.add_argument_group("cutting")
        g.add_argument("--pre", type=float, default=0.15, help="lead-in before the first sound (s, default 0.15)")
        g.add_argument("--post", type=float, default=0.45, help="landing pause after a sentence end (s, default 0.45)")
        g.add_argument("--mid", type=float, default=0.28, help="pause after a mid-sentence take (s, default 0.28)")
        g.add_argument("--speed", type=float, default=1.0, help="play faster with pitch kept (atempo), e.g. 1.2")
        g.add_argument("--tight", type=float, default=0.0,
                       help="target silence across each cut in output seconds, e.g. 0.24 (0 = off)")
        g.add_argument("--flip", action="store_true", help="mirror the picture (off by default: footage stays as recorded)")
        g.add_argument("--gaze", action="store_true", help="experimental: trim script read-downs (needs opencv)")
        g.add_argument("--size", default=None, help="output size WxH, e.g. 1920x1080 (default: keep the source size)")
        g.add_argument("--fps", type=float, default=None, help="output frame rate (default: the source's)")
        g.add_argument("--loudnorm", type=float, default=-16.0, help="loudness target LUFS (default -16)")
        g.add_argument("--no-loudnorm", action="store_true", help="leave the level as recorded")

    def cap_opts(p):
        g = p.add_argument_group("captions")
        g.add_argument("--mode", default="highlight", choices=["highlight", "word", "line"],
                       help="highlight = line stays, spoken word coloured (default); word = one word at a time")
        g.add_argument("--max-words", type=int, default=4)
        g.add_argument("--max-chars", type=int, default=22)
        g.add_argument("--font", default="Arial")
        g.add_argument("--font-size", type=int, default=None, help="default: 6.5%% of the shorter side")
        g.add_argument("--color", default="#FFFFFF")
        g.add_argument("--highlight", default="#FFD400")
        g.add_argument("--upper", action="store_true", help="ALL CAPS captions")
        g.add_argument("--fixes", default=None, help='json of misheard words, {"wisper": "Whisper"}')

    p = sub.add_parser("islands", help="split a raw recording into speech islands, each transcribed alone")
    _work_args(p)
    p.add_argument("--gap", type=float, default=0.18, help="shortest pause that splits islands (s, default 0.18)")
    p.add_argument("--vad", default="silero", choices=["silero", "energy"], help="voice detection (default silero)")
    p.add_argument("--no-asr", action="store_true", help="find islands only, no transcription")
    _asr_args(p)
    p.set_defaults(func=cmd_islands)

    p = sub.add_parser("takes", help="suggest the last clean take of each line -> takes.txt")
    _work_args(p)
    p.add_argument("--force", action="store_true", help="overwrite an existing takes.txt")
    p.set_defaults(func=cmd_takes)

    p = sub.add_parser("cut", help="cut the takes out of the raw file, only in silence")
    _work_args(p)
    p.add_argument("--take", nargs="+", help="takes in play order: N | N-M | N@start-end (default: takes.txt)")
    p.add_argument("--takes-file", default=None)
    p.add_argument("--dry", action="store_true", help="plan only, write cut.json, no render")
    cut_opts(p)
    p.set_defaults(func=cmd_cut)

    p = sub.add_parser("check", help="pass 1 join timing + pass 2 independent re-transcription")
    _work_args(p)
    p.add_argument("--src", default=None, help="check another file (e.g. the final render) against cut.json")
    p.add_argument("--fast", action="store_true", help="pass 1 only (no transcription)")
    p.add_argument("--strict", action="store_true", help="exit 1 when anything is flagged")
    _asr_args(p)
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("captions", help="word-by-word captions, one spoken line at a time")
    _work_args(p)
    p.add_argument("--src", default=None, help="media to caption (default: the cut)")
    p.add_argument("--reuse", action="store_true", help="restyle from words.json without transcribing again")
    p.add_argument("--strict", action="store_true", help="exit 1 when speech has no captions")
    cap_opts(p)
    _asr_args(p)
    p.set_defaults(func=cmd_captions)

    p = sub.add_parser("render", help="burn captions.ass into the cut -> final.mp4")
    _work_args(p)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("edit", help="the whole edit: islands, takes, cut, check, captions, render, check again")
    _work_args(p)
    p.add_argument("--takes", default=None, help="use this takes file instead of the automatic pick")
    p.add_argument("--review", action="store_true", help="stop after suggesting takes so you can edit them")
    p.add_argument("--redo", action="store_true", help="redo islands and takes even if they exist")
    p.add_argument("--gap", type=float, default=0.18)
    p.add_argument("--vad", default="silero", choices=["silero", "energy"])
    p.add_argument("--fast-check", action="store_true", help="skip pass 2 of the first check")
    p.add_argument("--strict", action="store_true")
    p.add_argument("--out", default=None)
    cut_opts(p)
    cap_opts(p)
    _asr_args(p)
    p.set_defaults(func=cmd_edit)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return a.func(a) or 0
    except ValueError as e:
        print(f"aive: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
