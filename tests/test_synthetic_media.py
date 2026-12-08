"""End-to-end on generated media (no speech model needed): tones stand in for spoken lines.

Needs ffmpeg on PATH; skipped otherwise.
"""
import shutil
import subprocess

import pytest

from aive import cli
from aive.audio import find_islands, load_audio
from aive.check import join_report, speech_threshold
from aive.audio import envelope
from aive.util import load_json, probe

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")

# "lines" (440 Hz tone) at 0.5-1.5, 2.5-3.2 and 4.0-5.0 s over quiet room noise (~ -60 dBFS)
EXPR = ("0.3*sin(2*PI*440*t)*(between(t,0.5,1.5)+between(t,2.5,3.2)+between(t,4.0,5.0))"
        "+0.002*(random(0)*2-1)")
LINES = [(0.5, 1.5), (2.5, 3.2), (4.0, 5.0)]


def make_wav(path):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"aevalsrc='{EXPR}':s=48000:d=6",
                    str(path)], check=True)


def make_video(path):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=6",
                    "-f", "lavfi", "-i", f"aevalsrc='{EXPR}':s=48000:d=6", "-shortest",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)], check=True)


def test_islands_found_on_tone_and_silence(tmp_path):
    wav = tmp_path / "tones.wav"
    make_wav(wav)
    spans, env, floor = find_islands(load_audio(wav), gap=0.18, vad="energy")
    assert len(spans) == 3
    for (s, e), (ts, te) in zip(spans, LINES):
        assert abs(s - ts) <= 0.03 and abs(e - te) <= 0.03
    assert floor < -50


def test_cut_and_check_end_to_end(tmp_path):
    raw = tmp_path / "raw.mp4"
    make_video(raw)
    root = str(tmp_path / "work")
    assert cli.main(["islands", str(raw), "--work-root", root, "--vad", "energy", "--no-asr"]) == 0
    wd = tmp_path / "work" / "raw"
    assert len(load_json(wd / "islands.json")["islands"]) == 3

    # keep the 1st and 3rd "lines", drop the middle one
    assert cli.main(["cut", str(raw), "--work-root", root, "--take", "0", "2", "--no-loudnorm"]) == 0
    cut = load_json(wd / "cut.json")
    assert len(cut["segments"]) == 2 and len(cut["joins"]) == 1
    info = probe(wd / "cut.mp4")
    expected = sum(e - s for s, e in cut["segments"])
    assert abs(info["duration"] - expected) < 0.1
    assert (info["width"], info["height"]) == (320, 180)  # footage kept as recorded

    # pass 1 on the cut: the join sits in room tone with room either side
    env = envelope(load_audio(wd / "cut.mp4"))
    (j,) = join_report(env, cut["joins"], speech_threshold(env))
    assert j["ok"], j
    assert cli.main(["check", str(wd), "--fast", "--strict"]) == 0

    # 1.25x with tight joins still cuts only in silence
    assert cli.main(["cut", str(raw), "--work-root", root, "--take", "0", "1", "2", "--speed", "1.25",
                     "--tight", "0.3", "--no-loudnorm"]) == 0
    assert cli.main(["check", str(wd), "--fast", "--strict"]) == 0


def test_render_burns_captions(tmp_path):
    raw = tmp_path / "clip.mp4"
    make_video(raw)
    root = str(tmp_path / "work")
    cli.main(["islands", str(raw), "--work-root", root, "--vad", "energy", "--no-asr"])
    cli.main(["cut", str(raw), "--work-root", root, "--take", "0-2", "--no-loudnorm"])
    wd = tmp_path / "work" / "clip"
    from aive.captions import group_words, to_ass
    words = [{"w": "Hello", "s": 0.2, "e": 0.6}, {"w": "world.", "s": 0.6, "e": 1.0}]
    (wd / "captions.ass").write_text(to_ass(group_words(words), 320, 180), encoding="utf-8")
    assert cli.main(["render", str(wd)]) == 0
    assert probe(wd / "final.mp4")["duration"] > 1.0
