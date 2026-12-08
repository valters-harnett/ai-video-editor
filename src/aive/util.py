"""Small shared helpers: work folders, JSON, ffprobe."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict

MEDIA_EXT = {".mov", ".mp4", ".mkv", ".m4v", ".avi", ".webm", ".mts", ".wav", ".mp3", ".m4a", ".flac"}


def workdir_for(target: str | Path, work_root: str | Path = "work", create: bool = True) -> Path:
    """A media file maps to <work_root>/<file stem>/; a folder is used as the work folder itself."""
    p = Path(target)
    if p.suffix.lower() in MEDIA_EXT or p.is_file():
        d = Path(work_root) / p.stem.replace(" ", "_")
    else:
        d = p
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path: str | Path, data: Any) -> None:
    Path(path).write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def probe(path: str | Path) -> Dict[str, float]:
    """Duration, width, height and fps of a video (width/height/fps are 0 for audio-only files)."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,r_frame_rate:format=duration",
         "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
    info = json.loads(out)
    v = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    fps = 0.0
    if v and v.get("r_frame_rate", "0/0") != "0/0":
        num, den = v["r_frame_rate"].split("/")
        fps = float(num) / float(den)
    return {"duration": float(info["format"].get("duration", 0.0)),
            "width": int(v["width"]) if v else 0, "height": int(v["height"]) if v else 0, "fps": fps}
