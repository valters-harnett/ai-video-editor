"""Step 6: burn the captions into the cut with ffmpeg (libass). No other overlays, no music."""
from __future__ import annotations

import subprocess
from pathlib import Path


def burn_captions(video: str | Path, ass: str | Path, out: str | Path, crf: int = 18) -> Path:
    """Render `video` with `ass` subtitles burned in; audio is copied untouched.
    ffmpeg runs inside the subtitle's folder so the filter gets a plain relative file name
    (Windows drive letters need awkward escaping inside filter strings)."""
    video, ass, out = Path(video).resolve(), Path(ass).resolve(), Path(out).resolve()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vf", f"subtitles={ass.name}",
                    "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
                    "-c:a", "copy", "-movflags", "+faststart", str(out)], check=True, cwd=str(ass.parent))
    return out
