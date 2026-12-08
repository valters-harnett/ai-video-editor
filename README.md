# AI Video Editor (`aive`)

**Turn a raw talking-head recording into a clean edit: best takes only, cuts only in silence, every join checked twice, word-by-word captions.**

`aive` is an open-source, local, command-line AI video editor for talking-head videos (YouTube, VSLs, ads, courses, podcasts on camera, Reels / TikTok / Shorts). It finds every spoken line, keeps the last clean take of each one, cuts out the restarts, fillers and dead air **only where the audio is silent**, checks every join twice, then burns in word-by-word captions. It runs on your machine with [FFmpeg](https://ffmpeg.org) and [faster-whisper](https://github.com/SYSTRAN/faster-whisper). No cloud, no upload, no subscription.

```bash
pip install -e .                # from a clone of this repo
aive edit raw.mov               # -> work/raw/final.mp4
```

---

## Demo

> **GIF goes here.** Left: the raw recording with a stumbled first take, a "hmm, let me start again" and long pauses. Right: the `aive` edit of the same clip, the restarts gone, the lines flowing at 1.2x, the spoken word lighting up in the captions. Below it, a terminal recording of `aive check` printing every join with its silence before / after and `RESULT: 0 problem(s) flagged`.
>
> Add it as `docs/demo.gif` (it is the one media file `.gitignore` lets through).

---

## Features

- **Speech islands, each transcribed alone.** The recording is split into runs of speech between real pauses (Silero VAD + loudness), and every island is transcribed on its own with a prompt that makes Whisper *write* the stutters and false starts instead of smoothing them away. You see every attempt at every line as a numbered list.
- **Keeps the last clean take.** `aive takes` drops fillers-only lines, cut-off words, chatter between takes ("okay, let me start again") and any line that is restarted later, and writes a `takes.txt` you can edit.
- **Cuts only in silence.** Cut points are placed on the 10 ms loudness envelope: before the in-breath, never on a click, after the last word has fully decayed, never reaching into the neighbouring line. Joins land in room tone, so they are inaudible.
- **Every join checked twice.** Pass 1 measures each join (silence before, silence after, level at the cut) and looks for dead air. Pass 2 re-transcribes the finished cut independently, flags fillers, cut-off words and repeats, and diffs it against the planned script. Then the final render is checked again.
- **Word-by-word captions.** Captions are transcribed one spoken line at a time (no words lost or doubled at chunk edges), grouped into short lines, and burned in with the spoken word highlighted. `.srt` is written too.
- **Flow controls.** `--speed 1.2` (pitch kept with `atempo`), `--tight 0.24` (target silence across each cut), `--pre` / `--post` padding.
- **Footage kept as recorded.** No mirroring, no reframing, no music unless you ask for it (`--flip`, `--size`).
- **CPU by default.** faster-whisper runs on CPU with int8 weights out of the box (CUDA setups often lack the cuBLAS / cuDNN DLLs). `--device cuda` or `--device auto` when your GPU is ready.
- **Agent-ready.** Ships with a [`SKILL.md`](SKILL.md) so Claude Code (or any coding agent) can run the whole method, including the judgement calls.

## Install

Requirements: Python 3.9+, FFmpeg (with libass, which standard builds include) on your `PATH`.

```bash
git clone <this repo> ai-video-editor
cd ai-video-editor
pip install -e .                 # installs the `aive` command
pip install -e ".[gaze]"         # optional: --gaze (needs OpenCV)
pip install -e ".[dev]"          # optional: pytest
```

FFmpeg: `winget install Gyan.FFmpeg` (Windows), `brew install ffmpeg` (macOS), `sudo apt install ffmpeg` (Debian / Ubuntu).

The first run downloads the Whisper model (`small` by default, about 500 MB; `large-v3` about 3 GB).

## Quick start

One command, the whole method:

```bash
aive edit raw.mov --model large-v3
```

Or step by step, with a look at the takes before cutting (recommended for anything you publish):

```bash
aive islands raw.mov --model large-v3     # work/raw/islands.txt  - every line, every attempt
aive takes raw.mov                        # work/raw/takes.txt    - suggested pick (+ takes_report.txt)
# read islands.txt, fix takes.txt if needed
aive cut raw.mov --speed 1.2 --tight 0.24 # work/raw/cut.mp4
aive check raw.mov --model large-v3       # work/raw/check.txt    - pass 1 + pass 2
aive captions raw.mov --model large-v3    # captions.ass / captions.srt / words.json
aive render raw.mov                       # work/raw/final.mp4
aive check raw.mov --src work/raw/final.mp4 --fast   # check the final file again
```

`aive edit raw.mov --review` stops after the takes so you can edit them, then `aive edit raw.mov` again picks up where it left off.

## How it works

```
raw.mov
  │  1. islands    VAD + loudness -> speech islands; each transcribed alone (disfluency prompt)
  │  2. takes      keep the LAST clean take of each line (N | N-M | N@start-end)
  │  3. cut        cut points on the 10 ms envelope, only in room tone; frame-exact clips; concat
  │  4. check      pass 1: join timing + levels + dead air   pass 2: independent re-transcription
  │  5. captions   one spoken line at a time -> grouped -> ASS (word highlight) + SRT
  │  6. render     burn captions (FFmpeg + libass)  ->  check the final file again
  ▼
final.mp4
```

**Why islands and not one big transcript?** Whisper over a whole file "cleans up" what you said: a false start like *"inside... inside the"* becomes *"inside the"*, and word timings stretch across pauses. Edit from that and you keep stutters and clip words. Transcribing each island alone keeps every attempt visible and every edge real.

**Why cut on the envelope?** A cut placed on a Whisper word time is a guess. A cut placed where the measured loudness sits at the room floor is silent by construction. The cutter starts each clip before any in-breath (never halfway through one), backs away from clicks, waits for the word to decay, holds a short landing pause, and is clamped so it can never reach into the neighbouring island.

**Why check twice?** Pass 1 is measurement: every join must have at least 0.20 s of quiet before it and 0.10 s after it (less, on purpose, with `--tight`), and no pause may run past 0.9 s. Pass 2 is a second opinion that never saw the plan: the cut is split and transcribed again from scratch, and anything that sounds like a filler, a cut-off word or a repeat, or that differs from the planned script, is flagged. The final render is checked again so nothing moved on the way out.

## Takes file

```text
1            # island 1 whole
2-3          # islands 2..3 as one continuous span (pauses kept, long ones capped at 0.7 s)
9            # a later, cleaner attempt at the same line
17@62.4-66.1 # only raw seconds 62.4..66.1 of island 17 (drops a false start inside it)
```

Items play in the order written. See [`examples/takes.txt`](examples/takes.txt) and [`examples/islands.txt`](examples/islands.txt) (for that sample, the pick is `1 2-3 5`).

## CLI reference

Every command takes the raw media file or its work folder (`work/<name>/`; change the parent with `--work-root`).

| Command | What it does | Key options |
|---|---|---|
| `aive edit RAW` | Whole method: islands, takes, cut, check, captions, render, check the final | `--review`, `--takes FILE`, `--redo`, `--fast-check`, all cut / caption / model options |
| `aive islands RAW` | Speech islands, each transcribed alone -> `islands.txt`, `islands.json` | `--gap 0.18`, `--vad silero\|energy`, `--no-asr` |
| `aive takes WORK` | Suggest the last clean take of each line -> `takes.txt`, `takes_report.txt` | `--force` |
| `aive cut WORK` | Cut the takes, only in silence -> `cut.mp4`, `cut.json` | `--take ...`, `--takes-file`, `--speed`, `--tight`, `--pre`, `--post`, `--mid`, `--flip`, `--size WxH`, `--fps`, `--loudnorm -16`, `--no-loudnorm`, `--gaze`, `--dry` |
| `aive check WORK` | Pass 1 joins + pass 2 re-transcription -> `check.txt` | `--src FILE` (-> `check_final.txt`), `--fast`, `--strict` |
| `aive captions WORK` | Word-by-word captions -> `captions.ass`, `captions.srt`, `words.json` | `--mode highlight\|word\|line`, `--max-words 4`, `--max-chars 22`, `--font`, `--font-size`, `--color`, `--highlight`, `--upper`, `--fixes FILE`, `--reuse`, `--strict` |
| `aive render WORK` | Burn the captions into the cut -> `final.mp4` | `--out` |

Transcription options (on `islands`, `check`, `captions`, `edit`):

| Option | Default | |
|---|---|---|
| `--model` | `small` (env `AIVE_MODEL`) | any faster-whisper name or a local path; `large-v3` catches the most stutters |
| `--device` | `cpu` | `cpu` (int8), `cuda` (float16), `auto` (try CUDA, fall back to CPU) |
| `--compute-type` | per device | e.g. `int8`, `int8_float16`, `float16` |
| `--language` | `en` | `auto` to detect |
| `--prompt` | | names and jargon to prime Whisper with |
| `--model-dir` | HF cache | where models are downloaded |

`check --strict` and `captions --strict` exit with code 1 when something is flagged, for scripts and CI.

## Use it as a Claude Code / AI agent skill

The edit has two judgement calls a script can't fully own: **which take is the clean one** and **whether a flagged join is a real problem**. [`SKILL.md`](SKILL.md) teaches an agent the method and the rules (cut only in silence, keep the last clean take, check twice, no music unless asked, footage kept as recorded) so it can run `aive`, read `islands.txt`, fix `takes.txt`, and only hand you a cut that passed both checks.

Claude Code:

```bash
mkdir -p ~/.claude/skills/ai-video-editor
cp SKILL.md ~/.claude/skills/ai-video-editor/SKILL.md
```

Then: *"Edit raw.mov with the AI video editor skill, 1.2x, tight joins."* Other agents (Cursor, Codex, Aider, ...) can read `SKILL.md` as project instructions.

## FAQ

**Is it free? Does my video leave my computer?**
Yes, MIT licensed, and no: everything runs locally with FFmpeg and faster-whisper.

**Do I need a GPU?**
No. The default is CPU with int8 weights. With `small`, a 10-minute recording typically transcribes in a few minutes on a modern laptop; `large-v3` is slower but catches more stutters. Use `--device cuda` if your CUDA / cuDNN libraries are installed.

**What does it do with "um" and "uh"?**
Fillers between lines are cut out with the silence around them. Fillers inside a sentence are flagged by `aive check` (pass 2) and dropped by picking another take or an `N@start-end` part of the island; the cutter never cuts inside connected speech, because that is what makes edits sound chopped.

**Will it cut off the end of my words?**
That is the main thing it is built not to do: cuts are placed on measured silence, `--tight` never moves inside an island edge, and pass 1 measures the silence on both sides of every join.

**Can it do jump cuts / punch-ins / b-roll / music?**
Not in this version. It produces the clean spoken edit with captions, which is the base every other style is built on. Keep the `cut.json` joins if you want to put zooms on the cuts in another tool.

**Vertical or horizontal?**
Both: the footage stays the size and orientation it was recorded in (`--size 1080x1920` to crop to a size). Captions scale with the frame.

**Other languages?**
`--language de` (or `auto`). The take picker's filler and chatter word lists are English; edit them in `src/aive/takes.py` for other languages.

**Why is my GPU not used?**
`--device` defaults to `cpu` on purpose. On Windows, `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12` provides the DLLs that `--device cuda` needs; `aive` adds them to the DLL path automatically.

## Development

```bash
pip install -e ".[dev]"
pytest
```

The cut and check logic is pure (NumPy arrays in, numbers out) and unit-tested with synthetic loudness envelopes. `tests/test_synthetic_media.py` generates a test video with FFmpeg (tones standing in for spoken lines over room noise) and runs `islands -> cut -> check -> render` end to end, no speech model needed.

```
src/aive/
  audio.py     load audio, 10 ms envelope, room floor, VAD, speech islands
  asr.py       faster-whisper loading (CPU int8 default) and per-island transcription
  islands.py   step 1
  takes.py     step 2: takes syntax + last-clean-take suggestion
  cutter.py    step 3: cut placement, --tight, frame-exact rendering
  check.py     step 4: pass 1 + pass 2
  captions.py  step 5: words, grouping, ASS / SRT, coverage check
  render.py    step 6: burn captions
  gaze.py      optional: trim script read-downs (OpenCV)
  cli.py       the `aive` command
```

## License

[MIT](LICENSE) © 2026 Valters Harnett
