---
name: ai-video-editor
description: Edit a raw talking-head recording (YouTube video, VSL, ad, course lesson, Reel / Short) into a clean cut with the `aive` CLI - split it into speech islands each transcribed alone, keep the last clean take of every line, cut only in silence, check every join twice (join timing + an independent re-transcription), add word-by-word captions and render. Use when the user gives raw footage and asks to "edit", "cut", "clean up", "remove the retakes / ums / pauses", "tighten it" or "caption it".
---

# AI video editor (talking head)

The method: **islands -> pick the last clean take -> cut only in silence -> check twice -> captions -> render -> check the final file.**
Tooling: the `aive` CLI from this repo (`pip install -e .`), FFmpeg on PATH, faster-whisper (CPU int8 by default).
Run commands from the folder that should hold `work/`. Every command takes the raw file or its work folder `work/<name>/`.

## 1. Speech islands (never edit from one big transcript)
```
aive islands raw.mov --model large-v3          # work/raw/islands.txt
```
Whisper over a whole file smooths false starts away ("inside... inside the" -> "inside the") and stretches
word times across pauses; editing from that keeps stutters and clips words. Islands are runs of speech
between real pauses, each transcribed on its own with a disfluency prompt, so every attempt at every line is
its own numbered row. Add `--prompt "names, product terms"` for jargon. `--device cuda` only if CUDA is set up.

**Read ALL of islands.txt** before choosing anything.

## 2. Pick the takes: the LAST clean, complete take of each line
```
aive takes raw.mov                             # work/raw/takes.txt + takes_report.txt (a suggestion)
```
Then check it against islands.txt yourself and edit `takes.txt`:
- `N` whole island, `N-M` continuous span (a sentence that pauses mid-way), `N@a-b` only raw seconds a..b of
  island N (to drop a false start inside it; only where the audio really pauses there - connected speech has
  no safe cut point, so take the whole island or another take instead).
- Drop: fragments ending in "-", lines that are only "um / hmm / okay", chatter between takes ("let me start
  again"), and every earlier attempt of a line that is said again later.
- Keep the order the story needs; usually the recording order.
- Never invent wording; real numbers and names only as spoken.

## 3. Cut only in silence
```
aive cut raw.mov                               # plain
aive cut raw.mov --speed 1.2 --tight 0.24 --pre 0.22 --post 0.38   # brisk delivery that flows
```
- The cutter starts each clip before any in-breath and never on a click, ends after the last word has fully
  decayed plus a landing pause, and never reaches into a neighbouring island.
- `--tight T` keeps about T seconds of silence across each cut (output time) so lines flow; it never moves a
  cut inside an island edge. `--speed` keeps pitch (atempo). Use `--dry` to see the plan without rendering.
- `--flip` only when the user asks. Footage stays exactly as recorded (orientation, mirroring, size)
  unless they ask otherwise (`--size WxH`).

## 4. Check twice
```
aive check raw.mov --model large-v3            # work/raw/check.txt
```
- **Pass 1** (timing): every join with last word -> cut >= 0.20 s and cut -> next word >= 0.10 s (less with
  `--tight`, scaled to its target), level at the cut near the floor; no pause over 0.9 s.
- **Pass 2** (independent): the cut is re-split and re-transcribed from scratch; no filler, no cut-off word,
  no repeat ("the the"), and no difference from the planned script except harmless spellings
  ("okay"/"ok", numbers written out).
- Every `!!` line must be fixed (change takes, use `N@a-b`, adjust `--pre/--post`) and the cut re-run, or
  explained to the user. A "Thank you for watching" heard on a padded silent stretch is a Whisper
  hallucination: confirm by transcribing that stretch alone before acting on it.

## 5. Captions
```
aive captions raw.mov --model large-v3         # captions.ass (word highlight) + captions.srt + words.json
aive captions raw.mov --reuse --upper --highlight "#00E0FF"   # restyle without transcribing again
```
Each spoken line is transcribed alone, so no line is dropped and no word doubled at a chunk edge. The command
also checks that every stretch of speech has caption words (must report `0 without captions`). Fix misheard
names with `--fixes fixes.json` (`{"wisper": "Whisper"}`).

## 6. Render, then check the final file again
```
aive render raw.mov                            # work/raw/final.mp4
aive check raw.mov --src work/raw/final.mp4 --fast
```
The final file's joins must read the same as the cut's. Only then hand it over, with a short summary:
takes used, length before -> after, both check results, anything you could not fix.

`aive edit raw.mov` runs all six steps (with an automatic take pick); `--review` stops after step 2.

## Rules
- Cut only in silence. Never cut inside a word, a word tail or a breath.
- Keep the last clean take of each line; never stitch half-sentences from different takes unless the audio
  pauses at the stitch.
- Check twice: the cut (pass 1 + pass 2) and the final render. Never deliver with unexplained `!!` lines.
- No music, sound effects or music beds unless the user asks for them.
- Keep the footage as recorded: no mirroring/flipping, cropping or colour changes unless asked.
- Don't change what the speaker says: captions follow the audio; fix only mis-hearings.
- Keep the raw file untouched; everything is written to the work folder.
