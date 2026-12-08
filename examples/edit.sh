#!/bin/sh
# Example: a full edit with the settings that suit most talking-head videos.
#   1.2x delivery (pitch kept), ~0.24 s of silence across each cut, captions in caps.
set -e
RAW="${1:?usage: examples/edit.sh raw.mov}"
aive islands "$RAW" --model large-v3
aive takes "$RAW"
# read work/<name>/islands.txt + takes_report.txt, fix work/<name>/takes.txt if needed
aive cut "$RAW" --speed 1.2 --pre 0.22 --post 0.38 --tight 0.24
aive check "$RAW" --model large-v3
aive captions "$RAW" --model large-v3 --upper
aive render "$RAW"
aive check "$RAW" --src "work/$(basename "${RAW%.*}")/final.mp4" --fast
