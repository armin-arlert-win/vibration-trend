# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/armin-arlert-win/vibration-trend/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/armin-arlert-win/vibration-trend/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Classify an irregularly sampled vibration series and estimate when its
baseline changed. Pure Python 3.13 standard library, no dependencies.

## Usage

`main.py` reads every `*.in` (`{"timestamps": [...], "values": [...]}`)
in `MAKEFUN_INPUT_DIR` (default `/input`) and writes
`{"label", "onset_time"}` to the matching `*.out` in
`MAKEFUN_OUTPUT_DIR` (default `/output`).

```sh
MAKEFUN_INPUT_DIR=./in MAKEFUN_OUTPUT_DIR=./out python3 main.py
```

## Method

1. Work in log10 space. Drop low inactive ("floor") readings with a
   local-level test, then drop long low stretches that sit >=8x below a
   neighbouring level (inactive periods). A leading low stretch only
   mildly below what follows is the baseline and survives.
2. Smooth the active series with a rolling 80th percentile (robust to
   isolated glitches and to recurring two-level operation); a trailing
   3-point median of the raw values (no look-ahead) is used for onset
   walks, so an onset cannot leak backwards across a sparse gap.
3. Apply the brief's data rules (A: <15 active readings, B: span <14d)
   -> `insufficient_data`.
4. Changepoints are scanned on time-binned levels (100 bins) with
   segment **medians** -- a mean would let one far-future jump fake a
   split anywhere -- keeping only **localised** ones (the level just
   before/after the split must differ by >= half the segment
   difference). Consecutive splits merge into one transition cluster.
5. The latest cluster is processed first; if its onset confirms (>=6
   readings spanning >=10d before, >=7 spanning >=14d after), it is
   the change -- unless an earlier cluster is part of the same gradual
   rise, in which case the earlier onset is the true start. If the
   latest cannot be confirmed, an earlier cluster may still count on
   the readings before the later departure, if its plateau was stable
   there; a short spike is still tried before giving up; otherwise
   `insufficient_data`.
6. Shape: tail back at the old level with a multi-day, multi-reading
   elevation -> `spike_recovery`; post-onset slope still climbing ->
   `sustained_rise`; otherwise `step_stable`. Onset is the walk-back
   to the halfway level, refined to the slope elbow for rises.

## Local verification

Against the 8 public dev examples, judged with the kit's own checker
(`examples/reference/checker/main.ts`): **8/8 pass** (labels and
onset times). Five additional synthetic cases (step / rise / spike /
flat / tail-only departure) all classify correctly, and a 30,000-point
step case finishes in ~0.1 s per case (cap 1.2 s).

## License

MIT — see [LICENSE](LICENSE).
