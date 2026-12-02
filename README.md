# Vibration Trend Classification and Onset Estimation

Entry for the make.fun competition
`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`.

`main.py` (Python 3.13, standard library only, deterministic) reads each
`.in` JSON case `{"timestamps": [...], "values": [...]}` from
`MAKEFUN_INPUT_DIR` and writes `{"label": ..., "onset_time": ...}` to the
matching `.out` file in `MAKEFUN_OUTPUT_DIR`.

Approach: split off low inactive "floor" readings (multiplicative-gap
cluster, with guards against mistaking a genuine baseline for floor);
apply the insufficient-data rules A/B; remove isolated glitches; then, in
log space, fit competing piecewise models (flat / step / rise / spike) to
a rolling-median-smoothed, binned series by least squares with prefix
sums, gated by a noise-adaptive effect threshold and a segment-size
significance test. Onset is a threshold crossing refined on the cleaned
series (midpoint of the bracketing readings; a backward walk along the
climb for gradual rises). Rule C converts unconfirmed tail departures
to `insufficient_data`.

Validation: 8/8 on the kit's public examples (official checker),
20/20 on a synthetic suite covering the brief's effects, 197/200 labels
on a 200-case randomized fuzz (onset mean abs error 1.9 days).

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/ZKCLJW/vibration-trend-classifier/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/ZKCLJW/vibration-trend-classifier/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
