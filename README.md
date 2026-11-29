# Frost Vibration

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/AryFlows/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/AryFlows/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Vibration trend classification and onset estimation — a make.fun entry.

`main.py` (Python 3.13, standard library only) reads one JSON line per case
from `MAKEFUN_INPUT_DIR/<id>.in` and writes one JSON line to
`MAKEFUN_OUTPUT_DIR/<id>.out` with the same stem. Each input carries
`timestamps` (elapsed days, strictly increasing) and `values` (positive
amplitudes); each output carries `label` and `onset_time`.

## Labels

- `sustained_rise` — the baseline keeps rising through the end of the
  series (linear, accelerating, two-stage, or slowing but still rising).
- `step_stable` — the baseline moves to a persistent higher plateau,
  abruptly, across an inactive period, or along a finite ramp.
- `spike_recovery` — a genuine multi-reading, multi-day elevation that
  peaks and then recovers fully or mostly toward the earlier baseline.
- `no_change` — the baseline is essentially unchanged, including
  negligible drift; temporary effects alone do not count.
- `insufficient_data` — fewer than 15 active readings, an active span
  under 14 days, or a clear upward departure only at the very end with
  2–5 elevated readings inside a 7-day window (rules A, B and C).

## Method

1. **Floor separation.** Inactive periods log near-zero readings. A
   multiplicative gap in the lower part of the value distribution, or a
   cluster of values at or below 15% of the 95th percentile, marks the
   floor; floor readings are excluded from level estimation and from
   the active count and span.
2. **Rules A and B.** Fewer than 15 active readings, or an active span
   under 14 days, means `insufficient_data` whatever the shape.
3. **Glitch removal.** An isolated reading far from its chunk median,
   with both neighbours close to that median, is dropped for level
   estimation (its timestamp still counts for rules A and B).
4. **Spike check.** A run of at least 5 readings spanning at least
   2.5 days, elevated at least 1.4x above the early baseline, followed
   by a recovery of the late level toward the baseline, is a spike;
   its onset is the midpoint between the last pre-spike and the first
   spiked reading.
5. **Change-point search.** Chunk medians (about 8 readings per chunk)
   in log space are fitted by a flat model, a two-constant step model,
   and a continuous two-line rise model using prefix sums. A rise must
   beat the step model clearly and keep climbing past its first post
   chunk (late slope, late level rise, or a concave post); otherwise
   the change is a step. Onsets are refined on the raw readings near
   the coarse change point (best two-mean split for steps, a
   multi-chunk-size two-line ensemble plus an exceedance estimator
   for rises).
6. **Guards.** A departure confined to the last week is not a
   confirmed change (rule C, or `no_change` for a restart transient);
   a return to a level the series already sustained is not a new
   change.

## Running locally

```sh
MAKEFUN_INPUT_DIR=examples/input MAKEFUN_OUTPUT_DIR=/tmp/out python3 main.py
```

Each `<id>.in` produces `<id>.out` in the output directory. The entry
needs no third-party packages and no network access.

## Validation

- 8/8 on the public dev examples (house scorer, score 100).
- 44/44 on a synthetic suite covering every label, rules A/B/C,
  glitch-heavy, gappy, restart-transient, two-stage rise and ramp-step
  cases.
- 128/150 on a randomized Monte Carlo sweep over the same generator
  with varied onsets, levels, noise, cycles, operating levels, floors
  and gaps; the remaining misses are concentrated in deliberately
  ambiguous combinations (weak rises under heavy two-level switching,
  saturating rises that read as finite ramps, tail departures mixed
  with floor readings).
- Worst case ~0.45 s on a 30,000-point series (cap 1.2 s per case).
