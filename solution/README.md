# Madinah Ethical AI Competition: code for our two selected submissions

This folder rebuilds our two selected submission files from the competition data alone:

| file | role | public score |
|---|---|---|
| `sub_r46_pick1_final.csv` | first pick | 0.734 |
| `sub_r46_pick2_final.csv` | second pick: the first pick with Saturday's hidden camera D set higher and its minute pattern averaged with a second model | 0.734 |

Both files have the same Friday rows, so they score the same on the public board. They differ only on Saturday.

In both files Saturday's forecast rows are v2 × the F1 flow forecast factor (`methods/flow_f1.py`: when cameras A, E, F
are rising or falling after a prayer, v2's forecast is moved in the same direction). F1 variant: F1 without the Isha cycle (cycles whose now lies 10 to 60 minutes after the Isha adhan keep v2).

## How to run

1. Install Python 3.14 and the packages in `requirements.txt`. These are the exact versions we used; other LightGBM or
   SciPy versions may change the last digits.

       pip install -r requirements.txt

2. Copy the competition's `train.csv` and `test.csv` into `data/`. Nothing else is needed: `sample_submission.csv` is
   not used.
3. Run one of:

       python build.py            # writes output/sub_r46_pick1_final.csv and output/sub_r46_pick2_final.csv
       python build.py --check    # the same, then compares both with expected/ byte for byte
       python build.py --audit    # the same, plus the causality audits (see COMPLIANCE.md)

**Run time:** 25 to 55 seconds for the build and 1 to 2 minutes with the audits (two runs on an Intel i7-13700K, 32 GB,
Windows 11). On an ordinary laptop, expect two to five minutes. Most of the time goes into fitting v2's LightGBM models.

The run creates `work/` (v2's rounded file), `output/` (the two submissions) and `fresh/pred_fresh.csv` (the second
model's predictions). Deleting them is safe.

## What each part does, in plain words

The test has four kinds of holes. Each is scored against the organizers' simple reference method.

| kind | what is asked |
|---|---|
| forecast | the next 1–15 minutes of a camera, knowing only the past |
| missing | short gaps inside a camera's released stretch |
| hidden | a camera that is never released that day |
| hidden-future | a hidden camera's next 1–15 minutes, knowing only the past |

**The parts, in build order** (`build.py` steps 1–8):

1. **v2** (`reference/v2`, wrapped by `baselines.V2Algorithm`). Our base model: LightGBM models, one per kind, trained on
   holes simulated in the training days and in the released test rows. Their features are the camera's recent values,
   time-of-day profiles aligned on the prayer times, and minutes to each prayer. Each prediction is then blended with
   the reference. v2 provides **all forecast rows** of both files and the hidden-future rows not changed below.
2. **H6, hidden** (`methods/hidden.py`, family `prayer`). The hidden camera is predicted from the visible cameras using
   their ratio at the same prayer-aligned minute on other days. H6 is the average of this and v2.
3. **CDH, missing** (`methods/missing.py`, `group`). A gap is filled from cameras that move together with the gapped
   camera. The value is the average of this and v2, except on cameras C, D and H when no such partner exists: there
   v2 alone.
4. **LV-CL, hidden level** (`methods/r10_level.py`). Inside each released stretch, the hidden camera's level is
   re-estimated from its usual ratio to the big cameras. This keeps H6's minute shape and the day total.
5. **AFR, hidden-future on Friday's cameras B and G** (`methods/afr.py`). The visible cameras' v2 forecasts for the next
   15 minutes, times the hidden camera's usual ratio to them over those 15 minutes on earlier days. Averaged (in log)
   with v2.
6. **Three level factors on Friday's hidden cameras**, recomputed and checked against the constants written in
   `methods/compose_final.py`:
   - **Friday B × 0.9274:** in the test week, camera B did not grow as much as the camera v2 reads it from.
   - **Jumu'ah window (Dhuhr −90 … +90 min) × 1.0451 (B) and × 1.1174 (G):** B and G's level in that window is read
     from Saturday's released level, through the Saturday/Friday ratio of earlier weeks.
7. **The second model and the two mixes** (`fresh/`, run as its own process). An independent, simpler model: each
   camera's profile from earlier days, stretched so that the four prayers line up with the target day. We use it in
   two places only:
   - **Saturday missing rows, cameras A–H (both files):** half ours, half the second model on cameras A and E (two
     views of the same crowd: the second model fills one from the other); 80% ours, 20% the second model elsewhere.
   - **Saturday hidden camera D (second pick only):** 65% ours, 35% the second model, after rescaling the second
     model to our own totals, so only the minute pattern changes.
8. **Composition** (`methods/compose_final.py`). Each kind is taken from its part and rounded to 3 decimals, then the
   factors are applied. The **second pick** then sets Saturday's camera D higher: hidden rows to v2's level × 1.07 (a
   judgement value: D grew in the test week, by an amount we could not measure for Saturday), and hidden-future rows
   × a growth factor computed at each `now` from rows already available then.

## Files

| path | content |
|---|---|
| `build.py` | the single entry point |
| `evaluation.py` | data loading, the organizers' reference recipes (from released rows only), the leakage guard (forecast and hidden-future holes see the view cut at `now`), the scramble audit |
| `baselines.py` | the v2 wrapper (`V2Algorithm`); also older baselines that are not used here |
| `reference/v2/` | v2's own code, unchanged |
| `fresh/` | the second model: `build.py` (entry, with its own causality audit), `core.py`, `models.py`, `lad.py`; byte copies of the project's files |
| `methods/compose_final.py` | the composer: the project's `compose.py` trimmed to these two files (the trimming is listed at its top) |
| `methods/afr.py` | AFR, copied from the project's `r13_afr.py` / `r13b_files.py` |
| `methods/hidden.py`, `missing.py`, `growth.py`, `r10_level.py`, `r13b_ratio.py`, `r8_stats.py` | the project's modules, unchanged. They also contain bench functions that are not called here |
| `expected/` | the two files as uploaded, for `--check` |
| `COMPLIANCE.md` | every input of every part, the rule that allows it, and every value we chose |

## Final changes (round 46)
- `sub_r46_pick1_final.csv` (first pick): F1 gains x 1.5 (noIsha); I-M missing = straight line; D hidden H6LVALL x 1.080; D HF v2; then HF-OG on the D hidden-future rows (own-growth level from this file's own HF values, K0 30, clip 0.30).
- `sub_r46_pick2_final.csv` (second pick): F1 gains x 3.0 (noIsha); I-M missing = straight line; Saturday Maghrib-cycle A/E/F forecast rises damped to 0.333; D hidden H21SD shape at x 1.200 of pick 1's H6LVALL level; D HF v2 x causal growth hedge; then HF-OG on the D hidden-future rows (own-growth level from this file's own HF values, K0 30, clip 0.30).
- F1 = v2 x exp(g x S3) on cameras A, E, F after the prayers (`methods/flow_f1.py`); S3 is read from the view cut at `now`; build step 7c audits every F1 source (rows after `now` replaced by random values: no change).
- I-M missing = the straight line between the camera's released values (the organizers' own missing recipe).
- **HF-OG** (`methods/hfog.py`, both picks, applied last): each Saturday D hidden-future cycle is rescaled to the own-growth level: D's growth on Friday 18 vs Friday 11 (Friday 18 is an earlier day, read in full), times the gap between Saturday's and Friday's growth of cameras A, C, E, F, H, where **Saturday 19 is read only up to `now`**, divided by the growth implied by the file's own hidden-future values of the cycles up to `now`; shrunk by k / (k + 30) (k = rows used) and clipped to ±0.30 in log. Inputs: Saturday 19 rows <= `now`, Friday 18, the training days and the file's own values of cycles <= `now` - the same inputs as the causal growth factor. Audited in build step 7c (Saturday cells after `now` and later cycles' values replaced by random numbers: no change). A Friday copy (B/G hidden-future, which read Saturday 19 as a fitted level) was uploaded only as a leaderboard test (0.696 against 0.702); no Friday row of either selected file uses it.
- Saturday D hidden level: first pick x 1.080 of H6 + LV-CL; second pick x 1.200 of the first pick's level.
- Saturday Maghrib cycle (now 1119), cameras A/E/F: a predicted rise above the last released value is damped to 0.333 of its size (`_damp`; the last value is read at `now`).
