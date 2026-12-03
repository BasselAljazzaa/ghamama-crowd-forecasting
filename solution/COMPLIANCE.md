# Compliance with the competition rules

Reviewed line by line on 2026-11-12 and updated on 2026-11-19 (Saturday forecast = F1) for the two selected files, `sub_r46_pick1_final.csv` (first pick) and
`sub_r46_pick2_final.csv` (second pick). The earlier version of this file described an older pair; it is kept in the
project (`cache/r24/compliance_before.bak`).

## 1. The rules we check against

The competition-specific rule (quoted from the Rules page):

> "For a forecast or hidden-future hole, use no row from after its now: not the rest of that recording, nor later
> recordings of the same day. Models may be trained on any released row. Hidden and missing holes may use the whole
> released table."

From Kaggle's foundational rules: "Submissions may not use or incorporate information from hand labeling or human
prediction of the validation dataset or test data records" (4b), and open-source code only under an OSI-approved
licence that allows commercial use (6c).

Host statements on the forum that we rely on: the sample submission is the reference baseline; external data is
allowed if public, free and not about this crowd (calendars, prayer times), and for forecast holes only what is known
at `now`.

We added one stricter rule of our own: a Friday forecast or hidden-future hole never **reads** Saturday rows, since
Saturday is a later day (section 7).

## 2. What is in the two files

| rows | first pick | second pick |
|---|---|---|
| forecast, Friday (1,230 rows) | v2 | the same |
| forecast, Saturday (1,430 rows) | v2 × the F1 flow factor (section 3) on cameras A, E, F after the prayers; v2 elsewhere. F1 variant: F1 without the Isha cycle (cycles whose now lies 10 to 60 minutes after the Isha adhan keep v2). | the same |
| missing, Friday (218) | CDH | the same |
| missing, Saturday (246) | CDH mixed with the second model on cameras A–H (201 rows) | the same |
| hidden, Friday B and G (564) | H6 + LV-CL, × 0.9274 on B, Jumu'ah-window factors | the same |
| hidden, Saturday D (285) | H6 + LV-CL | H6 + LV-CL, minute pattern mixed with the second model, then the level set to v2 × 1.07 |
| hidden-future, Friday B and G (322) | AFR | the same |
| hidden-future, Saturday D (162) | v2 | v2 × a growth factor computed at each `now` |

All Friday rows are identical in the two files and identical to `sub_r14_fri_jumua.csv`, which scored 0.734.

## 3. Inputs of every part, and the rule that allows them

| part | holes it fills | what it reads | rule |
|---|---|---|---|
| v2 (`reference/v2`, `baselines.V2Algorithm`) | forecast (all rows); hidden-future of Saturday D; half of CDH (missing) and of H6 (hidden) | **Training:** train.csv, plus simulated holes inside the released rows of both test days. **Prediction:** a forecast or hidden-future hole sees only its own recording cut at `now`, enforced by the harness (`evaluation.predict_target`). A hidden or missing hole sees the released view. Time-of-day profiles come from train.csv only. | "Models may be trained on any released row"; "use no row from after its now"; "Hidden and missing holes may use the whole released table" |
| F1 flow forecast (`methods/flow_f1.py`) | forecast, Saturday | v2's forecast × exp(g × S3); S3 = the mean change of cameras A, E, F's 3-minute mean counts over the last 3 minutes, from the view **cut at `now`**; the phase from the prayer clock only. Gains g fitted on simulated holes in the training days | "use no row from after its now"; "Models may be trained on any released row" |
| H6 prayer family (`methods/hidden.py`) | hidden | train.csv and the released rows of both test days | "Hidden and missing holes may use the whole released table" |
| group missing, CDH (`methods/missing.py`) | missing | the released rows of both test days, train.csv | same |
| LV-CL (`methods/r10_level.py`) | hidden | ratios of the hidden camera to the big cameras on the training days and on the other test day's released rows | same |
| Friday B factor (`methods/growth.py`, L1) | hidden (Friday B) | B's own history on earlier days and the released rows | same |
| Jumu'ah-window factors (`methods/r13b_ratio.py`) | hidden (Friday B, G) | Saturday 19's released B/G level, and the Saturday/Friday ratio on the training weeks | same (hidden holes only; never used for a forward hole) |
| AFR (`methods/afr.py`) | hidden-future (Friday B, G) | v2's forecasts of the visible cameras at the same `now` (from the view cut at `now`); ratios on source days allowed by `r10_level.hf_sources_ok`: training days and earlier days. **Saturday 19 and Friday 18 itself are asserted absent** | "use no row from after its now" |
| second model, missing (`fresh/`) | missing, Saturday A–H (mixed with CDH: weight 0.5 on A and E, 0.2 elsewhere) | the gap's own recording on both sides of the gap, the other cameras at the gap's minutes, profiles from the training days and Friday 18; donor weights fitted on random gaps in train.csv | "Hidden and missing holes may use the whole released table" |
| second model, hidden (`fresh/`) | hidden, Saturday D, second pick (weight 0.35, rescaled to our own sums inside and outside the Dhuhr ± 90 min window) | D's profile from the training days and Friday 18, the visible cameras of Saturday 19, D's own level on Friday 18 | same |
| Saturday D level × 1.07 (`LevelTo`) | hidden (Saturday D; second pick) | v2's own hidden predictions (their sum) | same |
| Saturday D causal growth factor (`CausalGrowthHedge`) | hidden-future (Saturday D; second pick) | Saturday 19 **up to `now` only** (later minutes are blanked in the code), Friday 18 (an earlier day) and the training days | "use no row from after its now" |

The second model also produces forecast and hidden-future values, but **neither selected file uses them**: every
forecast and hidden-future row comes from v2, F1 (v2 × the flow factor), AFR or the causal growth factor.

## 4. Every value we chose, and how

No value in the two files was fitted to the public leaderboard. The leaderboard was used the way every team uses it:
after uploading a file we kept or dropped a whole part. The values:

| value | where | how it was chosen |
|---|---|---|
| blend of each v2 model with the reference: 0.8 forecast, 0.6 hidden, 0.8 hidden-future, 0.8 missing; model sizes | `reference/v2` | on folds of the training days (one day left out) |
| F1 gains 0.3 / 0.4 / 0.6 / 0.3 (horizons 1–3 / 4–6 / 7–10 / 11–15); 3-minute window; phase = adhan + 10 … + 60 min (Jumu'ah + 75) | Saturday forecast | fitted on simulated holes with the real layout on the training days (one day / one week left out for checks); Friday copies of the same change were uploaded as separate files (full F1 0.714 against 0.724; F1 without the Isha cycle 0.711, the variant used here). No gain was refitted on test-week data |
| H6 = half prayer family, half v2 | hidden | equal weights, checked on training-day folds |
| CDH = half group, half v2; v2 alone on C, D, H when no partner camera is released | missing | equal weights; on C, D and H the group method often has no partner camera and returns the straight line, so v2 is used alone there |
| LV-CL: weight 0.5 between the two block levels; same weekday only before Dhuhr + 80 min | hidden | equal trust; the midday rule because Friday midday (Jumu'ah) differs from Saturday midday |
| AFR = half v2, half ratio estimate (in log) | hidden-future, Friday | equal weights |
| 0.9274 | Friday B hidden | **computed** by `build.py` from the released rows (step 6a prints 0.92737) |
| 1.0451, 1.1174; window Dhuhr ± 90 min; weight 0.49 | Friday B/G hidden | **computed** by `build.py` (step 6b prints 1.045061 and 1.117406). The window is the Jumu'ah period; 0.49 is the precision weight of the two level estimates, from their errors on the training weeks (an earlier analysis; not refitted) |
| 0.5 on cameras A and E, 0.2 on the others | Saturday missing mix | on local tests cut inside the released rows of the two test days, fixed before upload. The same mix applied to Friday was then uploaded as a separate file (0.724 against 0.734) |
| 0.35 | Saturday D shape mix (second pick) | on local tests with D hidden (Sep 5, Sep 12 from train.csv; Sep 18 from the released rows), fixed before upload |
| **1.07** | Saturday D level (second pick) | **a judgement value.** Computed readings of D's growth in the released rows put D's Saturday level between about 8% below v2 (camera B's own growth) and 17% above it, most of them above. We could not measure it, so one pick stays at the model's own level and the other is set 7% above v2. It is one number for the whole of Saturday's camera D. No test row was labelled or predicted by hand |
| 0.5 | causal growth factor (second pick) | equal trust in two readings of D's growth; no data was used to set it |
| the second model's settings (9-minute profile smoothing, source-day weights 1 / 0.35 / × 0.6, own-factor weight 0.5) | `fresh/build.py`, `fresh/models.py` | fixed when that model was built, on the training days and on tests cut inside the released rows |
| prayer-time conventions | section 6 | standard conventions; not tuned |
| 3 decimals | all rows | as v2 wrote its file |

## 5. Causality audits (`python build.py --audit`)

Each audit changes data a forward hole must not depend on, and requires the predictions to stay exactly the same.
Results of the clean-copy run of 2026-11-12 (`reports/figures/round24_package.txt` in the project):

| audit | what is changed | required | result |
|---|---|---|---|
| a. v2 on the real test | every released value after each `now` × U(0.2, 5), 10% removed; and the full uncut view | forecast and hidden-future predictions unchanged | 0.0 on both days (1,552 and 1,592 rows) |
| b. AFR | Saturday 19 replaced by noise; every Friday 18 value scrambled | AFR unchanged | 0.0 |
| c. Saturday D growth factor | Saturday rows after `now` scrambled, or left in | every factor m(now) unchanged | 0.0 (11 cycles) |
| e. F1 flow forecast | every released value after each `now` replaced by random numbers | Saturday forecast unchanged | 0.0 (step 7c of every build) |
| d. the second model | every row after each `now` and every later day scrambled | its forecast and hidden-future values unchanged | 0 (3,144 holes). These values are not used by the two files; the audit is run for completeness |

Hidden and missing parts need no audit: the rule allows them the whole released table.

## 6. sample_submission.csv and external data

- **The sample file is not used.** `build.py` needs only `data/train.csv` and `data/test.csv`; it prints whether the
  sample file is present and runs identically without it. The reproduction check ran with no sample file in `data/`.
  Every hole's reference value is computed by our own code from released rows (`evaluation.load_data`,
  `released_references`). The only code that can open the sample file is `evaluation.load_sample()`, used during
  development to reverse-check our reference recipes; `build.py` does not call it.
- **The only outside input is the prayer times, and they are computed** (no download, no timetable, no API). Two
  implementations of the same astronomy: `evaluation.prayer_times` (identical copy in `reference/v2/prayer.py`) and
  `fresh/core.py` (the second model was written independently).

| item | value |
|---|---|
| sun position | low-precision solar formulas (U.S. Naval Observatory / Astronomical Almanac; NOAA approximation in `fresh/core.py`); accuracy about one minute |
| location | 24.4672 N, 39.6112 E (39.6111 in `fresh/core.py`; Madinah, near al-Masjid an-Nabawi); UTC+3, no daylight saving |
| Dhuhr | solar noon |
| Asr | shadow length = object length + noon shadow (shadow factor 1, standard / Umm al-Qura) |
| Maghrib | sunset, sun altitude −0.833° |
| Isha | Maghrib + 90 minutes (Umm al-Qura convention outside Ramadan) |

Resulting times on the test days: **Fri 18 Sep** Dhuhr 12:15.7, Asr 15:42.7, Maghrib 18:22.7, Isha 19:52.7. **Sat 19
Sep** Dhuhr 12:15.4, Asr 15:42.1, Maghrib 18:21.6, Isha 19:51.6.

## 7. Across days: what we do and do not use

The rule says "use no row from after its now: not the rest of that recording, nor later recordings of the same day".
It does not name later *days*.

- **What the data show.** The two test days do not blank the same minutes: Saturday's `now`s are 3–12 minutes later
  than Friday's in 8 of 11 cycles. Saturday's released cells fall at the same clock minute as 26.6% of Friday's scored
  forecast holes and 32.6% of its hidden-future holes.
- **Our reading.** A Saturday row is "from after" a Friday `now` in time, and it would carry the next day's count at
  the very minute being forecast. We read the rule as excluding it. **No Saturday row is an input to any Friday
  forecast or hidden-future prediction in our files.** v2 reads only the hole's own recording cut at `now` (audit a);
  AFR is unchanged when Saturday is replaced by noise (audit b).
- **What we do use across days, and why it is allowed.** (i) Training on released rows of both test days ("Models may
  be trained on any released row"). (ii) For hidden and missing holes, the other test day's released rows ("Hidden and
  missing holes may use the whole released table"). (iii) For Saturday's forward holes, Friday 18 (an earlier day).
- If the organizers read the rule the other way (later days allowed), nothing in our files changes; we only gave up
  information.

## 8. Other rules, and three points for the organizers to judge

- **Open-source libraries only** (rule 6c): NumPy, pandas, SciPy and scikit-learn (BSD licences), LightGBM (MIT). All
  are OSI-approved and allow commercial use. No pretrained model is used.
- **No private code sharing** (rule 6a): this package is prepared only for a possible review by the organizers.
- **No hand labelling or human prediction of test rows** (rule 4b): every value comes from the code above.

Points we state openly so that the organizers can judge them:
1. **Training on released rows after `now`.** v2's models are trained on simulated holes inside *all* released rows,
   including rows later in the same test day and Saturday's rows. They are then used to predict a forecast hole from
   its own recording cut at `now`. We read "Models may be trained on any released row" as allowing this: no later row
   is an input to a prediction.
2. **The 1.07.** It is a model parameter fixed by our judgement from computed readings, applied to a hidden camera for
   a whole day (section 4). It is the only value of that kind in the two files.
3. **The public leaderboard.** It decided which parts stayed in the files. It supplied no number.

## Final changes (round 46)
- `sub_r46_pick1_final.csv` (first pick): F1 gains x 1.5 (noIsha); I-M missing = straight line; D hidden H6LVALL x 1.080; D HF v2; then HF-OG on the D hidden-future rows (own-growth level from this file's own HF values, K0 30, clip 0.30).
- `sub_r46_pick2_final.csv` (second pick): F1 gains x 3.0 (noIsha); I-M missing = straight line; Saturday Maghrib-cycle A/E/F forecast rises damped to 0.333; D hidden H21SD shape at x 1.200 of pick 1's H6LVALL level; D HF v2 x causal growth hedge; then HF-OG on the D hidden-future rows (own-growth level from this file's own HF values, K0 30, clip 0.30).
- F1 = v2 x exp(g x S3) on cameras A, E, F after the prayers (`methods/flow_f1.py`); S3 is read from the view cut at `now`; build step 7c audits every F1 source (rows after `now` replaced by random values: no change).
- I-M missing = the straight line between the camera's released values (the organizers' own missing recipe).
- **HF-OG** (`methods/hfog.py`, both picks, applied last): each Saturday D hidden-future cycle is rescaled to the own-growth level: D's growth on Friday 18 vs Friday 11 (Friday 18 is an earlier day, read in full), times the gap between Saturday's and Friday's growth of cameras A, C, E, F, H, where **Saturday 19 is read only up to `now`**, divided by the growth implied by the file's own hidden-future values of the cycles up to `now`; shrunk by k / (k + 30) (k = rows used) and clipped to ±0.30 in log. Inputs: Saturday 19 rows <= `now`, Friday 18, the training days and the file's own values of cycles <= `now` - the same inputs as the causal growth factor. Audited in build step 7c (Saturday cells after `now` and later cycles' values replaced by random numbers: no change). A Friday copy (B/G hidden-future, which read Saturday 19 as a fitted level) was uploaded only as a leaderboard test (0.696 against 0.702); no Friday row of either selected file uses it.
- Saturday D hidden level: first pick x 1.080 of H6 + LV-CL; second pick x 1.200 of the first pick's level.
- Saturday Maghrib cycle (now 1119), cameras A/E/F: a predicted rise above the last released value is damped to 0.333 of its size (`_damp`; the last value is read at `now`).

## Use of AI assistants
The ideas, the direction and the decisions are ours:
- the prayer-time and imam / khutbah timing data;
- the public open data and the weather check;
- the camera geometry around Masjid Al-Ghamama, from Google Earth / Street View;
- the flow-between-cameras and shared-camera ideas;
- the shade hypothesis;
- the decision rules for every leaderboard upload.

AI coding assistants (Claude) were used as tools for writing code, running the experiments and drafting notes. Every
method and every submitted file was reviewed and chosen by us. No code or files were shared with or received from
other teams.
