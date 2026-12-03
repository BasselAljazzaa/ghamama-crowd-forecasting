# Crowd forecasting at Masjid Al-Ghamama

Our team's solution and full working notes for the Kaggle competition
[Madinah Ethical AI Competition](https://www.kaggle.com/competitions/MDA-Ethical-AI-KAUST-Academy) (KAUST Academy).

📓 **Kaggle notebook (method, charts and results):** [kaggle.com/code/baselaljazza/ghamama-crowd-forecasting-the-prayer-clock-method](https://www.kaggle.com/code/baselaljazza/ghamama-crowd-forecasting-the-prayer-clock-method)

📝 **Solution write-up (Kaggle discussion):** [kaggle.com/competitions/MDA-Ethical-AI-KAUST-Academy/discussion/764555](https://www.kaggle.com/competitions/MDA-Ethical-AI-KAUST-Academy/discussion/764555)

🔗 **LinkedIn:** [linkedin.com/in/basel-aljazza](https://www.linkedin.com/in/basel-aljazza)

🏁 **Results:** best public score **0.696** (about 30% below the organizers' reference) · final private rank **71**, up **57** places.

The task is to fill the gaps in per-minute people counts from 13 CCTV cameras on the plaza around Masjid Al-Ghamama in Madinah, about 500 m from the Prophet's Mosque.

**The competition data is not included.** Download `train.csv` and `test.csv` from the
[competition data page](https://www.kaggle.com/competitions/MDA-Ethical-AI-KAUST-Academy/data).

## What is in this repository

| folder | content |
|---|---|
| `solution/` | The code that rebuilds our two selected submissions, byte for byte, from `train.csv` and `test.csv` alone. Start here. |
| `notebooks/ghamama_kaggle.ipynb` | A notebook that runs the solution on Kaggle (or locally), checks the result and plots the data around the prayers. [Open it on Kaggle](https://www.kaggle.com/code/baselaljazza/ghamama-crowd-forecasting-the-prayer-clock-method). |
| `docs/experiments_tried.xlsx` | Every idea we tried, with its board score and the lesson (Arabic). It also has every upload with its logged note. |
| `docs/SITE_NOTES.md` | Notes on the plaza layout and the camera poles, used to group the cameras. |
| `research/` | The working archive: about 240 experiment scripts, the upload log with every decision rule, and the code of a from-scratch re-analysis. It is kept for reference and is not meant to run as is (see `research/README.md`). |

## The problem in short

- **Data.** 13 cameras (`cam_A` … `cam_M`), one count per minute.
  - **Training:** four days (Fri 4, Sat 5, Fri 11, Sat 12 Sep 2026), cameras A–H only.
  - **Test:** Fri 18 and Sat 19 Sep, 11:00–21:14, released in blocks of about 20–28 minutes with gaps of about 30 minutes.
  - **Hidden cameras:** B and G all day on Friday, D on Saturday.
- **Four kinds of rows to predict:**
  - `forecast`: the first 15 minutes of each gap;
  - `missing`: short gaps inside released blocks;
  - `hidden`: the hidden camera inside released blocks;
  - `hidden-future`: the hidden camera in the first 15 minutes of each gap.
- **Score.** For each kind, Σ|error| / Σ|error of the organizers' reference method|. The day score is the plain mean of the four kinds.
  - **Public board:** Friday only.
  - **Private board:** Saturday only.
- **The main rule.** A forecast or hidden-future row may only use data up to its `now` minute.

## Our approach

1. **Prayer times drive the crowd.** Every model works in time relative to the adhan and salam of each prayer.
   - Aligning the training days to the test days on the prayer clock took the board from 0.900 to 0.776, our biggest single step.
2. **v2.** A LightGBM model per kind, with prayer-relative features, blended with the reference.
3. **Missing.** "Group-corrected interpolation": draw the reference's straight line across the gap, then bend it the way a partner camera bent during the same minutes. The partners are A, E and F, which move almost together.
4. **Hidden.**
   - A block-level fit of each hidden camera's level from the visible cameras, plus a day factor for Friday camera B.
   - On Saturday, camera D's minute pattern is averaged with a second, independent model (`solution/fresh/`).
5. **F1 flow forecast.** After Asr and Maghrib, on the busy cameras A, E and F, the forecast is moved in the direction of the crowd's last-3-minute trend: `v2 × exp(g × S3)`.
   - The board improved as the gain grew: 0.714, then 0.706, then 0.702.
   - Using it in the Isha cycle hurt, so that cycle keeps v2.
6. **HF-OG (from a from-scratch re-analysis).** For each hidden-future cycle, the hidden camera's level is set to its "own growth", computed only from rows up to `now`, with shrinkage.
   - Friday board: 0.702 → **0.696**, our best public score.
   - The same idea for hidden rows (0.701) set Saturday camera D's hidden level.
7. **The two final picks** differ only on Saturday, so they cover two scenarios:
   - **pick 1:** F1 ×1.5, D hidden ×1.08;
   - **pick 2:** F1 ×3, D hidden ×1.20, and the Saturday Maghrib rise of A/E/F damped to a third.

**What did not work** (`docs/experiments_tried.xlsx` has the full list):
- shifting every other forecast up or down by 5% (0.706 and 0.708 against 0.702);
- a camera-network fill for missing rows (0.707);
- a shaped bridge across the gap (0.746);
- a Jumu'ah clock shift (0.728).

**The biggest lesson.** Hold-out tests on the training days predicted the direction of a change on the board only 2 times out of 5, because the test week behaved differently. From round 41 on we judged ideas with a small model calibrated on our own board results, and we kept every board test to a single change with a decision rule written before the upload.

## Results

| file | public (Friday) |
|---|---|
| organizers' starter | 1.012 |
| v1 | 0.900 |
| prayer alignment | 0.776 |
| F1 ×3 | 0.702 |
| F1 ×3 + HF-OG | **0.696** |

The two selected files show 0.734 on the public board by design: their Friday rows are an older, fixed version, so that only the Saturday rows changed at the end.

## How to run

```bash
cd solution
pip install -r requirements.txt        # pandas must be < 3
# put train.csv and test.csv into solution/data/
python build.py --check                # about 1 minute; rebuilds both files and compares them with expected/
python build.py --audit                # the same, plus the causality audits
```

We checked that the build is byte-identical on Windows (Python 3.14) and on Linux (Python 3.13, numpy 2.4.1, pandas 2.3.3, LightGBM 4.7.0). Other LightGBM or SciPy versions may change the last digits.

`solution/README.md` explains every step. `solution/COMPLIANCE.md` explains why each part respects the competition rules, and how AI assistants were used.

## Use of AI tools

The ideas and the decisions are ours. AI coding assistants (Claude) helped write and run much of the experiment code. Details are in `solution/COMPLIANCE.md`.

---

## ملخص بالعربي

هذا حل فريقنا في مسابقة توقع الحشود في ساحة مسجد الغمامة بالمدينة المنورة.

**بيانات المسابقة غير موجودة هنا.** حمّل `train.csv` و `test.csv` من
[صفحة البيانات](https://www.kaggle.com/competitions/MDA-Ethical-AI-KAUST-Academy/data)، وضعهما في `solution/data/`.

**الفكرة الأساسية: الصلاة هي محرك الحشد.**
- ربط كل شيء بأوقات الأذان والسلام كان أكبر قفزة في المسابقة: من 0.900 إلى 0.776.
- تتبع اتجاه الحشد عند كاميرات الحرم بعد العصر والمغرب وصل بنا إلى 0.702.
- تصحيح مستوى الكاميرات المخفية بنموها الذاتي، وهي فكرة جاءت من إعادة تحليل من الصفر، أعطانا أفضل درجة: 0.696.

**محتويات المستودع:**
- مجلد `solution`: الكود النهائي، ويعيد بناء الملفين المختارين بالضبط.
- [شرح الحل في نقاشات المسابقة](https://www.kaggle.com/competitions/MDA-Ethical-AI-KAUST-Academy/discussion/764555).
- الملف `notebooks/ghamama_kaggle.ipynb`: دفتر يشغّل الحل على Kaggle. [افتحه على Kaggle](https://www.kaggle.com/code/baselaljazza/ghamama-crowd-forecasting-the-prayer-clock-method).
- الملف `docs/experiments_tried.xlsx`: كل فكرة جربناها، ونتيجتها، والدرس منها.
- مجلد `research`: أرشيف العمل، فيه سكربتات التجارب وسجل كل الرفعات.
