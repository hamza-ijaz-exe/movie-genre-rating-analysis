# 🎬 Statistical Analysis of Genre Preferences and Rating Distributions in Crowdsourced Movie Catalog Data

> Do different movie websites actually agree with each other? How often do people hand out extreme scores? Does a famous cast really lift a rating, and do longer or more popular films score higher? This project answers ten plain questions with **introductory-level statistics only**.

[![Paper](https://img.shields.io/badge/paper-main.pdf-blue)](main.pdf)
[![LaTeX](https://img.shields.io/badge/LaTeX-IEEEtran-008080)](main.tex)
[![Python](https://img.shields.io/badge/python-3.14-3776AB)](https://www.python.org/)
[![Methods](https://img.shields.io/badge/methods-intro%20stats-success)](#-methods-whitelist)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

---

## 📌 TL;DR

We merged five public movie sources — **IMDb**, **Letterboxd**, **Rotten Tomatoes**, **MovieLens 32M**, and **TMDb** — and studied them with nothing beyond an introductory statistics course.

| Question | Short answer |
|---|---|
| RQ01 – Do the sites agree? | **Yes.** Correlations `r = 0.79 – 0.88` on 9,901 shared films. |
| RQ02 – How common are extreme scores? | **15.6%** for a typical film, **19.0%** when all 30.9M votes are pooled. |
| RQ03 – Does a famous cast help? | **Barely.** `r = 0.054`, `R² = 0.003`. |
| RQ04 – Do older films score higher? | **No clear win.** Small, uneven gaps across decades. |
| RQ05 – Do multi-genre films divide viewers? | **Barely.** Rating SD differs by only `0.005`. |
| RQ06 – Do early scores settle fast? | **Yes.** 85.9% of films are within 0.10 stars of their 2-year mean by Month 12. |
| RQ07 – Do IMDb scores fit a bell curve? | **No.** Fatter low tail, thinner high tail than a normal curve. |
| RQ08 – Which genres divide viewers most? | **Children** most, **Film-Noir** least. |
| RQ09 – Do longer films score higher? | **Yes.** Long films beat short films by `+0.892` stars. |
| RQ10 – Do the most-voted films score higher? | **Yes**, in all 23 genres (`+0.721` overall). |

Two caveats hold throughout: **genres overlap** (a film can sit in several), and these are **patterns in the data, not proof of cause and effect**.

---

## 🗂️ Repository Structure

```
movie-genre-rating-analysis/
├── README.md                  ← you are here
├── LICENSE                    ← MIT
├── main.tex                   ← final 6-page IEEEtran paper
├── main.pdf                   ← compiled paper
│
├── data/
│   ├── README.md              ← provenance, schema, and licensing notes
│   └── cleaned/               ← analysis-ready data (12 files, ~128 MB)
│       ├── imdb_movies.csv.gz
│       ├── ml_film_metrics.csv.gz
│       ├── ml_movies_joined.csv.gz
│       ├── ml_movie_year_hists.csv.gz
│       ├── rq01_letterboxd_clean.csv.gz
│       ├── rq01_rt_clean.csv.gz
│       ├── rq01_three_platform_matched.csv.gz
│       ├── rq01_genre_mapping.json
│       ├── rq03_actor_credits.csv.gz
│       ├── rq03_actor_features.csv.gz
│       ├── rq06_monthly_hists.csv.gz
│       └── tmdb_release_dates.csv.gz
│
├── scripts/
│   ├── analysis/
│   │   └── build_simple.py    ← simplified pipeline → results/ + figures/
│   ├── data_preparation/      ← how the cleaned tables were built
│   │   ├── prepare_data.py
│   │   ├── finalize_data_prep.py
│   │   ├── build_paper_assets.py
│   │   ├── metrics.py
│   │   ├── io_utils.py
│   │   ├── plot_style.py
│   │   ├── run_preflight.py
│   │   ├── run_all_phase3.py
│   │   ├── audit_paper_assets.py
│   │   └── write_phase3_results_summary.py
│   └── legacy_rq_pipeline/    ← full per-RQ analysis scripts (RQ01–RQ10)
│       ├── run_rq01.py … run_rq10.py
│
├── results/                   ← final summary numbers (33 CSVs)
├── figures/
│   ├── fig1_simple.pdf        ← genre z-scores + IMDb vs. normal curve
│   └── fig2_simple.pdf        ← votes vs. rating + genre disagreement
└── docs/
    ├── requirements.txt
    └── DATA_DICTIONARY.md
```

---

## 🔬 Methods Whitelist

Every test in the paper comes from an introductory undergraduate course. No black-box methods.

| # | Tool |
|---|------|
| 1 | Descriptive statistics — mean, median, SD, variance, IQR, counts, percentages |
| 2 | Pearson correlation `r` and simple linear regression (slope, intercept, `R²`) |
| 3 | Basic probability — `P(X = x)` and conditional `P(A \| B)` |
| 4 | Gaussian standard problem — `z`-scores and normal tail probabilities |
| 5 | Gaussian inverse problem — 5% / 95% cutoffs at `z = ±1.645` |
| 6 | Chebyshev's inequality vs. the normal rule (68.3 / 95.4 / 99.7%) vs. actual |
| 7 | Standard error — `SE = s / √n` |
| 8 | 95% confidence intervals for a mean and for a difference of means |
| 9 | One-sample *t*-test (two-sided, `α = 0.05`) |
| 10 | Two-sample Welch *t*-test (two-sided, `α = 0.05`) |
| 11 | Chi-square test of independence |

All tests are **two-sided at α = 0.05**. Raw platform scales are always preserved: IMDb `1–10`, Letterboxd `0.5–5.0`, Rotten Tomatoes `0–100%` positive. Letterboxd is **never weighted by votes** because that file has no vote counts.

---

## 📊 Data at a Glance

| Source | Scale | Clean rows | Role |
|---|---|---|---|
| IMDb | 1–10 | 765,161 movies | Ratings, votes, runtime |
| MovieLens 32M | 0.5–5.0 | 84,432 rated films | 32.0M ratings, vote history |
| Letterboxd | 0.5–5.0 | 90,999 rated films | Ratings only (no vote counts) |
| Rotten Tomatoes | 0–100% | 17,712 audience-rated | Audience positive share |
| TMDb v11 | metadata | 1,152,450 released | Release dates, runtime, links |

- **9,901** films are shared by IMDb + Letterboxd + RT audience.
- **11,621** MovieLens films have ≥ 100 ratings (30,941,382 ratings).
- **137,905** IMDb films have a matched top-3 cast (≥ 100 votes).
- **148,173** IMDb films have ≥ 100 votes and valid genre metadata.
- **49,730** IMDb films have ≥ 1,000 votes and a valid runtime.
- **4,030** films are tracked across their first 24 months for RQ06.

Full schema and provenance: [`data/README.md`](data/README.md) and [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md).

> ⚠️ **Raw data is not included.** The original downloads (IMDb `.tsv.gz`, MovieLens 32M, TMDb v11, Letterboxd rated films, Rotten Tomatoes snapshot) total ~3.4 GB and exceed GitHub's file-size limits. This repo ships the **analysis-ready cleaned tables** plus the scripts that build them. See [`data/README.md`](data/README.md) for sources.

---

## 🚀 Reproduce

### 1. Environment

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r docs/requirements.txt
```

Core dependencies: `pandas`, `numpy`, `scipy`, `matplotlib`.

### 2. Re-run the simplified analysis

```bash
python scripts/analysis/build_simple.py
```

This reads `data/cleaned/` and regenerates:
- all summary tables in `results/`
- both vector figures in `figures/`

### 3. Compile the paper

```bash
pdflatex main.tex
pdflatex main.tex
```

The paper is written for **pdfLaTeX** with the standard `IEEEtran` class. Two passes resolve all references.

---

## 📈 Key Numbers

<details>
<summary><b>Click to expand the full result table</b></summary>

| RQ | Test | n | Result |
|---|---|---|---|
| RQ01 | Pearson `r` (IMDb–Letterboxd) | 9,901 | `r = 0.879`, `R² = 0.772` |
| RQ01 | Pearson `r` (IMDb–RT) | 9,901 | `r = 0.841`, `R² = 0.707` |
| RQ01 | Pearson `r` (Letterboxd–RT) | 9,901 | `r = 0.788`, `R² = 0.622` |
| RQ02 | Extreme share — average film | 11,621 | low 6.71%, high 8.86%, total **15.57%** |
| RQ02 | Extreme share — pooled votes | 30,941,382 | low 4.46%, high 14.48%, total **18.95%** |
| RQ02 | One-sample *t* (trimmed − raw) | 11,621 | `+0.0132` stars, 95% CI [0.0099, 0.0164], `t = 7.97` |
| RQ02 | Chi-square, genre × rating type | 84,945,869 rows | `χ² = 394,376`, `df = 36` |
| RQ03 | Pearson `r`, log₁₀ prior votes | 137,905 | `r = 0.054`, `R² = 0.003` |
| RQ03 | Welch *t*, top 10% cast vs. rest | 13,793 vs 124,112 | `+0.110` stars, 95% CI [0.090, 0.130] |
| RQ04 | Welch *t*, before 2000 vs. 2000+ | 5,543 vs 6,078 | `+0.046` stars, 95% CI [0.029, 0.063] |
| RQ04 | Welch *t*, rated at age 20+ vs. year 1 | 7.47M vs 3.68M ratings | `+0.232` stars, 95% CI [0.230, 0.233] |
| RQ05 | Welch *t*, rating SD | 3,443 vs 8,178 | `−0.005`, 95% CI [−0.010, −0.0001], `p = 0.045` |
| RQ05 | Welch *t*, mean rating | 3,443 vs 8,178 | `+0.052` stars, 95% CI [0.033, 0.071] |
| RQ06 | One-sample *t*, Month 12 − Month 1 | 4,030 | `+0.019` stars, 95% CI [0.009, 0.029] |
| RQ06 | Within ±0.10 of 24-month mean at Month 12 | 4,030 | **85.9%** |
| RQ06 | Welch *t*, quiet vs. busy early films | 2,017 vs 2,013 | `+0.120` stars, 95% CI [0.107, 0.133] |
| RQ07 | Normal vs. real at ≤ 4.0 | 148,173 | predicted 6.78% vs. real **9.16%** |
| RQ07 | Normal vs. real at ≥ 8.0 | 148,173 | predicted 5.00% vs. real **2.96%** |
| RQ07 | Chebyshev actual inside 1 / 2 / 3 SD | 148,173 | **68.7% / 95.0% / 99.6%** |
| RQ08 | Mean rating SD — Children | 702 | **1.040** (highest) |
| RQ08 | Mean rating SD — Film-Noir | 117 | **0.866** (lowest) |
| RQ08 | Pearson `r`, mean rating vs. rating SD | 11,621 | `r = −0.531`, `R² = 0.282` |
| RQ09 | Mean rating — short / standard / long | 10,044 / 29,371 / 10,315 | 5.826 / 6.195 / **6.718** |
| RQ09 | Welch *t*, long vs. short | 10,315 vs 10,044 | `+0.892` stars, 95% CI [0.859, 0.926] |
| RQ10 | Welch *t*, top 10% votes vs. rest | 14,819 vs 133,354 | `+0.721` stars, 95% CI [0.704, 0.739] |
| RQ10 | Biggest genre gap (Sci-Fi) | 519 vs 4,667 | `+1.639` stars |
| RQ10 | Raw votes inside 1 / 2 / 3 SD | 148,173 | **97.4% / 98.5% / 99.0%** |

</details>

---

## 📄 Citation

```bibtex
@misc{ijaz2026moviegenre,
  title  = {Statistical Analysis of Genre Preferences and Rating Distributions in Crowdsourced Movie Catalog Data},
  author = {Ijaz, Muhammad Hamza and Ahmad, M. Rafay and Bukhari, Faisal},
  year   = {2026},
  note   = {Department of Data Science, Faculty of Computing and Information Technology, University of the Punjab, Lahore, Pakistan}
}
```

---

## 👥 Authors

| Author | Affiliation | Contact |
|---|---|---|
| **Muhammad Hamza Ijaz** | Department of Data Science, FCIT, University of the Punjab, Lahore, Pakistan | BSDSF25A009@gmail.com |
| **M. Rafay Ahmad** | Department of Data Science, FCIT, University of the Punjab, Lahore, Pakistan | BSDSF25A041@gmail.com |
| **Faisal Bukhari** | Department of Data Science, FCIT, University of the Punjab, Lahore, Pakistan | faisal.bukhari@pucit.edu.pk |

---

## 📜 License

Code released under the [MIT License](LICENSE). The cleaned data is redistributed for research purposes; please respect the original terms of each source (see [`data/README.md`](data/README.md)).
