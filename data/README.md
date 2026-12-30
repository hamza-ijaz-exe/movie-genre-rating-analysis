# Data — Provenance, Schema, and Licensing

This folder contains the **analysis-ready cleaned tables** used by the paper, plus notes on where they came from.

```
data/
├── README.md      ← this file
└── cleaned/       ← 12 cleaned files, ~128 MB total
```

> **Raw data is not included.** The original downloads total ~3.4 GB and exceed GitHub's file-size limits (several single files are larger than the 100 MB hard limit). The `scripts/data_preparation/` folder is the pipeline that turns those raw downloads into the cleaned tables shipped here.

---

## Sources

| Source | Original file(s) | Terms |
|---|---|---|
| **IMDb** | `title.basics.tsv.gz`, `title.ratings.tsv.gz`, `title.principals.tsv.gz`, `name.basics.tsv.gz` | IMDb non-commercial datasets |
| **MovieLens 32M** | `ml-32m.zip` (GroupLens) | GroupLens research license |
| **Letterboxd** | rated films export | user-provided export |
| **Rotten Tomatoes** | `rotten_tomatoes_movies.csv` | Rotten Tomatoes terms |
| **TMDb v11** | `TMDB_movie_dataset_v11.csv` | TMDb attribution required |

Please check each provider's current terms before redistributing further.

---

## Cleaned Files

| File | Rows | Size | Description |
|---|---|---|---|
| `imdb_movies.csv.gz` | 765,161 | 19.3 MB | IMDb movie titles with rating, votes, runtime, genres, and quality flags. |
| `ml_film_metrics.csv.gz` | 84,432 | 9.5 MB | MovieLens per-film metrics: vote counts, 10 rating bins, mean, SD, trimmed mean, plus linked IMDb/TMDb fields. |
| `ml_movies_joined.csv.gz` | 87,585 | 4.0 MB | MovieLens catalog joined to IMDb and TMDb (`tconst`, eligibility flags). |
| `ml_movie_year_hists.csv.gz` | 487,840 | 3.7 MB | Per-movie × rating-year histograms (n_votes + 10 bins). |
| `rq01_letterboxd_clean.csv.gz` | 90,999 | 3.2 MB | Cleaned Letterboxd ratings with normalised title keys. |
| `rq01_rt_clean.csv.gz` | 17,712 | 7.7 MB | Cleaned Rotten Tomatoes audience ratings. |
| `rq01_three_platform_matched.csv.gz` | 10,017 | 0.9 MB | IMDb + Letterboxd + RT matched films (the 9,901-row shared sample is flagged `in_primary_sample`). |
| `rq01_genre_mapping.json` | — | 5 KB | Transparent cross-site genre harmonisation map. |
| `rq03_actor_credits.csv.gz` | 1,411,289 | 30.0 MB | Top-billed actor/actress credits with prior-credit and prior-vote aggregates. |
| `rq03_actor_features.csv.gz` | 342,766 | 15.7 MB | Per-movie actor-prominence features (top-3 / top-5 prior votes and credits). |
| `rq06_monthly_hists.csv.gz` | 167,955 | 1.3 MB | Per-movie × 30-day month histograms for months 1–24 after release. |
| `tmdb_release_dates.csv.gz` | 1,152,450 | 32.8 MB | TMDb release dates, runtime, and eligibility flags. |

---

## Reader Safety Notes

- **Scale is never overwritten.** IMDb stays on `1–10`, Letterboxd on `0.5–5.0`, RT audience on `0–100%`. Extra `*_norm01` helpers are additive only.
- **Letterboxd has no vote counts** in this export, so Letterboxd is never weighted by votes.
- **Genres overlap.** One film can carry several genres, so expanded genre tables count a film once per genre. This is why e.g. the RQ02 genre table has 84,945,869 rows for 30,941,382 ratings.
- **Actor prior votes are a retrospective snapshot.** `prior_votes` is built from a current snapshot restricted to earlier release years; it is a rough proxy for fame, not a contemporaneous measure.

---

## Rebuilding the Cleaned Tables

```bash
# from the repository root
python scripts/data_preparation/run_preflight.py
python scripts/data_preparation/prepare_data.py
python scripts/data_preparation/finalize_data_prep.py
```

Exact input paths are read from the original workspace; adjust the path map in the scripts before rerunning on a new machine.
