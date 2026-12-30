# Data Dictionary

Reference for the cleaned tables in `data/cleaned/`. All files are gzip-compressed CSV unless noted.

---

## `imdb_movies.csv.gz`

IMDb movie-title clean core.

| Column | Type | Notes |
|---|---|---|
| `tconst` | string | IMDb title id (`tt…`). |
| `titleType` | string | Always `movie` in this clean core. |
| `primaryTitle` | string | Display title. |
| `originalTitle` | string | Original-language title. |
| `isAdult` | 0/1 | Raw IMDb adult flag. |
| `startYear` | float | Release year. |
| `runtimeMinutes` | float | Runtime in minutes. |
| `genres` | string | Comma-separated IMDb genres. |
| `averageRating` | float | IMDb weighted mean, 1–10. |
| `numVotes` | float | IMDb vote count. |
| `is_non_adult` | bool | `isAdult == 0`. |
| `has_valid_year` | bool | Usable `startYear`. |
| `has_genres` | bool | Non-empty genre list. |
| `valid_runtime_40_240` | bool | Runtime inside 40–240 minutes. |

---

## `ml_film_metrics.csv.gz`

MovieLens per-film metrics plus linked IMDb/TMDb fields. **Core table for RQ02, RQ04, RQ05, RQ08.**

| Column group | Examples | Notes |
|---|---|---|
| Identity | `movieId`, `title`, `genres`, `ml_release_year` | MovieLens catalog fields. |
| Rating bins | `bin_0_5 … bin_5_0` | Half-star histogram, 10 bins. |
| Moments | `mean_rating`, `std_rating`, `median_rating`, `trimmed_mean`, `trimmed_std` | Raw-scale (0.5–5.0) summaries. |
| Extremes | `low_share`, `high_share`, `total_extreme_share` | Shares of 0.5–1.0 / 5.0 / both. |
| Counts | `n_ratings` | Total MovieLens ratings for the film. |
| Timing | `min_timestamp_utc`, `max_timestamp_utc` | First and last rating timestamps. |
| IMDb link | `tconst`, `imdb_averageRating`, `imdb_numVotes`, `imdb_genres`, `imdb_startYear`, `imdb_runtimeMinutes` | Joined IMDb fields. |
| TMDb link | `tmdbId`, `tmdb_release_date`, `tmdb_status` | Joined TMDb fields. |
| Flags | `is_imdb_movie`, `is_imdb_non_adult_movie`, `imdb_valid_runtime_40_240`, `tmdb_eligible_rq06_24mo`, `tmdb_is_modern_1996_2021`, `ml_is_single_genre` | Analysis filters. |

> The primary MovieLens cohort used in the paper is `n_ratings ≥ 100 AND is_imdb_movie` → **11,621 films**.

---

## `ml_movies_joined.csv.gz`

MovieLens catalog joined to IMDb and TMDb (87,585 rows). Useful for lookups and rejoining.

---

## `ml_movie_year_hists.csv.gz`

Per-movie × rating-year histograms (487,840 rows). **Used for RQ04 film-age analysis.**

| Column | Notes |
|---|---|
| `movieId` | MovieLens id. |
| `rating_year` | Calendar year of the rating. |
| `n_votes` | Votes in that year. |
| `bin_0_5 … bin_5_0` | Half-star histogram for that year. |

---

## `rq01_letterboxd_clean.csv.gz`

| Column | Notes |
|---|---|
| `id`, `name`, `date`, `minute` | Letterboxd entry fields. |
| `rating` | 0.5–5.0 stars. |
| `release_year` | Release year. |
| `title_key`, `title_year_key` | Normalised match keys. |
| `lb_key_count`, `lb_key_unique`, `lb_key_duplicate_collision` | Match diagnostics. |
| `genres`, `genres_unified`, `genre_count`, `is_single_genre` | Genre fields. |

> **No vote counts** are available, so Letterboxd is never vote-weighted.

---

## `rq01_rt_clean.csv.gz`

| Column | Notes |
|---|---|
| `rotten_tomatoes_link` | RT id. |
| `movie_title`, `genres`, `genres_unified` | Title and genres. |
| `audience_rating` | 0–100% positive audience share. |
| `audience_count` | Number of audience ratings. |
| `tomatometer_rating`, `tomatometer_count` | Critics score and count. |
| `release_year`, `title_key`, `title_year_key` | Match fields. |
| `audience_count_ge_*` | Audience-count filters. |

---

## `rq01_three_platform_matched.csv.gz`

IMDb + Letterboxd + RT matched films. **Core table for RQ01.**

Key columns: `title_year_key`, `imdb_averageRating`, `lb_rating`, `rt_audience_rating`, `imdb_genres_unified`, `genres_shared_all`, `has_all_three_ratings`, `in_primary_sample`.

> The paper's shared sample is `in_primary_sample == True` with all three ratings present → **9,901 films**.

---

## `rq01_genre_mapping.json`

Transparent cross-site genre harmonisation map (RT composite → unified, IMDb → unified, Letterboxd → unified) plus the unified label set.

---

## `rq03_actor_credits.csv.gz`

Top-5 actor/actress credits per IMDb title.

| Column | Notes |
|---|---|
| `tconst`, `nconst`, `primaryName`, `category`, `ordering` | Credit identity. |
| `startYear` | Current film year. |
| `prior_credits`, `prior_votes`, `prior_weighted_avg_rating` | Aggregates from **strictly earlier** release years. |

> `prior_votes` is a **retrospective current-snapshot** measure and is a rough proxy for fame.

---

## `rq03_actor_features.csv.gz`

Per-movie cast-prominence features (342,766 rows). **Core table for RQ03.**

| Column | Notes |
|---|---|
| `tconst`, `primaryTitle`, `startYear`, `numVotes`, `averageRating` | Movie fields. |
| `count_matched_actors_top3`, `count_matched_actors_top5` | How many top-billed actors matched. |
| `max_prior_votes_top3`, `mean_prior_votes_top3` | Prior-vote prominence (top-3). |
| `max_prior_votes_top5`, `mean_prior_votes_top5` | Prior-vote prominence (top-5). |
| `lead_prior_votes`, `lead_prior_credits` | Lead-actor measures. |
| `is_non_adult`, `isAdult`, `valid_runtime_40_240` | Quality flags. |

> Primary cohort: `is_non_adult AND count_matched_actors_top3 > 0 AND numVotes ≥ 100` → **137,905 films**.

---

## `rq06_monthly_hists.csv.gz`

Per-movie × 30-day-month histograms for months 1–24 after release. **Core table for RQ06.**

| Column | Notes |
|---|---|
| `movieId`, `month` | Movie and month index (1–24). |
| `n_votes` | Votes in that month. |
| `bin_0_5 … bin_5_0` | Half-star histogram for that month. |
| `tmdb_eligible_rq06_24mo`, `tmdb_is_modern_1996_2021` | Eligibility flags. |
| `is_imdb_movie`, `is_imdb_non_adult_movie` | Link flags. |

> Tracked cohort: TMDb-eligible 24-month films, non-adult, with ≥ 5 votes in cumulative Month 1 → **4,030 films**.

---

## `tmdb_release_dates.csv.gz`

| Column | Notes |
|---|---|
| `id`, `imdb_id`, `title`, `status`, `release_date` | TMDb identity and release date. |
| `runtime`, `adult`, `vote_count`, `vote_average` | TMDb fields. |
| `genres`, `original_language` | Genre and language. |
| `eligible_rq06_12mo`, `eligible_rq06_24mo`, `is_modern_1996_2021` | Window flags. |
