# Replication Package — Forecasting User Perception of Steam Game Reviews

Replication package for the manuscript:

> **Forecasting User Perception of Steam Game Reviews across Multiple Genres: A BERT Sentiment–Topic Framework with Topic Attribution**

This repository contains the source code, configuration, derived weekly series, per-topic
assignments, evaluation summaries, and the inter-annotator agreement materials needed to
reproduce every quantitative result and figure in the paper. Raw review text and personal
thesis documents are **not** included (Steam's terms and privacy); the pipeline below
regenerates the derived data from public Steam endpoints.

---

## 1. Study at a glance

- **15 games across 5 genres** (Action-Adventure, FPS, RPG, Simulation, Strategy).
- **Review collection window:** March 2025 – March 2026 (twelve months), reviews tagged
  as **English** by the Steam review API. ~1.18M raw reviews collected; a balanced
  working corpus of **150,000 reviews** (10,000 per title) was analysed.
- **Pipeline:** BERT sentiment → weekly **User Perception Score (UPS)** = ordinary mean
  BERT sentiment over **all** reviews per ISO week. BERTopic is used **only** for the
  retrospective per-topic attribution, so the forecast target is independent of topic
  clustering and free of temporal leakage.
- **Forecast (primary method):** Moving-Average Expanding-Window (MA-EW), 4-week horizon,
  5 rolling folds. Baselines: damped Linear Regression and Naïve.
- **Headline result (leakage-free target):** mean MAE (MA-EW) = **0.1276**, vs Naïve 0.1526
  and LR 0.1541 (reductions of 16.38% and 17.19%; MA-EW wins on 13/15 titles; Wilcoxon
  p = 0.018 / 0.012, significant after Holm correction).
- **Validation:** polar agreement 86.76% on the working sample, **86.30% recomputed on the
  minimally filtered corpus** (BERT re-run on all conflict-removed reviews); UPS vs Steam
  positive-vote proportion **Spearman ρ = 0.97**; inter-annotator **Cohen's κ = 0.749**.
- **Reproducibility:** global random seed = **42**.

> **Round-3 revision note.** UPS is now the leakage-free weekly mean over all reviews (the
> BERTopic outlier exclusion was removed from the score). Regenerate the target and forecast
> with `code/forecast/build_leakfree_target_and_forecast.py`; re-run the agreement/sensitivity
> checks with the scripts in `code/validation/`. Derived leakage-free series live in
> `data/weekly_ups/…_weekly_ups_leakfree.csv`, evaluation in
> `data/evaluation/all_games_evaluation_leakfree.csv`, and the BERT re-run on removed reviews
> in `data/validation/conflict_removed_bert.csv`.

### The 15 titles (Steam App IDs)

| Genre | Game | App ID |
|---|---|---|
| Action-Adventure | Cyberpunk 2077 | 1091500 |
| Action-Adventure | Grand Theft Auto V | 271590 |
| Action-Adventure | Red Dead Redemption 2 | 1174180 |
| FPS | Apex Legends | 1172470 |
| FPS | Counter-Strike 2 | 730 |
| FPS | PUBG: Battlegrounds | 578080 |
| RPG | Baldur's Gate 3 | 1086940 |
| RPG | Elden Ring | 1245620 |
| RPG | The Witcher 3 | 292030 |
| Simulation | Euro Truck Simulator 2 | 227300 |
| Simulation | Stardew Valley | 413150 |
| Simulation | Terraria | 105600 |
| Strategy | Civilization VI | 289070 |
| Strategy | Dota 2 | 570 |
| Strategy | Total War: Warhammer III | 1142710 |

---

## 2. Repository structure

```
replication_package/
├── README.md
├── code/
│   ├── pipeline/                     # end-to-end analysis pipeline
│   │   ├── 01_bert_sentiment.py
│   │   ├── 02_bertopic_modeling.py
│   │   ├── 03_mps_integration.py     # builds weekly UPS series
│   │   ├── 05_visualization_report.py
│   │   ├── run_all.py
│   │   ├── requirements.txt
│   │   └── Pipeline_Skripsi_L0122100.ipynb
│   ├── forecast/                     # forecasting + evaluation
│   │   ├── _run_expanding_window_forecast.py
│   │   ├── _compute_expanding_window.py
│   │   ├── _compute_naive_baseline.py
│   │   └── _build_figure_attribution_decomposition.py
│   ├── steam_review_scraper.py       # public Steam review API collector
│   └── inter_annotator_agreement/
│       ├── compute_cohen_kappa.py
│       └── topic_taxonomy_codebook.md
└── data/
    ├── weekly_ups/                   # 15 derived weekly UPS series (per genre/game)
    ├── topic_assignments/            # 15 per-game topic tables (BERTopic topic_info)
    ├── evaluation/
    │   ├── all_games_evaluation.csv          # per-game MAE/RMSE, all methods
    │   ├── all_games_topic_attribution.csv   # topic-level attribution
    │   └── all_games_mps_summary.csv         # per-game UPS summary
    └── annotation/
        ├── annotator1_labels.xlsx
        ├── annotator2_labels.xlsx
        └── annotator2_blank_template.xlsx    # the blind template sent to annotator 2
```

---

## 3. Data collection (Steam review API)

Reviews were pulled from the public endpoint
`https://store.steampowered.com/appreviews/{app_id}` with the parameters used in
`code/steam_review_scraper.py`:

| Parameter | Value |
|---|---|
| `json` | 1 |
| `language` | `english` (relies on Steam's own language tagging) |
| `num_per_page` | 100 (API maximum) |
| `purchase_type` | `all` |
| `filter` | `recent` |
| `cursor` | paginated, starting at `*` |

A 1-second delay is applied between requests. The language filter is the Steam API's
`language=english` tag — no additional language-ID model was applied.

---

## 4. How to reproduce

```bash
# 1. Environment
pip install -r code/pipeline/requirements.txt

# 2. Collect reviews (per title; edit APP_ID inside the script)
python code/steam_review_scraper.py

# 3. Pipeline: sentiment -> topics -> weekly UPS
python code/pipeline/run_all.py

# 4. Forecast + evaluation (MA-EW, LR, Naive)
python code/forecast/_run_expanding_window_forecast.py

# 5. Inter-annotator agreement (Cohen's kappa)
python code/inter_annotator_agreement/compute_cohen_kappa.py \
       data/annotation/annotator1_labels.xlsx \
       data/annotation/annotator2_labels.xlsx
```

All stochastic components use random seed **42**.

---

## 5. Inter-annotator agreement

Two annotators independently labelled all **481 BERTopic topics** across the 15 games.
Annotator 2 worked from the blind template (`annotator2_blank_template.xlsx`) without
seeing annotator 1's labels. Free-text labels were mapped to a shared **13-category
taxonomy** (`topic_taxonomy_codebook.md`) via a deterministic keyword rule set applied
**identically** to both label sets.

- **Cohen's κ = 0.749** (percent agreement 77.6%), over 450/481 topics.
- 31 topics (6.4%) carried labels too idiosyncratic to map to the shared taxonomy and are
  excluded transparently.
- κ = 0.749 is **"substantial agreement"** (Landis & Koch, 0.61–0.80).

Running `compute_cohen_kappa.py` on the two annotation files reproduces this figure.

---

## 6. Notes on evaluation windows

Most UPS series span ~53 weekly observations (the twelve-month collection window). Two
long-lived titles have longer histories retained from earlier Steam activity: **Civilization
VI** and **Euro Truck Simulator 2** contribute more weekly observations than the other 13
titles. Per-game fold counts and `n_train_avg` are reported in
`data/evaluation/all_games_evaluation.csv` so any reader can verify per-title window sizes.

---

## 7. License & citation

The code is released for academic replication. Steam review **text** is not redistributed;
please collect it from Steam under Steam's terms. If you use this package, please cite the
manuscript above.
