"""Run Expanding Window forecasting pipeline for all 16 games.

Mirroring the Sliding Window pipeline but with expanding-window logic:
- MA-Expanding: forecast = mean of ALL historical data (running mean)
- LR-Expanding-damped: fit slope on ALL data with damping phi=0.7
- Naive: forecast = last observed value (random walk)

Attribution uses:
- long_MA = mean of ALL historical topic MPS (expanding)
- short_MA = mean of last 4 weeks of topic MPS

Outputs (mirrors Sliding Window structure):
  Forecast Results Expanding Window/
    all_games_evaluation.csv
    all_games_topic_attribution.csv
    {genre}/{game}_forecast.csv
    {genre}/{game}_evaluation.csv
    {genre}/{game}_topic_attribution.csv
    {genre}/{game}_topic_forecast.csv
    {genre}/{game}_topic_mps_weekly.csv  (copied from Sliding folder)
"""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LinearRegression

# =====================================================================
# CONFIG
# =====================================================================
ROOT = Path(r"D:/Semester 6/Bismillah Skripsi")
SRC_MPS = ROOT / "MPS Results"
SRC_TOPIC = ROOT / "Forecast Results Sliding Window"  # reuse topic_mps_weekly
OUT_DIR = ROOT / "Forecast Results Expanding Window"

HORIZON = 4         # 4 minggu ke depan
SHORT_WINDOW = 4    # 4 minggu untuk momentum attribution
DAMPING = 0.7       # untuk LR baseline
N_SPLITS = 5
TEST_SIZE = 4
Z_SCORE = 1.28      # 80% PI
EPSILON = 0.02      # threshold UP/DOWN

GAMES = [
    ("Action_Adventure", "Cyberpunk_2077"),
    ("Action_Adventure", "GTA_V"),
    ("Action_Adventure", "RDR2"),
    ("FPS", "apex"),
    ("FPS", "cs2"),
    ("FPS", "pubg"),
    ("RPG", "BG3"),
    ("RPG", "Elden_Ring"),
    ("RPG", "Witcher_3"),
    ("Simulation", "Euro_Truck_Simulator_2"),
    ("Simulation", "Factorio"),
    ("Simulation", "Stardew_Valley"),
    ("Simulation", "Terraria"),
    ("Strategy", "Civ_VI"),
    ("Strategy", "Dota2"),
    ("Strategy", "Warhammer_III"),
]


# =====================================================================
# FORECASTER FUNCTIONS
# =====================================================================
def ma_expanding_forecast(y, horizon, return_extras=False):
    """Expanding MA: pakai SEMUA data (running mean)."""
    y = np.asarray(y, dtype=float)
    mean_val = float(y.mean())
    sigma = float(y.std(ddof=1)) if len(y) > 1 else 0.0
    yhat = np.full(horizon, mean_val)
    yhat_lower = yhat - Z_SCORE * sigma
    yhat_upper = yhat + Z_SCORE * sigma
    if return_extras:
        return yhat, yhat_lower, yhat_upper, mean_val, sigma
    return yhat, yhat_lower, yhat_upper


def lr_expanding_forecast(y, horizon, damping=DAMPING, return_extras=False):
    """Expanding LR damped: fit slope ke SEMUA data."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    t = np.arange(n).reshape(-1, 1)
    model = LinearRegression().fit(t, y)
    slope_raw = float(model.coef_[0])
    slope_damped = slope_raw * damping
    last_val = float(y[-1])
    yhat = np.array([last_val + slope_damped * (j + 1) for j in range(horizon)])
    # PI dari residual std
    y_pred_in = model.predict(t)
    residuals = y - y_pred_in
    sigma = float(residuals.std(ddof=1)) if n > 1 else 0.0
    yhat_lower = yhat - Z_SCORE * sigma
    yhat_upper = yhat + Z_SCORE * sigma
    if return_extras:
        return yhat, yhat_lower, yhat_upper, slope_damped, sigma
    return yhat, yhat_lower, yhat_upper


def naive_forecast(y, horizon, return_extras=False):
    """Naive random walk: forecast = nilai terakhir."""
    y = np.asarray(y, dtype=float)
    last = float(y[-1])
    yhat = np.full(horizon, last)
    sigma = float(y.std(ddof=1)) if len(y) > 1 else 0.0
    yhat_lower = yhat - Z_SCORE * sigma
    yhat_upper = yhat + Z_SCORE * sigma
    if return_extras:
        return yhat, yhat_lower, yhat_upper, last, sigma
    return yhat, yhat_lower, yhat_upper


# =====================================================================
# WALK-FORWARD CV
# =====================================================================
def walk_forward_eval(y, method="ma_expanding"):
    """Evaluasi MAE/RMSE via TimeSeriesSplit."""
    tscv = TimeSeriesSplit(n_splits=N_SPLITS, test_size=TEST_SIZE)
    maes, rmses, n_trains = [], [], []
    for train_idx, test_idx in tscv.split(y):
        y_train = y[train_idx]
        y_test = y[test_idx]
        if method == "ma_expanding":
            yhat, _, _ = ma_expanding_forecast(y_train, len(y_test))
        elif method == "lr_expanding":
            yhat, _, _ = lr_expanding_forecast(y_train, len(y_test))
        elif method == "naive":
            yhat, _, _ = naive_forecast(y_train, len(y_test))
        else:
            raise ValueError(method)
        err = y_test - yhat
        maes.append(np.mean(np.abs(err)))
        rmses.append(np.sqrt(np.mean(err ** 2)))
        n_trains.append(len(y_train))
    return {
        "MAE": round(float(np.mean(maes)), 4),
        "RMSE": round(float(np.mean(rmses)), 4),
        "n_train_avg": int(np.mean(n_trains)),
    }


# =====================================================================
# HISTORICAL IN-SAMPLE PREDICTION (untuk plot/CSV)
# =====================================================================
def compute_historical_predictions_ma(y):
    """Generate one-step-ahead expanding MA prediction untuk tiap point.
    Mulai dari minimal 2 observasi.
    """
    n = len(y)
    yhat = np.full(n, np.nan)
    for i in range(2, n):
        yhat[i] = float(np.mean(y[:i]))
    return yhat


# =====================================================================
# ATTRIBUTION HELPERS
# =====================================================================
def categorize_mps(mps):
    if mps >= 4.0:
        return "Positive"
    if mps >= 3.0:
        return "Neutral"
    return "Negative"


def direction_label(delta, eps=EPSILON):
    if delta > eps:
        return "UP Naik"
    if delta < -eps:
        return "DOWN Turun"
    return "STABLE Stabil"


# =====================================================================
# MAIN PIPELINE
# =====================================================================
def process_game(genre, game):
    """Run full pipeline untuk satu game."""
    print(f"\n>>> {game} ({genre})")

    # Buat folder output
    out_genre_dir = OUT_DIR / genre
    out_genre_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. Load aggregate MPS weekly ----
    mps_path = SRC_MPS / genre / f"{game}_mps_weekly.csv"
    if not mps_path.exists():
        print(f"   [SKIP] MPS file tidak ada: {mps_path}")
        return None

    mps_df = pd.read_csv(mps_path)
    mps_df.columns = [c.replace("﻿", "").strip() for c in mps_df.columns]
    mps_df["week"] = pd.to_datetime(mps_df["week"])
    mps_df = mps_df.sort_values("week").reset_index(drop=True)
    y_full = mps_df["mps"].to_numpy(dtype=float)
    weeks = mps_df["week"]

    n = len(y_full)
    print(f"   {n} weekly observations")

    # ---- 2. Forecast 4 minggu ke depan pakai SEMUA data ----
    yhat_ma, ma_low, ma_up, ma_mean, ma_sigma = ma_expanding_forecast(
        y_full, HORIZON, return_extras=True)

    # Generate dates untuk forecast
    last_week = weeks.iloc[-1]
    forecast_dates = pd.date_range(
        start=last_week + pd.Timedelta(weeks=1), periods=HORIZON, freq="7D")

    # ---- 3. Build full forecast.csv ----
    hist_yhat = compute_historical_predictions_ma(y_full)
    rows = []
    for i, (w, actual, yhat) in enumerate(zip(weeks, y_full, hist_yhat)):
        rows.append({
            "ds": w.strftime("%Y-%m-%d"),
            "yhat": yhat if not np.isnan(yhat) else "",
            "yhat_lower": "",
            "yhat_upper": "",
            "actual_mps": actual,
            "mps_category": categorize_mps(actual),
            "source": "historical",
            "method": "MA_ExpandingWindow",
            "game": game,
            "genre": genre,
        })
    for d, yh, yl, yu in zip(forecast_dates, yhat_ma, ma_low, ma_up):
        rows.append({
            "ds": d.strftime("%Y-%m-%d"),
            "yhat": yh,
            "yhat_lower": yl,
            "yhat_upper": yu,
            "actual_mps": "",
            "mps_category": categorize_mps(yh),
            "source": "forecast",
            "method": "MA_ExpandingWindow",
            "game": game,
            "genre": genre,
        })
    pd.DataFrame(rows).to_csv(
        out_genre_dir / f"{game}_forecast.csv", index=False)

    # ---- 4. Walk-forward evaluation ----
    eval_ma = walk_forward_eval(y_full, method="ma_expanding")
    eval_lr = walk_forward_eval(y_full, method="lr_expanding")
    eval_naive = walk_forward_eval(y_full, method="naive")

    eval_rows = [
        {
            "game": game, "genre": genre, "method": "MA_ExpandingWindow",
            "window": "all", "horizon": HORIZON, "n_folds": N_SPLITS,
            "n_train_avg": eval_ma["n_train_avg"],
            "n_test_total": N_SPLITS * TEST_SIZE,
            "MAE": eval_ma["MAE"], "RMSE": eval_ma["RMSE"],
            "is_primary": True,
            "improvement_vs_LR_pct": round(
                (eval_lr["MAE"] - eval_ma["MAE"]) / eval_lr["MAE"] * 100, 2),
        },
        {
            "game": game, "genre": genre, "method": "LR_ExpandingWindow_damped",
            "window": "all", "horizon": HORIZON, "n_folds": N_SPLITS,
            "n_train_avg": eval_lr["n_train_avg"],
            "n_test_total": N_SPLITS * TEST_SIZE,
            "MAE": eval_lr["MAE"], "RMSE": eval_lr["RMSE"],
            "is_primary": False, "improvement_vs_LR_pct": 0.0,
        },
        {
            "game": game, "genre": genre, "method": "Naive",
            "window": "-", "horizon": HORIZON, "n_folds": N_SPLITS,
            "n_train_avg": eval_naive["n_train_avg"],
            "n_test_total": N_SPLITS * TEST_SIZE,
            "MAE": eval_naive["MAE"], "RMSE": eval_naive["RMSE"],
            "is_primary": False, "improvement_vs_LR_pct": 0.0,
        },
    ]
    pd.DataFrame(eval_rows).to_csv(
        out_genre_dir / f"{game}_evaluation.csv", index=False)

    print(f"   MA-Exp MAE={eval_ma['MAE']}  vs  LR-Exp MAE={eval_lr['MAE']}  "
          f"vs  Naive MAE={eval_naive['MAE']}")

    # ---- 5. Topic-level forecast + attribution ----
    topic_weekly_path = SRC_TOPIC / genre / f"{game}_topic_mps_weekly.csv"
    if not topic_weekly_path.exists():
        print(f"   [WARN] Topic weekly tidak ada: {topic_weekly_path}")
        return eval_rows

    # Copy topic_mps_weekly ke folder Expanding biar self-contained
    shutil.copy2(topic_weekly_path,
                 out_genre_dir / f"{game}_topic_mps_weekly.csv")

    topic_df = pd.read_csv(topic_weekly_path)
    topic_df["week"] = pd.to_datetime(topic_df["week"])

    # Borrow keywords from existing Sliding attribution kalau ada
    sliding_attr_path = SRC_TOPIC / genre / f"{game}_topic_attribution.csv"
    keywords_map = {}
    name_map = {}
    if sliding_attr_path.exists():
        old_attr = pd.read_csv(sliding_attr_path)
        for _, row in old_attr.iterrows():
            keywords_map[row["topic_id"]] = row.get("keywords", "")
            name_map[row["topic_id"]] = row.get("topic_name", f"Topic_{row['topic_id']}")

    # Per-topic forecast & attribution
    topic_forecast_rows = []
    attr_rows = []
    total_recent_reviews = 0
    topic_recent_counts = {}

    # Hitung total recent reviews (untuk weight)
    for tid in topic_df["topic_id"].unique():
        sub = topic_df[topic_df["topic_id"] == tid].sort_values("week")
        recent = sub.tail(SHORT_WINDOW)
        topic_recent_counts[tid] = int(recent["n_reviews"].sum())
        total_recent_reviews += topic_recent_counts[tid]

    for tid in sorted(topic_df["topic_id"].unique()):
        sub = topic_df[topic_df["topic_id"] == tid].sort_values("week").reset_index(drop=True)
        if len(sub) < 2:
            continue
        y_topic = sub["mean_star"].to_numpy(dtype=float)

        # Long MA = mean SEMUA data (expanding)
        long_ma = float(y_topic.mean())
        # Short MA = mean 4 minggu terakhir
        short_ma = float(y_topic[-SHORT_WINDOW:].mean()) if len(y_topic) >= SHORT_WINDOW \
                   else float(y_topic.mean())

        # Forecast topik pakai expanding MA
        yhat_t, lo_t, hi_t = ma_expanding_forecast(y_topic, HORIZON)
        sigma_t = float(y_topic.std(ddof=1)) if len(y_topic) > 1 else 0.0

        # Topic forecast CSV rows
        for w, actual in zip(sub["week"], y_topic):
            topic_forecast_rows.append({
                "ds": w.strftime("%Y-%m-%d"),
                "yhat": "", "yhat_lower": "", "yhat_upper": "",
                "topic_id": tid, "source": "historical",
                "method": "MA_ExpandingWindow",
                "game": game, "genre": genre,
            })
        for d, yh, yl, yu in zip(forecast_dates, yhat_t, lo_t, hi_t):
            topic_forecast_rows.append({
                "ds": d.strftime("%Y-%m-%d"),
                "yhat": yh, "yhat_lower": yl, "yhat_upper": yu,
                "topic_id": tid, "source": "forecast",
                "method": "MA_ExpandingWindow",
                "game": game, "genre": genre,
            })

        # Attribution
        weight_recent = (topic_recent_counts[tid] / total_recent_reviews
                        if total_recent_reviews > 0 else 0.0)
        delta_mps = short_ma - long_ma
        contrib_long = weight_recent * long_ma
        contrib_short = weight_recent * short_ma
        delta_contribution = weight_recent * delta_mps

        attr_rows.append({
            "game": game, "genre": genre, "topic_id": tid,
            "topic_name": name_map.get(tid, f"Topic_{tid}"),
            "keywords": keywords_map.get(tid, ""),
            "n_reviews_total": int(sub["n_reviews"].sum()),
            "n_recent": topic_recent_counts[tid],
            "weight_recent": round(weight_recent, 4),
            "mps_long_MA": round(long_ma, 4),
            "mps_short_MA": round(short_ma, 4),
            "mps_forecast": round(float(yhat_t[0]), 4),
            "mps_lower": round(float(lo_t[0]), 4),
            "mps_upper": round(float(hi_t[0]), 4),
            "delta_mps": round(delta_mps, 4),
            "contrib_long": round(contrib_long, 4),
            "contrib_short": round(contrib_short, 4),
            "delta_contribution": round(delta_contribution, 4),
            "direction": direction_label(delta_mps),
        })

    # Sort attribution by abs(delta_contribution) descending
    attr_df = pd.DataFrame(attr_rows)
    attr_df["abs_dc"] = attr_df["delta_contribution"].abs()
    attr_df = attr_df.sort_values("abs_dc", ascending=False).drop(columns=["abs_dc"])
    attr_df.to_csv(out_genre_dir / f"{game}_topic_attribution.csv", index=False)

    pd.DataFrame(topic_forecast_rows).to_csv(
        out_genre_dir / f"{game}_topic_forecast.csv", index=False)

    n_up = (attr_df["direction"] == "UP Naik").sum()
    n_down = (attr_df["direction"] == "DOWN Turun").sum()
    n_stable = (attr_df["direction"] == "STABLE Stabil").sum()
    print(f"   Topics: {len(attr_df)}  |  UP={n_up}  DOWN={n_down}  STABLE={n_stable}")

    return eval_rows, attr_df


# =====================================================================
# RUN
# =====================================================================
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_eval = []
    all_attr = []

    for genre, game in GAMES:
        result = process_game(genre, game)
        if result is None:
            continue
        eval_rows, attr_df = result
        all_eval.extend(eval_rows)
        all_attr.append(attr_df)

    pd.DataFrame(all_eval).to_csv(
        OUT_DIR / "all_games_evaluation.csv", index=False)
    pd.concat(all_attr, ignore_index=True).to_csv(
        OUT_DIR / "all_games_topic_attribution.csv", index=False)

    # Print final summary
    print("\n" + "="*80)
    print("EXPANDING WINDOW PIPELINE - SUMMARY")
    print("="*80)
    ev = pd.DataFrame(all_eval)
    ev_drop = ev[ev["game"] != "Factorio"]
    print("\nAvg MAE per method (15 game, Factorio dropped):")
    for m in ["MA_ExpandingWindow", "LR_ExpandingWindow_damped", "Naive"]:
        sub = ev_drop[ev_drop["method"] == m]
        print(f"  {m:30s}  MAE={sub['MAE'].mean():.4f}  RMSE={sub['RMSE'].mean():.4f}")

    ma = ev_drop[ev_drop["method"] == "MA_ExpandingWindow"]
    print(f"\nMA-Expanding wins vs LR-Expanding: "
          f"{(ma['improvement_vs_LR_pct'] > 0).sum()}/15")
    print(f"Avg improvement: {ma['improvement_vs_LR_pct'].mean():.2f}%")

    print(f"\nOutput folder: {OUT_DIR}")


if __name__ == "__main__":
    main()
