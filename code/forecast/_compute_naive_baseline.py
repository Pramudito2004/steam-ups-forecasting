"""Compute Naive (random walk) baseline for MPS forecasting.

Naive forecast: y_hat_{t+h} = y_t for h = 1..H
Walk-forward CV with TimeSeriesSplit (n_splits=5, test_size=4) matching the
existing MA-SW and LR-SW evaluation. Adds rows to all_games_evaluation_v3.csv.

Naive is Hyndman's canonical baseline — any sensible forecaster should beat it,
or the data is so noisy that no forecaster can.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

ROOT = Path(r"D:/Semester 6/Bismillah Skripsi")
FORECAST_DIR = ROOT / "Forecast Results Sliding Window"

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
    ("Simulation", "Factorio"),  # included for reproducibility; dropped in journal
    ("Simulation", "Stardew_Valley"),
    ("Simulation", "Terraria"),
    ("Strategy", "Civ_VI"),
    ("Strategy", "Dota2"),
    ("Strategy", "Warhammer_III"),
]

HORIZON = 4
N_SPLITS = 5


def naive_forecast(y_train, horizon):
    last = y_train[-1]
    return np.full(horizon, last)


def walk_forward_naive(y):
    tscv = TimeSeriesSplit(n_splits=N_SPLITS, test_size=HORIZON)
    maes, rmses, n_trains = [], [], []
    for train_idx, test_idx in tscv.split(y):
        y_train = y[train_idx]
        y_test = y[test_idx]
        yhat = naive_forecast(y_train, len(y_test))
        err = y_test - yhat
        maes.append(np.mean(np.abs(err)))
        rmses.append(np.sqrt(np.mean(err ** 2)))
        n_trains.append(len(y_train))
    return {
        "MAE": float(np.mean(maes)),
        "RMSE": float(np.mean(rmses)),
        "n_train_avg": int(np.mean(n_trains)),
    }


def load_mps_series(genre, game):
    """Reconstruct historical MPS series from forecast.csv (actual_mps column)."""
    path = FORECAST_DIR / genre / f"{game}_forecast.csv"
    df = pd.read_csv(path)
    hist = df[df["source"] == "historical"].copy()
    hist = hist.sort_values("ds")
    y = hist["actual_mps"].dropna().to_numpy()
    return y


rows = []
for genre, game in GAMES:
    y = load_mps_series(genre, game)
    if len(y) < (N_SPLITS + 1) * HORIZON:
        print(f"SKIP {game}: only {len(y)} obs")
        continue
    res = walk_forward_naive(y)
    rows.append({
        "game": game,
        "genre": genre,
        "method": "Naive",
        "window": "-",
        "horizon": HORIZON,
        "n_folds": N_SPLITS,
        "n_train_avg": res["n_train_avg"],
        "n_test_total": N_SPLITS * HORIZON,
        "MAE": round(res["MAE"], 4),
        "RMSE": round(res["RMSE"], 4),
    })

df_naive = pd.DataFrame(rows)
print(df_naive.to_string(index=False))

# Merge with existing evaluation
existing = pd.read_csv(FORECAST_DIR / "all_games_evaluation.csv")
out = pd.concat([existing, df_naive], ignore_index=True)
out.to_csv(FORECAST_DIR / "all_games_evaluation_v3.csv", index=False)
print(f"\nSaved: {FORECAST_DIR / 'all_games_evaluation_v3.csv'}")

# Compute summary excluding Factorio
ev = out[out["game"] != "Factorio"]
print("\n--- Naive baseline summary (15 games, Factorio dropped) ---")
for m in ["Naive", "MA_SlidingWindow", "LR_SlidingWindow_damped"]:
    sub = ev[ev["method"] == m]
    print(f"{m:30s}  Avg MAE={sub['MAE'].mean():.4f}  Avg RMSE={sub['RMSE'].mean():.4f}  (n={len(sub)})")

# Pairwise comparison MA vs Naive per game
ma = ev[ev["method"] == "MA_SlidingWindow"][["game", "MAE"]].rename(columns={"MAE": "MAE_MA"})
nv = ev[ev["method"] == "Naive"][["game", "MAE"]].rename(columns={"MAE": "MAE_Naive"})
cmp = ma.merge(nv, on="game")
cmp["improvement_MA_vs_Naive_pct"] = ((cmp["MAE_Naive"] - cmp["MAE_MA"]) / cmp["MAE_Naive"] * 100).round(2)
print(f"\nMA wins vs Naive: {(cmp['improvement_MA_vs_Naive_pct'] > 0).sum()}/{len(cmp)}")
print(f"Avg MA improvement vs Naive: {cmp['improvement_MA_vs_Naive_pct'].mean():.2f}%")
print(cmp.to_string(index=False))
