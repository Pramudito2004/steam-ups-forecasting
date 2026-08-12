"""Compute Expanding Window baselines (MA-Exp, LR-Exp damped) for comparison
with the existing Sliding Window forecasters.

Walk-forward CV: TimeSeriesSplit(n_splits=5, test_size=4).
At each fold, the training set is the entire history up to that point
(expanding), not just the last W weeks (sliding).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LinearRegression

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
    ("Simulation", "Factorio"),
    ("Simulation", "Stardew_Valley"),
    ("Simulation", "Terraria"),
    ("Strategy", "Civ_VI"),
    ("Strategy", "Dota2"),
    ("Strategy", "Warhammer_III"),
]

HORIZON = 4
N_SPLITS = 5
DAMPING = 0.7
DROP = "Factorio"


def ma_expanding_forecast(y_train, horizon):
    """Expanding MA: mean of ALL training data."""
    mean_val = float(y_train.mean())
    return np.full(horizon, mean_val)


def lr_expanding_forecast(y_train, horizon, damping=DAMPING):
    """Expanding LR with damping: fit slope on all training data."""
    n = len(y_train)
    t = np.arange(n).reshape(-1, 1)
    model = LinearRegression().fit(t, y_train)
    slope_raw = float(model.coef_[0])
    slope_damped = slope_raw * damping
    last_val = float(y_train[-1])
    return np.array([last_val + slope_damped * (j + 1) for j in range(horizon)])


def walk_forward_eval(y, forecast_func, **kwargs):
    tscv = TimeSeriesSplit(n_splits=N_SPLITS, test_size=HORIZON)
    maes, rmses, n_trains = [], [], []
    for train_idx, test_idx in tscv.split(y):
        y_train = y[train_idx]
        y_test = y[test_idx]
        yhat = forecast_func(y_train, len(y_test), **kwargs)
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
    path = FORECAST_DIR / genre / f"{game}_forecast.csv"
    df = pd.read_csv(path)
    hist = df[df["source"] == "historical"].sort_values("ds")
    return hist["actual_mps"].dropna().to_numpy()


rows = []
for genre, game in GAMES:
    y = load_mps_series(genre, game)
    if len(y) < (N_SPLITS + 1) * HORIZON:
        continue

    res_ma_exp = walk_forward_eval(y, ma_expanding_forecast)
    res_lr_exp = walk_forward_eval(y, lr_expanding_forecast)

    rows.append({
        "game": game, "genre": genre, "method": "MA_Expanding",
        "window": "all", "horizon": HORIZON, "n_folds": N_SPLITS,
        "n_train_avg": res_ma_exp["n_train_avg"],
        "n_test_total": N_SPLITS * HORIZON,
        "MAE": round(res_ma_exp["MAE"], 4),
        "RMSE": round(res_ma_exp["RMSE"], 4),
    })
    rows.append({
        "game": game, "genre": genre, "method": "LR_Expanding_damped",
        "window": "all", "horizon": HORIZON, "n_folds": N_SPLITS,
        "n_train_avg": res_lr_exp["n_train_avg"],
        "n_test_total": N_SPLITS * HORIZON,
        "MAE": round(res_lr_exp["MAE"], 4),
        "RMSE": round(res_lr_exp["RMSE"], 4),
    })

df_exp = pd.DataFrame(rows)
print("EXPANDING WINDOW RESULTS:")
print(df_exp.to_string(index=False))

# Merge with existing evaluation (Naive + MA-SW + LR-SW already in v3)
existing = pd.read_csv(FORECAST_DIR / "all_games_evaluation_v3.csv")
out = pd.concat([existing, df_exp], ignore_index=True)
out.to_csv(FORECAST_DIR / "all_games_evaluation_v4_full.csv", index=False)
print(f"\nSaved: {FORECAST_DIR / 'all_games_evaluation_v4_full.csv'}")

# Summary comparison (drop Factorio)
ev = out[out["game"] != DROP]
print("\n" + "="*80)
print(f"COMPARISON (15 games, {DROP} dropped)")
print("="*80)

methods = [
    ("Naive", "Naive (random walk)"),
    ("MA_SlidingWindow", "MA Sliding (W=8)"),
    ("LR_SlidingWindow_damped", "LR Sliding damped (W=8, phi=0.7)"),
    ("MA_Expanding", "MA Expanding (all data)"),
    ("LR_Expanding_damped", "LR Expanding damped (all data, phi=0.7)"),
]
summary_rows = []
for code, label in methods:
    sub = ev[ev["method"] == code]
    summary_rows.append({
        "method": label,
        "avg_MAE": round(sub["MAE"].mean(), 4),
        "avg_RMSE": round(sub["RMSE"].mean(), 4),
        "n_games": len(sub),
    })
summary = pd.DataFrame(summary_rows)
print(summary.to_string(index=False))

# Pairwise comparison MA-SW vs MA-Exp
print("\n--- MA Sliding vs MA Expanding (per game) ---")
ma_sw = ev[ev["method"] == "MA_SlidingWindow"][["game", "MAE"]].rename(columns={"MAE": "MAE_Sliding"})
ma_ex = ev[ev["method"] == "MA_Expanding"][["game", "MAE"]].rename(columns={"MAE": "MAE_Expanding"})
cmp_ma = ma_sw.merge(ma_ex, on="game")
cmp_ma["winner"] = np.where(cmp_ma["MAE_Sliding"] < cmp_ma["MAE_Expanding"],
                            "Sliding", "Expanding")
cmp_ma["diff_pct"] = ((cmp_ma["MAE_Expanding"] - cmp_ma["MAE_Sliding"])
                     / cmp_ma["MAE_Expanding"] * 100).round(2)
print(cmp_ma.to_string(index=False))
print(f"\nSliding wins: {(cmp_ma['winner'] == 'Sliding').sum()}/{len(cmp_ma)}")
print(f"Expanding wins: {(cmp_ma['winner'] == 'Expanding').sum()}/{len(cmp_ma)}")
print(f"Sliding improvement vs Expanding: avg {cmp_ma['diff_pct'].mean():.2f}%")
