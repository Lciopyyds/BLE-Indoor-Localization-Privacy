import argparse
import json
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ----------------------------
# 1) 数据：每个 sample_id -> 一个 beacon RSSI 向量
# ----------------------------
def load_fingerprints(csv_path: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    CSV required columns:
      sample_id, x, y, beacon_id, rssi

    Returns:
      X: (n_samples, n_beacons) RSSI matrix (missing filled with -100)
      Y: (n_samples, 2) positions (x,y)
      beacon_list: list of beacon_id (columns)
    """
    df = pd.read_csv(csv_path)
    required = {"sample_id", "x", "y", "beacon_id", "rssi"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV 缺字段: {missing}. 需要 {required}")

    pivot = df.pivot_table(index="sample_id", columns="beacon_id", values="rssi", aggfunc="mean")
    beacon_list = list(pivot.columns)

    X = pivot.fillna(-100.0).to_numpy(dtype=float)
    xy = df.groupby("sample_id")[["x", "y"]].mean().loc[pivot.index].to_numpy(dtype=float)
    return X, xy, beacon_list


# ----------------------------
# 2) BLE 指纹定位：kNN 回归
# ----------------------------
def knn_predict(train_X: np.ndarray, train_Y: np.ndarray, test_X: np.ndarray, k: int = 3) -> np.ndarray:
    preds = []
    for i in range(test_X.shape[0]):
        diff = train_X - test_X[i]
        dist = np.sqrt(np.sum(diff * diff, axis=1))
        nn_idx = np.argsort(dist)[:k]
        preds.append(np.mean(train_Y[nn_idx], axis=0))
    return np.vstack(preds)


# ----------------------------
# 3) 隐私：Geo-indistinguishability（平面拉普拉斯噪声）
# ----------------------------
def planar_laplace_noise(epsilon: float) -> Tuple[float, float]:
    if epsilon <= 0:
        raise ValueError("epsilon 必须 > 0")
    r = np.random.gamma(shape=2.0, scale=1.0 / epsilon)
    theta = np.random.uniform(0, 2 * np.pi)
    return r * math.cos(theta), r * math.sin(theta)


def privatize_locations(pred_xy: np.ndarray, epsilon: float) -> np.ndarray:
    noisy = []
    for (x, y) in pred_xy:
        nx, ny = planar_laplace_noise(epsilon)
        noisy.append([x + nx, y + ny])
    return np.array(noisy, dtype=float)


# ----------------------------
# 4) 评估：平均定位误差（米）
# ----------------------------
def mean_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.sqrt(np.sum((a - b) ** 2, axis=1))))


@dataclass
class RunResult:
    k: int
    base_error: float
    rows: List[Dict]


def run_experiment(csv_path: str, k: int, eps_list: List[float], test_ratio: float, seed: int) -> RunResult:
    np.random.seed(seed)
    random.seed(seed)

    X, Y, beacons = load_fingerprints(csv_path)
    if X.shape[0] < 6:
        raise ValueError("样本太少了：至少建议 6 个 sample_id 以上，最好 20+。")

    n = X.shape[0]
    idx = np.arange(n)
    np.random.shuffle(idx)

    test_n = max(1, int(n * test_ratio))
    test_idx = idx[:test_n]
    train_idx = idx[test_n:]

    train_X, train_Y = X[train_idx], Y[train_idx]
    test_X, test_Y = X[test_idx], Y[test_idx]

    pred = knn_predict(train_X, train_Y, test_X, k=k)
    base_err = mean_distance(pred, test_Y)

    rows = []
    for eps in eps_list:
        noisy = privatize_locations(pred, eps)
        noisy_err = mean_distance(noisy, test_Y)
        noise_mag = mean_distance(noisy, pred)
        rows.append({
            "epsilon": eps,
            "n_beacons": len(beacons),
            "n_train": int(train_X.shape[0]),
            "n_test": int(test_X.shape[0]),
            "base_error(m)": base_err,
            "noisy_error(m)": noisy_err,
            "avg_noise_magnitude(m)": noise_mag
        })

    return RunResult(k=k, base_error=base_err, rows=rows)


def plot_tradeoff(rows: List[Dict], out_png: str):
    eps = [r["epsilon"] for r in rows]
    noisy_err = [r["noisy_error(m)"] for r in rows]
    noise_mag = [r["avg_noise_magnitude(m)"] for r in rows]

    plt.figure()
    plt.plot(eps, noisy_err, marker="o")
    plt.xlabel("epsilon (privacy budget, larger = less noise)")
    plt.ylabel("mean localization error (m)")
    plt.title("BLE Privacy-Utility Tradeoff (Geo-indistinguishability)")
    plt.xscale("log")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)

    plt.figure()
    plt.plot(eps, noise_mag, marker="o")
    plt.xlabel("epsilon (privacy budget, larger = less noise)")
    plt.ylabel("avg noise magnitude (m)")
    plt.title("Injected Noise Magnitude vs epsilon")
    plt.xscale("log")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_png.replace(".png", "_noise.png"), dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="ble_data.csv path")
    ap.add_argument("--k", type=int, default=3, help="k for kNN")
    ap.add_argument("--test_ratio", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_json", default="results.json")
    ap.add_argument("--out_png", default="tradeoff.png")
    ap.add_argument("--eps", default="0.1,0.2,0.5,1,2,5,10",
                    help="comma-separated epsilons (smaller=more privacy)")
    args = ap.parse_args()

    eps_list = [float(x.strip()) for x in args.eps.split(",") if x.strip()]
    res = run_experiment(args.csv, args.k, eps_list, args.test_ratio, args.seed)

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({
            "k": res.k,
            "base_error(m)": res.base_error,
            "rows": res.rows
        }, f, ensure_ascii=False, indent=2)

    plot_tradeoff(res.rows, args.out_png)
    print(f"[OK] wrote {args.out_json}, {args.out_png} (+ _noise.png)")


if __name__ == "__main__":
    main()
