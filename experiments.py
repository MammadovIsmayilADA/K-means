"""
Full experiments for the report, logged to MLflow.

Experiment 1 (main comparison): every dataset x every method x N seeds.
  Methods: Lloyd (random init), Lloyd (k-means++), soft K-means at a fixed
  temperature + Lloyd finish, annealing. Lloyd (random), soft and annealing
  all get the SAME random starting centers for a given seed.
Experiment 2 (annealing schedule): cooling rate alpha x starting temperature T0.

Run:   python experiments.py            (about 10-15 minutes on 2 cores)
View:  mlflow ui --backend-store-uri sqlite:///mlflow.db   then open http://127.0.0.1:5000
Results are also saved as CSV files in results/.
"""

import time
from multiprocessing import Pool
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, load_wine, make_blobs
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from datasets import load_benchmark
from kmeans import (annealed_kmeans, critical_temperature, init_kmeanspp,
                    init_random, lloyd_kmeans, soft_kmeans)

N_SEEDS = 15
OUT = Path("results"); OUT.mkdir(exist_ok=True)


# ---------- data ----------

def blobs_with_outliers(seed=7):
    """8 clusters plus 5% uniform noise points spread over a wider box."""
    X, y = make_blobs(n_samples=1900, centers=8, cluster_std=0.8, center_box=(-10, 10), random_state=seed)
    rng = np.random.default_rng(seed)
    noise = rng.uniform(-15, 15, size=(100, 2))
    X = np.vstack([X, noise])
    y = np.concatenate([y, np.full(100, -1)])          # -1 = outlier (ignored in ARI)
    X = (X - X.mean(axis=0)) / X.std()
    return X, y, 8


def get_dataset(name):
    if name == "iris":
        d = load_iris(); return StandardScaler().fit_transform(d.data), d.target, 3
    if name == "wine":
        d = load_wine(); return StandardScaler().fit_transform(d.data), d.target, 3
    if name == "blobs_outliers":
        return blobs_with_outliers()
    X, y = load_benchmark(name)
    return X, y, len(np.unique(y))


DATASETS = ["s1", "s2", "s3", "s4", "a1", "a2", "a3", "unbalance", "iris", "wine", "blobs_outliers"]
METHODS = ["Lloyd (random)", "Lloyd (k-means++)", "Soft K-means (fixed T)", "Annealing"]


def ari(y, labels):
    keep = y >= 0
    return adjusted_rand_score(y[keep], labels[keep])


# ---------- experiment 1 ----------

def run_one(args):
    """All four methods on one dataset with one seed."""
    name, seed = args
    X, y, k = get_dataset(name)
    T_c = critical_temperature(X)
    rng = np.random.default_rng(seed)
    C_rand = init_random(X, k, rng)
    C_pp = init_kmeanspp(X, k, rng)

    def soft_then_lloyd():
        s = soft_kmeans(X, C_rand, T=0.01 * T_c)
        f = lloyd_kmeans(X, s["centers"])
        return {"labels": f["labels"], "distortion": f["distortion"], "n_iter": s["n_iter"] + f["n_iter"]}

    runs = {
        "Lloyd (random)": lambda: lloyd_kmeans(X, C_rand),
        "Lloyd (k-means++)": lambda: lloyd_kmeans(X, C_pp),
        "Soft K-means (fixed T)": soft_then_lloyd,
        "Annealing": lambda: annealed_kmeans(X, C_rand, rng=np.random.default_rng(seed)),
    }
    rows = []
    for m, f in runs.items():
        t = time.perf_counter()
        r = f()
        rows.append({"dataset": name, "method": m, "seed": seed, "distortion": r["distortion"],
                     "n_iter": r["n_iter"], "seconds": time.perf_counter() - t, "ari": ari(y, r["labels"])})
    return rows


def experiment_1():
    jobs = [(d, s) for d in DATASETS for s in range(N_SEEDS)]
    with Pool(2) as pool:
        rows = [r for chunk in pool.imap_unordered(run_one, jobs) for r in chunk]
    df = pd.DataFrame(rows)
    best = df.groupby("dataset")["distortion"].transform("min")
    df["rel_to_best"] = df["distortion"] / best
    df["hit_best"] = np.isclose(df["distortion"], best, rtol=1e-6)
    df.to_csv(OUT / "exp1_runs.csv", index=False)

    summary = (df.groupby(["dataset", "method"])
                 .agg(mean_rel=("rel_to_best", "mean"), worst_rel=("rel_to_best", "max"),
                      hit_best=("hit_best", "mean"), mean_ari=("ari", "mean"),
                      mean_iter=("n_iter", "mean"), mean_sec=("seconds", "mean"))
                 .reset_index())
    summary.to_csv(OUT / "exp1_summary.csv", index=False)

    mlflow.set_experiment("exp1_method_comparison")
    for (d, m), g in df.groupby(["dataset", "method"]):
        with mlflow.start_run(run_name=f"{d} | {m}"):
            mlflow.log_params({"dataset": d, "method": m, "n_seeds": N_SEEDS, "n": len(get_dataset(d)[0])})
            mlflow.log_metrics({"mean_distortion": g["distortion"].mean(),
                                "mean_rel_to_best": g["rel_to_best"].mean(),
                                "worst_rel_to_best": g["rel_to_best"].max(),
                                "hit_best_rate": g["hit_best"].mean(),
                                "mean_ari": g["ari"].mean(),
                                "mean_iterations": g["n_iter"].mean(),
                                "mean_seconds": g["seconds"].mean()})
            for _, row in g.iterrows():      # per-seed values as a metric series (step = seed)
                mlflow.log_metric("distortion", row["distortion"], step=int(row["seed"]))
    return df, summary


# ---------- experiment 2 ----------

SCHED_SETS = ["s3", "unbalance"]
ALPHAS = [0.7, 0.8, 0.9, 0.95]
T0_FACTORS = [1.25, 0.05]          # start above T_c (init forgotten) vs. below it (init still matters)
SCHED_SEEDS = 8


def run_schedule(args):
    name, alpha, t0f, seed = args
    X, y, k = get_dataset(name)
    T_c = critical_temperature(X)
    C0 = init_random(X, k, np.random.default_rng(seed))
    t = time.perf_counter()
    r = annealed_kmeans(X, C0, T0=t0f * T_c, alpha=alpha, rng=np.random.default_rng(seed))
    return {"dataset": name, "alpha": alpha, "T0_over_Tc": t0f, "seed": seed, "distortion": r["distortion"],
            "n_iter": r["n_iter"], "n_temperatures": r["n_temperatures"],
            "seconds": time.perf_counter() - t, "ari": ari(y, r["labels"])}


def experiment_2(best_by_dataset):
    jobs = [(d, a, t, s) for d in SCHED_SETS for a in ALPHAS for t in T0_FACTORS for s in range(SCHED_SEEDS)]
    with Pool(2) as pool:
        df = pd.DataFrame(pool.map(run_schedule, jobs))
    df["rel_to_best"] = df["distortion"] / df["dataset"].map(best_by_dataset)
    df["hit_best"] = np.isclose(df["rel_to_best"], 1.0, rtol=1e-6)
    df.to_csv(OUT / "exp2_runs.csv", index=False)

    mlflow.set_experiment("exp2_annealing_schedule")
    for (d, a, t), g in df.groupby(["dataset", "alpha", "T0_over_Tc"]):
        with mlflow.start_run(run_name=f"{d} | alpha={a} | T0={t}Tc"):
            mlflow.log_params({"dataset": d, "alpha": a, "T0_over_Tc": t, "n_seeds": SCHED_SEEDS})
            mlflow.log_metrics({"mean_rel_to_best": g["rel_to_best"].mean(),
                                "hit_best_rate": g["hit_best"].mean(),
                                "mean_ari": g["ari"].mean(),
                                "mean_iterations": g["n_iter"].mean(),
                                "mean_temperatures": g["n_temperatures"].mean(),
                                "mean_seconds": g["seconds"].mean()})
    return df


if __name__ == "__main__":
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    t = time.perf_counter()
    df1, s1 = experiment_1()
    print(f"Experiment 1 done in {time.perf_counter() - t:.0f}s")
    pd.set_option("display.width", 200)
    print(s1.round(3).to_string(index=False))

    best = df1.groupby("dataset")["distortion"].min()
    df2 = experiment_2(best)
    print(f"\nExperiment 2 done, total {time.perf_counter() - t:.0f}s")
    print(df2.groupby(["dataset", "T0_over_Tc", "alpha"])[["rel_to_best", "hit_best", "ari", "n_iter", "seconds"]]
             .mean().round(3).to_string())
