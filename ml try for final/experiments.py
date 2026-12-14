import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
#optimization libraries on Windows with sklearn to make experiments faster
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, load_wine, make_blobs
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from datasets import load_benchmark
from kmeans import (annealed_kmeans, critical_temperature, init_kmeanspp,
                    init_random, lloyd_kmeans, soft_kmeans)

N_SEEDS = 5
HERE = Path(__file__).resolve().parent   # the project folder (where this file and visualize.ipynb live)
OUT = HERE / "results"                   # not Path("results"): that depends on the folder you run python from
MLFLOW_SUFFIX = ""      # "_quick" in quick mode, so the demo runs don't mix with the real ones

# mlflow is imported only inside the functions that log to it. On Windows every worker process of Pool
# re-imports this file, and importing mlflow in each of them costs several seconds for nothing.

# heaviest datasets first: if the slow jobs start last, all other cores sit idle while they finish
SLOW_FIRST = ["a2", "s3", "s4", "s2", "s1", "a1", "unbalance", "blobs_outliers", "wine", "iris"]
def slow_first(names):
    return sorted(names, key=lambda d: SLOW_FIRST.index(d) if d in SLOW_FIRST else len(SLOW_FIRST))


def blobs_with_outliers(seed=7, scale=True):
    """8 clusters plus 5% uniform noise points spread over a wider box.
    scale=False returns the raw coordinates (used in eda.ipynb)."""
    X, y = make_blobs(n_samples=1900, centers=8, cluster_std=0.8, center_box=(-10, 10), random_state=seed)
    rng = np.random.default_rng(seed)
    noise = rng.uniform(-15, 15, size=(100, 2))
    X = np.vstack([X, noise])
    y = np.concatenate([y, np.full(100, -1)])          # -1 = outlier (ignored in ARI)
    if scale:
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


# a3 is left out: one annealing run on it takes about 40 s
DATASETS = ["s1", "s2", "s3", "s4", "a1", "a2", "unbalance", "iris", "wine", "blobs_outliers"]
METHODS = ["Lloyd (random)", "Lloyd (k-means++)", "Soft K-means (fixed T)", "Annealing"]


def ari(y, labels):
    keep = y >= 0
    return adjusted_rand_score(y[keep], labels[keep])






#first experiment: compare the four methods on all datasets, with multiple seeds
def run_one(args):
    name, seed = args
    X, y, k = get_dataset(name)
    T_c = critical_temperature(X)
    rng = np.random.default_rng(seed)
    C_rand = init_random(X, k, rng)
    C_pp = init_kmeanspp(X, k, rng)

    def soft_then_lloyd():  #run soft k-means at a fixed temperature, then finish with Lloyd
        s = soft_kmeans(X, C_rand, T=0.01 * T_c)
        f = lloyd_kmeans(X, s["centers"])
        return {"labels": f["labels"], "distortion": f["distortion"], "n_iter": s["n_iter"] + f["n_iter"]}

    runs = { #the four methods to compare
        "Lloyd (random)": lambda: lloyd_kmeans(X, C_rand),
        "Lloyd (k-means++)": lambda: lloyd_kmeans(X, C_pp),
        "Soft K-means (fixed T)": soft_then_lloyd,
        "Annealing": lambda: annealed_kmeans(X, C_rand, rng=np.random.default_rng(seed)),
    }
    rows = []
    for m, f in runs.items(): #run each method and record the results
        t = time.perf_counter()
        r = f()
        rows.append({"dataset": name, "method": m, "seed": seed, "distortion": r["distortion"],
                     "n_iter": r["n_iter"], "seconds": time.perf_counter() - t, "ari": ari(y, r["labels"])})
    return rows


def experiment_1():
    jobs = [(d, s) for d in slow_first(DATASETS) for s in range(N_SEEDS)] #all combinations of datasets and seeds
    rows = []
    with Pool() as pool:                                  # Pool() = use all CPU cores
        for i, chunk in enumerate(pool.imap_unordered(run_one, jobs), 1):
            rows.extend(chunk)
            print(f"  experiment 1: {i}/{len(jobs)} done ({chunk[0]['dataset']}, seed {chunk[0]['seed']})", flush=True)
    df = pd.DataFrame(rows)
    best = df.groupby("dataset")["distortion"].transform("min") # compute the best distortion for each dataset
    df["rel_to_best"] = df["distortion"] / best
    df["hit_best"] = np.isclose(df["distortion"], best, rtol=1e-4)  # "found the best" = within 0.01%
    df.to_csv(OUT / "exp1_runs.csv", index=False)

    summary = (df.groupby(["dataset", "method"]) #aggregate the results for each dataset and method
                 .agg(mean_rel=("rel_to_best", "mean"), worst_rel=("rel_to_best", "max"),
                      hit_best=("hit_best", "mean"), mean_ari=("ari", "mean"),
                      mean_iter=("n_iter", "mean"), mean_sec=("seconds", "mean"))
                 .reset_index())
    summary.to_csv(OUT / "exp1_summary.csv", index=False)

    # Table 1 for the report: "mean distortion / best (share of runs that found the best)" for each method
    table1 = summary.pivot(index="dataset", columns="method", values="mean_rel").loc[DATASETS, METHODS]
    hits = summary.pivot(index="dataset", columns="method", values="hit_best").loc[DATASETS, METHODS]
    aris = summary.pivot(index="dataset", columns="method", values="mean_ari").loc[DATASETS, METHODS]
    for m in METHODS:
        table1[m] = [f"{r:.2f} ({h * 100:.0f}%)" for r, h in zip(table1[m], hits[m])]
    table1["ARI: k-means++ / Ann."] = [f"{a:.2f} / {b:.2f}" for a, b in zip(aris["Lloyd (k-means++)"], aris["Annealing"])]
    table1.to_csv(OUT / "table1.csv")

    import mlflow
    mlflow.set_experiment("exp1_method_comparison" + MLFLOW_SUFFIX) #log the results to MLflow for tracking and visualization
    for (d, m), g in df.groupby(["dataset", "method"]):
        with mlflow.start_run(run_name=f"{d} | {m}"):# log the parameters and metrics for each dataset-method combination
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








#second experiment: annealing schedule, on a subset of datasets
SCHED_SETS = ["s3", "unbalance"]
ALPHAS = [0.7, 0.9]
T0_FACTORS = [1.25, 0.05]    # start above T_c (init forgotten) vs. below it (init still matters)
SCHED_SEEDS = 3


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
    jobs = [(d, a, t, s) for d in slow_first(SCHED_SETS) for a in ALPHAS for t in T0_FACTORS for s in range(SCHED_SEEDS)]
    results = []
    with Pool() as pool:
        for i, r in enumerate(pool.imap_unordered(run_schedule, jobs), 1):
            results.append(r)
            print(f"  experiment 2: {i}/{len(jobs)} done", flush=True)
    df = pd.DataFrame(results)
    df["rel_to_best"] = df["distortion"] / df["dataset"].map(best_by_dataset)
    df["hit_best"] = np.isclose(df["rel_to_best"], 1.0, rtol=1e-4)  # within 0.01%, same as experiment 1
    df.to_csv(OUT / "exp2_runs.csv", index=False)

    # Table 2 for the report: mean result and time for each schedule setting
    table2 = (df.groupby(["dataset", "T0_over_Tc", "alpha"])
                .agg(distortion_over_best=("rel_to_best", "mean"), seconds_per_run=("seconds", "mean"))
                .round(2)
                .sort_index(ascending=[True, False, True])
                .reset_index())
    table2.to_csv(OUT / "table2.csv", index=False)

    import mlflow
    mlflow.set_experiment("exp2_annealing_schedule" + MLFLOW_SUFFIX)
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
    import sys
    import mlflow
    if "--quick" in sys.argv:
        # short version for a live demo (well under a minute): fewer datasets and seeds,
        # results go to results_quick/ and to separate MLflow experiments, so the real results stay untouched
        DATASETS = ["s1", "unbalance", "iris", "blobs_outliers"]
        N_SEEDS = 2
        SCHED_SETS = ["unbalance"]
        SCHED_SEEDS = 1
        OUT = HERE / "results_quick"
        MLFLOW_SUFFIX = "_quick"
        print("QUICK MODE: 4 datasets x 2 seeds, results in results_quick/")
    OUT.mkdir(exist_ok=True)
    print(f"results will be saved to: {OUT}")
    mlflow.set_tracking_uri(f"sqlite:///{(HERE / 'mlflow.db').as_posix()}")
    t = time.perf_counter()
    df1, s1 = experiment_1()
    print(f"Experiment 1 done in {time.perf_counter() - t:.0f}s")
    pd.set_option("display.width", 200)
    print(s1.round(3).to_string(index=False))

    best = df1.groupby("dataset")["distortion"].min()
    df2 = experiment_2(best)
    print(f"\nExperiment 2 done, total {time.perf_counter() - t:.0f}s") # as we counted using this timer, experiment 1 and 2 both takes nearly 20 minutes
    print(df2.groupby(["dataset", "T0_over_Tc", "alpha"])[["rel_to_best", "hit_best", "ari", "n_iter", "seconds"]]
             .mean().round(3).to_string())



