"""Mean entropy of the soft weights as the temperature drops (beta = 1/T rises).

Run from inside final_version:   python entropy_plot.py
Writes figures/11_entropy_vs_beta.png and results/entropy_vs_beta.csv
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from datasets import load_benchmark
from kmeans import critical_temperature, init_random, soft_assignments, soft_kmeans

HERE = Path(__file__).parent
DATASET = "s1"
FACTORS = np.logspace(np.log10(2.0), np.log10(0.003), 45)   # T / T_c, from hot to cold


def mean_entropy(W):
    # H = -sum_k w_k log w_k for each point, then the average over all points
    return -(W * np.log(np.clip(W, 1e-300, None))).sum(axis=1).mean()


def main():
    X, y = load_benchmark(DATASET)
    k = len(np.unique(y[y >= 0]))
    T_c = critical_temperature(X)
    spread = np.sqrt(T_c / 2)                  # sqrt(lambda_max), same scale as in annealed_kmeans
    rng = np.random.default_rng(0)
    C = init_random(X, k, rng)

    rows = []
    for f in FACTORS:
        T = f * T_c
        C = C + rng.normal(scale=1e-4 * spread, size=C.shape)   # tiny noise so merged centers can split
        C = soft_kmeans(X, C, T)["centers"]                     # warm start from the previous temperature
        H = mean_entropy(soft_assignments(X, C, T))
        rows.append((f, 1 / T, H))
        print(f"T = {f:6.3f} T_c   entropy = {H:.3f}")

    rows = np.array(rows)
    (HERE / "results").mkdir(exist_ok=True)
    np.savetxt(HERE / "results" / "entropy_vs_beta.csv", rows, delimiter=",",
               header="T_over_Tc,beta,mean_entropy", comments="")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.semilogx(rows[:, 1], rows[:, 2], "o-", ms=3, color="#4f81bd", label="mean entropy H")
    ax.axhline(np.log(k), ls="--", color="gray", lw=1)
    ax.text(rows[-1, 1], np.log(k), f"ln k = {np.log(k):.2f} ", ha="right", va="bottom", color="gray")
    ax.axvline(1 / T_c, ls=":", color="#c0504d", lw=1.5, label=r"critical point $\beta_c = 1/T_c$")
    ax.set_xlabel(r"$\beta = 1/T$  (cold →)")
    ax.set_ylabel("mean entropy of the weights (nats)")
    ax.set_title(f"{DATASET.upper()}: entropy drops as the temperature falls")

    ax.legend(loc="lower left", fontsize=9)
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / "11_entropy_vs_beta.png", bbox_inches="tight", dpi=150)
    print("saved figures/11_entropy_vs_beta.png")


if __name__ == "__main__":
    main()
