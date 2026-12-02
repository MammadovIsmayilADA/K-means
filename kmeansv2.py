"""
K-means from scratch (NumPy only).

What's here:
  - squared_distances: distance from every point to every center
  - init_random / init_kmeanspp: two ways to pick starting centers
  - distortion: the usual K-means objective (sum of squared distances)
  - lloyd_kmeans: classic Lloyd's algorithm, our baseline
  - soft_assignments / soft_kmeans: entropy-regularized K-means at a fixed temperature T
  - annealed_kmeans: soft K-means with temperature annealing (Rose, 1998)

Run `python kmeans.py` to check everything: Lloyd vs scikit-learn,
the two temperature limits of soft K-means, and a small demo comparison.
"""

import numpy as np


# ---------- helpers ----------

def squared_distances(X, C):
    """Matrix D of shape (n, k), D[i, j] = ||x_i - c_j||^2.

    Uses ||x||^2 - 2 x.c + ||c||^2 so we don't build a huge (n, k, d) array.
    Tiny negative values from rounding are clipped to 0.
    """
    x_sq = np.sum(X ** 2, axis=1)[:, None]      # (n, 1)
    c_sq = np.sum(C ** 2, axis=1)[None, :]      # (1, k)
    D = x_sq - 2 * X @ C.T + c_sq
    return np.maximum(D, 0.0)


def distortion(X, C, labels=None):
    """Unregularized K-means objective: sum over points of squared distance
    to the assigned center. If labels aren't given, each point uses its
    nearest center (that's what we'll do for the soft methods at the end)."""
    D = squared_distances(X, C)
    if labels is None:
        return D.min(axis=1).sum()
    return D[np.arange(len(X)), labels].sum()


# ---------- initializations ----------

def init_random(X, k, rng):
    """Pick k distinct data points as starting centers."""
    idx = rng.choice(len(X), size=k, replace=False)
    return X[idx].copy()


def init_kmeanspp(X, k, rng):
    """Vanilla k-means++ (Arthur & Vassilvitskii, 2007).

    First center is a random point. Every next center is a point picked with
    probability proportional to its squared distance to the closest center
    chosen so far, so far-away points are more likely to be picked.
    """
    n = len(X)
    centers = [X[rng.integers(n)]]
    closest_sq = squared_distances(X, np.array(centers))[:, 0]

    for _ in range(1, k):
        probs = closest_sq / closest_sq.sum()
        new_center = X[rng.choice(n, p=probs)]
        centers.append(new_center)
        d_new = squared_distances(X, new_center[None, :])[:, 0]
        closest_sq = np.minimum(closest_sq, d_new)

    return np.array(centers)


# ---------- Lloyd's algorithm ----------

def lloyd_kmeans(X, init_centers, max_iter=300):
    """Classic K-means.

    Repeat two steps until the assignments stop changing:
      1. assign every point to its nearest center (hard assignment)
      2. move every center to the mean of its points

    Returns a dict with final centers, labels, distortion, number of
    iterations and the distortion after every iteration (for convergence plots).
    """
    C = np.array(init_centers, dtype=float).copy()
    k = len(C)
    labels = None
    history = []

    for it in range(1, max_iter + 1):
        # step 1: assignment
        D = squared_distances(X, C)
        new_labels = D.argmin(axis=1)

        # stop when nothing moved between clusters
        if labels is not None and np.array_equal(new_labels, labels):
            break
        labels = new_labels

        # step 2: update centers
        for j in range(k):
            members = X[labels == j]
            if len(members) > 0:
                C[j] = members.mean(axis=0)
            # empty cluster: keep the old center (rare, but can happen)

        history.append(distortion(X, C, labels))

    return {
        "centers": C,
        "labels": labels,
        "distortion": distortion(X, C, labels),
        "n_iter": len(history),
        "history": history,
    }


# ---------- soft K-means ----------

def _weights_from_distances(D, T):
    """Soft weights from a distance matrix: w_ij = softmax_j(-D_ij / T).

    Done the stable way (same idea as log-sum-exp): subtract the row maximum
    before exp. Without it, a small T gives exp(-huge) = 0 in every column,
    then 0/0 = NaN. With it, the largest entry in each row is exp(0) = 1.
    """
    logits = -D / T
    logits -= logits.max(axis=1, keepdims=True)
    W = np.exp(logits)
    W /= W.sum(axis=1, keepdims=True)
    return W


def soft_assignments(X, C, T):
    """Weights of shape (n, k): how much each point belongs to each cluster.
    Every row sums to 1. Small T -> close to hard (0/1), large T -> close to uniform."""
    return _weights_from_distances(squared_distances(X, C), T)


def soft_objective(D, W, T):
    """Entropy-regularized objective that soft K-means minimizes:
        F = sum_ij w_ij * d_ij  +  T * sum_ij w_ij * log(w_ij)
    The first part is the weighted distortion, the second is minus T times the entropy.
    0 * log(0) is treated as 0 (clip avoids log(0) warnings)."""
    neg_entropy = np.sum(W * np.log(np.clip(W, 1e-300, None)))
    return np.sum(W * D) + T * neg_entropy


def soft_kmeans(X, init_centers, T, max_iter=300, tol=1e-10):
    """Soft K-means at a fixed temperature T (alternating updates).

    Repeat until the centers stop moving:
      1. weights: w_ij = softmax_j(-||x_i - c_j||^2 / T)
      2. centers: c_j = weighted mean of all points, weights w_ij

    Each step can only lower the objective F, so F never goes up.
    """
    C = np.array(init_centers, dtype=float).copy()
    # stopping threshold scaled to the data, so tol means the same for any dataset
    tol_abs = tol * X.var(axis=0).sum()
    history = []

    for it in range(1, max_iter + 1):
        # step 1: soft assignment
        D = squared_distances(X, C)
        W = _weights_from_distances(D, T)
        history.append(soft_objective(D, W, T))

        # step 2: weighted means; a cluster with (almost) no weight keeps its center
        mass = W.sum(axis=0)                       # total weight of each cluster, (k,)
        C_new = C.copy()
        alive = mass > 1e-12
        C_new[alive] = (W.T @ X)[alive] / mass[alive, None]

        shift = np.max(np.sum((C_new - C) ** 2, axis=1))
        C = C_new
        if shift <= tol_abs:
            break

    W = soft_assignments(X, C, T)
    return {
        "centers": C,
        "weights": W,
        "labels": W.argmax(axis=1),
        "distortion": distortion(X, C),           # hard objective, nearest center
        "n_iter": it,
        "history": history,                       # regularized objective F per iteration
    }


# ---------- annealing ----------

def critical_temperature(X):
    """First critical temperature T_c = 2 * (largest eigenvalue of the data covariance).

    Above T_c the only stable solution is every center sitting at the data mean.
    Below it, the centers start to split apart (Rose, 1998). We use it to pick
    a sensible starting temperature for any dataset.
    """
    cov = np.atleast_2d(np.cov(X, rowvar=False))
    return 2 * np.linalg.eigvalsh(cov).max()


def count_distinct_centers(C, eps):
    """How many centers are actually different (closer than eps counts as one).
    Used to see the clusters split while the temperature goes down."""
    kept = []
    for c in C:
        if all(np.linalg.norm(c - other) > eps for other in kept):
            kept.append(c)
    return len(kept)


def annealed_kmeans(X, init_centers, T0=None, alpha=0.9, rng=None, T_final=None,
                    inner_max_iter=200, tol=1e-8, noise=1e-4, finish_with_lloyd=True):
    """Soft K-means with temperature annealing.

    Start at a high temperature T0, run soft K-means until it settles, then
    multiply T by alpha (< 1) and repeat from the current centers. Stop when
    the weights are practically hard or T drops below T_final.

    Details that matter:
      - default T0 = 1.25 * T_c, so we start above the first critical temperature
        (all centers collapse to the mean, the starting centers are forgotten).
        Pass a smaller T0 if you want the initialization to still matter.
      - before every temperature step we add tiny random noise to the centers.
        If all centers are exactly equal they get equal weights and would
        never split; the noise breaks that symmetry.
      - at the end we optionally run Lloyd from the final centers, so the result
        is a proper hard K-means solution and can be compared fairly.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    T_c = critical_temperature(X)
    T = 1.25 * T_c if T0 is None else T0
    T_final = 1e-6 * T_c if T_final is None else T_final
    scale = np.sqrt(T_c / 2)                        # typical spread of the data
    C = np.array(init_centers, dtype=float).copy()

    path = []                                       # one entry per temperature, for plots
    total_iter = 0

    while True:
        C = C + rng.normal(scale=noise * scale, size=C.shape)
        res = soft_kmeans(X, C, T, max_iter=inner_max_iter, tol=tol)
        C = res["centers"]
        total_iter += res["n_iter"]
        hardness = res["weights"].max(axis=1).mean()   # 1.0 = fully hard

        path.append({
            "T": T,
            "centers": C.copy(),
            "distortion": res["distortion"],
            "n_distinct": count_distinct_centers(C, 1e-3 * scale),
            "hardness": hardness,
            "n_iter": res["n_iter"],
        })

        if hardness >= 1 - 1e-6 or T <= T_final:
            break
        T *= alpha

    if finish_with_lloyd:
        final = lloyd_kmeans(X, C)
        C, labels = final["centers"], final["labels"]
        total_iter += final["n_iter"]
    else:
        labels = squared_distances(X, C).argmin(axis=1)

    return {
        "centers": C,
        "labels": labels,
        "distortion": distortion(X, C, labels),
        "n_iter": total_iter,                       # all soft iterations + final Lloyd
        "n_temperatures": len(path),
        "path": path,
    }


# ---------- sanity check against scikit-learn ----------

if __name__ == "__main__":
    from sklearn.cluster import KMeans
    from sklearn.datasets import make_blobs, load_iris, load_wine
    from sklearn.metrics import adjusted_rand_score
    from sklearn.preprocessing import StandardScaler

    datasets = {
        "blobs (k=5, well separated)": (make_blobs(n_samples=1000, centers=5, cluster_std=1.0, random_state=0)[0], 5),
        "blobs (k=8, overlapping)":    (make_blobs(n_samples=2000, centers=8, cluster_std=2.5, random_state=1)[0], 8),
        "iris (scaled)":               (StandardScaler().fit_transform(load_iris().data), 3),
        "wine (scaled)":               (StandardScaler().fit_transform(load_wine().data), 3),
    }

    all_ok = True
    for name, (X, k) in datasets.items():
        for seed in range(5):
            rng = np.random.default_rng(seed)
            for init_name, init_fn in [("random", init_random), ("k-means++", init_kmeanspp)]:
                C0 = init_fn(X, k, rng)

                ours = lloyd_kmeans(X, C0)
                # same starting centers, one run, tol=0 -> run until labels stop changing
                sk = KMeans(n_clusters=k, init=C0, n_init=1, algorithm="lloyd",
                            tol=0, max_iter=300).fit(X)

                same_labels = adjusted_rand_score(ours["labels"], sk.labels_) == 1.0
                same_obj = np.isclose(ours["distortion"], sk.inertia_, rtol=1e-6)
                same_centers = np.allclose(ours["centers"], sk.cluster_centers_, atol=1e-6)
                ok = same_labels and same_obj and same_centers
                all_ok &= ok
                if not ok:
                    print(f"MISMATCH: {name}, seed {seed}, {init_name}: "
                          f"ours={ours['distortion']:.4f}, sklearn={sk.inertia_:.4f}")
        print(f"{name:30s} checked (5 seeds x 2 inits)")

    print("\nAll runs match scikit-learn" if all_ok else "\nSome runs differ, see above")

    # ----- soft K-means: the two temperature limits + objective never goes up -----
    print("\nSoft K-means checks")
    soft_ok = True
    for name, (X, k) in datasets.items():
        T_c = critical_temperature(X)
        for seed in range(5):
            C0 = init_kmeanspp(X, k, np.random.default_rng(seed))

            # 1) tiny T -> weights are 0/1 -> must give exactly what Lloyd gives
            hard = lloyd_kmeans(X, C0)
            cold = soft_kmeans(X, C0, T=1e-8 * T_c)
            same = (adjusted_rand_score(hard["labels"], cold["labels"]) == 1.0
                    and np.isclose(hard["distortion"], cold["distortion"], rtol=1e-6))

            # 2) T far above T_c -> every center ends up at the data mean
            hot = soft_kmeans(X, C0, T=100 * T_c, max_iter=2000)
            at_mean = np.allclose(hot["centers"], X.mean(axis=0), atol=1e-3 * np.sqrt(T_c))

            # 3) regularized objective must never increase (small rounding slack)
            mid = soft_kmeans(X, C0, T=0.05 * T_c)
            h = np.array(mid["history"])
            monotone = np.all(np.diff(h) <= 1e-9 * abs(h[0]))

            ok = same and at_mean and monotone
            soft_ok &= ok
            if not ok:
                print(f"  FAIL {name}, seed {seed}: low-T=Lloyd {same}, high-T=mean {at_mean}, monotone {monotone}")
        print(f"  {name:30s} checked")
    print("  All soft K-means checks passed" if soft_ok else "  Some soft checks failed, see above")

    # ----- small demo: does annealing find better solutions than Lloyd? -----
    import time
    print("\nDemo: 10 tight clusters, 20 seeds, same starting centers for every method")
    X, _ = make_blobs(n_samples=1500, centers=10, cluster_std=0.8,
                      center_box=(-10, 10), random_state=3)
    k = 10
    results = {"Lloyd (random init)": [], "Lloyd (k-means++)": [], "Annealing": []}
    times = {m: 0.0 for m in results}
    for seed in range(20):
        rng = np.random.default_rng(seed)
        C_rand = init_random(X, k, rng)
        C_pp = init_kmeanspp(X, k, rng)
        runs = [("Lloyd (random init)", lambda: lloyd_kmeans(X, C_rand)),
                ("Lloyd (k-means++)", lambda: lloyd_kmeans(X, C_pp)),
                ("Annealing", lambda: annealed_kmeans(X, C_rand, rng=np.random.default_rng(seed)))]
        for m, run in runs:
            t = time.perf_counter()
            results[m].append(run()["distortion"])
            times[m] += time.perf_counter() - t

    best = min(min(v) for v in results.values())
    print(f"  best distortion found by anyone: {best:.2f}")
    for m, v in results.items():
        v = np.array(v)
        hit = np.mean(np.isclose(v, best, rtol=1e-6)) * 100
        print(f"  {m:22s} mean {v.mean():9.2f}   worst {v.max():9.2f}   "
              f"hit best {hit:5.1f}%   time {times[m]:.2f}s")
