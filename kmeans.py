import numpy as np

def squared_distances(X, C):
    """Matrix D of shape (n, k), D[i, j] = ||x_i - c_j||^2.
    Uses ||x||^2 - 2 x.c + ||c||^2 so we don't build a huge (n, k, d) array.
    Tiny negative values from rounding are clipped to 0.
    """
    x_sq=np.sum(X**2, axis=1)[:,None]      # (n, 1)
    c_sq=np.sum(C**2,axis=1)[None, :]      # (1, k)
    D=x_sq-2*X @ C.T + c_sq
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
