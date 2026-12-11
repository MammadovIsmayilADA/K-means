"""
Our K-means code, written with NumPy only.
  Lloyd's K-means: lloyd_kmeans
  soft K-means: soft_kmeans
  soft K-means and  cooling: annealed_kmeans

Run  python kmeans.py  to check that everything works.
"""

import numpy as np


def squared_distances(X, C):
    #D[i, j] = squared distance from point i to center j
    # math trick: |x - c|^2 = |x|^2 - 2*x.c + |c|^2  (fast, no loops)
    D=(X**2).sum(axis=1)[:   , None]-2*X@C.T + (C** 2).sum(axis=1)[None, :]
    return np.maximum(D, 0)          # rounding can fix it to 0


def distortion(X, C, label=None):
    D = squared_distances(X, C)
    if label is None:
        return D.min(axis=1).sum()
    return D[np.arange(len(X)), label].sum()


def init_random(X, k, rng):
    idx = rng.choice(len(X), size=k, replace=False)
    return X[idx].copy()


def init_kmeanspp(X, k, rng):
    n= len(X)
    centers = [X[rng.integers(n)]]     #first center: random point on the dataset
    closest = squared_distances(X, np.array(centers))[:, 0]  #distance to nearest center

    for _ in range(k - 1):
        new = X[rng.choice(n, p=closest / closest.sum())]    #pick with prob ~ distance
        centers.append(new)
        closest =np.minimum(closest, squared_distances(X, new[None, :])[:, 0])

    return np.array(centers)




def lloyd_kmeans(X, init_centers, max_iter=300):
    C=np.array(init_centers, dtype=float)     #copy of array, so we don't change the input
    label=None
    history=[]  

    for _ in range(max_iter):        #every point goes to its nearest center
        new_label=squared_distances(X, C).argmin(axis=1)
        if label is not None and (new_label == label).all():
            break                                    #nothing changed: done
        label = new_label

        #every center moves to the mean of its points
        for i in range(len(C)):
            if (label==i).any():#skip empty clusters
                C[i] =X[label== i].mean(axis=0)

        history.append(distortion(X, C, label)) #record the objective F after each step
    return {"centers": C, "label": label, "distortion": distortion(X, C , label),
            "number_iter":len(history), "history":history}   

def soft_weights(D, T):
    z=-D/T
    z=z-z.max(axis=1, keepdims=True)   #without this, small T gives 0/0 = NaN
    W=np.exp(z)
    return W / W.sum(axis=1, keepdims=True)


def soft_assignments(X,C, T):
    return soft_weights(squared_distances(X, C), T)


def soft_kmeans(X, init_centers, T, max_iter=300, tol=1e-10):
    C=np.array(init_centers, dtype=float)
    tol = tol*X.var(axis=0).sum() 
    history = []   #the objective F after each step



    for it in range(1, max_iter+1):
        #step 1: soft weights
        D=squared_distances(X , C)
        W=soft_weights(D  , T)
        entropy_part=(W*np.log(np.clip(W, 1e-300, None))).sum()   # 0*log(0) counts as 0  
        history.append((W* D).sum() + T * entropy_part)    # this is the objective F = distortion + T * entropy

        #step 2: centers = weighted mean of all points
        mass = W.sum(axis=0)  #total weight of each cluster
        C_new = C.copy()
        ok = mass > 1e-12     #a cluster with no weight keeps its old center
        C_new[ok]=(W.T  @  X)[ok] / mass[ok, None]

        moved=((C_new-C) ** 2).sum(axis=1).max()
        C =C_new
        if moved <= tol:
            break  # centers stopped moving -> done




    W = soft_assignments(X, C, T)
    return {"centers": C, "weights": W, "label": W.argmax(axis=1),
            "distortion": distortion(X, C), "number_iter": it, "history": history}

def critical_temperature(X):
    cov = np.atleast_2d(np.cov(X, rowvar=False))  #the largest eigenvalue of the covariance matrix is a measure of the spread of the data
    return 2 * np.linalg.eigvalsh(cov).max()


def count_distinct_centers(C, eps):
    kept = [] #measures how many centers are distinct (not within eps of each other)
    for c in C:
        if all(np.linalg.norm(c-other) > eps for other in kept):
            kept.append(c)
    return len(kept)


def annealed_kmeans(X, init_centers , T0=None , alpha=0.9 , rng=None):
    rng=np.random.default_rng(0) if rng is None else rng
    T_c= critical_temperature(X)
    T =1.25*T_c if T0 is None else T0     # start a bit above T_c
    spread = np.sqrt(T_c /2)  # typical size of the data
    C = np.array(init_centers, dtype=float)
    path = []   # what happened at each temperature (for plots)
    total_iter = 0

    while True:
        # tiny random push: centers on the same spot would never split without it
        C = C + rng.normal(scale=1e-4 * spread, size=C.shape)
        res = soft_kmeans(X, C, T, max_iter=200, tol=1e-8)
        C = res["centers"]
        total_iter += res["number_iter"]

        path.append({"T": T, "centers": C.copy(), "distortion": res["distortion"],
                     "n_distinct": count_distinct_centers(C, 1e-3 * spread)})

        hardness = res["weights"].max(axis=1).mean()  #every point fully in one cluster
        if hardness >= 1 - 1e-6 or T <= 1e-6 * T_c:
            break  #if weights are hard, we stop cooling
        T = T * alpha   # cool down

    final = lloyd_kmeans(X, C)       # finish with normal K-means, so the comparison is fair
    return {"centers": final["centers"], "label": final["label"],
            "distortion": final["distortion"], "number_iter": total_iter + final["number_iter"],
            "n_temperatures": len(path), "path": path}


if __name__ == "__main__":
    from sklearn.cluster import KMeans
    from sklearn.datasets import load_iris, load_wine, make_blobs
    from sklearn.preprocessing import StandardScaler

    tests = {  # testing datasets: (X, k) pairs
        "blobs":   (make_blobs(n_samples=1000, centers=5, random_state=0)[0], 5),  
        "iris":   (StandardScaler().fit_transform(load_iris().data), 3),
        "wine": (StandardScaler().fit_transform(load_wine().data), 3),
    }



    for name, (X, k) in tests.items():
        T_c =critical_temperature(X)
        for seed in range(3):
            Comp=init_kmeanspp(X, k, np.random.default_rng(seed)) 
            ours = lloyd_kmeans(X, Comp)
            #check 1: our Lloyd = sklearn's Lloyd (same start)
            sk = KMeans(n_clusters=k, init=Comp, n_init=1, algorithm="lloyd", tol=0).fit(X)
            assert np.isclose(ours["distortion"], sk.inertia_), "Lloyd differs from sklearn"
            #check 2: very cold soft K-means = Lloyd
            cold = soft_kmeans(X, Comp, T=1e-8 * T_c)
            assert np.isclose(cold["distortion"], ours["distortion"]), "cold soft != Lloyd"
            #check 3: very hot soft K-means -> all centers at the data mean
            hot = soft_kmeans(X, Comp, T=100 * T_c, max_iter=2000)
            assert np.allclose(hot["centers"], X.mean(axis=0), atol=1e-3 * np.sqrt(T_c)), "hot centers not at mean"
            #check 4: the objective F never goes up
            h = soft_kmeans(X, Comp, T=0.05 * T_c)["history"]
            assert all(b <= a + 1e-9 * abs(h[0]) for a, b in zip(h, h[1:])), "F went up"
        print(f"{name}: all 4 checks passed")


    # quick demo: annealing on one dataset
    X, k = tests["blobs"]
    r = annealed_kmeans(X, init_random(X, k, np.random.default_rng(0)))
    print(f"annealing demo: distortion: {r['distortion']:.1f} \n  after:  {r['n_temperatures']} temperatures")

""" if you see warnings as:

D:\forAnaconda\Lib\site-packages\sklearn\cluster\_kmeans.py:1428: UserWarning: KMeans is known to have a memory leak on Windows with MKL, when there are less chunks than available threads. You can avoid it by setting the environment variable OMP_NUM_THREADS=1.
  warnings.warn(
  

dont worry, it is a known issue with math libraries on Windows with sklearn and does not affect the results
"""
