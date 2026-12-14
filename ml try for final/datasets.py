<<<<<<< HEAD:all we need/datasets.py
"""
Loader for the clustering benchmark sets by Franti & Sieranoja (2018).

Files come from the GitHub mirror github.com/gagolews/clustering-data-v1
(folder "sipu"), because the original site cs.uef.fi/sipu/datasets is often down.

Usage:
    from datasets import load_benchmark
    X, y = load_benchmark("s1")      # X: points (n, 2), y: true labels (1..k)
"""

from pathlib import Path
import numpy as np

DATA_DIR = Path(__file__).parent / "data"
=======
from pathlib import Path
from urllib.request import urlretrieve
import numpy as np

DATA_DIR = Path(__file__).parent / "data"
MIRROR = "https://raw.githubusercontent.com/gagolews/clustering-data-v1/master/sipu"


def _get_file(fname):
    path = DATA_DIR / fname
    if not path.exists():
        DATA_DIR.mkdir(exist_ok=True)
        print(f"downloading {fname} ...")
        try:
            urlretrieve(f"{MIRROR}/{fname}", path)
        except Exception as e:
            path.unlink(missing_ok=True)
            raise FileNotFoundError(f"{path} is missing and could not be downloaded ({e}). "
                                    f"Put the file there by hand from {MIRROR}") from e
    return path
>>>>>>> e666fe10af46664a506de30799f744da92f4b25c:ml try for final/datasets.py

# name -> what it's good for in our project
BENCHMARKS = {
    "s1": "15 clusters, overlap 9%  (well separated)",
    "s2": "15 clusters, overlap 22%",
    "s3": "15 clusters, overlap 41%",
    "s4": "15 clusters, overlap 44% (heavily overlapping)",
    "a1": "20 clusters",
    "a2": "35 clusters",
    "a3": "50 clusters (many local minima for Lloyd)",
    "unbalance": "8 clusters of very different sizes",
}


def load_benchmark(name, scale=True):
<<<<<<< HEAD:all we need/datasets.py
    """Return (X, y) for one benchmark set.

    scale=True divides X by its overall standard deviation. The raw coordinates
    are in the tens of thousands; scaling doesn't change the clustering, it just
    keeps the numbers readable. y is shifted to 0..k-1.
    """
    X = np.loadtxt(DATA_DIR / f"{name}.data.gz", ndmin=2)
    y = np.loadtxt(DATA_DIR / f"{name}.labels0.gz", dtype=int)
=======
    X = np.loadtxt(_get_file(f"{name}.data.gz"), ndmin=2)
    y = np.loadtxt(_get_file(f"{name}.labels0.gz"), dtype=int)
>>>>>>> e666fe10af46664a506de30799f744da92f4b25c:ml try for final/datasets.py
    if scale:
        X = (X - X.mean(axis=0)) / X.std()
    return X, y - y.min()


if __name__ == "__main__":
    for name, info in BENCHMARKS.items():
        X, y = load_benchmark(name)
        print(f"{name:10s} n={len(X):5d}  d={X.shape[1]}  k={len(np.unique(y)):3d}   {info}")
