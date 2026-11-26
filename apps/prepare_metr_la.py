"""Download and preprocess the METR-LA traffic benchmark (Task 7).

Run from the repository root:

    python3 apps/prepare_metr_la.py

METR-LA (Li et al., "Diffusion Convolutional Recurrent Neural Network",
ICLR 2018) holds speed readings from 207 loop detectors on Los Angeles County
highways, one reading every 5 minutes for four months (34,272 time steps).
A reading of 0 means the detector reported nothing.

The raw files come from a public mirror of the dataset (the repository
github.com/hazdzz/STGCN): `vel.csv`, the (T, 207) speed table in mph, and
`adj.npz`, a symmetric sensor-affinity matrix built from road distances with
a Gaussian kernel.

Outputs, all under data/ (which git ignores):

    data/metr_la_graph.npz    rows, cols, vals, n     the README graph format
    data/metr_la_speeds.npz   speeds (T, N) float32, step_minutes

The affinity matrix in the mirror keeps every pair with weight >= 0.1, which
leaves about half of all pairs connected. We keep the `--neighbors` strongest
neighbors of each sensor instead (and symmetrize), so the graph reflects road
adjacency rather than "everything within a few miles". Normalization
(D^-1/2 (A + I) D^-1/2) happens at load time in `normalize_adjacency_coo`.
"""

import argparse
import os
import urllib.request

import numpy as np

MIRROR = "https://raw.githubusercontent.com/hazdzz/STGCN/main/data/metr-la/"
RAW_FILES = ("vel.csv", "adj.npz")


def download(raw_dir):
    """Fetch the raw files into raw_dir, skipping the ones already there."""
    os.makedirs(raw_dir, exist_ok=True)
    for name in RAW_FILES:
        path = os.path.join(raw_dir, name)
        if not os.path.exists(path):
            print(f"downloading {name} ...", flush=True)
            urllib.request.urlretrieve(MIRROR + name, path)
    return [os.path.join(raw_dir, name) for name in RAW_FILES]


def load_affinity(path):
    """Read the mirror's SciPy-format CSC matrix as a dense (n, n) array.

    The file is a plain .npz holding the CSC arrays, so NumPy alone can read
    it. The matrix is 207 x 207, so going through a dense array is fine here.
    """
    with np.load(path, allow_pickle=False) as archive:
        n_rows, n_cols = (int(v) for v in archive["shape"])
        indptr, row_index, data = archive["indptr"], archive["indices"], archive["data"]
    col_index = np.repeat(np.arange(n_cols), np.diff(indptr))
    dense = np.zeros((n_rows, n_cols), dtype=np.float64)
    dense[row_index, col_index] = data
    return dense


def nearest_neighbor_graph(affinity, neighbors):
    """Keep each node's `neighbors` strongest links; return symmetric COO lists.

    Self loops are dropped here: the normalization step adds them back.
    An edge survives if either endpoint ranks the other among its strongest.
    """
    n = affinity.shape[0]
    weights = affinity.copy()
    np.fill_diagonal(weights, 0.0)
    strongest = np.argsort(-weights, axis=1)[:, :neighbors]
    keep = np.zeros((n, n), dtype=bool)
    keep[np.repeat(np.arange(n), neighbors), strongest.ravel()] = True
    keep &= weights > 0
    keep |= keep.T
    rows, cols = np.nonzero(keep)
    vals = np.maximum(weights, weights.T)[rows, cols]
    return rows.astype(np.int64), cols.astype(np.int64), vals.astype(np.float32), n


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="data", help="output directory")
    parser.add_argument("--neighbors", type=int, default=8, help="strongest links kept per sensor")
    args = parser.parse_args()

    speeds_path, affinity_path = download(os.path.join(args.out, "metr-la-raw"))

    speeds = np.loadtxt(speeds_path, delimiter=",", dtype=np.float32)
    rows, cols, vals, n = nearest_neighbor_graph(load_affinity(affinity_path), args.neighbors)
    assert speeds.shape[1] == n, "speed table and graph disagree on the number of sensors"

    np.savez(os.path.join(args.out, "metr_la_graph.npz"), rows=rows, cols=cols, vals=vals, n=n)
    np.savez(os.path.join(args.out, "metr_la_speeds.npz"), speeds=speeds, step_minutes=5)
    print(
        f"{n} sensors, {len(rows)} directed edges "
        f"({len(rows) / (n * n):.1%} of all pairs), {speeds.shape[0]} time steps, "
        f"{(speeds == 0).mean():.1%} missing readings"
    )


if __name__ == "__main__":
    main()
