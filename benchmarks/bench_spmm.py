"""Sparse versus dense graph propagation in needle: runtime and memory scaling.

Run from the repository root, after `make`:

    python3 benchmarks/bench_spmm.py

For graphs from about 1,000 to 100,000 nodes, the script times one propagation
step `A @ X` (the core of a graph convolution) through

  * the sparse path: `SparseNDArray.spmm`, the CSR kernel added by this project
  * the dense path:  needle's dense `NDArray` matmul on the same matrix

and records the memory each representation of A needs. The dense path is only
run while the dense matrix fits in the memory budget (`--dense-max-gb`); beyond
that its memory is reported from the formula 4 * n^2 bytes and its time is left
empty. Results go to `benchmarks/results/` as a CSV file and a figure.

The graph is a square grid with self loops and symmetric normalization,
D^-1/2 (A + I) D^-1/2. A grid has at most four neighbors per node, which is
close to a street or sidewalk network, where the average degree is under three.
"""

import argparse
import csv
import os
import statistics
import sys
import time

sys.path.append("./python")

import numpy as np

import needle as ndl
from needle import backend_ndarray as nd
from needle.backend_ndarray import SparseNDArray
from needle.ops import SparseTensor, spmm

# Grid side lengths; n = side * side nodes. Every side is a multiple of 4, so n
# is a multiple of needle's matmul tile size and the dense baseline always
# takes its fast tiled path (the comparison is against dense at its best).
DEFAULT_SIDES = [32, 44, 72, 100, 128, 224, 316]
BYTES_PER_FLOAT = 4


def normalized_grid_adjacency(side):
    """Return COO lists (rows, cols, vals) and n for a normalized side x side grid graph."""
    n = side * side
    node = np.arange(n).reshape(side, side)
    right = np.stack([node[:, :-1].ravel(), node[:, 1:].ravel()])
    down = np.stack([node[:-1, :].ravel(), node[1:, :].ravel()])
    edges = np.concatenate([right, down], axis=1)
    rows = np.concatenate([edges[0], edges[1], np.arange(n)])
    cols = np.concatenate([edges[1], edges[0], np.arange(n)])
    degree = np.bincount(rows, minlength=n).astype(np.float32)
    vals = (1.0 / np.sqrt(degree[rows] * degree[cols])).astype(np.float32)
    return rows, cols, vals, n


def median_seconds(fn, repeats):
    """Median wall-clock time of fn() over `repeats` runs, after one warm-up run."""
    fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def run(sides, features, dense_max_gb, repeats, device):
    results = []
    for side in sides:
        rows, cols, vals, n = normalized_grid_adjacency(side)
        A = SparseNDArray.from_coo(rows, cols, vals, (n, n), device=device)
        X_np = np.random.default_rng(0).standard_normal((n, features)).astype(np.float32)
        X = nd.NDArray(X_np, device=device)

        record = {
            "nodes": n,
            "nnz": A.nnz,
            "density": A.density,
            "sparse_bytes": A.nbytes,
            "dense_bytes": n * n * BYTES_PER_FLOAT,
        }

        # sparse forward
        record["sparse_forward_s"] = median_seconds(lambda: A.spmm(X), repeats)

        # sparse forward + backward through the autodiff op
        A_tensor = SparseTensor(A)
        A_tensor.T  # build the cached transpose outside the timed region

        def forward_backward():
            X_tensor = ndl.Tensor(X, device=device)
            spmm(A_tensor, X_tensor).sum().backward()

        record["sparse_forward_backward_s"] = median_seconds(forward_backward, repeats)

        # dense forward, only while the dense matrix fits in the budget
        if record["dense_bytes"] <= dense_max_gb * 2**30:
            A_dense = A.to_dense()
            # big dense products take seconds, so time them once
            dense_repeats = repeats if n <= 5000 else 1
            record["dense_forward_s"] = median_seconds(lambda: A_dense @ X, dense_repeats)
            error = np.abs((A_dense @ X).numpy() - A.spmm(X).numpy()).max()
            assert error < 1e-4, f"sparse and dense results differ by {error}"
            del A_dense
        else:
            record["dense_forward_s"] = None

        results.append(record)
        dense = record["dense_forward_s"]
        print(
            f"n={n:>7,}  nnz={A.nnz:>8,}  "
            f"sparse {record['sparse_forward_s'] * 1e3:8.3f} ms  "
            f"dense {'%10.1f ms' % (dense * 1e3) if dense is not None else '   (not run)'}  "
            f"memory {record['sparse_bytes'] / 2**20:7.2f} MB vs {record['dense_bytes'] / 2**30:8.2f} GB",
            flush=True,
        )
    return results


def write_csv(results, path):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)


def plot(results, features, path):
    """Two panels with separate axes: time per propagation step, and memory for A."""
    import matplotlib.pyplot as plt

    sparse_color, dense_color = "#257de0", "#f47230"
    text_color, grid_color = "#191919", "#e6e6e6"
    plt.rcParams.update({"font.size": 11, "text.color": text_color, "axes.labelcolor": text_color})

    nodes = [r["nodes"] for r in results]
    ran = [r for r in results if r["dense_forward_s"] is not None]

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4))

    # left: runtime
    left.plot(nodes, [r["sparse_forward_s"] * 1e3 for r in results], "o-", color=sparse_color, lw=2, ms=6)
    left.plot(
        [r["nodes"] for r in ran], [r["dense_forward_s"] * 1e3 for r in ran], "s-", color=dense_color, lw=2, ms=6
    )
    left.set_ylabel("milliseconds per A @ X (log scale)")
    left.set_title(f"Time for one propagation step ({features} features)", loc="left", fontsize=12, pad=14)
    last_sparse, last_dense = results[-1], ran[-1]
    left.annotate(
        "sparse (SpMM)", (last_sparse["nodes"], last_sparse["sparse_forward_s"] * 1e3),
        textcoords="offset points", xytext=(-8, 10), ha="right", color=text_color,
    )
    left.annotate(
        "dense matmul", (last_dense["nodes"], last_dense["dense_forward_s"] * 1e3),
        textcoords="offset points", xytext=(-12, 0), ha="right", va="center", color=text_color,
    )

    # right: memory
    right.plot(nodes, [r["sparse_bytes"] / 2**20 for r in results], "o-", color=sparse_color, lw=2, ms=6)
    right.plot(nodes, [r["dense_bytes"] / 2**20 for r in results], "s-", color=dense_color, lw=2, ms=6)
    right.set_ylabel("megabytes to store A (log scale)")
    right.set_title("Memory for the adjacency matrix", loc="left", fontsize=12, pad=14)
    right.annotate(
        f"sparse CSR: {results[-1]['sparse_bytes'] / 2**20:.1f} MB",
        (nodes[-1], results[-1]["sparse_bytes"] / 2**20),
        textcoords="offset points", xytext=(-8, 10), ha="right", color=text_color,
    )
    right.annotate(
        f"dense: {results[-1]['dense_bytes'] / 2**30:.0f} GB",
        (nodes[-1], results[-1]["dense_bytes"] / 2**20),
        textcoords="offset points", xytext=(-12, 0), ha="right", va="center", color=text_color,
    )

    for axis in (left, right):
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlabel("nodes in the graph (log scale)")
        axis.grid(True, which="major", color=grid_color, lw=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color("#999999")
        axis.tick_params(colors="#666666")

    handles = [
        plt.Line2D([], [], color=sparse_color, marker="o", lw=2, label="sparse (CSR + SpMM)"),
        plt.Line2D([], [], color=dense_color, marker="s", lw=2, label="dense (NDArray + matmul)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sides", type=int, nargs="+", default=DEFAULT_SIDES, help="grid side lengths")
    parser.add_argument("--features", type=int, default=64, help="columns of the dense operand X")
    parser.add_argument("--dense-max-gb", type=float, default=1.5, help="largest dense matrix to allocate")
    parser.add_argument("--repeats", type=int, default=7, help="timed runs per measurement")
    parser.add_argument("--out", default="benchmarks/results", help="output directory")
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")  # script use: draw to a file, no display needed
    os.makedirs(args.out, exist_ok=True)
    results = run(args.sides, args.features, args.dense_max_gb, args.repeats, nd.cpu())
    write_csv(results, os.path.join(args.out, "spmm_scaling.csv"))
    plot(results, args.features, os.path.join(args.out, "spmm_scaling.png"))
    print(f"wrote {args.out}/spmm_scaling.csv and {args.out}/spmm_scaling.png")


if __name__ == "__main__":
    main()
