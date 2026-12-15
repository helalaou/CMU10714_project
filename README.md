# Sparse Graph Learning in Needle with an Application to Sidewalk Accessibility

Final project for 10-714 Deep Learning Systems (Fall 2026), 
Machine Learning Department, School of Computer Science, Carnegie Mellon University.

**Team:** Hamza El Alaoui, Christine Mendoza

## Overview

Needle stores every tensor densely. A city sidewalk network is a graph whose adjacency matrix is more than 99 percent zeros, so dense storage wastes memory and compute, and needle cannot train graph neural networks at realistic scale. We close that gap in three layers.

1. **Storage.** We add a `SparseNDArray` class to the backend. It accepts COO input, stores CSR, and converts to and from dense `NDArray`.
2. **Compute and autodiff.** We write a CPU C++ SpMM kernel (sparse by dense matrix multiplication) and expose it as a `SpMM` tensor operation with a correct backward pass. The operation plugs into needle's existing computational graph, so `autograd.py` stays unchanged.
3. **Model.** We build a `GraphConv` module on SpMM and combine it with the framework's GRU into a spatiotemporal model. The model forecasts per-node signals on a graph: traffic speeds on METR-LA as the benchmark, and a city sidewalk network as the application.

The project runs on CPU only. CUDA is out of scope.

## Interfaces

The two halves of the project develop in parallel against the interfaces below. A change to any of them requires agreement from both members before merging.

| Interface | Specification |
|-----------|---------------|
| Sparse matmul operation | `spmm(A: SparseTensor, X: Tensor) -> Tensor`, with `A` of shape `[n, n]` and `X` of shape `[n, d]`. The caller handles batching. |
| Graph data file | A `.npz` file with keys `rows`, `cols`, `vals` (COO arrays) and `n` (node count). `SparseNDArray.from_coo(rows, cols, vals, shape)` consumes it. |
| Model-side placeholder | Until the real operation merges, the model trains against a dense implementation of `spmm` with the same signature. Integration is then a one-line swap. |

## Task breakdown

| # | Task | Owner | Depends on |
|---|------|-------|------------|
| 1 | Sparse storage: `SparseNDArray`, COO construction, CSR storage, `from_dense`, `to_dense`, transpose | Hamza | None |
| 2 | CPU SpMM kernel in `src/ndarray_backend_cpu.cc` with pybind11 registration | Hamza | Task 1 |
| 3 | Autodiff layer: `SpMM` tensor operation (forward and backward) and the `SparseTensor` wrapper | Hamza | Task 2 |
| 4 | Verification and benchmarks: equivalence tests against dense matmul, numerical gradient checks, runtime and memory scaling of sparse versus dense from 1K to 100K nodes | Hamza | Task 3 |
| 5 | Framework gap fill: the modules the model requires (`Linear`, `ReLU`, `GRU`, optimizer) | Christine | None |
| 6 | Model layer: `GraphConv` module and the spatiotemporal model (graph convolution, GRU over time, prediction head) | Christine | Task 5 |
| 7 | Data pipeline: METR-LA preprocessing, degree-normalized adjacency, sliding windows, export to `.npz`; optional OpenStreetMap sidewalk graph | Christine | None |
| 8 | Training loop, baselines (historical average, per-node GRU without graph structure), accuracy evaluation | Christine | Tasks 6, 7 |
| 9 | Integration: replace the dense placeholder with the real SpMM operation and run end-to-end sparse training | Both | Tasks 3, 8 |
| 10 | Presentation video (90 seconds) | Both | Tasks 4, 9 |
| 11 | Final report (Colab notebook, approximately 2,000 words, plus code submission) | Both | Tasks 4, 8, 9 |

## Milestones

| Date | Milestone |
|------|-----------|
| Nov 1 | Project proposal submitted |
| Nov 14 | Course check-in: Tasks 1 to 4 complete (SpMM passing gradient checks); Tasks 5 to 8 complete on the dense placeholder |
| Nov 20 to 24 | Integration (Task 9) |
| Nov 28 | Presentation video submitted |
| Dec 7 | Final report and code submitted |

## Development workflow

### Branches

We keep `main` limited to working, reviewed code. Each task from the table gets a feature branch named `<owner>/<short-task-name>`, for example `hamza/sparse-ndarray` or `christine/graphconv`. Small branches merge sooner, and frequent merges keep each branch close to `main`, so we scope one branch to one task.

### Pull requests

1. Open a pull request from the feature branch into `main` when the task works and its tests pass locally.
2. Title the PR with the task number and name, for example `Task 3: SpMM autodiff op`.
3. State in the description what changed, how it was tested, and what the reviewer should examine closely.
4. The other member reviews every PR before merge. Review correctness first, then clarity and comments: the course grades both.
5. Resolve the comments, then merge with a merge commit rather than a squash, so the history stays readable when we write the report.
6. Delete the feature branch after merging.

### Commits

We write commit messages in the imperative mood with a short summary line, for example `Add CSR transpose to SparseNDArray`. Each commit is a logically complete unit, not an end-of-day snapshot. Processed datasets in `data/` are committed so the report runs without downloads; raw downloads stay out of git (see [Data](#data)).

### Tests

Every framework change lands with tests in `tests/test_sparse.py`, and we run `python -m pytest tests/test_sparse.py` before opening a PR. A numerical gradient check is the acceptance criterion for any operation with a backward pass, because it catches a wrong gradient before the model silently trains on it.

## Build, test, benchmark

```
make                                      # compile the C++ backend (needs cmake and pybind11)
python3 -m pytest tests/test_sparse.py tests/test_graph_model.py tests/test_integration.py
python3 benchmarks/bench_spmm.py          # sparse vs dense scaling; writes benchmarks/results/
```

## Data

The processed files in `data/` (crash panel, sidewalk graph, METR-LA speeds and graph) are committed, and the report reads them directly. Rebuilding them from scratch needs the raw downloads, about 550 MB, which are git-ignored:

```
python3 apps/download_pgh.py --only crashes pogoh gtfs dem    # Pittsburgh raw data -> data/raw/pgh/
python3 apps/prepare_pgh_crash.py                             # -> data/crash_panel.npz, data/sidewalk_graph.npz
python3 apps/prepare_metr_la.py                               # METR-LA download and preprocessing
```

The OSM snapshot in `data/raw/pgh/osm/` is committed rather than downloaded. OpenStreetMap changes over time, so a fresh download would produce a different intersection graph from the one behind the committed data and results.

## Train the METR-LA model

```
python3 apps/prepare_metr_la.py                                   # download and preprocess (about 70 MB)
python3 apps/speed_forecast.py --graph sparse --conv gcn-root     # the model
python3 apps/speed_forecast.py --graph identity --conv gcn        # same model with the graph removed
python3 apps/report_figures.py                                    # accuracy table and validation curves
```

Each training run takes about 20 minutes on one CPU core and writes a JSON file to `results/`. The runs we recorded are committed there, and `report.ipynb` reads them.

## Repository structure

```
python/needle/backend_ndarray/sparse_ndarray.py   Sparse storage (Task 1)
src/ndarray_backend_cpu.cc                        CPU kernels: SpMM, CSR transpose (Task 2)
python/needle/ops/ops_sparse.py                   SpMM op and SparseTensor wrapper (Task 3)
python/needle/nn/nn_graph.py                      GraphConv, encoders, models, count losses (Task 6)
python/needle/nn/nn_sequence.py                   GRU (Task 5)
tests/test_sparse.py                              Storage, SpMM and gradient tests (Task 4)
tests/test_graph_model.py                         Model tests (Tasks 5, 6, 8)
tests/test_integration.py                         Models on the real SpMM op (Task 9)
benchmarks/bench_spmm.py                          Runtime and memory scaling (Task 4)
apps/prepare_metr_la.py                           METR-LA preprocessing (Task 7)
apps/speed_forecast.py                            METR-LA training and baselines (Task 8)
apps/crash_forecast.py                            Crash model training and evaluation (Task 8)
apps/report_figures.py                            Result table and figures
results/                                          Recorded benchmark and training results
report.ipynb                                      Final report (Task 11)
```
