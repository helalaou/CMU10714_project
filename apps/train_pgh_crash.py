"""Train CrashSTGNN on the Pittsburgh panel (Task 8, crash application).

    python3 apps/prepare_pgh_crash.py              # once
    python3 apps/train_pgh_crash.py                # graph model
    python3 apps/train_pgh_crash.py --graph identity   # same model, graph removed
    python3 apps/train_pgh_crash.py --crash-history    # + per-node training crash totals

Quarters are split in time (crash_forecast.temporal_split, 70/15/15 of the
target quarters). Features are z-scored with training-period statistics. The
loop is crash_forecast.train unchanged (Adam, early stopping on validation
deviance). Writes results/pgh_crash_<graph>.json (config, history, test
metrics for the model and the historical-average baseline) and
results/pgh_crash_<graph>.npz (weights and test-period predictions).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(__file__))
import crash_forecast as cf  # noqa: E402
import needle as ndl  # noqa: E402
import needle.nn as nn  # noqa: E402


def score(y, mu, k):
    """Test metrics from counts y and means mu, both (T_eval, N, 2)."""
    out = {"deviance_all": cf.poisson_deviance(y[..., 0], mu[..., 0]),
           "deviance_ksi": cf.poisson_deviance(y[..., 1], mu[..., 1]),
           "mae_all": float(np.abs(y[..., 0] - mu[..., 0]).mean())}
    for kk in (k, 2 * k):
        out |= cf.hotspot_metrics(y.sum(0)[:, 0], mu.sum(0)[:, 0], kk)
        out |= {f"{m}_ksi": v for m, v in cf.hotspot_metrics(y.sum(0)[:, 1], mu.sum(0)[:, 1], kk).items()}
    return out


def predict(model, A, data, targets, lookback, device):
    model.eval()
    const = lambda a: ndl.Tensor(a, device=device, requires_grad=False)
    mus = []
    for x_dyn, _, log_offset, _ in cf.windows(data["X_dyn"], data["Y"], data["days"], data["mask"],
                                               targets, lookback):
        log_all, log_ksi = model(A, const(data["X_static"]), const(x_dyn), const(log_offset))
        mus.append(np.exp(np.stack([log_all.numpy(), log_ksi.numpy()], -1)))
    return np.stack(mus)


def main(args):
    np.random.seed(args.seed)
    device = ndl.cpu()
    raw = np.load(os.path.join(args.data, "crash_panel.npz"))
    g = np.load(os.path.join(args.data, "sidewalk_graph.npz"))
    T, n = raw["Y"].shape[:2]
    train_t, val_t, test_t = cf.temporal_split(T, args.lookback)
    seen = slice(0, train_t[-1])  # periods whose features the training windows read
    X_static = raw["X_static"]
    if args.crash_history:  # long-run per-node counts from training quarters only
        X_static = np.c_[X_static, np.log1p(raw["Y"][train_t].sum(0))]
    data = {"X_static": cf.standardize(X_static, slice(None), axis=0),
            "X_dyn": cf.standardize(raw["X_dyn"], seen, axis=(0, 1)),
            "Y": raw["Y"], "days": raw["days"], "mask": raw["mask"]}

    if args.graph == "identity":
        rows = cols = np.arange(n)
        A = cf.adjacency_for_model(rows, cols, np.ones(n, np.float32), n, device=device)
    else:
        A = cf.adjacency_for_model(*cf.normalize_adjacency_coo(g["rows"], g["cols"], g["vals"], n),
                                   device=device)

    y_train = raw["Y"][train_t]
    rate = y_train[..., 0].sum() / (n * raw["days"][train_t].sum())
    share = y_train[..., 1].sum() / max(y_train[..., 0].sum(), 1)
    model = nn.CrashSTGNN(data["X_static"].shape[1], data["X_dyn"].shape[2] + 2,
                          static_hidden=args.hidden, dynamic_hidden=args.hidden, hidden=2 * args.hidden,
                          dropout=args.dropout, init_log_rate=np.log(rate),
                          init_ksi_logit=np.log(share / (1 - share)), device=device)
    loss = nn.NegBinNLLLoss(args.r) if args.loss == "negbin" else nn.PoissonNLLLoss()
    model, history = cf.train(model, A, data, lookback=args.lookback, epochs=args.epochs, lr=args.lr,
                              weight_decay=args.weight_decay, patience=args.patience,
                              loss_fn=loss, device=device)

    y_test = raw["Y"][test_t].astype(float)
    mu = predict(model, A, data, test_t, args.lookback, device)
    baseline = cf.historical_average_baseline(raw["Y"], train_t, test_t, raw["days"])
    result = {"config": vars(args), "nodes": int(n), "periods": raw["periods"].tolist(),
              "test_periods": raw["periods"][test_t].tolist(), "history": history,
              "test": score(y_test, mu, args.k), "historical_average": score(y_test, baseline, args.k)}
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, f"pgh_crash_{args.graph}{'_history' if args.crash_history else ''}")
    json.dump(result, open(stem + ".json", "w"), indent=2)
    np.savez(stem + ".npz", mu_test=mu.astype(np.float32), test_t=test_t,
             **{f"w{i}": p.numpy() for i, p in enumerate(model.parameters())})
    print(json.dumps({"model": result["test"], "historical_average": result["historical_average"]}, indent=1))
    print(f"wrote {stem}.json, {stem}.npz")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--graph", choices=["sparse", "identity"], default="sparse")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("--lookback", type=int, default=4, help="quarters of history per sample")
    p.add_argument("--crash-history", action="store_true",
                   help="add log1p training-period crash totals per node as static features")
    p.add_argument("--hidden", type=int, default=16)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--loss", choices=["poisson", "negbin"], default="negbin")
    p.add_argument("--r", type=float, default=1.0, help="negative binomial dispersion")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--k", type=int, default=50, help="hotspot list size (also reports 2k)")
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
