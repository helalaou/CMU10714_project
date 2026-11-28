"""Which panel features are associated with, and predict, pedestrian crashes?

    python3 apps/pgh_feature_tests.py      # -> results/pgh_feature_tests.{json,png}

Rows are (intersection, quarter) for the training target quarters of
crash_forecast.temporal_split (lookback 4). Features, z-scored on those rows:
  static     the 7 OSM features of crash_panel.npz
  dynamic    bus departures and POGOH trips of the previous quarter (as the
             model sees them), POGOH-in-service and quarter of year of the target
  history    pedestrian crashes at the node in the previous 4 quarters; for test
             quarters only quarters before the test period are used, since
             summing one-step-ahead forecasts over the test horizon (as Section
             10 does) lets early test crashes raise later test forecasts
1. Association: Poisson GLMs with a log(days) offset and node-clustered standard
   errors (robust to overdispersion), giving rate ratios (RR) per SD,
   (a) one feature at a time, (b) all features together plus a year trend,
   (c) within node: Poisson with node fixed effects (conditional likelihood),
       for the time-varying features only; static features drop out.
   Spearman correlation of each static feature with the node's training crash rate.
2. Predictive power: GLMs fit on the training quarters predict the test
   quarters; scored as in Section 10 (Poisson deviance, hotspot precision/capture
   over the test horizon) and by capture within each test quarter, which is fair
   to one-step-ahead forecasts. The saved CrashSTGNN runs are rescored the same way.
"""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import statsmodels.api as sm
from scipy import stats

sys.path.append(os.path.dirname(__file__))
import crash_forecast as cf  # noqa: E402

LOOKBACK, K = 4, 50


def features(p, ts, origin=10**9):
    """Feature arrays (len(ts), N) by name, for target quarters ts."""
    X_s, X_d, Y = p["X_static"], p["X_dyn"], p["Y"][..., 0]
    d = {str(n): np.broadcast_to(X_s[:, j], (len(ts), X_s.shape[0])) for j, n in enumerate(p["static_names"])}
    dyn = {str(n): j for j, n in enumerate(p["dynamic_names"])}
    for n in ("log_bus_departures", "log_pogoh_trips"):
        d[n] = X_d[ts - 1, :, dyn[n]]                         # previous quarter
    for n in ("pogoh_in_service", "quarter_sin", "quarter_cos"):
        d[n] = X_d[ts, :, dyn[n]]                             # known in advance
    d["crashes_prev_4q"] = np.stack([Y[min(t, origin) - LOOKBACK:min(t, origin)].sum(0) for t in ts])
    return d


def fe_poisson(X, y, o):
    """Poisson with node fixed effects via the conditional (multinomial) likelihood.
    X (N, T, p), y and o (N, T). Newton steps; node-clustered sandwich SEs."""
    keep = y.sum(1) > 0
    X, y, o = X[keep], y[keep], o[keep]
    n, b = y.sum(1), np.zeros(X.shape[2])
    for _ in range(50):
        eta = X @ b + o
        w = np.exp(eta - eta.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
        xbar = (w[..., None] * X).sum(1)
        s = ((y - n[:, None] * w)[..., None] * X).sum(1)       # per-node score
        H = np.einsum("nt,ntp,ntq->pq", n[:, None] * w, X, X) - np.einsum("n,np,nq->pq", n, xbar, xbar)
        step = np.linalg.solve(H, s.sum(0)); b += step
        if np.abs(step).max() < 1e-8:
            break
    Hi = np.linalg.inv(H)
    return b, np.sqrt(np.diag(Hi @ (s.T @ s) @ Hi))


def rr(b, se):
    return {"rr": float(np.exp(b)), "lo": float(np.exp(b - 1.96 * se)), "hi": float(np.exp(b + 1.96 * se)),
            "p": float(2 * stats.norm.sf(abs(b / se)))}


def glm(X, y, off, groups=None):
    m = sm.GLM(y, sm.add_constant(X, has_constant="add"), family=sm.families.Poisson(), offset=off)
    return m.fit(cov_type="cluster", cov_kwds={"groups": groups}) if groups is not None else m.fit()


def main():
    p = np.load("data/crash_panel.npz")
    Y, days, periods = p["Y"][..., 0].astype(float), p["days"].astype(float), p["periods"]
    T, N = Y.shape
    train_t, _, test_t = cf.temporal_split(T, LOOKBACK)
    F_tr, F_te = features(p, train_t), features(p, test_t, origin=test_t[0])
    names = list(F_tr)
    mu_sd = {n: (F_tr[n].mean(), F_tr[n].std() or 1.0) for n in names}
    z = lambda F, ns: np.stack([(F[n] - mu_sd[n][0]) / mu_sd[n][1] for n in ns], -1)  # (T', N, k)
    year = lambda ts: np.broadcast_to((np.array([int(str(periods[t])[:4]) for t in ts]) - 2020.0)[:, None], (len(ts), N))
    y_tr, o_tr = Y[train_t], np.broadcast_to(np.log(days[train_t])[:, None], (len(train_t), N))
    node = np.broadcast_to(np.arange(N), y_tr.shape).ravel()
    flat = lambda a: a.reshape(-1, a.shape[-1]) if a.ndim == 3 else a.ravel()

    # 1. association
    assoc = {n: {} for n in names}
    for j, n in enumerate(names):
        f = glm(flat(z(F_tr, [n])), flat(y_tr), flat(o_tr), node)
        assoc[n]["univariate"] = rr(f.params[1], f.bse[1])
    Xall = np.concatenate([z(F_tr, names), year(train_t)[..., None]], -1)
    f = glm(flat(Xall), flat(y_tr), flat(o_tr), node)
    for j, n in enumerate(names):
        assoc[n]["adjusted"] = rr(f.params[j + 1], f.bse[j + 1])
    tv = names[len(p["static_names"]):]
    Xw = np.concatenate([z(F_tr, tv), year(train_t)[..., None]], -1).transpose(1, 0, 2)
    b, se = fe_poisson(Xw, y_tr.T, o_tr.T)
    for j, n in enumerate(tv):
        assoc[n]["within_node"] = rr(b[j], se[j])
    node_rate = y_tr.sum(0) / days[train_t].sum()
    for j, n in enumerate(p["static_names"]):
        r, pv = stats.spearmanr(p["X_static"][:, j], node_rate)
        assoc[str(n)]["spearman"] = {"rho": float(r), "p": float(pv)}

    # 2. predictive power on the test quarters
    y_te = Y[test_t]
    o_te = np.broadcast_to(np.log(days[test_t])[:, None], y_te.shape)
    hist = np.log1p(y_tr.sum(0))
    def score(mu):
        out = {"deviance_all": cf.poisson_deviance(y_te, mu)}
        for k in (K, 2 * K):
            out |= cf.hotspot_metrics(y_te.sum(0), mu.sum(0), k)
            out[f"quarterly_capture@{k}"] = float(np.mean(
                [cf.hotspot_metrics(y, m, k)[f"capture@{k}"] for y, m in zip(y_te, mu) if y.sum()]))
        return out
    def fit_predict(ns, with_hist=False, F_te=F_te):
        Xtr, Xte = z(F_tr, ns), z(F_te, ns)
        if with_hist:
            h = (hist - hist.mean()) / hist.std()
            Xtr = np.concatenate([Xtr, np.broadcast_to(h[None, :, None], y_tr.shape + (1,))], -1)
            Xte = np.concatenate([Xte, np.broadcast_to(h[None, :, None], y_te.shape + (1,))], -1)
        f = glm(flat(Xtr), flat(y_tr), flat(o_tr))
        return score(f.predict(sm.add_constant(flat(Xte), has_constant="add"), offset=flat(o_te)).reshape(y_te.shape))
    static, dynamic = [str(n) for n in p["static_names"]], tv[:-1]
    pred = {"null (constant rate)": score(np.broadcast_to(y_tr.sum() / (N * days[train_t].sum()) * days[test_t][:, None], y_te.shape))}
    pred |= {n: fit_predict([n]) for n in names}
    pred["all static"] = fit_predict(static)
    pred["all dynamic"] = fit_predict(dynamic)
    pred["static + dynamic"] = fit_predict(static + dynamic)
    pred["static + dynamic + prev 4q"] = fit_predict(names)
    pred["static + dynamic + prev 4q + train totals"] = fit_predict(names, with_hist=True)
    pred["prev 4q, one-step (leaks into horizon totals)"] = fit_predict(["crashes_prev_4q"], F_te=features(p, test_t))
    pred["historical average"] = score(cf.historical_average_baseline(p["Y"], train_t, test_t, p["days"])[..., 0])
    for run in ("sparse", "identity", "sparse_history", "identity_history"):
        if os.path.exists(f"results/pgh_crash_{run}.npz"):
            pred[f"CrashSTGNN {run} (one-step)"] = score(np.load(f"results/pgh_crash_{run}.npz")["mu_test"][..., 0])
    null = pred["null (constant rate)"]["deviance_all"]
    for v in pred.values():
        v["deviance_explained"] = 1 - v["deviance_all"] / null

    os.makedirs("results", exist_ok=True)
    json.dump({"rows": int(y_tr.size), "crashes": int(y_tr.sum()), "train_periods": [str(periods[t]) for t in train_t],
               "test_periods": [str(periods[t]) for t in test_t], "association": assoc, "prediction": pred},
              open("results/pgh_feature_tests.json", "w"), indent=2)

    # forest plot of rate ratios (log scale)
    fig, ax = plt.subplots(figsize=(7, 5.2))
    kinds = [("univariate", "#2a78d6", "o"), ("adjusted", "#eb6834", "s"), ("within_node", "#1baf7a", "^")]
    for i, (kind, c, mk) in enumerate(kinds):
        ys = [r + (i - 1) * 0.22 for r, n in enumerate(names) if kind in assoc[n]]
        a = [assoc[n][kind] for n in names if kind in assoc[n]]
        ax.errorbar([v["rr"] for v in a], ys, xerr=[[v["rr"] - v["lo"] for v in a], [v["hi"] - v["rr"] for v in a]],
                    fmt=mk, ms=6, color=c, elinewidth=2, capsize=0, label=kind.replace("_", " "))
    ax.axvline(1, color="#898781", lw=1)
    ax.set_xscale("log"); ax.set_yticks(range(len(names)), names); ax.invert_yaxis()
    ax.set_xticks([0.5, 0.75, 1, 1.5, 2, 3, 4], ["0.5", "0.75", "1", "1.5", "2", "3", "4"]); ax.minorticks_off()
    ax.set_xlabel("crash rate ratio per SD (95% CI, node-clustered)")
    ax.grid(axis="x", color="#0b0b0b", alpha=0.08); [s.set_visible(False) for s in ax.spines.values()]
    ax.legend(frameon=False, loc="lower right"); fig.tight_layout()
    fig.savefig("results/pgh_feature_tests.png", dpi=150)
    print(json.dumps(pred, indent=1)); print("wrote results/pgh_feature_tests.json, .png")


if __name__ == "__main__":
    main()
