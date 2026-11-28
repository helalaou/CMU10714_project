"""Graph and spatiotemporal modules (Task 6), plus count losses for the
pedestrian-crash application.

Shape conventions used throughout this file
-------------------------------------------
    N    number of nodes (sensors for METR-LA, intersections for crashes)
    L    lookback window length (time steps)
    F_s  static node features   (sidewalks, crossings, built environment)
    F_d  dynamic node features  (speeds for METR-LA; transit OTP delay, bike
                                 trips, calendar, lagged counts for crashes)
    H_*  hidden sizes

    A          normalized adjacency (N, N): a SparseTensor (a dense constant
               Tensor with requires_grad=False also works, see `propagate`)
    X_static   Tensor (N, F_s)
    X_dyn      Tensor (L, N, F_d)   <- time-major, like hw4 nn.LSTM / nn.GRU
    log_offset Tensor (N,)          <- log(#days in the target period)
"""
from typing import Optional, Tuple

import numpy as np

import needle.init as init
from needle import ops
from needle.autograd import Tensor

from .nn_basic import Dropout, Linear, Module, Parameter, ReLU, Sequential
from .nn_sequence import GRU, Sigmoid

# ---------------------------------------------------------------------------
# Propagation: the README interface  spmm(A: SparseTensor, X: Tensor) -> Tensor,
# with A of shape (n, n) and X of shape (n, d). The caller handles batching.
# Task 9 (integration): the dense placeholder is gone and the real SpMM op is
# imported directly.
# ---------------------------------------------------------------------------
from needle.ops.ops_sparse import SparseTensor, spmm


def propagate(A, X: Tensor) -> Tensor:
    """Return A @ X for a 2D X.

    A is normally a SparseTensor and goes through SpMM. A dense constant
    Tensor is also accepted and goes through MatMul. The dense path exists
    for the sparse-versus-dense comparisons in the tests and the report; the
    models never need it.
    """
    if isinstance(A, SparseTensor):
        return spmm(A, X)
    return ops.matmul(A, X)


def masked_mean(values: Tensor, mask: Optional[Tensor] = None) -> Tensor:
    """Mean of `values` over the entries where mask == 1 (all entries if None).

    The mask is data, not a graph node, so its sum is taken in NumPy.
    """
    if mask is None:
        count = float(np.prod(values.shape))
        return values.sum() / count
    count = max(float(mask.numpy().sum()), 1.0)
    return (values * mask).sum() / count


# ---------------------------------------------------------------------------
# Question 2: GraphConv
# ---------------------------------------------------------------------------
class GraphConv(Module):
    """GCN layer (Kipf & Welling, 2017):

        H' = A @ H @ W + b,     A = D^{-1/2} (A_raw + I) D^{-1/2}

    Parameters
        in_features  - size of each input node feature
        out_features - size of each output node feature
        bias         - if False, the layer will not learn an additive bias
        root_weight  - if True, add a separate linear map of each node's own
                       features:  H' = H @ W_root + A @ H @ W + b.
                       Plain GCN averages a node with its neighbors under one
                       shared weight, which blurs the node's own signal. The
                       extra term lets the layer weigh "self" and "neighbors"
                       differently (the K = 1 Chebyshev form of Defferrard et
                       al., 2016, also used by GraphSAGE). Default False.

    Variables
        weight - (in_features, out_features); init.kaiming_uniform with
                 fan_in = in_features, fan_out = out_features
        bias   - (out_features,); init.kaiming_uniform with
                 fan_in = out_features, fan_out = 1, reshaped
                 (identical to our nn.Linear)
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 device=None, dtype="float32", root_weight: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        ### BEGIN YOUR SOLUTION
        self.weight = Parameter(init.kaiming_uniform(
            fan_in=in_features, fan_out=out_features, device=device, dtype=dtype))
        self.bias = Parameter(init.kaiming_uniform(
            fan_in=out_features, fan_out=1, device=device, dtype=dtype
        ).reshape((out_features,))) if bias else None
        self.root = Parameter(init.kaiming_uniform(
            fan_in=in_features, fan_out=out_features, device=device, dtype=dtype
        )) if root_weight else None
        ### END YOUR SOLUTION

    def forward(self, A, X: Tensor) -> Tensor:
        """
        Args:
            A: (N, N) normalized adjacency (SparseTensor or dense Tensor)
            X: Tensor of shape (N, in_features) OR (N, T, in_features)
        Returns:
            Tensor of shape (N, out_features) OR (N, T, out_features)

        Hints:
          * Do X @ W first, then propagate. The SpMM then costs
            nnz(A) * out_features, and with out < in that is less work.
          * spmm takes 2D X only ("the caller handles batching"). For 3D
            input, reshape (N, T, F) -> (N*T, F) for the matmul and
            (N, T*F) for spmm. Propagation only mixes the node axis, so one
            spmm call handles every time step.
          * Broadcast the bias the same way nn.Linear does.
        """
        ### BEGIN YOUR SOLUTION
        if len(X.shape) == 2:
            out = propagate(A, ops.matmul(X, self.weight))
            out_shape = (X.shape[0], self.out_features)
            if self.root is not None:
                out = out + ops.matmul(X, self.root)
        else:
            # (N, T, F): the weight acts on the feature axis, the adjacency on the
            # node axis. Flatten time into the rows for the matmul, then into the
            # columns for the propagation, so one SpMM call covers every time step.
            N, T, _ = X.shape
            X_rows = X.reshape((N * T, self.in_features))
            XW = ops.matmul(X_rows, self.weight)
            out = propagate(A, XW.reshape((N, T * self.out_features)))
            out_shape = (N, T, self.out_features)
            out = out.reshape(out_shape)
            if self.root is not None:
                out = out + ops.matmul(X_rows, self.root).reshape(out_shape)
        if self.bias is not None:
            bias_shape = (1,) * (len(out_shape) - 1) + (self.out_features,)
            out = out + self.bias.reshape(bias_shape).broadcast_to(out_shape)
        return out
        ### END YOUR SOLUTION


class GCNBlock(Module):
    """GraphConv -> ReLU -> Dropout, plus a residual connection when
    in_features == out_features:

        out = Dropout(ReLU(GraphConv(A, X))) (+ X if dims match)

    Works on 2D (N, F) and 3D (N, T, F) inputs, like GraphConv.
    """

    def __init__(self, in_features: int, out_features: int, dropout: float = 0.2,
                 device=None, dtype="float32"):
        super().__init__()
        ### BEGIN YOUR SOLUTION
        self.conv = GraphConv(in_features, out_features, device=device, dtype=dtype)
        self.relu = ReLU()
        self.dropout = Dropout(dropout)
        self.residual = in_features == out_features
        ### END YOUR SOLUTION

    def forward(self, A, X: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        out = self.dropout(self.relu(self.conv(A, X)))
        return out + X if self.residual else out
        ### END YOUR SOLUTION


# ---------------------------------------------------------------------------
# Question 3: encoders
# ---------------------------------------------------------------------------
class StaticEncoder(Module):
    """Encodes slowly-changing infrastructure and context features.

        H0 = ReLU(Linear(F_s -> H_s)(X_static))
        H  = GCNBlock^{num_layers}(A, H0)                     # (N, H_s)

    With num_layers=2 each intersection sees sidewalk and crossing context up
    to 2 hops away (about one block in each direction).
    """

    def __init__(self, in_features: int, hidden: int = 32, num_layers: int = 2,
                 dropout: float = 0.2, device=None, dtype="float32"):
        super().__init__()
        ### BEGIN YOUR SOLUTION
        self.input = Sequential(Linear(in_features, hidden, device=device, dtype=dtype), ReLU())
        self.blocks = [
            GCNBlock(hidden, hidden, dropout=dropout, device=device, dtype=dtype)
            for _ in range(num_layers)
        ]
        ### END YOUR SOLUTION

    def forward(self, A, X_static: Tensor) -> Tensor:
        """X_static: (N, F_s) -> (N, hidden)"""
        ### BEGIN YOUR SOLUTION
        H = self.input(X_static)
        for block in self.blocks:
            H = block(A, H)
        return H
        ### END YOUR SOLUTION


class STEncoder(Module):
    """T-GCN-style spatiotemporal encoder (Zhao et al., 2019). This is the
    Task 6 "graph convolution, GRU over time" core, shared by the METR-LA
    model and the crash model:

        Z_t = ReLU(GraphConv(F_d -> H_d)(A, X_dyn[t]))     for t = 1..L
        _, h_n = GRU(H_d -> H_d, num_gru_layers)(Z_1..Z_L)  # batch = N nodes
        return h_n[-1]                                      # (N, H_d)

    The GraphConv weights are shared across time steps. For crashes, the conv
    spreads transit-delay and bike-trip signals from nodes that have a stop or
    station to the nodes around them, so every intersection gets a signal.
    """

    def __init__(self, in_features: int, hidden: int = 32, num_gru_layers: int = 1,
                 dropout: float = 0.2, device=None, dtype="float32",
                 root_weight: bool = False):
        super().__init__()
        ### BEGIN YOUR SOLUTION
        self.hidden = hidden
        self.conv = GraphConv(in_features, hidden, device=device, dtype=dtype,
                              root_weight=root_weight)
        self.relu = ReLU()
        self.dropout = Dropout(dropout)
        self.gru = GRU(hidden, hidden, num_layers=num_gru_layers, device=device, dtype=dtype)
        ### END YOUR SOLUTION

    def forward(self, A, X_dyn: Tensor) -> Tensor:
        """
        X_dyn: (L, N, F_d) -> (N, hidden)

        Hints:
          * GraphConv is node-major and GRU is time-major:
            ops.transpose(X_dyn, (0, 1)) gives (N, L, F_d); conv; transpose
            back to (L, N, H_d) for the GRU.
          * Take the last layer of h_n with ops.split(h_n, 0)[-1].
        """
        ### BEGIN YOUR SOLUTION
        # GraphConv is node-major (N, L, F); the GRU is time-major (L, N, H)
        # and treats the N nodes as its batch.
        Z = self.conv(A, ops.transpose(X_dyn, (0, 1)))            # (N, L, H)
        Z = self.dropout(self.relu(Z))
        _, h_n = self.gru(ops.transpose(Z, (0, 1)))               # (layers, N, H)
        return ops.split(h_n, 0)[-1]                              # (N, H)
        ### END YOUR SOLUTION


# ---------------------------------------------------------------------------
# Question 5: models
# ---------------------------------------------------------------------------
class SpeedSTGNN(Module):
    """METR-LA benchmark model (Task 8): STEncoder plus a linear head that
    predicts the next `horizon` speeds for every sensor.

        h   = STEncoder(A, X_dyn)                 (N, H_d)
        out = Linear(H_d -> horizon)(h)           (N, horizon)

    Train with an L1 / MAE loss on standardized speeds, masking zeros
    (missing readings) as is standard for METR-LA.
    """

    def __init__(self, in_features: int, hidden: int = 64, horizon: int = 12,
                 num_gru_layers: int = 1, dropout: float = 0.0,
                 device=None, dtype="float32", root_weight: bool = False):
        super().__init__()
        ### BEGIN YOUR SOLUTION
        self.encoder = STEncoder(in_features, hidden=hidden, num_gru_layers=num_gru_layers,
                                 dropout=dropout, device=device, dtype=dtype,
                                 root_weight=root_weight)
        self.head = Linear(hidden, horizon, device=device, dtype=dtype)
        ### END YOUR SOLUTION

    def forward(self, A, X_dyn: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        return self.head(self.encoder(A, X_dyn))
        ### END YOUR SOLUTION


class CrashSTGNN(Module):
    """Sidewalk application: static + dynamic graph encoders with a
    two-target count head.

        h_s = StaticEncoder(A, X_static)                           (N, H_s)
        h_d = STEncoder(A, X_dyn)                                  (N, H_d)
        h   = ReLU(Linear(H_s + H_d -> H)(concat[h_s, h_d]))       (N, H)
        h   = GCNBlock^{fusion_layers}(A, h)                       (N, H)
        eta = Linear(H -> 1)(h),   s = Linear(H -> 1)(h)           (N,), (N,)

        log lambda_all = eta + log_offset         # all pedestrian crashes
        log lambda_ksi = log lambda_all + log sigmoid(s)
                       = log lambda_all - log(1 + exp(-s))
                                                  # killed or seriously injured

    lambda_ksi <= lambda_all by construction, so the rare severe target
    borrows strength from the larger all-crash signal. Fatalities alone are
    too rare at the intersection-month level to fit a separate head well.

    Head bias initialization (important for rare events):
        eta_head.bias = log(train mean crashes per node per day)
        s_head.bias   = logit(train KSI share of crashes)
    Pass these as init_log_rate and init_ksi_logit. Without it the model
    spends its first epochs learning the base rate, and exp(eta) can blow up.
    Build the bias on the right device, e.g.
        Parameter(init.ones(1, device=device, dtype=dtype) * init_log_rate)
    (ndl.Tensor(np_array) with device=None lands on cpu_numpy, while
    init.* defaults to cpu, and matmul across the two fails.)

    Optional view: concat[h_s, h_d] -> Linear is equivalent to
    eta = a(h_s) + b(h_d). You can read a() as a learned "site exposure"
    term and b() as dynamic variation, but with no pedestrian counts the
    split is not identifiable. Report it as an ablation, not as risk per
    pedestrian.
    """

    def __init__(self, static_features: int, dynamic_features: int,
                 static_hidden: int = 32, dynamic_hidden: int = 32, hidden: int = 64,
                 static_layers: int = 2, fusion_layers: int = 1, dropout: float = 0.2,
                 init_log_rate: Optional[float] = None,
                 init_ksi_logit: Optional[float] = None,
                 device=None, dtype="float32"):
        super().__init__()
        ### BEGIN YOUR SOLUTION
        self.static_encoder = StaticEncoder(static_features, hidden=static_hidden,
                                            num_layers=static_layers, dropout=dropout,
                                            device=device, dtype=dtype)
        self.dynamic_encoder = STEncoder(dynamic_features, hidden=dynamic_hidden,
                                         dropout=dropout, device=device, dtype=dtype)
        # Linear(concat[h_s, h_d]) written as Linear(h_s) + Linear(h_d): the same
        # layer, without needing a concat op. One bias is enough for the sum.
        self.fuse_static = Linear(static_hidden, hidden, device=device, dtype=dtype)
        self.fuse_dynamic = Linear(dynamic_hidden, hidden, bias=False, device=device, dtype=dtype)
        self.relu = ReLU()
        self.fusion_blocks = [
            GCNBlock(hidden, hidden, dropout=dropout, device=device, dtype=dtype)
            for _ in range(fusion_layers)
        ]
        self.eta_head = Linear(hidden, 1, device=device, dtype=dtype)
        self.s_head = Linear(hidden, 1, device=device, dtype=dtype)
        # Start both heads at the training base rates (see the class docstring).
        if init_log_rate is not None:
            self.eta_head.bias = Parameter(
                init.ones(1, device=device, dtype=dtype) * float(init_log_rate))
        if init_ksi_logit is not None:
            self.s_head.bias = Parameter(
                init.ones(1, device=device, dtype=dtype) * float(init_ksi_logit))
        ### END YOUR SOLUTION

    def forward(self, A, X_static: Tensor, X_dyn: Tensor,
                log_offset: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Returns:
            log_rate_all: Tensor (N,)
            log_rate_ksi: Tensor (N,)

        Hints:
          * needle has no concat op. Either ops.stack([h_s, h_d], 1) when
            H_s == H_d and reshape to (N, H_s + H_d), or avoid concat with
            Linear(h_s) + Linear(h_d) (mathematically the same layer).
          * log_offset is data: build it with requires_grad=False.
        """
        ### BEGIN YOUR SOLUTION
        N = X_static.shape[0]
        h_s = self.static_encoder(A, X_static)
        h_d = self.dynamic_encoder(A, X_dyn)
        h = self.relu(self.fuse_static(h_s) + self.fuse_dynamic(h_d))
        for block in self.fusion_blocks:
            h = block(A, h)
        eta = self.eta_head(h).reshape((N,))
        s = self.s_head(h).reshape((N,))
        log_rate_all = eta + log_offset
        # log sigmoid(s) = -log(1 + exp(-s)) <= 0, so lambda_ksi <= lambda_all
        log_rate_ksi = log_rate_all - ops.log(ops.exp(-s) + 1)
        return log_rate_all, log_rate_ksi
        ### END YOUR SOLUTION


# ---------------------------------------------------------------------------
# Question 4: count likelihoods
# ---------------------------------------------------------------------------
class PoissonNLLLoss(Module):
    """Poisson negative log-likelihood with log-rate input:

        loss = sum_i mask_i * ( exp(eta_i) - y_i * eta_i )  /  sum_i mask_i

    log(y!) does not depend on the parameters and is dropped.

    forward(log_rate, y, mask=None)
        log_rate: Tensor (N,)   y: Tensor (N,) counts   mask: Tensor (N,) {0,1}
    """

    def forward(self, log_rate: Tensor, y: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        ### BEGIN YOUR SOLUTION
        return masked_mean(ops.exp(log_rate) - y * log_rate, mask)
        ### END YOUR SOLUTION


class NegBinNLLLoss(Module):
    """Negative binomial NLL with mean mu = exp(eta) and FIXED dispersion r
    (Var = mu + mu^2 / r). Tune r on validation, e.g. r in {0.5, 1, 2, 5}.

    With r fixed, lgamma(y + r) - lgamma(r) - lgamma(y + 1) is constant in the
    parameters, so needle needs no lgamma op:

        nll_i = (r + y_i) * log(r + exp(eta_i)) - y_i * eta_i - r * log(r)

    Reduce with the same masked mean as PoissonNLLLoss.
    """

    def __init__(self, r: float = 1.0):
        super().__init__()
        self.r = r

    def forward(self, log_rate: Tensor, y: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        ### BEGIN YOUR SOLUTION
        r = self.r
        nll = (y + r) * ops.log(ops.exp(log_rate) + r) - y * log_rate - r * np.log(r)
        return masked_mean(nll, mask)
        ### END YOUR SOLUTION
