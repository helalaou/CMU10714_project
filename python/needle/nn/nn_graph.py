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

    A          normalized adjacency (N, N): a SparseTensor once Task 3 merges,
               a dense constant Tensor (requires_grad=False) until then
    X_static   Tensor (N, F_s)
    X_dyn      Tensor (L, N, F_d)   <- time-major, like hw4 nn.LSTM / nn.GRU
    log_offset Tensor (N,)          <- log(#days in the target period)
"""
from typing import Optional, Tuple

import numpy as np

import needle.init as init
from needle import ops
from needle.autograd import Tensor

from .nn_basic import Dropout, Linear, Module, Parameter, ReLU, Sequential, Residual
from .nn_sequence import GRU, Sigmoid

# ---------------------------------------------------------------------------
# spmm: the README interface  spmm(A: SparseTensor, X: Tensor) -> Tensor,
# with A of shape (n, n) and X of shape (n, d). The caller handles batching.
# Until Task 3 merges, fall back to a dense placeholder with the same
# signature. Integration (Task 9) is deleting the except branch.
# ---------------------------------------------------------------------------
try:
    from needle.ops.ops_sparse import spmm  # Hamza, Task 3
except ImportError:
    def spmm(A: Tensor, X: Tensor) -> Tensor:
        """Dense placeholder. A is a constant (n, n) Tensor."""
        return ops.matmul(A, X)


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

    Variables
        weight - (in_features, out_features); init.kaiming_uniform with
                 fan_in = in_features, fan_out = out_features
        bias   - (out_features,); init.kaiming_uniform with
                 fan_in = out_features, fan_out = 1, reshaped
                 (identical to our nn.Linear)
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 device=None, dtype="float32"):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        ### BEGIN YOUR SOLUTION
        self.weight = Parameter(init.kaiming_uniform(
                fan_in=in_features, fan_out=out_features,
                shape=(in_features, out_features),
                device=device, dtype=dtype
            ))
        self.bias = Parameter(init.kaiming_uniform(
                fan_in=out_features, fan_out=1,
                shape=(out_features, 1),
                device=device, dtype=dtype
            ).reshape((self.out_features,))) if bias else None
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
        if len(X.shape) == 3:  # handle batching / 3D
            N, T, F = X.shape
            weight_term = X.reshape((N*T, F)).matmul(self.weight).reshape((N, T*self.out_features))  # mix the features
            out = spmm(A, weight_term).reshape((N, T, self.out_features)) # propagate and mix the nodes
                # that is, each node's row becomes a weighted sum of its neighbors' rows
        else:
            weight_term = X.matmul(self.weight)
            out = spmm(A, weight_term)
        
        if self.bias is not None:
            out = out + self.bias.reshape(
                (1,) * (len(out.shape) - 1) + (self.out_features,)
            ).broadcast_to(out.shape)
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
        self.graph_conv_layer = GraphConv(  # where to put bias parameter?
            in_features=in_features,
            out_features=out_features,
            device=device,
            dtype=dtype
        )
        self.relu_layer = ReLU()
        self.dropout_layer = Dropout(p=dropout)
        self.residual = (in_features == out_features)
        ### END YOUR SOLUTION

    def forward(self, A, X: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        out = self.dropout(self.relu(self.conv(A, X)))
        if self.residual:
            out = out + X
        return out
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
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def forward(self, A, X_static: Tensor) -> Tensor:
        """X_static: (N, F_s) -> (N, hidden)"""
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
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
                 dropout: float = 0.2, device=None, dtype="float32"):
        super().__init__()
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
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
        raise NotImplementedError()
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
                 device=None, dtype="float32"):
        super().__init__()
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
        ### END YOUR SOLUTION

    def forward(self, A, X_dyn: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        raise NotImplementedError()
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
        raise NotImplementedError()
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
        raise NotImplementedError()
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
        raise NotImplementedError()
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
        raise NotImplementedError()
        ### END YOUR SOLUTION
