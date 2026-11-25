"""The module.
"""
from typing import List
from needle.autograd import Tensor
from needle import ops
import needle.init as init
import numpy as np
from .nn_basic import Parameter, Module


class Sigmoid(Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: Tensor) -> Tensor:
        ### BEGIN YOUR SOLUTION
        return ops.power_scalar(ops.add_scalar(ops.exp(-x), 1), -1)
        ### END YOUR SOLUTION

class RNNCell(Module):
    def __init__(self, input_size, hidden_size, bias=True, nonlinearity='tanh', device=None, dtype="float32"):
        """
        Applies an RNN cell with tanh or ReLU nonlinearity.

        Parameters:
        input_size: The number of expected features in the input X
        hidden_size: The number of features in the hidden state h
        bias: If False, then the layer does not use bias weights
        nonlinearity: The non-linearity to use. Can be either 'tanh' or 'relu'.

        Variables:
        W_ih: The learnable input-hidden weights of shape (input_size, hidden_size).
        W_hh: The learnable hidden-hidden weights of shape (hidden_size, hidden_size).
        bias_ih: The learnable input-hidden bias of shape (hidden_size,).
        bias_hh: The learnable hidden-hidden bias of shape (hidden_size,).

        Weights and biases are initialized from U(-sqrt(k), sqrt(k)) where k = 1/hidden_size
        """
        super().__init__()
        ### BEGIN YOUR SOLUTION
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.nonlinearity = nonlinearity
        self.device = device
        self.dtype = dtype

        interval_bound = 1 / (hidden_size ** (1/2))
        self.W_ih = Parameter(init.rand(
                input_size, hidden_size,
                low=-interval_bound, high=interval_bound,
                device=device, dtype=dtype
            ))
        self.W_hh = Parameter(init.rand(
                hidden_size, hidden_size,
                low=-interval_bound, high=interval_bound,
                device=device, dtype=dtype
            ))
        self.bias_ih = Parameter(init.rand(
                hidden_size,
                low=-interval_bound, high=interval_bound,
                device=device, dtype=dtype
            )) if bias else None
        self.bias_hh = Parameter(init.rand(
                hidden_size,
                low=-interval_bound, high=interval_bound,
                device=device, dtype=dtype
            )) if bias else None
        ### END YOUR SOLUTION

    def forward(self, X, h=None):
        """
        Inputs:
        X of shape (bs, input_size): Tensor containing input features
        h of shape (bs, hidden_size): Tensor containing the initial hidden state
            for each element in the batch. Defaults to zero if not provided.

        Outputs:
        h' of shape (bs, hidden_size): Tensor contianing the next hidden state
            for each element in the batch.
        """
        ### BEGIN YOUR SOLUTION
        h = h if (h is not None) else init.zeros(X.shape[0], self.hidden_size, device=X.device, dtype=X.dtype)
        next_h = ops.matmul(X, self.W_ih) + ops.matmul(h, self.W_hh)
        if self.bias_ih is not None:
            next_h += self.bias_ih.reshape((1, self.hidden_size)).broadcast_to(h.shape)
        if self.bias_hh is not None:
            next_h += self.bias_hh.reshape((1, self.hidden_size)).broadcast_to(h.shape)
        next_h = ops.relu(next_h) if self.nonlinearity.lower() == "relu" else ops.tanh(next_h)  # apply the activation
        return next_h
        ### END YOUR SOLUTION


class RNN(Module):
    def __init__(self, input_size, hidden_size, num_layers=1, bias=True, nonlinearity='tanh', device=None, dtype="float32"):
        """
        Applies a multi-layer RNN with tanh or ReLU non-linearity to an input sequence.

        Parameters:
        input_size - The number of expected features in the input x
        hidden_size - The number of features in the hidden state h
        num_layers - Number of recurrent layers.
        nonlinearity - The non-linearity to use. Can be either 'tanh' or 'relu'.
        bias - If False, then the layer does not use bias weights.

        Variables:
        rnn_cells[k].W_ih: The learnable input-hidden weights of the k-th layer,
            of shape (input_size, hidden_size) for k=0. Otherwise the shape is
            (hidden_size, hidden_size).
        rnn_cells[k].W_hh: The learnable hidden-hidden weights of the k-th layer,
            of shape (hidden_size, hidden_size).
        rnn_cells[k].bias_ih: The learnable input-hidden bias of the k-th layer,
            of shape (hidden_size,).
        rnn_cells[k].bias_hh: The learnable hidden-hidden bias of the k-th layer,
            of shape (hidden_size,).
        """
        super().__init__()
        ### BEGIN YOUR SOLUTION
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        rnn_cells_as_list = []
        for k in range(num_layers):
            current_cell = RNNCell(
                input_size=(input_size if k==0 else hidden_size),
                hidden_size=hidden_size,
                bias=bias,
                nonlinearity=nonlinearity,
                device=device,
                dtype=dtype
            )
            rnn_cells_as_list.append(current_cell)
        self.rnn_cells = rnn_cells_as_list
        ### END YOUR SOLUTION

    def forward(self, X, h0=None):
        """
        Inputs:
        X of shape (seq_len, bs, input_size) containing the features of the input sequence.
        h_0 of shape (num_layers, bs, hidden_size) containing the initial
            hidden state for each element in the batch. Defaults to zeros if not provided.

        Outputs
        output of shape (seq_len, bs, hidden_size) containing the output features
            (h_t) from the last layer of the RNN, for each t.
        h_n of shape (num_layers, bs, hidden_size) containing the final hidden state for each element in the batch.
        """
        ### BEGIN YOUR SOLUTION
        output_slices = list(ops.split(X, 0))  # Unpack X into timesteps
        h = h0 if (h0 is not None) else init.zeros(self.num_layers, X.shape[1], self.hidden_size, device=X.device, dtype=X.dtype)
        hidden_states_slices = list(ops.split(h, 0))  # Split into layers
        layer = 0
        while layer < self.num_layers:
            timestep = 0
            while timestep < len(output_slices):  # indexing vs GPU kernel?
                hidden_states_slices[layer] = self.rnn_cells[layer](
                    X=output_slices[timestep], h=hidden_states_slices[layer]
                )
                output_slices[timestep] = hidden_states_slices[layer]
                timestep += 1
            layer += 1
        hidden_states = ops.stack(hidden_states_slices, 0)
        output = ops.stack(output_slices, 0)
        return (output, hidden_states)
        ### END YOUR SOLUTION


class LSTMCell(Module):
    def __init__(self, input_size, hidden_size, bias=True, device=None, dtype="float32"):
        """
        A long short-term memory (LSTM) cell.

        Parameters:
        input_size - The number of expected features in the input X
        hidden_size - The number of features in the hidden state h
        bias - If False, then the layer does not use bias weights

        Variables:
        W_ih - The learnable input-hidden weights, of shape (input_size, 4*hidden_size).
        W_hh - The learnable hidden-hidden weights, of shape (hidden_size, 4*hidden_size).
        bias_ih - The learnable input-hidden bias, of shape (4*hidden_size,).
        bias_hh - The learnable hidden-hidden bias, of shape (4*hidden_size,).

        Weights and biases are initialized from U(-sqrt(k), sqrt(k)) where k = 1/hidden_size
        """
        super().__init__()
        ### BEGIN YOUR SOLUTION
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.device = device
        self.dtype = dtype
        self.sigmoid_activation = Sigmoid()

        interval_bound = 1 / (hidden_size ** (1/2))
        self.W_ih = Parameter(init.rand(
                input_size, 4*hidden_size,
                low=-interval_bound, high=interval_bound,
                device=device, dtype=dtype
            ))
        self.W_hh = Parameter(init.rand(
                hidden_size, 4*hidden_size,
                low=-interval_bound, high=interval_bound,
                device=device, dtype=dtype
            ))
        self.bias_ih = Parameter(init.rand(
                4*hidden_size,
                low=-interval_bound, high=interval_bound,
                device=device, dtype=dtype
            )) if bias else None
        self.bias_hh = Parameter(init.rand(
                4*hidden_size,
                low=-interval_bound, high=interval_bound,
                device=device, dtype=dtype
            )) if bias else None
        ### END YOUR SOLUTION


    def forward(self, X, h=None):
        """
        Inputs: X, h
        X of shape (batch, input_size): Tensor containing input features
        h, tuple of (h0, c0), with
            h0 of shape (bs, hidden_size): Tensor containing the initial hidden state
                for each element in the batch. Defaults to zero if not provided.
            c0 of shape (bs, hidden_size): Tensor containing the initial cell state
                for each element in the batch. Defaults to zero if not provided.

        Outputs: (h', c')
        h' of shape (bs, hidden_size): Tensor containing the next hidden state for each
            element in the batch.
        c' of shape (bs, hidden_size): Tensor containing the next cell state for each
            element in the batch.
        """
        ### BEGIN YOUR SOLUTION
        # Setup
        bs = X.shape[0]
        h = h if (h is not None) else (
            init.zeros(bs, self.hidden_size, device=X.device, dtype=X.dtype),  # h0
            init.zeros(bs, self.hidden_size, device=X.device, dtype=X.dtype)  # c0
        )
        h0, c0 = h
        
        # Pre-activation
        pre_act = ops.matmul(X, self.W_ih) + ops.matmul(h0, self.W_hh)
        if self.bias_ih is not None:
            pre_act += self.bias_ih.reshape((1, 4*self.hidden_size)) \
                .broadcast_to((bs, 4*self.hidden_size))
        if self.bias_hh is not None:
            pre_act += self.bias_hh.reshape((1, 4*self.hidden_size)). \
                broadcast_to((bs, 4*self.hidden_size))
        
        # Gates (input, forget, cell (g), output)
        gates_raw = list(ops.split(pre_act.reshape((bs, 4, self.hidden_size)), 1))
        i, f, g, o = gates_raw

        # Activation
        i = self.sigmoid_activation(i)
        f = self.sigmoid_activation(f)
        g = ops.tanh(g)
        o = self.sigmoid_activation(o)

        # Result
        next_c = f * c0 + i * g
        next_h = o * ops.tanh(next_c)
        return (next_h, next_c)
        ### END YOUR SOLUTION


class LSTM(Module):
    def __init__(self, input_size, hidden_size, num_layers=1, bias=True, device=None, dtype="float32"):
        super().__init__()
        """
        Applies a multi-layer long short-term memory (LSTM) RNN to an input sequence.

        Parameters:
        input_size - The number of expected features in the input x
        hidden_size - The number of features in the hidden state h
        num_layers - Number of recurrent layers.
        bias - If False, then the layer does not use bias weights.

        Variables:
        lstm_cells[k].W_ih: The learnable input-hidden weights of the k-th layer,
            of shape (input_size, 4*hidden_size) for k=0. Otherwise the shape is
            (hidden_size, 4*hidden_size).
        lstm_cells[k].W_hh: The learnable hidden-hidden weights of the k-th layer,
            of shape (hidden_size, 4*hidden_size).
        lstm_cells[k].bias_ih: The learnable input-hidden bias of the k-th layer,
            of shape (4*hidden_size,).
        lstm_cells[k].bias_hh: The learnable hidden-hidden bias of the k-th layer,
            of shape (4*hidden_size,).
        """
        ### BEGIN YOUR SOLUTION
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        lstm_cells_as_list = []
        for k in range(num_layers):
            current_cell = LSTMCell(
                input_size=(input_size if k==0 else hidden_size),
                hidden_size=hidden_size,
                bias=bias,
                device=device,
                dtype=dtype
            )
            lstm_cells_as_list.append(current_cell)
        self.lstm_cells = lstm_cells_as_list
        ### END YOUR SOLUTION

    def forward(self, X, h=None):
        """
        Inputs: X, h
        X of shape (seq_len, bs, input_size) containing the features of the input sequence.
        h, tuple of (h0, c0) with
            h_0 of shape (num_layers, bs, hidden_size) containing the initial
                hidden state for each element in the batch. Defaults to zeros if not provided.
            c0 of shape (num_layers, bs, hidden_size) containing the initial
                hidden cell state for each element in the batch. Defaults to zeros if not provided.

        Outputs: (output, (h_n, c_n))
        output of shape (seq_len, bs, hidden_size) containing the output features
            (h_t) from the last layer of the LSTM, for each t.
        tuple of (h_n, c_n) with
            h_n of shape (num_layers, bs, hidden_size) containing the final hidden state for each element in the batch.
            h_n of shape (num_layers, bs, hidden_size) containing the final hidden cell state for each element in the batch.
        """
        ### BEGIN YOUR SOLUTION
        output_slices = list(ops.split(X, 0))  # Unpack X into timesteps

        bs = X.shape[1]
        h = h if (h is not None) else (
            init.zeros(self.num_layers, bs, self.hidden_size, device=X.device, dtype=X.dtype),  # h0
            init.zeros(self.num_layers, bs, self.hidden_size, device=X.device, dtype=X.dtype)  # c0
        )
        h0, c0 = h

        hidden_states_slices = list(ops.split(h0, 0))  # Split into layers
        hidden_cell_states_slices = list(ops.split(c0, 0))
        layer = 0
        while layer < self.num_layers:
            timestep = 0
            while timestep < len(output_slices):  # indexing vs GPU kernel?
                hidden_states_slices[layer], hidden_cell_states_slices[layer] = self.lstm_cells[layer](
                    X=output_slices[timestep], h=(hidden_states_slices[layer], hidden_cell_states_slices[layer])
                )
                output_slices[timestep] = hidden_states_slices[layer]
                timestep += 1
            layer += 1
        hidden_states = ops.stack(hidden_states_slices, 0)
        hidden_cell_states = ops.stack(hidden_cell_states_slices, 0)
        output = ops.stack(output_slices, 0)
        return (output, (hidden_states, hidden_cell_states))
        ### END YOUR SOLUTION

class Embedding(Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype="float32"):
        super().__init__()
        """
        Maps one-hot word vectors from a dictionary of fixed size to embeddings.

        Parameters:
        num_embeddings (int) - Size of the dictionary
        embedding_dim (int) - The size of each embedding vector

        Variables:
        weight - The learnable weights of shape (num_embeddings, embedding_dim)
            initialized from N(0, 1).
        """
        ### BEGIN YOUR SOLUTION
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = Parameter(init.randn(
            num_embeddings, embedding_dim, 
            device=device, dtype=dtype
        ))
        ### END YOUR SOLUTION

    def forward(self, x: Tensor) -> Tensor:
        """
        Maps word indices to one-hot vectors, and projects to embedding vectors

        Input:
        x of shape (seq_len, bs)

        Output:
        output of shape (seq_len, bs, embedding_dim)
        """
        ### BEGIN YOUR SOLUTION
        seq_len, bs = x.shape
        current_one_hot = init.one_hot(n=self.num_embeddings, i=x, device=x.device, dtype=x.dtype)
        current_embedding = ops.reshape(current_one_hot, (seq_len*bs, self.num_embeddings)) \
                            .matmul(self.weight) \
                            .reshape((seq_len, bs, self.embedding_dim))
        return current_embedding
        ### END YOUR SOLUTION

# ---------------------------------------------------------------------------
# Task 5 / Question 1: GRU (appended for the final project)
# ---------------------------------------------------------------------------
class GRUCell(Module):
    def __init__(self, input_size, hidden_size, bias=True, device=None, dtype="float32"):
        """
        A gated recurrent unit (GRU) cell, matching torch.nn.GRUCell.

            r  = sigmoid(X W_ir + b_ir + h W_hr + b_hr)
            z  = sigmoid(X W_iz + b_iz + h W_hz + b_hz)
            n  = tanh(X W_in + b_in + r * (h W_hn + b_hn))
            h' = (1 - z) * n + z * h

        Parameters:
        input_size: The number of expected features in the input X
        hidden_size: The number of features in the hidden state h
        bias: If False, then the layer does not use bias weights

        Variables:
        W_ih - The learnable input-hidden weights, of shape (input_size, 3*hidden_size),
            gates stacked in the order (r, z, n).
        W_hh - The learnable hidden-hidden weights, of shape (hidden_size, 3*hidden_size).
        bias_ih - The learnable input-hidden bias, of shape (3*hidden_size,).
        bias_hh - The learnable hidden-hidden bias, of shape (3*hidden_size,).

        Weights and biases are initialized from U(-sqrt(k), sqrt(k)) where k = 1/hidden_size

        Note: b_hn sits inside r * (...), so you cannot fold bias_ih and
        bias_hh into one bias as you could for the LSTM.
        """
        super().__init__()
        ### BEGIN YOUR SOLUTION
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.device = device
        self.dtype = dtype
        self.sigmoid_activation = Sigmoid()

        interval_bound = 1 / (hidden_size ** (1/2))
        self.W_ih = Parameter(init.rand(
                input_size, 3*hidden_size,
                low=-interval_bound, high=interval_bound,
                device=device, dtype=dtype
            ))
        self.W_hh = Parameter(init.rand(
                hidden_size, 3*hidden_size,
                low=-interval_bound, high=interval_bound,
                device=device, dtype=dtype
            ))
        self.bias_ih = Parameter(init.rand(
                3*hidden_size,
                low=-interval_bound, high=interval_bound,
                device=device, dtype=dtype
            )) if bias else None
        self.bias_hh = Parameter(init.rand(
                3*hidden_size,
                low=-interval_bound, high=interval_bound,
                device=device, dtype=dtype
            )) if bias else None
        ### END YOUR SOLUTION

    def forward(self, X, h=None):
        """
        Inputs:
        X of shape (bs, input_size): Tensor containing input features
        h of shape (bs, hidden_size): Tensor containing the initial hidden
            state for each element in the batch. Defaults to zero if not provided.

        Outputs:
        h' of shape (bs, hidden_size): Tensor containing the next hidden state
            for each element in the batch.

        Hint: compute X @ W_ih and h @ W_hh once each, then ops.split /
        reshape the 3*hidden_size axis into the three gates, as you did for
        the LSTM's four gates.
        """
        ### BEGIN YOUR SOLUTION
        # Setup
        bs = X.shape[0]
        h = h if (h is not None) else init.zeros(bs, self.hidden_size, device=X.device, dtype=X.dtype)
        
        # Pre-activation
        pre_act_x = ops.matmul(X, self.W_ih)
        pre_act_h = ops.matmul(h, self.W_hh)
        if self.bias_ih is not None:
            pre_act_x += self.bias_ih.reshape((1, 3*self.hidden_size)) \
                .broadcast_to((bs, 3*self.hidden_size))
        if self.bias_hh is not None:
            pre_act_h += self.bias_hh.reshape((1, 3*self.hidden_size)). \
                broadcast_to((bs, 3*self.hidden_size))
        
        # Gates (r, z, n) and activation
        x_r, x_z, x_n = ops.split(pre_act_x.reshape((bs, 3, self.hidden_size)), 1)
        h_r, h_z, h_n = ops.split(pre_act_h.reshape((bs, 3, self.hidden_size)), 1)
        r = self.sigmoid_activation(x_r + h_r)
        z = self.sigmoid_activation(x_z + h_z)
        n = ops.tanh(x_n + r * h_n)   # all (bs, hidden_size)
        
        # Result
        next_h = (init.ones(*z.shape, device=X.device, dtype=X.dtype) - z) * n + z * h
        return next_h
        ### END YOUR SOLUTION


class GRU(Module):
    def __init__(self, input_size, hidden_size, num_layers=1, bias=True, device=None, dtype="float32"):
        super().__init__()
        """
        Applies a multi-layer GRU to an input sequence.

        Parameters:
        input_size - The number of expected features in the input x
        hidden_size - The number of features in the hidden state h
        num_layers - Number of recurrent layers.
        bias - If False, then the layer does not use bias weights.

        Variables:
        gru_cells[k].W_ih: of shape (input_size, 3*hidden_size) for k=0,
            otherwise (hidden_size, 3*hidden_size).
        gru_cells[k].W_hh: of shape (hidden_size, 3*hidden_size).
        gru_cells[k].bias_ih: of shape (3*hidden_size,).
        gru_cells[k].bias_hh: of shape (3*hidden_size,).
        """
        ### BEGIN YOUR SOLUTION
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        gru_cells_as_list = []
        for k in range(num_layers):
            current_cell = GRUCell(
                input_size=(input_size if k==0 else hidden_size),
                hidden_size=hidden_size,
                bias=bias,
                device=device,
                dtype=dtype
            )
            gru_cells_as_list.append(current_cell)
        self.gru_cells = gru_cells_as_list
        ### END YOUR SOLUTION

    def forward(self, X, h0=None):
        """
        Inputs:
        X of shape (seq_len, bs, input_size) containing the features of the input sequence.
        h0 of shape (num_layers, bs, hidden_size) containing the initial
            hidden state for each element in the batch. Defaults to zeros if not provided.

        Outputs:
        output of shape (seq_len, bs, hidden_size) containing the output features
            (h_t) from the last layer of the GRU, for each t.
        h_n of shape (num_layers, bs, hidden_size) containing the final hidden state for each element in the batch.

        Same structure as your RNN.forward: split X over time, loop layers,
        ops.stack the outputs back together.
        """
        ### BEGIN YOUR SOLUTION
        seq_len, bs, _ = X.shape
        h0 = h0 if (h0 is not None) else init.zeros(self.num_layers, bs, self.hidden_size, device=X.device, dtype=X.dtype)

        output_slices = list(ops.split(X, 0))  # timesteps
        hidden_states_slices = list(ops.split(h0, 0))  # layers
        layer = 0
        while layer < self.num_layers:
            timestep = 0
            while timestep < len(output_slices):  # indexing vs GPU kernel?
                hidden_states_slices[layer] = self.gru_cells[layer](
                    X=output_slices[timestep], h=hidden_states_slices[layer]
                )
                output_slices[timestep] = hidden_states_slices[layer]
                timestep += 1
            layer += 1
        h_n = ops.stack(hidden_states_slices, 0)
        output = ops.stack(output_slices, 0)
        return (output, h_n)
        ### END YOUR SOLUTION
