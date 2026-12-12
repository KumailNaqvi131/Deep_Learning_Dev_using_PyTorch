"""
Chapter 5 — Text Classification
Topic 1: Recurrent Neural Networks, LSTMs and GRUs

Book sections: "Recurrent Neural Networks", "Long Short-Term Memory Networks",
               "Gated Recurrent Units", "biLSTM"

An RNN reads a sequence one step at a time and carries a "hidden state"
(its memory) from step to step:
        h_t = tanh(W_x * x_t + W_h * h_(t-1) + b)

Run:
    python 01_rnn_lstm_gru_basics.py
"""

import torch
import torch.nn as nn

torch.manual_seed(0)

seq_len, batch, input_size, hidden_size = 5, 2, 3, 4
x = torch.randn(seq_len, batch, input_size)   # default layout: [seq, batch, features]

# --- 1. An RNN unrolled by hand -----------------------------------------------
rnn = nn.RNN(input_size, hidden_size)
W_ih, W_hh = rnn.weight_ih_l0, rnn.weight_hh_l0
b = rnn.bias_ih_l0 + rnn.bias_hh_l0
h = torch.zeros(batch, hidden_size)
for t in range(seq_len):                      # the SAME weights are used at every step
    h = torch.tanh(x[t] @ W_ih.T + h @ W_hh.T + b)
output, h_n = rnn(x)
print("Manual unroll final hidden state:\n", h)
print("nn.RNN final hidden state:\n", h_n[0])
print("Identical:", torch.allclose(h, h_n[0], atol=1e-6))

# --- 2. Shapes of RNN / LSTM / GRU --------------------------------------------
print("\nShapes for input [seq=5, batch=2, features=3], hidden=4:")
for name, layer in [("RNN", nn.RNN(3, 4)), ("LSTM", nn.LSTM(3, 4)), ("GRU", nn.GRU(3, 4))]:
    out, state = layer(x)
    if name == "LSTM":
        h_n, c_n = state     # LSTM has TWO states: hidden h and cell c (long-term memory)
        print(f"  {name:4s}: output {tuple(out.shape)}, h_n {tuple(h_n.shape)}, c_n {tuple(c_n.shape)}")
    else:
        print(f"  {name:4s}: output {tuple(out.shape)}, h_n {tuple(state.shape)}")
    n_params = sum(p.numel() for p in layer.parameters())
    print(f"        params = {n_params}")
print("  LSTM has 4 gates and GRU has 3, so LSTM ~ 4x and GRU ~ 3x the RNN's parameters.")

# --- 3. batch_first, stacked layers, bidirectional ------------------------
lstm = nn.LSTM(input_size=3, hidden_size=4, num_layers=2, batch_first=True, bidirectional=True)
xb = torch.randn(2, 5, 3)                       # [batch, seq, features]
out, (h_n, c_n) = lstm(xb)
print("\nbiLSTM, 2 layers, batch_first=True")
print("  output:", tuple(out.shape), "-> last dim is 2*hidden (forward + backward)")
print("  h_n   :", tuple(h_n.shape), "-> [layers*directions, batch, hidden]")
# Final representation = last layer's forward and backward hidden states
final = torch.cat([h_n[-2], h_n[-1]], dim=1)
print("  concat last fwd+bwd hidden:", tuple(final.shape))

# --- 4. Why gates? The vanishing gradient in a plain RNN ------------------
print("\nGradient reaching step 0 from the last output (longer = harder for plain RNNs):")
for name, cls in [("RNN", nn.RNN), ("LSTM", nn.LSTM)]:
    torch.manual_seed(0)
    layer = cls(8, 8)
    for L in (10, 50, 100):
        seq = torch.randn(L, 1, 8, requires_grad=True)
        out, _ = layer(seq)
        out[-1].sum().backward()
        print(f"  {name:4s} seq_len={L:3d}: |grad at step 0| = {seq.grad[0].norm():.2e}")
