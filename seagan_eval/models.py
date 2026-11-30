"""Network definitions of the eight learned models.

Graph models
    SEAGAN       GAT-U-Net (two pooling levels) with the consistency gate in all six attention layers
    GAT-U-Net    the same network without the gate
    GAT + gate   two gated attention layers on the kNN graph
    GAT          the same two layers without the gate
    GraphSAGE    two GraphSAGE layers, points only (no edge input)
Sequence models (points sorted by Ci)
    BiGRU, 1-D CNN, Transformer

The attention layers of the four GAT-based models use the two edge residuals in the attention score.
In the gated models, a small network maps the residuals of each edge to a factor between 0 and 1 that
scales the attention given to that neighbor, so that a neighbor inconsistent with the point's
limitation process contributes less.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import BatchNorm, SAGEConv, TopKPooling
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import add_self_loops, softmax

HIDDEN, HEADS, DROPOUT = 64, 5, 0.2

# kind: "graph" models take graphs, "sequence" models take sorted, padded points
MODEL_INFO = {
    "SEAGAN":      {"kind": "graph", "folder": "SEAGAN", "residuals": True},
    "GAT + gate":  {"kind": "graph", "folder": "GAT_gate", "residuals": True},
    "GAT":         {"kind": "graph", "folder": "GAT", "residuals": True},
    "GAT-U-Net":   {"kind": "graph", "folder": "GAT_UNet", "residuals": True},
    "GraphSAGE":   {"kind": "graph", "folder": "GraphSAGE", "residuals": False},
    "BiGRU":       {"kind": "sequence", "folder": "BiGRU"},
    "1-D CNN":     {"kind": "sequence", "folder": "CNN1D"},
    "Transformer": {"kind": "sequence", "folder": "Transformer"},
}


# ---------------------------------------------------------------------------
# Attention layer with residual edges and optional consistency gate
# ---------------------------------------------------------------------------
class GatedAttentionConv(MessagePassing):
    """Graph attention layer whose scores use the edge residuals; with gate=True, the residuals also
    give a per-head factor in (0, 1) that multiplies the attention coefficient of each edge."""

    def __init__(self, in_dim, out_dim, heads=HEADS, edge_dim=2, concat=True, gate=False, dropout=DROPOUT,
                 negative_slope=0.2, gate_hidden=16):
        super().__init__(aggr="add", node_dim=0)
        self.heads, self.out_dim, self.concat, self.gate = heads, out_dim, concat, gate
        self.n_res, self.dropout, self.negative_slope = edge_dim, dropout, negative_slope
        self.lin_src = nn.Linear(in_dim, heads * out_dim, bias=False)
        self.lin_edge = nn.Linear(edge_dim, heads * out_dim, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, heads, out_dim))
        self.att_dst = nn.Parameter(torch.empty(1, heads, out_dim))
        self.att_edge = nn.Parameter(torch.empty(1, heads, out_dim))
        if gate:
            self.gate_mlp = nn.Sequential(nn.Linear(edge_dim, gate_hidden), nn.ReLU(), nn.Linear(gate_hidden, heads))
        self.bias = nn.Parameter(torch.zeros(heads * out_dim if concat else out_dim))

    def forward(self, x, edge_index, edge_attr):
        # self-loops receive the mean residual of the incoming edges
        edge_index, edge_attr = add_self_loops(edge_index, edge_attr, fill_value="mean", num_nodes=x.size(0))
        h = self.lin_src(x).view(-1, self.heads, self.out_dim)
        e = self.lin_edge(edge_attr).view(-1, self.heads, self.out_dim)
        out = self.propagate(edge_index, x=(h, h), e=e, res=edge_attr)
        out = out.view(-1, self.heads * self.out_dim) if self.concat else out.mean(dim=1)
        return out + self.bias

    def message(self, x_j, x_i, e, res, index, ptr, size_i):
        score = (x_j * self.att_src).sum(-1) + (x_i * self.att_dst).sum(-1) + (e * self.att_edge).sum(-1)
        alpha = softmax(F.leaky_relu(score, self.negative_slope), index, ptr, size_i)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        if self.gate:
            alpha = alpha * torch.sigmoid(self.gate_mlp(res))      # consistency gate, one factor per head
        return x_j * alpha.unsqueeze(-1)


# ---------------------------------------------------------------------------
# Graph models
# ---------------------------------------------------------------------------
class GATModel(nn.Module):
    """GAT and GAT + gate: two attention layers (5 heads, 64 units), batch normalization, tanh, linear output."""

    def __init__(self, in_dim=2, gate=False):
        super().__init__()
        self.c1 = GatedAttentionConv(in_dim, HIDDEN, concat=True, gate=gate)
        self.c2 = GatedAttentionConv(HIDDEN * HEADS, HIDDEN, concat=False, gate=gate)
        self.b1, self.b2 = BatchNorm(HIDDEN * HEADS), BatchNorm(HIDDEN)
        self.out = nn.Linear(HIDDEN, 3)

    def forward(self, x, edge_index, edge_attr, batch=None):
        x = F.dropout(torch.tanh(self.b1(self.c1(x, edge_index, edge_attr))), DROPOUT, self.training)
        x = F.dropout(torch.tanh(self.b2(self.c2(x, edge_index, edge_attr))), DROPOUT, self.training)
        return self.out(x)


class GATUNetModel(nn.Module):
    """SEAGAN (gate=True) and GAT-U-Net (gate=False): an encoder of two attention layers, each followed by
    top-k pooling that keeps 80% of the points, a bottleneck layer, and a decoder that restores the pooled
    points with skip connections. All six attention layers average their 5 heads."""

    def __init__(self, in_dim=2, gate=False, depth=2, ratio=0.8):
        super().__init__()
        conv = lambda i: GatedAttentionConv(i, HIDDEN, concat=False, gate=gate)
        self.input_conv = conv(in_dim)
        self.down_convs = nn.ModuleList([conv(HIDDEN) for _ in range(depth)])
        self.pools = nn.ModuleList([TopKPooling(HIDDEN, ratio=ratio) for _ in range(depth)])
        self.bottleneck_conv = conv(HIDDEN)
        self.up_convs = nn.ModuleList([conv(HIDDEN) for _ in range(depth)])
        self.bn = nn.BatchNorm1d(HIDDEN)
        self.cls = nn.Linear(HIDDEN, 3)

    def forward(self, x, edge_index, edge_attr, batch=None):
        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)
        act = lambda z: F.dropout(torch.tanh(z), DROPOUT, self.training)
        x = act(self.input_conv(x, edge_index, edge_attr))
        skips, perms = [], []
        for conv, pool in zip(self.down_convs, self.pools):
            x = act(conv(x, edge_index, edge_attr))
            skips.append((x, edge_index, edge_attr, batch, x.size(0)))
            x, edge_index, edge_attr, batch, perm, _ = pool(x=x, edge_index=edge_index, edge_attr=edge_attr, batch=batch)
            perms.append(perm)
        x = act(self.bottleneck_conv(x, edge_index, edge_attr))
        for up, (sx, ei, ea, b, n), perm in zip(self.up_convs, reversed(skips), reversed(perms)):
            u = x.new_zeros((n, x.size(-1)))
            u[perm] = x                                   # put the kept points back in place
            x = u + sx                                    # skip connection
            edge_index, edge_attr, batch = ei, ea, b
            x = act(up(x, edge_index, edge_attr))
        return self.cls(act(self.bn(x)))


class GraphSAGEModel(nn.Module):
    """Two GraphSAGE layers (64 units) on the kNN graph, without edge input."""

    def __init__(self, in_dim=2):
        super().__init__()
        self.c1, self.c2 = SAGEConv(in_dim, HIDDEN), SAGEConv(HIDDEN, HIDDEN)
        self.b1, self.b2 = BatchNorm(HIDDEN), BatchNorm(HIDDEN)
        self.out = nn.Linear(HIDDEN, 3)

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        x = F.dropout(torch.tanh(self.b1(self.c1(x, edge_index))), DROPOUT, self.training)
        x = F.dropout(torch.tanh(self.b2(self.c2(x, edge_index))), DROPOUT, self.training)
        return self.out(x)


# ---------------------------------------------------------------------------
# Sequence models (input: curves x points x features, and the length of each curve)
# ---------------------------------------------------------------------------
class BiGRUModel(nn.Module):
    """Two-layer bidirectional GRU (64 units per direction) and a linear output per point."""

    def __init__(self, in_dim=2, d=64, layers=2):
        super().__init__()
        self.rnn = nn.GRU(in_dim, d, layers, batch_first=True, bidirectional=True, dropout=DROPOUT)
        self.out = nn.Linear(2 * d, 3)

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.rnn(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=x.size(1))
        return self.out(h)


class CNN1DModel(nn.Module):
    """Three 1-D convolutions (kernel 3, 64 channels) along the sorted points and a 1 x 1 output convolution."""

    def __init__(self, in_dim=2, d=64, layers=3, k=3):
        super().__init__()
        mods, c_in = [], in_dim
        for _ in range(layers):
            mods += [nn.Conv1d(c_in, d, k, padding=k // 2), nn.ReLU(), nn.Dropout(DROPOUT)]
            c_in = d
        self.net = nn.Sequential(*mods)
        self.out = nn.Conv1d(d, 3, 1)

    def forward(self, x, lengths):
        mask = (torch.arange(x.size(1), device=x.device)[None] < lengths[:, None]).float()
        return self.out(self.net((x * mask[..., None]).transpose(1, 2))).transpose(1, 2)


class TransformerModel(nn.Module):
    """Two Transformer encoder layers (64 units, 4 heads) with a learned position embedding; padded
    positions are masked."""

    def __init__(self, in_dim=2, d=64, heads=4, layers=2, max_len=64):
        super().__init__()
        self.inp = nn.Linear(in_dim, d)
        self.pos = nn.Embedding(max_len, d)
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, DROPOUT, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.out = nn.Linear(d, 3)

    def forward(self, x, lengths):
        pad = torch.arange(x.size(1), device=x.device)[None] >= lengths[:, None]
        h = self.inp(x) + self.pos(torch.arange(x.size(1), device=x.device))[None]
        return self.out(self.enc(h, src_key_padding_mask=pad))


def build_model(name: str, in_dim: int = 2) -> nn.Module:
    """Untrained network of the given model name (see MODEL_INFO)."""
    makers = {
        "SEAGAN": lambda: GATUNetModel(in_dim, gate=True),
        "GAT-U-Net": lambda: GATUNetModel(in_dim, gate=False),
        "GAT + gate": lambda: GATModel(in_dim, gate=True),
        "GAT": lambda: GATModel(in_dim, gate=False),
        "GraphSAGE": lambda: GraphSAGEModel(in_dim),
        "BiGRU": lambda: BiGRUModel(in_dim),
        "1-D CNN": lambda: CNN1DModel(in_dim),
        "Transformer": lambda: TransformerModel(in_dim),
    }
    return makers[name]()
