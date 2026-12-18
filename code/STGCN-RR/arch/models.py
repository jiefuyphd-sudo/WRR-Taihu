"""
models.py
"""
import os, math
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import layers


class AdaptiveGraphLearner(nn.Module):
    def __init__(self, n_vertex, c_in, embed_dim=16):
        super().__init__()
        self.d = embed_dim
        self.E1 = nn.Parameter(torch.randn(n_vertex, embed_dim) * 0.01)
        self.E2 = nn.Parameter(torch.randn(n_vertex, embed_dim) * 0.01)
        self.proj = nn.Conv2d(c_in, c_in, kernel_size=1, bias=False)

    def forward(self, x):
        A_adp = F.softmax(torch.mm(self.E1, self.E2.t()) / math.sqrt(self.d), dim=-1)
        x_adp = torch.einsum('nm,bctn->bctm', A_adp, x)
        return self.proj(x_adp)


class NodeSpecificAffine(nn.Module):
    """Per-node affine transformation (scale + bias) to correct output mean shift"""
    def __init__(self, n_vertex, n_channels=1):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1, n_channels, 1, n_vertex))
        self.bias = nn.Parameter(torch.zeros(1, n_channels, 1, n_vertex))

    def forward(self, x):
        return x * self.scale + self.bias


class NodeLinearSkip(nn.Module):
    """
    Per-node linear (RR) branch.
    Function: Station-level linear prediction. It is fused with the STGCN branch by
    GNNGate (Eq. S11); when the gate is closed the model falls back to this Ridge baseline.
    Initialization: Uses per-station Ridge weights from the training period.
    """
    def __init__(self, n_vertex, n_features):
        super().__init__()
        self.W = nn.Parameter(torch.zeros(n_vertex, n_features))
        self.b = nn.Parameter(torch.zeros(n_vertex))

    def init_from_ridge(self, W_np, b_np):
        """Initialize with Ridge weights (called after model construction)"""
        with torch.no_grad():
            self.W.copy_(torch.tensor(W_np, dtype=torch.float32))
            self.b.copy_(torch.tensor(b_np, dtype=torch.float32))

    def forward(self, x_raw):
        # x_raw: (B, F, T, N) -> Extract the last time step (B, F, N)
        x_last = x_raw[:, :, -1, :]
        out = torch.einsum('bfn,nf->bn', x_last, self.W) + self.b[None, :]
        return out.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, N)


class GNNGate(nn.Module):
    """
    Per-node gated fusion of the RR (linear) and STGCN branches.
    Output = (1 - sigmoid(gate)) * linear_output + sigmoid(gate) * GNN_output
    Initialization: gate=-2.0 -> sigmoid ~0.12, meaning the GNN contributes ~12% and the
    Ridge baseline ~88% initially, so the GNN won't break the Ridge baseline.
    During training: The gate learns adaptively. If the GNN benefits a station, the gate opens wider; if not, it remains small.
    """
    def __init__(self, n_vertex, init_val=-2.0):
        super().__init__()
        self.gate = nn.Parameter(torch.full((1, 1, 1, n_vertex), init_val))

    def forward(self, linear_out, gnn_out):
        w = torch.sigmoid(self.gate)
        return (1.0 - w) * linear_out + w * gnn_out


class STGCNChebGraphConv(nn.Module):
    def __init__(self, args, blocks, n_vertex):
        super().__init__()
        self.window_size = args.window_size
        c_in_raw = blocks[0][0]  # 12 (Original number of features, without embedding)

        # 1. Station Embedding
        self.embed_dim = getattr(args, 'embed_dim', 16)
        self.node_embedding = nn.Embedding(n_vertex, self.embed_dim)
        blocks[0][-1] += self.embed_dim
        self.c_in = blocks[0][-1]

        # 2. ST-Conv Blocks
        modules = []
        for l in range(len(blocks) - 3):
            modules.append(layers.STConvBlock(
                args.Kt, args.Ks, n_vertex,
                blocks[l][-1], blocks[l + 1],
                args.act_func, args.graph_conv_type, args.gso,
                args.enable_bias, args.droprate))
        self.st_blocks = nn.Sequential(*modules)

        # 3. Output Layer
        Ko = args.window_size - (len(blocks) - 3) * 2 * (args.Kt - 1)
        self.Ko = Ko
        if Ko > 1:
            self.output = layers.OutputBlock(
                Ko, blocks[-3][-1], blocks[-2], blocks[-1][0],
                n_vertex, args.act_func, args.enable_bias, args.droprate)
            self.use_fallback_head = False
        else:
            self.fallback_head = nn.Conv2d(
                blocks[-3][-1], blocks[-1][0], kernel_size=(1, 1), bias=args.enable_bias)
            self.use_fallback_head = True

        # 4. AdaptiveGraphLearner
        self.adaptive_graph = AdaptiveGraphLearner(n_vertex, self.c_in, embed_dim=16)

        # 5. NodeLinearSkip (Ridge initialization)
        self.node_linear_skip = NodeLinearSkip(n_vertex, c_in_raw)

        # 6. GNNGate (Initial gate=-2.0, GNN contribution ~12%)
        self.gnn_gate = GNNGate(n_vertex, init_val=-2.0)

        # 7. NodeSpecificAffine (scale + bias)
        self.node_affine = NodeSpecificAffine(n_vertex, n_channels=blocks[-1][0])

    def forward(self, x, return_attention=False, node_ids=None):
        x_raw = x  # Store the original input (B, C_in, T, N), before station embedding

        # Inject Station Embedding
        if node_ids is not None:
            emb = self.node_embedding(node_ids).t().unsqueeze(0).unsqueeze(2)
            B, _, T, N = x.shape
            x = torch.cat([x, emb.expand(B, self.embed_dim, T, N)], dim=1)

        # Adaptive graph convolution residual
        x = x + self.adaptive_graph(x)

        # Main ST-Conv body
        x = self.st_blocks(x)

        # Output layer
        if not self.use_fallback_head:
            x_gnn = self.output(x)
        else:
            x_gnn = self.fallback_head(x[:, :, -1:, :])

        # Core Structure (Eq. S11): per-station convex combination of the two branches
        # linear_skip: Ridge-initialized linear skip connection, weighted by (1 - sigmoid(gate))
        # x_gnn: STGCN branch, weighted by sigmoid(gate)
        # At initialization sigmoid(-2) ~ 0.12 -> ~88% Ridge / ~12% GNN, adapts during training
        linear_skip = self.node_linear_skip(x_raw)

        x_pred = self.gnn_gate(linear_skip, x_gnn)

        # Per-node affine calibration
        x_pred = self.node_affine(x_pred)

        if return_attention:
            with torch.no_grad():
                A_adp = F.softmax(
                    torch.mm(self.adaptive_graph.E1, self.adaptive_graph.E2.t())
                    / math.sqrt(self.adaptive_graph.d), dim=-1)
            return x_pred, A_adp
        return x_pred, None, None