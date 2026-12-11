"""
src/graph_encoder.py
----------------------
Stage 3: Graph Attention Encoder

Reads the PPMI adjacency matrix from graph_builder.py and refines skill
embeddings using message passing over the graph — related skills inform
each other's representation.

This file is written to be testable STANDALONE before it ever touches
the real model — run this file directly to sanity-check shapes and
catch bugs here, not three files downstream during model training.
"""

import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import GATConv
except ImportError:  # light hosting image: no torch_geometric installed
    GATConv = None


class _TorchGATConv(nn.Module):
    """
    Plain-PyTorch copy of torch_geometric's GATConv forward pass for the
    configuration used here (heads, edge_dim=1, concat=True, dropout=0,
    add_self_loops=True with fill_value='mean', bias=True). Parameter names
    and shapes match PyG, so checkpoints trained with PyG load unchanged.
    Used only when torch_geometric is not installed (hosting with little memory).
    """
    def __init__(self, in_channels: int, out_channels: int, heads: int = 1, edge_dim: int = 1,
                 negative_slope: float = 0.2):
        super().__init__()
        self.heads, self.out_channels, self.negative_slope = heads, out_channels, negative_slope
        self.lin = nn.Linear(in_channels, heads * out_channels, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, heads, out_channels))
        self.att_dst = nn.Parameter(torch.empty(1, heads, out_channels))
        self.lin_edge = nn.Linear(edge_dim, heads * out_channels, bias=False)
        self.att_edge = nn.Parameter(torch.empty(1, heads, out_channels))
        self.bias = nn.Parameter(torch.zeros(heads * out_channels))
        for p in (self.att_src, self.att_dst, self.att_edge):
            nn.init.xavier_uniform_(p)

    def forward(self, x, edge_index, edge_attr=None):
        n, h, c = x.size(0), self.heads, self.out_channels
        x = self.lin(x).view(n, h, c)
        alpha_src = (x * self.att_src).sum(-1)
        alpha_dst = (x * self.att_dst).sum(-1)

        # remove existing self loops, then add one per node (edge attr = mean of incoming)
        keep = edge_index[0] != edge_index[1]
        edge_index = edge_index[:, keep]
        loop = torch.arange(n, device=x.device)
        if edge_attr is not None:
            edge_attr = edge_attr[keep]
            if edge_attr.dim() == 1:
                edge_attr = edge_attr.unsqueeze(-1)
            sums = torch.zeros(n, edge_attr.size(1), dtype=edge_attr.dtype, device=x.device)
            sums.index_add_(0, edge_index[1], edge_attr)
            counts = torch.zeros(n, dtype=edge_attr.dtype, device=x.device)
            counts.index_add_(0, edge_index[1], torch.ones_like(edge_index[1], dtype=edge_attr.dtype))
            edge_attr = torch.cat([edge_attr, sums / counts.clamp(min=1).unsqueeze(-1)], dim=0)
        edge_index = torch.cat([edge_index, torch.stack([loop, loop])], dim=1)
        src, dst = edge_index[0], edge_index[1]

        alpha = alpha_src[src] + alpha_dst[dst]
        if edge_attr is not None:
            e = self.lin_edge(edge_attr).view(-1, h, c)
            alpha = alpha + (e * self.att_edge).sum(-1)
        alpha = F.leaky_relu(alpha, self.negative_slope)

        # softmax over the incoming edges of each destination node
        amax = torch.full((n, h), float("-inf"), dtype=alpha.dtype, device=x.device)
        amax = amax.scatter_reduce(0, dst.unsqueeze(-1).expand(-1, h), alpha, reduce="amax", include_self=True)
        alpha = (alpha - amax[dst]).exp()
        denom = torch.zeros(n, h, dtype=alpha.dtype, device=x.device).index_add_(0, dst, alpha)
        alpha = alpha / (denom[dst] + 1e-16)

        out = torch.zeros(n, h, c, dtype=x.dtype, device=x.device)
        out.index_add_(0, dst, x[src] * alpha.unsqueeze(-1))
        return out.view(n, h * c) + self.bias


GRAPH_PATH = "data/processed/skill_graph.pkl"


def adjacency_to_edge_index(adj_matrix: torch.Tensor, threshold: float = 0.0):
    """
    Convert a dense [num_skills, num_skills] adjacency matrix into the
    edge_index / edge_weight format PyG expects.
    """
    adj_matrix = adj_matrix.clone()
    adj_matrix[adj_matrix <= threshold] = 0
    edge_index = adj_matrix.nonzero(as_tuple=False).t().contiguous()   # [2, num_edges]
    edge_weight = adj_matrix[edge_index[0], edge_index[1]]
    return edge_index, edge_weight


class GraphEncoder(nn.Module):
    """
    Single-layer Graph Attention over the skill relation graph.
    Input: the full skill embedding table (not a batch — GAT needs the
    whole graph structure to propagate messages correctly).
    Output: the same shape, but each skill's embedding now incorporates
    information from its graph neighbors, weighted by learned attention.
    """
    def __init__(self, emb_dim: int, heads: int = 1):
        super().__init__()
        conv = GATConv if GATConv is not None else _TorchGATConv
        self.gat = conv(emb_dim, emb_dim, heads=heads, edge_dim=1)

    def forward(self, skill_embeddings: torch.Tensor, edge_index: torch.Tensor,
                edge_weight: torch.Tensor = None):
        edge_attr = edge_weight.unsqueeze(-1) if edge_weight is not None else None
        return self.gat(skill_embeddings, edge_index, edge_attr=edge_attr)


def run_sanity_test():
    """
    Standalone test — run this file directly. Loads the REAL adjacency
    matrix you built in graph_builder.py, feeds it random embeddings
    (we're testing plumbing here, not real learned embeddings yet),
    and checks that:
      1. It runs without error
      2. Output shape matches input shape
      3. No NaNs appear in the output (a common silent-failure mode
         with GATs on disconnected or oddly-weighted graphs)
    """
    print("Loading real adjacency matrix from graph_builder.py output...")
    with open(GRAPH_PATH, "rb") as f:
        graph_data = pickle.load(f)

    adj_matrix = torch.tensor(graph_data["adjacency_matrix"], dtype=torch.float32)
    num_skills = adj_matrix.shape[0]
    print(f"Adjacency matrix shape: {adj_matrix.shape}")

    edge_index, edge_weight = adjacency_to_edge_index(adj_matrix)
    print(f"Converted to edge_index with {edge_index.shape[1]} directed edges")

    emb_dim = 64
    dummy_embeddings = torch.randn(num_skills, emb_dim)

    encoder = GraphEncoder(emb_dim=emb_dim)
    output = encoder(dummy_embeddings, edge_index, edge_weight)

    print(f"\nInput shape:  {dummy_embeddings.shape}")
    print(f"Output shape: {output.shape}")

    assert output.shape == dummy_embeddings.shape, \
        "Shape mismatch! GAT output should match input shape exactly."

    num_nans = torch.isnan(output).sum().item()
    print(f"NaN count in output: {num_nans}")

    if num_nans > 0:
        print("\nWARNING: NaNs detected. This usually means some skill node has "
              "ZERO edges (fully isolated in the graph) and GAT's attention "
              "softmax has nothing to normalize over. Check for isolated "
              "nodes before proceeding to model training.")
        isolated = (adj_matrix.sum(dim=1) == 0).sum().item()
        print(f"Isolated skills (no edges at all): {isolated} out of {num_skills}")
    else:
        print("\nNo NaNs. Shapes match. Graph encoder plumbing is working correctly.")


if __name__ == "__main__":
    run_sanity_test()