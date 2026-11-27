import math

import torch
from torch_geometric.data import Batch, Data
from torch_geometric.utils import to_dense_adj, to_dense_batch, to_undirected

from spebench.dataset.base import DatasetInfo, InputSpec
from spebench.models import build_model
from spebench.models.backbones.san_transformer import MultiHeadAttentionLayer
from spebench.pe.lpe import NodeLPE
from spebench.spectral import attach
from spebench.spectral.graph_laplacian import GraphLaplacian

INFO = DatasetInfo(
    id="t", domain="graph", task="graph_regression", out_dim=1,
    node_input=InputSpec("categorical", num_types=5), edge_input=InputSpec("categorical", num_types=4),
)
SAN_CFG = {
    "name": "composite", "hidden_dim": 16, "pe_combine": "concat", "readout": "sum",
    "backbone": {"name": "san_transformer", "layers": 2, "heads": 4, "gamma": 0.1},
    "head": {"name": "mlp_readout", "layers": 2},
}
PE_CFG = {"name": "lpe_node", "k": 6, "dim": 4, "layers": 1, "heads": 2, "ff_dim": 16}


def random_graph(n: int, p: float = 0.4) -> Data:
    upper = torch.triu(torch.rand(n, n) < p, diagonal=1).nonzero().t()
    ei, ea = to_undirected(upper, torch.randint(1, 4, (upper.size(1),)), num_nodes=n)
    data = Data(x=torch.randint(0, 5, (n,)), edge_index=ei, edge_attr=ea, y=torch.zeros(1, 1), num_nodes=n)
    return attach(data, GraphLaplacian(k=6)(data), k=6)


def reference_attention(layer: MultiHeadAttentionLayer, h, edge_index, e_real, e_fake):
    """Edge-by-edge reimplementation of the DGL propagate_attention of the original SAN."""
    H, d, g = layer.num_heads, layer.out_dim, layer.gamma
    n = h.size(0)
    heads = lambda x: x.view(-1, H, d)
    Q, K, V = heads(layer.Q(h)), heads(layer.K(h)), heads(layer.V(h))
    Q2, K2 = heads(layer.Q_2(h)), heads(layer.K_2(h))
    real = {(int(s), int(t)): i for i, (s, t) in enumerate(edge_index.t())}
    wV = torch.zeros(n, H, d)
    z = torch.zeros(n, H, 1)
    for src in range(n):
        for dst in range(n):
            if src == dst and (src, dst) not in real:
                continue
            if (src, dst) in real:
                E = heads(layer.E(e_real[real[(src, dst)]]))[0]
                s = (K[src] * Q[dst] / math.sqrt(d) * E).sum(-1, keepdim=True)
                w = torch.exp(s.clamp(-5, 5)) / (g + 1)
            else:
                E2 = heads(layer.E_2(e_fake))[0]
                s = (K2[src] * Q2[dst] / math.sqrt(d) * E2).sum(-1, keepdim=True)
                w = g * torch.exp(s.clamp(-5, 5)) / (g + 1)
            wV[dst] += w * V[src]
            z[dst] += w
    return (wV / (z + 1e-6)).reshape(n, -1)


def test_dense_attention_matches_reference():
    torch.manual_seed(1)
    D, H = 8, 2
    layer = MultiHeadAttentionLayer(0.3, D, D // H, H, full_graph=True, use_bias=False).eval()
    graphs = [random_graph(n) for n in (5, 3, 7)]
    batch = Batch.from_data_list(graphs)
    h = torch.randn(batch.num_nodes, D)
    e_real = torch.randn(batch.edge_index.size(1), D)
    e_fake = torch.randn(D)

    h_dense, node_mask = to_dense_batch(h, batch.batch)
    n = node_mask.size(1)
    real = to_dense_adj(batch.edge_index, batch.batch, max_num_nodes=n).transpose(1, 2) > 0
    e = to_dense_adj(batch.edge_index, batch.batch, edge_attr=e_real, max_num_nodes=n).transpose(1, 2)
    e = torch.where(real.unsqueeze(-1), e, e_fake.view(1, 1, 1, -1))
    out = layer(h_dense, e, real, node_mask)[node_mask]

    ref = torch.cat([
        reference_attention(
            layer, h[batch.batch == i],
            batch.edge_index[:, batch.batch[batch.edge_index[0]] == i] - batch.ptr[i],
            e_real[batch.batch[batch.edge_index[0]] == i], e_fake,
        )
        for i in range(len(graphs))
    ])
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-4)


def test_predictions_independent_of_batch_composition():
    model = build_model(SAN_CFG, PE_CFG, INFO, level="graph").eval()
    graphs = [random_graph(n) for n in (4, 9, 2, 6)]
    together = model(Batch.from_data_list(graphs))
    alone = torch.cat([model(Batch.from_data_list([g])) for g in graphs])
    torch.testing.assert_close(together, alone, atol=1e-5, rtol=1e-4)


def test_san_param_count_matches_reference_scale():
    """configs/ZINC/optimized gives ~500k parameters in the paper's budget."""
    cfg = {**SAN_CFG, "hidden_dim": 56,
           "backbone": {"name": "san_transformer", "layers": 10, "heads": 8, "gamma": 1e-5}}
    pe = {"name": "lpe_node", "k": 10, "dim": 8, "layers": 2, "heads": 4}
    info = DatasetInfo(id="zinc", domain="graph", task="graph_regression", out_dim=1,
                       node_input=InputSpec("categorical", num_types=28),
                       edge_input=InputSpec("categorical", num_types=4))
    n = sum(p.numel() for p in build_model(cfg, pe, info, level="graph").parameters())
    assert 400_000 < n < 600_000, n


def test_lpe_ignores_padded_frequencies():
    lpe = NodeLPE(k=6, dim=4, layers=1, heads=2, ff_dim=16).eval()
    g = Batch.from_data_list([random_graph(3)])
    out1 = lpe(g)
    g2 = g.clone()
    assert torch.isnan(g2.eigvecs[:, 3:]).all()
    out2 = lpe(g2)
    torch.testing.assert_close(out1, out2)
    assert torch.isfinite(out1).all()


def test_sign_flip_only_in_training():
    lpe = NodeLPE(k=6, dim=4, layers=1, heads=2, ff_dim=16, dropout=0.0, sign_flip=True)
    g = Batch.from_data_list([random_graph(8), random_graph(8)])
    lpe.eval()
    torch.testing.assert_close(lpe(g), lpe(g))
    lpe.train()
    outs = [lpe(g) for _ in range(5)]
    assert any(not torch.allclose(outs[0], o) for o in outs[1:])
