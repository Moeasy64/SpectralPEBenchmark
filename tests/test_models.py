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


def test_sparse_attention_matches_reference():
    from spebench.models.backbones.san_transformer import full_graph_pairs

    torch.manual_seed(2)
    D, H = 8, 2
    layer = MultiHeadAttentionLayer(0.3, D, D // H, H, full_graph=True, use_bias=False).eval()
    graphs = [random_graph(n) for n in (5, 1, 3, 7)]
    batch = Batch.from_data_list(graphs)
    h = torch.randn(batch.num_nodes, D)
    e_real = torch.randn(batch.edge_index.size(1), D)
    e_fake = torch.randn(D)
    src, dst = full_graph_pairs(batch.batch, len(graphs), exclude=batch.edge_index)
    out = layer.forward_sparse(h, batch.edge_index, e_real, e_fake, src, dst)
    ref = torch.cat([
        reference_attention(
            layer, h[batch.batch == i],
            batch.edge_index[:, batch.batch[batch.edge_index[0]] == i] - batch.ptr[i],
            e_real[batch.batch[batch.edge_index[0]] == i], e_fake,
        )
        for i in range(len(graphs))
    ])
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-4)


def test_full_graph_pairs():
    from spebench.models.backbones.san_transformer import full_graph_pairs

    batch = torch.tensor([0, 0, 0, 1, 2, 2])
    src, dst = full_graph_pairs(batch, 3)
    got = set(zip(src.tolist(), dst.tolist()))
    want = {(a, b) for a in range(6) for b in range(6) if a != b and batch[a] == batch[b]}
    assert got == want and len(src) == len(want)
    real = torch.tensor([[0, 1, 4], [1, 0, 5]])  # src row, dst row
    src, dst = full_graph_pairs(batch, 3, exclude=real)
    assert set(zip(src.tolist(), dst.tolist())) == want - {(0, 1), (1, 0), (4, 5)}


def test_sparse_and_dense_models_agree():
    import copy

    sparse = build_model(SAN_CFG, PE_CFG, INFO, level="graph").eval()
    cfg = copy.deepcopy(SAN_CFG)
    cfg["backbone"]["attention"] = "dense"
    dense = build_model(cfg, PE_CFG, INFO, level="graph").eval()
    dense.load_state_dict(sparse.state_dict())
    b = Batch.from_data_list([random_graph(n) for n in (4, 9, 2, 6)])
    torch.testing.assert_close(sparse(b), dense(b), atol=1e-5, rtol=1e-4)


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


def test_sign_flip_modes():
    from spebench.pe.base import random_sign_flip, sign_flip_mode

    assert sign_flip_mode(True) == "graph" and sign_flip_mode(False) == "none"
    assert sign_flip_mode("batch") == "batch"
    torch.manual_seed(0)
    v = torch.ones(6, 4)
    batch = torch.tensor([0, 0, 0, 1, 1, 1])
    # batch mode: every node of every graph gets the same sign per eigenvector
    for _ in range(5):
        out = random_sign_flip(v, batch, 2, "batch")
        assert (out == out[0]).all()
    # graph mode: signs differ between graphs at least once, constant within a graph
    outs = [random_sign_flip(v, batch, 2, "graph") for _ in range(20)]
    assert all((o[:3] == o[0]).all() and (o[3:] == o[3]).all() for o in outs)
    assert any(not torch.equal(o[0], o[3]) for o in outs)
    assert torch.equal(random_sign_flip(v, batch, 2, "none"), v)


def test_multi_categorical_encoders():
    from spebench.models.encoders import EdgeEncoder, MultiCategoricalEncoder

    enc = MultiCategoricalEncoder([5, 3], dim=4)
    x = torch.tensor([[1, 2], [4, 0]])
    expected = enc.embeddings[0].weight[x[:, 0]] + enc.embeddings[1].weight[x[:, 1]]
    torch.testing.assert_close(enc(x), expected)
    edge = EdgeEncoder(InputSpec("multi_categorical", num_types=[5, 6, 2]), dim=8)
    assert edge(torch.zeros(3, 3, dtype=torch.long), 3, torch.device("cpu")).shape == (3, 8)
    assert edge(torch.zeros(0, 3, dtype=torch.long), 0, torch.device("cpu")).shape == (0, 8)
    assert edge.fake().shape == (8,)


EDGE_PE_CFG = {**PE_CFG, "name": "lpe_edge"}


def original_edge_lpe(pe, eigvecs, eigvals, src, dst):
    """SAN_EdgeLPE.forward + add_edge_laplace_feats of the original code, transcribed."""
    diff = torch.abs(eigvecs[src] - eigvecs[dst]).unsqueeze(2)
    product = torch.mul(eigvecs[src], eigvecs[dst]).unsqueeze(2)
    EigVals = eigvals[src].unsqueeze(2)
    PosEnc = torch.cat((diff, product, EigVals), 2)
    empty_mask = torch.isnan(PosEnc)
    PosEnc[empty_mask] = 0
    PosEnc = torch.transpose(PosEnc, 0, 1).float()
    PosEnc = pe.linear_A(PosEnc)
    PosEnc = pe.PE_Transformer(src=PosEnc, src_key_padding_mask=empty_mask[:, :, 0])
    PosEnc[torch.transpose(empty_mask, 0, 1)[:, :, 0]] = float("nan")
    return torch.nansum(PosEnc, 0, keepdim=False)


def test_edge_lpe_matches_original():
    from spebench.models.full_graph import full_graph_pairs

    model = build_model(SAN_CFG, EDGE_PE_CFG, INFO, level="graph").eval()
    b = Batch.from_data_list([random_graph(n) for n in (3, 8, 1)])  # 3 nodes < k: padded
    src, dst = full_graph_pairs(b.batch, b.num_graphs)  # the DGL complete graph
    ours = model.pe(b, src, dst)
    ref = original_edge_lpe(model.pe, b.eigvecs.clone(), b.eigvals, src, dst)
    torch.testing.assert_close(ours, ref, atol=1e-5, rtol=1e-4)
    # sign invariance: flipping any eigenvector changes nothing
    flipped = b.clone()
    flipped.eigvecs = b.eigvecs * torch.tensor([1.0, -1, 1, -1, -1, 1])
    torch.testing.assert_close(model.pe(flipped, src, dst), ours)


def test_edge_lpe_model_layout_and_equivalences():
    import copy

    model = build_model(SAN_CFG, EDGE_PE_CFG, INFO, level="graph").eval()
    # SAN_EdgeLPE: full-width node embedding, edge embedding shrinks by LPE_dim
    assert model.node_encoder.embedding.embedding_dim == 16
    assert model.edge_encoder.embedding.embedding_dim == 16 - 4
    assert model.pe.linear_A.in_features == 3
    graphs = [random_graph(n) for n in (4, 9, 2, 6)]
    together = model(Batch.from_data_list(graphs))
    alone = torch.cat([model(Batch.from_data_list([g])) for g in graphs])
    torch.testing.assert_close(together, alone, atol=1e-5, rtol=1e-4)
    cfg = copy.deepcopy(SAN_CFG)
    cfg["backbone"]["attention"] = "dense"
    dense = build_model(cfg, EDGE_PE_CFG, INFO, level="graph").eval()
    dense.load_state_dict(model.state_dict())
    torch.testing.assert_close(dense(Batch.from_data_list(graphs)), together, atol=1e-5, rtol=1e-4)
    # without full_graph only real edges get an edge PE (and no fake branch)
    cfg = copy.deepcopy(SAN_CFG)
    cfg["backbone"]["full_graph"] = False
    sparse_only = build_model(cfg, EDGE_PE_CFG, INFO, level="graph").eval()
    assert torch.isfinite(sparse_only(Batch.from_data_list(graphs))).all()
