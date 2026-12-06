import torch
import torch.nn.functional as F

from model import Config, Transformer, beam_search, causal_mask, greedy_decode, new_trace
from model.attention import scaled_dot_product_attention

torch.manual_seed(0)
CFG = Config(vocab_size=50, d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.0, max_len=64)


def test_attention_matches_pytorch():
    q, k, v = (torch.randn(2, 4, 7, 8) for _ in range(3))
    mask = causal_mask(7)
    ours, _ = scaled_dot_product_attention(q, k, v, mask)
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert torch.allclose(ours, ref, atol=1e-5)


def test_weights_sum_to_one():
    q, k, v = (torch.randn(1, 2, 5, 8) for _ in range(3))
    _, w = scaled_dot_product_attention(q, k, v)
    assert torch.allclose(w.sum(-1), torch.ones(1, 2, 5), atol=1e-6)


def test_shapes_and_trace():
    model = Transformer(CFG).eval()
    src = torch.randint(3, 50, (2, 9))
    tgt = torch.randint(3, 50, (2, 6))
    trace = new_trace()
    logits = model(src, tgt, trace)
    assert logits.shape == (2, 6, 50)
    assert len(trace["enc_self"]) == 2 and trace["enc_self"][0].shape == (2, 4, 9, 9)
    assert trace["dec_self"][0].shape == (2, 4, 6, 6)
    assert trace["cross"][0].shape == (2, 4, 6, 9)
    assert len(trace["enc_norms"]) == 3


def test_causal_mask_blocks_future():
    model = Transformer(CFG).eval()
    src = torch.randint(3, 50, (1, 5))
    tgt = torch.randint(3, 50, (1, 6))
    a = model(src, tgt)
    tgt2 = tgt.clone()
    tgt2[0, 4:] = 7  # change only the future
    b = model(src, tgt2)
    assert torch.allclose(a[0, :4], b[0, :4], atol=1e-5)
    trace = new_trace()
    model(src, tgt, trace)
    w = trace["dec_self"][0][0]
    assert torch.all(w.triu(diagonal=1) == 0)


def test_padding_is_ignored():
    model = Transformer(CFG).eval()
    src = torch.tensor([[5, 6, 7, 0, 0]])
    trace = new_trace()
    model.encode(src, trace)
    assert torch.all(trace["enc_self"][0][..., 3:] == 0)


def test_overfits_one_batch():
    model = Transformer(CFG)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    src = torch.randint(3, 50, (4, 8))
    tgt = torch.cat([torch.ones(4, 1, dtype=torch.long), torch.randint(3, 50, (4, 6)), torch.full((4, 1), 2)], 1)
    for _ in range(200):
        logits = model(src, tgt[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, 50), tgt[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.05
    model.eval()
    out = greedy_decode(model, src[:1], max_len=10)
    assert out[0, : tgt.size(1)].tolist() == tgt[0].tolist()
    res = beam_search(model, src[:1], beam_size=3, max_len=10)
    assert res.tokens == tgt[0].tolist()
    assert any(n.winner for n in res.nodes) and res.nodes[0].parent == -1
