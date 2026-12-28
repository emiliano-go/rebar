import os

import pytest

torch = pytest.importorskip("torch")

from model.looped.trunk import LoopedTrunk, TrunkConfig, parameter_count  # noqa: E402


def make():
    torch.manual_seed(0)
    return LoopedTrunk(TrunkConfig())


def test_shapes_and_loop_depth():
    model = make()
    ids = torch.randint(0, 259, (2, 12))
    for k in (1, 4):
        out = model(ids, loops=k)
        assert out.logits.shape == (2, 12, 259)
        assert out.action.shape == (2, 6) and out.depth.shape == (2, 4)
        assert torch.isfinite(out.logits).all()
    assert not torch.allclose(model(ids, loops=1).logits, model(ids, loops=4).logits)
    with pytest.raises(ValueError):
        model(ids, loops=5)


def test_loops_add_no_parameters_and_no_future_leak():
    model = make().eval()
    before = parameter_count(model)
    ids = torch.randint(0, 259, (1, 10))
    changed = ids.clone()
    changed[0, -1] = (changed[0, -1] + 1) % 259
    a, b = model(ids, loops=3), model(changed, loops=3)
    assert torch.allclose(a.logits[:, :-1], b.logits[:, :-1], atol=1e-5)
    assert torch.isneginf(a.pointer[0, 0, 1:]).all()
    assert parameter_count(model) == before


def test_padding_does_not_move_the_decision():
    model = make().eval()
    ids = torch.randint(0, 259, (1, 8))
    padded = torch.cat((ids, torch.zeros(1, 4, dtype=torch.long)), dim=1)
    a = model(ids, loops=2)
    b = model(padded, loops=2, lengths=torch.tensor([8]))
    assert torch.allclose(a.action, b.action, atol=1e-5)


def train_step(device):
    model = make().to(device)
    ids = torch.randint(0, 259, (2, 8), device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(5):
        out = model(ids, loops=3)
        loss = torch.nn.functional.cross_entropy(
            out.logits[:, :-1].reshape(-1, 259), ids[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]


def test_trains_on_cpu():
    train_step("cpu")


@pytest.mark.skipif(os.environ.get("REBAR_GPU_TEST") != "1", reason="opt-in GPU check")
def test_trains_on_gpu():
    assert torch.cuda.is_available()
    train_step("cuda")
