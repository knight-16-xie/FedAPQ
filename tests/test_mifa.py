"""CPU unit tests for the protocol-v2 MIFA fixes (G0.6).

Run from repo root:
    python -m tests.test_mifa

Covers: (a) numerical correctness of the memory aggregation
(global + mean of cached pseudo-gradients scaled back by lr);
(b) integer buffers pass through untouched; (c) client tensors on CPU are
moved to the MIFA device explicitly (functional on CPU; CUDA parity is
re-checked in Gate 1 on the rented GPU).
"""

from types import SimpleNamespace

import torch
import torch.nn as nn

from fedapq.strategies.mifa import MIFA


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3, 2, bias=False)
        self.register_buffer("steps", torch.zeros(1, dtype=torch.long))


def _args(num_clients=2, lr=0.1):
    return SimpleNamespace(num_clients=num_clients, lr=lr)


def test_aggregation_matches_closed_form():
    torch.manual_seed(0)
    device = torch.device("cpu")
    global_model = TinyNet()
    args = _args(num_clients=2, lr=0.1)
    mifa = MIFA(global_model, device, args, params={})

    # client 0 trains: local = global + delta
    client_model = TinyNet()
    client_model.load_state_dict(global_model.state_dict())
    delta = torch.full_like(client_model.fc.weight, 0.05)
    with torch.no_grad():
        client_model.fc.weight += delta
    client0 = SimpleNamespace(cid=0, model=client_model)

    mifa.update_mifa(client=client0, global_model=global_model)
    new_weights = mifa.aggregation_mifa(global_model=global_model, rounds=0)

    # expected: global + lr * mean(G) with G_0 = delta/lr, G_1 = 0
    expected_fc = global_model.fc.weight + delta / 2.0
    state_keys = list(global_model.state_dict().keys())
    got_fc = new_weights[state_keys.index("fc.weight")]
    assert torch.allclose(got_fc, expected_fc, atol=1e-7), \
        f"aggregation mismatch: {got_fc} vs {expected_fc}"
    print("[ok] MIFA aggregation = global + mean(cached pseudo-gradients) * lr")


def test_int_buffer_passthrough():
    device = torch.device("cpu")
    global_model = TinyNet()
    global_model.steps.fill_(7)
    mifa = MIFA(global_model, device, _args(), params={})

    client_model = TinyNet()
    client_model.load_state_dict(global_model.state_dict())
    client_model.steps.fill_(99)          # divergent int buffer must NOT be averaged
    mifa.update_mifa(client=SimpleNamespace(cid=0, model=client_model),
                     global_model=global_model)
    new_weights = mifa.aggregation_mifa(global_model=global_model, rounds=0)

    state_keys = list(global_model.state_dict().keys())
    got_buf = new_weights[state_keys.index("steps")]
    assert got_buf.dtype == torch.long and int(got_buf.item()) == 7, \
        "integer buffer must pass through from the global model"
    print("[ok] MIFA integer buffers pass through (no division on int tensors)")


def test_lr_defaults_to_client_lr():
    mifa = MIFA(TinyNet(), torch.device("cpu"), _args(lr=0.25), params={})
    assert abs(mifa.optimizer.get_current_lr() - 0.25) < 1e-12
    mifa2 = MIFA(TinyNet(), torch.device("cpu"), _args(lr=0.25),
                 params={"mifa_lr": 0.08})
    assert abs(mifa2.optimizer.get_current_lr() - 0.08) < 1e-12
    print("[ok] MIFA pseudo-gradient scale defaults to client lr, param override works")


if __name__ == "__main__":
    test_aggregation_matches_closed_form()
    test_int_buffer_passthrough()
    test_lr_defaults_to_client_lr()
    print("\nAll MIFA tests passed.")
