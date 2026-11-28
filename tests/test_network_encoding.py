"""Stage 2 network layer encoding tests.

Seams (agreed in .scratch/gelu-stage2/SPEC.md):
- Unit: encode_network(net, xp, model) -> NetworkEncoding, and
  verify_box(model, outputs, lb, ub, time_limit, tol) -> Verdict.
- E2E: the Task 1 entry point in main.py on real corpus specs.

Tests check external behaviour only: verdicts, margins, and soundness
properties of the encoding.
"""

import gurobipy as gp
import numpy as np
from gurobipy import GRB
import pytest
import torch
from torch import nn

from project_code.encoder.network import NetworkEncoding, encode_network


def _quiet_model():
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    return gp.Model("test", env=env), env


def _fix(v, value):
    v.LB = value
    v.UB = value


def _objective_range(model, var):
    model.setObjective(var, GRB.MINIMIZE)
    model.optimize()
    if model.Status not in (GRB.OPTIMAL, GRB.USER_OBJ_LIMIT, GRB.TIME_LIMIT):
        # The point audit must judge the encoding, not solver artifacts.
        model.reset()
        model.Params.Presolve = 0
        model.optimize()
        model.Params.Presolve = -1
    assert model.SolCount > 0, f"audit point infeasible, status {model.Status}"
    lo = model.ObjVal
    model.setObjective(var, GRB.MAXIMIZE)
    model.optimize()
    assert model.SolCount > 0, f"audit point infeasible, status {model.Status}"
    hi = model.ObjVal
    return lo, hi


def test_linear_network_outputs_are_affine_in_inputs():
    model, env = _quiet_model()
    xp = tuple(model.addVar(lb=-5.0, ub=5.0, name=f"x{i}") for i in range(3))
    net = nn.Sequential(nn.Linear(3, 2))
    with torch.no_grad():
        net[0].weight.copy_(torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.5, 0.0]]))
        net[0].bias.copy_(torch.tensor([0.5, -0.25]))

    enc = encode_network(net, xp, model)
    model.update()

    assert isinstance(enc, NetworkEncoding)
    assert len(enc.outputs) == 2

    values = (0.7, -1.2, 0.3)
    for v, x in zip(xp, values):
        _fix(v, x)
    model.update()

    expected = (0.7 + 2.0 * -1.2 + 3.0 * 0.3 + 0.5, -0.7 + 0.5 * -1.2 - 0.25)
    for out, want in zip(enc.outputs, expected):
        lo, hi = _objective_range(model, out)
        assert abs(lo - want) < 1e-9
        assert abs(hi - want) < 1e-9
    env.dispose()


def _unfix(v, lo=-3.0, hi=3.0):
    v.LB = lo
    v.UB = hi


def _forward(net, x):
    """True network output for one input vector."""
    with torch.no_grad():
        return net(torch.tensor(x, dtype=torch.float64).unsqueeze(0)).squeeze(0).numpy()


def test_gelu_encoding_output_range_contains_true_outputs():
    """Point audit: the encoded relaxation must contain the true network."""
    torch.manual_seed(0)
    net = nn.Sequential(
        nn.Linear(2, 3),
        nn.GELU(approximate="tanh"),
        nn.Linear(3, 2),
    ).double()
    model, env = _quiet_model()
    xp = tuple(model.addVar(lb=-3.0, ub=3.0, name=f"x{i}") for i in range(2))
    enc = encode_network(net, xp, model)
    model.update()

    rng = np.random.default_rng(1)
    for _ in range(25):
        x = rng.uniform(-3.0, 3.0, size=2)
        true_out = _forward(net, x)
        for v, xi in zip(xp, x):
            _fix(v, xi)
        model.update()
        for j, out in enumerate(enc.outputs):
            lo, hi = _objective_range(model, out)
            assert lo - 1e-9 <= true_out[j] <= hi + 1e-9, (
                x, j, lo, true_out[j], hi,
            )
        for v in xp:
            _unfix(v)
    env.dispose()


def test_verify_box_proves_wide_box():
    from project_code.encoder.network import verify_box

    net = nn.Sequential(nn.Linear(2, 2)).double()
    with torch.no_grad():
        net[0].weight.copy_(torch.tensor([[0.5, 0.0], [0.0, 0.5]]))
        net[0].bias.copy_(torch.tensor([0.0, 0.0]))

    model, env = _quiet_model()
    xp = tuple(model.addVar(lb=-3.0, ub=3.0, name=f"x{i}") for i in range(2))
    enc = encode_network(net, xp, model)
    model.update()

    verdict = verify_box(model, enc.outputs, [-10.0, -10.0], [10.0, 10.0], 30.0, 1e-6)
    assert verdict.verified is True
    assert verdict.status == "verified"
    assert verdict.worst_margin <= 1e-6
    assert verdict.solves_run == 4
    env.dispose()


def test_verify_box_returns_real_witness_on_violating_box():
    from project_code.encoder.network import verify_box

    net = nn.Sequential(nn.Linear(2, 2)).double()
    with torch.no_grad():
        net[0].weight.copy_(torch.tensor([[0.5, 0.0], [0.0, 0.5]]))
        net[0].bias.copy_(torch.tensor([0.0, 0.0]))

    model, env = _quiet_model()
    xp = tuple(model.addVar(lb=-3.0, ub=3.0, name=f"x{i}") for i in range(2))
    enc = encode_network(net, xp, model)
    model.update()

    # Output 0 can reach 1.5; the box wall at 0.4 is violated by inputs with
    # x0 > 0.8.
    verdict = verify_box(
        model, enc.outputs, [-10.0, -10.0], [0.4, 10.0], 30.0, 1e-6, inputs=xp
    )
    assert verdict.verified is False
    assert verdict.status == "witness"
    assert verdict.worst_margin > 1e-6
    assert verdict.witness_inputs is not None

    true_out = _forward(net, verdict.witness_inputs)
    assert true_out[0] > 0.4
    env.dispose()


def test_batchnorm_residual_gelu_encoding_contains_true_outputs():
    """Point audit through the descriptor grammar modifiers bn and res."""
    from project_code.networks import ResidualBlock

    torch.manual_seed(4)
    net = nn.Sequential(
        nn.Linear(2, 3),
        nn.BatchNorm1d(3),
        nn.GELU(approximate="tanh"),
        ResidualBlock(nn.Sequential(nn.Linear(3, 3), nn.GELU(approximate="tanh"))),
        nn.Linear(3, 2),
    ).double()
    net.eval()

    with torch.no_grad():
        bn = net[1]
        bn.weight.copy_(torch.tensor([1.2, 0.8, 1.5]))
        bn.bias.copy_(torch.tensor([0.1, -0.2, 0.0]))
        bn.running_mean.copy_(torch.tensor([0.3, -0.1, 0.2]))
        bn.running_var.copy_(torch.tensor([0.5, 2.0, 1.0]))

    model, env = _quiet_model()
    xp = tuple(model.addVar(lb=-3.0, ub=3.0, name=f"x{i}") for i in range(2))
    enc = encode_network(net, xp, model)
    model.update()

    rng = np.random.default_rng(5)
    for _ in range(25):
        x = rng.uniform(-3.0, 3.0, size=2)
        true_out = _forward(net, x)
        for v, xi in zip(xp, x):
            _fix(v, xi)
        model.update()
        for j, out in enumerate(enc.outputs):
            lo, hi = _objective_range(model, out)
            assert lo - 1e-9 <= true_out[j] <= hi + 1e-9, (
                x, j, lo, true_out[j], hi,
            )
        for v in xp:
            _unfix(v)
    env.dispose()


def test_relu_encoding_output_range_contains_true_outputs():
    """Point audit through ReLU, including dead and passing neurons."""
    torch.manual_seed(2)
    net = nn.Sequential(
        nn.Linear(2, 4),
        nn.ReLU(),
        nn.Linear(4, 2),
    ).double()
    with torch.no_grad():
        # Neuron 0 is dead for all inputs in the box: weight positive,
        # strongly negative bias. Neuron 1 always passes.
        net[0].bias.copy_(torch.tensor([-10.0, 0.0, 0.5, 0.0]))
        net[0].weight.copy_(torch.tensor([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 2.0]]))

    model, env = _quiet_model()
    xp = tuple(model.addVar(lb=-3.0, ub=3.0, name=f"x{i}") for i in range(2))
    enc = encode_network(net, xp, model)
    model.update()

    rng = np.random.default_rng(3)
    for _ in range(25):
        x = rng.uniform(-3.0, 3.0, size=2)
        true_out = _forward(net, x)
        for v, xi in zip(xp, x):
            _fix(v, xi)
        model.update()
        for j, out in enumerate(enc.outputs):
            lo, hi = _objective_range(model, out)
            assert lo - 1e-9 <= true_out[j] <= hi + 1e-9, (
                x, j, lo, true_out[j], hi,
            )
        for v in xp:
            _unfix(v)
    env.dispose()
