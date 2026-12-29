import numpy as np
import pytest
import torch

from composite.designer3 import PAIRS, SWING, TURNS, Designer, Hands, design, grid_turns, settle
from composite.gradient3 import INNER, Gradient
from composite.problems3 import make, moving_spot
from composite.rollout3 import Matrix, fall, starts
from composite.solver3 import Options, Setup, condition, simulate
from composite.teach3 import Muon

N = 16


@pytest.fixture(scope="module")
def problem():
    return make("train", 5, N)


def random_net(**form):
    torch.manual_seed(0)
    net = Designer(**(dict(width=8, blocks=1, coarse_width=8) | (form or dict(spread=True))))
    for part in (net.fine, *(net.coarse if net.settings["own"] else [net.coarse])):
        torch.nn.init.normal_(part[-1].weight, std=0.3)
    for part in [g.net for g in net.guide] if net.settings["whole"] else []:
        torch.nn.init.normal_(part[-1].weight, std=0.1)
    return net


@pytest.mark.parametrize("form", (dict(width=8, coarse_width=8, whole=True), dict(width=0, coarse_width=0)))
def test_an_untrained_network_is_the_tuned_standard_method(problem, form):
    r, one, two = (np.zeros_like(problem.d) for _ in range(3))
    r[INNER] = np.random.default_rng(0).standard_normal((N,) * 3)
    condition(Setup(problem, Options(swing=SWING)).data, r, one)
    condition(Setup(problem, Options(), **design(Designer(**form))).data, r, two)
    assert np.allclose(one, two, rtol=1e-4, atol=1e-6 * np.abs(one).max())


@pytest.mark.parametrize("form", (dict(spread=True), dict(logs=True, groups=4), dict(logs=True, own=2, half=True, whole=True)))
def test_any_network_gives_a_valid_solver(problem, form):
    net, spots = random_net(**form), moving_spot("train", 5, 5, N)
    setup = Setup(problem, Options(single=False), **design(net))
    rng = np.random.default_rng(0)
    a, b, Ma, Mb = (np.zeros_like(problem.d) for _ in range(4))
    a[INNER], b[INNER] = rng.standard_normal((2, N, N, N))
    condition(setup.data, a, Ma), condition(setup.data, b, Mb)
    assert np.isclose((a * Mb).sum(), (b * Ma).sum(), rtol=1e-6) and (a * Ma).sum() > 0 and (b * Mb).sum() > 0
    W = setup.data[0][0][6][INNER]
    assert np.allclose(W[::2, ::2, ::2, 0], 1)
    plain, learned = simulate(problem, Setup(problem, Options()), spots, 5), simulate(problem, setup, spots, 5)
    assert learned.residuals.max() <= 1e-8
    assert np.abs(plain.last - learned.last).max() < 1e-5 * np.abs(plain.last).max()


def test_training_sees_the_same_solver(problem):
    net, spots = random_net(), moving_spot("train", 5, 4, N)
    start = starts(problem, Setup(problem, Options()), spots, 4)[2]
    hands, out = Hands(net), np.zeros_like(problem.d)
    run = Gradient(problem, hands.passes, hands.choose)
    condition(Setup(problem, Options(), **design(net)).data, start[0], out)
    assert np.allclose(run.apply(start[0]), out, rtol=1e-4, atol=1e-6 * np.abs(out).max())


@pytest.mark.parametrize("form", (dict(spread=True), dict(logs=True, own=1, whole=True, width=24, coarse_width=24, alike=2)))
def test_the_gradient_reaches_the_network(problem, form):
    """Relaxations do not change the coarse matrices, so their gradient is exact and can be compared with differences."""
    net, spots = random_net(**form), moving_spot("train", 5, 4, N)
    start, matrix = starts(problem, Setup(problem, Options()), spots, 4)[2], Matrix(problem)
    bias = net.fine[-1].bias
    move = torch.zeros_like(bias)
    move[:16] = torch.randn(16)

    def value(learn=False):
        hands = Hands(net, learn)
        run = Gradient(problem, hands.passes, hands.choose, kind=np.float64)
        return fall(run, matrix, start, 4)[-1], run, hands
    loss, run, hands = value(True)
    loss.backward()
    hands.send_back(run.finish())
    slope, step, values = float((bias.grad * move).sum()), 1e-2, []
    for sign in (1, -1):
        with torch.no_grad():
            bias += sign * step * move
            values.append(float(value()[0]))
            bias -= sign * step * move
    assert np.isclose((values[0] - values[1]) / (2 * step), slope, rtol=2e-2)
    assert all(float(q.grad.abs().sum()) > 0 for q in net.parameters() if q.dim() > 1) and len(PAIRS) == 26


def test_muon_moves_every_direction_of_a_layer_by_the_same_amount():
    layer = torch.nn.Parameter(torch.randn(4, 3, 2, 2, 2))
    before = layer.detach().clone()
    layer.grad = torch.randn_like(layer) * torch.tensor([1, 10, 100, 1000.0]).view(4, 1, 1, 1, 1)
    slope = layer.grad.clone()
    Muon([layer], lr=0.1).step()
    move = (before - layer.detach()).flatten(1)
    assert np.allclose((move @ move.T).numpy(), 0.01 * np.eye(4), atol=1e-5) and float((move * slope.flatten(1)).sum()) > 0


def test_turning_the_material_turns_the_answers():
    net = random_net(width=12, coarse_width=12, logs=True, own=1, whole=True, alike=2)
    rng, turn = np.random.default_rng(0), lambda v, t: v.permute(0, *(1 + t).tolist())
    grids = [[torch.from_numpy(rng.uniform(0, 1, (count, m, m, m))).float() for count in (own, 26)] for own, m in ((82, 8), (242, 4))]
    plain = [net(k, *given) for k, given in enumerate(grids)]
    for g, t in enumerate(TURNS):
        for k, (x, W) in enumerate(grids):
            inputs, outputs = grid_turns(True, k > 0)
            order, pairs = np.argsort(inputs[g][:len(x)]), np.argsort(outputs[g][-26:])
            r, n = net(k, turn(x, t)[order], turn(W, t)[pairs])
            assert torch.allclose(r, turn(plain[k][0], t), atol=1e-5) and torch.allclose(n, turn(plain[k][1], t)[pairs], atol=1e-5)


def test_a_settled_network_gives_the_same_solver(problem):
    form = dict(width=12, coarse_width=12, logs=True, own=2, half=True, whole=True, alike=2)
    r, one, two = (np.zeros_like(problem.d) for _ in range(3))
    r[INNER] = np.random.default_rng(0).standard_normal((N,) * 3)
    net = random_net(**form)
    condition(Setup(problem, Options(), **design(net)).data, r, one)
    condition(Setup(problem, Options(), **design(settle(net))).data, r, two)
    assert np.array_equal(one, two)
