"""Tests for tptr.host: forward values, shape errors, and gradients.

Gradients are checked against central finite differences in float64, so a
wrong backward formula fails here rather than in a training run.
"""

import numpy as np
import pytest

from tptr import host
from tptr.host import ops


def _numeric_grad(f, x, g, eps=1e-6):
    """d/dx of sum(f(x) * g), by central differences."""
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        idx = it.multi_index
        orig = x[idx]
        x[idx] = orig + eps
        plus = np.sum(f(x) * g)
        x[idx] = orig - eps
        minus = np.sum(f(x) * g)
        x[idx] = orig
        grad[idx] = (plus - minus) / (2 * eps)
    return grad


def _rng(seed=0):
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# matmul
# ---------------------------------------------------------------------------

def test_matmul_matches_numpy():
    r = _rng()
    a, b = r.standard_normal((3, 4)), r.standard_normal((4, 5))
    np.testing.assert_allclose(ops.matmul(a, b), a @ b)


def test_matmul_rejects_bad_shapes():
    with pytest.raises(ValueError):
        ops.matmul(np.ones((3, 4)), np.ones((5, 6)))
    with pytest.raises(ValueError):
        ops.matmul(np.ones(4), np.ones((4, 5)))


@pytest.mark.parametrize("a_shape,b_shape", [((3, 4), (4, 2)), ((2, 3, 4), (4, 5)), ((1, 3, 4), (2, 4, 5))])
def test_matmul_grad(a_shape, b_shape):
    r = _rng(1)
    a, b = r.standard_normal(a_shape), r.standard_normal(b_shape)
    g = r.standard_normal(ops.matmul(a, b).shape)
    da, db = ops.matmul_grad(a, b, g)
    np.testing.assert_allclose(da, _numeric_grad(lambda x: ops.matmul(x, b), a.copy(), g), atol=1e-6)
    np.testing.assert_allclose(db, _numeric_grad(lambda x: ops.matmul(a, x), b.copy(), g), atol=1e-6)


# ---------------------------------------------------------------------------
# attention
# ---------------------------------------------------------------------------

def test_attention_rows_are_convex_combinations():
    r = _rng(2)
    q, k, v = r.standard_normal((2, 3, 4)), r.standard_normal((2, 5, 4)), np.eye(5)[None].repeat(2, 0)
    out = ops.attention(q, k, v)
    assert out.shape == (2, 3, 5)
    np.testing.assert_allclose(out.sum(axis=-1), 1.0, atol=1e-12)


def test_attention_default_scale_is_inverse_sqrt_dim():
    r = _rng(3)
    q, k, v = r.standard_normal((4, 8)), r.standard_normal((6, 8)), r.standard_normal((6, 2))
    np.testing.assert_allclose(ops.attention(q, k, v), ops.attention(q, k, v, scale=1 / np.sqrt(8)))


def test_attention_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        ops.attention(np.ones((2, 3)), np.ones((4, 5)), np.ones((4, 2)))
    with pytest.raises(ValueError):
        ops.attention(np.ones((2, 3)), np.ones((4, 3)), np.ones((5, 2)))


@pytest.mark.parametrize("scale", [None, 0.7])
def test_attention_grad(scale):
    r = _rng(4)
    q, k, v = r.standard_normal((3, 4)), r.standard_normal((5, 4)), r.standard_normal((5, 2))
    g = r.standard_normal((3, 2))
    dq, dk, dv = ops.attention_grad(q, k, v, g, scale=scale)
    np.testing.assert_allclose(dq, _numeric_grad(lambda x: ops.attention(x, k, v, scale), q.copy(), g), atol=1e-6)
    np.testing.assert_allclose(dk, _numeric_grad(lambda x: ops.attention(q, x, v, scale), k.copy(), g), atol=1e-6)
    np.testing.assert_allclose(dv, _numeric_grad(lambda x: ops.attention(q, k, x, scale), v.copy(), g), atol=1e-6)


# ---------------------------------------------------------------------------
# conv2d
# ---------------------------------------------------------------------------

def test_conv2d_identity_kernel_returns_input():
    x = _rng(5).standard_normal((2, 1, 4, 4))
    w = np.ones((1, 1, 1, 1))
    np.testing.assert_allclose(ops.conv2d(x, w), x)


def test_conv2d_matches_direct_sum():
    r = _rng(6)
    x = r.standard_normal((1, 2, 5, 5))
    w = r.standard_normal((3, 2, 3, 3))
    y = ops.conv2d(x, w, stride=2, padding=1)
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    expected = np.zeros((1, 3, 3, 3))
    for o in range(3):
        for i in range(3):
            for j in range(3):
                patch = xp[0, :, 2 * i:2 * i + 3, 2 * j:2 * j + 3]
                expected[0, o, i, j] = np.sum(patch * w[o])
    np.testing.assert_allclose(y, expected, atol=1e-12)


@pytest.mark.parametrize("stride,padding", [(1, 0), (1, 1), (2, 1)])
def test_conv2d_grad(stride, padding):
    r = _rng(7)
    x = r.standard_normal((2, 2, 5, 4))
    w = r.standard_normal((3, 2, 3, 2))
    g = r.standard_normal(ops.conv2d(x, w, stride, padding).shape)
    dx, dw = ops.conv2d_grad(x, w, g, stride, padding)
    np.testing.assert_allclose(dx, _numeric_grad(lambda t: ops.conv2d(t, w, stride, padding), x.copy(), g), atol=1e-5)
    np.testing.assert_allclose(dw, _numeric_grad(lambda t: ops.conv2d(x, t, stride, padding), w.copy(), g), atol=1e-5)


def test_conv2d_rejects_bad_args():
    with pytest.raises(ValueError):
        ops.conv2d(np.ones((1, 2, 4, 4)), np.ones((1, 3, 3, 3)))
    with pytest.raises(ValueError):
        ops.conv2d(np.ones((4, 4)), np.ones((1, 1, 1, 1)))


# ---------------------------------------------------------------------------
# layer_norm
# ---------------------------------------------------------------------------

def test_layer_norm_zero_mean_unit_variance():
    x = _rng(8).standard_normal((4, 16)) * 3 + 5
    y = ops.layer_norm(x)
    np.testing.assert_allclose(y.mean(axis=-1), 0.0, atol=1e-10)
    np.testing.assert_allclose(y.var(axis=-1), 1.0, atol=1e-4)


def test_layer_norm_affine():
    r = _rng(9)
    x = r.standard_normal((3, 6))
    gamma, beta = r.standard_normal(6), r.standard_normal(6)
    np.testing.assert_allclose(ops.layer_norm(x, gamma, beta), ops.layer_norm(x) * gamma + beta)


def test_layer_norm_grad_input_affine():
    r = _rng(10)
    x = r.standard_normal((3, 5))
    gamma, beta = r.standard_normal(5), r.standard_normal(5)
    g = r.standard_normal((3, 5))
    dx, dgamma, dbeta = ops.layer_norm_grad(x, g, gamma)
    np.testing.assert_allclose(dx, _numeric_grad(lambda t: ops.layer_norm(t, gamma, beta), x.copy(), g), atol=1e-6)
    np.testing.assert_allclose(
        dgamma, _numeric_grad(lambda t: ops.layer_norm(x, t, beta), gamma.copy(), g), atol=1e-6
    )
    np.testing.assert_allclose(dbeta, g.sum(axis=0))


def test_layer_norm_grad_without_affine():
    x = _rng(11).standard_normal((2, 7))
    g = _rng(12).standard_normal((2, 7))
    dx, dgamma, dbeta = ops.layer_norm_grad(x, g)
    assert dgamma is None and dbeta is None
    np.testing.assert_allclose(dx, _numeric_grad(ops.layer_norm, x.copy(), g), atol=1e-6)


# ---------------------------------------------------------------------------
# backend metadata
# ---------------------------------------------------------------------------

def test_host_backend_metadata():
    assert host.is_available()
    assert host.get_backend_name() == "host"
    assert host.is_op_supported("matmul")
    assert not host.is_op_supported("not_an_op")
    assert host.get_tpt_op_name("conv2d") == "conv2d"
    assert host.get_tpt_op_name("missing") is None
    assert host.get_supported_ops() == ["attention", "conv2d", "layer_norm", "matmul"]
