"""NumPy reference implementations of the TPT ops, with explicit gradients.

This replaces the removed JAX integration. JAX is Apache-2.0 only, which the
project's license policy does not allow, so the ops here use NumPy (BSD-3)
and hand-written backward passes instead of an autodiff framework.

Ops (all float arrays; gradients are for an upstream cotangent ``g``):
  - matmul(a, b)                    ``a @ b`` with batch broadcasting
  - attention(q, k, v, scale)       softmax(q k^T * scale) v
  - conv2d(x, w, stride, padding)   NCHW input, OIHW weights, no dilation
  - layer_norm(x, gamma, beta, eps) normalises over the last axis

Each op has a ``*_grad`` function returning the gradients with respect to its
inputs. These are host-side reference kernels: they do not dispatch to TPT
hardware yet, the same status as the software fallbacks in tptr.pytorch.ops.
"""

from __future__ import annotations

import numpy as np


def _unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum ``grad`` down to ``shape``, undoing numpy broadcasting."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, dim in enumerate(shape):
        if dim == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - x.max(axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=-1, keepdims=True)


# ---------------------------------------------------------------------------
# matmul
# ---------------------------------------------------------------------------

def matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matrix multiply of two arrays with at least two dimensions."""
    a = np.asarray(a)
    b = np.asarray(b)
    if a.ndim < 2 or b.ndim < 2:
        raise ValueError(f"matmul requires >=2-D arrays; got {a.ndim}D and {b.ndim}D")
    if a.shape[-1] != b.shape[-2]:
        raise ValueError(f"matmul shape mismatch: {a.shape} @ {b.shape}")
    return a @ b


def matmul_grad(a: np.ndarray, b: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gradients of ``a @ b`` with respect to ``a`` and ``b``."""
    a = np.asarray(a)
    b = np.asarray(b)
    g = np.asarray(g)
    grad_a = g @ np.swapaxes(b, -1, -2)
    grad_b = np.swapaxes(a, -1, -2) @ g
    return _unbroadcast(grad_a, a.shape), _unbroadcast(grad_b, b.shape)


# ---------------------------------------------------------------------------
# attention
# ---------------------------------------------------------------------------

def _attention_scale(q: np.ndarray, scale: float | None) -> float:
    return 1.0 / np.sqrt(q.shape[-1]) if scale is None else float(scale)


def attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, scale: float | None = None) -> np.ndarray:
    """Scaled dot-product attention: ``softmax(q @ k^T * scale) @ v``.

    Shapes: q ``[..., Lq, D]``, k ``[..., Lk, D]``, v ``[..., Lk, Dv]``.
    """
    q = np.asarray(q)
    k = np.asarray(k)
    v = np.asarray(v)
    if q.shape[-1] != k.shape[-1]:
        raise ValueError(f"attention head dims differ: q {q.shape}, k {k.shape}")
    if k.shape[-2] != v.shape[-2]:
        raise ValueError(f"attention key/value lengths differ: k {k.shape}, v {v.shape}")
    s = _attention_scale(q, scale)
    probs = _softmax((q @ np.swapaxes(k, -1, -2)) * s)
    return probs @ v


def attention_grad(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    g: np.ndarray,
    scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gradients of :func:`attention` with respect to ``q``, ``k`` and ``v``."""
    q = np.asarray(q)
    k = np.asarray(k)
    v = np.asarray(v)
    g = np.asarray(g)
    s = _attention_scale(q, scale)
    probs = _softmax((q @ np.swapaxes(k, -1, -2)) * s)
    grad_v = np.swapaxes(probs, -1, -2) @ g
    grad_p = g @ np.swapaxes(v, -1, -2)
    # Softmax backward: ds = p * (dp - sum(dp * p)) along the key axis.
    grad_s = probs * (grad_p - (grad_p * probs).sum(axis=-1, keepdims=True))
    grad_q = (grad_s @ k) * s
    grad_k = (np.swapaxes(grad_s, -1, -2) @ q) * s
    return grad_q, grad_k, grad_v


# ---------------------------------------------------------------------------
# conv2d
# ---------------------------------------------------------------------------

def _im2col(x: np.ndarray, kh: int, kw: int, stride: int, padding: int):
    n, c, h, w = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    ho = (h + 2 * padding - kh) // stride + 1
    wo = (w + 2 * padding - kw) // stride + 1
    cols = np.empty((n, c, kh, kw, ho, wo), dtype=x.dtype)
    for i in range(kh):
        for j in range(kw):
            cols[:, :, i, j] = xp[:, :, i:i + stride * ho:stride, j:j + stride * wo:stride]
    return cols.reshape(n, c * kh * kw, ho * wo), ho, wo


def _check_conv_args(x: np.ndarray, w: np.ndarray, stride: int, padding: int) -> None:
    if x.ndim != 4 or w.ndim != 4:
        raise ValueError(f"conv2d expects NCHW input and OIHW weights; got {x.shape} and {w.shape}")
    if x.shape[1] != w.shape[1]:
        raise ValueError(f"conv2d channel mismatch: input {x.shape[1]}, weights {w.shape[1]}")
    if stride < 1 or padding < 0:
        raise ValueError("conv2d requires stride >= 1 and padding >= 0")


def conv2d(x: np.ndarray, w: np.ndarray, stride: int = 1, padding: int = 0) -> np.ndarray:
    """2-D convolution. x ``[N, C, H, W]``, w ``[O, C, kh, kw]``."""
    x = np.asarray(x)
    w = np.asarray(w)
    _check_conv_args(x, w, stride, padding)
    o, _, kh, kw = w.shape
    cols, ho, wo = _im2col(x, kh, kw, stride, padding)
    w2 = w.reshape(o, -1)
    y = np.matmul(w2, cols)  # [N, O, Ho*Wo]
    return y.reshape(x.shape[0], o, ho, wo)


def conv2d_grad(
    x: np.ndarray, w: np.ndarray, g: np.ndarray, stride: int = 1, padding: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Gradients of :func:`conv2d` with respect to the input and the weights."""
    x = np.asarray(x)
    w = np.asarray(w)
    g = np.asarray(g)
    _check_conv_args(x, w, stride, padding)
    n, c, h, wd = x.shape
    o, _, kh, kw = w.shape
    cols, ho, wo = _im2col(x, kh, kw, stride, padding)
    g2 = g.reshape(n, o, ho * wo)
    w2 = w.reshape(o, -1)
    grad_w = np.matmul(g2, np.swapaxes(cols, 1, 2)).sum(axis=0).reshape(w.shape)
    grad_cols = np.matmul(w2.T, g2).reshape(n, c, kh, kw, ho, wo)
    # col2im: scatter-add the column gradients back onto the padded input.
    grad_xp = np.zeros((n, c, h + 2 * padding, wd + 2 * padding), dtype=grad_cols.dtype)
    for i in range(kh):
        for j in range(kw):
            grad_xp[:, :, i:i + stride * ho:stride, j:j + stride * wo:stride] += grad_cols[:, :, i, j]
    grad_x = grad_xp[:, :, padding:padding + h, padding:padding + wd]
    return grad_x, grad_w


# ---------------------------------------------------------------------------
# layer_norm
# ---------------------------------------------------------------------------

def layer_norm(
    x: np.ndarray,
    gamma: np.ndarray | None = None,
    beta: np.ndarray | None = None,
    eps: float = 1e-5,
) -> np.ndarray:
    """Layer normalisation over the last axis, with optional affine parameters."""
    x = np.asarray(x)
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    y = (x - mean) / np.sqrt(var + eps)
    if gamma is not None:
        y = y * np.asarray(gamma)
    if beta is not None:
        y = y + np.asarray(beta)
    return y


def layer_norm_grad(
    x: np.ndarray,
    g: np.ndarray,
    gamma: np.ndarray | None = None,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Gradients of :func:`layer_norm`: ``(dx, dgamma, dbeta)``.

    ``dgamma`` and ``dbeta`` are None when ``gamma`` is None. If the layer
    uses a ``beta`` without a ``gamma``, its gradient is ``g`` summed over all
    leading axes, which the caller computes directly.
    """
    x = np.asarray(x)
    g = np.asarray(g)
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    xhat = (x - mean) * inv_std
    dxhat = g if gamma is None else g * np.asarray(gamma)
    dx = inv_std * (
        dxhat
        - dxhat.mean(axis=-1, keepdims=True)
        - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True)
    )
    if gamma is None:
        return dx, None, None
    reduce_axes = tuple(range(x.ndim - 1))
    dgamma = (g * xhat).sum(axis=reduce_axes)
    dbeta = g.sum(axis=reduce_axes)
    return dx, dgamma, dbeta


__all__ = [
    "attention",
    "attention_grad",
    "conv2d",
    "conv2d_grad",
    "layer_norm",
    "layer_norm_grad",
    "matmul",
    "matmul_grad",
]
