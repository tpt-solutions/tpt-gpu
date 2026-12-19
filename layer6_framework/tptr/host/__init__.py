"""
TPT host reference ops (tptr.host).

Replaces the removed JAX integration. The op implementations are NumPy
(BSD-3) with hand-written gradients, in ``tptr.host.ops``. Import them there:

    from tptr.host import ops
    y = ops.matmul(a, b)
    da, db = ops.matmul_grad(a, b, dy)

The op-name table mirrors ``tptr.pytorch.ops._OP_MAP`` so both framework
backends map names to the same TPT kernels. These are host-side reference
kernels; they do not dispatch to TPT hardware yet.
"""

from __future__ import annotations

import importlib.util

HOST_BACKEND_NAME = "host"

# Op-name table, mirroring tptr.pytorch.ops._OP_MAP for the ops implemented here.
_OP_MAP: dict[str, str] = {
    "matmul": "matmul",
    "attention": "attention",
    "conv2d": "conv2d",
    "layer_norm": "layer_norm",
}


def is_available() -> bool:
    """Check whether NumPy, which the host ops need, is importable."""
    return importlib.util.find_spec("numpy") is not None


def get_backend_name() -> str:
    return HOST_BACKEND_NAME


def get_supported_ops() -> list[str]:
    """Names of the ops implemented by the host backend."""
    return sorted(_OP_MAP)


def is_op_supported(op: str) -> bool:
    """Check whether the host backend implements ``op``."""
    return op in _OP_MAP


def get_tpt_op_name(op: str) -> str | None:
    """TPT kernel name for ``op``, or None if unsupported."""
    return _OP_MAP.get(op)


__all__ = [
    "HOST_BACKEND_NAME",
    "get_backend_name",
    "get_supported_ops",
    "get_tpt_op_name",
    "is_available",
    "is_op_supported",
]
