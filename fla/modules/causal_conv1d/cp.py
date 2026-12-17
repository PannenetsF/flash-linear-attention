# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fla.ops.cp.comm import send_recv, send_recv_zigzag
from fla.ops.utils import prepare_chunk_indices
from fla.utils import input_guard
from fla.utils.custom_op import (
    custom_op_ctx,
    empty_dummy,
    make_contiguous,
    needs_backward,
    varlen_meta_token,
)

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext


@torch.library.custom_op("fla::causal_conv1d_cp_fwd", mutates_args=())
def _causal_conv1d_cp_fwd_op(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    residual: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    activation: str | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    chunk_size: int,
    save_for_bwd: bool = True,
    meta_token: torch.Tensor | None = None,
) -> torch.Tensor:
    from fla.modules.causal_conv1d.ops import _has_non_standard_layout, causal_conv1d_fwd

    with custom_op_ctx(
        x,
        meta_token=meta_token,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        save_for_bwd=save_for_bwd,
    ):
        weight, bias, residual, initial_state, cu_seqlens, chunk_indices = make_contiguous(
            weight, bias, residual, initial_state, cu_seqlens, chunk_indices,
        )
        if cu_seqlens is not None and chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        layout_fallback = _has_non_standard_layout(x=x)
        y, _ = causal_conv1d_fwd(
            x=x,
            weight=weight,
            bias=bias,
            residual=residual,
            initial_state=initial_state,
            output_final_state=False,
            activation=activation,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
            layout_fallback=layout_fallback,
        )
        return y


@_causal_conv1d_cp_fwd_op.register_fake
def _causal_conv1d_cp_fwd_fake(
    x, weight, bias, residual, initial_state, activation,
    cu_seqlens, cu_seqlens_cpu, chunk_indices, chunk_size, save_for_bwd=True, meta_token=None,
):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


@torch.library.custom_op("fla::causal_conv1d_cp_bwd", mutates_args=())
def _causal_conv1d_cp_bwd_op(
    x: torch.Tensor,
    dy: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    residual: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    activation: str | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    chunk_size: int,
    meta_token: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from fla.modules.causal_conv1d.ops import _has_non_standard_layout, causal_conv1d_bwd

    with custom_op_ctx(x, cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu, for_backward=True, meta_token=meta_token):
        weight, bias, residual, initial_state, cu_seqlens, chunk_indices = make_contiguous(
            weight, bias, residual, initial_state, cu_seqlens, chunk_indices,
        )
        if cu_seqlens is not None and chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        layout_fallback = _has_non_standard_layout(x=x)
        dx, dw, db, _dr, dh0 = causal_conv1d_bwd(
            x=x,
            dy=dy,
            dht=None,
            weight=weight,
            bias=bias,
            residual=residual,
            initial_state=initial_state,
            activation=activation,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
            layout_fallback=layout_fallback,
        )
        return (
            dx,
            dw if dw is not None else empty_dummy(x),
            db if db is not None else empty_dummy(x),
            dh0 if dh0 is not None else empty_dummy(x),
        )


@_causal_conv1d_cp_bwd_op.register_fake
def _causal_conv1d_cp_bwd_fake(
    x, dy, weight, bias, residual, initial_state, activation,
    cu_seqlens, cu_seqlens_cpu, chunk_indices, chunk_size,
    meta_token=None,
):
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty_like(weight, memory_format=torch.contiguous_format) if weight is not None else empty_dummy(x),
        torch.empty_like(bias, memory_format=torch.contiguous_format) if bias is not None else empty_dummy(x),
        torch.empty_like(initial_state, memory_format=torch.contiguous_format) if initial_state is not None else empty_dummy(x),
    )


def _causal_conv1d_cp_setup_context(ctx, inputs, output):
    (
        x, weight, bias, residual, initial_state, activation,
        cu_seqlens, cu_seqlens_cpu, chunk_indices, chunk_size, _save_for_bwd, meta_token,
    ) = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x, weight, bias, residual, initial_state, cu_seqlens, cu_seqlens_cpu, chunk_indices, meta_token)
    ctx.activation = activation
    ctx.chunk_size = chunk_size
    ctx.has_weight = weight is not None
    ctx.has_bias = bias is not None
    ctx.has_residual = residual is not None
    ctx.has_initial_state = initial_state is not None


def _causal_conv1d_cp_backward(ctx, dy):
    x, weight, bias, residual, initial_state, cu_seqlens, cu_seqlens_cpu, chunk_indices, meta_token = ctx.saved_tensors
    if dy is None:
        dy = torch.zeros_like(x, memory_format=torch.contiguous_format)
    dx, dw, db, dh0 = _causal_conv1d_cp_bwd_op(
        x, dy, weight, bias, residual, initial_state, ctx.activation,
        cu_seqlens, cu_seqlens_cpu, chunk_indices, ctx.chunk_size,
        meta_token,
    )
    return (
        dx,
        dw if ctx.has_weight else None,
        db if ctx.has_bias else None,
        dy if ctx.has_residual else None,
        dh0 if ctx.has_initial_state else None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


_causal_conv1d_cp_fwd_op.register_autograd(
    _causal_conv1d_cp_backward,
    setup_context=_causal_conv1d_cp_setup_context,
)


@input_guard(no_guard_contiguous=['x', 'chunk_indices'])
def causal_conv1d_cp(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    chunk_indices: torch.Tensor | None = None,
    cp_context: FLACPContext | None = None,
    chunk_size: int | None = None,
    backend: str = 'triton',
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply causal convolution with cross-rank history and gradient exchange.

    Args:
        x (torch.Tensor):
            Local input of shape `[1, T, D]`.
        weight (torch.Tensor):
            Convolution weights of shape `[D, W]`.
        bias (torch.Tensor, Optional):
            Bias of shape `[D]`. Default: `None`.
        activation (str, Optional):
            Output activation: `None`, `silu`, or `swish`. Default: `None`.
        chunk_indices (torch.Tensor, Optional):
            Precomputed chunk indices for the Triton backend. Default: `None`.
        cp_context (FLACPContext, Optional):
            Required CP context with cumulative sequence lengths and convolution width. Default: `None`.
        chunk_size (int, Optional):
            Triton chunk size; `None` selects 64. Default: `None`.
        backend (str, Optional):
            Convolution backend: `triton`, `cuda`, or `mix`. `mix` retains the Triton CP path.
            CUDA requires contiguous layout, width 2–4, and at least `W - 1` tokens per rank. Default: `'triton'`.
        residual (torch.Tensor, Optional):
            Residual added to the output, of shape `[1, T, D]`. Default: `None`.

    Returns:
        torch.Tensor:
            Local output of shape `[1, T, D]`.
    """
    if cp_context is None:
        raise ValueError("`cp_context` must be provided for `causal_conv1d_cp`.")
    if cp_context.conv1d_kernel_size is None:
        raise ValueError("`cp_context.conv1d_kernel_size` must be provided for `causal_conv1d_cp`.")
    if cp_context.cu_seqlens is None:
        raise ValueError("`cp_context.cu_seqlens` must be provided for `causal_conv1d_cp`.")
    if backend == 'mix':
        backend = 'triton'
    if backend not in ('triton', 'cuda'):
        raise ValueError(f"Unsupported CP convolution backend: {backend!r}; expected 'triton', 'cuda', or 'mix'.")
    if backend == 'cuda':
        from fla.modules.causal_conv1d.backends.cuda.cp import causal_conv1d_cuda_cp

        return causal_conv1d_cuda_cp(
            x=x,
            weight=weight,
            bias=bias,
            residual=residual,
            activation=activation,
            cp_context=cp_context,
        )

    chunk_size = chunk_size or 64
    cu_seqlens = cp_context.cu_seqlens
    cu_seqlens_cpu = cp_context.cu_seqlens_cpu

    D, W = weight.shape
    group = cp_context.group
    has_cp = group is not None and W > 1
    if has_cp and (x.ndim != 3 or x.shape[0] != 1):
        raise ValueError(f"CP requires input shape [1, T, D], got {tuple(x.shape)}.")

    N = len(cu_seqlens) - 1
    initial_state = None
    if has_cp and cp_context.layout != 'zigzag':
        x, recv = send_recv(x=x, group=group, length=W - 1)
        valid_len = 0 if cp_context.is_first_rank else min(W - 1, cp_context.pre_num_conv_tokens or 0)
        if valid_len > 0:
            initial_state = F.pad(recv[:, -valid_len:].transpose(1, 2), (W - valid_len, 0, 0, 0, 0, N - 1))
    elif has_cp:
        x, front, back = send_recv_zigzag(x=x, group=group, length=W - 1)
        front_valid = 0 if cp_context.is_first_by_part[0] else min(W - 1, cp_context.pre_num_conv_tokens_by_part[0])
        back_valid = 0 if cp_context.is_first_by_part[1] else min(W - 1, cp_context.pre_num_conv_tokens_by_part[1])
        if front_valid > 0 or back_valid > 0:
            front_num_seqs = cp_context.front_num_seqs
            back_num_seqs = N - front_num_seqs
            front_pad = (W - front_valid, 0, 0, 0, 0, front_num_seqs - 1)
            back_pad = (W - back_valid, 0, 0, 0, 0, back_num_seqs - 1)
            front_state = (
                F.pad(front[:, -front_valid:].transpose(1, 2), front_pad)
                if front_valid > 0 else x.new_zeros(front_num_seqs, D, W)
            )
            back_state = (
                F.pad(back[:, -back_valid:].transpose(1, 2), back_pad)
                if back_valid > 0 else x.new_zeros(back_num_seqs, D, W)
            )
            initial_state = torch.cat((front_state, back_state), dim=0)

    if not torch.compiler.is_compiling():
        # import here to avoid circular dependency
        from fla.modules.causal_conv1d.ops import CausalConv1dFunction

        if chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens=cu_seqlens, chunk_size=chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        y, _ = CausalConv1dFunction.apply(
            x,
            weight,
            bias,
            residual,
            initial_state,
            False,
            activation,
            cu_seqlens,
            cu_seqlens_cpu,
            chunk_indices,
            chunk_size,
        )
        return y

    meta_token = varlen_meta_token(cu_seqlens, cu_seqlens_cpu)
    return _causal_conv1d_cp_fwd_op(
        x,
        weight,
        bias,
        residual,
        initial_state,
        activation,
        cu_seqlens,
        cu_seqlens_cpu,
        chunk_indices,
        int(chunk_size),
        needs_backward(x, weight, bias, residual, initial_state),
        meta_token,
    )
