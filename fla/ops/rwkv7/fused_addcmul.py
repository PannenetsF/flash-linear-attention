# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import logging
import os
import sys

import torch
import triton
import triton.language as tl

from fla.utils import IS_AMD, IS_ARM, autocast_custom_bwd, autocast_custom_fwd, autotune_cache_kwargs, input_guard
from fla.utils.custom_op import call_contiguous_op, custom_op_ctx, empty_dummy, make_contiguous

logger = logging.getLogger(__name__)

NUM_WARPS_AUTOTUNE = [2, 4, 8, 16] if IS_AMD else [2, 4, 8, 16, 32]
FLA_USE_COMPILE = os.getenv('FLA_USE_COMPILE', '1').lower() in ('1', 'true', 'yes')
if FLA_USE_COMPILE and sys.version_info < ((3, 11) if IS_ARM else (3, 10)):
    logger.warning(f'torch.compile requires Python >= {"3.11" if IS_ARM else "3.10"}, using eager execution instead')
    FLA_USE_COMPILE = False


@triton.heuristics({
    'HAS_XG': lambda args: args['xg'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({'BT': BT}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in NUM_WARPS_AUTOTUNE
        for num_stages in [1, 2, 3]
        for BT in [2, 4, 8]
    ],
    key=['BD', 'HAS_XG'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def fused_addcmul_fwd_kernel(
    x,
    delta,
    xr,
    xw,
    xk,
    xv,
    xa,
    xg,
    yr,
    yw,
    yk,
    yv,
    ya,
    yg,
    T,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    HAS_XG: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    o_t = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BD).to(tl.int64)
    m_t = o_t < T
    m_d = o_d < D
    m_x = m_t[:, None] & m_d[None, :]
    o_x = o_t[:, None] * D + o_d[None, :]

    b_x = tl.load(x + o_x, mask=m_x, other=0.)
    b_delta = tl.load(delta + o_x, mask=m_x, other=0.)
    b_xr = tl.load(xr + o_d, mask=m_d, other=0.)
    b_xw = tl.load(xw + o_d, mask=m_d, other=0.)
    b_xk = tl.load(xk + o_d, mask=m_d, other=0.)
    b_xv = tl.load(xv + o_d, mask=m_d, other=0.)
    b_xa = tl.load(xa + o_d, mask=m_d, other=0.)

    b_yr = tl.fma(b_delta, b_xr[None, :], b_x)
    b_yw = tl.fma(b_delta, b_xw[None, :], b_x)
    b_yk = tl.fma(b_delta, b_xk[None, :], b_x)
    b_yv = tl.fma(b_delta, b_xv[None, :], b_x)
    b_ya = tl.fma(b_delta, b_xa[None, :], b_x)

    tl.store(yr + o_x, b_yr.to(yr.dtype.element_ty), mask=m_x)
    tl.store(yw + o_x, b_yw.to(yw.dtype.element_ty), mask=m_x)
    tl.store(yk + o_x, b_yk.to(yk.dtype.element_ty), mask=m_x)
    tl.store(yv + o_x, b_yv.to(yv.dtype.element_ty), mask=m_x)
    tl.store(ya + o_x, b_ya.to(ya.dtype.element_ty), mask=m_x)

    if HAS_XG:
        b_xg = tl.load(xg + o_d, mask=m_d, other=0.)
        b_yg = tl.fma(b_delta, b_xg[None, :], b_x)
        tl.store(yg + o_x, b_yg.to(yg.dtype.element_ty), mask=m_x)


@triton.heuristics({
    'HAS_XG': lambda args: args['xg'] is not None and args['dyg'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({'BT': BT}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in NUM_WARPS_AUTOTUNE
        for num_stages in [1, 2, 3]
        for BT in [2, 4, 8]
    ],
    key=['BD', 'HAS_XG'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def fused_addcmul_bwd_kernel(
    xr,
    xw,
    xk,
    xv,
    xa,
    xg,
    dyr,
    dyw,
    dyk,
    dyv,
    dya,
    dyg,
    dx,
    ddelta,
    T,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    DTYPE: tl.constexpr,
    HAS_XG: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    o_t = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BD).to(tl.int64)
    m_t = o_t < T
    m_d = o_d < D
    m_x = m_t[:, None] & m_d[None, :]
    o_x = o_t[:, None] * D + o_d[None, :]

    b_dyr = tl.load(dyr + o_x, mask=m_x, other=0.).to(DTYPE)
    b_dyw = tl.load(dyw + o_x, mask=m_x, other=0.).to(DTYPE)
    b_dyk = tl.load(dyk + o_x, mask=m_x, other=0.).to(DTYPE)
    b_dyv = tl.load(dyv + o_x, mask=m_x, other=0.).to(DTYPE)
    b_dya = tl.load(dya + o_x, mask=m_x, other=0.).to(DTYPE)

    b_xr = tl.load(xr + o_d, mask=m_d, other=0.).to(DTYPE)
    b_xw = tl.load(xw + o_d, mask=m_d, other=0.).to(DTYPE)
    b_xk = tl.load(xk + o_d, mask=m_d, other=0.).to(DTYPE)
    b_xv = tl.load(xv + o_d, mask=m_d, other=0.).to(DTYPE)
    b_xa = tl.load(xa + o_d, mask=m_d, other=0.).to(DTYPE)

    b_dx = b_dyr + b_dyw + b_dyk + b_dyv + b_dya
    b_ddelta = (
        b_dyr * b_xr[None, :]
        + b_dyw * b_xw[None, :]
        + b_dyk * b_xk[None, :]
        + b_dyv * b_xv[None, :]
        + b_dya * b_xa[None, :]
    )

    if HAS_XG:
        b_dyg = tl.load(dyg + o_x, mask=m_x, other=0.).to(DTYPE)
        b_xg = tl.load(xg + o_d, mask=m_d, other=0.).to(DTYPE)
        b_dx += b_dyg
        b_ddelta += b_dyg * b_xg[None, :]

    tl.store(dx + o_x, b_dx.to(dx.dtype.element_ty), mask=m_x)
    tl.store(ddelta + o_x, b_ddelta.to(ddelta.dtype.element_ty), mask=m_x)


def fused_addcmul_fwd(
    x: torch.Tensor,
    delta: torch.Tensor,
    xr: torch.Tensor,
    xw: torch.Tensor,
    xk: torch.Tensor,
    xv: torch.Tensor,
    xa: torch.Tensor,
    xg: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    D = x.shape[-1]
    T = x.numel() // D
    BD = triton.next_power_of_2(D)
    yr = torch.empty_like(x)
    yw = torch.empty_like(x)
    yk = torch.empty_like(x)
    yv = torch.empty_like(x)
    ya = torch.empty_like(x)
    yg = torch.empty_like(x) if xg is not None else None

    def grid(meta):
        return (triton.cdiv(T, meta['BT']),)

    fused_addcmul_fwd_kernel[grid](
        x=x,
        delta=delta,
        xr=xr,
        xw=xw,
        xk=xk,
        xv=xv,
        xa=xa,
        xg=xg,
        yr=yr,
        yw=yw,
        yk=yk,
        yv=yv,
        ya=ya,
        yg=yg,
        T=T,
        D=D,
        BD=BD,
    )
    return yr, yw, yk, yv, ya, yg


@torch.compile(fullgraph=True, disable=not FLA_USE_COMPILE)
def fused_addcmul_bwd_reduce(
    delta: torch.Tensor,
    dyr: torch.Tensor,
    dyw: torch.Tensor,
    dyk: torch.Tensor,
    dyv: torch.Tensor,
    dya: torch.Tensor,
    dyg: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    dxr = (dyr * delta).sum(dim=(0, 1), keepdim=True, dtype=torch.float32)
    dxw = (dyw * delta).sum(dim=(0, 1), keepdim=True, dtype=torch.float32)
    dxk = (dyk * delta).sum(dim=(0, 1), keepdim=True, dtype=torch.float32)
    dxv = (dyv * delta).sum(dim=(0, 1), keepdim=True, dtype=torch.float32)
    dxa = (dya * delta).sum(dim=(0, 1), keepdim=True, dtype=torch.float32)
    dxg = (dyg * delta).sum(dim=(0, 1), keepdim=True, dtype=torch.float32) if dyg is not None else None
    return dxr, dxw, dxk, dxv, dxa, dxg


def fused_addcmul_bwd(
    delta: torch.Tensor,
    xr: torch.Tensor,
    xw: torch.Tensor,
    xk: torch.Tensor,
    xv: torch.Tensor,
    xa: torch.Tensor,
    xg: torch.Tensor | None,
    dyr: torch.Tensor,
    dyw: torch.Tensor,
    dyk: torch.Tensor,
    dyv: torch.Tensor,
    dya: torch.Tensor,
    dyg: torch.Tensor | None,
    x_dtype: torch.dtype | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    D = dyr.shape[-1]
    T = dyr.numel() // D
    BD = triton.next_power_of_2(D)
    x_dtype = dyr.dtype if x_dtype is None else x_dtype
    dx = torch.empty_like(dyr, dtype=x_dtype)
    ddelta = torch.empty_like(delta)

    def grid(meta):
        return (triton.cdiv(T, meta['BT']),)

    fused_addcmul_bwd_kernel[grid](
        xr=xr,
        xw=xw,
        xk=xk,
        xv=xv,
        xa=xa,
        xg=xg,
        dyr=dyr,
        dyw=dyw,
        dyk=dyk,
        dyv=dyv,
        dya=dya,
        dyg=dyg,
        dx=dx,
        ddelta=ddelta,
        T=T,
        D=D,
        BD=BD,
        DTYPE=tl.float16 if x_dtype == torch.float16 else tl.float32,
    )

    dxr, dxw, dxk, dxv, dxa, dxg = fused_addcmul_bwd_reduce(
        delta=delta,
        dyr=dyr,
        dyw=dyw,
        dyk=dyk,
        dyv=dyv,
        dya=dya,
        dyg=dyg if xg is not None else None,
    )
    return dx, ddelta, dxr, dxw, dxk, dxv, dxa, dxg


class FusedAddcmulRWKV7Function(torch.autograd.Function):
    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        x: torch.Tensor,
        delta: torch.Tensor,
        xr: torch.Tensor,
        xw: torch.Tensor,
        xk: torch.Tensor,
        xv: torch.Tensor,
        xa: torch.Tensor,
        xg: torch.Tensor | None = None,
    ):
        yr, yw, yk, yv, ya, yg = fused_addcmul_fwd(x=x, delta=delta, xr=xr, xw=xw, xk=xk, xv=xv, xa=xa, xg=xg)
        # x is not read in backward; only its dtype is needed to allocate dx
        ctx.save_for_backward(delta, xr, xw, xk, xv, xa, xg)
        ctx.x_dtype = x.dtype
        return yr, yw, yk, yv, ya, yg

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, dyr, dyw, dyk, dyv, dya, dyg):
        delta, xr, xw, xk, xv, xa, xg = ctx.saved_tensors
        return fused_addcmul_bwd(
            delta=delta,
            xr=xr,
            xw=xw,
            xk=xk,
            xv=xv,
            xa=xa,
            xg=xg,
            dyr=dyr,
            dyw=dyw,
            dyk=dyk,
            dyv=dyv,
            dya=dya,
            dyg=dyg,
            x_dtype=ctx.x_dtype,
        )


def naive_addcmul_rwkv7(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    xr: torch.Tensor,
    xw: torch.Tensor,
    xk: torch.Tensor,
    xv: torch.Tensor,
    xa: torch.Tensor,
    xg: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    yr = torch.addcmul(hidden_states, delta, xr)
    yw = torch.addcmul(hidden_states, delta, xw)
    yk = torch.addcmul(hidden_states, delta, xk)
    yv = torch.addcmul(hidden_states, delta, xv)
    ya = torch.addcmul(hidden_states, delta, xa)
    yg = torch.addcmul(hidden_states, delta, xg) if xg is not None else None
    return yr, yw, yk, yv, ya, yg


@torch.library.custom_op("fla::fused_addcmul_rwkv7_fwd", mutates_args=())
def _fused_addcmul_rwkv7_fwd_op(
    x: torch.Tensor,
    delta: torch.Tensor,
    xr: torch.Tensor,
    xw: torch.Tensor,
    xk: torch.Tensor,
    xv: torch.Tensor,
    xa: torch.Tensor,
    xg: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    with custom_op_ctx(x):
        yr, yw, yk, yv, ya, yg = fused_addcmul_fwd(
            x=x.contiguous(),
            delta=delta.contiguous(),
            xr=xr.contiguous(),
            xw=xw.contiguous(),
            xk=xk.contiguous(),
            xv=xv.contiguous(),
            xa=xa.contiguous(),
            xg=make_contiguous(xg),
        )
    return yr, yw, yk, yv, ya, yg if yg is not None else empty_dummy(x)


@_fused_addcmul_rwkv7_fwd_op.register_fake
def _fused_addcmul_rwkv7_fwd_fake(
    x: torch.Tensor,
    delta: torch.Tensor,
    xr: torch.Tensor,
    xw: torch.Tensor,
    xk: torch.Tensor,
    xv: torch.Tensor,
    xa: torch.Tensor,
    xg: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty_like(x, memory_format=torch.contiguous_format) if xg is not None else empty_dummy(x),
    )


@torch.library.custom_op("fla::fused_addcmul_rwkv7_bwd", mutates_args=())
def _fused_addcmul_rwkv7_bwd_op(
    delta: torch.Tensor,
    xr: torch.Tensor,
    xw: torch.Tensor,
    xk: torch.Tensor,
    xv: torch.Tensor,
    xa: torch.Tensor,
    xg: torch.Tensor | None,
    dyr: torch.Tensor,
    dyw: torch.Tensor,
    dyk: torch.Tensor,
    dyv: torch.Tensor,
    dya: torch.Tensor,
    dyg: torch.Tensor | None,
    x_dtype: torch.dtype,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    with custom_op_ctx(delta):
        dx, ddelta, dxr, dxw, dxk, dxv, dxa, dxg = fused_addcmul_bwd(
            delta=delta.contiguous(),
            xr=xr.contiguous(),
            xw=xw.contiguous(),
            xk=xk.contiguous(),
            xv=xv.contiguous(),
            xa=xa.contiguous(),
            xg=make_contiguous(xg),
            dyr=dyr.contiguous(),
            dyw=dyw.contiguous(),
            dyk=dyk.contiguous(),
            dyv=dyv.contiguous(),
            dya=dya.contiguous(),
            dyg=make_contiguous(dyg),
            x_dtype=x_dtype,
        )
    return dx, ddelta, dxr, dxw, dxk, dxv, dxa, dxg if dxg is not None else empty_dummy(delta, dtype=torch.float32)


@_fused_addcmul_rwkv7_bwd_op.register_fake
def _fused_addcmul_rwkv7_bwd_fake(
    delta: torch.Tensor,
    xr: torch.Tensor,
    xw: torch.Tensor,
    xk: torch.Tensor,
    xv: torch.Tensor,
    xa: torch.Tensor,
    xg: torch.Tensor | None,
    dyr: torch.Tensor,
    dyw: torch.Tensor,
    dyk: torch.Tensor,
    dyv: torch.Tensor,
    dya: torch.Tensor,
    dyg: torch.Tensor | None,
    x_dtype: torch.dtype,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    D = dyr.shape[-1]
    dxg = delta.new_empty((1, 1, D), dtype=torch.float32) if (xg is not None and dyg is not None) else empty_dummy(
        delta, dtype=torch.float32
    )
    return (
        torch.empty_like(dyr, dtype=x_dtype, memory_format=torch.contiguous_format),
        torch.empty_like(delta, memory_format=torch.contiguous_format),
        delta.new_empty((1, 1, D), dtype=torch.float32),
        delta.new_empty((1, 1, D), dtype=torch.float32),
        delta.new_empty((1, 1, D), dtype=torch.float32),
        delta.new_empty((1, 1, D), dtype=torch.float32),
        delta.new_empty((1, 1, D), dtype=torch.float32),
        dxg,
    )


def _fused_addcmul_rwkv7_setup_context(ctx, inputs, output):
    x, delta, xr, xw, xk, xv, xa, xg = inputs
    if xg is None:
        ctx.mark_non_differentiable(output[5])
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(delta, xr, xw, xk, xv, xa, xg)
    ctx.x_dtype = x.dtype
    ctx.has_xg = xg is not None


def _fused_addcmul_rwkv7_backward(ctx, dyr, dyw, dyk, dyv, dya, dyg):
    delta, xr, xw, xk, xv, xa, xg = ctx.saved_tensors
    dx, ddelta, dxr, dxw, dxk, dxv, dxa, dxg = _fused_addcmul_rwkv7_bwd_op(
        delta,
        xr,
        xw,
        xk,
        xv,
        xa,
        xg,
        dyr if dyr is not None else torch.zeros_like(delta),
        dyw if dyw is not None else torch.zeros_like(delta),
        dyk if dyk is not None else torch.zeros_like(delta),
        dyv if dyv is not None else torch.zeros_like(delta),
        dya if dya is not None else torch.zeros_like(delta),
        dyg if ctx.has_xg else None,
        ctx.x_dtype,
    )
    dxg_out = (
        (dxg if dyg is not None else delta.new_zeros((1, 1, delta.shape[-1]), dtype=torch.float32))
        if ctx.has_xg
        else None
    )
    return dx, ddelta, dxr, dxw, dxk, dxv, dxa, dxg_out


_fused_addcmul_rwkv7_fwd_op.register_autograd(
    _fused_addcmul_rwkv7_backward,
    setup_context=_fused_addcmul_rwkv7_setup_context,
)


def fused_addcmul_rwkv7(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    xr: torch.Tensor,
    xw: torch.Tensor,
    xk: torch.Tensor,
    xv: torch.Tensor,
    xa: torch.Tensor,
    xg: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """
    Compute fused RWKV7 token-shift mixing ``hidden_states + delta * x_*`` for all projection inputs.

    Args:
        hidden_states (torch.Tensor):
            Input hidden states of shape `[B, T, D]`.
        delta (torch.Tensor):
            Token-shift delta of shape `[B, T, D]`.
        xr (torch.Tensor):
            Receptance mixing weight of shape `[1, 1, D]`.
        xw (torch.Tensor):
            Decay mixing weight of shape `[1, 1, D]`.
        xk (torch.Tensor):
            Key mixing weight of shape `[1, 1, D]`.
        xv (torch.Tensor):
            Value mixing weight of shape `[1, 1, D]`.
        xa (torch.Tensor):
            In-context learning rate mixing weight of shape `[1, 1, D]`.
        xg (torch.Tensor, Optional):
            Optional output gate mixing weight of shape `[1, 1, D]`. Default: `None`.

    Returns:
        Tuple of six tensors `(yr, yw, yk, yv, ya, yg)` of shape `[B, T, D]`, with `yg` set to `None` when `xg` is `None`.
    """
    if hidden_states.shape[1] == 1:
        return naive_addcmul_rwkv7(hidden_states=hidden_states, delta=delta, xr=xr, xw=xw, xk=xk, xv=xv, xa=xa, xg=xg)
    if not torch.compiler.is_compiling():
        return FusedAddcmulRWKV7Function.apply(hidden_states, delta, xr, xw, xk, xv, xa, xg)
    yr, yw, yk, yv, ya, yg = call_contiguous_op(_fused_addcmul_rwkv7_fwd_op, hidden_states, delta, xr, xw, xk, xv, xa, xg)
    return yr, yw, yk, yv, ya, yg if xg is not None else None
