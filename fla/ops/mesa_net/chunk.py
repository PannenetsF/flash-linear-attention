# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch

from fla.modules.norm.l2norm import l2norm_bwd, l2norm_fwd
from fla.ops.common.chunk_h import chunk_bwd_dh
from fla.ops.mesa_net.chunk_cg_solver_bwd import chunk_mesa_cg_bwd
from fla.ops.mesa_net.chunk_cg_solver_fwd import chunk_mesa_cg_fwd
from fla.ops.mesa_net.chunk_h_fwd import chunk_mesa_fwd_h
from fla.ops.mesa_net.chunk_h_kk_intra_bwd import chunk_mesa_net_h_kk_bwd_intra_fn
from fla.ops.mesa_net.chunk_h_kv_intra_bwd import chunk_mesa_net_h_kv_bwd_intra_fn
from fla.ops.utils import chunk_local_cumsum, prepare_chunk_indices
from fla.ops.utils.constant import RCP_LN2
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard
from fla.utils.custom_op import (
    call_contiguous_op,
    custom_op_ctx,
    empty_dummy,
    make_contiguous,
    needs_backward,
    varlen_meta_token,
)


def chunk_fwd_mesa_net_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    lamb: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_CG_iteration: int = 30,
    chunk_size: int = 64,
    h_kk_init: torch.Tensor | None = None,
    h_kv_init: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_indices: torch.LongTensor | None = None,
) -> torch.Tensor:
    if g is not None:
        g = chunk_local_cumsum(
            g,
            chunk_size=chunk_size,
            scale=RCP_LN2,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
    h_kk, h_kv, h_kk_final, h_kv_final = chunk_mesa_fwd_h(
        k=k,
        v=v,
        g=g,
        beta=beta,
        h_init=h_kk_init,
        h_kv_init=h_kv_init,
        output_final_state=output_final_state,
        states_in_fp32=False,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
    )
    q_star, o = chunk_mesa_cg_fwd(
        q=q,
        k=k,
        h=h_kk,
        h_kv=h_kv,
        v=v,
        g_local_cumsum=g,
        beta=beta,
        lamb=lamb,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        max_CG_iteration=max_CG_iteration,
        chunk_indices=chunk_indices,
    )
    return g, q_star, o, (h_kk_final, h_kv_final)


def chunk_fwd_mesa_net_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    lamb: torch.Tensor,
    q_star: torch.Tensor,  # should be cached in the forward pass
    do: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_CG_iteration: int = 30,
    chunk_size: int = 64,
    h_kk_init: torch.Tensor | None = None,
    h_kv_init: torch.Tensor | None = None,
    dh_kv_final: torch.Tensor | None = None,
    dh_kk_final: torch.Tensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
) -> torch.Tensor:
    # recompute the hidden states, which is quite cheap
    h_kk, h_kv, _, _ = chunk_mesa_fwd_h(
        k=k,
        v=v,
        g=g,
        beta=beta,
        h_init=h_kk_init,
        h_kv_init=h_kv_init,
        output_final_state=False,
        states_in_fp32=False,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
    )
    dh_kv, dh0_kv = chunk_bwd_dh(
        q=q_star,
        k=k,
        v=v,
        g=g,
        gk=None,
        gv=None,
        do=do,
        h0=h_kv_init,
        dht=dh_kv_final,
        states_in_fp32=False,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        scale=1,
        chunk_indices=chunk_indices,
    )
    dq, dk_beta, dv, dg = chunk_mesa_net_h_kv_bwd_intra_fn(
        q_star=q_star,
        k=k,
        v=v,
        beta=beta,
        h_kv=h_kv,
        dh_kv=dh_kv,
        g=g,
        do=do,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )
    dq = chunk_mesa_cg_bwd(
        dq=dq,
        k=k,
        h=h_kk,
        g_local_cumsum=g,
        beta=beta,
        lamb=lamb,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        max_CG_iteration=max_CG_iteration,
        output_dtype=torch.float16,
        chunk_indices=chunk_indices,
    )
    dh_kk, dh0_kk = chunk_bwd_dh(
        q=dq,
        k=k,
        v=k,
        g=g,
        gk=None,
        gv=None,
        do=q_star,
        h0=h_kk_init,
        dht=-dh_kk_final if dh_kk_final is not None else None,
        states_in_fp32=False,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        scale=1,
        chunk_indices=chunk_indices,
    )
    dk, dg2, dlamb, dbeta = chunk_mesa_net_h_kk_bwd_intra_fn(
        k=k,
        g=g,
        beta=beta,
        h=h_kk,
        dh=dh_kk,
        dk_beta=dk_beta,
        q_star=q_star,
        dq=dq,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )
    dg.add_(dg2)
    dg = chunk_local_cumsum(
        dg,
        chunk_size=chunk_size,
        reverse=True,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    ).to(g)
    return dq, dk, dv, dg, dbeta, dlamb, -dh0_kk if dh0_kk is not None else None, dh0_kv if dh0_kv is not None else None


def _upstream_grad_scale(*grads: torch.Tensor | None) -> torch.Tensor:
    """
    Power-of-two factor that lifts the largest magnitude among `grads` into `[0.5, 1)`.

    The factor is 1 when that magnitude is already at least 0.5, zero, or non-finite.
    """
    amax = torch.stack([torch.linalg.vector_norm(g, float('inf')).float() for g in grads if g is not None]).amax()
    # amax lies in [2^(e-1), 2^e), so amax * 2^-e lies in [0.5, 1)
    e = torch.floor(torch.log2(amax)).clamp(min=-127) + 1
    return torch.where(amax.isfinite() & (amax > 0) & (e < 0), torch.exp2(-e), torch.ones_like(amax))


def _rescale(x: torch.Tensor | None, scale: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor | None:
    """
    Returns `x * scale` in `dtype` (default: the dtype of `x`), which is exact for a power-of-two `scale`.
    """
    if x is None:
        return None
    dtype = dtype or x.dtype
    # fp16 cannot represent every power of two used here, so it goes through fp32
    if dtype == torch.float16:
        return (x.float() * scale).to(dtype)
    return x.to(dtype) * scale


class ChunkMesaNetFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q,
        k,
        v,
        g,
        beta,
        lamb,
        cu_seqlens,
        cu_seqlens_cpu,
        max_CG_iteration,
        h_kk_init,
        h_kv_init,
        output_final_state,
        use_qk_l2norm_in_kernel,
    ):
        chunk_size = 64
        if cu_seqlens is not None:
            chunk_indices = prepare_chunk_indices(
                cu_seqlens,
                chunk_size,
                cu_seqlens_cpu=cu_seqlens_cpu,
            )
        else:
            chunk_indices = None

        # dq and dk are computed in fp16; the backward returns them in these input dtypes
        ctx.q_dtype, ctx.k_dtype = q.dtype, k.dtype
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q, output_dtype=torch.float16)
            k, k_rstd = l2norm_fwd(k, output_dtype=torch.float16)
        else:
            q_rstd, k_rstd = None, None
            q = q.to(torch.float16)
            k = k.to(torch.float16)

        g_cumsum, q_star, o, (h_kk_final, h_kv_final) = chunk_fwd_mesa_net_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            lamb=lamb,
            cu_seqlens=cu_seqlens,
            max_CG_iteration=max_CG_iteration,
            chunk_size=chunk_size,
            h_kk_init=h_kk_init,
            h_kv_init=h_kv_init,
            output_final_state=output_final_state,
            chunk_indices=chunk_indices,
        )
        ctx.max_CG_iteration = max_CG_iteration
        ctx.chunk_size = chunk_size
        ctx.cu_seqlens = cu_seqlens
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.save_for_backward(
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g_cumsum,
            beta,
            lamb,
            h_kk_init,
            h_kv_init,
            q_star,
            o,
            chunk_indices,
        )
        return o, h_kk_final, h_kv_final

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do, dh_kk_final=None, dh_kv_final=None):
        (
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g,
            beta,
            lamb,
            h_kk_init,
            h_kv_init,
            q_star,
            o,
            chunk_indices,
        ) = ctx.saved_tensors

        max_CG_iteration = ctx.max_CG_iteration
        chunk_size = ctx.chunk_size
        cu_seqlens = ctx.cu_seqlens
        # the backward keeps fp16 intermediates and adds an absolute epsilon in the CG solver,
        # so run it on upstream gradients rescaled to unit magnitude; a power of two keeps the rescaling exact
        scale = _upstream_grad_scale(do, dh_kk_final, dh_kv_final)
        do, dh_kk_final, dh_kv_final = (_rescale(x, scale) for x in (do, dh_kk_final, dh_kv_final))
        dq, dk, dv, dg, dbeta, dlamb, dh0_kk, dh0_kv = chunk_fwd_mesa_net_bwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            lamb=lamb,
            q_star=q_star,
            do=do,
            cu_seqlens=cu_seqlens,
            max_CG_iteration=max_CG_iteration,
            chunk_size=chunk_size,
            h_kk_init=h_kk_init,
            h_kv_init=h_kv_init,
            dh_kv_final=dh_kv_final,
            dh_kk_final=dh_kk_final,
            chunk_indices=chunk_indices,
        )
        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)
        # undo the rescaling only after leaving fp16, which cannot hold the small gradients
        inv_scale = scale.reciprocal()
        dq, dk = _rescale(dq, inv_scale, ctx.q_dtype), _rescale(dk, inv_scale, ctx.k_dtype)
        dv, dg, dbeta, dlamb, dh0_kk, dh0_kv = (_rescale(x, inv_scale) for x in (dv, dg, dbeta, dlamb, dh0_kk, dh0_kv))
        return dq, dk, dv.to(v), dg.to(g), dbeta.to(beta), dlamb.to(lamb), None, None, None, dh0_kk, dh0_kv, None, None


@torch.library.custom_op("fla::chunk_mesa_net_fwd", mutates_args=())
def _chunk_mesa_net_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    lamb: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    max_CG_iteration: int,
    h_kk_init: torch.Tensor | None,
    h_kv_init: torch.Tensor | None,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    save_for_bwd: bool,
    meta_token: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    with custom_op_ctx(q, meta_token=meta_token, cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu, save_for_bwd=save_for_bwd):
        q, k, v, g, beta, lamb, cu_seqlens, h_kk_init, h_kv_init = map(
            make_contiguous,
            (q, k, v, g, beta, lamb, cu_seqlens, h_kk_init, h_kv_init),
        )
        chunk_size = 64
        chunk_indices = (
            prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
            if cu_seqlens is not None
            else None
        )
        if use_qk_l2norm_in_kernel:
            q_fp16, q_rstd = l2norm_fwd(q, output_dtype=torch.float16)
            k_fp16, k_rstd = l2norm_fwd(k, output_dtype=torch.float16)
        else:
            q_rstd, k_rstd = None, None
            q_fp16 = q.to(torch.float16)
            k_fp16 = k.to(torch.float16)

        g_cumsum, q_star, o, (h_kk_final, h_kv_final) = chunk_fwd_mesa_net_fwd(
            q=q_fp16,
            k=k_fp16,
            v=v,
            g=g,
            beta=beta,
            lamb=lamb,
            cu_seqlens=cu_seqlens,
            max_CG_iteration=max_CG_iteration,
            chunk_size=chunk_size,
            h_kk_init=h_kk_init,
            h_kv_init=h_kv_init,
            output_final_state=output_final_state,
            chunk_indices=chunk_indices,
        )
        h_kk_out = h_kk_final if h_kk_final is not None else empty_dummy(q, torch.float32)
        h_kv_out = h_kv_final if h_kv_final is not None else empty_dummy(q, torch.float32)
        if save_for_bwd:
            g_out = g_cumsum
            q_star_out = q_star
            q_norm_out = q_fp16 if use_qk_l2norm_in_kernel else empty_dummy(q, torch.float16)
            q_rstd_out = q_rstd if q_rstd is not None else empty_dummy(q, torch.float32)
            k_norm_out = k_fp16 if use_qk_l2norm_in_kernel else empty_dummy(k, torch.float16)
            k_rstd_out = k_rstd if k_rstd is not None else empty_dummy(k, torch.float32)
        else:
            g_out = empty_dummy(g, torch.float32)
            q_star_out = empty_dummy(q, torch.float16)
            q_norm_out = empty_dummy(q, torch.float16)
            q_rstd_out = empty_dummy(q, torch.float32)
            k_norm_out = empty_dummy(k, torch.float16)
            k_rstd_out = empty_dummy(k, torch.float32)
        return o, h_kk_out, h_kv_out, g_out, q_star_out, q_norm_out, q_rstd_out, k_norm_out, k_rstd_out


@_chunk_mesa_net_fwd_op.register_fake
def _chunk_mesa_net_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    lamb: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    max_CG_iteration: int,
    h_kk_init: torch.Tensor | None,
    h_kv_init: torch.Tensor | None,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    save_for_bwd: bool,
    meta_token: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    B, T, H, K = q.shape
    V = v.shape[-1]
    N = B if cu_seqlens is None else cu_seqlens.shape[0] - 1
    o = torch.empty_like(v, memory_format=torch.contiguous_format)
    h_kk_final = q.new_empty(N, H, K, K, dtype=torch.float32) if output_final_state else empty_dummy(q, torch.float32)
    h_kv_final = q.new_empty(N, H, K, V, dtype=torch.float32) if output_final_state else empty_dummy(q, torch.float32)
    if save_for_bwd:
        g_out = torch.empty_like(g, dtype=torch.float32, memory_format=torch.contiguous_format)
        q_star = torch.empty_like(q, dtype=torch.float16, memory_format=torch.contiguous_format)
        q_norm = torch.empty_like(q, dtype=torch.float16, memory_format=torch.contiguous_format) if use_qk_l2norm_in_kernel else empty_dummy(q, torch.float16)
        q_rstd = q.new_empty(q.shape[:-1], dtype=torch.float32) if use_qk_l2norm_in_kernel else empty_dummy(q, torch.float32)
        k_norm = torch.empty_like(k, dtype=torch.float16, memory_format=torch.contiguous_format) if use_qk_l2norm_in_kernel else empty_dummy(k, torch.float16)
        k_rstd = k.new_empty(k.shape[:-1], dtype=torch.float32) if use_qk_l2norm_in_kernel else empty_dummy(k, torch.float32)
    else:
        g_out = empty_dummy(g, torch.float32)
        q_star = empty_dummy(q, torch.float16)
        q_norm = empty_dummy(q, torch.float16)
        q_rstd = empty_dummy(q, torch.float32)
        k_norm = empty_dummy(k, torch.float16)
        k_rstd = empty_dummy(k, torch.float32)
    return o, h_kk_final, h_kv_final, g_out, q_star, q_norm, q_rstd, k_norm, k_rstd


@torch.library.custom_op("fla::chunk_mesa_net_bwd", mutates_args=())
def _chunk_mesa_net_bwd_op(
    q: torch.Tensor,
    q_rstd: torch.Tensor | None,
    k: torch.Tensor,
    k_rstd: torch.Tensor | None,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    lamb: torch.Tensor,
    h_kk_init: torch.Tensor | None,
    h_kv_init: torch.Tensor | None,
    q_star: torch.Tensor,
    do: torch.Tensor,
    dh_kk_final: torch.Tensor | None,
    dh_kv_final: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    max_CG_iteration: int,
    use_qk_l2norm_in_kernel: bool,
    q_dtype: torch.dtype,
    k_dtype: torch.dtype,
    meta_token: torch.Tensor | None = None,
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
    with custom_op_ctx(q, cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu, for_backward=True, meta_token=meta_token):
        q, q_rstd, k, k_rstd, v, g, beta, lamb, h_kk_init, h_kv_init, q_star, do, dh_kk_final, dh_kv_final, cu_seqlens = map(
            make_contiguous,
            (q, q_rstd, k, k_rstd, v, g, beta, lamb, h_kk_init, h_kv_init, q_star, do, dh_kk_final, dh_kv_final, cu_seqlens),
        )
        chunk_size = 64
        chunk_indices = (
            prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
            if cu_seqlens is not None
            else None
        )
        q_fp16 = q if use_qk_l2norm_in_kernel else q.to(torch.float16)
        k_fp16 = k if use_qk_l2norm_in_kernel else k.to(torch.float16)
        scale = _upstream_grad_scale(do, dh_kk_final, dh_kv_final)
        do_s, dh_kk_s, dh_kv_s = (_rescale(x, scale) for x in (do, dh_kk_final, dh_kv_final))
        dq, dk, dv, dg, dbeta, dlamb, dh0_kk, dh0_kv = chunk_fwd_mesa_net_bwd(
            q=q_fp16,
            k=k_fp16,
            v=v,
            g=g,
            beta=beta,
            lamb=lamb,
            q_star=q_star,
            do=do_s,
            cu_seqlens=cu_seqlens,
            max_CG_iteration=max_CG_iteration,
            chunk_size=chunk_size,
            h_kk_init=h_kk_init,
            h_kv_init=h_kv_init,
            dh_kv_final=dh_kv_s,
            dh_kk_final=dh_kk_s,
            chunk_indices=chunk_indices,
        )
        if use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q_fp16, q_rstd, dq)
            dk = l2norm_bwd(k_fp16, k_rstd, dk)
        inv_scale = scale.reciprocal()
        dq, dk = _rescale(dq, inv_scale, q_dtype), _rescale(dk, inv_scale, k_dtype)
        dv, dg, dbeta, dlamb, dh0_kk, dh0_kv = (_rescale(x, inv_scale) for x in (dv, dg, dbeta, dlamb, dh0_kk, dh0_kv))
        dh0_kk_out = dh0_kk if dh0_kk is not None else empty_dummy(q, torch.float32)
        dh0_kv_out = dh0_kv if dh0_kv is not None else empty_dummy(q, torch.float32)
        return dq, dk, dv.to(v), dg.to(g), dbeta.to(beta), dlamb.to(lamb), dh0_kk_out, dh0_kv_out


@_chunk_mesa_net_bwd_op.register_fake
def _chunk_mesa_net_bwd_fake(
    q: torch.Tensor,
    q_rstd: torch.Tensor | None,
    k: torch.Tensor,
    k_rstd: torch.Tensor | None,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    lamb: torch.Tensor,
    h_kk_init: torch.Tensor | None,
    h_kv_init: torch.Tensor | None,
    q_star: torch.Tensor,
    do: torch.Tensor,
    dh_kk_final: torch.Tensor | None,
    dh_kv_final: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    max_CG_iteration: int,
    use_qk_l2norm_in_kernel: bool,
    q_dtype: torch.dtype,
    k_dtype: torch.dtype,
    meta_token: torch.Tensor | None = None,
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
    dh0_kk = torch.empty_like(h_kk_init, dtype=torch.float32, memory_format=torch.contiguous_format) if h_kk_init is not None else empty_dummy(q, torch.float32)
    dh0_kv = torch.empty_like(h_kv_init, dtype=torch.float32, memory_format=torch.contiguous_format) if h_kv_init is not None else empty_dummy(q, torch.float32)
    return (
        torch.empty_like(q, dtype=q_dtype, memory_format=torch.contiguous_format),
        torch.empty_like(k, dtype=k_dtype, memory_format=torch.contiguous_format),
        torch.empty_like(v, memory_format=torch.contiguous_format),
        torch.empty_like(g, memory_format=torch.contiguous_format),
        torch.empty_like(beta, memory_format=torch.contiguous_format),
        torch.empty_like(lamb, memory_format=torch.contiguous_format),
        dh0_kk,
        dh0_kv,
    )


def _chunk_mesa_net_setup_context(ctx, inputs, output):
    (
        q,
        k,
        v,
        g_raw,
        beta,
        lamb,
        cu_seqlens,
        cu_seqlens_cpu,
        max_CG_iteration,
        h_kk_init,
        h_kv_init,
        output_final_state,
        use_qk_l2norm_in_kernel,
        save_for_bwd,
        meta_token,
    ) = inputs
    o, h_kk_final, h_kv_final, g_cumsum, q_star, q_norm, q_rstd, k_norm, k_rstd = output
    non_diff = [g_cumsum, q_star, q_norm, q_rstd, k_norm, k_rstd]
    if not output_final_state:
        non_diff.extend([h_kk_final, h_kv_final])
    ctx.mark_non_differentiable(*non_diff)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(
        q_norm if use_qk_l2norm_in_kernel else q,
        q_rstd if use_qk_l2norm_in_kernel else None,
        k_norm if use_qk_l2norm_in_kernel else k,
        k_rstd if use_qk_l2norm_in_kernel else None,
        v,
        g_cumsum,
        beta,
        lamb,
        h_kk_init,
        h_kv_init,
        q_star,
        cu_seqlens,
        cu_seqlens_cpu,
        meta_token,
    )
    ctx.max_CG_iteration = max_CG_iteration
    ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
    ctx.q_dtype = q.dtype
    ctx.k_dtype = k.dtype
    ctx.g_raw_dtype = g_raw.dtype
    ctx.has_h_kk_init = h_kk_init is not None
    ctx.has_h_kv_init = h_kv_init is not None


def _chunk_mesa_net_backward(ctx, do, dh_kk_final, dh_kv_final, *_unused):
    q, q_rstd, k, k_rstd, v, g, beta, lamb, h_kk_init, h_kv_init, q_star, cu_seqlens, cu_seqlens_cpu, meta_token = ctx.saved_tensors
    if do is None:
        do = torch.zeros_like(v)
    dq, dk, dv, dg, dbeta, dlamb, dh0_kk, dh0_kv = _chunk_mesa_net_bwd_op(
        q,
        q_rstd,
        k,
        k_rstd,
        v,
        g,
        beta,
        lamb,
        h_kk_init,
        h_kv_init,
        q_star,
        do,
        dh_kk_final,
        dh_kv_final,
        cu_seqlens,
        cu_seqlens_cpu,
        ctx.max_CG_iteration,
        ctx.use_qk_l2norm_in_kernel,
        ctx.q_dtype,
        ctx.k_dtype,
        meta_token,
    )
    return (
        dq,
        dk,
        dv,
        dg.to(ctx.g_raw_dtype),
        dbeta,
        dlamb,
        None,
        None,
        None,
        dh0_kk if ctx.has_h_kk_init else None,
        dh0_kv if ctx.has_h_kv_init else None,
        None,
        None,
        None,
        None,
    )


_chunk_mesa_net_fwd_op.register_autograd(
    _chunk_mesa_net_backward,
    setup_context=_chunk_mesa_net_setup_context,
)


def chunk_mesa_net(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    lamb: torch.Tensor,
    h_kk_init: torch.Tensor | None = None,
    h_kv_init: torch.Tensor | None = None,
    output_final_state: bool = False,
    max_CG_iteration: int = 30,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
):
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]`
        k (torch.Tensor):
            keys of shape `[B, T, H, K]`. Should be l2-normalized before passing in.
        v (torch.Tensor):
            values of shape `[B, T, H, V]`.
        g (torch.Tensor):
            decay factors of shape `[B, T, H]`. Note that `g` should be in log space,
            that is, `g = log(decay_factor) < 0`.
            Recommended input dtype: `torch.float32`.
        beta (torch.Tensor):
            betas of shape `[B, T, H]`. Recommended input dtype: `torch.float32`.
        lamb (torch.Tensor):
            lambdas of shape `[B, T, H]`. Recommended input dtype: `torch.float32`.
        h_kk_init (Optional[torch.Tensor]):
            Initial state of shape `[N, H, K, V]` for `N` input sequences.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        h_kv_init (Optional[torch.Tensor]):
            Initial state of shape `[N, H, K, V]` for `N` input sequences.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        max_CG_iteration (int):
            Maximum number of conjugate gradient iterations for solving the linear system. Default: `30`.
        output_final_state (Optional[bool]):
            Whether to output the final state of shape `[N, H, K, V]`. Default: `False`.
        use_qk_l2norm_in_kernel (bool):
            Do l2 normalization on Q and K in the kernel for saving GPU memory. Default: `False`.
        cu_seqlens (torch.LongTensor):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, H, V]`.
        (final_states_kk, final_states_kv) (Tuple[torch.Tensor, torch.Tensor]):
            Final states of shape `[N, H, K, K]` and `[N, H, K, V]` if `output_final_state=True` else `(None, None)`.
            Recall that MesaNet has two states, `h_kk` and `h_kv`!

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from einops import rearrange
        >>> from fla.ops.mesa_net import chunk_mesa_net
        # inputs with equal lengths
        >>> B, T, H, K, V = 4, 2048, 16, 128, 128
        >>> q = torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda')
        >>> k = torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda')
        >>> v = torch.randn(B, T, H, V, dtype=torch.bfloat16, device='cuda')
        >>> g = F.logsigmoid(torch.randn(B, T, H, dtype=torch.float32, device='cuda'))
        >>> beta = torch.rand(B, T, H, dtype=torch.float32, device='cuda').sigmoid()
        # lower bound is 0.25 for numerical stability
        >>> lamb = F.softplus(torch.rand(H, K, dtype=torch.float32, device='cuda')) + 0.25
        >>> init_state_kk = torch.randn(B, H, K, V, dtype=torch.float32, device='cuda')
        >>> init_state_kv = torch.randn(B, H, K, V, dtype=torch.float32, device='cuda')
        >>> o, (final_state_kk, final_state_kv) = chunk_mesa_net(
            q, k, v, beta, lamb,
            h_kk_init=init_state_kk,
            h_kv_init=init_state_kv,
            max_CG_iteration=30,
            output_final_state=True
        )
        # for variable-length inputs, the batch size `B` is expected to be 1 and `cu_seqlens` is required
        >>> q, k, v, beta = map(lambda x: rearrange(x, 'b t ... -> 1 (b t) ...'), (q, k, v, beta))
        # for a batch with 4 sequences, `cu_seqlens` with 5 start/end positions are expected
        >>> cu_seqlens = q.new_tensor([0, 2048, 4096, 6144, 8192], dtype=torch.long)
        >>> o_var, (final_state_kk_var, final_state_kv_var) = chunk_mesa_net(
            q, k, v, beta, lamb,
            h_kk_init=init_state_kk,
            h_kv_init=init_state_kv,
            max_CG_iteration=30,
            output_final_state=True,
            cu_seqlens=cu_seqlens
        )
    """
    B, T, H, K = q.shape
    assert k.shape == (B, T, H, K), "k must be of shape (batch size, seq len, num head, head dim)."
    assert v.shape == (B, T, H, K), "v must be of shape (batch size, seq len, num head, head dim)."
    assert g.shape == (B, T, H), "g must be of shape (batch size, seq len, num head)."
    assert beta.shape == (B, T, H), "beta must be of shape (batch size, seq len, num head)."
    assert lamb.shape == (H, K), "lamb must be of shape (num head, key dim)."

    if h_kv_init is not None:
        assert h_kv_init.dtype == torch.float32, "h_kv_init must be in float32."
        if cu_seqlens is None:
            assert h_kv_init.shape == (B, H, K, K), (
                "h_kv_init must be of shape (batch size, num head, head dim, head dim)."
            )
    if h_kk_init is not None:
        assert h_kk_init.dtype == torch.float32, "h_kk_init must be in float32."
        if cu_seqlens is None:
            assert h_kk_init.shape == (B, H, K, K), (
                "h_kk_init must be of shape (batch size, num head, head dim, head dim)."
            )

    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                f"Please flatten variable-length inputs before processing.",
            )
        if h_kk_init is not None and h_kk_init.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {h_kk_init.shape[0]}.",
            )
        if h_kv_init is not None and h_kv_init.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {h_kv_init.shape[0]}.",
            )
    if not torch.compiler.is_compiling():
        return ChunkMesaNetFunction.apply(
            q,
            k,
            v,
            g,
            beta,
            lamb,
            cu_seqlens,
            cu_seqlens_cpu,
            max_CG_iteration,
            h_kk_init,
            h_kv_init,
            output_final_state,
            use_qk_l2norm_in_kernel,
        )
    o, final_state_kk, final_state_kv, *_ = call_contiguous_op(
        _chunk_mesa_net_fwd_op,
        q,
        k,
        v,
        g,
        beta,
        lamb,
        cu_seqlens,
        cu_seqlens_cpu,
        max_CG_iteration,
        h_kk_init,
        h_kv_init,
        output_final_state,
        use_qk_l2norm_in_kernel,
        needs_backward(q, k, v, g, beta, lamb, h_kk_init, h_kv_init),
        varlen_meta_token(cu_seqlens, cu_seqlens_cpu),
    )
    if not output_final_state:
        return o, None, None
    return o, final_state_kk, final_state_kv
