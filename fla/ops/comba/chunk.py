# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch

from fla.modules.norm.l2norm import l2norm_bwd, l2norm_fwd
from fla.ops.comba.utils import chunk_comba_cumsum_scalar_bwd, chunk_comba_cumsum_scalar_fwd
from fla.ops.comba.wy_fast import chunk_scaled_dot_comba_pkt_fwd, prepare_wy_repr_bwd, recompute_w_u_fwd
from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu, chunk_gated_delta_rule_fwd_h
from fla.ops.common.chunk_o import chunk_bwd_dqkwg, chunk_bwd_dv_local, chunk_fwd_o
from fla.ops.utils import chunk_local_cumsum, prepare_chunk_indices, solve_tril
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


def chunk_comba_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    p: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    output_final_state: bool,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
):
    g0, g = chunk_comba_cumsum_scalar_fwd(
        g,
        chunk_size=64,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=RCP_LN2,
    )
    # obtain WY representation. u is actually the new v.
    A = chunk_scaled_dot_comba_pkt_fwd(
        k=k,
        p=p,
        beta=beta,
        g0=g0,
        g=g,
        cu_seqlens=cu_seqlens,
        output_dtype=torch.float32,
        chunk_indices=chunk_indices,
    )
    A = solve_tril(
        A=A,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        output_dtype=k.dtype,
    )
    w, u = recompute_w_u_fwd(
        k=p,
        v=v,
        beta=beta,
        A=A,
        g_cumsum=g0,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    o = chunk_fwd_o(
        q=q,
        k=k,
        v=v_new,
        h=h,
        g=g,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    return g0, g, o, A, final_state


def chunk_comba_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    p: torch.Tensor,
    g0: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    do: torch.Tensor,
    dht: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
):
    w, u = recompute_w_u_fwd(
        k=p,
        v=v,
        beta=beta,
        A=A,
        g_cumsum=g0,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    h, v_new, _ = chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g,
        initial_state=initial_state,
        output_final_state=False,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    dv = chunk_bwd_dv_local(
        q=q,
        k=k,
        g=g,
        do=do,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    dh, dh0, dv = chunk_gated_delta_rule_bwd_dhu(
        q=q,
        k=k,
        w=w,
        g=g,
        h0=initial_state,
        dht=dht,
        do=do,
        dv=dv,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    dq, dk, dw, dg = chunk_bwd_dqkwg(
        q=q,
        k=k,
        v=v_new,
        w=w,
        g=g,
        h=h,
        dv=dv,
        do=do,
        dh=dh,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    dk2, dv, dp, db, dg0, dg2 = prepare_wy_repr_bwd(
        k=k,
        v=v,
        p=p,
        beta=beta,
        g0=g0,
        g=g,
        A=A,
        dw=dw,
        du=dv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    dk.add_(dk2)
    dg.add_(dg2)
    assert dg.dtype == torch.float32, "dg should be fp32"
    dg = chunk_local_cumsum(dg, chunk_size=64, reverse=True, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)
    # dg0 = d(g_cumsum - g)
    dg += chunk_comba_cumsum_scalar_bwd(dg0, chunk_size=64, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)
    return dq, dk, dv, dp, db, dg, dh0


class ChunkCombaFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        p: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor,
        output_final_state: bool,
        use_qk_l2norm_in_kernel: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None,
    ):
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)
            p, p_rstd = l2norm_fwd(p)
        else:
            q_rstd, k_rstd, p_rstd = None, None, None

        chunk_indices = None
        if cu_seqlens is not None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, 64, cu_seqlens_cpu=cu_seqlens_cpu)

        g0, g, o, A, final_state = chunk_comba_fwd(
            q=q,
            k=k,
            v=v,
            p=p,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        ctx.save_for_backward(
            q,
            q_rstd,
            k,
            k_rstd,
            p,
            p_rstd,
            v,
            g0,
            g,
            beta,
            A,
            initial_state,
            cu_seqlens,
            chunk_indices,
        )
        ctx.scale = scale
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        return o.to(q.dtype), final_state

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(
        ctx,
        do: torch.Tensor,
        dht: torch.Tensor,
    ):
        (
            q,
            q_rstd,
            k,
            k_rstd,
            p,
            p_rstd,
            v,
            g0,
            g,
            beta,
            A,
            initial_state,
            cu_seqlens,
            chunk_indices,
        ) = ctx.saved_tensors
        dq, dk, dv, dp, db, dg, dh0 = chunk_comba_bwd(
            q=q,
            k=k,
            v=v,
            p=p,
            g0=g0,
            g=g,
            beta=beta,
            A=A,
            scale=ctx.scale,
            initial_state=initial_state,
            do=do,
            dht=dht,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)
            dp = l2norm_bwd(p, p_rstd, dp)
        return dq.to(q), dk.to(k), dv.to(v), dp.to(p), dg.to(g), db.to(beta), None, dh0, None, None, None, None


@torch.library.custom_op("fla::chunk_comba_fwd", mutates_args=())
def _chunk_comba_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    p: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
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
    torch.Tensor,
    torch.Tensor,
]:
    with custom_op_ctx(q, meta_token=meta_token, cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu, save_for_bwd=save_for_bwd):
        q, k, v, p, g, beta, initial_state, cu_seqlens = map(
            make_contiguous,
            (q, k, v, p, g, beta, initial_state, cu_seqlens),
        )
        if use_qk_l2norm_in_kernel:
            q_norm, q_rstd = l2norm_fwd(q)
            k_norm, k_rstd = l2norm_fwd(k)
            p_norm, p_rstd = l2norm_fwd(p)
        else:
            q_norm, k_norm, p_norm = q, k, p
            q_rstd, k_rstd, p_rstd = None, None, None

        chunk_indices = (
            prepare_chunk_indices(cu_seqlens, 64, cu_seqlens_cpu=cu_seqlens_cpu)
            if cu_seqlens is not None
            else None
        )
        g0, g_cumsum, o, A, final_state = chunk_comba_fwd(
            q=q_norm,
            k=k_norm,
            v=v,
            p=p_norm,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        o = o.to(q.dtype)
        final_state_out = final_state if final_state is not None else empty_dummy(q, torch.float32)
        if save_for_bwd:
            g0_out = g0
            g_out = g_cumsum
            A_out = A
            q_norm_out = q_norm if use_qk_l2norm_in_kernel else empty_dummy(q)
            q_rstd_out = q_rstd if q_rstd is not None else empty_dummy(q, torch.float32)
            k_norm_out = k_norm if use_qk_l2norm_in_kernel else empty_dummy(k)
            k_rstd_out = k_rstd if k_rstd is not None else empty_dummy(k, torch.float32)
            p_norm_out = p_norm if use_qk_l2norm_in_kernel else empty_dummy(p)
            p_rstd_out = p_rstd if p_rstd is not None else empty_dummy(p, torch.float32)
        else:
            g0_out = empty_dummy(g, torch.float32)
            g_out = empty_dummy(g, torch.float32)
            A_out = empty_dummy(k)
            q_norm_out = empty_dummy(q)
            q_rstd_out = empty_dummy(q, torch.float32)
            k_norm_out = empty_dummy(k)
            k_rstd_out = empty_dummy(k, torch.float32)
            p_norm_out = empty_dummy(p)
            p_rstd_out = empty_dummy(p, torch.float32)
        return (
            o,
            final_state_out,
            g0_out,
            g_out,
            A_out,
            q_norm_out,
            q_rstd_out,
            k_norm_out,
            k_rstd_out,
            p_norm_out,
            p_rstd_out,
        )


@_chunk_comba_fwd_op.register_fake
def _chunk_comba_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    p: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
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
    torch.Tensor,
    torch.Tensor,
]:
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    N = B if cu_seqlens is None else cu_seqlens.shape[0] - 1
    o = q.new_empty(B, T, HV, V)
    final_state = (
        q.new_empty(N, HV, K, V, dtype=torch.float32)
        if output_final_state
        else empty_dummy(q, torch.float32)
    )
    if save_for_bwd:
        g0 = torch.empty_like(g, dtype=torch.float32, memory_format=torch.contiguous_format)
        g_out = torch.empty_like(g, dtype=torch.float32, memory_format=torch.contiguous_format)
        A = k.new_empty(B, T, HV, 64)
        q_norm = torch.empty_like(q, memory_format=torch.contiguous_format) if use_qk_l2norm_in_kernel else empty_dummy(q)
        q_rstd = q.new_empty(q.shape[:-1], dtype=torch.float32) if use_qk_l2norm_in_kernel else empty_dummy(q, torch.float32)
        k_norm = torch.empty_like(k, memory_format=torch.contiguous_format) if use_qk_l2norm_in_kernel else empty_dummy(k)
        k_rstd = k.new_empty(k.shape[:-1], dtype=torch.float32) if use_qk_l2norm_in_kernel else empty_dummy(k, torch.float32)
        p_norm = torch.empty_like(p, memory_format=torch.contiguous_format) if use_qk_l2norm_in_kernel else empty_dummy(p)
        p_rstd = p.new_empty(p.shape[:-1], dtype=torch.float32) if use_qk_l2norm_in_kernel else empty_dummy(p, torch.float32)
    else:
        g0 = empty_dummy(g, torch.float32)
        g_out = empty_dummy(g, torch.float32)
        A = empty_dummy(k)
        q_norm = empty_dummy(q)
        q_rstd = empty_dummy(q, torch.float32)
        k_norm = empty_dummy(k)
        k_rstd = empty_dummy(k, torch.float32)
        p_norm = empty_dummy(p)
        p_rstd = empty_dummy(p, torch.float32)
    return o, final_state, g0, g_out, A, q_norm, q_rstd, k_norm, k_rstd, p_norm, p_rstd


@torch.library.custom_op("fla::chunk_comba_bwd", mutates_args=())
def _chunk_comba_bwd_op(
    q: torch.Tensor,
    q_rstd: torch.Tensor | None,
    k: torch.Tensor,
    k_rstd: torch.Tensor | None,
    p: torch.Tensor,
    p_rstd: torch.Tensor | None,
    v: torch.Tensor,
    g0: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    scale: float,
    use_qk_l2norm_in_kernel: bool,
    meta_token: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    with custom_op_ctx(q, cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu, for_backward=True, meta_token=meta_token):
        q, q_rstd, k, k_rstd, p, p_rstd, v, g0, g, beta, A, initial_state, do, dht, cu_seqlens = map(
            make_contiguous,
            (q, q_rstd, k, k_rstd, p, p_rstd, v, g0, g, beta, A, initial_state, do, dht, cu_seqlens),
        )
        chunk_indices = (
            prepare_chunk_indices(cu_seqlens, 64, cu_seqlens_cpu=cu_seqlens_cpu)
            if cu_seqlens is not None
            else None
        )
        dq, dk, dv, dp, db, dg, dh0 = chunk_comba_bwd(
            q=q,
            k=k,
            v=v,
            p=p,
            g0=g0,
            g=g,
            beta=beta,
            A=A,
            scale=scale,
            initial_state=initial_state,
            do=do,
            dht=dht,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        if use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)
            dp = l2norm_bwd(p, p_rstd, dp)
        dh0_out = dh0 if dh0 is not None else empty_dummy(q, torch.float32)
        return dq.to(q), dk.to(k), dv.to(v), dp.to(p), dg.to(g), db.to(beta), dh0_out


@_chunk_comba_bwd_op.register_fake
def _chunk_comba_bwd_fake(
    q: torch.Tensor,
    q_rstd: torch.Tensor | None,
    k: torch.Tensor,
    k_rstd: torch.Tensor | None,
    p: torch.Tensor,
    p_rstd: torch.Tensor | None,
    v: torch.Tensor,
    g0: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    scale: float,
    use_qk_l2norm_in_kernel: bool,
    meta_token: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    dh0 = (
        torch.empty_like(initial_state, dtype=torch.float32, memory_format=torch.contiguous_format)
        if initial_state is not None
        else empty_dummy(q, torch.float32)
    )
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty_like(k, memory_format=torch.contiguous_format),
        torch.empty_like(v, memory_format=torch.contiguous_format),
        torch.empty_like(p, memory_format=torch.contiguous_format),
        torch.empty_like(g, memory_format=torch.contiguous_format),
        torch.empty_like(beta, memory_format=torch.contiguous_format),
        dh0,
    )


def _chunk_comba_setup_context(ctx, inputs, output):
    (
        q,
        k,
        v,
        p,
        g_raw,
        beta,
        scale,
        initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel,
        cu_seqlens,
        cu_seqlens_cpu,
        save_for_bwd,
        meta_token,
    ) = inputs
    o, final_state, g0, g_cumsum, A, q_norm, q_rstd, k_norm, k_rstd, p_norm, p_rstd = output
    non_diff = [g0, g_cumsum, A, q_norm, q_rstd, k_norm, k_rstd, p_norm, p_rstd]
    if not output_final_state:
        non_diff.append(final_state)
    ctx.mark_non_differentiable(*non_diff)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(
        q_norm if use_qk_l2norm_in_kernel else q,
        q_rstd if use_qk_l2norm_in_kernel else None,
        k_norm if use_qk_l2norm_in_kernel else k,
        k_rstd if use_qk_l2norm_in_kernel else None,
        p_norm if use_qk_l2norm_in_kernel else p,
        p_rstd if use_qk_l2norm_in_kernel else None,
        v,
        g0,
        g_cumsum,
        beta,
        A,
        initial_state,
        cu_seqlens,
        cu_seqlens_cpu,
        meta_token,
    )
    ctx.scale = scale
    ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
    ctx.has_initial_state = initial_state is not None
    ctx.g_raw_dtype = g_raw.dtype


def _chunk_comba_backward(ctx, do, dht, *_unused):
    q, q_rstd, k, k_rstd, p, p_rstd, v, g0, g, beta, A, initial_state, cu_seqlens, cu_seqlens_cpu, meta_token = ctx.saved_tensors
    if do is None:
        do = torch.zeros_like(v, dtype=q.dtype)
    dq, dk, dv, dp, dg, db, dh0 = _chunk_comba_bwd_op(
        q,
        q_rstd,
        k,
        k_rstd,
        p,
        p_rstd,
        v,
        g0,
        g,
        beta,
        A,
        initial_state,
        do,
        dht,
        cu_seqlens,
        cu_seqlens_cpu,
        ctx.scale,
        ctx.use_qk_l2norm_in_kernel,
        meta_token,
    )
    return (
        dq,
        dk,
        dv,
        dp,
        dg.to(ctx.g_raw_dtype),
        db,
        None,
        dh0 if ctx.has_initial_state else None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


_chunk_comba_fwd_op.register_autograd(
    _chunk_comba_backward,
    setup_context=_chunk_comba_setup_context,
)


def chunk_comba(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    p: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor = None,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
):
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]`.
        k (torch.Tensor):
            keys of shape `[B, T, H, K]`.
        v (torch.Tensor):
            values of shape `[B, T, HV, V]`.
            GVA (Grouped Value Attention) is applied if `HV > H`, where `HV` must be divisible by `H`.
        p (torch.Tensor):
            auxiliary keys of shape `[B, T, H, K]`.
        g (torch.Tensor):
            (forget) gating tensor (in log space!) of shape `[B, T, HV]`.
        beta (torch.Tensor):
            betas of shape `[B, T, HV]`.
        scale (Optional[int]):
            Scale factor for the RetNet attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[torch.Tensor]):
            Initial state of shape `[N, HV, K, V]` for `N` input sequences.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final state of shape `[N, HV, K, V]`. Default: `False`.
        use_qk_l2norm_in_kernel (bool):
            Whether to apply L2norm to the q/k tensor internally. Default: `False`.
        cu_seqlens (torch.LongTensor):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, HV, V]`.
        final_state (torch.Tensor):
            Final state of shape `[N, HV, K, V]` if `output_final_state=True` else `None`.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from einops import rearrange
        >>> from fla.ops.comba import chunk_comba
        # inputs with equal lengths
        >>> B, T, H, K, V = 4, 2048, 4, 512, 512
        >>> q = torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda')
        >>> k = F.normalize(torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda'), p=2, dim=-1)
        >>> v = torch.randn(B, T, H, V, dtype=torch.bfloat16, device='cuda')
        >>> b = torch.rand(H, dtype=torch.bfloat16, device='cuda').sigmoid()
        >>> p = k * b[:, None]
        >>> beta = torch.rand(B, T, H, dtype=torch.bfloat16, device='cuda').sigmoid()
        >>> g = F.logsigmoid(torch.rand(B, T, H, dtype=torch.bfloat16, device='cuda'))
        >>> h0 = torch.randn(B, H, K, V, dtype=torch.bfloat16, device='cuda')
        >>> o, ht = chunk_comba(
            q, k, v, p, g, beta,
            initial_state=h0,
            output_final_state=True
        )
        # for variable-length inputs, the batch size `B` is expected to be 1 and `cu_seqlens` is required
        >>> q, k, v, beta, g = map(lambda x: rearrange(x, 'b t ... -> 1 (b t) ...'), (q, k, v, beta, g))
        # for a batch with 4 sequences, `cu_seqlens` with 5 start/end positions are expected
        >>> cu_seqlens = q.new_tensor([0, 2048, 4096, 6144, 8192], dtype=torch.long)
        >>> o_var, ht_var = chunk_comba(
            q, k, v, p, g, beta,
            initial_state=h0,
            output_final_state=True,
            cu_seqlens=cu_seqlens
        )
    """
    if p is None:
        p = k
    if q.shape[2] != k.shape[2] or q.shape[2] != p.shape[2]:
        raise ValueError(
            f"q, k and p must have the same number of heads, "
            f"but got q.shape[2]={q.shape[2]}, k.shape[2]={k.shape[2]} and p.shape[2]={p.shape[2]}"
        )
    H, HV = q.shape[2], v.shape[2]
    if HV % H != 0:
        raise ValueError(
            f"For GVA, num_v_heads (HV={HV}) must be evenly divisible by "
            f"num_heads (H={H}), but got HV % H = {HV % H}"
        )
    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                f"Please flatten variable-length inputs before processing.",
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}.",
            )
    if scale is None:
        scale = k.shape[-1] ** -0.5
    if not torch.compiler.is_compiling():
        return ChunkCombaFunction.apply(
            q,
            k,
            v,
            p,
            g,
            beta,
            scale,
            initial_state,
            output_final_state,
            use_qk_l2norm_in_kernel,
            cu_seqlens,
            cu_seqlens_cpu,
        )
    o, final_state, *_ = call_contiguous_op(
        _chunk_comba_fwd_op,
        q,
        k,
        v,
        p,
        g,
        beta,
        scale,
        initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel,
        cu_seqlens,
        cu_seqlens_cpu,
        needs_backward(q, k, v, p, g, beta, initial_state),
        varlen_meta_token(cu_seqlens, cu_seqlens_cpu),
    )
    return o, (final_state if output_final_state else None)
