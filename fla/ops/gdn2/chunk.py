# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

r"""
Chunkwise training kernel for GDN-2 (Gated DeltaNet 2).

GDN-2 extends the gated delta rule with two independent channel-wise gates: an
erase gate ``b in R^K`` on the key axis and a write gate ``w in R^V`` on the
value axis. The per-token recurrence on the matrix state ``S in R^{K x V}`` is

    S_t = (I - k_t (b_t * k_t)^T) Diag(exp(g_t)) S_{t-1} + k_t (w_t * v_t)^T

where ``*`` is the elementwise product. Setting ``b_t = w_t = beta`` (scalar)
recovers KDA; further collapsing ``g_t`` to a scalar recovers Gated DeltaNet v1.

This file is the public entry point and the autograd wrapper. Forward and
backward orchestration live in ``chunk_fwd.py`` and ``chunk_bwd.py``; the
GDN-2-specific Triton kernels live in ``chunk_fwd_intra.py``,
``chunk_fwd_wy.py``, ``chunk_bwd_wy.py``, and ``chunk_bwd_intra.py``.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from fla.modules.norm.l2norm import l2norm_bwd, l2norm_fwd
from fla.ops.gdn2.chunk_bwd import chunk_gdn2_bwd
from fla.ops.gdn2.chunk_fwd import chunk_gdn2_fwd
from fla.ops.utils import prepare_chunk_indices
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard
from fla.utils.custom_op import (
    call_contiguous_op,
    cp_h0_batch_size,
    custom_op_ctx,
    empty_dummy,
    make_contiguous,
    needs_backward,
    pack_cp_context,
    pad_varlen_h,
    register_effectful_op,
    unpack_cp_context,
    unpad_varlen_h,
    varlen_meta_token,
    varlen_nt_max,
)

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext


class ChunkGDN2Function(torch.autograd.Function):
    """Autograd-compatible wrapper around GDN-2 forward / backward."""

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        b: torch.Tensor,
        w: torch.Tensor,
        A_log: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        scale: float,
        initial_state: torch.Tensor | None,
        output_final_state: bool,
        use_qk_l2norm_in_kernel: bool,
        use_gate_in_kernel: bool,
        cu_seqlens: torch.LongTensor | None,
        cu_seqlens_cpu: torch.LongTensor | None,
        safe_gate: bool,
        lower_bound: float | None,
        chunk_size: int,
        disable_recompute: bool,
        return_intermediate_states: bool,
        state_v_first: bool,
        cp_context: FLACPContext | None = None,
        chunk_indices: torch.LongTensor | None = None,
    ):
        q_rstd, k_rstd = None, None
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)

        if cu_seqlens is not None and chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)

        g_input = g

        (o, final_state, g_cumsum, Aqk, Akk,
         w_wy, u_wy, qg, kg, v_new, h, initial_state) = chunk_gdn2_fwd(
            q=q,
            k=k,
            v=v,
            g=g_input,
            b=b,
            w_gate=w,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            use_gate_in_kernel=use_gate_in_kernel,
            A_log=A_log,
            dt_bias=dt_bias,
            disable_recompute=disable_recompute,
            return_intermediate_states=return_intermediate_states,
            state_v_first=state_v_first,
            cp_context=cp_context,
        )

        if return_intermediate_states:
            # on Ascend's FP32 WY path, state allocation gives h the dtype of kg.
            return o.type_as(q), final_state, h.type_as(k)

        ctx.save_for_backward(
            q, q_rstd, k, k_rstd, v, g_cumsum, g_input, b, w, A_log, dt_bias,
            Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h,
            initial_state, cu_seqlens, chunk_indices,
        )
        ctx.chunk_size = chunk_size
        ctx.safe_gate = safe_gate
        ctx.scale = scale
        ctx.lower_bound = lower_bound
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.use_gate_in_kernel = use_gate_in_kernel
        ctx.disable_recompute = disable_recompute
        ctx.state_v_first = state_v_first
        ctx.cp_context = cp_context
        return o.type_as(q), final_state

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do: torch.Tensor, dht: torch.Tensor):
        (q, q_rstd, k, k_rstd, v, g_cumsum, g_input, b, w, A_log, dt_bias,
         Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h,
         initial_state, cu_seqlens, chunk_indices) = ctx.saved_tensors

        dq, dk, dv, db, dw, dg, dh0, dA_log, dt_bias_grad = chunk_gdn2_bwd(
            q=q,
            k=k,
            v=v,
            b=b,
            w_gate=w,
            Aqk=Aqk,
            Akk=Akk,
            scale=ctx.scale,
            initial_state=initial_state,
            do=do,
            dht=dht,
            g=g_cumsum,
            g_org=g_input if ctx.use_gate_in_kernel else None,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=ctx.chunk_size,
            safe_gate=ctx.safe_gate,
            lower_bound=ctx.lower_bound,
            use_gate_in_kernel=ctx.use_gate_in_kernel,
            A_log=A_log,
            dt_bias=dt_bias,
            state_v_first=ctx.state_v_first,
            w_wy=w_wy,
            u_wy=u_wy,
            qg=qg,
            kg=kg,
            v_new=v_new,
            h=h,
            disable_recompute=ctx.disable_recompute,
            cp_context=ctx.cp_context,
        )

        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)

        return (
            dq.to(q.dtype),          # q
            dk.to(k.dtype),          # k
            dv.to(v.dtype),          # v
            dg.to(g_input.dtype),    # g
            db.to(b.dtype),          # b
            dw.to(w.dtype),          # w
            dA_log,                  # A_log
            dt_bias_grad,            # dt_bias
            None,                    # scale
            dh0,                     # initial_state
            None,                    # output_final_state
            None,                    # use_qk_l2norm_in_kernel
            None,                    # use_gate_in_kernel
            None,                    # cu_seqlens
            None,                    # cu_seqlens_cpu
            None,                    # safe_gate
            None,                    # lower_bound
            None,                    # chunk_size
            None,                    # disable_recompute
            None,                    # return_intermediate_states
            None,                    # state_v_first
            None,                    # cp_context
            None,                    # chunk_indices
        )


def _chunk_gdn2_fwd_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    safe_gate: bool,
    lower_bound: float | None,
    chunk_size: int,
    disable_recompute: bool,
    return_intermediate_states: bool,
    state_v_first: bool,
    cp_group_name: str | None,
    cp_meta: Sequence[int] | None,
    cp_pre_num_ranks_dev: torch.Tensor | None,
    cp_post_num_ranks_dev: torch.Tensor | None,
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
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    with custom_op_ctx(q, meta_token=meta_token, cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu, save_for_bwd=save_for_bwd):
        if return_intermediate_states:
            assert torch.is_inference_mode_enabled(), 'return_intermediate_states is only allowed in inference mode'
        q, k, v, g, b, w, A_log, dt_bias, initial_state, cu_seqlens, chunk_indices = map(
            make_contiguous,
            (q, k, v, g, b, w, A_log, dt_bias, initial_state, cu_seqlens, chunk_indices),
        )
        cp_context = unpack_cp_context(
            cp_group_name, cp_meta, cu_seqlens, cu_seqlens_cpu, cp_pre_num_ranks_dev, cp_post_num_ranks_dev,
        )
        q_rstd, k_rstd = None, None
        if use_qk_l2norm_in_kernel:
            q_norm, q_rstd = l2norm_fwd(q)
            k_norm, k_rstd = l2norm_fwd(k)
        else:
            q_norm, k_norm = q, k

        chunk_indices_eff = (
            prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
            if (cu_seqlens is not None and chunk_indices is None)
            else chunk_indices
        )
        h_nt = (
            varlen_nt_max(q.shape[1], chunk_size, cu_seqlens)
            if (not return_intermediate_states and disable_recompute and save_for_bwd and cu_seqlens is not None and chunk_indices is None)
            else None
        )
        (
            o,
            final_state,
            g_cumsum,
            Aqk,
            Akk,
            w_wy,
            u_wy,
            qg,
            kg,
            v_new,
            h,
            cp_h0,
        ) = chunk_gdn2_fwd(
            q=q_norm,
            k=k_norm,
            v=v,
            g=g,
            b=b,
            w_gate=w,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            chunk_indices=chunk_indices_eff,
            chunk_size=chunk_size,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            use_gate_in_kernel=use_gate_in_kernel,
            A_log=A_log,
            dt_bias=dt_bias,
            disable_recompute=disable_recompute,
            return_intermediate_states=return_intermediate_states,
            state_v_first=state_v_first,
            cp_context=cp_context,
            h_nt=h_nt,
        )
        o = o.type_as(q)
        final_state_out = final_state if final_state is not None else empty_dummy(q, torch.float32)
        if return_intermediate_states:
            h_out = h.type_as(k)
        elif disable_recompute and save_for_bwd and h is not None:
            h_out = pad_varlen_h(h, h_nt) if h_nt is not None else h
        else:
            h_out = empty_dummy(k)
        if save_for_bwd and not return_intermediate_states:
            g_cumsum_out = g_cumsum if g_cumsum is not None else empty_dummy(g, torch.float32)
            Aqk_out = Aqk
            Akk_out = Akk
            q_norm_out = q_norm if use_qk_l2norm_in_kernel else empty_dummy(q)
            q_rstd_out = q_rstd if q_rstd is not None else empty_dummy(q, torch.float32)
            k_norm_out = k_norm if use_qk_l2norm_in_kernel else empty_dummy(k)
            k_rstd_out = k_rstd if k_rstd is not None else empty_dummy(k, torch.float32)
            cp_h0_out = cp_h0 if (cp_h0_batch_size(cp_group_name, cp_meta) > 0 and cp_h0 is not None) else empty_dummy(q, torch.float32)
            w_wy_out = w_wy if (disable_recompute and w_wy is not None) else empty_dummy(k)
            u_wy_out = u_wy if (disable_recompute and u_wy is not None) else empty_dummy(v)
            qg_out = qg if (disable_recompute and qg is not None) else empty_dummy(q)
            kg_out = kg if (disable_recompute and kg is not None) else empty_dummy(k)
            v_new_out = v_new if (disable_recompute and v_new is not None) else empty_dummy(v)
        else:
            g_cumsum_out = empty_dummy(g, torch.float32)
            Aqk_out = empty_dummy(k)
            Akk_out = empty_dummy(k)
            q_norm_out = empty_dummy(q)
            q_rstd_out = empty_dummy(q, torch.float32)
            k_norm_out = empty_dummy(k)
            k_rstd_out = empty_dummy(k, torch.float32)
            cp_h0_out = empty_dummy(q, torch.float32)
            w_wy_out = empty_dummy(k)
            u_wy_out = empty_dummy(v)
            qg_out = empty_dummy(q)
            kg_out = empty_dummy(k)
            v_new_out = empty_dummy(v)
        return (
            o,
            final_state_out,
            h_out,
            g_cumsum_out,
            Aqk_out,
            Akk_out,
            q_norm_out,
            q_rstd_out,
            k_norm_out,
            k_rstd_out,
            cp_h0_out,
            w_wy_out,
            u_wy_out,
            qg_out,
            kg_out,
            v_new_out,
        )


def _chunk_gdn2_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    safe_gate: bool,
    lower_bound: float | None,
    chunk_size: int,
    disable_recompute: bool,
    return_intermediate_states: bool,
    state_v_first: bool,
    cp_group_name: str | None,
    cp_meta: Sequence[int] | None,
    cp_pre_num_ranks_dev: torch.Tensor | None,
    cp_post_num_ranks_dev: torch.Tensor | None,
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
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    B, T, H, K = q.shape
    V = v.shape[-1]
    N = B if cu_seqlens is None else cu_seqlens.shape[0] - 1
    o = q.new_empty(B, T, H, V)
    state_dims = (V, K) if state_v_first else (K, V)
    final_state = (
        q.new_empty(N, H, *state_dims, dtype=torch.float32)
        if output_final_state
        else empty_dummy(q, torch.float32)
    )
    need_h = return_intermediate_states or (disable_recompute and save_for_bwd)
    if need_h:
        if cu_seqlens is None:
            NT = (T + chunk_size - 1) // chunk_size
        elif chunk_indices is not None:
            NT = chunk_indices.shape[0]
        elif not return_intermediate_states:
            NT = varlen_nt_max(T, chunk_size, cu_seqlens)
        else:
            NT = torch.library.get_ctx().new_dynamic_size()
        h = k.new_empty(B, NT, H, *state_dims)
    else:
        h = empty_dummy(k)
    if save_for_bwd and not return_intermediate_states:
        g_cumsum = (
            torch.empty_like(g, dtype=torch.float32, memory_format=torch.contiguous_format)
            if (disable_recompute or not use_gate_in_kernel)
            else empty_dummy(g, torch.float32)
        )
        Aqk = k.new_empty(B, T, H, chunk_size)
        Akk = k.new_empty(B, T, H, chunk_size)
        q_norm = torch.empty_like(q, memory_format=torch.contiguous_format) if use_qk_l2norm_in_kernel else empty_dummy(q)
        q_rstd = q.new_empty(q.shape[:-1], dtype=torch.float32) if use_qk_l2norm_in_kernel else empty_dummy(q, torch.float32)
        k_norm = torch.empty_like(k, memory_format=torch.contiguous_format) if use_qk_l2norm_in_kernel else empty_dummy(k)
        k_rstd = k.new_empty(k.shape[:-1], dtype=torch.float32) if use_qk_l2norm_in_kernel else empty_dummy(k, torch.float32)
        cp_n = cp_h0_batch_size(cp_group_name, cp_meta)
        if cp_n > 0:
            cp_h0 = q.new_empty(cp_n, H, *state_dims, dtype=torch.float32)
        else:
            cp_h0 = empty_dummy(q, torch.float32)
        w_wy = torch.empty_like(k, memory_format=torch.contiguous_format) if disable_recompute else empty_dummy(k)
        u_wy = torch.empty_like(v, memory_format=torch.contiguous_format) if disable_recompute else empty_dummy(v)
        qg = torch.empty_like(q, memory_format=torch.contiguous_format) if disable_recompute else empty_dummy(q)
        kg = torch.empty_like(k, memory_format=torch.contiguous_format) if disable_recompute else empty_dummy(k)
        v_new = torch.empty_like(v, memory_format=torch.contiguous_format) if disable_recompute else empty_dummy(v)
    else:
        g_cumsum = empty_dummy(g, torch.float32)
        Aqk = empty_dummy(k)
        Akk = empty_dummy(k)
        q_norm = empty_dummy(q)
        q_rstd = empty_dummy(q, torch.float32)
        k_norm = empty_dummy(k)
        k_rstd = empty_dummy(k, torch.float32)
        cp_h0 = empty_dummy(q, torch.float32)
        w_wy = empty_dummy(k)
        u_wy = empty_dummy(v)
        qg = empty_dummy(q)
        kg = empty_dummy(k)
        v_new = empty_dummy(v)
    return (
        o,
        final_state,
        h,
        g_cumsum,
        Aqk,
        Akk,
        q_norm,
        q_rstd,
        k_norm,
        k_rstd,
        cp_h0,
        w_wy,
        u_wy,
        qg,
        kg,
        v_new,
    )


@torch.library.custom_op("fla::chunk_gdn2_fwd", mutates_args=())
def _chunk_gdn2_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    safe_gate: bool,
    lower_bound: float | None,
    chunk_size: int,
    disable_recompute: bool,
    return_intermediate_states: bool,
    state_v_first: bool,
    cp_group_name: str | None,
    cp_meta: Sequence[int] | None,
    cp_pre_num_ranks_dev: torch.Tensor | None,
    cp_post_num_ranks_dev: torch.Tensor | None,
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
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    return _chunk_gdn2_fwd_impl(
        q, k, v, g, b, w, A_log, dt_bias, scale, initial_state, output_final_state,
        use_qk_l2norm_in_kernel, use_gate_in_kernel, cu_seqlens, cu_seqlens_cpu, chunk_indices,
        safe_gate, lower_bound, chunk_size, disable_recompute, return_intermediate_states,
        state_v_first, cp_group_name, cp_meta, cp_pre_num_ranks_dev, cp_post_num_ranks_dev,
        save_for_bwd, meta_token,
    )


_chunk_gdn2_fwd_op.register_fake(_chunk_gdn2_fwd_fake)


@torch.library.custom_op("fla::chunk_gdn2_cp_fwd", mutates_args=())
def _chunk_gdn2_cp_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    safe_gate: bool,
    lower_bound: float | None,
    chunk_size: int,
    disable_recompute: bool,
    return_intermediate_states: bool,
    state_v_first: bool,
    cp_group_name: str | None,
    cp_meta: Sequence[int] | None,
    cp_pre_num_ranks_dev: torch.Tensor | None,
    cp_post_num_ranks_dev: torch.Tensor | None,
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
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    return _chunk_gdn2_fwd_impl(
        q, k, v, g, b, w, A_log, dt_bias, scale, initial_state, output_final_state,
        use_qk_l2norm_in_kernel, use_gate_in_kernel, cu_seqlens, cu_seqlens_cpu, chunk_indices,
        safe_gate, lower_bound, chunk_size, disable_recompute, return_intermediate_states,
        state_v_first, cp_group_name, cp_meta, cp_pre_num_ranks_dev, cp_post_num_ranks_dev,
        save_for_bwd, meta_token,
    )


_chunk_gdn2_cp_fwd_op.register_fake(_chunk_gdn2_fwd_fake)
register_effectful_op(torch.ops.fla.chunk_gdn2_cp_fwd.default)


def _chunk_gdn2_bwd_impl(
    q: torch.Tensor,
    q_rstd: torch.Tensor | None,
    k: torch.Tensor,
    k_rstd: torch.Tensor | None,
    v: torch.Tensor,
    g_cumsum: torch.Tensor | None,
    g_input: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    Aqk: torch.Tensor,
    Akk: torch.Tensor,
    w_wy: torch.Tensor | None,
    u_wy: torch.Tensor | None,
    qg: torch.Tensor | None,
    kg: torch.Tensor | None,
    v_new: torch.Tensor | None,
    h: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    scale: float,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    safe_gate: bool,
    lower_bound: float | None,
    chunk_size: int,
    disable_recompute: bool,
    state_v_first: bool,
    cp_group_name: str | None,
    cp_meta: Sequence[int] | None,
    cp_pre_num_ranks_dev: torch.Tensor | None,
    cp_post_num_ranks_dev: torch.Tensor | None,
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
    with custom_op_ctx(q, cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu, for_backward=True, meta_token=meta_token):
        (
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g_cumsum,
            g_input,
            b,
            w,
            A_log,
            dt_bias,
            Aqk,
            Akk,
            w_wy,
            u_wy,
            qg,
            kg,
            v_new,
            h,
            initial_state,
            do,
            dht,
            cu_seqlens,
            chunk_indices,
        ) = map(
            make_contiguous,
            (
                q,
                q_rstd,
                k,
                k_rstd,
                v,
                g_cumsum,
                g_input,
                b,
                w,
                A_log,
                dt_bias,
                Aqk,
                Akk,
                w_wy,
                u_wy,
                qg,
                kg,
                v_new,
                h,
                initial_state,
                do,
                dht,
                cu_seqlens,
                chunk_indices,
            ),
        )
        cp_context = unpack_cp_context(
            cp_group_name, cp_meta, cu_seqlens, cu_seqlens_cpu, cp_pre_num_ranks_dev, cp_post_num_ranks_dev,
        )
        chunk_indices_eff = (
            prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
            if (cu_seqlens is not None and chunk_indices is None)
            else chunk_indices
        )
        h = unpad_varlen_h(h, chunk_indices_eff)
        dq, dk, dv, db, dw, dg, dh0, dA_log, dt_bias_grad = chunk_gdn2_bwd(
            q=q,
            k=k,
            v=v,
            b=b,
            w_gate=w,
            Aqk=Aqk,
            Akk=Akk,
            scale=scale,
            initial_state=initial_state,
            do=do,
            dht=dht,
            g=g_cumsum,
            g_org=g_input if use_gate_in_kernel else None,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices_eff,
            chunk_size=chunk_size,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            use_gate_in_kernel=use_gate_in_kernel,
            A_log=A_log,
            dt_bias=dt_bias,
            state_v_first=state_v_first,
            w_wy=w_wy,
            u_wy=u_wy,
            qg=qg,
            kg=kg,
            v_new=v_new,
            h=h,
            disable_recompute=disable_recompute,
            cp_context=cp_context,
        )
        if use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)
        dh0_out = dh0 if dh0 is not None else empty_dummy(q, torch.float32)
        dA_log_out = dA_log if dA_log is not None else empty_dummy(q, torch.float32)
        dt_bias_out = dt_bias_grad if dt_bias_grad is not None else empty_dummy(q, torch.float32)
        return (
            dq.to(q.dtype),
            dk.to(k.dtype),
            dv.to(v.dtype),
            dg.to(g_input.dtype),
            db.to(b.dtype),
            dw.to(w.dtype),
            dA_log_out,
            dt_bias_out,
            dh0_out,
        )


def _chunk_gdn2_bwd_fake(
    q: torch.Tensor,
    q_rstd: torch.Tensor | None,
    k: torch.Tensor,
    k_rstd: torch.Tensor | None,
    v: torch.Tensor,
    g_cumsum: torch.Tensor | None,
    g_input: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    Aqk: torch.Tensor,
    Akk: torch.Tensor,
    w_wy: torch.Tensor | None,
    u_wy: torch.Tensor | None,
    qg: torch.Tensor | None,
    kg: torch.Tensor | None,
    v_new: torch.Tensor | None,
    h: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    scale: float,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    safe_gate: bool,
    lower_bound: float | None,
    chunk_size: int,
    disable_recompute: bool,
    state_v_first: bool,
    cp_group_name: str | None,
    cp_meta: Sequence[int] | None,
    cp_pre_num_ranks_dev: torch.Tensor | None,
    cp_post_num_ranks_dev: torch.Tensor | None,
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
    dh0 = (
        torch.empty_like(initial_state, dtype=torch.float32, memory_format=torch.contiguous_format)
        if (initial_state is not None and cp_meta is None)
        else empty_dummy(q, torch.float32)
    )
    dA_log = torch.empty_like(A_log, memory_format=torch.contiguous_format) if (use_gate_in_kernel and A_log is not None) else empty_dummy(q, torch.float32)
    dt_bias_grad = torch.empty_like(dt_bias, memory_format=torch.contiguous_format) if (use_gate_in_kernel and dt_bias is not None) else empty_dummy(q, torch.float32)
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty_like(k, memory_format=torch.contiguous_format),
        torch.empty_like(v, memory_format=torch.contiguous_format),
        torch.empty_like(g_input, memory_format=torch.contiguous_format),
        torch.empty_like(b, memory_format=torch.contiguous_format),
        torch.empty_like(w, memory_format=torch.contiguous_format),
        dA_log,
        dt_bias_grad,
        dh0,
    )


@torch.library.custom_op("fla::chunk_gdn2_bwd", mutates_args=())
def _chunk_gdn2_bwd_op(
    q: torch.Tensor,
    q_rstd: torch.Tensor | None,
    k: torch.Tensor,
    k_rstd: torch.Tensor | None,
    v: torch.Tensor,
    g_cumsum: torch.Tensor | None,
    g_input: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    Aqk: torch.Tensor,
    Akk: torch.Tensor,
    w_wy: torch.Tensor | None,
    u_wy: torch.Tensor | None,
    qg: torch.Tensor | None,
    kg: torch.Tensor | None,
    v_new: torch.Tensor | None,
    h: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    scale: float,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    safe_gate: bool,
    lower_bound: float | None,
    chunk_size: int,
    disable_recompute: bool,
    state_v_first: bool,
    cp_group_name: str | None,
    cp_meta: Sequence[int] | None,
    cp_pre_num_ranks_dev: torch.Tensor | None,
    cp_post_num_ranks_dev: torch.Tensor | None,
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
    return _chunk_gdn2_bwd_impl(
        q, q_rstd, k, k_rstd, v, g_cumsum, g_input, b, w, A_log, dt_bias,
        Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h, initial_state, do, dht,
        cu_seqlens, cu_seqlens_cpu, chunk_indices, scale, use_qk_l2norm_in_kernel,
        use_gate_in_kernel, safe_gate, lower_bound, chunk_size, disable_recompute,
        state_v_first, cp_group_name, cp_meta, cp_pre_num_ranks_dev, cp_post_num_ranks_dev,
        meta_token,
    )


_chunk_gdn2_bwd_op.register_fake(_chunk_gdn2_bwd_fake)


@torch.library.custom_op("fla::chunk_gdn2_cp_bwd", mutates_args=())
def _chunk_gdn2_cp_bwd_op(
    q: torch.Tensor,
    q_rstd: torch.Tensor | None,
    k: torch.Tensor,
    k_rstd: torch.Tensor | None,
    v: torch.Tensor,
    g_cumsum: torch.Tensor | None,
    g_input: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    Aqk: torch.Tensor,
    Akk: torch.Tensor,
    w_wy: torch.Tensor | None,
    u_wy: torch.Tensor | None,
    qg: torch.Tensor | None,
    kg: torch.Tensor | None,
    v_new: torch.Tensor | None,
    h: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    scale: float,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    safe_gate: bool,
    lower_bound: float | None,
    chunk_size: int,
    disable_recompute: bool,
    state_v_first: bool,
    cp_group_name: str | None,
    cp_meta: Sequence[int] | None,
    cp_pre_num_ranks_dev: torch.Tensor | None,
    cp_post_num_ranks_dev: torch.Tensor | None,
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
    return _chunk_gdn2_bwd_impl(
        q, q_rstd, k, k_rstd, v, g_cumsum, g_input, b, w, A_log, dt_bias,
        Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h, initial_state, do, dht,
        cu_seqlens, cu_seqlens_cpu, chunk_indices, scale, use_qk_l2norm_in_kernel,
        use_gate_in_kernel, safe_gate, lower_bound, chunk_size, disable_recompute,
        state_v_first, cp_group_name, cp_meta, cp_pre_num_ranks_dev, cp_post_num_ranks_dev,
        meta_token,
    )


_chunk_gdn2_cp_bwd_op.register_fake(_chunk_gdn2_bwd_fake)
register_effectful_op(torch.ops.fla.chunk_gdn2_cp_bwd.default)


def _chunk_gdn2_setup_context(ctx, inputs, output):
    (
        q,
        k,
        v,
        g_input,
        b,
        w,
        A_log,
        dt_bias,
        scale,
        initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel,
        use_gate_in_kernel,
        cu_seqlens,
        cu_seqlens_cpu,
        chunk_indices,
        safe_gate,
        lower_bound,
        chunk_size,
        disable_recompute,
        return_intermediate_states,
        state_v_first,
        cp_group_name,
        cp_meta,
        cp_pre_num_ranks_dev,
        cp_post_num_ranks_dev,
        save_for_bwd,
        meta_token,
    ) = inputs
    (
        o,
        final_state,
        h,
        g_cumsum,
        Aqk,
        Akk,
        q_norm,
        q_rstd,
        k_norm,
        k_rstd,
        cp_h0,
        w_wy,
        u_wy,
        qg,
        kg,
        v_new,
    ) = output
    non_diff = [
        h,
        g_cumsum,
        Aqk,
        Akk,
        q_norm,
        q_rstd,
        k_norm,
        k_rstd,
        cp_h0,
        w_wy,
        u_wy,
        qg,
        kg,
        v_new,
    ]
    if not output_final_state:
        non_diff.append(final_state)
    ctx.mark_non_differentiable(*non_diff)
    ctx.set_materialize_grads(False)
    has_g_cumsum = disable_recompute or not use_gate_in_kernel
    ctx.save_for_backward(
        q_norm if use_qk_l2norm_in_kernel else q,
        q_rstd if use_qk_l2norm_in_kernel else None,
        k_norm if use_qk_l2norm_in_kernel else k,
        k_rstd if use_qk_l2norm_in_kernel else None,
        v,
        g_cumsum if has_g_cumsum else None,
        g_input,
        b,
        w,
        A_log,
        dt_bias,
        Aqk,
        Akk,
        w_wy if disable_recompute else None,
        u_wy if disable_recompute else None,
        qg if disable_recompute else None,
        kg if disable_recompute else None,
        v_new if disable_recompute else None,
        h if disable_recompute else None,
        cp_h0 if cp_h0_batch_size(cp_group_name, cp_meta) > 0 else initial_state,
        cu_seqlens,
        cu_seqlens_cpu,
        chunk_indices,
        cp_pre_num_ranks_dev,
        cp_post_num_ranks_dev,
        meta_token,
    )
    ctx.scale = scale
    ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
    ctx.use_gate_in_kernel = use_gate_in_kernel
    ctx.safe_gate = safe_gate
    ctx.lower_bound = lower_bound
    ctx.chunk_size = chunk_size
    ctx.disable_recompute = disable_recompute
    ctx.state_v_first = state_v_first
    ctx.cp_group_name = cp_group_name
    ctx.cp_meta = cp_meta
    ctx.has_initial_state = initial_state is not None
    ctx.has_A_log = use_gate_in_kernel and A_log is not None
    ctx.has_dt_bias = use_gate_in_kernel and dt_bias is not None


def _chunk_gdn2_backward(ctx, do, dht, *_unused):
    (
        q,
        q_rstd,
        k,
        k_rstd,
        v,
        g_cumsum,
        g_input,
        b,
        w,
        A_log,
        dt_bias,
        Aqk,
        Akk,
        w_wy,
        u_wy,
        qg,
        kg,
        v_new,
        h,
        initial_state,
        cu_seqlens,
        cu_seqlens_cpu,
        chunk_indices,
        cp_pre_num_ranks_dev,
        cp_post_num_ranks_dev,
        meta_token,
    ) = ctx.saved_tensors
    if do is None:
        do = torch.zeros_like(v, dtype=q.dtype)
    bwd_op = _chunk_gdn2_cp_bwd_op if ctx.cp_meta is not None else _chunk_gdn2_bwd_op
    dq, dk, dv, dg, db, dw, dA_log, dt_bias_grad, dh0 = bwd_op(
        q,
        q_rstd,
        k,
        k_rstd,
        v,
        g_cumsum,
        g_input,
        b,
        w,
        A_log,
        dt_bias,
        Aqk,
        Akk,
        w_wy,
        u_wy,
        qg,
        kg,
        v_new,
        h,
        initial_state,
        do,
        dht,
        cu_seqlens,
        cu_seqlens_cpu,
        chunk_indices,
        ctx.scale,
        ctx.use_qk_l2norm_in_kernel,
        ctx.use_gate_in_kernel,
        ctx.safe_gate,
        ctx.lower_bound,
        ctx.chunk_size,
        ctx.disable_recompute,
        ctx.state_v_first,
        ctx.cp_group_name,
        ctx.cp_meta,
        cp_pre_num_ranks_dev,
        cp_post_num_ranks_dev,
        meta_token,
    )
    return (
        dq,
        dk,
        dv,
        dg,
        db,
        dw,
        dA_log if ctx.has_A_log else None,
        dt_bias_grad if ctx.has_dt_bias else None,
        None,
        dh0 if ctx.has_initial_state else None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


_chunk_gdn2_fwd_op.register_autograd(
    _chunk_gdn2_backward,
    setup_context=_chunk_gdn2_setup_context,
)
_chunk_gdn2_cp_fwd_op.register_autograd(
    _chunk_gdn2_backward,
    setup_context=_chunk_gdn2_setup_context,
)


def chunk_gdn2(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    disable_recompute: bool = False,
    return_intermediate_states: bool = False,
    state_v_first: bool = False,
    cp_context: FLACPContext | None = None,
    chunk_indices: torch.LongTensor | None = None,
    **kwargs,
):
    r"""
    Chunkwise forward for Gated DeltaNet 2 (GDN-2).

    The matrix-state recurrence on ``S in R^{K x V}`` is

        S_t = (I - k_t (b_t * k_t)^T) Diag(exp(g_t)) S_{t-1} + k_t (w_t * v_t)^T

    where ``b in R^K`` and ``w in R^V`` are channel-wise erase and write gates.
    Setting ``b = w = beta`` (scalar) recovers KDA.

    Args:
        q (torch.Tensor):
            queries of shape ``[B, T, H, K]``.
        k (torch.Tensor):
            keys of shape ``[B, T, H, K]``.
        v (torch.Tensor):
            values of shape ``[B, T, H, V]``.
        g (torch.Tensor):
            (forget) log-decay of shape ``[B, T, H, K]``.
            With ``use_gate_in_kernel=True`` this is the raw pre-activation,
            and the kernel computes ``-exp(A_log) * softplus(g + dt_bias)`` (or the bounded variant if ``lower_bound`` is set).
        b (torch.Tensor):
            channel-wise ERASE gate of shape ``[B, T, H, K]``. Replaces KDA's scalar beta. Typical range: ``[0, 2]``.
        w (torch.Tensor):
            channel-wise WRITE gate of shape ``[B, T, H, V]``. New for GDN-2. Typical range: ``[0, 1]``.
        scale (float, Optional):
            attention scale. Default: ``1 / sqrt(K)``.
        initial_state (torch.Tensor, Optional):
            initial state in float32, of shape ``[N, H, K, V]`` (or ``[N, H, V, K]`` if ``state_v_first=True``).
        output_final_state (bool, Optional):
            whether to output the final recurrent state. Default: `False`.
        use_qk_l2norm_in_kernel (bool, Optional):
            L2-normalize q and k inside the kernel. Default: `False`.
        use_gate_in_kernel (bool, Optional):
            compute the gate activation inside the kernel from raw ``g`` and ``A_log``
            (plus optional ``dt_bias``, ``lower_bound``).
            When ``lower_bound`` is set, ``A_log`` may be ``None``,
            in which case the gate is ``lower_bound * sigmoid(g + dt_bias)``. Default: `False`.
        cu_seqlens (torch.LongTensor, Optional):
            ``[N+1]`` packed-sequence offsets. Requires batch size 1.
        cu_seqlens_cpu (torch.LongTensor, Optional):
            CPU mirror of ``cu_seqlens``, forwarded to the state-recurrence kernel.
        safe_gate (bool, Optional):
            use the safe-gate intra kernel variant (M=16 TensorCore path;
            requires gate values in ``[-5, 0)`` if combined with ``use_gate_in_kernel=True``). Default: `False`.
        lower_bound (float, Optional):
            when ``safe_gate=True`` and ``use_gate_in_kernel=True``,
            use the bounded gate activation ``lower_bound * sigmoid(exp(A_log) * g)``. Must lie in ``[-5, 0)``.
        disable_recompute (bool, Optional):
            retain forward intermediates for a faster backward at the cost of memory. Default: `False`.
        return_intermediate_states (bool, Optional):
            when ``True``, also returns the per-chunk pre-states ``h`` with the dtype of ``k``
            (shape ``[B, NT, H, K, V]``, or ``[B, NT, H, V, K]`` when ``state_v_first=True``).
            Must be used inside ``torch.inference_mode()``. Default: `False`.
        state_v_first (bool, Optional):
            store the recurrent state in ``[V, K]`` layout instead of the default ``[K, V]``. Default: `False`.
        cp_context (FLACPContext, Optional):
            context-parallel context for distributed training across multiple devices.
            When provided, ``initial_state`` and ``output_final_state`` are not supported,
            and ``cu_seqlens`` / ``cu_seqlens_cpu`` are overridden by the context. Default: `None`.

    Returns:
        - Normal mode: ``(o, final_state)``.
        - Intermediate mode (``return_intermediate_states=True``): ``(o, final_state, h)``.

    Examples::

        >>> import torch
        >>> import torch.nn.functional as F
        >>> from fla.ops.gdn2 import chunk_gdn2
        >>> B, T, H, K, V = 2, 1024, 4, 128, 128
        >>> q = torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda')
        >>> k = torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda')
        >>> v = torch.randn(B, T, H, V, dtype=torch.bfloat16, device='cuda')
        >>> g = F.logsigmoid(torch.rand(B, T, H, K, device='cuda')).to(torch.bfloat16)
        >>> b = torch.rand(B, T, H, K, dtype=torch.bfloat16, device='cuda')
        >>> w = torch.rand(B, T, H, V, dtype=torch.bfloat16, device='cuda')
        >>> o, ht = chunk_gdn2(q, k, v, g, b, w, output_final_state=True)
    """
    if 'transpose_state_layout' in kwargs:
        if state_v_first:
            raise ValueError('Cannot pass both `state_v_first` and the deprecated `transpose_state_layout`.')
        warnings.warn(
            '`transpose_state_layout` is deprecated and renamed to `state_v_first`.',
            DeprecationWarning,
            stacklevel=2,
        )
        state_v_first = kwargs.pop('transpose_state_layout')

    if cp_context is not None:
        assert initial_state is None, 'Initial state is not supported for CP'
        assert output_final_state is False, 'Output final state is not supported for CP'
        assert cp_context.cu_seqlens is not None, 'cu_seqlens is required for CP'
        # Override cu_seqlens and cu_seqlens_cpu with the ones from the context
        cu_seqlens = cp_context.cu_seqlens
        if cp_context.cu_seqlens_cpu is not None:
            cu_seqlens_cpu = cp_context.cu_seqlens_cpu

    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`. "
                f"Please flatten variable-length inputs before processing."
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}."
            )
    if initial_state is not None:
        assert initial_state.dtype == torch.float32, 'initial_state must be in float32.'

    A_log, dt_bias = None, None
    if use_gate_in_kernel:
        A_log, dt_bias = kwargs.get('A_log'), kwargs.get('dt_bias')
        if A_log is None and lower_bound is None:
            raise ValueError('`A_log` must be provided when `use_gate_in_kernel=True` and `lower_bound` is not set.')

    chunk_size = kwargs.pop('chunk_size', 64)
    if chunk_size != 64:
        # The blocked solver in chunk_fwd_intra is hardcoded to NC=4 sub-chunks of
        # size 16, which assumes BT == 64.
        raise ValueError(f"`chunk_size` must be 64 for GDN-2, got {chunk_size}.")

    if safe_gate and use_gate_in_kernel:
        if lower_bound is None:
            raise ValueError('`lower_bound` must be specified when `safe_gate=True` and `use_gate_in_kernel=True`.')
        if not (-5 <= lower_bound < 0):
            raise ValueError(f"`lower_bound` must be in the safe range [-5, 0), got {lower_bound}.")

    assert q.shape == k.shape == g.shape, 'q, k, g must have the same shape.'
    assert k.shape[-1] <= 256, f"GDN-2 only supports key headdim <= 256, got {k.shape[-1]}."
    assert b.shape == q.shape, (
        f"b (channel-wise erase gate) must have shape [B, T, H, K] matching q; "
        f"got {tuple(b.shape)} vs q {tuple(q.shape)}."
    )
    assert w.shape == v.shape, (
        f"w (channel-wise write gate) must have shape [B, T, H, V] matching v; "
        f"got {tuple(w.shape)} vs v {tuple(v.shape)}."
    )
    assert v.shape == (*q.shape[:3], v.shape[-1]), (
        f"v must have shape [B, T, H, V] matching q on (B, T, H); "
        f"got {tuple(v.shape)} vs q {tuple(q.shape)}."
    )

    if return_intermediate_states:
        assert not torch.is_grad_enabled(), 'return_intermediate_states is only allowed in inference mode'
        if not torch.compiler.is_compiling():
            assert torch.is_inference_mode_enabled(), 'return_intermediate_states is only allowed in inference mode'
        assert disable_recompute is False, 'return_intermediate_states must be used with disable_recompute=False'

    if scale is None:
        scale = k.shape[-1] ** -0.5

    if not torch.compiler.is_compiling():
        return ChunkGDN2Function.apply(
            q,
            k,
            v,
            g,
            b,
            w,
            A_log,
            dt_bias,
            scale,
            initial_state,
            output_final_state,
            use_qk_l2norm_in_kernel,
            use_gate_in_kernel,
            cu_seqlens,
            cu_seqlens_cpu,
            safe_gate,
            lower_bound,
            chunk_size,
            disable_recompute,
            return_intermediate_states,
            state_v_first,
            cp_context,
            chunk_indices,
        )

    cp_group_name, cp_meta, cp_pre_num_ranks_dev, cp_post_num_ranks_dev = pack_cp_context(cp_context)
    fwd_op = _chunk_gdn2_cp_fwd_op if cp_meta is not None else _chunk_gdn2_fwd_op
    o, final_state, h, *_ = call_contiguous_op(
        fwd_op,
        q,
        k,
        v,
        g,
        b,
        w,
        A_log,
        dt_bias,
        scale,
        initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel,
        use_gate_in_kernel,
        cu_seqlens,
        cu_seqlens_cpu,
        chunk_indices,
        safe_gate,
        lower_bound,
        chunk_size,
        disable_recompute,
        return_intermediate_states,
        state_v_first,
        cp_group_name,
        cp_meta,
        cp_pre_num_ranks_dev,
        cp_post_num_ranks_dev,
        needs_backward(q, k, v, g, b, w, A_log, dt_bias, initial_state),
        varlen_meta_token(cu_seqlens, cu_seqlens_cpu),
    )
    final_state_out = final_state if output_final_state else None
    if return_intermediate_states:
        return o, final_state_out, h
    return o, final_state_out
