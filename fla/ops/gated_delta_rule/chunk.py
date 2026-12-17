# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import warnings
from collections.abc import Sequence

import torch
import triton

from fla.backends import dispatch
from fla.modules.norm.l2norm import l2norm_bwd, l2norm_fwd
from fla.ops.common.gate import fused_beta_sigmoid, fused_beta_sigmoid_bwd
from fla.ops.cp import FLACPContext
from fla.ops.gated_delta_rule.chunk_bwd import chunk_gated_delta_rule_bwd
from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd
from fla.ops.utils.index import prepare_chunk_indices, prepare_chunk_indices_static
from fla.utils import IS_NPU, autocast_custom_bwd, autocast_custom_fwd, input_guard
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


class ChunkGatedDeltaRuleFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor,
        output_final_state: bool,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None,
        chunk_indices: torch.LongTensor | None = None,
        use_qk_l2norm_in_kernel: bool = False,
        use_gate_in_kernel: bool = False,
        A_log: torch.Tensor | None = None,
        dt_bias: torch.Tensor | None = None,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        cp_context: FLACPContext | None = None,
        chunk_size: int = 64,
        return_intermediate_states: bool = False,
        disable_recompute: bool = False,
        use_graph: bool = False,
    ):
        q_rstd, k_rstd = None, None
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)

        beta_raw = beta
        if use_beta_sigmoid_in_kernel:
            beta = fused_beta_sigmoid(x=beta_raw, scale=2.0 if allow_neg_eigval else 1.0)

        chunk_offsets = None
        if cu_seqlens is not None and use_graph:
            nt_max = triton.cdiv(q.shape[1], chunk_size) + len(cu_seqlens) - 2
            chunk_indices, chunk_offsets = prepare_chunk_indices_static(
                cu_seqlens=cu_seqlens,
                chunk_size=chunk_size,
                nt_max=nt_max,
            )
        elif cu_seqlens is not None and chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens=cu_seqlens, chunk_size=chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        g, o, A, final_state, initial_state, g_input, h, w, v_new = chunk_gated_delta_rule_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            cp_context=cp_context,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            use_gate_in_kernel=use_gate_in_kernel,
            A_log=A_log,
            dt_bias=dt_bias,
            chunk_size=chunk_size,
            return_intermediate_states=return_intermediate_states,
            disable_recompute=disable_recompute,
            use_graph=use_graph and cu_seqlens is not None,
        )
        if return_intermediate_states:
            return o.to(q.dtype), final_state, h
        if not disable_recompute:
            h = None
        ctx.save_for_backward(
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g,
            beta_raw,
            beta,
            A,
            initial_state,
            cu_seqlens,
            chunk_indices,
            g_input,
            A_log,
            dt_bias,
            w,
            v_new,
            h,
        )
        ctx.scale = scale
        ctx.chunk_size = chunk_size
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.use_beta_sigmoid_in_kernel = use_beta_sigmoid_in_kernel
        ctx.allow_neg_eigval = allow_neg_eigval
        ctx.cp_context = cp_context
        ctx.state_v_first = state_v_first
        ctx.use_gate_in_kernel = use_gate_in_kernel
        ctx.use_graph = use_graph
        return o.to(q.dtype), final_state

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(
        ctx,
        do: torch.Tensor,
        dht: torch.Tensor,
    ):
        if ctx.use_graph:
            raise NotImplementedError('GDN graph mode supports the forward pass only.')
        (
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g,
            beta_raw,
            beta,
            A,
            initial_state,
            cu_seqlens,
            chunk_indices,
            g_input,
            A_log,
            dt_bias,
            w,
            v_new,
            h,
        ) = ctx.saved_tensors
        dq, dk, dv, db, dg, dh0, dA_log, ddt_bias = chunk_gated_delta_rule_bwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A=A,
            scale=ctx.scale,
            initial_state=initial_state,
            do=do,
            dht=dht,
            state_v_first=ctx.state_v_first,
            cu_seqlens=cu_seqlens,
            cp_context=ctx.cp_context,
            chunk_indices=chunk_indices,
            use_gate_in_kernel=ctx.use_gate_in_kernel,
            g_input=g_input,
            A_log=A_log,
            dt_bias=dt_bias,
            chunk_size=ctx.chunk_size,
            w=w,
            v_new=v_new,
            h=h,
        )
        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)
        if ctx.use_beta_sigmoid_in_kernel:
            db = fused_beta_sigmoid_bwd(x=beta_raw, dy=db, scale=2.0 if ctx.allow_neg_eigval else 1.0)
        return (
            dq.to(q), dk.to(k), dv.to(v), dg.to(g), db.to(beta_raw),
            None, dh0, None, None, None, None, None, None, None, dA_log, ddt_bias,
            None, None, None, None, None, None, None,
        )


def _chunk_gated_delta_rule_fwd_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    state_v_first: bool,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    use_beta_sigmoid_in_kernel: bool,
    allow_neg_eigval: bool,
    cp_group_name: str | None,
    cp_meta: Sequence[int] | None,
    cp_pre_num_ranks_dev: torch.Tensor | None,
    cp_post_num_ranks_dev: torch.Tensor | None,
    chunk_size: int,
    return_intermediate_states: bool,
    disable_recompute: bool,
    use_graph: bool,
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
]:
    with custom_op_ctx(q, meta_token=meta_token, cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu, save_for_bwd=save_for_bwd):
        q, k, v, g, beta, initial_state, cu_seqlens, chunk_indices, A_log, dt_bias = map(
            make_contiguous,
            (q, k, v, g, beta, initial_state, cu_seqlens, chunk_indices, A_log, dt_bias),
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

        beta_post = fused_beta_sigmoid(x=beta, scale=2.0 if allow_neg_eigval else 1.0) if use_beta_sigmoid_in_kernel else beta

        chunk_offsets = None
        if cu_seqlens is not None and use_graph:
            nt_max = triton.cdiv(q.shape[1], chunk_size) + len(cu_seqlens) - 2
            chunk_indices_eff, chunk_offsets = prepare_chunk_indices_static(
                cu_seqlens=cu_seqlens,
                chunk_size=chunk_size,
                nt_max=nt_max,
            )
        elif cu_seqlens is not None and chunk_indices is None:
            chunk_indices_eff = prepare_chunk_indices(
                cu_seqlens=cu_seqlens,
                chunk_size=chunk_size,
                cu_seqlens_cpu=cu_seqlens_cpu,
            )
        else:
            chunk_indices_eff = chunk_indices

        need_h = return_intermediate_states or (disable_recompute and save_for_bwd)
        h_nt = (
            varlen_nt_max(q.shape[1], chunk_size, cu_seqlens)
            if (need_h and not return_intermediate_states and cu_seqlens is not None and not use_graph and chunk_indices is None)
            else None
        )
        g_cumsum, o, A, final_state, cp_h0, _g_input, h, w, v_new = chunk_gated_delta_rule_fwd(
            q=q_norm,
            k=k_norm,
            v=v,
            g=g,
            beta=beta_post,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            cp_context=cp_context,
            chunk_indices=chunk_indices_eff,
            chunk_offsets=chunk_offsets,
            use_gate_in_kernel=use_gate_in_kernel,
            A_log=A_log,
            dt_bias=dt_bias,
            chunk_size=chunk_size,
            return_intermediate_states=return_intermediate_states,
            disable_recompute=disable_recompute,
            use_graph=use_graph and cu_seqlens is not None,
            h_nt=h_nt,
        )
        o = o.to(q.dtype)
        final_state_out = final_state if final_state is not None else empty_dummy(q, torch.float32)
        if need_h and h is not None:
            h_out = pad_varlen_h(h, h_nt) if h_nt is not None else h
        else:
            h_out = empty_dummy(k)
        if save_for_bwd and not return_intermediate_states:
            g_out = g_cumsum
            A_out = A
            q_norm_out = q_norm if use_qk_l2norm_in_kernel else empty_dummy(q)
            q_rstd_out = q_rstd if q_rstd is not None else empty_dummy(q, torch.float32)
            k_norm_out = k_norm if use_qk_l2norm_in_kernel else empty_dummy(k)
            k_rstd_out = k_rstd if k_rstd is not None else empty_dummy(k, torch.float32)
            beta_post_out = beta_post if use_beta_sigmoid_in_kernel else empty_dummy(beta)
            cp_h0_out = cp_h0 if (cp_h0_batch_size(cp_group_name, cp_meta) > 0 and cp_h0 is not None) else empty_dummy(q, torch.float32)
            w_out = w if (disable_recompute and w is not None) else empty_dummy(k)
            v_new_out = v_new if (disable_recompute and v_new is not None) else empty_dummy(v)
        else:
            g_out = empty_dummy(g, torch.float32)
            A_out = empty_dummy(k)
            q_norm_out = empty_dummy(q)
            q_rstd_out = empty_dummy(q, torch.float32)
            k_norm_out = empty_dummy(k)
            k_rstd_out = empty_dummy(k, torch.float32)
            beta_post_out = empty_dummy(beta)
            cp_h0_out = empty_dummy(q, torch.float32)
            w_out = empty_dummy(k)
            v_new_out = empty_dummy(v)
        return (
            o,
            final_state_out,
            h_out,
            g_out,
            A_out,
            q_norm_out,
            q_rstd_out,
            k_norm_out,
            k_rstd_out,
            beta_post_out,
            cp_h0_out,
            w_out,
            v_new_out,
        )


def _chunk_gated_delta_rule_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    state_v_first: bool,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    use_beta_sigmoid_in_kernel: bool,
    allow_neg_eigval: bool,
    cp_group_name: str | None,
    cp_meta: Sequence[int] | None,
    cp_pre_num_ranks_dev: torch.Tensor | None,
    cp_post_num_ranks_dev: torch.Tensor | None,
    chunk_size: int,
    return_intermediate_states: bool,
    disable_recompute: bool,
    use_graph: bool,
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
]:
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    N = B if cu_seqlens is None else cu_seqlens.shape[0] - 1
    o = q.new_empty(B, T, HV, V)
    state_dims = (V, K) if state_v_first else (K, V)
    final_state = (
        q.new_empty(N, HV, *state_dims, dtype=torch.float32)
        if output_final_state
        else empty_dummy(q, torch.float32)
    )
    need_h = return_intermediate_states or (disable_recompute and save_for_bwd)
    if need_h:
        if cu_seqlens is None:
            NT = (T + chunk_size - 1) // chunk_size
        elif use_graph:
            NT = varlen_nt_max(T, chunk_size, cu_seqlens)
        elif chunk_indices is not None:
            NT = chunk_indices.shape[0]
        elif not return_intermediate_states:
            NT = varlen_nt_max(T, chunk_size, cu_seqlens)
        else:
            NT = torch.library.get_ctx().new_dynamic_size()
        h = k.new_empty(B, NT, HV, *state_dims)
    else:
        h = empty_dummy(k)
    if save_for_bwd and not return_intermediate_states:
        g_out = torch.empty_like(g, dtype=torch.float32, memory_format=torch.contiguous_format)
        A = k.new_empty(B, T, HV, chunk_size)
        q_norm = torch.empty_like(q, memory_format=torch.contiguous_format) if use_qk_l2norm_in_kernel else empty_dummy(q)
        q_rstd = q.new_empty(q.shape[:-1], dtype=torch.float32) if use_qk_l2norm_in_kernel else empty_dummy(q, torch.float32)
        k_norm = torch.empty_like(k, memory_format=torch.contiguous_format) if use_qk_l2norm_in_kernel else empty_dummy(k)
        k_rstd = k.new_empty(k.shape[:-1], dtype=torch.float32) if use_qk_l2norm_in_kernel else empty_dummy(k, torch.float32)
        beta_post = (
            torch.empty_like(beta, dtype=torch.float32, memory_format=torch.contiguous_format)
            if use_beta_sigmoid_in_kernel
            else empty_dummy(beta)
        )
        cp_n = cp_h0_batch_size(cp_group_name, cp_meta)
        if cp_n > 0:
            cp_h0 = q.new_empty(cp_n, HV, *state_dims, dtype=torch.float32)
        else:
            cp_h0 = empty_dummy(q, torch.float32)
        w = k.new_empty(B, T, HV, K) if disable_recompute else empty_dummy(k)
        v_new = torch.empty_like(v, memory_format=torch.contiguous_format) if disable_recompute else empty_dummy(v)
    else:
        g_out = empty_dummy(g, torch.float32)
        A = empty_dummy(k)
        q_norm = empty_dummy(q)
        q_rstd = empty_dummy(q, torch.float32)
        k_norm = empty_dummy(k)
        k_rstd = empty_dummy(k, torch.float32)
        beta_post = empty_dummy(beta)
        cp_h0 = empty_dummy(q, torch.float32)
        w = empty_dummy(k)
        v_new = empty_dummy(v)
    return o, final_state, h, g_out, A, q_norm, q_rstd, k_norm, k_rstd, beta_post, cp_h0, w, v_new


@torch.library.custom_op("fla::chunk_gated_delta_rule_fwd", mutates_args=())
def _chunk_gated_delta_rule_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    state_v_first: bool,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    use_beta_sigmoid_in_kernel: bool,
    allow_neg_eigval: bool,
    cp_group_name: str | None,
    cp_meta: Sequence[int] | None,
    cp_pre_num_ranks_dev: torch.Tensor | None,
    cp_post_num_ranks_dev: torch.Tensor | None,
    chunk_size: int,
    return_intermediate_states: bool,
    disable_recompute: bool,
    use_graph: bool,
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
]:
    return _chunk_gated_delta_rule_fwd_impl(
        q, k, v, g, beta, scale, initial_state, output_final_state, state_v_first,
        cu_seqlens, cu_seqlens_cpu, chunk_indices, use_qk_l2norm_in_kernel, use_gate_in_kernel,
        A_log, dt_bias, use_beta_sigmoid_in_kernel, allow_neg_eigval,
        cp_group_name, cp_meta, cp_pre_num_ranks_dev, cp_post_num_ranks_dev,
        chunk_size, return_intermediate_states, disable_recompute, use_graph, save_for_bwd, meta_token,
    )


_chunk_gated_delta_rule_fwd_op.register_fake(_chunk_gated_delta_rule_fwd_fake)


@torch.library.custom_op("fla::chunk_gated_delta_rule_cp_fwd", mutates_args=())
def _chunk_gated_delta_rule_cp_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    state_v_first: bool,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    use_beta_sigmoid_in_kernel: bool,
    allow_neg_eigval: bool,
    cp_group_name: str | None,
    cp_meta: Sequence[int] | None,
    cp_pre_num_ranks_dev: torch.Tensor | None,
    cp_post_num_ranks_dev: torch.Tensor | None,
    chunk_size: int,
    return_intermediate_states: bool,
    disable_recompute: bool,
    use_graph: bool,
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
]:
    return _chunk_gated_delta_rule_fwd_impl(
        q, k, v, g, beta, scale, initial_state, output_final_state, state_v_first,
        cu_seqlens, cu_seqlens_cpu, chunk_indices, use_qk_l2norm_in_kernel, use_gate_in_kernel,
        A_log, dt_bias, use_beta_sigmoid_in_kernel, allow_neg_eigval,
        cp_group_name, cp_meta, cp_pre_num_ranks_dev, cp_post_num_ranks_dev,
        chunk_size, return_intermediate_states, disable_recompute, use_graph, save_for_bwd, meta_token,
    )


_chunk_gated_delta_rule_cp_fwd_op.register_fake(_chunk_gated_delta_rule_fwd_fake)
register_effectful_op(torch.ops.fla.chunk_gated_delta_rule_cp_fwd.default)


def _chunk_gated_delta_rule_bwd_impl(
    q: torch.Tensor,
    q_rstd: torch.Tensor | None,
    k: torch.Tensor,
    k_rstd: torch.Tensor | None,
    v: torch.Tensor,
    g: torch.Tensor,
    beta_raw: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    g_input: torch.Tensor | None,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    w: torch.Tensor | None,
    v_new: torch.Tensor | None,
    h: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    scale: float,
    state_v_first: bool,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    use_beta_sigmoid_in_kernel: bool,
    allow_neg_eigval: bool,
    cp_group_name: str | None,
    cp_meta: Sequence[int] | None,
    cp_pre_num_ranks_dev: torch.Tensor | None,
    cp_post_num_ranks_dev: torch.Tensor | None,
    chunk_size: int,
    use_graph: bool,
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
    if use_graph:
        raise NotImplementedError('GDN graph mode supports the forward pass only.')
    with custom_op_ctx(q, cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu, for_backward=True, meta_token=meta_token):
        (
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g,
            beta_raw,
            beta,
            A,
            initial_state,
            do,
            dht,
            g_input,
            A_log,
            dt_bias,
            w,
            v_new,
            h,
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
                g,
                beta_raw,
                beta,
                A,
                initial_state,
                do,
                dht,
                g_input,
                A_log,
                dt_bias,
                w,
                v_new,
                h,
                cu_seqlens,
                chunk_indices,
            ),
        )
        cp_context = unpack_cp_context(
            cp_group_name, cp_meta, cu_seqlens, cu_seqlens_cpu, cp_pre_num_ranks_dev, cp_post_num_ranks_dev,
        )
        if cu_seqlens is not None and chunk_indices is None:
            chunk_indices = prepare_chunk_indices(
                cu_seqlens=cu_seqlens,
                chunk_size=chunk_size,
                cu_seqlens_cpu=cu_seqlens_cpu,
            )
        h = unpad_varlen_h(h, chunk_indices)
        dq, dk, dv, db, dg, dh0, dA_log, ddt_bias = chunk_gated_delta_rule_bwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A=A,
            scale=scale,
            initial_state=initial_state,
            do=do,
            dht=dht,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            cp_context=cp_context,
            chunk_indices=chunk_indices,
            use_gate_in_kernel=use_gate_in_kernel,
            g_input=g_input,
            A_log=A_log,
            dt_bias=dt_bias,
            chunk_size=chunk_size,
            w=w,
            v_new=v_new,
            h=h,
        )
        if use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)
        if use_beta_sigmoid_in_kernel:
            db = fused_beta_sigmoid_bwd(x=beta_raw, dy=db, scale=2.0 if allow_neg_eigval else 1.0)
        g_ref = g_input if g_input is not None else g
        dh0_out = dh0 if dh0 is not None else empty_dummy(q, torch.float32)
        dA_log_out = dA_log if dA_log is not None else empty_dummy(q, torch.float32)
        ddt_bias_out = ddt_bias if ddt_bias is not None else empty_dummy(q, torch.float32)
        return dq.to(q), dk.to(k), dv.to(v), dg.to(g_ref), db.to(beta_raw), dh0_out, dA_log_out, ddt_bias_out


def _chunk_gated_delta_rule_bwd_fake(
    q: torch.Tensor,
    q_rstd: torch.Tensor | None,
    k: torch.Tensor,
    k_rstd: torch.Tensor | None,
    v: torch.Tensor,
    g: torch.Tensor,
    beta_raw: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    g_input: torch.Tensor | None,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    w: torch.Tensor | None,
    v_new: torch.Tensor | None,
    h: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    scale: float,
    state_v_first: bool,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    use_beta_sigmoid_in_kernel: bool,
    allow_neg_eigval: bool,
    cp_group_name: str | None,
    cp_meta: Sequence[int] | None,
    cp_pre_num_ranks_dev: torch.Tensor | None,
    cp_post_num_ranks_dev: torch.Tensor | None,
    chunk_size: int,
    use_graph: bool,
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
    if use_graph:
        raise NotImplementedError('GDN graph mode supports the forward pass only.')
    g_ref = g_input if g_input is not None else g
    dh0 = (
        torch.empty_like(initial_state, dtype=torch.float32, memory_format=torch.contiguous_format)
        if (initial_state is not None and cp_meta is None)
        else empty_dummy(q, torch.float32)
    )
    dA_log = torch.empty_like(A_log, memory_format=torch.contiguous_format) if (use_gate_in_kernel and A_log is not None) else empty_dummy(q, torch.float32)
    ddt_bias = torch.empty_like(dt_bias, memory_format=torch.contiguous_format) if (use_gate_in_kernel and dt_bias is not None) else empty_dummy(q, torch.float32)
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty_like(k, memory_format=torch.contiguous_format),
        torch.empty_like(v, memory_format=torch.contiguous_format),
        torch.empty_like(g_ref, memory_format=torch.contiguous_format),
        torch.empty_like(beta_raw, memory_format=torch.contiguous_format),
        dh0,
        dA_log,
        ddt_bias,
    )


@torch.library.custom_op("fla::chunk_gated_delta_rule_bwd", mutates_args=())
def _chunk_gated_delta_rule_bwd_op(
    q: torch.Tensor,
    q_rstd: torch.Tensor | None,
    k: torch.Tensor,
    k_rstd: torch.Tensor | None,
    v: torch.Tensor,
    g: torch.Tensor,
    beta_raw: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    g_input: torch.Tensor | None,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    w: torch.Tensor | None,
    v_new: torch.Tensor | None,
    h: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    scale: float,
    state_v_first: bool,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    use_beta_sigmoid_in_kernel: bool,
    allow_neg_eigval: bool,
    cp_group_name: str | None,
    cp_meta: Sequence[int] | None,
    cp_pre_num_ranks_dev: torch.Tensor | None,
    cp_post_num_ranks_dev: torch.Tensor | None,
    chunk_size: int,
    use_graph: bool,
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
    return _chunk_gated_delta_rule_bwd_impl(
        q, q_rstd, k, k_rstd, v, g, beta_raw, beta, A, initial_state, do, dht,
        g_input, A_log, dt_bias, w, v_new, h, cu_seqlens, cu_seqlens_cpu, chunk_indices,
        scale, state_v_first, use_qk_l2norm_in_kernel, use_gate_in_kernel,
        use_beta_sigmoid_in_kernel, allow_neg_eigval, cp_group_name, cp_meta,
        cp_pre_num_ranks_dev, cp_post_num_ranks_dev, chunk_size, use_graph,
        meta_token,
    )


_chunk_gated_delta_rule_bwd_op.register_fake(_chunk_gated_delta_rule_bwd_fake)


@torch.library.custom_op("fla::chunk_gated_delta_rule_cp_bwd", mutates_args=())
def _chunk_gated_delta_rule_cp_bwd_op(
    q: torch.Tensor,
    q_rstd: torch.Tensor | None,
    k: torch.Tensor,
    k_rstd: torch.Tensor | None,
    v: torch.Tensor,
    g: torch.Tensor,
    beta_raw: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    g_input: torch.Tensor | None,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    w: torch.Tensor | None,
    v_new: torch.Tensor | None,
    h: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    scale: float,
    state_v_first: bool,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    use_beta_sigmoid_in_kernel: bool,
    allow_neg_eigval: bool,
    cp_group_name: str | None,
    cp_meta: Sequence[int] | None,
    cp_pre_num_ranks_dev: torch.Tensor | None,
    cp_post_num_ranks_dev: torch.Tensor | None,
    chunk_size: int,
    use_graph: bool,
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
    return _chunk_gated_delta_rule_bwd_impl(
        q, q_rstd, k, k_rstd, v, g, beta_raw, beta, A, initial_state, do, dht,
        g_input, A_log, dt_bias, w, v_new, h, cu_seqlens, cu_seqlens_cpu, chunk_indices,
        scale, state_v_first, use_qk_l2norm_in_kernel, use_gate_in_kernel,
        use_beta_sigmoid_in_kernel, allow_neg_eigval, cp_group_name, cp_meta,
        cp_pre_num_ranks_dev, cp_post_num_ranks_dev, chunk_size, use_graph,
        meta_token,
    )


_chunk_gated_delta_rule_cp_bwd_op.register_fake(_chunk_gated_delta_rule_bwd_fake)
register_effectful_op(torch.ops.fla.chunk_gated_delta_rule_cp_bwd.default)


def _chunk_gated_delta_rule_setup_context(ctx, inputs, output):
    (
        q,
        k,
        v,
        g_raw,
        beta_raw,
        scale,
        initial_state,
        output_final_state,
        state_v_first,
        cu_seqlens,
        cu_seqlens_cpu,
        chunk_indices,
        use_qk_l2norm_in_kernel,
        use_gate_in_kernel,
        A_log,
        dt_bias,
        use_beta_sigmoid_in_kernel,
        allow_neg_eigval,
        cp_group_name,
        cp_meta,
        cp_pre_num_ranks_dev,
        cp_post_num_ranks_dev,
        chunk_size,
        return_intermediate_states,
        disable_recompute,
        use_graph,
        save_for_bwd,
        meta_token,
    ) = inputs
    (
        o,
        final_state,
        h,
        g_cumsum,
        A,
        q_norm,
        q_rstd,
        k_norm,
        k_rstd,
        beta_post,
        cp_h0,
        w,
        v_new,
    ) = output
    non_diff = [
        h,
        g_cumsum,
        A,
        q_norm,
        q_rstd,
        k_norm,
        k_rstd,
        beta_post,
        cp_h0,
        w,
        v_new,
    ]
    if not output_final_state:
        non_diff.append(final_state)
    ctx.mark_non_differentiable(*non_diff)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(
        q_norm if use_qk_l2norm_in_kernel else q,
        q_rstd if use_qk_l2norm_in_kernel else None,
        k_norm if use_qk_l2norm_in_kernel else k,
        k_rstd if use_qk_l2norm_in_kernel else None,
        v,
        g_cumsum,
        beta_raw,
        beta_post if use_beta_sigmoid_in_kernel else beta_raw,
        A,
        cp_h0 if cp_h0_batch_size(cp_group_name, cp_meta) > 0 else initial_state,
        g_raw if use_gate_in_kernel else None,
        A_log,
        dt_bias,
        w if disable_recompute else None,
        v_new if disable_recompute else None,
        h if disable_recompute else None,
        cu_seqlens,
        cu_seqlens_cpu,
        chunk_indices,
        cp_pre_num_ranks_dev,
        cp_post_num_ranks_dev,
        meta_token,
    )
    ctx.scale = scale
    ctx.state_v_first = state_v_first
    ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
    ctx.use_gate_in_kernel = use_gate_in_kernel
    ctx.use_beta_sigmoid_in_kernel = use_beta_sigmoid_in_kernel
    ctx.allow_neg_eigval = allow_neg_eigval
    ctx.cp_group_name = cp_group_name
    ctx.cp_meta = cp_meta
    ctx.chunk_size = chunk_size
    ctx.use_graph = use_graph
    ctx.has_initial_state = initial_state is not None
    ctx.has_A_log = use_gate_in_kernel and A_log is not None
    ctx.has_dt_bias = use_gate_in_kernel and dt_bias is not None
    ctx.g_raw_dtype = g_raw.dtype


def _chunk_gated_delta_rule_backward(ctx, do, dht, *_unused):
    (
        q,
        q_rstd,
        k,
        k_rstd,
        v,
        g,
        beta_raw,
        beta,
        A,
        initial_state,
        g_input,
        A_log,
        dt_bias,
        w,
        v_new,
        h,
        cu_seqlens,
        cu_seqlens_cpu,
        chunk_indices,
        cp_pre_num_ranks_dev,
        cp_post_num_ranks_dev,
        meta_token,
    ) = ctx.saved_tensors
    if do is None:
        do = torch.zeros_like(v, dtype=q.dtype)
    bwd_op = _chunk_gated_delta_rule_cp_bwd_op if ctx.cp_meta is not None else _chunk_gated_delta_rule_bwd_op
    dq, dk, dv, dg, db, dh0, dA_log, ddt_bias = bwd_op(
        q,
        q_rstd,
        k,
        k_rstd,
        v,
        g,
        beta_raw,
        beta,
        A,
        initial_state,
        do,
        dht,
        g_input,
        A_log,
        dt_bias,
        w,
        v_new,
        h,
        cu_seqlens,
        cu_seqlens_cpu,
        chunk_indices,
        ctx.scale,
        ctx.state_v_first,
        ctx.use_qk_l2norm_in_kernel,
        ctx.use_gate_in_kernel,
        ctx.use_beta_sigmoid_in_kernel,
        ctx.allow_neg_eigval,
        ctx.cp_group_name,
        ctx.cp_meta,
        cp_pre_num_ranks_dev,
        cp_post_num_ranks_dev,
        ctx.chunk_size,
        ctx.use_graph,
        meta_token,
    )
    return (
        dq,
        dk,
        dv,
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
        None,
        dA_log if ctx.has_A_log else None,
        ddt_bias if ctx.has_dt_bias else None,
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


_chunk_gated_delta_rule_fwd_op.register_autograd(
    _chunk_gated_delta_rule_backward,
    setup_context=_chunk_gated_delta_rule_setup_context,
)
_chunk_gated_delta_rule_cp_fwd_op.register_autograd(
    _chunk_gated_delta_rule_backward,
    setup_context=_chunk_gated_delta_rule_setup_context,
)


@dispatch
def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    cp_context: FLACPContext | None = None,
    return_intermediate_states: bool = False,
    disable_recompute: bool = False,
    use_graph: bool = False,
    max_num_seqs: int | None = None,
    **kwargs,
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
        g (torch.Tensor):
            (forget) gating tensor of shape `[B, T, HV]`.
            When `use_gate_in_kernel=False` (default), `g` should be in log space (pre-computed decay);
            a gate of `-inf` resets the state, see `GATE_LOG_MIN` for its fp32 precision.
            When `use_gate_in_kernel=True`, `g` is the raw input before gate activation;
            the kernel fuses `-exp(A_log) * softplus(g + dt_bias)` + chunk cumsum internally.
        beta (torch.Tensor):
            betas of shape `[B, T, HV]`.
        scale (float, Optional):
            Scale factor for the RetNet attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (torch.Tensor, Optional):
            Initial state of shape `[N, HV, K, V]` for `N` input sequences.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        output_final_state (bool, Optional):
            Whether to output the final state of shape `[N, HV, K, V]`. Default: `False`.
        use_qk_l2norm_in_kernel (bool, Optional):
            Whether to apply L2norm to the q/k tensor internally. Default: `False`.
        use_gate_in_kernel (bool, Optional):
            Whether to compute the log-space GDN decay internally.
            When `True`, the passed `g` is the raw input, and `A_log` must be provided.
            The kernel fuses gate activation + chunk cumsum in a single pass.
            Default: `False`.
        A_log (torch.Tensor, Optional):
            Decay parameter of shape `[HV]`. Required when `use_gate_in_kernel=True`.
        dt_bias (torch.Tensor, Optional):
            Bias added to `g` before activation, of shape `[HV]`.
            Only used when `use_gate_in_kernel=True`.
        use_beta_sigmoid_in_kernel (bool, Optional):
            Whether to apply `torch.sigmoid(beta)` before launching the chunk kernel.
            - If `True`, the passed `beta` acts as the raw beta logits.
            - If `False`, `beta` is expected to already be in post-sigmoid space.
            Default: `False`.
        allow_neg_eigval (bool, Optional):
            Whether to allow negative eigenvalues by scaling `beta` to `[0, 2)`.
            Only takes effect together with `use_beta_sigmoid_in_kernel=True`, in which case
            the kernel computes `2 * sigmoid(beta)` instead of `sigmoid(beta)`. Default: `False`.
        state_v_first (bool, Optional):
            Store the recurrent state in V-first ``[V, K]`` layout instead of the default ``[K, V]``. Default: ``False``.
        cu_seqlens (torch.LongTensor, Optional):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API.
        chunk_indices (torch.LongTensor, Optional):
            Pre-computed chunk indices for variable-length inputs.
            If provided, they are used directly instead of being computed from `cu_seqlens`. Default: `None`.
        cp_context (FLACPContext, Optional):
            Context parallel context for distributed training across multiple devices.
            When provided, `initial_state` and `output_final_state` are not supported,
            and `cu_seqlens` will be overridden by the context. Default: `None`.
        return_intermediate_states (bool, Optional):
            Return the recurrent state entering each chunk as a third output.
            Requires `torch.no_grad()` or `torch.inference_mode()`, and `disable_recompute=False`;
            backward is unsupported. Default: `False`.
        disable_recompute (bool, Optional):
            Whether to disable gradient recomputation in the kernel. When `True`,
            the kernel will save all intermediate activations for backward pass,
            which is beneficial for training small models at the cost of increased memory usage.
            Only the Triton path recomputes; fused backends such as FlashQLA ignore it. Default: `False`.
        use_graph (bool, Optional):
            Whether to build a fixed-shape varlen chunk list on-device for graph capture.
            Pad `cu_seqlens` with zero-length tail sequences to `max_num_seqs + 1` entries, shape `initial_state`
            as `[max_num_seqs, ...]`, and warm up eagerly before capture; output rows past `cu_seqlens[-1]` are undefined.
            Supports the Triton forward path only, without Ascend, `cp_context`, or `chunk_indices`. Default: `False`.
        max_num_seqs (int, Optional):
            Static upper bound of the sequence count used together with `use_graph`.
            Uses `cu_seqlens.shape[0] - 1` when omitted. Default: `None`.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, HV, V]`.
        final_state (torch.Tensor):
            Final state of shape `[N, HV, K, V]` if `output_final_state=True` else `None`.
        h (torch.Tensor):
            Returned only when `return_intermediate_states=True`, with shape `[B, NT, HV, K, V]`
            (or `[B, NT, HV, V, K]` if `state_v_first=True`) and dtype `k.dtype`.
            Each entry is the state before its chunk. Sequences start from their initial state or zero,
            or from the incoming cross-rank state with context parallelism.
            `NT = ceil(T / chunk_size)`, where `chunk_size` defaults to 64.
            For variable-length inputs, `B=1` and `NT` is the sum of per-sequence chunk counts,
            with entries ordered by sequence and then chunk. The final state is returned separately.
            With `use_graph=True`, `NT` is the static chunk capacity;
            only entries corresponding to actual chunks contain valid states.
            Under `torch.compile(fullgraph=True)` with `cu_seqlens` and `return_intermediate_states=True`,
            `NT` is data-dependent when `chunk_indices` is omitted and `use_graph=False`, so either pass
            precomputed `chunk_indices` (or `use_graph=True`) or enable
            `torch._dynamo.config.capture_dynamic_output_shape_ops = True`.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from einops import rearrange
        >>> from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        # inputs with equal lengths
        >>> B, T, H, HV, K, V = 4, 2048, 4, 8, 512, 512
        >>> q = torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda')
        >>> k = F.normalize(torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda'), p=2, dim=-1)
        >>> v = torch.randn(B, T, HV, V, dtype=torch.bfloat16, device='cuda')
        >>> beta = torch.rand(B, T, HV, dtype=torch.bfloat16, device='cuda').sigmoid()
        >>> g = F.logsigmoid(torch.rand(B, T, HV, dtype=torch.bfloat16, device='cuda'))
        >>> h0 = torch.randn(B, HV, K, V, dtype=torch.bfloat16, device='cuda')
        >>> o, ht = chunk_gated_delta_rule(
            q, k, v, g, beta,
            initial_state=h0,
            output_final_state=True
        )
        # for variable-length inputs, the batch size `B` is expected to be 1 and `cu_seqlens` is required
        >>> q, k, v, beta, g = map(lambda x: rearrange(x, 'b t ... -> 1 (b t) ...'), (q, k, v, beta, g))
        # for a batch with 4 sequences, `cu_seqlens` with 5 start/end positions are expected
        >>> cu_seqlens = q.new_tensor([0, 2048, 4096, 6144, 8192], dtype=torch.long)
        >>> o, ht = chunk_gated_delta_rule(
            q, k, v, g, beta,
            initial_state=h0,
            output_final_state=True,
            cu_seqlens=cu_seqlens
        )
    """
    if return_intermediate_states:
        assert not torch.is_grad_enabled(), 'return_intermediate_states requires gradients to be disabled'
        assert disable_recompute is False, 'return_intermediate_states must be used with disable_recompute=False'
    if 'transpose_state_layout' in kwargs:
        if state_v_first:
            raise ValueError('Cannot pass both `state_v_first` and the deprecated `transpose_state_layout`.')
        warnings.warn(
            '`transpose_state_layout` is deprecated and renamed to `state_v_first`.',
            DeprecationWarning,
            stacklevel=2,
        )
        state_v_first = kwargs.pop('transpose_state_layout')

    if beta.shape != v.shape[:3]:
        raise ValueError(f"beta must have shape [B, T, HV]={list(v.shape[:3])}, got {list(beta.shape)}.")

    # Validate head dimensions
    if q.shape[2] != k.shape[2]:
        raise ValueError(
            f"q and k must have the same number of heads, "
            f"but got q.shape[2]={q.shape[2]} and k.shape[2]={k.shape[2]}"
        )
    H, HV = q.shape[2], v.shape[2]
    if HV % H != 0:
        raise ValueError(
            f"For GVA, num_v_heads (HV={HV}) must be evenly divisible by "
            f"num_heads (H={H}), but got HV % H = {HV % H}"
        )

    if 'head_first' in kwargs:
        raise DeprecationWarning(
            'head_first has been removed. Inputs must be in `[B, T, H, ...]` format.',
        )

    chunk_size = kwargs.pop('chunk_size', 64)
    if chunk_size not in (16, 32, 64):
        raise ValueError(f"`chunk_size` must be 16, 32, or 64 for Gated Delta Rule, got {chunk_size}.")

    if use_graph and (IS_NPU or cp_context is not None or chunk_indices is not None):
        raise NotImplementedError(
            'GDN graph mode is not supported on Ascend, with context parallelism, or with precomputed chunk_indices.',
        )

    if cp_context is not None:
        assert initial_state is None, 'Initial state is not supported for CP'
        assert output_final_state is False, 'Output final state is not supported for CP'
        assert cp_context.cu_seqlens is not None, 'cu_seqlens is required for CP'
        cu_seqlens = cp_context.cu_seqlens
        if cp_context.cu_seqlens_cpu is not None:
            cu_seqlens_cpu = cp_context.cu_seqlens_cpu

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
        if use_graph and max_num_seqs is not None and len(cu_seqlens) - 1 != max_num_seqs:
            raise ValueError(
                f"cu_seqlens must be padded with zero-length tail sequences to max_num_seqs + 1 entries, "
                f"got {len(cu_seqlens) - 1} sequences with max_num_seqs={max_num_seqs}.",
            )
    use_gate_in_kernel = kwargs.get('use_gate_in_kernel', False)
    A_log = kwargs.get('A_log')
    dt_bias = kwargs.get('dt_bias')
    if use_gate_in_kernel:
        assert A_log is not None, 'A_log must be provided when use_gate_in_kernel=True.'
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError('`allow_neg_eigval=True` requires `use_beta_sigmoid_in_kernel=True`.')

    if scale is None:
        scale = k.shape[-1] ** -0.5
    if not torch.compiler.is_compiling():
        return ChunkGatedDeltaRuleFunction.apply(
            q,
            k,
            v,
            g,
            beta,
            scale,
            initial_state,
            output_final_state,
            state_v_first,
            cu_seqlens,
            cu_seqlens_cpu,
            chunk_indices,
            use_qk_l2norm_in_kernel,
            use_gate_in_kernel,
            A_log,
            dt_bias,
            use_beta_sigmoid_in_kernel,
            allow_neg_eigval,
            cp_context,
            chunk_size,
            return_intermediate_states,
            disable_recompute,
            use_graph,
        )
    cp_group_name, cp_meta, cp_pre_num_ranks_dev, cp_post_num_ranks_dev = pack_cp_context(cp_context)
    fwd_op = _chunk_gated_delta_rule_cp_fwd_op if cp_meta is not None else _chunk_gated_delta_rule_fwd_op
    o, final_state, h, *_ = call_contiguous_op(
        fwd_op,
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        output_final_state,
        state_v_first,
        cu_seqlens,
        cu_seqlens_cpu,
        chunk_indices,
        use_qk_l2norm_in_kernel,
        use_gate_in_kernel,
        A_log,
        dt_bias,
        use_beta_sigmoid_in_kernel,
        allow_neg_eigval,
        cp_group_name,
        cp_meta,
        cp_pre_num_ranks_dev,
        cp_post_num_ranks_dev,
        chunk_size,
        return_intermediate_states,
        disable_recompute,
        use_graph,
        needs_backward(q, k, v, g, beta, initial_state, A_log, dt_bias),
        None if use_graph else varlen_meta_token(cu_seqlens, cu_seqlens_cpu),
    )
    final_state_out = final_state if output_final_state else None
    if return_intermediate_states:
        return o, final_state_out, h
    return o, final_state_out


chunk_gdn = chunk_gated_delta_rule
