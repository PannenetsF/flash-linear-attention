# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from collections.abc import Sequence

import torch

from fla.modules.norm.l2norm import l2norm_bwd, l2norm_fwd
from fla.ops.cp import FLACPContext
from fla.ops.gated_delta_product.chunk_bwd import chunk_gated_delta_product_bwd
from fla.ops.gated_delta_product.chunk_fwd import chunk_gated_delta_product_fwd
from fla.ops.utils.index import prepare_chunk_indices
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard, tensor_cache
from fla.utils.custom_op import (
    call_contiguous_op,
    cp_h0_batch_size,
    custom_op_ctx,
    empty_dummy,
    make_contiguous,
    needs_backward,
    pack_cp_context,
    register_effectful_op,
    unpack_cp_context,
    varlen_meta_token,
)


@tensor_cache
def _prepare_dp_chunk_indices(
    cu_seqlens: torch.LongTensor,
    num_householder: int,
    chunk_size: int = 64,
    cu_seqlens_cpu: torch.LongTensor | None = None,
) -> torch.LongTensor:
    cu_seqlens_cpu_dp = cu_seqlens_cpu * num_householder if cu_seqlens_cpu is not None else None
    return prepare_chunk_indices(
        cu_seqlens=cu_seqlens * num_householder,
        chunk_size=chunk_size,
        cu_seqlens_cpu=cu_seqlens_cpu_dp,
    )


class ChunkGatedDeltaProductFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor | None,
        beta: torch.Tensor,
        scale: float,
        num_householder: int,
        initial_state: torch.Tensor | None,
        output_final_state: bool,
        use_qk_l2norm_in_kernel: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None,
        cp_context: FLACPContext | None = None,
        chunk_indices: torch.LongTensor | None = None,
        chunk_indices_dp: torch.LongTensor | None = None,
    ):
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)
        else:
            q_rstd, k_rstd = None, None

        if cu_seqlens is not None:
            if chunk_indices is None:
                chunk_indices = prepare_chunk_indices(
                    cu_seqlens=cu_seqlens,
                    chunk_size=64,
                    cu_seqlens_cpu=cu_seqlens_cpu,
                )
            if chunk_indices_dp is None:
                chunk_indices_dp = _prepare_dp_chunk_indices(
                    cu_seqlens=cu_seqlens,
                    num_householder=num_householder,
                    chunk_size=64,
                    cu_seqlens_cpu=cu_seqlens_cpu,
                )

        g, g_interleaved, o, A, final_state, initial_state = chunk_gated_delta_product_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            cu_seqlens=cu_seqlens,
            initial_state=initial_state,
            output_final_state=output_final_state,
            num_householder=num_householder,
            chunk_indices=chunk_indices,
            chunk_indices_dp=chunk_indices_dp,
            cp_context=cp_context,
        )
        ctx.save_for_backward(
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g_interleaved,
            beta,
            A,
            initial_state,
            cu_seqlens,
            chunk_indices_dp,
        )
        ctx.scale = scale
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.num_householder = num_householder
        ctx.cp_context = cp_context
        return o.to(q.dtype), final_state

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(
        ctx,
        do: torch.Tensor,
        dht: torch.Tensor | None,
    ):
        (
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g,
            beta,
            A,
            initial_state,
            cu_seqlens,
            chunk_indices_dp,
        ) = ctx.saved_tensors
        dq, dk, dv, db, dg, dh0 = chunk_gated_delta_product_bwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A=A,
            scale=ctx.scale,
            num_householder=ctx.num_householder,
            initial_state=initial_state,
            do=do,
            dht=dht,
            cu_seqlens=cu_seqlens,
            chunk_indices_dp=chunk_indices_dp,
            cp_context=ctx.cp_context,
        )
        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)
        return dq.to(q), dk.to(k), dv.to(v), dg, db.to(beta), None, None, dh0, None, None, None, None, None, None, None


def _chunk_gated_delta_product_fwd_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    scale: float,
    num_householder: int,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    chunk_indices_dp: torch.Tensor | None,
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
]:
    with custom_op_ctx(q, meta_token=meta_token, cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu, save_for_bwd=save_for_bwd):
        if cu_seqlens is not None:
            if chunk_indices is None:
                chunk_indices = prepare_chunk_indices(
                    cu_seqlens=cu_seqlens,
                    chunk_size=64,
                    cu_seqlens_cpu=cu_seqlens_cpu,
                )
            if chunk_indices_dp is None:
                chunk_indices_dp = _prepare_dp_chunk_indices(
                    cu_seqlens=cu_seqlens,
                    num_householder=num_householder,
                    chunk_size=64,
                    cu_seqlens_cpu=cu_seqlens_cpu,
                )
        q, k, v, g, beta, initial_state, cu_seqlens, chunk_indices, chunk_indices_dp = map(
            make_contiguous,
            (q, k, v, g, beta, initial_state, cu_seqlens, chunk_indices, chunk_indices_dp),
        )
        cp_context = unpack_cp_context(
            cp_group_name, cp_meta, cu_seqlens, cu_seqlens_cpu, cp_pre_num_ranks_dev, cp_post_num_ranks_dev,
        )
        if use_qk_l2norm_in_kernel:
            q_norm, q_rstd = l2norm_fwd(q)
            k_norm, k_rstd = l2norm_fwd(k)
        else:
            q_norm, k_norm = q, k
            q_rstd, k_rstd = None, None

        _g, g_interleaved, o, A, final_state, cp_h0 = chunk_gated_delta_product_fwd(
            q=q_norm,
            k=k_norm,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            cu_seqlens=cu_seqlens,
            initial_state=initial_state,
            output_final_state=output_final_state,
            num_householder=num_householder,
            chunk_indices=chunk_indices,
            chunk_indices_dp=chunk_indices_dp,
            cp_context=cp_context,
        )
        o = o.to(q.dtype)
        final_state_out = final_state if final_state is not None else empty_dummy(q, torch.float32)
        if save_for_bwd:
            g_int_out = g_interleaved if g_interleaved is not None else empty_dummy(q, torch.float32)
            A_out = A
            q_norm_out = q_norm if use_qk_l2norm_in_kernel else empty_dummy(q)
            q_rstd_out = q_rstd if q_rstd is not None else empty_dummy(q, torch.float32)
            k_norm_out = k_norm if use_qk_l2norm_in_kernel else empty_dummy(k)
            k_rstd_out = k_rstd if k_rstd is not None else empty_dummy(k, torch.float32)
            cp_h0_out = cp_h0 if (cp_h0_batch_size(cp_group_name, cp_meta) > 0 and cp_h0 is not None) else empty_dummy(q, torch.float32)
        else:
            g_int_out = empty_dummy(q, torch.float32)
            A_out = empty_dummy(k)
            q_norm_out = empty_dummy(q)
            q_rstd_out = empty_dummy(q, torch.float32)
            k_norm_out = empty_dummy(k)
            k_rstd_out = empty_dummy(k, torch.float32)
            cp_h0_out = empty_dummy(q, torch.float32)
        return o, final_state_out, g_int_out, A_out, q_norm_out, q_rstd_out, k_norm_out, k_rstd_out, cp_h0_out


def _chunk_gated_delta_product_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    scale: float,
    num_householder: int,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    chunk_indices_dp: torch.Tensor | None,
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
]:
    B, T, H, K = q.shape
    T_dp = k.shape[1]
    V = v.shape[-1]
    N = B if cu_seqlens is None else cu_seqlens.shape[0] - 1
    o = q.new_empty(B, T, H, V)
    final_state = (
        q.new_empty(N, H, K, V, dtype=torch.float32)
        if output_final_state
        else empty_dummy(q, torch.float32)
    )
    if save_for_bwd:
        g_int = (
            q.new_empty(B, T_dp, H, dtype=torch.float32)
            if g is not None
            else empty_dummy(q, torch.float32)
        )
        A = k.new_empty(B, T_dp, H, 64)
        q_norm = torch.empty_like(q, memory_format=torch.contiguous_format) if use_qk_l2norm_in_kernel else empty_dummy(q)
        q_rstd = q.new_empty(q.shape[:-1], dtype=torch.float32) if use_qk_l2norm_in_kernel else empty_dummy(q, torch.float32)
        k_norm = torch.empty_like(k, memory_format=torch.contiguous_format) if use_qk_l2norm_in_kernel else empty_dummy(k)
        k_rstd = k.new_empty(k.shape[:-1], dtype=torch.float32) if use_qk_l2norm_in_kernel else empty_dummy(k, torch.float32)
        cp_n = cp_h0_batch_size(cp_group_name, cp_meta)
        if cp_n > 0:
            cp_h0 = q.new_empty(cp_n, H, K, V, dtype=torch.float32)
        else:
            cp_h0 = empty_dummy(q, torch.float32)
    else:
        g_int = empty_dummy(q, torch.float32)
        A = empty_dummy(k)
        q_norm = empty_dummy(q)
        q_rstd = empty_dummy(q, torch.float32)
        k_norm = empty_dummy(k)
        k_rstd = empty_dummy(k, torch.float32)
        cp_h0 = empty_dummy(q, torch.float32)
    return o, final_state, g_int, A, q_norm, q_rstd, k_norm, k_rstd, cp_h0


@torch.library.custom_op("fla::chunk_gated_delta_product_fwd", mutates_args=())
def _chunk_gated_delta_product_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    scale: float,
    num_householder: int,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    chunk_indices_dp: torch.Tensor | None,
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
]:
    return _chunk_gated_delta_product_fwd_impl(
        q, k, v, g, beta, scale, num_householder, initial_state, output_final_state,
        use_qk_l2norm_in_kernel, cu_seqlens, cu_seqlens_cpu, chunk_indices, chunk_indices_dp,
        cp_group_name, cp_meta, cp_pre_num_ranks_dev, cp_post_num_ranks_dev, save_for_bwd, meta_token,
    )


_chunk_gated_delta_product_fwd_op.register_fake(_chunk_gated_delta_product_fwd_fake)


@torch.library.custom_op("fla::chunk_gated_delta_product_cp_fwd", mutates_args=())
def _chunk_gated_delta_product_cp_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    scale: float,
    num_householder: int,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    chunk_indices_dp: torch.Tensor | None,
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
]:
    return _chunk_gated_delta_product_fwd_impl(
        q, k, v, g, beta, scale, num_householder, initial_state, output_final_state,
        use_qk_l2norm_in_kernel, cu_seqlens, cu_seqlens_cpu, chunk_indices, chunk_indices_dp,
        cp_group_name, cp_meta, cp_pre_num_ranks_dev, cp_post_num_ranks_dev, save_for_bwd, meta_token,
    )


_chunk_gated_delta_product_cp_fwd_op.register_fake(_chunk_gated_delta_product_fwd_fake)
register_effectful_op(torch.ops.fla.chunk_gated_delta_product_cp_fwd.default)


def _chunk_gated_delta_product_bwd_impl(
    q: torch.Tensor,
    q_rstd: torch.Tensor | None,
    k: torch.Tensor,
    k_rstd: torch.Tensor | None,
    v: torch.Tensor,
    g_interleaved: torch.Tensor | None,
    beta: torch.Tensor,
    A: torch.Tensor,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices_dp: torch.Tensor | None,
    scale: float,
    num_householder: int,
    use_qk_l2norm_in_kernel: bool,
    cp_group_name: str | None,
    cp_meta: Sequence[int] | None,
    cp_pre_num_ranks_dev: torch.Tensor | None,
    cp_post_num_ranks_dev: torch.Tensor | None,
    meta_token: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    with custom_op_ctx(q, cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu, for_backward=True, meta_token=meta_token):
        if cu_seqlens is not None and chunk_indices_dp is None:
            chunk_indices_dp = _prepare_dp_chunk_indices(
                cu_seqlens=cu_seqlens,
                num_householder=num_householder,
                chunk_size=64,
                cu_seqlens_cpu=cu_seqlens_cpu,
            )
        q, q_rstd, k, k_rstd, v, g_interleaved, beta, A, initial_state, do, dht, cu_seqlens, chunk_indices_dp = map(
            make_contiguous,
            (q, q_rstd, k, k_rstd, v, g_interleaved, beta, A, initial_state, do, dht, cu_seqlens, chunk_indices_dp),
        )
        cp_context = unpack_cp_context(
            cp_group_name, cp_meta, cu_seqlens, cu_seqlens_cpu, cp_pre_num_ranks_dev, cp_post_num_ranks_dev,
        )
        dq, dk, dv, db, dg, dh0 = chunk_gated_delta_product_bwd(
            q=q,
            k=k,
            v=v,
            g=g_interleaved,
            beta=beta,
            A=A,
            scale=scale,
            num_householder=num_householder,
            initial_state=initial_state,
            do=do,
            dht=dht,
            cu_seqlens=cu_seqlens,
            chunk_indices_dp=chunk_indices_dp,
            cp_context=cp_context,
        )
        if use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)
        dg_out = dg if dg is not None else empty_dummy(q, torch.float32)
        dh0_out = dh0 if dh0 is not None else empty_dummy(q, torch.float32)
        return dq.to(q), dk.to(k), dv.to(v), dg_out, db.to(beta), dh0_out


def _chunk_gated_delta_product_bwd_fake(
    q: torch.Tensor,
    q_rstd: torch.Tensor | None,
    k: torch.Tensor,
    k_rstd: torch.Tensor | None,
    v: torch.Tensor,
    g_interleaved: torch.Tensor | None,
    beta: torch.Tensor,
    A: torch.Tensor,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices_dp: torch.Tensor | None,
    scale: float,
    num_householder: int,
    use_qk_l2norm_in_kernel: bool,
    cp_group_name: str | None,
    cp_meta: Sequence[int] | None,
    cp_pre_num_ranks_dev: torch.Tensor | None,
    cp_post_num_ranks_dev: torch.Tensor | None,
    meta_token: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, _ = q.shape
    dg = (
        q.new_empty(B, T, H, dtype=torch.float32)
        if g_interleaved is not None
        else empty_dummy(q, torch.float32)
    )
    dh0 = (
        torch.empty_like(initial_state, dtype=torch.float32, memory_format=torch.contiguous_format)
        if (initial_state is not None and cp_meta is None)
        else empty_dummy(q, torch.float32)
    )
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty_like(k, memory_format=torch.contiguous_format),
        torch.empty_like(v, memory_format=torch.contiguous_format),
        dg,
        torch.empty_like(beta, memory_format=torch.contiguous_format),
        dh0,
    )


@torch.library.custom_op("fla::chunk_gated_delta_product_bwd", mutates_args=())
def _chunk_gated_delta_product_bwd_op(
    q: torch.Tensor,
    q_rstd: torch.Tensor | None,
    k: torch.Tensor,
    k_rstd: torch.Tensor | None,
    v: torch.Tensor,
    g_interleaved: torch.Tensor | None,
    beta: torch.Tensor,
    A: torch.Tensor,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices_dp: torch.Tensor | None,
    scale: float,
    num_householder: int,
    use_qk_l2norm_in_kernel: bool,
    cp_group_name: str | None,
    cp_meta: Sequence[int] | None,
    cp_pre_num_ranks_dev: torch.Tensor | None,
    cp_post_num_ranks_dev: torch.Tensor | None,
    meta_token: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _chunk_gated_delta_product_bwd_impl(
        q, q_rstd, k, k_rstd, v, g_interleaved, beta, A, initial_state, do, dht,
        cu_seqlens, cu_seqlens_cpu, chunk_indices_dp, scale, num_householder,
        use_qk_l2norm_in_kernel, cp_group_name, cp_meta, cp_pre_num_ranks_dev, cp_post_num_ranks_dev,
        meta_token,
    )


_chunk_gated_delta_product_bwd_op.register_fake(_chunk_gated_delta_product_bwd_fake)


@torch.library.custom_op("fla::chunk_gated_delta_product_cp_bwd", mutates_args=())
def _chunk_gated_delta_product_cp_bwd_op(
    q: torch.Tensor,
    q_rstd: torch.Tensor | None,
    k: torch.Tensor,
    k_rstd: torch.Tensor | None,
    v: torch.Tensor,
    g_interleaved: torch.Tensor | None,
    beta: torch.Tensor,
    A: torch.Tensor,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices_dp: torch.Tensor | None,
    scale: float,
    num_householder: int,
    use_qk_l2norm_in_kernel: bool,
    cp_group_name: str | None,
    cp_meta: Sequence[int] | None,
    cp_pre_num_ranks_dev: torch.Tensor | None,
    cp_post_num_ranks_dev: torch.Tensor | None,
    meta_token: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _chunk_gated_delta_product_bwd_impl(
        q, q_rstd, k, k_rstd, v, g_interleaved, beta, A, initial_state, do, dht,
        cu_seqlens, cu_seqlens_cpu, chunk_indices_dp, scale, num_householder,
        use_qk_l2norm_in_kernel, cp_group_name, cp_meta, cp_pre_num_ranks_dev, cp_post_num_ranks_dev,
        meta_token,
    )


_chunk_gated_delta_product_cp_bwd_op.register_fake(_chunk_gated_delta_product_bwd_fake)
register_effectful_op(torch.ops.fla.chunk_gated_delta_product_cp_bwd.default)


def _chunk_gated_delta_product_setup_context(ctx, inputs, output):
    (
        q,
        k,
        v,
        g,
        beta,
        scale,
        num_householder,
        initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel,
        cu_seqlens,
        cu_seqlens_cpu,
        _chunk_indices,
        chunk_indices_dp,
        cp_group_name,
        cp_meta,
        cp_pre_num_ranks_dev,
        cp_post_num_ranks_dev,
        save_for_bwd,
        meta_token,
    ) = inputs
    o, final_state, g_interleaved, A, q_norm, q_rstd, k_norm, k_rstd, cp_h0 = output
    non_diff = [g_interleaved, A, q_norm, q_rstd, k_norm, k_rstd, cp_h0]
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
        g_interleaved if g is not None else None,
        beta,
        A,
        cp_h0 if cp_h0_batch_size(cp_group_name, cp_meta) > 0 else initial_state,
        cu_seqlens,
        cu_seqlens_cpu,
        chunk_indices_dp,
        cp_pre_num_ranks_dev,
        cp_post_num_ranks_dev,
        meta_token,
    )
    ctx.scale = scale
    ctx.num_householder = num_householder
    ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
    ctx.cp_group_name = cp_group_name
    ctx.cp_meta = cp_meta
    ctx.has_g = g is not None
    ctx.has_initial_state = initial_state is not None


def _chunk_gated_delta_product_backward(ctx, do, dht, *_unused):
    (
        q,
        q_rstd,
        k,
        k_rstd,
        v,
        g_interleaved,
        beta,
        A,
        initial_state,
        cu_seqlens,
        cu_seqlens_cpu,
        chunk_indices_dp,
        cp_pre_num_ranks_dev,
        cp_post_num_ranks_dev,
        meta_token,
    ) = ctx.saved_tensors
    if do is None:
        do = q.new_zeros(*q.shape[:-1], v.shape[-1])
    bwd_op = _chunk_gated_delta_product_cp_bwd_op if ctx.cp_meta is not None else _chunk_gated_delta_product_bwd_op
    dq, dk, dv, dg, db, dh0 = bwd_op(
        q,
        q_rstd,
        k,
        k_rstd,
        v,
        g_interleaved,
        beta,
        A,
        initial_state,
        do,
        dht,
        cu_seqlens,
        cu_seqlens_cpu,
        chunk_indices_dp,
        ctx.scale,
        ctx.num_householder,
        ctx.use_qk_l2norm_in_kernel,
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
        dg if ctx.has_g else None,
        db,
        None,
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
    )


_chunk_gated_delta_product_fwd_op.register_autograd(
    _chunk_gated_delta_product_backward,
    setup_context=_chunk_gated_delta_product_setup_context,
)
_chunk_gated_delta_product_cp_fwd_op.register_autograd(
    _chunk_gated_delta_product_backward,
    setup_context=_chunk_gated_delta_product_setup_context,
)


def chunk_gated_delta_product(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None,
    beta: torch.Tensor,
    num_householder: int,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    cp_context: FLACPContext | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_indices_dp: torch.LongTensor | None = None,
):
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]`.
        k (torch.Tensor):
            keys of shape `[B, T * num_householder, H, K]`.
        v (torch.Tensor):
            values of shape `[B, T * num_householder, H, V]`.
        g (torch.Tensor, Optional):
            (forget) gating tensor (in log space!) of shape `[B, T, H]`.
        beta (torch.Tensor):
            betas of shape `[B, T * num_householder, H]`.
        num_householder (int):
            Number of Householder transformations to apply per token.
        scale (float, Optional):
            Scale factor for the attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (torch.Tensor, Optional):
            Initial state of shape `[N, H, K, V]` for `N` input sequences.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        output_final_state (bool, Optional):
            Whether to output the final state of shape `[N, H, K, V]`. Default: `False`.
        use_qk_l2norm_in_kernel (bool, Optional):
            Whether to apply qk L2 normalization within the kernel. Default: `False`.
        cu_seqlens (torch.LongTensor, Optional):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API. Default: `None`.
        cu_seqlens_cpu (torch.LongTensor, Optional):
            CPU mirror of `cu_seqlens` of shape `[N+1]`. Default: `None`.
        cp_context (FLACPContext, Optional):
            Context parallel context for distributed training across multiple devices.
            When provided, `g` is required, `initial_state` and `output_final_state`
            are not supported, and `cu_seqlens` will be overridden by the context.
            Default: `None`.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, H, V]`.
        final_state (torch.Tensor):
            Final state of shape `[N, H, K, V]` if `output_final_state=True` else `None`.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from einops import rearrange
        >>> from fla.ops.gated_delta_product import chunk_gated_delta_product
        # inputs with equal lengths (num_householder=2)
        >>> B, T, H, K, V, n = 4, 2048, 4, 128, 128, 2
        >>> q = torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda')
        >>> k = F.normalize(torch.randn(B, T * n, H, K, dtype=torch.bfloat16, device='cuda'), p=2, dim=-1)
        >>> v = torch.randn(B, T * n, H, V, dtype=torch.bfloat16, device='cuda')
        >>> beta = torch.rand(B, T * n, H, dtype=torch.bfloat16, device='cuda').sigmoid()
        >>> g = F.logsigmoid(torch.rand(B, T, H, dtype=torch.bfloat16, device='cuda'))
        >>> h0 = torch.randn(B, H, K, V, dtype=torch.bfloat16, device='cuda')
        >>> o, ht = chunk_gated_delta_product(
        ...     q=q,
        ...     k=k,
        ...     v=v,
        ...     g=g,
        ...     beta=beta,
        ...     num_householder=n,
        ...     initial_state=h0,
        ...     output_final_state=True,
        ... )
    """
    assert q.dtype != torch.float32, 'ChunkGatedDeltaProductFunction does not support float32. Please use bfloat16.'
    B, T, H, K, V = *q.shape, v.shape[-1]
    assert k.shape == (B, T * num_householder, H, K)
    assert v.shape == (B, T * num_householder, H, V)
    assert beta.shape == (B, T * num_householder, H)
    if g is not None:
        assert g.shape == (B, T, H)

    if cp_context is not None:
        assert g is not None, 'Non-gated GDP is not supported for CP'
        assert initial_state is None, 'Initial state is not supported for CP'
        assert output_final_state is False, 'Output final state is not supported for CP'
        assert cp_context.cu_seqlens is not None, 'cu_seqlens is required for CP'
        cu_seqlens = cp_context.cu_seqlens
        if cp_context.cu_seqlens_cpu is not None:
            cu_seqlens_cpu = cp_context.cu_seqlens_cpu

    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f'The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`.'
                f'Please flatten variable-length inputs before processing.',
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f'The number of initial states is expected to be equal to the number of input sequences, '
                f'i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}.',
            )
    if scale is None:
        scale = k.shape[-1] ** -0.5
    if not torch.compiler.is_compiling():
        return ChunkGatedDeltaProductFunction.apply(
            q,
            k,
            v,
            g,
            beta,
            scale,
            num_householder,
            initial_state,
            output_final_state,
            use_qk_l2norm_in_kernel,
            cu_seqlens,
            cu_seqlens_cpu,
            cp_context,
            chunk_indices,
            chunk_indices_dp,
        )
    cp_group_name, cp_meta, cp_pre_num_ranks_dev, cp_post_num_ranks_dev = pack_cp_context(cp_context)
    fwd_op = _chunk_gated_delta_product_cp_fwd_op if cp_meta is not None else _chunk_gated_delta_product_fwd_op
    o, final_state, *_ = call_contiguous_op(
        fwd_op,
        q,
        k,
        v,
        g,
        beta,
        scale,
        num_householder,
        initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel,
        cu_seqlens,
        cu_seqlens_cpu,
        chunk_indices,
        chunk_indices_dp,
        cp_group_name,
        cp_meta,
        cp_pre_num_ranks_dev,
        cp_post_num_ranks_dev,
        needs_backward(q, k, v, g, beta, initial_state),
        varlen_meta_token(cu_seqlens, cu_seqlens_cpu),
    )
    return o, (final_state if output_final_state else None)
