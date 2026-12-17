# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch

from fla.ops.triadic_gdn.chunk_bwd import chunk_triadic_gdn_bwd
from fla.ops.triadic_gdn.chunk_fwd import chunk_triadic_gdn_fwd
from fla.ops.utils.index import prepare_chunk_indices
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard
from fla.utils.custom_op import (
    call_contiguous_op,
    custom_op_ctx,
    empty_dummy,
    make_contiguous,
    needs_backward,
    pad_varlen_h,
    unpad_varlen_h,
    varlen_meta_token,
    varlen_nt_max,
)


class ChunkTriadicGDNFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        k2: torch.Tensor,
        q2: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor | None,
        output_final_state: bool,
        cu_seqlens: torch.LongTensor | None = None,
        chunk_indices: torch.LongTensor | None = None,
        disable_recompute: bool = False,
        chunk_size: int = 64,
    ):
        if cu_seqlens is not None and chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
        g, Ai, Aqk, h, v_new, o, final_state = chunk_triadic_gdn_fwd(
            q=q,
            k=k,
            v=v,
            k2=k2,
            q2=q2,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
            save_states=disable_recompute,
        )
        ctx.save_for_backward(q, k, v, k2, q2, g, beta, Ai, Aqk, h, v_new, initial_state, cu_seqlens, chunk_indices)
        ctx.scale = scale
        ctx.chunk_size = chunk_size
        return o, final_state

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do: torch.Tensor, dht: torch.Tensor | None):
        q, k, v, k2, q2, g, beta, Ai, Aqk, h, v_new, initial_state, cu_seqlens, chunk_indices = ctx.saved_tensors
        dq, dk, dv, dk2, dq2, dg, dbeta, dh0 = chunk_triadic_gdn_bwd(
            q=q,
            k=k,
            v=v,
            k2=k2,
            q2=q2,
            g=g,
            beta=beta,
            Ai=Ai,
            Aqk=Aqk,
            scale=ctx.scale,
            initial_state=initial_state,
            do=do,
            dht=dht,
            h=h,
            u=v_new,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=ctx.chunk_size,
        )
        return (
            dq.to(q), dk.to(k), dv.to(v), dk2.to(k2), dq2.to(q2), dg.to(g), dbeta.to(beta),
            None, dh0, None, None, None, None, None,
        )


@torch.library.custom_op("fla::chunk_triadic_gdn_fwd", mutates_args=())
def _chunk_triadic_gdn_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k2: torch.Tensor,
    q2: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    disable_recompute: bool,
    chunk_size: int,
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
]:
    with custom_op_ctx(q, meta_token=meta_token, cu_seqlens=cu_seqlens, save_for_bwd=save_for_bwd):
        q, k, v, k2, q2, g, beta, initial_state, cu_seqlens, chunk_indices = map(
            make_contiguous,
            (q, k, v, k2, q2, g, beta, initial_state, cu_seqlens, chunk_indices),
        )
        chunk_indices_eff = (
            prepare_chunk_indices(cu_seqlens, chunk_size)
            if (cu_seqlens is not None and chunk_indices is None)
            else chunk_indices
        )
        save_states = disable_recompute and save_for_bwd
        h_nt = (
            varlen_nt_max(q.shape[1], chunk_size, cu_seqlens)
            if (save_states and cu_seqlens is not None and chunk_indices is None)
            else None
        )
        g_cumsum, Ai, Aqk, h, v_new, o, final_state = chunk_triadic_gdn_fwd(
            q=q,
            k=k,
            v=v,
            k2=k2,
            q2=q2,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices_eff,
            chunk_size=chunk_size,
            save_states=save_states,
            h_nt=h_nt,
        )
        final_state_out = final_state if final_state is not None else empty_dummy(k, torch.float32)
        if save_for_bwd:
            g_out = g_cumsum
            Ai_out = Ai
            Aqk_out = Aqk
            if save_states and h is not None:
                h_out = pad_varlen_h(h, h_nt) if h_nt is not None else h
            else:
                h_out = empty_dummy(k)
            v_new_out = v_new if (save_states and v_new is not None) else empty_dummy(v)
        else:
            g_out = empty_dummy(g, torch.float32)
            Ai_out = empty_dummy(k)
            Aqk_out = empty_dummy(k)
            h_out = empty_dummy(k)
            v_new_out = empty_dummy(v)
        return o, final_state_out, g_out, Ai_out, Aqk_out, h_out, v_new_out


@_chunk_triadic_gdn_fwd_op.register_fake
def _chunk_triadic_gdn_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k2: torch.Tensor,
    q2: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    disable_recompute: bool,
    chunk_size: int,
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
]:
    B, T, H, K = k.shape
    V = v.shape[-1]
    E = k2.shape[-1]
    N = B if cu_seqlens is None else cu_seqlens.shape[0] - 1
    o = torch.empty_like(v, memory_format=torch.contiguous_format)
    final_state = (
        k.new_empty(N, H, E, K, V, dtype=torch.float32)
        if output_final_state
        else empty_dummy(k, torch.float32)
    )
    if save_for_bwd:
        g_out = torch.empty_like(g, dtype=torch.float32, memory_format=torch.contiguous_format)
        Ai = k.new_empty(B, T, H, chunk_size)
        Aqk = k.new_empty(B, T, H, chunk_size)
        if disable_recompute:
            if cu_seqlens is None:
                NT = (T + chunk_size - 1) // chunk_size
            elif chunk_indices is not None:
                NT = chunk_indices.shape[0]
            else:
                NT = varlen_nt_max(T, chunk_size, cu_seqlens)
            h = k.new_empty(B, NT, H, E, K, V)
            v_new = torch.empty_like(v, memory_format=torch.contiguous_format)
        else:
            h = empty_dummy(k)
            v_new = empty_dummy(v)
    else:
        g_out = empty_dummy(g, torch.float32)
        Ai = empty_dummy(k)
        Aqk = empty_dummy(k)
        h = empty_dummy(k)
        v_new = empty_dummy(v)
    return o, final_state, g_out, Ai, Aqk, h, v_new


@torch.library.custom_op("fla::chunk_triadic_gdn_bwd", mutates_args=())
def _chunk_triadic_gdn_bwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k2: torch.Tensor,
    q2: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    Ai: torch.Tensor,
    Aqk: torch.Tensor,
    h: torch.Tensor | None,
    v_new: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    scale: float,
    chunk_size: int,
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
    with custom_op_ctx(q, cu_seqlens=cu_seqlens, for_backward=True, meta_token=meta_token):
        q, k, v, k2, q2, g, beta, Ai, Aqk, h, v_new, initial_state, do, dht, cu_seqlens, chunk_indices = map(
            make_contiguous,
            (q, k, v, k2, q2, g, beta, Ai, Aqk, h, v_new, initial_state, do, dht, cu_seqlens, chunk_indices),
        )
        if cu_seqlens is not None and chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
        h = unpad_varlen_h(h, chunk_indices)
        dq, dk, dv, dk2, dq2, dg, dbeta, dh0 = chunk_triadic_gdn_bwd(
            q=q,
            k=k,
            v=v,
            k2=k2,
            q2=q2,
            g=g,
            beta=beta,
            Ai=Ai,
            Aqk=Aqk,
            scale=scale,
            initial_state=initial_state,
            do=do,
            dht=dht,
            h=h,
            u=v_new,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
        )
        dh0_out = dh0 if dh0 is not None else empty_dummy(k, torch.float32)
        return dq.to(q), dk.to(k), dv.to(v), dk2.to(k2), dq2.to(q2), dg.to(g), dbeta.to(beta), dh0_out


@_chunk_triadic_gdn_bwd_op.register_fake
def _chunk_triadic_gdn_bwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k2: torch.Tensor,
    q2: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    Ai: torch.Tensor,
    Aqk: torch.Tensor,
    h: torch.Tensor | None,
    v_new: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    scale: float,
    chunk_size: int,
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
    dh0 = (
        torch.empty_like(initial_state, dtype=torch.float32, memory_format=torch.contiguous_format)
        if initial_state is not None
        else empty_dummy(k, torch.float32)
    )
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty_like(k, memory_format=torch.contiguous_format),
        torch.empty_like(v, memory_format=torch.contiguous_format),
        torch.empty_like(k2, memory_format=torch.contiguous_format),
        torch.empty_like(q2, memory_format=torch.contiguous_format),
        torch.empty_like(g, memory_format=torch.contiguous_format),
        torch.empty_like(beta, memory_format=torch.contiguous_format),
        dh0,
    )


def _chunk_triadic_gdn_setup_context(ctx, inputs, output):
    (
        q,
        k,
        v,
        k2,
        q2,
        g_raw,
        beta,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens,
        chunk_indices,
        disable_recompute,
        chunk_size,
        save_for_bwd,
        meta_token,
    ) = inputs
    o, final_state, g_cumsum, Ai, Aqk, h, v_new = output
    non_diff = [g_cumsum, Ai, Aqk, h, v_new]
    if not output_final_state:
        non_diff.append(final_state)
    ctx.mark_non_differentiable(*non_diff)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(
        q,
        k,
        v,
        k2,
        q2,
        g_cumsum,
        beta,
        Ai,
        Aqk,
        h if disable_recompute else None,
        v_new if disable_recompute else None,
        initial_state,
        cu_seqlens,
        chunk_indices,
        meta_token,
    )
    ctx.scale = scale
    ctx.chunk_size = chunk_size
    ctx.has_initial_state = initial_state is not None
    ctx.g_raw_dtype = g_raw.dtype


def _chunk_triadic_gdn_backward(ctx, do, dht, *_unused):
    q, k, v, k2, q2, g, beta, Ai, Aqk, h, v_new, initial_state, cu_seqlens, chunk_indices, meta_token = ctx.saved_tensors
    if do is None:
        do = torch.zeros_like(v)
    dq, dk, dv, dk2, dq2, dg, dbeta, dh0 = _chunk_triadic_gdn_bwd_op(
        q,
        k,
        v,
        k2,
        q2,
        g,
        beta,
        Ai,
        Aqk,
        h,
        v_new,
        initial_state,
        do,
        dht,
        cu_seqlens,
        chunk_indices,
        ctx.scale,
        ctx.chunk_size,
        meta_token,
    )
    return (
        dq,
        dk,
        dv,
        dk2,
        dq2,
        dg.to(ctx.g_raw_dtype),
        dbeta,
        None,
        dh0 if ctx.has_initial_state else None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


_chunk_triadic_gdn_fwd_op.register_autograd(
    _chunk_triadic_gdn_backward,
    setup_context=_chunk_triadic_gdn_setup_context,
)


def chunk_triadic_gdn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k2: torch.Tensor,
    q2: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    disable_recompute: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    r"""
    Triadic Gated DeltaNet (https://arxiv.org/abs/2609.36529) in chunkwise-parallel form, for training and prefill.

    Each head keeps `E` state slices `S_e` of shape `[K, V]`.
    With the joint key `kappa_t = k2_t ⊗ k_t` and the joint query `rho_t = q2_t ⊗ q_t`, each step computes

        S_e <- exp(g_{t,e}) * S_e
        S   <- S + beta_t * kappa_t (v_t - S^T kappa_t)^T
        o_t  = scale * S^T rho_t

    `E = 1` with `k2 = q2 = 1` is Gated DeltaNet.

    Args:
        q (torch.Tensor):
            Queries of shape `[B, T, H, K]`.
        k (torch.Tensor):
            Keys of shape `[B, T, H, K]`.
        v (torch.Tensor):
            Values of shape `[B, T, H, V]`.
        k2 (torch.Tensor):
            Second keys of shape `[B, T, H, E]`.
        q2 (torch.Tensor):
            Second queries of shape `[B, T, H, E]`.
        g (torch.Tensor):
            Per-slice decays in log space of shape `[B, T, H, E]`.
        beta (torch.Tensor):
            Write strengths of shape `[B, T, H]`.
        scale (float, Optional):
            Scale factor of the output. Default: `1 / sqrt(K)`.
        initial_state (torch.Tensor, Optional):
            Initial state of shape `[N, H, E, K, V]` for `N` input sequences. Default: `None`.
        output_final_state (bool, Optional):
            Whether to output the final state of shape `[N, H, E, K, V]`. Default: `False`.
        cu_seqlens (torch.LongTensor, Optional):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API. Default: `None`.
        chunk_indices (torch.LongTensor, Optional):
            Chunk indices precomputed from `cu_seqlens`. Default: `None`.
        disable_recompute (bool, Optional):
            Whether to save the chunk states of the forward pass instead of recomputing them in the backward pass,
            which is faster at the cost of `E * K * V` values per chunk and head. Default: `False`.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, H, V]`.
        final_state (torch.Tensor):
            Final state of shape `[N, H, E, K, V]` in float32 if `output_final_state=True` else `None`.
    """
    B, T, H, K, E = *k.shape, k2.shape[-1]
    if q.shape != k.shape:
        raise ValueError(f"q and k must have the same shape, got {list(q.shape)} and {list(k.shape)}.")
    if v.shape[:3] != (B, T, H):
        raise ValueError(f"v must have shape [B, T, H, V]=[{B}, {T}, {H}, V], got {list(v.shape)}.")
    if k2.shape != (B, T, H, E) or q2.shape != (B, T, H, E) or g.shape != (B, T, H, E):
        raise ValueError(
            f"k2, q2 and g must have shape [B, T, H, E]={[B, T, H, E]}, "
            f"got {list(k2.shape)}, {list(q2.shape)} and {list(g.shape)}.",
        )
    if beta.shape != (B, T, H):
        raise ValueError(f"beta must have shape [B, T, H]={[B, T, H]}, got {list(beta.shape)}.")
    if K > 256 or v.shape[-1] > 256:
        raise ValueError(f"chunk_triadic_gdn supports head dims up to 256, got K={K} and V={v.shape[-1]}.")
    if cu_seqlens is not None:
        if B != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {B} when using `cu_seqlens`. "
                f"Please flatten variable-length inputs before processing.",
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}.",
            )
    if scale is None:
        scale = K ** -0.5
    if not torch.compiler.is_compiling():
        return ChunkTriadicGDNFunction.apply(
            q,
            k,
            v,
            k2,
            q2,
            g,
            beta,
            scale,
            initial_state,
            output_final_state,
            cu_seqlens,
            chunk_indices,
            disable_recompute,
        )
    o, final_state, *_ = call_contiguous_op(
        _chunk_triadic_gdn_fwd_op,
        q,
        k,
        v,
        k2,
        q2,
        g,
        beta,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens,
        chunk_indices,
        disable_recompute,
        64,
        needs_backward(q, k, v, k2, q2, g, beta, initial_state),
        varlen_meta_token(cu_seqlens),
    )
    return o, (final_state if output_final_state else None)
