# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch

from fla.ops.gsa.chunk_bwd import chunk_gsa_bwd
from fla.ops.gsa.chunk_fwd import chunk_gsa_fwd
from fla.ops.gsa.gate import fused_additive_gate
from fla.ops.utils import chunk_local_cumsum, prepare_chunk_indices
from fla.ops.utils.constant import RCP_LN2
from fla.utils import input_guard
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


class ChunkGSAFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        s: torch.Tensor,
        g: torch.Tensor,
        scale: float,
        hk0: torch.Tensor | None,
        hv0: torch.Tensor | None,
        output_final_state: bool,
        state_v_first: bool,
        checkpoint_level: int,
        cu_seqlens: torch.LongTensor | None,
        cu_seqlens_cpu: torch.LongTensor | None,
        chunk_size: int | None = None,
        chunk_indices: torch.LongTensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if chunk_size is None:
            chunk_size = 64

        if cu_seqlens is not None and chunk_indices is None:
            chunk_indices = prepare_chunk_indices(
                cu_seqlens=cu_seqlens,
                chunk_size=chunk_size,
                cu_seqlens_cpu=cu_seqlens_cpu,
            )

        # pre-scale gates so both stages use exp2 with the same cumulative values.
        g_org = g
        g = chunk_local_cumsum(
            g=g,
            chunk_size=chunk_size,
            scale=RCP_LN2,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        hk, hkt, ok, p, Av, hv, hvt, ov = chunk_gsa_fwd(
            q=q,
            k=k,
            v=v,
            s=s,
            g=g,
            scale=scale,
            initial_state=(hk0, hv0),
            output_final_state=output_final_state,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
        )

        if checkpoint_level >= 1:
            g = g_org
        if checkpoint_level > 1:
            hk, hv = None, None

        ctx.save_for_backward(
            q,
            k,
            v,
            s,
            g,
            ok,
            p,
            Av,
            hk0,
            hv0,
            hk,
            hv,
            chunk_indices,
        )
        ctx.checkpoint_level = checkpoint_level
        ctx.scale = scale
        ctx.cu_seqlens = cu_seqlens
        ctx.chunk_size = chunk_size
        ctx.state_v_first = state_v_first
        return ov, hkt, hvt

    @staticmethod
    @input_guard
    def backward(ctx, dov, dhkt=None, dhvt=None):
        (
            q,
            k,
            v,
            s,
            g,
            ok,
            p,
            Av,
            hk0,
            hv0,
            hk,
            hv,
            chunk_indices,
        ) = ctx.saved_tensors
        scale = ctx.scale
        cu_seqlens = ctx.cu_seqlens
        chunk_size = ctx.chunk_size

        if ctx.checkpoint_level >= 1:
            g = chunk_local_cumsum(
                g=g,
                chunk_size=chunk_size,
                scale=RCP_LN2,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
            )
        dq, dk, dv, ds, dg, dhk0, dhv0 = chunk_gsa_bwd(
            q=q,
            k=k,
            v=v,
            s=s,
            g=g,
            ok=ok,
            p=p,
            A=Av,
            h=(hk, hv),
            initial_state=(hk0, hv0),
            scale=scale,
            do=dov,
            dht=(dhkt, dhvt),
            state_v_first=ctx.state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
        )
        return dq, dk, dv, ds, dg, None, dhk0, dhv0, None, None, None, None, None, None, None


@torch.library.custom_op("fla::chunk_gsa_fwd", mutates_args=())
def _chunk_gsa_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    s: torch.Tensor,
    g: torch.Tensor,
    scale: float,
    hk0: torch.Tensor | None,
    hv0: torch.Tensor | None,
    output_final_state: bool,
    state_v_first: bool,
    checkpoint_level: int,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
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
    torch.Tensor,
    torch.Tensor,
]:
    with custom_op_ctx(q, meta_token=meta_token, cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu, save_for_bwd=save_for_bwd):
        q, k, v, s, g, hk0, hv0, cu_seqlens, chunk_indices = map(
            make_contiguous,
            (q, k, v, s, g, hk0, hv0, cu_seqlens, chunk_indices),
        )
        chunk_indices_eff = (
            prepare_chunk_indices(cu_seqlens=cu_seqlens, chunk_size=chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
            if (cu_seqlens is not None and chunk_indices is None)
            else chunk_indices
        )
        g_cumsum = chunk_local_cumsum(
            g=g,
            chunk_size=chunk_size,
            scale=RCP_LN2,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices_eff,
        )
        h_nt = (
            varlen_nt_max(q.shape[1], chunk_size, cu_seqlens)
            if (save_for_bwd and checkpoint_level <= 1 and cu_seqlens is not None and chunk_indices is None)
            else None
        )
        hk, hkt, ok, p, Av, hv, hvt, ov = chunk_gsa_fwd(
            q=q,
            k=k,
            v=v,
            s=s,
            g=g_cumsum,
            scale=scale,
            initial_state=(hk0, hv0),
            output_final_state=output_final_state,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices_eff,
            h_nt=h_nt,
        )
        hkt_out = hkt if hkt is not None else empty_dummy(q, torch.float32)
        hvt_out = hvt if hvt is not None else empty_dummy(q, torch.float32)
        if save_for_bwd:
            g_out = g_cumsum if checkpoint_level == 0 else empty_dummy(g, torch.float32)
            ok_out = ok
            p_out = p
            Av_out = Av
            if checkpoint_level <= 1:
                hk_out = pad_varlen_h(hk, h_nt) if h_nt is not None else hk
                hv_out = pad_varlen_h(hv, h_nt) if h_nt is not None else hv
            else:
                hk_out = empty_dummy(k)
                hv_out = empty_dummy(s)
        else:
            g_out = empty_dummy(g, torch.float32)
            ok_out = empty_dummy(s)
            p_out = empty_dummy(s, torch.float32)
            Av_out = empty_dummy(q, torch.float32)
            hk_out = empty_dummy(k)
            hv_out = empty_dummy(s)
        return ov, hkt_out, hvt_out, g_out, ok_out, p_out, Av_out, hk_out, hv_out


@_chunk_gsa_fwd_op.register_fake
def _chunk_gsa_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    s: torch.Tensor,
    g: torch.Tensor,
    scale: float,
    hk0: torch.Tensor | None,
    hv0: torch.Tensor | None,
    output_final_state: bool,
    state_v_first: bool,
    checkpoint_level: int,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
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
    torch.Tensor,
    torch.Tensor,
]:
    B, T, H, K = q.shape
    V = v.shape[-1]
    M = s.shape[-1]
    N = B if cu_seqlens is None else cu_seqlens.shape[0] - 1
    ov = torch.empty_like(v, memory_format=torch.contiguous_format)
    k_dims = (M, K) if state_v_first else (K, M)
    v_dims = (V, M) if state_v_first else (M, V)
    hkt = q.new_empty(N, H, *k_dims, dtype=torch.float32) if output_final_state else empty_dummy(q, torch.float32)
    hvt = q.new_empty(N, H, *v_dims, dtype=torch.float32) if output_final_state else empty_dummy(q, torch.float32)
    if save_for_bwd:
        g_out = torch.empty_like(g, dtype=torch.float32, memory_format=torch.contiguous_format) if checkpoint_level == 0 else empty_dummy(g, torch.float32)
        ok = torch.empty_like(s, memory_format=torch.contiguous_format)
        p = torch.empty_like(s, dtype=torch.float32, memory_format=torch.contiguous_format)
        Av = q.new_empty(B, T, H, chunk_size, dtype=torch.float32)
        if checkpoint_level <= 1:
            if cu_seqlens is None:
                NT = (T + chunk_size - 1) // chunk_size
            elif chunk_indices is not None:
                NT = chunk_indices.shape[0]
            else:
                NT = varlen_nt_max(T, chunk_size, cu_seqlens)
            hk = k.new_empty(B, NT, H, *k_dims)
            hv = s.new_empty(B, NT, H, *v_dims)
        else:
            hk = empty_dummy(k)
            hv = empty_dummy(s)
    else:
        g_out = empty_dummy(g, torch.float32)
        ok = empty_dummy(s)
        p = empty_dummy(s, torch.float32)
        Av = empty_dummy(q, torch.float32)
        hk = empty_dummy(k)
        hv = empty_dummy(s)
    return ov, hkt, hvt, g_out, ok, p, Av, hk, hv


@torch.library.custom_op("fla::chunk_gsa_bwd", mutates_args=())
def _chunk_gsa_bwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    s: torch.Tensor,
    g: torch.Tensor,
    ok: torch.Tensor,
    p: torch.Tensor,
    Av: torch.Tensor,
    hk0: torch.Tensor | None,
    hv0: torch.Tensor | None,
    hk: torch.Tensor | None,
    hv: torch.Tensor | None,
    dov: torch.Tensor,
    dhkt: torch.Tensor | None,
    dhvt: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    scale: float,
    state_v_first: bool,
    checkpoint_level: int,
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
]:
    with custom_op_ctx(q, cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu, for_backward=True, meta_token=meta_token):
        q, k, v, s, g, ok, p, Av, hk0, hv0, hk, hv, dov, dhkt, dhvt, cu_seqlens, chunk_indices = map(
            make_contiguous,
            (q, k, v, s, g, ok, p, Av, hk0, hv0, hk, hv, dov, dhkt, dhvt, cu_seqlens, chunk_indices),
        )
        chunk_indices_eff = (
            prepare_chunk_indices(cu_seqlens=cu_seqlens, chunk_size=chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
            if (cu_seqlens is not None and chunk_indices is None)
            else chunk_indices
        )
        hk = unpad_varlen_h(hk, chunk_indices_eff)
        hv = unpad_varlen_h(hv, chunk_indices_eff)
        if checkpoint_level >= 1:
            g = chunk_local_cumsum(
                g=g,
                chunk_size=chunk_size,
                scale=RCP_LN2,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices_eff,
            )
        dq, dk, dv, ds, dg, dhk0, dhv0 = chunk_gsa_bwd(
            q=q,
            k=k,
            v=v,
            s=s,
            g=g,
            ok=ok,
            p=p,
            A=Av,
            h=(hk, hv),
            initial_state=(hk0, hv0),
            scale=scale,
            do=dov,
            dht=(dhkt, dhvt),
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices_eff,
        )
        dhk0_out = dhk0 if dhk0 is not None else empty_dummy(q, torch.float32)
        dhv0_out = dhv0 if dhv0 is not None else empty_dummy(q, torch.float32)
        return dq, dk, dv, ds, dg, dhk0_out, dhv0_out


@_chunk_gsa_bwd_op.register_fake
def _chunk_gsa_bwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    s: torch.Tensor,
    g: torch.Tensor,
    ok: torch.Tensor,
    p: torch.Tensor,
    Av: torch.Tensor,
    hk0: torch.Tensor | None,
    hv0: torch.Tensor | None,
    hk: torch.Tensor | None,
    hv: torch.Tensor | None,
    dov: torch.Tensor,
    dhkt: torch.Tensor | None,
    dhvt: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    scale: float,
    state_v_first: bool,
    checkpoint_level: int,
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
]:
    dhk0 = torch.empty_like(hk0, dtype=torch.float32, memory_format=torch.contiguous_format) if hk0 is not None else empty_dummy(q, torch.float32)
    dhv0 = torch.empty_like(hv0, dtype=torch.float32, memory_format=torch.contiguous_format) if hv0 is not None else empty_dummy(q, torch.float32)
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty_like(k, memory_format=torch.contiguous_format),
        torch.empty_like(v, memory_format=torch.contiguous_format),
        torch.empty_like(s, memory_format=torch.contiguous_format),
        torch.empty_like(g, memory_format=torch.contiguous_format),
        dhk0,
        dhv0,
    )


def _chunk_gsa_setup_context(ctx, inputs, output):
    (
        q,
        k,
        v,
        s,
        g_org,
        scale,
        hk0,
        hv0,
        output_final_state,
        state_v_first,
        checkpoint_level,
        cu_seqlens,
        cu_seqlens_cpu,
        chunk_indices,
        chunk_size,
        save_for_bwd,
        meta_token,
    ) = inputs
    ov, hkt, hvt, g_cumsum, ok, p, Av, hk, hv = output
    non_diff = [g_cumsum, ok, p, Av, hk, hv]
    if not output_final_state:
        non_diff.extend([hkt, hvt])
    ctx.mark_non_differentiable(*non_diff)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(
        q,
        k,
        v,
        s,
        g_org if checkpoint_level >= 1 else g_cumsum,
        ok,
        p,
        Av,
        hk0,
        hv0,
        hk if checkpoint_level <= 1 else None,
        hv if checkpoint_level <= 1 else None,
        cu_seqlens,
        cu_seqlens_cpu,
        chunk_indices,
        meta_token,
    )
    ctx.scale = scale
    ctx.state_v_first = state_v_first
    ctx.checkpoint_level = checkpoint_level
    ctx.chunk_size = chunk_size
    ctx.has_hk0 = hk0 is not None
    ctx.has_hv0 = hv0 is not None


def _chunk_gsa_backward(ctx, dov, dhkt, dhvt, *_unused):
    q, k, v, s, g, ok, p, Av, hk0, hv0, hk, hv, cu_seqlens, cu_seqlens_cpu, chunk_indices, meta_token = ctx.saved_tensors
    if dov is None:
        dov = torch.zeros_like(v)
    dq, dk, dv, ds, dg, dhk0, dhv0 = _chunk_gsa_bwd_op(
        q,
        k,
        v,
        s,
        g,
        ok,
        p,
        Av,
        hk0,
        hv0,
        hk,
        hv,
        dov,
        dhkt,
        dhvt,
        cu_seqlens,
        cu_seqlens_cpu,
        chunk_indices,
        ctx.scale,
        ctx.state_v_first,
        ctx.checkpoint_level,
        ctx.chunk_size,
        meta_token,
    )
    return (
        dq,
        dk,
        dv,
        ds,
        dg,
        None,
        dhk0 if ctx.has_hk0 else None,
        dhv0 if ctx.has_hv0 else None,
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


_chunk_gsa_fwd_op.register_autograd(
    _chunk_gsa_backward,
    setup_context=_chunk_gsa_setup_context,
)


def chunk_gsa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    s: torch.Tensor,
    g: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    output_final_state: bool = False,
    state_v_first: bool = False,
    checkpoint_level: int = 2,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, T, HQ, K]`.
        k (torch.Tensor):
            keys of shape `[B, T, H, K]`.
            GQA is performed if `H` is not equal to `HQ`.
        v (torch.Tensor):
            values of shape `[B, T, H, V]`.
        s (torch.Tensor):
            slot representations of shape `[B, T, H, M]`.
        g (Optional[torch.Tensor]):
            Forget gates of shape `[B, T, H, M]` applied along the slot dimension.
            If not provided, this function is equivalent to vanilla ABC. Default: `None`.
        scale (Optional[float]):
            Scale factor for attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[Tuple[torch.Tensor]]):
            Initial states of shape `[N, H, K, M]` and `[N, H, M, V]` for `N` input sequences,
            or `[N, H, M, K]` and `[N, H, V, M]` if `state_v_first=True`.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final states in the layout selected by `state_v_first`.
            Default: `False`.
        state_v_first (bool, Optional):
            Store the recurrent states in V-first `[M, K]` and `[V, M]` layouts.
            Initial/final states and their gradients follow the selected layout. Default: `False`.
        checkpoint_level (Optional[int]):
            Checkpointing level; higher values will save more memory and do more recomputations during backward.
            Default: `2`.
            - Level `0`: no memory saved, no recomputation.
            - Level `1`: recompute the fp32 cumulative values during backward.
            - Level `2`: recompute cumulative gates and chunk states during backward.
        cu_seqlens (torch.LongTensor):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API.
        cu_seqlens_cpu (torch.LongTensor):
            CPU copy of `cu_seqlens` to avoid unnecessary device synchronization. Default: `None`.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, HQ, V]`.
        final_state (Tuple[torch.Tensor]):
            Final states of shape `[N, H, K, M]` and `[N, H, M, V]`,
            or `[N, H, M, K]` and `[N, H, V, M]` if `state_v_first=True`.
            Both entries are `None` if `output_final_state=False`.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from einops import rearrange
        >>> from fla.ops.gsa import chunk_gsa
        # inputs with equal lengths
        >>> B, T, H, K, V, M = 4, 2048, 4, 512, 512, 64
        >>> q = torch.randn(B, T, H, K, device='cuda')
        >>> k = torch.randn(B, T, H, K, device='cuda')
        >>> v = torch.randn(B, T, H, V, device='cuda')
        >>> s = torch.randn(B, T, H, M, device='cuda')
        >>> g = F.logsigmoid(torch.randn(B, T, H, M, device='cuda'))
        >>> h0 = (torch.randn(B, H, K, M, device='cuda'), torch.randn(B, H, M, V, device='cuda'))
        >>> o, (hk, hv) = chunk_gsa(
            q, k, v, s, g,
            initial_state=h0,
            output_final_state=True
        )
        # for variable-length inputs, the batch size `B` is expected to be 1 and `cu_seqlens` is required
        >>> q, k, v, s, g = map(lambda x: rearrange(x, 'b t h d -> 1 (b t) h d'), (q, k, v, s, g))
        # for a batch with 4 sequences, `cu_seqlens` with 5 start/end positions are expected
        >>> cu_seqlens = q.new_tensor([0, 2048, 4096, 6144, 8192], dtype=torch.long)
        >>> o_var, (hk_var, hv_var) = chunk_gsa(
            q, k, v, s, g,
            initial_state=h0,
            output_final_state=True,
            cu_seqlens=cu_seqlens
        )
        >>> assert o.allclose(o_var.view(o.shape))
        >>> assert hk.allclose(hk_var)
        >>> assert hv.allclose(hv_var)
    """
    if 'head_first' in kwargs:
        raise DeprecationWarning(
            "head_first has been removed. Inputs must be in `[B, T, H, ...]` format.",
        )
    chunk_size = kwargs.pop('chunk_size', None)
    if chunk_size is not None and (chunk_size <= 0 or chunk_size & (chunk_size - 1)):
        raise ValueError(f"`chunk_size` must be a power of 2, got {chunk_size}.")
    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`. "
                f"Please flatten variable-length inputs before processing.",
            )
        if initial_state is not None and initial_state[0].shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state[0].shape[0]}.",
            )
    assert checkpoint_level in [0, 1, 2]
    if g is None:
        s, g, _ = fused_additive_gate(
            x=s,
            cu_seqlens=cu_seqlens,
            output_dtype=k.dtype,
            gate_dtype=torch.float32,
        )
    if scale is None:
        scale = q.shape[-1] ** -0.5

    hk0, hv0 = None, None
    if initial_state is not None:
        hk0, hv0 = initial_state
    H, HQ = k.shape[2], q.shape[2]
    if HQ < H or HQ % H:
        raise ValueError(f"The number of query heads ({HQ}) must be a multiple of the number of key heads ({H}).")
    NG = HQ // H
    if NG > 1:
        k, v, s, g = (x.repeat_interleave(NG, dim=2) for x in (k, v, s, g))
        hk0, hv0 = (x.repeat_interleave(NG, dim=1) if x is not None else None for x in (hk0, hv0))
    if not torch.compiler.is_compiling():
        o, *final_state = ChunkGSAFunction.apply(
            q,
            k,
            v,
            s,
            g,
            scale,
            hk0,
            hv0,
            output_final_state,
            state_v_first,
            checkpoint_level,
            cu_seqlens,
            cu_seqlens_cpu,
            chunk_size,
            chunk_indices,
        )
        if NG > 1 and output_final_state:
            final_state = [x[:, ::NG].contiguous() for x in final_state]
        return o, final_state
    if chunk_size is None:
        chunk_size = 64
    o, hkt, hvt, *_ = call_contiguous_op(
        _chunk_gsa_fwd_op,
        q,
        k,
        v,
        s,
        g,
        scale,
        hk0,
        hv0,
        output_final_state,
        state_v_first,
        checkpoint_level,
        cu_seqlens,
        cu_seqlens_cpu,
        chunk_indices,
        chunk_size,
        needs_backward(q, k, v, s, g, hk0, hv0),
        varlen_meta_token(cu_seqlens, cu_seqlens_cpu),
    )
    final_state = [hkt, hvt] if output_final_state else [None, None]
    if NG > 1 and output_final_state:
        final_state = [x[:, ::NG].contiguous() for x in final_state]
    return o, final_state
