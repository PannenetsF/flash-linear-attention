# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch

from fla.ops.utils.cumsum import chunk_global_cumsum
from fla.utils.custom_op import (
    _install_varlen_token_compile_compat,
    call_contiguous_op,
    custom_op_ctx,
    empty_dummy,
    make_contiguous,
    needs_backward,
    varlen_meta_token,
)


class StatefulNormalizeFunction(torch.autograd.Function):
    """Normalized linear-attention divide step with a hand-written backward.

    Forward computes the running key-cumsum z_t and divides ``o`` by ``<q_t, z_t>``.
    Backward mirrors the pattern used by simple_gla / gla / gated_delta_rule
    """

    @staticmethod
    def forward(ctx, o, q, k, scale, z_init, reverse, cu_seqlens):
        k_cum = chunk_global_cumsum(k, reverse=reverse, cu_seqlens=cu_seqlens, output_dtype=torch.float32)
        if z_init is not None:
            if cu_seqlens is not None:
                seq_lens = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.long)
                z_init_b = z_init.squeeze(1).repeat_interleave(
                    seq_lens, dim=0, output_size=k.shape[1],
                ).unsqueeze(0)
            else:
                z_init_b = z_init
            k_cum = k_cum + z_init_b.to(torch.float32)
        denom = (q.float() * scale * k_cum).sum(-1, keepdim=True) + 1e-10
        o_out = (o.float() / denom).to(o.dtype)
        if cu_seqlens is not None:
            idx = (cu_seqlens[:-1] if reverse else cu_seqlens[1:] - 1).to(torch.long)
            nonempty = (cu_seqlens[1:] > cu_seqlens[:-1])[:, None, None, None]
            if k.shape[1] > 0:
                z_state_out = k_cum[0, idx.clamp(0, k.shape[1] - 1)].unsqueeze(1)
            else:
                z_state_out = k_cum.new_zeros(len(cu_seqlens) - 1, 1, *k.shape[2:])
            # empty sequences retain their initial key sum
            z_state_out = torch.where(nonempty, z_state_out, z_init if z_init is not None else 0).contiguous()
        else:
            z_state_out = (k_cum[:, :1] if reverse else k_cum[:, -1:]).contiguous()

        ctx.save_for_backward(o, q, k_cum, denom)
        ctx.scale = scale
        ctx.reverse = reverse
        ctx.cu_seqlens = cu_seqlens
        ctx.has_z_init = z_init is not None
        ctx.z_init_dtype = z_init.dtype if z_init is not None else None
        ctx.k_dtype = k.dtype
        ctx.q_dtype = q.dtype
        ctx.o_dtype = o.dtype
        return o_out, z_state_out

    @staticmethod
    def backward(ctx, do, dz_state):
        o, q, k_cum, denom = ctx.saved_tensors
        scale = ctx.scale
        reverse = ctx.reverse
        cu_seqlens = ctx.cu_seqlens

        d_o_in = (do.float() / denom).to(ctx.o_dtype)
        ddenom = -(do.float() * o.float()).sum(-1, keepdim=True) / (denom * denom)

        dq = (ddenom * scale * k_cum).to(ctx.q_dtype)
        dk_cum = ddenom * scale * q.float()

        if dz_state is not None:
            if cu_seqlens is not None:
                if k_cum.shape[1] > 0:
                    idx = (cu_seqlens[:-1] if reverse else cu_seqlens[1:] - 1).to(torch.long)
                    nonempty = (cu_seqlens[1:] > cu_seqlens[:-1])[:, None, None]
                    dz = dz_state.squeeze(1).to(dk_cum.dtype).masked_fill(~nonempty, 0)
                    dk_cum[0].index_add_(0, idx.clamp(0, k_cum.shape[1] - 1), dz)
            elif reverse:
                dk_cum[:, :1].add_(dz_state.to(dk_cum.dtype))
            else:
                dk_cum[:, -1:].add_(dz_state.to(dk_cum.dtype))

        dz_init = None
        if ctx.has_z_init:
            if cu_seqlens is not None:
                seq_lens = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.long)
                seg_id = torch.repeat_interleave(
                    torch.arange(seq_lens.numel(), device=dk_cum.device),
                    seq_lens,
                    output_size=dk_cum.shape[1],
                )
                flat = dk_cum[0]
                dz_init = torch.zeros(
                    seq_lens.numel(), flat.shape[1], flat.shape[2],
                    device=flat.device, dtype=flat.dtype,
                )
                dz_init.index_add_(0, seg_id, flat)
                dz_init = dz_init.unsqueeze(1)
                if dz_state is not None:
                    nonempty = (seq_lens > 0)[:, None, None, None]
                    dz_init = dz_init + dz_state.masked_fill(nonempty, 0)
            else:
                dz_init = dk_cum.sum(dim=1, keepdim=True)
            if ctx.z_init_dtype is not None:
                dz_init = dz_init.to(ctx.z_init_dtype)

        dk = chunk_global_cumsum(
            dk_cum, reverse=not reverse, cu_seqlens=cu_seqlens, output_dtype=ctx.k_dtype,
        )
        return d_o_in, dq, dk, None, dz_init, None, None


@torch.library.custom_op("fla::stateful_normalize_fwd", mutates_args=())
def _stateful_normalize_fwd_op(
    o: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    scale: float,
    z_init: torch.Tensor | None,
    reverse: bool,
    cu_seqlens: torch.Tensor | None,
    save_for_bwd: bool,
    meta_token: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    with custom_op_ctx(o, meta_token=meta_token, cu_seqlens=cu_seqlens, save_for_bwd=save_for_bwd):
        o, q, k, z_init, cu_seqlens = map(make_contiguous, (o, q, k, z_init, cu_seqlens))
        k_cum = chunk_global_cumsum(k, reverse=reverse, cu_seqlens=cu_seqlens, output_dtype=torch.float32)
        if z_init is not None:
            if cu_seqlens is not None:
                seq_lens = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.long)
                z_init_b = z_init.squeeze(1).repeat_interleave(
                    seq_lens, dim=0, output_size=k.shape[1],
                ).unsqueeze(0)
            else:
                z_init_b = z_init
            k_cum = k_cum + z_init_b.to(torch.float32)
        denom = (q.float() * scale * k_cum).sum(-1, keepdim=True) + 1e-10
        o_out = (o.float() / denom).to(o.dtype)
        if cu_seqlens is not None:
            idx = (cu_seqlens[:-1] if reverse else cu_seqlens[1:] - 1).to(torch.long)
            nonempty = (cu_seqlens[1:] > cu_seqlens[:-1])[:, None, None, None]
            if k.shape[1] > 0:
                z_state_out = k_cum[0, idx.clamp(0, k.shape[1] - 1)].unsqueeze(1)
            else:
                z_state_out = k_cum.new_zeros(len(cu_seqlens) - 1, 1, *k.shape[2:])
            z_state_out = torch.where(nonempty, z_state_out, z_init if z_init is not None else 0).contiguous()
        else:
            z_state_out = (k_cum[:, :1] if reverse else k_cum[:, -1:]).clone()
        k_cum_out = k_cum if save_for_bwd else empty_dummy(k, torch.float32)
        denom_out = denom if save_for_bwd else empty_dummy(q, torch.float32)
        return tuple(map(make_contiguous, (o_out, z_state_out, k_cum_out, denom_out)))


@_stateful_normalize_fwd_op.register_fake
def _stateful_normalize_fwd_fake(
    o: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    scale: float,
    z_init: torch.Tensor | None,
    reverse: bool,
    cu_seqlens: torch.Tensor | None,
    save_for_bwd: bool,
    meta_token: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _install_varlen_token_compile_compat()
    o_out = torch.empty_like(o, memory_format=torch.contiguous_format)
    if cu_seqlens is not None:
        N = cu_seqlens.shape[0] - 1
        z_dtype = torch.promote_types(torch.float32, z_init.dtype) if z_init is not None else torch.float32
        z_state_out = k.new_empty((N, 1, *k.shape[2:]), dtype=z_dtype)
    else:
        z_slice = k[:, :1] if reverse else k[:, -1:]
        z_state_out = torch.empty_like(z_slice, dtype=torch.float32, memory_format=torch.contiguous_format)
    k_cum_out = torch.empty_like(k, dtype=torch.float32, memory_format=torch.contiguous_format) if save_for_bwd else empty_dummy(k, torch.float32)
    denom_out = q.new_empty((*q.shape[:-1], 1), dtype=torch.float32) if save_for_bwd else empty_dummy(q, torch.float32)
    return o_out, z_state_out, k_cum_out, denom_out


@torch.library.custom_op("fla::stateful_normalize_bwd", mutates_args=())
def _stateful_normalize_bwd_op(
    o: torch.Tensor,
    q: torch.Tensor,
    k_cum: torch.Tensor,
    denom: torch.Tensor,
    do: torch.Tensor,
    dz_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    scale: float,
    reverse: bool,
    has_z_init: bool,
    z_init_dtype: torch.dtype | None,
    k_dtype: torch.dtype,
    meta_token: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    with custom_op_ctx(o, cu_seqlens=cu_seqlens, for_backward=True, meta_token=meta_token):
        o, q, k_cum, denom, do, dz_state, cu_seqlens = map(
            make_contiguous,
            (o, q, k_cum, denom, do, dz_state, cu_seqlens),
        )
        d_o_in = (do.float() / denom).to(o.dtype)
        ddenom = -(do.float() * o.float()).sum(-1, keepdim=True) / (denom * denom)

        dq = (ddenom * scale * k_cum).to(q.dtype)
        dk_cum = ddenom * scale * q.float()

        if dz_state is not None:
            if cu_seqlens is not None:
                if k_cum.shape[1] > 0:
                    idx = (cu_seqlens[:-1] if reverse else cu_seqlens[1:] - 1).to(torch.long)
                    nonempty = (cu_seqlens[1:] > cu_seqlens[:-1])[:, None, None]
                    dz = dz_state.squeeze(1).to(dk_cum.dtype).masked_fill(~nonempty, 0)
                    dk_cum[0].index_add_(0, idx.clamp(0, k_cum.shape[1] - 1), dz)
            elif reverse:
                dk_cum[:, :1].add_(dz_state.to(dk_cum.dtype))
            else:
                dk_cum[:, -1:].add_(dz_state.to(dk_cum.dtype))

        dz_init = None
        if has_z_init:
            if cu_seqlens is not None:
                seq_lens = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.long)
                seg_id = torch.repeat_interleave(
                    torch.arange(seq_lens.numel(), device=dk_cum.device),
                    seq_lens,
                    output_size=dk_cum.shape[1],
                )
                flat = dk_cum[0]
                dz_init = torch.zeros(
                    seq_lens.numel(), flat.shape[1], flat.shape[2],
                    device=flat.device, dtype=flat.dtype,
                )
                dz_init.index_add_(0, seg_id, flat)
                dz_init = dz_init.unsqueeze(1)
                if dz_state is not None:
                    nonempty = (seq_lens > 0)[:, None, None, None]
                    dz_init = dz_init + dz_state.masked_fill(nonempty, 0)
            else:
                dz_init = dk_cum.sum(dim=1, keepdim=True)
            if z_init_dtype is not None:
                dz_init = dz_init.to(z_init_dtype)

        dk = chunk_global_cumsum(
            dk_cum, reverse=not reverse, cu_seqlens=cu_seqlens, output_dtype=k_dtype,
        )
        dz_init_out = dz_init.contiguous() if dz_init is not None else empty_dummy(q, torch.float32)
        return tuple(map(make_contiguous, (d_o_in, dq, dk, dz_init_out)))


@_stateful_normalize_bwd_op.register_fake
def _stateful_normalize_bwd_fake(
    o: torch.Tensor,
    q: torch.Tensor,
    k_cum: torch.Tensor,
    denom: torch.Tensor,
    do: torch.Tensor,
    dz_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    scale: float,
    reverse: bool,
    has_z_init: bool,
    z_init_dtype: torch.dtype | None,
    k_dtype: torch.dtype,
    meta_token: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N = k_cum.shape[0] if cu_seqlens is None else cu_seqlens.shape[0] - 1
    dz_init = (
        k_cum.new_empty((N, 1, *k_cum.shape[2:]), dtype=z_init_dtype or torch.float32)
        if has_z_init
        else empty_dummy(q, torch.float32)
    )
    return torch.empty_like(o, memory_format=torch.contiguous_format), torch.empty_like(q, memory_format=torch.contiguous_format), torch.empty_like(k_cum, dtype=k_dtype, memory_format=torch.contiguous_format), dz_init


def _stateful_normalize_setup_context(ctx, inputs, output):
    o, q, k, scale, z_init, reverse, cu_seqlens, save_for_bwd, meta_token = inputs
    o_out, z_state_out, k_cum, denom = output
    ctx.mark_non_differentiable(k_cum, denom)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(o, q, k_cum, denom, cu_seqlens, meta_token)
    ctx.scale = scale
    ctx.reverse = reverse
    ctx.has_z_init = z_init is not None
    ctx.z_init_dtype = z_init.dtype if z_init is not None else None
    ctx.k_dtype = k.dtype


def _stateful_normalize_backward(ctx, do, dz_state, *_unused):
    o, q, k_cum, denom, cu_seqlens, meta_token = ctx.saved_tensors
    if do is None:
        do = torch.zeros_like(o)
    d_o_in, dq, dk, dz_init = _stateful_normalize_bwd_op(
        o,
        q,
        k_cum,
        denom,
        do,
        dz_state,
        cu_seqlens,
        ctx.scale,
        ctx.reverse,
        ctx.has_z_init,
        ctx.z_init_dtype,
        ctx.k_dtype,
        meta_token,
    )
    return d_o_in, dq, dk, None, (dz_init if ctx.has_z_init else None), None, None, None, None


_stateful_normalize_fwd_op.register_autograd(
    _stateful_normalize_backward,
    setup_context=_stateful_normalize_setup_context,
)


def normalize_with_z_state(
    o: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    scale: float,
    z_init: torch.Tensor | None,
    reverse: bool,
    cu_seqlens: torch.LongTensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply running normalization Z_t = sum_{s<=t} k_s (or sum_{s>=t} for reverse).

    z_init carries the cumulative key from prior chunks; the returned z_state is the
    boundary needed to chain into the next chunk. Varlen path broadcasts z_init and
    extracts the boundary per-sequence.
    """
    if not torch.compiler.is_compiling():
        return StatefulNormalizeFunction.apply(o, q, k, scale, z_init, reverse, cu_seqlens)
    o_out, z_state_out, *_ = call_contiguous_op(
        _stateful_normalize_fwd_op,
        o,
        q,
        k,
        scale,
        z_init,
        reverse,
        cu_seqlens,
        needs_backward(o, q, k, z_init),
        varlen_meta_token(cu_seqlens),
    )
    return o_out, z_state_out
