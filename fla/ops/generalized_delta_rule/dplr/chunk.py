# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import warnings
from collections.abc import Sequence

import torch

from fla.backends import dispatch
from fla.ops.cp import FLACPContext
from fla.ops.cp.chunk_delta_h import (
    chunk_gated_delta_rule_bwd_dhu_pre_process,
    chunk_gated_delta_rule_fwd_h_pre_process,
    compress_h0,
    expand_h0,
)
from fla.ops.generalized_delta_rule.dplr.chunk_A_bwd import chunk_dplr_bwd_dqk_intra
from fla.ops.generalized_delta_rule.dplr.chunk_A_fwd import chunk_dplr_fwd_intra
from fla.ops.generalized_delta_rule.dplr.chunk_h_bwd import chunk_dplr_bwd_dhu
from fla.ops.generalized_delta_rule.dplr.chunk_h_fwd import chunk_dplr_fwd_h
from fla.ops.generalized_delta_rule.dplr.chunk_o_bwd import chunk_dplr_bwd_dAu, chunk_dplr_bwd_dv, chunk_dplr_bwd_o
from fla.ops.generalized_delta_rule.dplr.chunk_o_fwd import chunk_dplr_fwd_o
from fla.ops.generalized_delta_rule.dplr.wy_fast_bwd import chunk_dplr_bwd_wy
from fla.ops.generalized_delta_rule.dplr.wy_fast_fwd import prepare_wy_repr_fwd
from fla.ops.rwkv6.chunk import chunk_rwkv6_fwd_cumsum
from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.constant import RCP_LN2
from fla.utils import TRITON_ABOVE_3_4_0, autocast_custom_bwd, autocast_custom_fwd, input_guard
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


def gate_bound_is_safe(lower_bound: float, chunk_size: int) -> bool:
    """Whether `gk >= lower_bound` keeps the centered tensor-core A-stage in fp32 range.

    The A-stages factorize exp2(gi[i] - gi[j]) around the mid-chunk row. The
    largest positive exponent is on the a-side: the exclusive cumsum ge is
    centered against the inclusive gi[mid], so it spans chunk_size/2 + 1 rows
    and per-row exponents reach (chunk_size/2 + 1) * |lower_bound| * log2(e).
    124 is the fp32 exponent limit (~128 log2) minus 4 log2 of headroom for
    the activation multiply. A non-negative bound is invalid (gk is a
    log-decay < 0) and never licenses the scheme.
    """
    return lower_bound < 0 and abs(lower_bound) * (chunk_size // 2 + 1) * RCP_LN2 <= 124


def chunk_dplr_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    gk: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    output_final_state: bool,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 16,
    safe_gate: bool = False,
    chunk_indices: torch.LongTensor | None = None,
    disable_recompute: bool = False,
    cp_context: FLACPContext | None = None,
    h_nt: int | None = None,
):
    gi, ge = chunk_rwkv6_fwd_cumsum(
        gk,
        chunk_size,
        scale=RCP_LN2,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )

    A_ab, A_qk, A_ak, A_qb, qg, kg, ag, bg = chunk_dplr_fwd_intra(
        q=q,
        k=k,
        a=a,
        b=b,
        gi=gi,
        ge=ge,
        scale=scale,
        cu_seqlens=cu_seqlens,
        safe_gate=safe_gate,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )

    # A_ab, A_ak, gi, ge torch.float32
    # A_qk, A_qb, qg, kg, ag, bg, dtype=q.dtype, eg: bf16
    w, u, A_ab_inv = prepare_wy_repr_fwd(
        ag=ag,
        A_ab=A_ab,
        A_ak=A_ak,
        v=v,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        safe_gate=safe_gate,
    )

    if cp_context is not None:
        initial_state = chunk_gated_delta_rule_fwd_h_pre_process(
            k=kg,
            w=w,
            u=u,
            gk=gi,
            bg=bg,
            v=v,
            cu_seqlens=cu_seqlens,
            initial_state=initial_state,
            context=cp_context,
            chunk_size=chunk_size,
        )

    h, v_new, final_state = chunk_dplr_fwd_h(
        kg=kg,
        bg=bg,
        v=v,
        w=w,
        u=u,
        gk=gi,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        h_nt=h_nt,
    )

    if cp_context is not None:
        initial_state = compress_h0(initial_state, context=cp_context)

    o = chunk_dplr_fwd_o(
        qg=qg,
        v=v,
        v_new=v_new,
        A_qk=A_qk,
        A_qb=A_qb,
        h=h,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )

    if disable_recompute:
        return o, final_state, initial_state, (gi, ge, A_qk, A_qb, A_ak, qg, kg, ag, bg, w, h, v_new, A_ab_inv)
    else:
        return o, final_state, initial_state, None


class ChunkDPLRDeltaRuleFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        gk: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor,
        output_final_state: bool,
        cu_seqlens: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        chunk_size: int | None = None,
        disable_recompute: bool = False,
        cp_context: FLACPContext | None = None,
        chunk_indices: torch.LongTensor | None = None,
    ):
        if chunk_size is None:
            if TRITON_ABOVE_3_4_0 and lower_bound is not None and gate_bound_is_safe(lower_bound, 64):
                chunk_size = 64
            else:
                chunk_size = 16
        elif not TRITON_ABOVE_3_4_0:
            # Avoid Triton Compiler error
            warnings.warn(
                "Set chunk_size to 16, to avoid triton compiler erorr. "
                f"original chunk_size {chunk_size}",
                category=RuntimeWarning,
                stacklevel=2,
            )
            chunk_size = 16
        if not safe_gate and lower_bound is not None and gate_bound_is_safe(lower_bound, chunk_size):
            # the caller-asserted gate bound licenses the same centered
            # tensor-core scheme as safe_gate=True
            safe_gate = True
        if cu_seqlens is not None and chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)

        # retain the CP boundary states for backward recomputation
        o, final_state, initial_state, cache = chunk_dplr_fwd(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            gk=gk,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            safe_gate=safe_gate,
            chunk_indices=chunk_indices,
            disable_recompute=disable_recompute,
            cp_context=cp_context,
        )

        if disable_recompute:
            gi, ge, A_qk, A_qb, A_ak, qg, kg, ag, bg, w, h, v_new, A_ab_inv = cache
            ctx.save_for_backward(
                q,
                k,
                v,
                a,
                b,
                gk,
                initial_state,
                gi,
                ge,
                A_qk,
                A_qb,
                A_ak,
                qg,
                kg,
                ag,
                bg,
                w,
                h,
                v_new,
                A_ab_inv,
            )
        else:
            ctx.save_for_backward(q, k, v, a, b, gk, initial_state)
        ctx.cu_seqlens = cu_seqlens
        ctx.scale = scale
        ctx.chunk_size = chunk_size
        ctx.chunk_indices = chunk_indices
        ctx.safe_gate = safe_gate
        ctx.disable_recompute = disable_recompute
        ctx.cp_context = cp_context
        return o.to(q.dtype), final_state

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(
        ctx,
        do: torch.Tensor,
        dht: torch.Tensor,
    ):
        if ctx.disable_recompute:
            (
                q,
                k,
                v,
                a,
                b,
                gk,
                initial_state,
                gi,
                ge,
                A_qk,
                A_qb,
                A_ak,
                qg,
                kg,
                ag,
                bg,
                w,
                h,
                v_new,
                A_ab_inv,
            ) = ctx.saved_tensors
        else:
            q, k, v, a, b, gk, initial_state = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        cu_seqlens = ctx.cu_seqlens
        scale = ctx.scale
        cp_context = ctx.cp_context

        # restore each part's boundary state to its original local sequence before recomputation
        if cp_context is not None:
            initial_state = expand_h0(initial_state, context=cp_context)

        if not ctx.disable_recompute:
            # ******* start recomputing everything, otherwise i believe the gpu memory will be exhausted *******
            gi, ge = chunk_rwkv6_fwd_cumsum(
                gk,
                chunk_size,
                scale=RCP_LN2,
                cu_seqlens=cu_seqlens,
                chunk_indices=ctx.chunk_indices,
            )

            A_ab, A_qk, A_ak, A_qb, qg, kg, ag, bg = chunk_dplr_fwd_intra(
                q=q,
                k=k,
                a=a,
                b=b,
                gi=gi,
                ge=ge,
                scale=scale,
                cu_seqlens=cu_seqlens,
                safe_gate=ctx.safe_gate,
                chunk_size=chunk_size,
                chunk_indices=ctx.chunk_indices,
            )
            w, u, A_ab_inv = prepare_wy_repr_fwd(
                ag=ag,
                A_ab=A_ab,
                A_ak=A_ak,
                v=v,
                cu_seqlens=cu_seqlens,
                chunk_size=chunk_size,
                chunk_indices=ctx.chunk_indices,
                safe_gate=ctx.safe_gate,
            )
            del A_ab
            h, v_new, _ = chunk_dplr_fwd_h(
                kg=kg,
                bg=bg,
                v=v,
                w=w,
                u=u,
                gk=gi,
                initial_state=initial_state,
                cu_seqlens=cu_seqlens,
                chunk_size=chunk_size,
                chunk_indices=ctx.chunk_indices,
            )
            del u
            # ******* end of recomputation *******
        # A_ak, A_ab_inv, gi, ge torch.float32
        # A_qk, A_qb, qg, kg, ag, bg, v_new dtype=q.dtype, eg: bf16

        dv_new_intra, dA_qk, dA_qb = chunk_dplr_bwd_dAu(
            v=v,
            v_new=v_new,
            do=do,
            A_qb=A_qb,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=ctx.chunk_indices,
        )

        if cp_context is not None:
            dht, initial_state = chunk_gated_delta_rule_bwd_dhu_pre_process(
                q=qg,
                k=kg,
                w=w,
                do=do,
                dv=dv_new_intra,
                gk=gi,
                bg=bg,
                scale=1.0,
                cu_seqlens=cu_seqlens,
                dht=dht,
                initial_state=initial_state,
                context=cp_context,
                chunk_size=chunk_size,
            )

        dh, dh0, dv_new = chunk_dplr_bwd_dhu(
            qg=qg,
            bg=bg,
            w=w,
            gk=gi,
            h0=initial_state,
            dht=dht,
            do=do,
            dv=dv_new_intra,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=ctx.chunk_indices,
        )

        dv = chunk_dplr_bwd_dv(
            A_qk=A_qk,
            kg=kg,
            do=do,
            dh=dh,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=ctx.chunk_indices,
        )
        del A_qk

        dqg, dkg, dw, dbg, dgk_last = chunk_dplr_bwd_o(
            k=kg,
            b=bg,
            v=v,
            v_new=v_new,
            do=do,
            h=h,
            dh=dh,
            dv=dv_new,
            w=w,
            gk=gi,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            scale=scale,
            chunk_indices=ctx.chunk_indices,
        )
        del v_new

        dA_ab, dA_ak, dv, dag = chunk_dplr_bwd_wy(
            A_ab_inv=A_ab_inv,
            A_ak=A_ak,
            v=v,
            ag=ag,
            dw=dw,
            du=dv_new,
            dv0=dv,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=ctx.chunk_indices,
        )
        del A_ak

        dq, dk, da, db, dgk = chunk_dplr_bwd_dqk_intra(
            q=q,
            k=k,
            a=a,
            b=b,
            gi=gi,
            ge=ge,
            dAqk=dA_qk,
            dAqb=dA_qb,
            dAak=dA_ak,
            dAab=dA_ab,
            dgk_last=dgk_last,
            dqg=dqg,
            dkg=dkg,
            dag=dag,
            dbg=dbg,
            chunk_size=chunk_size,
            scale=scale,
            cu_seqlens=cu_seqlens,
            safe_gate=ctx.safe_gate,
            chunk_indices=ctx.chunk_indices,
        )

        return (
            dq.to(q), dk.to(k), dv.to(v), da.to(a), db.to(b), dgk.to(gk),
            None, dh0, None, None, None, None, None, None, None, None, None,
        )


def _chunk_dplr_bwd_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    gk: torch.Tensor,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    scale: float,
    chunk_size: int,
    safe_gate: bool,
    disable_recompute: bool,
    cu_seqlens: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    cp_context: FLACPContext | None,
    cache: tuple | None = None,
):
    if cp_context is not None:
        initial_state = expand_h0(initial_state, context=cp_context)

    if disable_recompute:
        gi, ge, A_qk, A_qb, A_ak, qg, kg, ag, bg, w, h, v_new, A_ab_inv = cache
    else:
        gi, ge = chunk_rwkv6_fwd_cumsum(
            gk,
            chunk_size,
            scale=RCP_LN2,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        A_ab, A_qk, A_ak, A_qb, qg, kg, ag, bg = chunk_dplr_fwd_intra(
            q=q,
            k=k,
            a=a,
            b=b,
            gi=gi,
            ge=ge,
            scale=scale,
            cu_seqlens=cu_seqlens,
            safe_gate=safe_gate,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
        )
        w, u, A_ab_inv = prepare_wy_repr_fwd(
            ag=ag,
            A_ab=A_ab,
            A_ak=A_ak,
            v=v,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            safe_gate=safe_gate,
        )
        del A_ab
        h, v_new, _ = chunk_dplr_fwd_h(
            kg=kg,
            bg=bg,
            v=v,
            w=w,
            u=u,
            gk=gi,
            initial_state=initial_state,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
        )
        del u

    dv_new_intra, dA_qk, dA_qb = chunk_dplr_bwd_dAu(
        v=v,
        v_new=v_new,
        do=do,
        A_qb=A_qb,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )

    if cp_context is not None:
        dht, initial_state = chunk_gated_delta_rule_bwd_dhu_pre_process(
            q=qg,
            k=kg,
            w=w,
            do=do,
            dv=dv_new_intra,
            gk=gi,
            bg=bg,
            scale=1.0,
            cu_seqlens=cu_seqlens,
            dht=dht,
            initial_state=initial_state,
            context=cp_context,
            chunk_size=chunk_size,
        )

    dh, dh0, dv_new = chunk_dplr_bwd_dhu(
        qg=qg,
        bg=bg,
        w=w,
        gk=gi,
        h0=initial_state,
        dht=dht,
        do=do,
        dv=dv_new_intra,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )

    dv = chunk_dplr_bwd_dv(
        A_qk=A_qk,
        kg=kg,
        do=do,
        dh=dh,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )
    del A_qk

    dqg, dkg, dw, dbg, dgk_last = chunk_dplr_bwd_o(
        k=kg,
        b=bg,
        v=v,
        v_new=v_new,
        do=do,
        h=h,
        dh=dh,
        dv=dv_new,
        w=w,
        gk=gi,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        scale=scale,
        chunk_indices=chunk_indices,
    )
    del v_new

    dA_ab, dA_ak, dv, dag = chunk_dplr_bwd_wy(
        A_ab_inv=A_ab_inv,
        A_ak=A_ak,
        v=v,
        ag=ag,
        dw=dw,
        du=dv_new,
        dv0=dv,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )
    del A_ak

    dq, dk, da, db, dgk = chunk_dplr_bwd_dqk_intra(
        q=q,
        k=k,
        a=a,
        b=b,
        gi=gi,
        ge=ge,
        dAqk=dA_qk,
        dAqb=dA_qb,
        dAak=dA_ak,
        dAab=dA_ab,
        dgk_last=dgk_last,
        dqg=dqg,
        dkg=dkg,
        dag=dag,
        dbg=dbg,
        chunk_size=chunk_size,
        scale=scale,
        cu_seqlens=cu_seqlens,
        safe_gate=safe_gate,
        chunk_indices=chunk_indices,
    )
    return dq.to(q), dk.to(k), dv.to(v), da.to(a), db.to(b), dgk.to(gk), dh0


def _chunk_dplr_delta_rule_triton_fwd_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    gk: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    safe_gate: bool,
    chunk_size: int,
    disable_recompute: bool,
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
        q, k, v, a, b, gk, initial_state, cu_seqlens, chunk_indices = map(
            make_contiguous,
            (q, k, v, a, b, gk, initial_state, cu_seqlens, chunk_indices),
        )
        cp_context = unpack_cp_context(
            cp_group_name, cp_meta, cu_seqlens, cu_seqlens_cpu, cp_pre_num_ranks_dev, cp_post_num_ranks_dev,
        )
        chunk_indices_eff = (
            prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
            if (cu_seqlens is not None and chunk_indices is None)
            else chunk_indices
        )
        need_cache = disable_recompute and save_for_bwd
        h_nt = (
            varlen_nt_max(q.shape[1], chunk_size, cu_seqlens)
            if (need_cache and cu_seqlens is not None and chunk_indices is None)
            else None
        )
        o, final_state, cp_h0, cache = chunk_dplr_fwd(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            gk=gk,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            safe_gate=safe_gate,
            chunk_indices=chunk_indices_eff,
            disable_recompute=need_cache,
            cp_context=cp_context,
            h_nt=h_nt,
        )
        o = o.to(q.dtype)
        final_state_out = final_state if final_state is not None else empty_dummy(q, torch.float32)
        cp_h0_out = (
            cp_h0
            if (cp_h0_batch_size(cp_group_name, cp_meta) > 0 and save_for_bwd and cp_h0 is not None)
            else empty_dummy(q, torch.float32)
        )
        if need_cache and cache is not None:
            gi, ge, A_qk, A_qb, A_ak, qg, kg, ag, bg, w, h, v_new, A_ab_inv = cache
            if h_nt is not None:
                h = pad_varlen_h(h, h_nt)
        else:
            gi = empty_dummy(gk, torch.float32)
            ge = empty_dummy(gk, torch.float32)
            A_qk = empty_dummy(q)
            A_qb = empty_dummy(q)
            A_ak = empty_dummy(q, torch.float32)
            qg = empty_dummy(q)
            kg = empty_dummy(k)
            ag = empty_dummy(a)
            bg = empty_dummy(b)
            w = empty_dummy(k)
            h = empty_dummy(k)
            v_new = empty_dummy(v)
            A_ab_inv = empty_dummy(q, torch.float32)
        return (
            o,
            final_state_out,
            cp_h0_out,
            gi,
            ge,
            A_qk,
            A_qb,
            A_ak,
            qg,
            kg,
            ag,
            bg,
            w,
            h,
            v_new,
            A_ab_inv,
        )


def _chunk_dplr_delta_rule_triton_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    gk: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    safe_gate: bool,
    chunk_size: int,
    disable_recompute: bool,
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
    B, T, H, K = k.shape
    V = v.shape[-1]
    N = B if cu_seqlens is None else cu_seqlens.shape[0] - 1
    o = q.new_empty(B, T, H, V)
    final_state = (
        q.new_empty(N, H, K, V, dtype=torch.float32)
        if output_final_state
        else empty_dummy(q, torch.float32)
    )
    cp_n = cp_h0_batch_size(cp_group_name, cp_meta)
    if cp_n > 0 and save_for_bwd:
        cp_h0 = q.new_empty(cp_n, H, K, V, dtype=torch.float32)
    else:
        cp_h0 = empty_dummy(q, torch.float32)
    if disable_recompute and save_for_bwd:
        if cu_seqlens is None:
            NT = (T + chunk_size - 1) // chunk_size
        elif chunk_indices is not None:
            NT = chunk_indices.shape[0]
        else:
            NT = varlen_nt_max(T, chunk_size, cu_seqlens)
        gi = torch.empty_like(gk, dtype=torch.float32, memory_format=torch.contiguous_format)
        ge = torch.empty_like(gk, dtype=torch.float32, memory_format=torch.contiguous_format)
        A_qk = q.new_empty(B, T, H, chunk_size)
        A_qb = q.new_empty(B, T, H, chunk_size)
        A_ak = q.new_empty(B, T, H, chunk_size, dtype=torch.float32)
        qg = torch.empty_like(q, memory_format=torch.contiguous_format)
        kg = torch.empty_like(k, memory_format=torch.contiguous_format)
        ag = torch.empty_like(a, memory_format=torch.contiguous_format)
        bg = torch.empty_like(b, memory_format=torch.contiguous_format)
        w = torch.empty_like(k, memory_format=torch.contiguous_format)
        h = k.new_empty(B, NT, H, K, V)
        v_new = torch.empty_like(v, memory_format=torch.contiguous_format)
        A_ab_inv = q.new_empty(B, T, H, chunk_size, dtype=torch.float32)
    else:
        gi = empty_dummy(gk, torch.float32)
        ge = empty_dummy(gk, torch.float32)
        A_qk = empty_dummy(q)
        A_qb = empty_dummy(q)
        A_ak = empty_dummy(q, torch.float32)
        qg = empty_dummy(q)
        kg = empty_dummy(k)
        ag = empty_dummy(a)
        bg = empty_dummy(b)
        w = empty_dummy(k)
        h = empty_dummy(k)
        v_new = empty_dummy(v)
        A_ab_inv = empty_dummy(q, torch.float32)
    return o, final_state, cp_h0, gi, ge, A_qk, A_qb, A_ak, qg, kg, ag, bg, w, h, v_new, A_ab_inv


@torch.library.custom_op("fla::chunk_dplr_delta_rule_triton_fwd", mutates_args=())
def _chunk_dplr_delta_rule_triton_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    gk: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    safe_gate: bool,
    chunk_size: int,
    disable_recompute: bool,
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
    return _chunk_dplr_delta_rule_triton_fwd_impl(
        q, k, v, a, b, gk, scale, initial_state, output_final_state,
        cu_seqlens, cu_seqlens_cpu, chunk_indices, safe_gate, chunk_size, disable_recompute,
        cp_group_name, cp_meta, cp_pre_num_ranks_dev, cp_post_num_ranks_dev, save_for_bwd, meta_token,
    )


_chunk_dplr_delta_rule_triton_fwd_op.register_fake(_chunk_dplr_delta_rule_triton_fwd_fake)


@torch.library.custom_op("fla::chunk_dplr_delta_rule_triton_cp_fwd", mutates_args=())
def _chunk_dplr_delta_rule_triton_cp_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    gk: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    safe_gate: bool,
    chunk_size: int,
    disable_recompute: bool,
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
    return _chunk_dplr_delta_rule_triton_fwd_impl(
        q, k, v, a, b, gk, scale, initial_state, output_final_state,
        cu_seqlens, cu_seqlens_cpu, chunk_indices, safe_gate, chunk_size, disable_recompute,
        cp_group_name, cp_meta, cp_pre_num_ranks_dev, cp_post_num_ranks_dev, save_for_bwd, meta_token,
    )


_chunk_dplr_delta_rule_triton_cp_fwd_op.register_fake(_chunk_dplr_delta_rule_triton_fwd_fake)
register_effectful_op(torch.ops.fla.chunk_dplr_delta_rule_triton_cp_fwd.default)


def _chunk_dplr_delta_rule_triton_bwd_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    gk: torch.Tensor,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    gi: torch.Tensor | None,
    ge: torch.Tensor | None,
    A_qk: torch.Tensor | None,
    A_qb: torch.Tensor | None,
    A_ak: torch.Tensor | None,
    qg: torch.Tensor | None,
    kg: torch.Tensor | None,
    ag: torch.Tensor | None,
    bg: torch.Tensor | None,
    w: torch.Tensor | None,
    h: torch.Tensor | None,
    v_new: torch.Tensor | None,
    A_ab_inv: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    scale: float,
    safe_gate: bool,
    chunk_size: int,
    disable_recompute: bool,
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
]:
    with custom_op_ctx(q, cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu, for_backward=True, meta_token=meta_token):
        (
            q,
            k,
            v,
            a,
            b,
            gk,
            initial_state,
            do,
            dht,
            gi,
            ge,
            A_qk,
            A_qb,
            A_ak,
            qg,
            kg,
            ag,
            bg,
            w,
            h,
            v_new,
            A_ab_inv,
            cu_seqlens,
            chunk_indices,
        ) = map(
            make_contiguous,
            (
                q,
                k,
                v,
                a,
                b,
                gk,
                initial_state,
                do,
                dht,
                gi,
                ge,
                A_qk,
                A_qb,
                A_ak,
                qg,
                kg,
                ag,
                bg,
                w,
                h,
                v_new,
                A_ab_inv,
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
        cache = (gi, ge, A_qk, A_qb, A_ak, qg, kg, ag, bg, w, h, v_new, A_ab_inv) if disable_recompute else None
        dq, dk, dv, da, db, dgk, dh0 = _chunk_dplr_bwd_impl(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            gk=gk,
            initial_state=initial_state,
            do=do,
            dht=dht,
            scale=scale,
            chunk_size=chunk_size,
            safe_gate=safe_gate,
            disable_recompute=disable_recompute,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices_eff,
            cp_context=cp_context,
            cache=cache,
        )
        dh0_out = dh0 if dh0 is not None else empty_dummy(q, torch.float32)
        return dq, dk, dv, da, db, dgk, dh0_out


def _chunk_dplr_delta_rule_triton_bwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    gk: torch.Tensor,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    gi: torch.Tensor | None,
    ge: torch.Tensor | None,
    A_qk: torch.Tensor | None,
    A_qb: torch.Tensor | None,
    A_ak: torch.Tensor | None,
    qg: torch.Tensor | None,
    kg: torch.Tensor | None,
    ag: torch.Tensor | None,
    bg: torch.Tensor | None,
    w: torch.Tensor | None,
    h: torch.Tensor | None,
    v_new: torch.Tensor | None,
    A_ab_inv: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    scale: float,
    safe_gate: bool,
    chunk_size: int,
    disable_recompute: bool,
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
]:
    dh0 = (
        torch.empty_like(initial_state, dtype=torch.float32, memory_format=torch.contiguous_format)
        if (initial_state is not None and cp_meta is None)
        else empty_dummy(q, torch.float32)
    )
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty_like(k, memory_format=torch.contiguous_format),
        torch.empty_like(v, memory_format=torch.contiguous_format),
        torch.empty_like(a, memory_format=torch.contiguous_format),
        torch.empty_like(b, memory_format=torch.contiguous_format),
        torch.empty_like(gk, memory_format=torch.contiguous_format),
        dh0,
    )


@torch.library.custom_op("fla::chunk_dplr_delta_rule_triton_bwd", mutates_args=())
def _chunk_dplr_delta_rule_triton_bwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    gk: torch.Tensor,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    gi: torch.Tensor | None,
    ge: torch.Tensor | None,
    A_qk: torch.Tensor | None,
    A_qb: torch.Tensor | None,
    A_ak: torch.Tensor | None,
    qg: torch.Tensor | None,
    kg: torch.Tensor | None,
    ag: torch.Tensor | None,
    bg: torch.Tensor | None,
    w: torch.Tensor | None,
    h: torch.Tensor | None,
    v_new: torch.Tensor | None,
    A_ab_inv: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    scale: float,
    safe_gate: bool,
    chunk_size: int,
    disable_recompute: bool,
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
]:
    return _chunk_dplr_delta_rule_triton_bwd_impl(
        q, k, v, a, b, gk, initial_state, do, dht,
        gi, ge, A_qk, A_qb, A_ak, qg, kg, ag, bg, w, h, v_new, A_ab_inv,
        cu_seqlens, cu_seqlens_cpu, chunk_indices, scale, safe_gate, chunk_size, disable_recompute,
        cp_group_name, cp_meta, cp_pre_num_ranks_dev, cp_post_num_ranks_dev,
        meta_token,
    )


_chunk_dplr_delta_rule_triton_bwd_op.register_fake(_chunk_dplr_delta_rule_triton_bwd_fake)


@torch.library.custom_op("fla::chunk_dplr_delta_rule_triton_cp_bwd", mutates_args=())
def _chunk_dplr_delta_rule_triton_cp_bwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    gk: torch.Tensor,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    gi: torch.Tensor | None,
    ge: torch.Tensor | None,
    A_qk: torch.Tensor | None,
    A_qb: torch.Tensor | None,
    A_ak: torch.Tensor | None,
    qg: torch.Tensor | None,
    kg: torch.Tensor | None,
    ag: torch.Tensor | None,
    bg: torch.Tensor | None,
    w: torch.Tensor | None,
    h: torch.Tensor | None,
    v_new: torch.Tensor | None,
    A_ab_inv: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    scale: float,
    safe_gate: bool,
    chunk_size: int,
    disable_recompute: bool,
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
]:
    return _chunk_dplr_delta_rule_triton_bwd_impl(
        q, k, v, a, b, gk, initial_state, do, dht,
        gi, ge, A_qk, A_qb, A_ak, qg, kg, ag, bg, w, h, v_new, A_ab_inv,
        cu_seqlens, cu_seqlens_cpu, chunk_indices, scale, safe_gate, chunk_size, disable_recompute,
        cp_group_name, cp_meta, cp_pre_num_ranks_dev, cp_post_num_ranks_dev,
        meta_token,
    )


_chunk_dplr_delta_rule_triton_cp_bwd_op.register_fake(_chunk_dplr_delta_rule_triton_bwd_fake)
register_effectful_op(torch.ops.fla.chunk_dplr_delta_rule_triton_cp_bwd.default)


def _chunk_dplr_delta_rule_triton_setup_context(ctx, inputs, output):
    (
        q,
        k,
        v,
        a,
        b,
        gk,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens,
        cu_seqlens_cpu,
        chunk_indices,
        safe_gate,
        chunk_size,
        disable_recompute,
        cp_group_name,
        cp_meta,
        cp_pre_num_ranks_dev,
        cp_post_num_ranks_dev,
        save_for_bwd,
        meta_token,
    ) = inputs
    o, final_state, cp_h0, gi, ge, A_qk, A_qb, A_ak, qg, kg, ag, bg, w, h, v_new, A_ab_inv = output
    non_diff = [cp_h0, gi, ge, A_qk, A_qb, A_ak, qg, kg, ag, bg, w, h, v_new, A_ab_inv]
    if not output_final_state:
        non_diff.append(final_state)
    ctx.mark_non_differentiable(*non_diff)
    ctx.set_materialize_grads(False)
    h0_save = cp_h0 if cp_h0_batch_size(cp_group_name, cp_meta) > 0 else initial_state
    if disable_recompute:
        ctx.save_for_backward(
            q,
            k,
            v,
            a,
            b,
            gk,
            h0_save,
            gi,
            ge,
            A_qk,
            A_qb,
            A_ak,
            qg,
            kg,
            ag,
            bg,
            w,
            h,
            v_new,
            A_ab_inv,
            cu_seqlens,
            cu_seqlens_cpu,
            chunk_indices,
            cp_pre_num_ranks_dev,
            cp_post_num_ranks_dev,
            meta_token,
        )
    else:
        ctx.save_for_backward(
            q,
            k,
            v,
            a,
            b,
            gk,
            h0_save,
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
            cu_seqlens,
            cu_seqlens_cpu,
            chunk_indices,
            cp_pre_num_ranks_dev,
            cp_post_num_ranks_dev,
            meta_token,
        )
    ctx.scale = scale
    ctx.safe_gate = safe_gate
    ctx.chunk_size = chunk_size
    ctx.disable_recompute = disable_recompute
    ctx.cp_group_name = cp_group_name
    ctx.cp_meta = cp_meta
    ctx.has_initial_state = initial_state is not None


def _chunk_dplr_delta_rule_triton_backward(ctx, do, dht, *_unused):
    (
        q,
        k,
        v,
        a,
        b,
        gk,
        initial_state,
        gi,
        ge,
        A_qk,
        A_qb,
        A_ak,
        qg,
        kg,
        ag,
        bg,
        w,
        h,
        v_new,
        A_ab_inv,
        cu_seqlens,
        cu_seqlens_cpu,
        chunk_indices,
        cp_pre_num_ranks_dev,
        cp_post_num_ranks_dev,
        meta_token,
    ) = ctx.saved_tensors
    if do is None:
        do = torch.zeros_like(v, dtype=q.dtype)
    bwd_op = (
        _chunk_dplr_delta_rule_triton_cp_bwd_op
        if ctx.cp_meta is not None
        else _chunk_dplr_delta_rule_triton_bwd_op
    )
    dq, dk, dv, da, db, dgk, dh0 = bwd_op(
        q,
        k,
        v,
        a,
        b,
        gk,
        initial_state,
        do,
        dht,
        gi,
        ge,
        A_qk,
        A_qb,
        A_ak,
        qg,
        kg,
        ag,
        bg,
        w,
        h,
        v_new,
        A_ab_inv,
        cu_seqlens,
        cu_seqlens_cpu,
        chunk_indices,
        ctx.scale,
        ctx.safe_gate,
        ctx.chunk_size,
        ctx.disable_recompute,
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
        da,
        db,
        dgk,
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
    )


_chunk_dplr_delta_rule_triton_fwd_op.register_autograd(
    _chunk_dplr_delta_rule_triton_backward,
    setup_context=_chunk_dplr_delta_rule_triton_setup_context,
)
_chunk_dplr_delta_rule_triton_cp_fwd_op.register_autograd(
    _chunk_dplr_delta_rule_triton_backward,
    setup_context=_chunk_dplr_delta_rule_triton_setup_context,
)


@dispatch
def chunk_dplr_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    gk: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    safe_gate: bool = False,
    chunk_size: int | None = None,
    disable_recompute: bool = False,
    cp_context: FLACPContext | None = None,
    lower_bound: float | None = None,
    chunk_indices: torch.LongTensor | None = None,
    **kwargs,
):
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]`.
        k (torch.Tensor):
            keys of shape `[B, T, H, K]`.
        v (torch.Tensor):
            values of shape `[B, T, H, V]`.
        a (torch.Tensor):
            activations of shape `[B, T, H, K]`.
        b (torch.Tensor):
            betas of shape `[B, T, H, K]`.
        gk (torch.Tensor):
            gk of shape `[B, T, H, K]`. Decay term in log space.
        scale (Optional[float]):
            Scale factor for the attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[torch.Tensor]):
            Initial state of shape `[N, H, K, V]` for `N` input sequences.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final state of shape `[N, H, K, V]`. Default: `False`.
        cu_seqlens (torch.LongTensor):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API.
        cu_seqlens_cpu (torch.LongTensor):
            CPU copy of `cu_seqlens` to avoid unnecessary device synchronization. Default: `None`.
        safe_gate (Optional[bool]):
            Whether the kernel can assume the input gate values `g` are in a safe range.
            When `True`, the kernel can use M=16 TensorCore acceleration.
            The safe range is approximately `[-5, 0)`. Default: `False`.
        chunk_size (Optional[int]):
            Chunk size for the chunked computation. Default: `None`, which means 64
            when `lower_bound` is given and `gate_bound_is_safe(lower_bound, 64)`
            holds, and 16 otherwise.
        disable_recompute (Optional[bool]):
            Whether to disable gradient recomputation in the kernel. Default: `False`.
        cp_context (Optional[FLACPContext]):
            Context parallel context for distributed training across multiple devices.
            When provided, `initial_state` and `output_final_state` are not supported.
            Default: `None`.
        lower_bound (Optional[float]):
            When set, asserts `lower_bound <= gk < 0` (the caller is responsible for
            the guarantee). Licenses the same tensor-core scheme as `safe_gate=True`
            when the bound fits the chunk size. Default: `None`.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, H, V]`.
        final_state (torch.Tensor):
            Final state of shape `[N, H, K, V]` if `output_final_state=True` else `None`.
    """
    if q.dtype == torch.float32:
        warnings.warn(
            """ChunkDeltaRuleFunction does not support float32 on some platforms. Please use bfloat16/float16.
            If you want to use float32, please solve the issue by yourself.""",
            category=RuntimeWarning,
            stacklevel=2,
        )
    if 'head_first' in kwargs:
        raise DeprecationWarning(
            "head_first has been removed. Inputs must be in `[B, T, H, ...]` format.",
        )
    if lower_bound is not None and lower_bound >= 0:
        raise ValueError(f"`lower_bound` must be negative (gk is a log-decay < 0), got {lower_bound}.")
    if cp_context is not None:
        assert initial_state is None, "Initial state is not supported for CP"
        assert output_final_state is False, "Output final state is not supported for CP"
        assert cp_context.cu_seqlens is not None, "cu_seqlens is required for CP"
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
    scale = k.shape[-1] ** -0.5 if scale is None else scale
    if not torch.compiler.is_compiling():
        return ChunkDPLRDeltaRuleFunction.apply(
            q,
            k,
            v,
            a,
            b,
            gk,
            scale,
            initial_state,
            output_final_state,
            cu_seqlens,
            cu_seqlens_cpu,
            safe_gate,
            lower_bound,
            chunk_size,
            disable_recompute,
            cp_context,
            chunk_indices,
        )
    if chunk_size is None:
        if TRITON_ABOVE_3_4_0 and lower_bound is not None and gate_bound_is_safe(lower_bound, 64):
            chunk_size = 64
        else:
            chunk_size = 16
    elif not TRITON_ABOVE_3_4_0:
        warnings.warn(
            "Set chunk_size to 16, to avoid triton compiler erorr. "
            f"original chunk_size {chunk_size}",
            category=RuntimeWarning,
            stacklevel=2,
        )
        chunk_size = 16
    if not safe_gate and lower_bound is not None and gate_bound_is_safe(lower_bound, chunk_size):
        safe_gate = True
    cp_group_name, cp_meta, cp_pre_num_ranks_dev, cp_post_num_ranks_dev = pack_cp_context(cp_context)
    fwd_op = (
        _chunk_dplr_delta_rule_triton_cp_fwd_op
        if cp_meta is not None
        else _chunk_dplr_delta_rule_triton_fwd_op
    )
    o, final_state, *_ = call_contiguous_op(
        fwd_op,
        q,
        k,
        v,
        a,
        b,
        gk,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens,
        cu_seqlens_cpu,
        chunk_indices,
        safe_gate,
        chunk_size,
        disable_recompute,
        cp_group_name,
        cp_meta,
        cp_pre_num_ranks_dev,
        cp_post_num_ranks_dev,
        needs_backward(q, k, v, a, b, gk, initial_state),
        varlen_meta_token(cu_seqlens, cu_seqlens_cpu),
    )
    return o, (final_state if output_final_state else None)
