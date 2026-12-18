# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch

from fla.modules.norm.l2norm import l2norm_bwd, l2norm_fwd
from fla.ops.gated_oja_rule.chunk_h import chunk_oja_bwd_dhu, chunk_oja_bwd_dvwg_h, chunk_oja_fwd_h
from fla.ops.gated_oja_rule.chunk_kkt import chunk_scaled_dot_kkt_bwd_gk, chunk_scaled_dot_kkt_fwd
from fla.ops.gated_oja_rule.chunk_o import (
    chunk_oja_bwd_dA,
    chunk_oja_bwd_dqk,
    chunk_oja_bwd_dv_o,
    chunk_oja_fwd_o,
)
from fla.ops.gated_oja_rule.wy_fast import prepare_wy_repr_bwd, recompute_w_u_fwd
from fla.ops.utils import chunk_local_cumsum, solve_tril
from fla.ops.utils.index import prepare_chunk_indices
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard
from fla.utils.custom_op import (
    call_contiguous_op,
    custom_op_ctx,
    empty_dummy,
    make_contiguous,
    needs_backward,
    varlen_meta_token,
)


def chunk_oja_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gv: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    output_final_state: bool,
    g_cumsum: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
):
    if g_cumsum:
        gv = chunk_local_cumsum(gv, chunk_size=chunk_size, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)
    A = chunk_scaled_dot_kkt_fwd(
        k=v,
        gk=gv,
        beta=beta,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
        output_dtype=torch.float32
    )
    A = solve_tril(
        A=A,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        output_dtype=k.dtype
    )
    w, u, vg = recompute_w_u_fwd(
        k=k,
        v=v,
        beta=beta,
        A=A,
        gv=gv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    h, k_new, final_state = chunk_oja_fwd_h(
        v=vg,
        w=w,
        u=u,
        gv=gv,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )
    _, o = chunk_oja_fwd_o(
        q=q,
        k=k_new,
        v=v,
        h=h,
        gv=gv,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )
    return gv, o, A, final_state


def chunk_oja_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gv: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    o: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    do: torch.Tensor,
    dht: torch.Tensor,
    dgk: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
):
    w, u, vg = recompute_w_u_fwd(
        k=k,
        v=v,
        beta=beta,
        A=A,
        gv=gv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )

    h, k_new, _ = chunk_oja_fwd_h(
        v=vg,
        w=w,
        u=u,
        gv=gv,
        initial_state=initial_state,
        output_final_state=False,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )

    dAqk = chunk_oja_bwd_dA(
        v=v,
        gv=gv,
        do=do,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )

    Aqk, dq, dk_new = chunk_oja_bwd_dqk(
        q=q,
        k=k_new,
        h=h,
        gv=gv,
        dA=dAqk,
        do=do,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )

    dh, dh0, dk_new = chunk_oja_bwd_dhu(
        q=q,
        vg=vg,
        w=w,
        gv=gv,
        h0=initial_state,
        dht=dht,
        do=do,
        dk=dk_new,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        states_in_fp32=False,
        chunk_size=chunk_size,
    )

    dv, dw, dgv_last = chunk_oja_bwd_dvwg_h(
        k=k_new,
        v=v,
        gv=gv,
        h=h,
        dh=dh,
        dk=dk_new,
        dgk=dgk,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )

    dv, dgv1 = chunk_oja_bwd_dv_o(
        v=v,
        gv=gv,
        o=o,
        A=Aqk,
        dv=dv,
        do=do,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )

    dk, dv1, db, dgv2, dAvv = prepare_wy_repr_bwd(
        k=k,
        v=v,
        beta=beta,
        gv=gv,
        A=A,
        dw=dw,
        du=dk_new,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )

    dv2, dgv3, db2 = chunk_scaled_dot_kkt_bwd_gk(
        k=v,
        g=gv,
        beta=beta,
        dA=dAvv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )

    dv = dv.add_(dv1).add_(dv2)
    db = db.add_(db2)
    dgv = dgv_last.add_(chunk_local_cumsum(
        dgv1.add_(dgv2).add_(dgv3), chunk_size=chunk_size, reverse=True, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices
    ))
    return dq, dk, dv, db, dgv, dh0


class ChunkOJAFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gv: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor,
        output_final_state: bool,
        cu_seqlens: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None,
        use_q_l2norm: bool = False,
        use_k_l2norm: bool = False,
        chunk_size: int = 64,
    ):
        q_rstd, k_rstd = None, None
        if use_q_l2norm:
            q, q_rstd = l2norm_fwd(q)
        if use_k_l2norm:
            k, k_rstd = l2norm_fwd(k)

        chunk_indices = prepare_chunk_indices(
            cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu) if cu_seqlens is not None else None
        gv, o, A, final_state = chunk_oja_fwd(
            q=q,
            k=k,
            v=v,
            gv=gv,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
        )
        ctx.save_for_backward(q, q_rstd, k, k_rstd, v, gv, beta, A, o, initial_state, cu_seqlens, chunk_indices)
        ctx.scale = scale
        ctx.chunk_size = chunk_size
        ctx.use_q_l2norm = use_q_l2norm
        ctx.use_k_l2norm = use_k_l2norm
        return o.to(q.dtype), final_state

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(
        ctx,
        do: torch.Tensor,
        dht: torch.Tensor
    ):
        q, q_rstd, k, k_rstd, v, gv, beta, A, o, initial_state, cu_seqlens, chunk_indices = ctx.saved_tensors
        dq, dk, dv, db, dg, dh0 = chunk_oja_bwd(
            q=q,
            k=k,
            v=v,
            gv=gv,
            beta=beta,
            A=A,
            o=o,
            scale=ctx.scale,
            initial_state=initial_state,
            do=do,
            dht=dht,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=ctx.chunk_size,
        )

        if ctx.use_q_l2norm:
            dq = l2norm_bwd(q, q_rstd, dq)
        if ctx.use_k_l2norm:
            dk = l2norm_bwd(k, k_rstd, dk)
        return dq.to(q), dk.to(k), dv.to(v), dg.to(gv), db.to(beta), None, dh0, None, None, None, None, None, None


@torch.library.custom_op("fla::chunk_gated_oja_rule_fwd", mutates_args=())
def _chunk_gated_oja_rule_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gv: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    use_q_l2norm: bool,
    use_k_l2norm: bool,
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
]:
    with custom_op_ctx(q, meta_token=meta_token, cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu, save_for_bwd=save_for_bwd):
        q, k, v, gv, beta, initial_state, cu_seqlens = map(
            make_contiguous,
            (q, k, v, gv, beta, initial_state, cu_seqlens),
        )
        q_rstd, k_rstd = None, None
        q_norm, k_norm = q, k
        if use_q_l2norm:
            q_norm, q_rstd = l2norm_fwd(q)
        if use_k_l2norm:
            k_norm, k_rstd = l2norm_fwd(k)

        chunk_indices = (
            prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
            if cu_seqlens is not None
            else None
        )
        gv_cumsum, o, A, final_state = chunk_oja_fwd(
            q=q_norm,
            k=k_norm,
            v=v,
            gv=gv,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
        )
        o = o.to(q.dtype)
        final_state_out = final_state if final_state is not None else empty_dummy(q, torch.float32)
        if save_for_bwd:
            gv_out = gv_cumsum
            A_out = A
            q_norm_out = q_norm if use_q_l2norm else empty_dummy(q)
            q_rstd_out = q_rstd if q_rstd is not None else empty_dummy(q, torch.float32)
            k_norm_out = k_norm if use_k_l2norm else empty_dummy(k)
            k_rstd_out = k_rstd if k_rstd is not None else empty_dummy(k, torch.float32)
        else:
            gv_out = empty_dummy(gv, torch.float32)
            A_out = empty_dummy(k)
            q_norm_out = empty_dummy(q)
            q_rstd_out = empty_dummy(q, torch.float32)
            k_norm_out = empty_dummy(k)
            k_rstd_out = empty_dummy(k, torch.float32)
        return o, final_state_out, gv_out, A_out, q_norm_out, q_rstd_out, k_norm_out, k_rstd_out


@_chunk_gated_oja_rule_fwd_op.register_fake
def _chunk_gated_oja_rule_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gv: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    use_q_l2norm: bool,
    use_k_l2norm: bool,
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
    if save_for_bwd:
        gv_out = torch.empty_like(gv, dtype=torch.float32, memory_format=torch.contiguous_format)
        A = k.new_empty(B, T, H, chunk_size)
        q_norm = torch.empty_like(q, memory_format=torch.contiguous_format) if use_q_l2norm else empty_dummy(q)
        q_rstd = q.new_empty(q.shape[:-1], dtype=torch.float32) if use_q_l2norm else empty_dummy(q, torch.float32)
        k_norm = torch.empty_like(k, memory_format=torch.contiguous_format) if use_k_l2norm else empty_dummy(k)
        k_rstd = k.new_empty(k.shape[:-1], dtype=torch.float32) if use_k_l2norm else empty_dummy(k, torch.float32)
    else:
        gv_out = empty_dummy(gv, torch.float32)
        A = empty_dummy(k)
        q_norm = empty_dummy(q)
        q_rstd = empty_dummy(q, torch.float32)
        k_norm = empty_dummy(k)
        k_rstd = empty_dummy(k, torch.float32)
    return o, final_state, gv_out, A, q_norm, q_rstd, k_norm, k_rstd


@torch.library.custom_op("fla::chunk_gated_oja_rule_bwd", mutates_args=())
def _chunk_gated_oja_rule_bwd_op(
    q: torch.Tensor,
    q_rstd: torch.Tensor | None,
    k: torch.Tensor,
    k_rstd: torch.Tensor | None,
    v: torch.Tensor,
    gv: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    o: torch.Tensor,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    scale: float,
    use_q_l2norm: bool,
    use_k_l2norm: bool,
    chunk_size: int,
    meta_token: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    with custom_op_ctx(q, cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu, for_backward=True, meta_token=meta_token):
        q, q_rstd, k, k_rstd, v, gv, beta, A, o, initial_state, do, dht, cu_seqlens = map(
            make_contiguous,
            (q, q_rstd, k, k_rstd, v, gv, beta, A, o, initial_state, do, dht, cu_seqlens),
        )
        chunk_indices = (
            prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
            if cu_seqlens is not None
            else None
        )
        dq, dk, dv, db, dg, dh0 = chunk_oja_bwd(
            q=q,
            k=k,
            v=v,
            gv=gv,
            beta=beta,
            A=A,
            o=o,
            scale=scale,
            initial_state=initial_state,
            do=do,
            dht=dht,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
        )
        if use_q_l2norm:
            dq = l2norm_bwd(q, q_rstd, dq)
        if use_k_l2norm:
            dk = l2norm_bwd(k, k_rstd, dk)
        dh0_out = dh0 if dh0 is not None else empty_dummy(q, torch.float32)
        return dq.to(q), dk.to(k), dv.to(v), dg.to(gv), db.to(beta), dh0_out


@_chunk_gated_oja_rule_bwd_op.register_fake
def _chunk_gated_oja_rule_bwd_fake(
    q: torch.Tensor,
    q_rstd: torch.Tensor | None,
    k: torch.Tensor,
    k_rstd: torch.Tensor | None,
    v: torch.Tensor,
    gv: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    o: torch.Tensor,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    scale: float,
    use_q_l2norm: bool,
    use_k_l2norm: bool,
    chunk_size: int,
    meta_token: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dh0 = (
        torch.empty_like(initial_state, dtype=torch.float32, memory_format=torch.contiguous_format)
        if initial_state is not None
        else empty_dummy(q, torch.float32)
    )
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty_like(k, memory_format=torch.contiguous_format),
        torch.empty_like(v, memory_format=torch.contiguous_format),
        torch.empty_like(gv, memory_format=torch.contiguous_format),
        torch.empty_like(beta, memory_format=torch.contiguous_format),
        dh0,
    )


def _chunk_gated_oja_rule_setup_context(ctx, inputs, output):
    (
        q,
        k,
        v,
        gv_raw,
        beta,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens,
        cu_seqlens_cpu,
        use_q_l2norm,
        use_k_l2norm,
        chunk_size,
        save_for_bwd,
        meta_token,
    ) = inputs
    o, final_state, gv_cumsum, A, q_norm, q_rstd, k_norm, k_rstd = output
    non_diff = [gv_cumsum, A, q_norm, q_rstd, k_norm, k_rstd]
    if not output_final_state:
        non_diff.append(final_state)
    ctx.mark_non_differentiable(*non_diff)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(
        q_norm if use_q_l2norm else q,
        q_rstd if use_q_l2norm else None,
        k_norm if use_k_l2norm else k,
        k_rstd if use_k_l2norm else None,
        v,
        gv_cumsum,
        beta,
        A,
        o,
        initial_state,
        cu_seqlens,
        cu_seqlens_cpu,
        meta_token,
    )
    ctx.scale = scale
    ctx.use_q_l2norm = use_q_l2norm
    ctx.use_k_l2norm = use_k_l2norm
    ctx.chunk_size = chunk_size
    ctx.has_initial_state = initial_state is not None
    ctx.gv_raw_dtype = gv_raw.dtype


def _chunk_gated_oja_rule_backward(ctx, do, dht, *_unused):
    q, q_rstd, k, k_rstd, v, gv, beta, A, o, initial_state, cu_seqlens, cu_seqlens_cpu, meta_token = ctx.saved_tensors
    if do is None:
        do = torch.zeros_like(o)
    dq, dk, dv, dg, db, dh0 = _chunk_gated_oja_rule_bwd_op(
        q,
        q_rstd,
        k,
        k_rstd,
        v,
        gv,
        beta,
        A,
        o,
        initial_state,
        do,
        dht,
        cu_seqlens,
        cu_seqlens_cpu,
        ctx.scale,
        ctx.use_q_l2norm,
        ctx.use_k_l2norm,
        ctx.chunk_size,
        meta_token,
    )
    return (
        dq,
        dk,
        dv,
        dg.to(ctx.gv_raw_dtype),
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
        None,
    )


_chunk_gated_oja_rule_fwd_op.register_autograd(
    _chunk_gated_oja_rule_backward,
    setup_context=_chunk_gated_oja_rule_setup_context,
)


def chunk_gated_oja_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gv: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_q_l2norm: bool = False,
    use_k_l2norm: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    **kwargs,
):
    if 'head_first' in kwargs:
        raise DeprecationWarning(
            "head_first has been removed. Inputs must be in `[B, T, H, ...]` format.",
        )
    if 'use_qk_l2norm_in_kernel' in kwargs and (not use_q_l2norm and not use_k_l2norm):
        use_q_l2norm = True
        use_k_l2norm = True

    chunk_size = kwargs.pop('chunk_size', 64)
    if chunk_size not in (16, 32, 64):
        raise ValueError(f"`chunk_size` must be 16, 32, or 64, got {chunk_size}.")
    # the chunk kernels index every input with the q/k head count, so more value heads than q/k heads
    # would be read with the wrong strides; `fused_recurrent_gated_oja_rule` supports GVA (HV > H)
    if v.shape[2] != q.shape[2]:
        raise ValueError(
            f"chunk_gated_oja_rule does not support GVA: got H={q.shape[2]} q/k heads but HV={v.shape[2]} v heads. "
            "Use `fused_recurrent_gated_oja_rule` for HV > H.",
        )

    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                f"Please flatten variable-length inputs before processing."
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}."
            )
    if scale is None:
        scale = k.shape[-1] ** -0.5
    if not torch.compiler.is_compiling():
        return ChunkOJAFunction.apply(
            q,
            k,
            v,
            gv,
            beta,
            scale,
            initial_state,
            output_final_state,
            cu_seqlens,
            cu_seqlens_cpu,
            use_q_l2norm,
            use_k_l2norm,
            chunk_size,
        )
    o, final_state, *_ = call_contiguous_op(
        _chunk_gated_oja_rule_fwd_op,
        q,
        k,
        v,
        gv,
        beta,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens,
        cu_seqlens_cpu,
        use_q_l2norm,
        use_k_l2norm,
        chunk_size,
        needs_backward(q, k, v, gv, beta, initial_state),
        varlen_meta_token(cu_seqlens, cu_seqlens_cpu),
    )
    return o, (final_state if output_final_state else None)
