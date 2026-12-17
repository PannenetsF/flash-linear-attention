# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch

from fla.backends import dispatch
from fla.modules.norm.l2norm import l2norm_bwd, l2norm_fwd
from fla.ops.momentum_delta_rule.naive import recurrent_momentum_delta_rule_ref
from fla.utils import assert_inference_only, autocast_custom_bwd, autocast_custom_fwd, input_guard
from fla.utils.custom_op import call_contiguous_op, custom_op_ctx, empty_dummy, make_contiguous, needs_backward


@torch.library.custom_op("fla::fused_recurrent_momentum_delta_rule_fwd", mutates_args=())
def _fused_recurrent_momentum_delta_rule_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    p: torch.Tensor,
    log_alpha: torch.Tensor,
    log_mu: torch.Tensor,
    beta: torch.Tensor,
    eta: torch.Tensor | None,
    scale: float,
    initial_S: torch.Tensor | None,
    initial_M: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None,
    use_qk_l2norm_in_kernel: bool,
    use_p_times_alpha: bool,
    save_for_bwd: bool,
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
    with custom_op_ctx(q):
        q, k, v, p, log_alpha, log_mu, beta, eta, initial_S, initial_M, cu_seqlens = make_contiguous(
            q, k, v, p, log_alpha, log_mu, beta, eta, initial_S, initial_M, cu_seqlens,
        )
        if cu_seqlens is not None:
            raise NotImplementedError("Variable-length `cu_seqlens` is not yet supported for full momentum PyTorch path.")
        if use_qk_l2norm_in_kernel:
            q_work, q_rstd = l2norm_fwd(q)
            k_work, k_rstd = l2norm_fwd(k)
            p_work, p_rstd = l2norm_fwd(p)
        else:
            q_work, k_work, p_work = q, k, p
            q_rstd, k_rstd, p_rstd = None, None, None
        k_eta = k_work if eta is None else (k_work * eta.unsqueeze(-1)).to(q_work.dtype)
        p_eff = p_work if not use_p_times_alpha else (p_work * log_alpha.exp().unsqueeze(-1)).to(q_work.dtype)
        o, final_state = recurrent_momentum_delta_rule_ref(
            q=q_work, k=k_eta, v=v, p=p_eff, log_alpha=log_alpha, log_mu=log_mu, beta=beta,
            eta=torch.ones_like(beta), scale=scale, initial_S=initial_S, initial_M=initial_M,
            output_final_state=output_final_state,
        )
        o = o.to(q_work.dtype).contiguous()
        final_state_out = final_state.contiguous() if final_state is not None else empty_dummy(q, dtype=torch.float32)
        if use_qk_l2norm_in_kernel and save_for_bwd:
            q_norm_out, k_norm_out, p_norm_out = q_work, k_work, p_work
            q_rstd_out, k_rstd_out, p_rstd_out = q_rstd, k_rstd, p_rstd
        else:
            q_norm_out = empty_dummy(q)
            k_norm_out = empty_dummy(k)
            p_norm_out = empty_dummy(p)
            q_rstd_out = empty_dummy(q, dtype=torch.float32)
            k_rstd_out = empty_dummy(k, dtype=torch.float32)
            p_rstd_out = empty_dummy(p, dtype=torch.float32)
        return o, final_state_out, q_norm_out, k_norm_out, p_norm_out, q_rstd_out, k_rstd_out, p_rstd_out


@_fused_recurrent_momentum_delta_rule_fwd_op.register_fake
def _fused_recurrent_momentum_delta_rule_fwd_fake(
    q, k, v, p, log_alpha, log_mu, beta, eta, scale,
    initial_S, initial_M, output_final_state, cu_seqlens,
    use_qk_l2norm_in_kernel, use_p_times_alpha, save_for_bwd,
):
    B, _T, H, K = k.shape
    V = v.shape[-1]
    o = v.new_empty(v.shape, dtype=q.dtype)
    if output_final_state:
        final_state = q.new_empty(2, B, H, K, V, dtype=torch.float32)
    else:
        final_state = empty_dummy(q, dtype=torch.float32)
    if use_qk_l2norm_in_kernel and save_for_bwd:
        q_norm_out = torch.empty_like(q, memory_format=torch.contiguous_format)
        k_norm_out = torch.empty_like(k, memory_format=torch.contiguous_format)
        p_norm_out = torch.empty_like(p, memory_format=torch.contiguous_format)
        q_rstd_out = q.new_empty(q.shape[:-1], dtype=torch.float32)
        k_rstd_out = k.new_empty(k.shape[:-1], dtype=torch.float32)
        p_rstd_out = p.new_empty(p.shape[:-1], dtype=torch.float32)
    else:
        q_norm_out = empty_dummy(q)
        k_norm_out = empty_dummy(k)
        p_norm_out = empty_dummy(p)
        q_rstd_out = empty_dummy(q, dtype=torch.float32)
        k_rstd_out = empty_dummy(k, dtype=torch.float32)
        p_rstd_out = empty_dummy(p, dtype=torch.float32)
    return o, final_state, q_norm_out, k_norm_out, p_norm_out, q_rstd_out, k_rstd_out, p_rstd_out


@torch.library.custom_op("fla::fused_recurrent_momentum_delta_rule_bwd", mutates_args=())
def _fused_recurrent_momentum_delta_rule_bwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    p: torch.Tensor,
    eta: torch.Tensor | None,
    beta: torch.Tensor,
    log_alpha: torch.Tensor,
    log_mu: torch.Tensor,
    initial_S: torch.Tensor | None,
    initial_M: torch.Tensor | None,
    q_rstd: torch.Tensor | None,
    k_rstd: torch.Tensor | None,
    p_rstd: torch.Tensor | None,
    do: torch.Tensor,
    dst: torch.Tensor | None,
    dmt: torch.Tensor | None,
    scale: float,
    use_qk_l2norm_in_kernel: bool,
    use_p_times_alpha: bool,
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
]:
    with custom_op_ctx(q):
        (
            q, k, v, p, eta, beta, log_alpha, log_mu,
            initial_S, initial_M, q_rstd, k_rstd, p_rstd, do, dst, dmt,
        ) = make_contiguous(
            q, k, v, p, eta, beta, log_alpha, log_mu,
            initial_S, initial_M, q_rstd, k_rstd, p_rstd, do, dst, dmt,
        )
        has_eta = eta is not None
        has_init = initial_S is not None
        state_offset = 8 if has_eta else 7

        def _fwd_fn(*args):
            q_r, k_r, v_r, p_r, log_alpha_r, log_mu_r, beta_r = args[:7]
            eta_r = args[7] if has_eta else None
            init_S_r, init_M_r = args[state_offset:state_offset + 2] if has_init else (None, None)
            k_eta = k_r if eta_r is None else k_r * eta_r.unsqueeze(-1)
            p_eff = p_r if not use_p_times_alpha else p_r * log_alpha_r.exp().unsqueeze(-1)
            o_r, fs_r = recurrent_momentum_delta_rule_ref(
                q=q_r, k=k_eta, v=v_r, p=p_eff, log_alpha=log_alpha_r, log_mu=log_mu_r,
                beta=beta_r, eta=torch.ones_like(beta_r), scale=scale, initial_S=init_S_r,
                initial_M=init_M_r, output_final_state=True,
            )
            return o_r, fs_r[0], fs_r[1]

        primals = (q, k, v, p, log_alpha, log_mu, beta)
        if has_eta:
            primals += (eta,)
        if has_init:
            primals += (initial_S, initial_M)
        primals_out, vjp_fn = torch.func.vjp(_fwd_fn, *primals)
        grads = vjp_fn((
            do,
            torch.zeros_like(primals_out[1]) if dst is None else dst,
            torch.zeros_like(primals_out[2]) if dmt is None else dmt,
        ))
        dq, dk, dv, dp, dlog_alpha, dlog_mu, dbeta = grads[:7]
        deta = grads[7] if has_eta else None
        ds0, dm0 = grads[state_offset:state_offset + 2] if has_init else (None, None)
        if use_qk_l2norm_in_kernel:
            if dq is not None:
                dq = l2norm_bwd(q, q_rstd, dq.contiguous())
            if dk is not None:
                dk = l2norm_bwd(k, k_rstd, dk.contiguous())
            if dp is not None:
                dp = l2norm_bwd(p, p_rstd, dp.contiguous())
        dq = torch.zeros_like(q) if dq is None else dq
        dk = torch.zeros_like(k) if dk is None else dk
        dv = torch.zeros_like(v) if dv is None else dv
        dp = torch.zeros_like(p) if dp is None else dp
        dlog_alpha = torch.zeros_like(log_alpha) if dlog_alpha is None else dlog_alpha
        dlog_mu = torch.zeros_like(log_mu) if dlog_mu is None else dlog_mu
        dbeta = torch.zeros_like(beta) if dbeta is None else dbeta
        deta = empty_dummy(q) if not has_eta else (torch.zeros_like(eta) if deta is None else deta)
        ds0 = empty_dummy(q, dtype=torch.float32) if not has_init else (torch.zeros_like(initial_S) if ds0 is None else ds0)
        dm0 = empty_dummy(q, dtype=torch.float32) if not has_init else (torch.zeros_like(initial_M) if dm0 is None else dm0)
        return tuple(map(make_contiguous, (dq, dk, dv, dp, dlog_alpha, dlog_mu, dbeta, deta, ds0, dm0)))


@_fused_recurrent_momentum_delta_rule_bwd_op.register_fake
def _fused_recurrent_momentum_delta_rule_bwd_fake(
    q, k, v, p, eta, beta, log_alpha, log_mu,
    initial_S, initial_M, q_rstd, k_rstd, p_rstd,
    do, dst, dmt, scale, use_qk_l2norm_in_kernel, use_p_times_alpha,
):
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty_like(k, memory_format=torch.contiguous_format),
        torch.empty_like(v, memory_format=torch.contiguous_format),
        torch.empty_like(p, memory_format=torch.contiguous_format),
        torch.empty_like(log_alpha, memory_format=torch.contiguous_format),
        torch.empty_like(log_mu, memory_format=torch.contiguous_format),
        torch.empty_like(beta, memory_format=torch.contiguous_format),
        torch.empty_like(eta, memory_format=torch.contiguous_format) if eta is not None else empty_dummy(q),
        torch.empty_like(initial_S, memory_format=torch.contiguous_format) if initial_S is not None else empty_dummy(q, dtype=torch.float32),
        torch.empty_like(initial_M, memory_format=torch.contiguous_format) if initial_M is not None else empty_dummy(q, dtype=torch.float32),
    )


def _fused_recurrent_momentum_delta_rule_setup_context(ctx, inputs, output):
    (
        q, k, v, p, log_alpha, log_mu, beta, eta, scale,
        initial_S, initial_M, output_final_state, cu_seqlens,
        use_qk_l2norm_in_kernel, use_p_times_alpha, save_for_bwd,
    ) = inputs
    o, final_state, q_norm, k_norm, p_norm, q_rstd, k_rstd, p_rstd = output
    ctx.set_materialize_grads(False)
    non_diff = [q_norm, k_norm, p_norm, q_rstd, k_rstd, p_rstd]
    if not output_final_state:
        non_diff.append(final_state)
    ctx.mark_non_differentiable(*non_diff)
    q_for_bwd = q_norm if use_qk_l2norm_in_kernel else q
    k_for_bwd = k_norm if use_qk_l2norm_in_kernel else k
    p_for_bwd = p_norm if use_qk_l2norm_in_kernel else p
    ctx.save_for_backward(
        q_for_bwd, k_for_bwd, v, p_for_bwd, eta, beta, log_alpha, log_mu,
        initial_S, initial_M,
        q_rstd if use_qk_l2norm_in_kernel else None,
        k_rstd if use_qk_l2norm_in_kernel else None,
        p_rstd if use_qk_l2norm_in_kernel else None,
    )
    ctx.scale = scale
    ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
    ctx.use_p_times_alpha = use_p_times_alpha
    ctx.output_final_state = output_final_state
    ctx.has_eta = eta is not None
    ctx.has_initial_state = initial_S is not None


def _fused_recurrent_momentum_delta_rule_backward(ctx, do, dfinal_state, *_unused):
    (
        q, k, v, p, eta, beta, log_alpha, log_mu,
        initial_S, initial_M, q_rstd, k_rstd, p_rstd,
    ) = ctx.saved_tensors
    if do is None:
        do = torch.zeros_like(v, dtype=q.dtype)
    if ctx.output_final_state and dfinal_state is not None:
        dst, dmt = dfinal_state[0], dfinal_state[1]
    else:
        dst, dmt = None, None
    dq, dk, dv, dp, dlog_alpha, dlog_mu, dbeta, deta, ds0, dm0 = _fused_recurrent_momentum_delta_rule_bwd_op(
        q, k, v, p, eta, beta, log_alpha, log_mu,
        initial_S, initial_M, q_rstd, k_rstd, p_rstd,
        do, dst, dmt, ctx.scale, ctx.use_qk_l2norm_in_kernel, ctx.use_p_times_alpha,
    )
    return (
        dq,
        dk,
        dv,
        dp,
        dlog_alpha,
        dlog_mu,
        dbeta,
        deta if ctx.has_eta else None,
        None,
        ds0 if ctx.has_initial_state else None,
        dm0 if ctx.has_initial_state else None,
        None,
        None,
        None,
        None,
        None,
    )


_fused_recurrent_momentum_delta_rule_fwd_op.register_autograd(
    _fused_recurrent_momentum_delta_rule_backward,
    setup_context=_fused_recurrent_momentum_delta_rule_setup_context,
)


class FusedRecurrentMomentumDeltaRuleFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(ctx, q, k, v, p, log_alpha, log_mu, beta, eta, scale, initial_S, initial_M, output_final_state, cu_seqlens, use_qk_l2norm_in_kernel, use_p_times_alpha):
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)
            p, p_rstd = l2norm_fwd(p)
        else:
            q_rstd, k_rstd, p_rstd = None, None, None
        if cu_seqlens is not None:
            raise NotImplementedError("Variable-length `cu_seqlens` is not yet supported for full momentum PyTorch path.")
        k_eta = (k * eta.unsqueeze(-1)).to(q.dtype)
        p_eff = p if not use_p_times_alpha else (p * log_alpha.exp().unsqueeze(-1)).to(q.dtype)
        o, final_state = recurrent_momentum_delta_rule_ref(
            q=q, k=k_eta, v=v, p=p_eff, log_alpha=log_alpha, log_mu=log_mu, beta=beta,
            eta=torch.ones_like(beta), scale=scale, initial_S=initial_S, initial_M=initial_M,
            output_final_state=output_final_state,
        )
        ctx.save_for_backward(
            q, k, v, p, eta, beta, log_alpha, log_mu, initial_S, initial_M, cu_seqlens, q_rstd, k_rstd, p_rstd,
        )
        ctx.scale = scale
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.use_p_times_alpha = use_p_times_alpha
        final_S, final_M = (final_state[0], final_state[1]) if final_state is not None else (None, None)
        return o.to(q.dtype), final_S, final_M

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do, dst, dmt):
        q, k, v, p, eta, beta, log_alpha, log_mu, initial_S, initial_M, cu_seqlens, q_rstd, k_rstd, p_rstd = ctx.saved_tensors
        with torch.enable_grad():
            q_r, k_r, v_r, p_r = [x.detach().requires_grad_(True) for x in (q, k, v, p)]
            log_alpha_r = log_alpha.detach().requires_grad_(True)
            log_mu_r = log_mu.detach().requires_grad_(True)
            beta_r = beta.detach().requires_grad_(True)
            eta_r = eta.detach().requires_grad_(True) if eta is not None else None
            k_eta = k_r if eta_r is None else k_r * eta_r.unsqueeze(-1)
            p_eff = p_r if not ctx.use_p_times_alpha else p_r * log_alpha_r.exp().unsqueeze(-1)
            initial_S_r = initial_S.detach().requires_grad_(True) if initial_S is not None else None
            initial_M_r = initial_M.detach().requires_grad_(True) if initial_M is not None else None
            o, final_state = recurrent_momentum_delta_rule_ref(
                q=q_r, k=k_eta, v=v_r, p=p_eff, log_alpha=log_alpha_r, log_mu=log_mu_r,
                beta=beta_r, eta=torch.ones_like(beta_r), scale=ctx.scale, initial_S=initial_S_r,
                initial_M=initial_M_r, output_final_state=True,
            )
            inputs = (q_r, k_r, v_r, p_r, log_alpha_r, log_mu_r, beta_r)
            if eta_r is not None:
                inputs += (eta_r,)
            if initial_S_r is not None:
                inputs += (initial_S_r, initial_M_r)
            grads = torch.autograd.grad(
                (o, final_state[0], final_state[1]), inputs,
                grad_outputs=(
                    do,
                    torch.zeros_like(final_state[0]) if dst is None else dst,
                    torch.zeros_like(final_state[1]) if dmt is None else dmt,
                ),
                allow_unused=True,
            )
        dq, dk, dv, dp, dlog_alpha, dlog_mu, dbeta = grads[:7]
        deta = grads[7] if eta is not None else None
        state_offset = 8 if eta is not None else 7
        ds0, dm0 = grads[state_offset:state_offset + 2] if initial_S is not None else (None, None)
        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq.contiguous())
            dk = l2norm_bwd(k, k_rstd, dk.contiguous())
            dp = l2norm_bwd(p, p_rstd, dp.contiguous())
        return dq, dk, dv, dp, dlog_alpha, dlog_mu, dbeta, deta, None, ds0, dm0, None, None, None, None


@dispatch('momentum_delta_rule')
def fused_recurrent_momentum_delta_rule(q, k, v, log_alpha, log_mu, p=None, beta=None, eta=None, scale=None, initial_state=None, output_final_state=False, cu_seqlens=None, use_qk_l2norm_in_kernel=True, use_p_times_alpha=True, inplace_final_state=False, out=None):
    """When `out=` or `inplace_final_state=True` (inference-only), results are copied into the caller buffers."""
    scale = k.shape[-1] ** -0.5 if scale is None else scale
    beta = torch.ones_like(q[..., 0]) if beta is None else beta
    eta = torch.ones_like(q[..., 0]) if eta is None else eta
    p = k if p is None else p
    initial_S, initial_M = (initial_state[0], initial_state[1]) if initial_state is not None else (None, None)
    if cu_seqlens is not None:
        raise NotImplementedError("Variable-length `cu_seqlens` is not yet supported for full momentum PyTorch path.")
    if out is not None or inplace_final_state:
        assert_inference_only(q, k, v, p, log_alpha, log_mu, beta, eta, initial_S, initial_M)
    if inplace_final_state:
        assert initial_state is not None, "inplace_final_state=True requires an initial_state"
    if not torch.compiler.is_compiling():
        o, final_S, final_M = FusedRecurrentMomentumDeltaRuleFunction.apply(
            q, k, v, p, log_alpha, log_mu, beta, eta, scale, initial_S, initial_M,
            output_final_state or inplace_final_state, cu_seqlens, use_qk_l2norm_in_kernel, use_p_times_alpha,
        )
        final_state_packed = None
    else:
        want_final_state = bool(output_final_state or inplace_final_state)
        save_for_bwd = needs_backward(q, k, v, p, log_alpha, log_mu, beta, eta, initial_S, initial_M)
        o, final_state_packed, *_ = call_contiguous_op(
            _fused_recurrent_momentum_delta_rule_fwd_op,
            q, k, v, p, log_alpha, log_mu, beta, eta, float(scale), initial_S, initial_M,
            want_final_state, cu_seqlens, bool(use_qk_l2norm_in_kernel), bool(use_p_times_alpha),
            save_for_bwd,
        )
        final_S = final_state_packed[0] if want_final_state else None
        final_M = final_state_packed[1] if want_final_state else None
    if out is not None:
        assert out.shape == v.shape
        o = out.copy_(o)
    if inplace_final_state:
        initial_state[0].copy_(final_S)
        initial_state[1].copy_(final_M)
        final_state = initial_state
    elif not output_final_state:
        final_state = None
    elif final_state_packed is not None:
        final_state = final_state_packed
    else:
        final_state = torch.stack([final_S, final_M], dim=0)
    return o, final_state
