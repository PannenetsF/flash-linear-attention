# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import ast
import os
import socket
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _init_gloo_worker(rank: int, world_size: int, port: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)


def _gloo_send_recv_slice_worker(rank: int, world_size: int, port: int, reverse: bool):
    from fla.ops.cp.comm import send_recv

    _init_gloo_worker(rank, world_size, port)
    try:
        group = dist.new_group(ranks=list(range(world_size)))
        x_base = torch.arange(6, dtype=torch.float32).reshape(3, 2) + (rank + 1) * 10.0

        def fn(x):
            x_out, recv = send_recv(x, group=group, length=1, dim=0, reverse=reverse)
            # One rank discards recv completely; AOT DCE must still keep the collective.
            if (rank == 0 and not reverse) or (rank == world_size - 1 and reverse):
                return x_out.sum() * 2.0
            return x_out.sum() * 2.0 + recv.sum() * 7.0

        x_eager = x_base.clone().requires_grad_(True)
        loss_eager = fn(x_eager)
        loss_eager.backward()

        compiled_fn = torch.compile(fn, backend="aot_eager", fullgraph=True)
        x_comp = x_base.clone().requires_grad_(True)
        loss_comp = compiled_fn(x_comp)
        loss_comp.backward()

        torch.testing.assert_close(loss_comp, loss_eager)
        torch.testing.assert_close(x_comp.grad, x_eager.grad)
    finally:
        dist.destroy_process_group()


def _gloo_send_recv_zigzag_worker(rank: int, world_size: int, port: int, reverse: bool):
    from fla.ops.cp.comm import send_recv_zigzag

    _init_gloo_worker(rank, world_size, port)
    try:
        group = dist.new_group(ranks=list(range(world_size)))
        x_base = torch.arange(16, dtype=torch.float32).reshape(4, 2, 2) + (rank + 1) * 5.0

        def fn(x):
            x_out, front_recv, back_recv = send_recv_zigzag(
                x, group=group, length=1, dim=0, reverse=reverse,
            )
            return x_out.sum() * 1.5 + front_recv.sum() * 3.0 + back_recv.sum() * 5.0

        x_eager = x_base.clone().requires_grad_(True)
        loss_eager = fn(x_eager)
        loss_eager.backward()

        compiled_fn = torch.compile(fn, backend="aot_eager", fullgraph=True)
        x_comp = x_base.clone().requires_grad_(True)
        loss_comp = compiled_fn(x_comp)
        loss_comp.backward()

        torch.testing.assert_close(loss_comp, loss_eager)
        torch.testing.assert_close(x_comp.grad, x_eager.grad)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("reverse", [False, True])
def test_cp_send_recv_slice_compile_no_dce(reverse: bool):
    if not dist.is_gloo_available():
        pytest.skip("Gloo backend not available")
    port = _find_free_port()
    mp.spawn(_gloo_send_recv_slice_worker, args=(2, port, reverse), nprocs=2, join=True)


@pytest.mark.parametrize("reverse", [False, True])
def test_cp_send_recv_zigzag_3ranks_compile_no_aliasing(reverse: bool):
    if not dist.is_gloo_available():
        pytest.skip("Gloo backend not available")
    port = _find_free_port()
    mp.spawn(_gloo_send_recv_zigzag_worker, args=(3, port, reverse), nprocs=3, join=True)


@pytest.mark.parametrize("fn_name", ["chunk", "fused_recurrent"])
@pytest.mark.parametrize("output_final_state", [False, True])
@pytest.mark.parametrize("loss_mode", ["o", "ht"])
def test_momentum_delta_rule_compile_training(fn_name: str, output_final_state: bool, loss_mode: str):
    if loss_mode == "ht" and not output_final_state:
        pytest.skip("ht loss requires output_final_state=True")

    from fla.ops.momentum_delta_rule import (
        chunk_momentum_delta_rule,
        fused_recurrent_momentum_delta_rule,
    )

    op = chunk_momentum_delta_rule if fn_name == "chunk" else fused_recurrent_momentum_delta_rule
    torch.manual_seed(0)
    B, T, H, K, V = 1, 8, 2, 4, 4
    q_base = (torch.randn(B, T, H, K) * 0.2).to(torch.bfloat16)
    k_base = (torch.randn(B, T, H, K) * 0.2).to(torch.bfloat16)
    v_base = (torch.randn(B, T, H, V) * 0.2).to(torch.bfloat16)
    p_base = (torch.randn(B, T, H, K) * 0.2).to(torch.bfloat16)
    log_alpha_base = (-torch.rand(B, T, H) - 0.1).to(torch.bfloat16)
    log_mu_base = (-torch.rand(B, T, H) - 0.1).to(torch.bfloat16)

    def run_fn(q, k, v, p, log_alpha, log_mu):
        o, ht = op(
            q, k, v, log_alpha, log_mu, p=p,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=False,
        )
        if loss_mode == "ht":
            return ht.sum()
        if output_final_state:
            return o.sum() + ht.sum() * 0.5
        return o.sum()

    eager_inputs = [
        t.clone().requires_grad_(True)
        for t in (q_base, k_base, v_base, p_base, log_alpha_base, log_mu_base)
    ]
    loss_eager = run_fn(*eager_inputs)
    loss_eager.backward()

    compiled_fn = torch.compile(run_fn, backend="aot_eager", fullgraph=True)
    comp_inputs = [
        t.clone().requires_grad_(True)
        for t in (q_base, k_base, v_base, p_base, log_alpha_base, log_mu_base)
    ]
    loss_comp = compiled_fn(*comp_inputs)
    loss_comp.backward()

    torch.testing.assert_close(loss_comp, loss_eager, rtol=1e-2, atol=1e-2)
    for t_c, t_e in zip(comp_inputs, eager_inputs):
        torch.testing.assert_close(t_c.grad, t_e.grad, rtol=1e-2, atol=1e-2)


def test_fused_linear_cross_entropy_compile_fp16_gradscaler_and_autocast(monkeypatch):
    import fla.modules.fused_linear_cross_entropy.ops as flce_ops

    def cpu_flce_fwd(
        x, target, weight, bias=None, ignore_index=-100, label_smoothing=0.0,
        logit_scale=1.0, logit_softcapping=None, num_chunks=8, reduction="mean",
        use_l2warp=False, l2_penalty_factor=1e-4, accumulate_grad_in_fp32=True,
        process_group=None,
    ):
        logits = F.linear(x, weight, bias) * logit_scale
        logits_f32 = logits.float()
        loss = F.cross_entropy(
            logits_f32, target, ignore_index=ignore_index,
            reduction=reduction, label_smoothing=label_smoothing,
        )
        probs = torch.softmax(logits_f32, dim=-1)
        one_hot = F.one_hot(target, num_classes=logits_f32.shape[-1]).float()
        scale = 1.0 / target.numel() if reduction == "mean" else 1.0
        dlogits = (probs - one_hot) * (logit_scale * scale)
        dx = (dlogits @ weight.float()).to(x.dtype)
        dw = (dlogits.t() @ x.float()).to(weight.dtype)
        db = dlogits.sum(dim=0).to(bias.dtype) if bias is not None else None
        return loss, dx, dw, db

    monkeypatch.setattr(flce_ops, "fused_linear_cross_entropy_fwd", cpu_flce_fwd)

    # 1. FP16 GradScaler backward: scaling by 65536.0 in FP32 must not overflow to inf.
    torch.manual_seed(0)
    x_fp16 = torch.randn(4, 8, dtype=torch.float16, requires_grad=True)
    w_fp16 = torch.randn(6, 8, dtype=torch.float16, requires_grad=True)
    b_fp16 = torch.randn(6, dtype=torch.float16, requires_grad=True)
    target = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    def scaled_loss_fn(x, w, b, t):
        return flce_ops.fused_linear_cross_entropy_loss(x, t, w, b) * 65536.0

    compiled_scaled = torch.compile(scaled_loss_fn, backend="aot_eager", fullgraph=True)
    loss = compiled_scaled(x_fp16, w_fp16, b_fp16, target)
    loss.backward()
    assert torch.isfinite(x_fp16.grad).all()
    assert torch.isfinite(w_fp16.grad).all()
    assert torch.isfinite(b_fp16.grad).all()

    # 2. BF16 x + FP32 weight under CPU autocast (both outside and inside torch.compile).
    def autocast_inner(x, w, b, t):
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            return flce_ops.fused_linear_cross_entropy_loss(x, t, w, b)

    def plain_loss(x, w, b, t):
        return flce_ops.fused_linear_cross_entropy_loss(x, t, w, b)

    for mode in ("inner", "outer"):
        x_bf16 = torch.randn(4, 8, dtype=torch.bfloat16, requires_grad=True)
        w_fp32 = torch.randn(6, 8, dtype=torch.float32, requires_grad=True)
        b_fp32 = torch.randn(6, dtype=torch.float32, requires_grad=True)
        if mode == "inner":
            out = torch.compile(autocast_inner, backend="aot_eager", fullgraph=True)(
                x_bf16, w_fp32, b_fp32, target,
            )
        else:
            compiled_plain = torch.compile(plain_loss, backend="aot_eager", fullgraph=True)
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                out = compiled_plain(x_bf16, w_fp32, b_fp32, target)
        out.backward()
        assert torch.isfinite(x_bf16.grad).all()
        assert torch.isfinite(w_fp32.grad).all()
        assert torch.isfinite(b_fp32.grad).all()


@pytest.mark.parametrize("op_kind", ["gdn", "kda"])
def test_compile_backward_ht_only_with_none_do(monkeypatch, op_kind: str):
    """Differentiating only final_state passes do=None under set_materialize_grads(False)."""
    if op_kind == "gdn":
        import fla.ops.gated_delta_rule.chunk as mod

        def fake_fwd(q, k, v, g, beta, scale, initial_state, output_final_state, **kw):
            B, T, HV, V = v.shape
            K = q.shape[-1]
            o = torch.zeros(B, T, HV, V, dtype=q.dtype, device=q.device)
            ht = torch.ones(B, HV, K, V, dtype=torch.float32, device=q.device) if output_final_state else None
            return (
                torch.zeros_like(g, dtype=torch.float32),
                o,
                torch.zeros(B, T, HV, 64, dtype=k.dtype, device=k.device),
                ht,
                None,
                None,
                None,
                None,
                None,
            )

        def fake_bwd(q, k, v, g, beta, A, scale, initial_state, do, dht, **kw):
            assert do is not None and do.shape == v.shape and do.dtype == q.dtype
            assert dht is not None
            return (
                torch.ones_like(q),
                torch.ones_like(k),
                torch.ones_like(v),
                torch.ones_like(beta),
                torch.ones_like(g),
                None,
                None,
                None,
            )

        monkeypatch.setattr(mod, "chunk_gated_delta_rule_fwd", fake_fwd)
        monkeypatch.setattr(mod, "chunk_gated_delta_rule_bwd", fake_bwd)

        def fn(q, k, v, g, beta):
            _o, ht = mod.chunk_gated_delta_rule(
                q, k, v, g, beta, output_final_state=True, use_qk_l2norm_in_kernel=False,
            )
            return ht.sum()

        q = torch.randn(1, 8, 2, 4, requires_grad=True)
        k = torch.randn(1, 8, 2, 4, requires_grad=True)
        v = torch.randn(1, 8, 2, 4, requires_grad=True)
        g = torch.randn(1, 8, 2, requires_grad=True)
        beta = torch.randn(1, 8, 2, requires_grad=True)
        loss = torch.compile(fn, backend="aot_eager", fullgraph=True)(q, k, v, g, beta)
        loss.backward()
        assert q.grad is not None and torch.all(q.grad == 1)
    else:
        import fla.ops.kda.chunk as mod

        def fake_fwd(q, k, v, g, beta, scale, initial_state, output_final_state, **kw):
            B, T, HV, V = v.shape
            K = q.shape[-1]
            o = torch.zeros(B, T, HV, V, dtype=q.dtype, device=q.device)
            ht = torch.ones(B, HV, K, V, dtype=torch.float32, device=q.device) if output_final_state else None
            return (
                o,
                ht,
                torch.zeros_like(g, dtype=torch.float32),
                torch.zeros(B, T, HV, 64, dtype=k.dtype, device=k.device),
                torch.zeros(B, T, HV, 64, dtype=k.dtype, device=k.device),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        def fake_bwd(q, k, v, beta, Aqk, Akk, scale, initial_state, do, dht, **kw):
            assert do is not None and do.shape == v.shape and do.dtype == q.dtype
            assert dht is not None
            return (
                torch.ones_like(q),
                torch.ones_like(k),
                torch.ones_like(v),
                torch.ones_like(beta),
                torch.ones_like(q),
                None,
                None,
                None,
            )

        monkeypatch.setattr(mod, "chunk_kda_fwd", fake_fwd)
        monkeypatch.setattr(mod, "chunk_kda_bwd", fake_bwd)

        def fn(q, k, v, g, beta):
            _o, ht = mod.chunk_kda(
                q, k, v, g, beta, output_final_state=True, use_qk_l2norm_in_kernel=False,
            )
            return ht.sum()

        q = torch.randn(1, 8, 2, 4, requires_grad=True)
        k = torch.randn(1, 8, 2, 4, requires_grad=True)
        v = torch.randn(1, 8, 2, 4, requires_grad=True)
        g = torch.randn(1, 8, 2, 4, requires_grad=True)
        beta = torch.randn(1, 8, 2, requires_grad=True)
        loss = torch.compile(fn, backend="aot_eager", fullgraph=True)(q, k, v, g, beta)
        loss.backward()
        assert q.grad is not None and torch.all(q.grad == 1)


@pytest.mark.parametrize("B", [1, 2])
@pytest.mark.parametrize("T", [1, 4])
@pytest.mark.parametrize("reverse", [False, True])
def test_stateful_normalize_opcheck_no_aliasing(monkeypatch, B: int, T: int, reverse: bool):
    import fla.ops.linear_attn.utils as la_utils

    def cpu_global_cumsum(x, reverse=False, cu_seqlens=None, output_dtype=None, **kw):
        out_dtype = output_dtype or x.dtype
        xf = x.to(out_dtype)
        if reverse:
            return xf.flip(1).cumsum(1).flip(1)
        return xf.cumsum(1)

    monkeypatch.setattr(la_utils, "chunk_global_cumsum", cpu_global_cumsum)

    o = torch.randn(B, T, 2, 8, requires_grad=True)
    q = torch.randn(B, T, 2, 8, requires_grad=True)
    k = torch.randn(B, T, 2, 8, requires_grad=True)
    z_init = torch.randn(B, 1, 2, 8, dtype=torch.float32, requires_grad=True)
    torch.library.opcheck(
        torch.ops.fla.stateful_normalize_fwd,
        (o, q, k, 1.0, z_init, reverse, None, True),
    )


def test_pad_varlen_h_zero_copy_when_preallocated():
    from fla.utils.custom_op import pad_varlen_h

    h = torch.randn(1, 5, 2, 4, 4)
    assert pad_varlen_h(h, nt_max=5) is h
    padded = pad_varlen_h(h, nt_max=7)
    assert padded.shape == (1, 7, 2, 4, 4)
    torch.testing.assert_close(padded[:, :5], h)


def test_no_duplicate_mark_non_differentiable_in_setup_context():
    fla_root = Path(__file__).resolve().parents[2] / "fla"
    violations = []
    for path in sorted(fla_root.rglob("*.py")):
        if "tilelang" in path.parts:
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name.endswith("_setup_context"):
                mnd_calls = [
                    n
                    for n in ast.walk(node)
                    if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute)
                    and n.func.attr == "mark_non_differentiable"
                ]
                if len(mnd_calls) > 1:
                    violations.append(f"{path.relative_to(fla_root.parent)}:{node.lineno} {node.name}")
    assert not violations, f"Multiple ctx.mark_non_differentiable calls overwrite earlier marks: {violations}"
