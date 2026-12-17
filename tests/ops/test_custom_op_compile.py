# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import ast
import os
import tempfile
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F


def _disable_fx_cache_if_triton_key_missing() -> None:
    """Work around PyTorch 2.7 Inductor FxGraphCache expecting triton_key on Triton >= 3.9."""
    try:
        import triton.compiler.compiler as triton_compiler

        if not hasattr(triton_compiler, "triton_key"):
            torch._inductor.config.fx_graph_cache = False
    except Exception:
        pass


@pytest.fixture(autouse=True)
def _inductor_fx_cache_compat():
    torch._dynamo.reset()
    try:
        import triton.compiler.compiler as triton_compiler

        needs_patch = not hasattr(triton_compiler, "triton_key")
    except Exception:
        needs_patch = False
    if needs_patch:
        with torch._inductor.config.patch(fx_graph_cache=False):
            yield
    else:
        yield
    torch._dynamo.reset()


def _make_strided(t: torch.Tensor, contiguous: bool) -> torch.Tensor:
    """Return a contiguous clone or a non-contiguous transposed view with identical shape/values."""
    if contiguous or t.ndim < 2:
        return t.clone()
    return t.transpose(0, 1).contiguous().transpose(0, 1)


def _init_gloo_worker(rank: int, world_size: int, store_path: str):
    _disable_fx_cache_if_triton_key_missing()
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    store = dist.FileStore(store_path, world_size)
    dist.init_process_group(backend="gloo", store=store, rank=rank, world_size=world_size)


def _gloo_send_recv_worker(
    rank: int,
    world_size: int,
    store_path: str,
    reverse: bool,
    backend: str,
    length: int | None,
    contiguous: bool,
):
    from fla.ops.cp.comm import send_recv

    _init_gloo_worker(rank, world_size, store_path)
    try:
        group = dist.new_group(ranks=list(range(world_size)))
        x_base = torch.arange(32, dtype=torch.float32).reshape(2, 4, 4) + (rank + 1) * 10.0

        def fn(x):
            if length is None:
                recv = send_recv(x, group=group, reverse=reverse)
                return recv.sum() * 3.0
            x_out, recv = send_recv(x, group=group, length=length, dim=1, reverse=reverse)
            # One rank discards recv completely; AOT DCE must still keep the collective.
            if (rank == 0 and not reverse) or (rank == world_size - 1 and reverse):
                return x_out.sum() * 2.0
            return x_out.sum() * 2.0 + recv.sum() * 7.0

        x_eager = _make_strided(x_base, contiguous).detach().requires_grad_(True)
        loss_eager = fn(x_eager)
        loss_eager.backward()

        compiled_fn = torch.compile(fn, backend=backend, fullgraph=True)
        x_comp = _make_strided(x_base, contiguous).detach().requires_grad_(True)
        loss_comp = compiled_fn(x_comp)
        loss_comp.backward()

        torch.testing.assert_close(loss_comp, loss_eager)
        torch.testing.assert_close(x_comp.grad, x_eager.grad)
    finally:
        dist.destroy_process_group()


def _gloo_send_recv_zigzag_worker(
    rank: int,
    world_size: int,
    store_path: str,
    reverse: bool,
    backend: str,
    contiguous: bool,
):
    from fla.ops.cp.comm import send_recv_zigzag

    _init_gloo_worker(rank, world_size, store_path)
    try:
        group = dist.new_group(ranks=list(range(world_size)))
        x_base = torch.arange(32, dtype=torch.float32).reshape(2, 4, 4) + (rank + 1) * 5.0

        def fn(x):
            x_out, front_recv, back_recv = send_recv_zigzag(
                x, group=group, length=1, dim=1, reverse=reverse,
            )
            return x_out.sum() * 1.5 + front_recv.sum() * 3.0 + back_recv.sum() * 5.0

        x_eager = _make_strided(x_base, contiguous).detach().requires_grad_(True)
        loss_eager = fn(x_eager)
        loss_eager.backward()

        compiled_fn = torch.compile(fn, backend=backend, fullgraph=True)
        x_comp = _make_strided(x_base, contiguous).detach().requires_grad_(True)
        loss_comp = compiled_fn(x_comp)
        loss_comp.backward()

        torch.testing.assert_close(loss_comp, loss_eager)
        torch.testing.assert_close(x_comp.grad, x_eager.grad)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("backend", "length", "contiguous", "reverse"),
    [
        ("aot_eager", 2, True, False),
        ("aot_eager", 2, True, True),
        ("inductor", None, True, False),
        ("inductor", None, True, True),
        ("inductor", None, False, False),
        ("inductor", None, False, True),
        ("inductor", 2, True, False),
        ("inductor", 2, True, True),
        ("inductor", 2, False, False),
        ("inductor", 2, False, True),
    ],
)
def test_cp_send_recv_compile_no_dce_and_strides(
    backend: str,
    length: int | None,
    contiguous: bool,
    reverse: bool,
):
    if not dist.is_gloo_available():
        pytest.skip("Gloo backend not available")
    with tempfile.TemporaryDirectory() as tmpdir:
        store_path = os.path.join(tmpdir, "gloo_store")
        mp.spawn(
            _gloo_send_recv_worker,
            args=(2, store_path, reverse, backend, length, contiguous),
            nprocs=2,
            join=True,
        )


@pytest.mark.parametrize(
    ("backend", "contiguous", "reverse"),
    [
        ("aot_eager", True, False),
        ("aot_eager", True, True),
        ("inductor", True, False),
        ("inductor", True, True),
        ("inductor", False, False),
        ("inductor", False, True),
    ],
)
def test_cp_send_recv_zigzag_3ranks_compile_no_aliasing(
    backend: str,
    contiguous: bool,
    reverse: bool,
):
    if not dist.is_gloo_available():
        pytest.skip("Gloo backend not available")
    with tempfile.TemporaryDirectory() as tmpdir:
        store_path = os.path.join(tmpdir, "gloo_store")
        mp.spawn(
            _gloo_send_recv_zigzag_worker,
            args=(3, store_path, reverse, backend, contiguous),
            nprocs=3,
            join=True,
        )


@pytest.mark.parametrize(
    ("backend", "fn_name", "T", "output_final_state", "loss_mode", "contiguous"),
    [
        ("aot_eager", "chunk", 8, False, "o", True),
        ("aot_eager", "chunk", 8, True, "o", True),
        ("aot_eager", "chunk", 8, True, "ht", True),
        ("aot_eager", "fused_recurrent", 8, False, "o", True),
        ("aot_eager", "fused_recurrent", 8, True, "o", True),
        ("aot_eager", "fused_recurrent", 8, True, "ht", True),
        ("inductor", "chunk", 8, False, "o", True),
        ("inductor", "chunk", 8, True, "o", True),
        ("inductor", "chunk", 8, True, "ht", True),
        ("inductor", "chunk", 8, True, "o", False),
        ("inductor", "chunk", 64, True, "o", True),
        ("inductor", "chunk", 64, True, "o", False),
        ("inductor", "fused_recurrent", 8, False, "o", True),
        ("inductor", "fused_recurrent", 8, True, "o", True),
        ("inductor", "fused_recurrent", 8, True, "ht", True),
        ("inductor", "fused_recurrent", 8, True, "o", False),
    ],
)
def test_momentum_delta_rule_compile_training(
    backend: str,
    fn_name: str,
    T: int,
    output_final_state: bool,
    loss_mode: str,
    contiguous: bool,
):
    from fla.ops.momentum_delta_rule import (
        chunk_momentum_delta_rule,
        fused_recurrent_momentum_delta_rule,
    )

    op = chunk_momentum_delta_rule if fn_name == "chunk" else fused_recurrent_momentum_delta_rule
    torch.manual_seed(0)
    B, H, K, V = 2, 2, 4, 4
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
        _make_strided(t, contiguous).detach().requires_grad_(True)
        for t in (q_base, k_base, v_base, p_base, log_alpha_base, log_mu_base)
    ]
    loss_eager = run_fn(*eager_inputs)
    loss_eager.backward()

    compiled_fn = torch.compile(run_fn, backend=backend, fullgraph=True)
    comp_inputs = [
        _make_strided(t, contiguous).detach().requires_grad_(True)
        for t in (q_base, k_base, v_base, p_base, log_alpha_base, log_mu_base)
    ]
    loss_comp = compiled_fn(*comp_inputs)
    loss_comp.backward()

    torch.testing.assert_close(loss_comp, loss_eager, rtol=1e-2, atol=1e-2)
    for t_c, t_e in zip(comp_inputs, eager_inputs):
        torch.testing.assert_close(t_c.grad, t_e.grad, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("contiguous", [True, False])
def test_fused_linear_cross_entropy_compile_fp16_gradscaler_and_autocast(
    monkeypatch,
    backend: str,
    contiguous: bool,
):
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
        dx = (dlogits @ weight.float()).to(x.dtype).contiguous()
        dw = (dlogits.t() @ x.float()).to(weight.dtype).contiguous()
        db = dlogits.sum(dim=0).to(bias.dtype).contiguous() if bias is not None else None
        return loss, dx, dw, db

    monkeypatch.setattr(flce_ops, "fused_linear_cross_entropy_fwd", cpu_flce_fwd)

    # 1. FP16 GradScaler backward: scaling by 65536.0 in FP32 must not overflow to inf.
    torch.manual_seed(0)
    x_fp16 = _make_strided(torch.randn(4, 8, dtype=torch.float16), contiguous).detach().requires_grad_(True)
    w_fp16 = _make_strided(torch.randn(6, 8, dtype=torch.float16), contiguous).detach().requires_grad_(True)
    b_fp16 = torch.randn(6, dtype=torch.float16, requires_grad=True)
    target = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    def scaled_loss_fn(x, w, b, t):
        return flce_ops.fused_linear_cross_entropy_loss(x, t, w, b) * 65536.0

    compiled_scaled = torch.compile(scaled_loss_fn, backend=backend, fullgraph=True)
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
        x_bf16 = _make_strided(torch.randn(4, 8, dtype=torch.bfloat16), contiguous).detach().requires_grad_(True)
        w_fp32 = _make_strided(torch.randn(6, 8, dtype=torch.float32), contiguous).detach().requires_grad_(True)
        b_fp32 = torch.randn(6, dtype=torch.float32, requires_grad=True)
        if mode == "inner":
            out = torch.compile(autocast_inner, backend=backend, fullgraph=True)(
                x_bf16, w_fp32, b_fp32, target,
            )
        else:
            compiled_plain = torch.compile(plain_loss, backend=backend, fullgraph=True)
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                out = compiled_plain(x_bf16, w_fp32, b_fp32, target)
        out.backward()
        assert torch.isfinite(x_bf16.grad).all()
        assert torch.isfinite(w_fp32.grad).all()
        assert torch.isfinite(b_fp32.grad).all()


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("contiguous", [True, False])
def test_gdn_gate_compile_non_contiguous_strides(monkeypatch, backend: str, contiguous: bool):
    """Non-contiguous inputs to fused_gdn_gate must match FakeTensor strides under Inductor."""
    import fla.ops.gated_delta_rule.gate as gate_mod

    def cpu_gdn_gate_fwd(g, A_log, dt_bias=None, output_dtype=torch.float32):
        val = g.float() + (dt_bias.float() if dt_bias is not None else 0.0)
        return (-A_log.float().exp() * F.softplus(val)).to(output_dtype).contiguous()

    def cpu_gdn_gate_bwd(g, A_log, dt_bias, dyg):
        dg = torch.ones_like(g, memory_format=torch.contiguous_format)
        dA = torch.ones_like(A_log, memory_format=torch.contiguous_format)
        db = torch.ones_like(dt_bias, memory_format=torch.contiguous_format) if dt_bias is not None else None
        return dg, dA, db

    monkeypatch.setattr(gate_mod, "gdn_gate_fwd", cpu_gdn_gate_fwd)
    monkeypatch.setattr(gate_mod, "gdn_gate_bwd", cpu_gdn_gate_bwd)

    g = _make_strided(torch.randn(2, 8, 4), contiguous).detach().requires_grad_(True)
    A_log = torch.randn(4, requires_grad=True)
    dt_bias = torch.randn(4, requires_grad=True)

    def fn(g, A_log, dt_bias):
        return gate_mod.fused_gdn_gate(g, A_log, dt_bias).sum()

    loss = torch.compile(fn, backend=backend, fullgraph=True)(g, A_log, dt_bias)
    loss.backward()
    assert g.grad is not None and torch.all(g.grad == 1)
    assert A_log.grad is not None and torch.all(A_log.grad == 1)
    assert dt_bias.grad is not None and torch.all(dt_bias.grad == 1)


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("contiguous", [True, False])
@pytest.mark.parametrize("op_kind", ["gdn", "kda"])
def test_compile_backward_ht_only_with_none_do(
    monkeypatch,
    backend: str,
    contiguous: bool,
    op_kind: str,
):
    """Differentiating only final_state passes do=None under set_materialize_grads(False)."""
    if op_kind == "gdn":
        import fla.ops.gated_delta_rule.chunk as mod

        def fake_fwd(q, k, v, g, beta, scale, initial_state, output_final_state, **kw):
            B, T, HV, V = v.shape
            K = q.shape[-1]
            o = torch.zeros(B, T, HV, V, dtype=q.dtype, device=q.device)
            ht = torch.ones(B, HV, K, V, dtype=torch.float32, device=q.device) if output_final_state else None
            return (
                torch.zeros_like(g, dtype=torch.float32, memory_format=torch.contiguous_format),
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
                torch.ones_like(q, memory_format=torch.contiguous_format),
                torch.ones_like(k, memory_format=torch.contiguous_format),
                torch.ones_like(v, memory_format=torch.contiguous_format),
                torch.ones_like(beta, memory_format=torch.contiguous_format),
                torch.ones_like(g, memory_format=torch.contiguous_format),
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

        q = _make_strided(torch.randn(2, 8, 2, 4), contiguous).detach().requires_grad_(True)
        k = _make_strided(torch.randn(2, 8, 2, 4), contiguous).detach().requires_grad_(True)
        v = _make_strided(torch.randn(2, 8, 2, 4), contiguous).detach().requires_grad_(True)
        g = _make_strided(torch.randn(2, 8, 2), contiguous).detach().requires_grad_(True)
        beta = _make_strided(torch.randn(2, 8, 2), contiguous).detach().requires_grad_(True)
        loss = torch.compile(fn, backend=backend, fullgraph=True)(q, k, v, g, beta)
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
                torch.zeros_like(g, dtype=torch.float32, memory_format=torch.contiguous_format),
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
                torch.ones_like(q, memory_format=torch.contiguous_format),
                torch.ones_like(k, memory_format=torch.contiguous_format),
                torch.ones_like(v, memory_format=torch.contiguous_format),
                torch.ones_like(beta, memory_format=torch.contiguous_format),
                torch.ones_like(q, memory_format=torch.contiguous_format),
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

        q = _make_strided(torch.randn(2, 8, 2, 4), contiguous).detach().requires_grad_(True)
        k = _make_strided(torch.randn(2, 8, 2, 4), contiguous).detach().requires_grad_(True)
        v = _make_strided(torch.randn(2, 8, 2, 4), contiguous).detach().requires_grad_(True)
        g = _make_strided(torch.randn(2, 8, 2, 4), contiguous).detach().requires_grad_(True)
        beta = _make_strided(torch.randn(2, 8, 2), contiguous).detach().requires_grad_(True)
        loss = torch.compile(fn, backend=backend, fullgraph=True)(q, k, v, g, beta)
        loss.backward()
        assert q.grad is not None and torch.all(q.grad == 1)


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("contiguous", [True, False])
def test_gated_delta_product_varlen_reuses_dp_chunk_indices_in_backward(
    monkeypatch,
    backend: str,
    contiguous: bool,
):
    """Compiled varlen GDP must not recompute prepare_chunk_indices on backward."""
    import fla.ops.gated_delta_product.chunk as gdp_mod

    orig_prepare = gdp_mod.prepare_chunk_indices
    phase = {"current": "fwd"}
    counts = {"fwd": 0, "bwd": 0}

    def counted_prepare(*args, **kwargs):
        counts[phase["current"]] += 1
        return orig_prepare(*args, **kwargs)

    def fake_fwd(q, k, v, g, beta, scale, cu_seqlens, initial_state, output_final_state, num_householder, chunk_indices, chunk_indices_dp, cp_context):
        assert chunk_indices is not None and chunk_indices_dp is not None
        B, T, H, K = q.shape
        T_dp = k.shape[1]
        V = v.shape[-1]
        o = torch.zeros(B, T, H, V, dtype=q.dtype, device=q.device)
        g_int = torch.zeros(B, T_dp, H, dtype=torch.float32, device=q.device) if g is not None else None
        A = torch.zeros(B, T_dp, H, 64, dtype=k.dtype, device=k.device)
        return g, g_int, o, A, None, None

    def fake_bwd(q, k, v, g, beta, A, scale, num_householder, initial_state, do, dht, cu_seqlens, chunk_indices_dp, cp_context):
        assert chunk_indices_dp is not None
        B, T, H, _ = q.shape
        dg = torch.ones(B, T, H, dtype=torch.float32, device=q.device) if g is not None else None
        return (
            torch.ones_like(q, memory_format=torch.contiguous_format),
            torch.ones_like(k, memory_format=torch.contiguous_format),
            torch.ones_like(v, memory_format=torch.contiguous_format),
            torch.ones_like(beta, memory_format=torch.contiguous_format),
            dg,
            None,
        )

    monkeypatch.setattr(gdp_mod, "prepare_chunk_indices", counted_prepare)
    monkeypatch.setattr(gdp_mod, "chunk_gated_delta_product_fwd", fake_fwd)
    monkeypatch.setattr(gdp_mod, "chunk_gated_delta_product_bwd", fake_bwd)

    B, T, H, K, V, n = 1, 16, 2, 4, 4, 2
    cu_seqlens = torch.tensor([0, 7, 16], dtype=torch.long)

    def make_inputs():
        q = _make_strided(torch.randn(B, T, H, K, dtype=torch.bfloat16), contiguous).detach().requires_grad_(True)
        k = _make_strided(torch.randn(B, T * n, H, K, dtype=torch.bfloat16), contiguous).detach().requires_grad_(True)
        v = _make_strided(torch.randn(B, T * n, H, V, dtype=torch.bfloat16), contiguous).detach().requires_grad_(True)
        g = _make_strided(torch.randn(B, T, H, dtype=torch.bfloat16), contiguous).detach().requires_grad_(True)
        beta = _make_strided(torch.randn(B, T * n, H, dtype=torch.bfloat16), contiguous).detach().requires_grad_(True)
        return q, k, v, g, beta

    def fn(q, k, v, g, beta, cu_seqlens):
        o, _ = gdp_mod.chunk_gated_delta_product(
            q, k, v, g, beta, num_householder=n, cu_seqlens=cu_seqlens,
        )
        return o.sum()

    compiled = torch.compile(fn, backend=backend, fullgraph=True)

    # First call: fwd computes both indices once; bwd hits _prepare_dp_chunk_indices cache (0 calls).
    q, k, v, g, beta = make_inputs()
    phase["current"] = "fwd"
    loss = compiled(q, k, v, g, beta, cu_seqlens)
    phase["current"] = "bwd"
    loss.backward()
    assert counts["bwd"] == 0, f"Expected 0 prepare_chunk_indices calls in backward, got {counts}"

    # Repeated call with same cu_seqlens: bwd still 0 and dp cache stays warm.
    counts["fwd"] = 0
    counts["bwd"] = 0
    q2, k2, v2, g2, beta2 = make_inputs()
    phase["current"] = "fwd"
    loss2 = compiled(q2, k2, v2, g2, beta2, cu_seqlens)
    phase["current"] = "bwd"
    loss2.backward()
    assert counts["bwd"] == 0, f"Expected 0 prepare_chunk_indices calls on repeated backward, got {counts}"

    # Precomputed chunk_indices & chunk_indices_dp: 0 calls in both fwd and bwd.
    pre_ci = orig_prepare(cu_seqlens, 64)
    pre_ci_dp = orig_prepare(cu_seqlens * n, 64)
    counts["fwd"] = 0
    counts["bwd"] = 0

    def fn_pre(q, k, v, g, beta, cu_seqlens, ci, ci_dp):
        o, _ = gdp_mod.chunk_gated_delta_product(
            q, k, v, g, beta, num_householder=n, cu_seqlens=cu_seqlens,
            chunk_indices=ci, chunk_indices_dp=ci_dp,
        )
        return o.sum()

    compiled_pre = torch.compile(fn_pre, backend=backend, fullgraph=True)
    q3, k3, v3, g3, beta3 = make_inputs()
    phase["current"] = "fwd"
    loss3 = compiled_pre(q3, k3, v3, g3, beta3, cu_seqlens, pre_ci, pre_ci_dp)
    phase["current"] = "bwd"
    loss3.backward()
    assert counts["fwd"] == 0 and counts["bwd"] == 0, f"Expected 0 calls with precomputed indices, got {counts}"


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


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("contiguous", [True, False])
def test_stateful_normalize_compile_non_contiguous(monkeypatch, backend: str, contiguous: bool):
    import fla.ops.linear_attn.utils as la_utils

    def cpu_global_cumsum(x, reverse=False, cu_seqlens=None, output_dtype=None, **kw):
        out_dtype = output_dtype or x.dtype
        xf = x.to(out_dtype)
        if reverse:
            return xf.flip(1).cumsum(1).flip(1)
        return xf.cumsum(1)

    monkeypatch.setattr(la_utils, "chunk_global_cumsum", cpu_global_cumsum)

    o_base = torch.randn(2, 4, 2, 8)
    q_base = torch.randn(2, 4, 2, 8)
    k_base = torch.randn(2, 4, 2, 8)
    z_base = torch.randn(2, 1, 2, 8, dtype=torch.float32)

    def fn(o, q, k, z_init):
        out, z_out = la_utils.normalize_with_z_state(o, q, k, 0.5, z_init, False, None)
        return out.sum() + z_out.sum()

    eager = [_make_strided(t, contiguous).detach().requires_grad_(True) for t in (o_base, q_base, k_base, z_base)]
    loss_e = fn(*eager)
    loss_e.backward()

    comp = [_make_strided(t, contiguous).detach().requires_grad_(True) for t in (o_base, q_base, k_base, z_base)]
    loss_c = torch.compile(fn, backend=backend, fullgraph=True)(*comp)
    loss_c.backward()

    torch.testing.assert_close(loss_c, loss_e)
    for tc, te in zip(comp, eager):
        torch.testing.assert_close(tc.grad, te.grad)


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


def test_register_fake_empty_like_uses_contiguous_format():
    """Every *_like call inside a @op.register_fake must pass memory_format=torch.contiguous_format."""
    fla_root = Path(__file__).resolve().parents[2] / "fla"
    violations = []
    for path in sorted(fla_root.rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            is_fake = any(
                isinstance(d, ast.Attribute) and d.attr == "register_fake"
                for d in node.decorator_list
            )
            if not is_fake:
                continue
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    name = (
                        sub.func.attr
                        if isinstance(sub.func, ast.Attribute)
                        else (sub.func.id if isinstance(sub.func, ast.Name) else None)
                    )
                    if name in ("empty_like", "zeros_like", "ones_like", "full_like"):
                        has_mf = any(kw.arg == "memory_format" for kw in sub.keywords)
                        if not has_mf:
                            violations.append(f"{path.relative_to(fla_root.parent)}:{sub.lineno} {node.name}:{name}")
    assert not violations, f"register_fake *_like calls without memory_format cause Inductor stride mismatches: {violations}"
