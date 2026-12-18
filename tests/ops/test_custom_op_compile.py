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
    """Work around PyTorch 2.7 Inductor expecting triton_key on Triton >= 3.9."""
    try:
        import triton
        import triton.compiler.compiler as triton_compiler

        if not hasattr(triton_compiler, "triton_key"):
            triton_compiler.triton_key = lambda: triton.__version__
            torch._inductor.config.fx_graph_cache = False
    except Exception:
        pass


@pytest.fixture(autouse=True)
def _inductor_fx_cache_compat(monkeypatch):
    torch._dynamo.reset()
    try:
        import triton
        import triton.compiler.compiler as triton_compiler

        needs_patch = not hasattr(triton_compiler, "triton_key")
    except Exception:
        needs_patch = False
    if needs_patch:
        monkeypatch.setattr(triton_compiler, "triton_key", lambda: triton.__version__, raising=False)
        with torch._inductor.config.patch(fx_graph_cache=False):
            yield
    else:
        yield
    torch._dynamo.reset()


def _make_strided(t: torch.Tensor, contiguous: bool) -> torch.Tensor:
    """Return a contiguous clone or a genuinely non-contiguous view with identical shape/values."""
    if contiguous:
        return t.clone()
    non_unit_dims = [i for i, s in enumerate(t.shape) if s > 1]
    if len(non_unit_dims) >= 2:
        d0, d1 = non_unit_dims[-2], non_unit_dims[-1]
        out = t.transpose(d0, d1).contiguous().transpose(d0, d1)
    elif t.numel() > 1:
        out = torch.stack([t, t], dim=-1)[..., 0]
    else:
        return t.clone()
    assert not out.is_contiguous(), f"Expected non-contiguous view for shape {tuple(t.shape)}"
    return out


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

    torch.manual_seed(0)
    o_base = torch.randn(2, 4, 2, 8)
    q_base = torch.randn(2, 4, 2, 8)
    k_base = torch.randn(2, 4, 2, 8).abs() + 0.5
    z_base = torch.randn(2, 1, 2, 8, dtype=torch.float32).abs() + 0.5

    def fn(o, q, k, z_init):
        out, z_out = la_utils.normalize_with_z_state(o, q, k, 0.5, z_init, False, None)
        return out.sum() + z_out.sum()

    eager = [_make_strided(t, contiguous).detach().requires_grad_(True) for t in (o_base, q_base, k_base, z_base)]
    loss_e = fn(*eager)
    loss_e.backward()

    comp = [_make_strided(t, contiguous).detach().requires_grad_(True) for t in (o_base, q_base, k_base, z_base)]
    loss_c = torch.compile(fn, backend=backend, fullgraph=True)(*comp)
    loss_c.backward()

    torch.testing.assert_close(loss_c, loss_e, rtol=1e-4, atol=1e-4)
    for tc, te in zip(comp, eager):
        torch.testing.assert_close(tc.grad, te.grad, rtol=1e-4, atol=1e-4)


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
                        mf_kw = next((kw for kw in sub.keywords if kw.arg == "memory_format"), None)
                        is_contiguous_fmt = (
                            mf_kw is not None
                            and isinstance(mf_kw.value, ast.Attribute)
                            and isinstance(mf_kw.value.value, ast.Name)
                            and mf_kw.value.value.id == "torch"
                            and mf_kw.value.attr == "contiguous_format"
                        )
                        if not is_contiguous_fmt:
                            violations.append(f"{path.relative_to(fla_root.parent)}:{sub.lineno} {node.name}:{name}")
    assert not violations, (
        f"register_fake *_like calls without memory_format=torch.contiguous_format "
        f"cause Inductor stride mismatches: {violations}"
    )


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_gdp_explicit_non_contiguous_chunk_indices(monkeypatch, backend: str):
    import fla.ops.gated_delta_product.chunk as gdp_chunk
    from fla.ops.utils.index import prepare_chunk_indices

    seen_contiguity: list[tuple[str, bool]] = []

    def cpu_gdp_fwd(
        q, k, v, g, beta, scale, cu_seqlens, initial_state, output_final_state,
        num_householder, chunk_indices, chunk_indices_dp, cp_context,
    ):
        assert chunk_indices is not None and chunk_indices_dp is not None
        seen_contiguity.append(("fwd_ci", chunk_indices.is_contiguous()))
        seen_contiguity.append(("fwd_ci_dp", chunk_indices_dp.is_contiguous()))
        o = q * scale
        A = torch.zeros(q.shape[0], q.shape[1] * num_householder, q.shape[2], 64, dtype=k.dtype)
        g_int = g.float().repeat_interleave(num_householder, dim=1) if g is not None else None
        return g, g_int, o, A, None, None

    def cpu_gdp_bwd(
        q, k, v, g, beta, A, scale, num_householder, initial_state, do, dht,
        cu_seqlens, chunk_indices_dp, cp_context,
    ):
        assert chunk_indices_dp is not None
        seen_contiguity.append(("bwd_ci_dp", chunk_indices_dp.is_contiguous()))
        dg = torch.zeros(q.shape[0], q.shape[1], q.shape[2], dtype=torch.float32) if g is not None else None
        return do * scale, torch.zeros_like(k), torch.zeros_like(v), torch.zeros_like(beta), dg, None

    monkeypatch.setattr(gdp_chunk, "chunk_gated_delta_product_fwd", cpu_gdp_fwd)
    monkeypatch.setattr(gdp_chunk, "chunk_gated_delta_product_bwd", cpu_gdp_bwd)

    T, H, K, V, nh = 128, 2, 4, 4, 2
    cu = torch.tensor([0, 64, 128], dtype=torch.long)
    ci = _make_strided(prepare_chunk_indices(cu, 64), contiguous=False)
    ci_dp = _make_strided(prepare_chunk_indices(cu * nh, 64), contiguous=False)

    q = torch.randn(1, T, H, K, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, T * nh, H, K, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, T * nh, H, V, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(1, T, H, dtype=torch.bfloat16, requires_grad=True)
    beta = torch.randn(1, T * nh, H, dtype=torch.bfloat16, requires_grad=True)

    def fn(q, k, v, g, beta, cu, ci, ci_dp):
        o, _ = gdp_chunk.chunk_gated_delta_product(
            q, k, v, g, beta, num_householder=nh, cu_seqlens=cu,
            chunk_indices=ci, chunk_indices_dp=ci_dp,
        )
        return o.sum()

    loss = torch.compile(fn, backend=backend, fullgraph=True)(q, k, v, g, beta, cu, ci, ci_dp)
    loss.backward()
    assert seen_contiguity == [("fwd_ci", True), ("fwd_ci_dp", True), ("bwd_ci_dp", True)]


def test_precond_kda_non_contiguous_state_indices(monkeypatch):
    import fla.ops.precond_kda.fused_recurrent as pkda_fr

    seen: list[tuple[bool, bool]] = []

    def stub_launch(**kwargs):
        seen.append((kwargs["ssm_state_indices"].is_contiguous(), kwargs["num_accepted_tokens"].is_contiguous()))

    monkeypatch.setattr(pkda_fr, "_launch_fused_recurrent_precond_kda_fwd", stub_launch)
    B, T, H, K, V = 2, 2, 2, 4, 4
    q = torch.randn(B, T, H, K)
    k = torch.randn(B, T, H, K)
    v = torch.randn(B, T, H, V)
    g = torch.randn(B, T, H, K)
    g_atk = torch.randn(B, T, H, K)
    beta_atk = torch.randn(B, T, H)
    beta = torch.randn(B, T, H)
    ssm_idx = _make_strided(torch.arange(B * T, dtype=torch.int32).reshape(B, T), contiguous=False)
    num_acc = _make_strided(torch.tensor([1, 2], dtype=torch.int32), contiguous=False)
    pkda_fr._fused_recurrent_precond_kda_fwd_op(
        q, k, v, g, g_atk, beta_atk, beta, None, None, None, None,
        1.0, False, None, ssm_idx, num_acc, False, False, None, False, 1.0, 1e-6, None,
    )
    out = torch.zeros_like(v)
    pkda_fr._fused_recurrent_precond_kda_fwd_inplace_op(
        q, k, v, g, g_atk, beta_atk, beta, None, None, None, None,
        out, None, None, 1.0, False, None, ssm_idx, num_acc, False, False, None, False, 1.0, 1e-6, None,
    )
    assert seen == [(True, True), (True, True)]


def test_gdp_five_microbatches_no_backward_recompute(monkeypatch):
    import fla.ops.gated_delta_product.chunk as gdp_chunk
    from fla.ops.utils.index import prepare_chunk_indices as real_prepare

    calls: list[str] = []
    phase = {"stage": "fwd"}

    def counting_prepare(cu_seqlens, chunk_size, cu_seqlens_cpu=None):
        calls.append(phase["stage"])
        return real_prepare(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)

    def cpu_gdp_fwd(
        q, k, v, g, beta, scale, cu_seqlens, initial_state, output_final_state,
        num_householder, chunk_indices, chunk_indices_dp, cp_context,
    ):
        o = q * scale
        A = torch.zeros(q.shape[0], q.shape[1] * num_householder, q.shape[2], 64, dtype=k.dtype)
        g_int = g.float().repeat_interleave(num_householder, dim=1) if g is not None else None
        return g, g_int, o, A, None, None

    def cpu_gdp_bwd(
        q, k, v, g, beta, A, scale, num_householder, initial_state, do, dht,
        cu_seqlens, chunk_indices_dp, cp_context,
    ):
        dg = torch.zeros(q.shape[0], q.shape[1], q.shape[2], dtype=torch.float32) if g is not None else None
        return do * scale, torch.zeros_like(k), torch.zeros_like(v), torch.zeros_like(beta), dg, None

    monkeypatch.setattr(gdp_chunk, "prepare_chunk_indices", counting_prepare)
    monkeypatch.setattr(gdp_chunk, "chunk_gated_delta_product_fwd", cpu_gdp_fwd)
    monkeypatch.setattr(gdp_chunk, "chunk_gated_delta_product_bwd", cpu_gdp_bwd)

    T, H, K, V, nh = 8, 2, 4, 4, 2

    def fn(q, k, v, g, beta, cu):
        o, _ = gdp_chunk.chunk_gated_delta_product(q, k, v, g, beta, num_householder=nh, cu_seqlens=cu)
        return o.sum()

    compiled = torch.compile(fn, backend="aot_eager", fullgraph=True)
    losses = []
    for i in range(5):
        cu = torch.tensor([0, 3 + (i % 3), T], dtype=torch.long)
        q = torch.randn(1, T, H, K, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(1, T * nh, H, K, dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(1, T * nh, H, V, dtype=torch.bfloat16, requires_grad=True)
        g = torch.randn(1, T, H, dtype=torch.bfloat16, requires_grad=True)
        beta = torch.randn(1, T * nh, H, dtype=torch.bfloat16, requires_grad=True)
        losses.append(compiled(q, k, v, g, beta, cu))

    phase["stage"] = "bwd"
    for loss in reversed(losses):
        loss.backward()

    assert "bwd" not in calls, f"Expected 0 backward prepare_chunk_indices calls across 5 microbatches, got {calls}"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gdn_and_kda_beta_sigmoid_in_kernel_opcheck(monkeypatch, dtype: torch.dtype):
    import fla.ops.gated_delta_rule.chunk as gdn_chunk
    import fla.ops.kda.chunk as kda_chunk

    def stub_beta_sigmoid(x, scale=1.0, **_kw):
        # fused_beta_sigmoid_fwd always allocates float32 output even for fp16/bf16 inputs.
        return torch.sigmoid(x.float()) * scale

    def stub_gdn_fwd(q, k, v, g, beta, scale, initial_state, output_final_state, **_kw):
        g_out = g.float()
        A = k.new_empty(k.shape[0], k.shape[1], v.shape[2], 64)
        return g_out, v.clone(), A, None, None, g, None, None, None

    def stub_kda_fwd(q, k, v, g, beta, scale, initial_state, output_final_state, **_kw):
        g_out = g.float()
        Aqk = k.new_empty(k.shape[0], k.shape[1], v.shape[2], 64)
        Akk = k.new_empty(k.shape[0], k.shape[1], v.shape[2], 64)
        return v.clone(), None, g_out, Aqk, Akk, None, None, None, None, None, None, None

    monkeypatch.setattr(gdn_chunk, "fused_beta_sigmoid", stub_beta_sigmoid)
    monkeypatch.setattr(gdn_chunk, "chunk_gated_delta_rule_fwd", stub_gdn_fwd)
    monkeypatch.setattr(kda_chunk, "fused_beta_sigmoid", stub_beta_sigmoid)
    monkeypatch.setattr(kda_chunk, "chunk_kda_fwd", stub_kda_fwd)

    B, T, H, K, V = 1, 8, 2, 4, 4
    q = torch.randn(B, T, H, K, dtype=dtype)
    k = torch.randn(B, T, H, K, dtype=dtype)
    v = torch.randn(B, T, H, V, dtype=dtype)
    g = torch.randn(B, T, H, dtype=dtype)
    g_kda = torch.randn(B, T, H, K, dtype=dtype)
    beta = torch.randn(B, T, H, dtype=dtype)

    torch.library.opcheck(
        torch.ops.fla.chunk_gated_delta_rule_fwd,
        (
            q, k, v, g, beta, 0.5, None, False, False, None, None, None,
            False, False, None, None, True, False, None, None, None, None,
            64, False, False, False, True,
        ),
        test_utils=("test_faketensor",),
    )
    torch.library.opcheck(
        torch.ops.fla.chunk_kda_fwd,
        (
            q, k, v, g_kda, beta, None, None, 0.5, None, False,
            False, False, True, False, False, None, None, None,
            False, None, 64, False, False, None, None, None, None,
            False, None, True,
        ),
        test_utils=("test_faketensor",),
    )


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_rwkv7_fused_addcmul_partial_loss_xg_zero_grad_matches_eager(monkeypatch, backend: str):
    import fla.ops.rwkv7.fused_addcmul as rwkv7_addcmul

    def cpu_fwd(x, delta, xr, xw, xk, xv, xa, xg=None):
        return (
            x + delta * xr,
            x + delta * xw,
            x + delta * xk,
            x + delta * xv,
            x + delta * xa,
            x + delta * xg if xg is not None else None,
        )

    def cpu_bwd(delta, xr, xw, xk, xv, xa, xg, dyr, dyw, dyk, dyv, dya, dyg, x_dtype=None):
        dx = (dyr + dyw + dyk + dyv + dya + (dyg if dyg is not None else 0)).to(x_dtype or dyr.dtype)
        ddelta = dyr * xr + dyw * xw + dyk * xk + dyv * xv + dya * xa + (dyg * xg if (xg is not None and dyg is not None) else 0)
        dxr = (dyr * delta).sum(dim=(0, 1), keepdim=True, dtype=torch.float32)
        dxw = (dyw * delta).sum(dim=(0, 1), keepdim=True, dtype=torch.float32)
        dxk = (dyk * delta).sum(dim=(0, 1), keepdim=True, dtype=torch.float32)
        dxv = (dyv * delta).sum(dim=(0, 1), keepdim=True, dtype=torch.float32)
        dxa = (dya * delta).sum(dim=(0, 1), keepdim=True, dtype=torch.float32)
        dxg = (dyg * delta).sum(dim=(0, 1), keepdim=True, dtype=torch.float32) if dyg is not None else None
        return dx, ddelta, dxr, dxw, dxk, dxv, dxa, dxg

    monkeypatch.setattr(rwkv7_addcmul, "fused_addcmul_fwd", cpu_fwd)
    monkeypatch.setattr(rwkv7_addcmul, "fused_addcmul_bwd", cpu_bwd)

    torch.manual_seed(0)
    x_b = torch.randn(2, 4, 8)
    d_b = torch.randn(2, 4, 8)
    weights = [torch.randn(1, 1, 8) for _ in range(6)]

    def run(use_compile: bool):
        x = x_b.clone().requires_grad_(True)
        d = d_b.clone().requires_grad_(True)
        ws = [w.clone().requires_grad_(True) for w in weights]
        opt = torch.optim.AdamW(ws, lr=0.1, weight_decay=0.1)

        def fn(x, d, xr, xw, xk, xv, xa, xg):
            yr, *_ = rwkv7_addcmul.fused_addcmul_rwkv7(x, d, xr, xw, xk, xv, xa, xg)
            return yr.sum()

        runner = torch.compile(fn, backend=backend, fullgraph=True) if use_compile else fn
        loss = runner(x, d, *ws)
        loss.backward()
        xg_grad = ws[-1].grad.clone() if ws[-1].grad is not None else None
        opt.step()
        return xg_grad, ws[-1].detach().clone()

    xg_grad_e, xg_param_e = run(False)
    xg_grad_c, xg_param_c = run(True)
    assert xg_grad_e is not None and xg_grad_c is not None
    torch.testing.assert_close(xg_grad_c, xg_grad_e)
    torch.testing.assert_close(xg_param_c, xg_param_e)


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_log_linear_attn_varlen_output_final_state_max_sequence_length(monkeypatch, backend: str):
    import fla.ops.log_linear_attn.chunk as lla_chunk

    class _NoopKernel:
        def __getitem__(self, _grid):
            return lambda **_kwargs: None

    monkeypatch.setattr(lla_chunk, "chunkwise_fwd_kernel", _NoopKernel())
    monkeypatch.setattr(lla_chunk, "copy_last_chunk_kernel", _NoopKernel())
    monkeypatch.setattr(lla_chunk, "chunk_local_cumsum", lambda g, **_kw: g.float())

    T, G, H, K, V, L = 128, 2, 2, 64, 4, 4
    q = torch.randn(1, T, G, K)
    k = torch.randn(1, T, G, K)
    v = torch.randn(1, T, H, V)
    g = torch.randn(1, T, H)
    level_scales = torch.randn(1, T, H, L)
    cu = torch.tensor([0, 40, 128], dtype=torch.long)

    def fn(q, k, v, g, ls, cu):
        o, state = lla_chunk.chunk_log_linear_attn(
            q, k, v, g, ls, output_final_state=True, cu_seqlens=cu, max_sequence_length=128,
        )
        return o, state.ht

    # Explicitly verify fullgraph=True succeeds with default capture_dynamic_output_shape_ops=False.
    with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=False):
        o_c, ht_c = torch.compile(fn, backend=backend, fullgraph=True)(q, k, v, g, level_scales, cu)
    o_e, ht_e = fn(q, k, v, g, level_scales, cu)
    assert o_c.shape == o_e.shape
    assert ht_c.shape == ht_e.shape == (2, 3, H, K, V)


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_non_contiguous_qkv_zero_backward_contiguous_copies(monkeypatch, backend: str):
    import fla.ops.gated_delta_rule.chunk as gdn_chunk

    stage = {"in_bwd": False}
    bwd_non_contig_inputs: list[tuple[int, ...]] = []
    bwd_called = [0]

    def stub_gdn_fwd(q, k, v, g, beta, scale, initial_state, output_final_state, **_kw):
        g_out = g.float().clone()
        A = k.new_empty(k.shape[0], k.shape[1], v.shape[2], 64)
        return g_out, q * scale, A, None, None, g, None, None, None

    def spy_bwd(q, k, v, g, beta, A, initial_state, do, dht, scale, **_kw):
        bwd_called[0] += 1
        return do * scale, torch.zeros_like(k), torch.zeros_like(v), torch.zeros_like(beta), torch.zeros_like(g), None, None, None

    orig_make_contiguous = gdn_chunk.make_contiguous

    def spy_make_contiguous(x):
        if stage["in_bwd"] and isinstance(x, torch.Tensor) and not x.is_contiguous():
            bwd_non_contig_inputs.append(tuple(x.shape))
        return orig_make_contiguous(x)

    monkeypatch.setattr(gdn_chunk, "chunk_gated_delta_rule_fwd", stub_gdn_fwd)
    monkeypatch.setattr(gdn_chunk, "chunk_gated_delta_rule_bwd", spy_bwd)
    monkeypatch.setattr(gdn_chunk, "make_contiguous", spy_make_contiguous)

    B, T, H, D = 2, 8, 2, 4
    qkv = torch.randn(B, T, H, 3, D, requires_grad=True)
    g = torch.randn(B, T, H, requires_grad=True)
    beta = torch.randn(B, T, H, requires_grad=True)
    grad_weight = torch.randn(B, T, H, D)

    def fn(qkv, g, beta, grad_weight):
        q, k, v = qkv.unbind(dim=-2)
        assert not q.is_contiguous() and not k.is_contiguous() and not v.is_contiguous()
        o, _ = gdn_chunk.chunk_gated_delta_rule(q, k, v, g, beta)
        return (o * grad_weight).sum()

    loss = torch.compile(fn, backend=backend, fullgraph=True)(qkv, g, beta, grad_weight)
    stage["in_bwd"] = True
    loss.backward()
    assert bwd_called[0] == 1
    assert bwd_non_contig_inputs == [], f"Unexpected non-contiguous inputs copied in backward: {bwd_non_contig_inputs}"


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("dynamic", [False, True])
def test_causal_conv1d_cp_bwd_non_contiguous_input(monkeypatch, backend: str, dynamic: bool):
    import fla.modules.causal_conv1d.cp as conv_cp
    import fla.modules.causal_conv1d.ops as conv_ops
    from fla.ops.cp.context import FLACPContext

    bwd_dx_contiguous: list[bool] = []
    bwd_bt_seen: list[int] = []

    class _FwdKernel:
        def __getitem__(self, _grid):
            def _launch(*, x, y, weight, **_kw):
                y.copy_(x * weight[:, 0].view(1, 1, -1))
            return _launch

    class _BwdKernel:
        def __getitem__(self, _grid):
            def _launch(*, dy, dx, dw, weight, BT, **_kw):
                bwd_dx_contiguous.append(dx.is_contiguous())
                bwd_bt_seen.append(BT)
                dx.copy_(dy * weight[:, 0].view(1, 1, -1))
                if dw is not None:
                    dw.zero_()
            return _launch

    monkeypatch.setattr(conv_ops, "causal_conv1d_fwd_kernel", _FwdKernel())
    monkeypatch.setattr(conv_ops, "causal_conv1d_bwd_kernel", _BwdKernel())

    cu = torch.tensor([0, 8, 16], dtype=torch.int32)
    cp_ctx = FLACPContext(
        cu_seqlens=cu,
        pre_num_ranks=0,
        post_num_ranks=0,
        pre_num_conv_tokens=0,
        is_last_rank=True,
        is_first_rank=True,
        conv1d_kernel_size=3,
        group=None,
    )

    torch.manual_seed(0)
    x_base = torch.randn(1, 8, 16, requires_grad=True)
    w_base = torch.randn(8, 3, requires_grad=True)

    def run(use_compile: bool):
        x_leaf = x_base.detach().clone().requires_grad_(True)
        w = w_base.detach().clone().requires_grad_(True)

        def fn(x_in, weight):
            x_t = x_in.transpose(-1, -2)
            assert not x_t.is_contiguous()
            y = conv_cp.causal_conv1d_cp(x=x_t, weight=weight, cp_context=cp_ctx, chunk_size=32)
            return y

        runner = torch.compile(fn, backend=backend, fullgraph=True, dynamic=dynamic) if use_compile else fn
        y = runner(x_leaf, w)
        y.sum().backward()
        return y.detach(), x_leaf.grad.detach()

    y_e, gx_e = run(False)
    bwd_dx_contiguous.clear()
    bwd_bt_seen.clear()
    y_c, gx_c = run(True)
    assert bwd_dx_contiguous == [True]
    assert bwd_bt_seen == [32]
    torch.testing.assert_close(y_c, y_e)
    torch.testing.assert_close(gx_c, gx_e)


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("explicit_out", [False, True])
def test_precond_kda_inplace_non_contiguous_v_and_out(monkeypatch, backend: str, explicit_out: bool):
    import fla.ops.precond_kda.fused_recurrent as pkda_fr

    class _ContiguousPointerKernel:
        """Emulates fused_recurrent_precond_kda_fwd_kernel contiguous flat writes into o."""

        def __getitem__(self, _grid):
            def _launch(*, v, o, h0, ht, a0, at, **_kw):
                assert v.is_contiguous(), "kernel requires contiguous v"
                assert o.is_contiguous(), "kernel writes o with contiguous pointer arithmetic"
                o.copy_(v * 2.0 + 0.5)
                if ht is not None and h0 is not None and ht is not h0:
                    ht.copy_(h0 + 1.0)
                elif ht is not None:
                    ht.add_(1.0)
                if at is not None and a0 is not None and at is not a0:
                    at.copy_(a0 + 1.0)
                elif at is not None:
                    at.add_(1.0)
            return _launch

    monkeypatch.setattr(pkda_fr, "fused_recurrent_precond_kda_fwd_kernel", _ContiguousPointerKernel())

    torch.manual_seed(0)
    B, T, H, K, V = 2, 4, 2, 8, 8
    q = torch.randn(B, T, H, K)
    k = torch.randn(B, T, H, K)
    v_storage = torch.randn(B, T, V, H)
    g = torch.randn(B, T, H, K)
    g_atk = torch.randn(B, T, H, K)
    beta_atk = torch.randn(B, T, H)
    beta = torch.randn(B, T, H)
    h0_base = torch.randn(B, H, K, V)
    a0_base = torch.randn(B, H, K)

    def run(use_compile: bool):
        h0 = h0_base.clone()
        a0 = a0_base.clone()
        v_nc = v_storage.clone().transpose(-1, -2)
        assert not v_nc.is_contiguous()
        out_buf = torch.empty(B, T, V, H).transpose(-1, -2) if explicit_out else None
        if out_buf is not None:
            assert not out_buf.is_contiguous()

        def fn(q, k, v, g, g_atk, beta_atk, beta, h0, a0, out):
            return pkda_fr.fused_recurrent_precond_kda_fwd(
                q=q, k=k, v=v, g=g, g_atk=g_atk, beta_atk=beta_atk, beta=beta,
                scale=1.0, initial_state=h0, initial_A_state=a0,
                output_final_state=True, inplace_final_state=True, out=out,
            )

        runner = torch.compile(fn, backend=backend, fullgraph=True) if use_compile else fn
        o, ht, at = runner(q, k, v_nc, g, g_atk, beta_atk, beta, h0, a0, out_buf)
        if out_buf is not None:
            assert o is out_buf
        return o, ht, at

    o_e, ht_e, at_e = run(False)
    o_c, ht_c, at_c = run(True)
    torch.testing.assert_close(o_c, o_e)
    torch.testing.assert_close(ht_c, ht_e)
    torch.testing.assert_close(at_c, at_e)


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("op_name", ["gdn", "kda"])
def test_varlen_multi_microbatch_zero_backward_index_rebuilds(monkeypatch, backend: str, op_name: str):
    import fla.ops.gated_delta_rule.chunk as gdn_chunk
    import fla.ops.kda.chunk as kda_chunk
    import fla.ops.utils.index as index_mod

    stage = {"phase": "fwd"}
    segmented_calls: list[str] = []
    orig_segmented_arange = index_mod._segmented_arange

    def spy_segmented_arange(counts):
        segmented_calls.append(stage["phase"])
        return orig_segmented_arange(counts)

    monkeypatch.setattr(index_mod, "_segmented_arange", spy_segmented_arange)

    if op_name == "gdn":
        def stub_fwd(q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens=None, chunk_indices=None, **_kw):
            assert chunk_indices is not None
            A = k.new_empty(k.shape[0], k.shape[1], v.shape[2], 64)
            return g.float().clone(), v * scale, A, None, None, beta, None, None, None

        def stub_bwd(q, k, v, g, beta, A, initial_state, do, dht, scale, cu_seqlens=None, chunk_indices=None, **_kw):
            assert chunk_indices is not None
            return torch.zeros_like(q), torch.zeros_like(k), do * scale, torch.zeros_like(beta), torch.zeros_like(g), None, None, None

        monkeypatch.setattr(gdn_chunk, "chunk_gated_delta_rule_fwd", stub_fwd)
        monkeypatch.setattr(gdn_chunk, "chunk_gated_delta_rule_bwd", stub_bwd)

        def fn(q, k, v, g, beta, cu):
            o, _ = gdn_chunk.chunk_gated_delta_rule(q, k, v, g, beta, cu_seqlens=cu)
            return o.sum()
    else:
        def stub_fwd(q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens=None, chunk_indices=None, **_kw):
            assert chunk_indices is not None
            Aqk = k.new_empty(k.shape[0], k.shape[1], v.shape[2], 64)
            Akk = k.new_empty(k.shape[0], k.shape[1], v.shape[2], 64)
            return v * scale, None, g.float().clone(), Aqk, Akk, None, None, None, None, None, None, None

        def stub_bwd(q, k, v, beta, Aqk, Akk, scale, initial_state, do, dht, g, cu_seqlens=None, chunk_indices=None, **_kw):
            assert chunk_indices is not None
            return torch.zeros_like(q), torch.zeros_like(k), do * scale, torch.zeros_like(beta), torch.zeros_like(g), None, None, None

        monkeypatch.setattr(kda_chunk, "chunk_kda_fwd", stub_fwd)
        monkeypatch.setattr(kda_chunk, "chunk_kda_bwd", stub_bwd)

        def fn(q, k, v, g, beta, cu):
            o, _ = kda_chunk.chunk_kda(q, k, v, g, beta, cu_seqlens=cu)
            return o.sum()

    import gc

    from fla.utils.custom_op import _CPU_VARLEN_CACHE, _CPU_VARLEN_LIVE

    _CPU_VARLEN_CACHE.clear()
    _CPU_VARLEN_LIVE.clear()
    compiled = torch.compile(fn, backend=backend, fullgraph=True)
    losses = []
    # 9 distinct microbatches exceeds FLA_TENSOR_CACHE_SIZE (default 4).
    for i in range(9):
        T = 16
        q = torch.randn(1, T, 2, 4, requires_grad=True)
        k = torch.randn(1, T, 2, 4, requires_grad=True)
        v = torch.randn(1, T, 2, 4, requires_grad=True)
        g = torch.randn(1, T, 2, 4, requires_grad=True) if op_name == "kda" else torch.randn(1, T, 2, requires_grad=True)
        beta = torch.randn(1, T, 2, requires_grad=True)
        cu = torch.tensor([0, 2 + i, T], dtype=torch.int32)
        losses.append(compiled(q, k, v, g, beta, cu))

    stage["phase"] = "bwd"
    for loss in reversed(losses):
        loss.backward()
    losses.clear()
    del cu, loss
    gc.collect()

    assert segmented_calls.count("fwd") == 9
    assert "bwd" not in segmented_calls, f"Unexpected backward _segmented_arange rebuilds: {segmented_calls}"
    assert len(_CPU_VARLEN_LIVE) == 0


def test_custom_op_ctx_meta_token_cache_canonicalization_and_gc(monkeypatch):
    import gc
    import weakref

    from torch._subclasses.fake_tensor import FakeTensorMode

    from fla import utils
    from fla.utils import tensor_cache
    from fla.utils.custom_op import (
        _BWD_CU_CACHE,
        _CPU_VARLEN_CACHE,
        _CPU_VARLEN_LIVE,
        _OP_CACHE_STORE,
        _lookup_bwd_cu_cache,
        _publish_bwd_cu_cache,
        _varlen_meta_token_op,
        custom_op_ctx,
        varlen_meta_token,
    )
    from fla.utils.decorators import _enter_op_cache

    assert varlen_meta_token(None) is None
    # On forward-only (`no_grad` / `inference_mode`) CPU-eligible paths,
    # `varlen_meta_token` returns None so zero extra graph nodes are emitted and
    # `_CPU_VARLEN_CACHE` handles sharing; when grad is enabled it emits a 0-byte
    # SSA token so autograd leases bind directly to `ctx.save_for_backward`.
    with torch.no_grad():
        assert varlen_meta_token(torch.tensor([0, 4], dtype=torch.int32)) is None
    with torch.inference_mode():
        assert varlen_meta_token(torch.tensor([0, 4], dtype=torch.int32)) is None
    assert varlen_meta_token(torch.tensor([0, 4], dtype=torch.int32)) is not None

    calls = {"n": 0}

    @tensor_cache
    def compute(cu, chunk_size=64, cu_cpu=None):
        calls["n"] += 1
        return cu + chunk_size

    @tensor_cache
    def identity_on_cpu(cu):
        calls["n"] += 1
        return cu

    @tensor_cache
    def returning_view(cu):
        calls["n"] += 1
        return cu.view(-1)

    ref = torch.empty(1)

    # 9 distinct tokens from _varlen_meta_token_op each carry their own op_cache without evicting one another.
    tensors = [torch.tensor([0, i + 1], dtype=torch.int32) for i in range(9)]
    tokens = []
    outs = []
    for t in tensors:
        token = _varlen_meta_token_op(t)
        with custom_op_ctx(ref, meta_token=token):
            outs.append(compute(t, 64))
            tokens.append(token)
    assert calls["n"] == 9

    # Paired backward contexts hit canonicalized positional/keyword arguments via meta_token.
    for t, out, token in zip(tensors, outs, tokens, strict=True):
        with custom_op_ctx(ref, meta_token=token):
            assert compute(cu=t, chunk_size=64, cu_cpu=None) is out
    assert calls["n"] == 9

    # Separate tokens are strictly isolated (never share op_cache across tokens).
    token_iso = _varlen_meta_token_op(tensors[0])
    with custom_op_ctx(ref, meta_token=token_iso):
        assert compute(tensors[0], 64) is not outs[0]
    assert calls["n"] == 10
    del token_iso

    # Distinct view wrappers over the same storage share an entry within a paired fwd/bwd,
    # different offsets miss, and in-place base mutations invalidate immediately.
    base = torch.tensor([-1, 0, 6, 16, -1], dtype=torch.int32)
    v1 = base[1:4]
    v2 = base[1:4]
    v_other = base[0:3]
    view_token = _varlen_meta_token_op(v1)
    with custom_op_ctx(ref, meta_token=view_token):
        out1 = compute(v1, 64)
    with custom_op_ctx(ref, meta_token=view_token):
        assert compute(v2, 64) is out1
        assert calls["n"] == 11
        out_other = compute(v_other, 64)
        assert out_other is not out1
        assert calls["n"] == 12
        base[2] = 9
        assert compute(v2, 64) is not out1
        assert calls["n"] == 13

    # Backward-only cache (_BWD_CU_CACHE) shares without saving meta_token and evicts on GC.
    bwd_cu = torch.tensor([0, 8, 16], dtype=torch.int32)
    bwd_cache = {"k": "v"}
    _publish_bwd_cu_cache(bwd_cu, bwd_cache)
    assert _lookup_bwd_cu_cache(bwd_cu) == bwd_cache
    bwd_cu[1] = 10  # version bump invalidates immediately
    assert _lookup_bwd_cu_cache(bwd_cu) is None
    _publish_bwd_cu_cache(bwd_cu, bwd_cache)
    del bwd_cu
    gc.collect()
    assert len(_BWD_CU_CACHE) == 0

    # _CPU_VARLEN_CACHE stays strictly bounded by FLA_TENSOR_CACHE_SIZE and never pins inputs.
    _CPU_VARLEN_CACHE.clear()
    _CPU_VARLEN_LIVE.clear()
    cpu_cu_refs = []
    for i in range(16):
        cu_tmp = torch.tensor([0, i + 1, 32], dtype=torch.int32)
        cpu_cu_refs.append(weakref.ref(cu_tmp))
        with custom_op_ctx(ref, cu_seqlens=cu_tmp):
            compute(cu_tmp, 64)
        del cu_tmp
    gc.collect()
    assert all(r() is None for r in cpu_cu_refs)
    assert len(_CPU_VARLEN_CACHE) <= utils.FLA_TENSOR_CACHE_SIZE
    assert len(_CPU_VARLEN_LIVE) == 0

    # Self-returning and aliasing-view-returning helpers must not pin input storage past GC.
    storage_ref = weakref.ref(base.untyped_storage())
    alias_token = _varlen_meta_token_op(v1)
    with custom_op_ctx(ref, meta_token=alias_token):
        returning_view(v1)
    del out1, out_other, v1, v2, v_other, base, view_token, alias_token
    gc.collect()
    assert storage_ref() is None

    t_self = torch.tensor([0, 16], dtype=torch.int32)
    ref_self = weakref.ref(t_self)
    self_token = _varlen_meta_token_op(t_self)
    with custom_op_ctx(ref, meta_token=self_token):
        assert identity_on_cpu(t_self) is t_self
    del t_self, self_token
    gc.collect()
    assert ref_self() is None

    # Dropping tokens immediately evicts _OP_CACHE_STORE entries via refcounting even with gc disabled.
    gc.disable()
    try:
        del token
        tokens.clear()
        assert len(_OP_CACHE_STORE) == 0
    finally:
        gc.enable()

    # FakeTensor inputs bypass invocation-scoped caching.
    prev_calls = calls["n"]
    with _enter_op_cache({}), FakeTensorMode():
        ft = torch.tensor([0, 6, 16], dtype=torch.int32)
        compute(ft, 64)
        compute(ft, 64)
    assert calls["n"] == prev_calls + 2

    # FLA_TENSOR_CACHE_SIZE <= 0 disables invocation-scoped caching and never crashes decoration.
    t = torch.tensor([0, 8], dtype=torch.int32)
    monkeypatch.setattr(utils, "FLA_TENSOR_CACHE_SIZE", 0)
    disabled_token = _varlen_meta_token_op(t)
    with custom_op_ctx(ref, meta_token=disabled_token):
        out_a = compute(t, 64)
        out_b = compute(t, 64)
    assert out_a is not out_b
    assert len(_OP_CACHE_STORE) == 0
    del disabled_token

    import fla.utils.decorators as dec_mod

    monkeypatch.setattr(dec_mod, "FLA_TENSOR_CACHE_SIZE", -1)

    @tensor_cache
    def neg_size_fn(x):
        return x + 1

    r1 = neg_size_fn(t)
    r2 = neg_size_fn(t)
    assert r1 is not r2


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("max_seq_len", [None, 128])
def test_log_linear_attn_varlen_backward_zero_host_sync(monkeypatch, backend: str, max_seq_len: int | None):
    import fla.ops.log_linear_attn.chunk as lla_chunk

    class _NoopKernel:
        def __getitem__(self, _grid):
            return lambda **_kwargs: None

    monkeypatch.setattr(lla_chunk, "chunkwise_fwd_kernel", _NoopKernel())
    monkeypatch.setattr(lla_chunk, "chunkwise_bwd_kernel_hdqgl", _NoopKernel())
    monkeypatch.setattr(lla_chunk, "chunkwise_bwd_kernel_dhg", _NoopKernel())
    monkeypatch.setattr(lla_chunk, "chunkwise_bwd_kernel_dkg", _NoopKernel())
    monkeypatch.setattr(lla_chunk, "chunkwise_bwd_kernel_dv", _NoopKernel())
    monkeypatch.setattr(lla_chunk, "chunkwise_bwd_kernel_diag", _NoopKernel())
    monkeypatch.setattr(lla_chunk, "chunk_local_cumsum", lambda g, **_kw: g.float().clone())

    stage = {"in_bwd": False}
    bwd_diff_calls = [0]
    orig_diff = torch.diff

    def spy_diff(*args, **kwargs):
        if stage["in_bwd"]:
            bwd_diff_calls[0] += 1
        return orig_diff(*args, **kwargs)

    monkeypatch.setattr(torch, "diff", spy_diff)

    T, G, H, K, V, L = 128, 2, 2, 64, 4, 4
    q = torch.randn(1, T, G, K, requires_grad=True)
    k = torch.randn(1, T, G, K, requires_grad=True)
    v = torch.randn(1, T, H, V, requires_grad=True)
    g = torch.randn(1, T, H, requires_grad=True)
    ls = torch.randn(1, T, H, L, requires_grad=True)
    cu = torch.tensor([0, 40, 128], dtype=torch.long)

    def fn(q, k, v, g, ls, cu):
        o, _ = lla_chunk.chunk_log_linear_attn(
            q, k, v, g, ls, output_final_state=False, cu_seqlens=cu, max_sequence_length=max_seq_len,
        )
        return o.sum()

    compiled = torch.compile(fn, backend=backend, fullgraph=True)
    loss = compiled(q, k, v, g, ls, cu)
    stage["in_bwd"] = True
    loss.backward()
    assert bwd_diff_calls[0] == 0, f"Expected 0 backward torch.diff calls, got {bwd_diff_calls[0]}"


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_slstm_bwd_recurrent_weight_contiguous_stride(monkeypatch, backend: str, dynamic: bool, dtype: torch.dtype):
    import fla.ops.slstm.fused_recurrent as slstm_fr

    class _FwdKernel:
        def __getitem__(self, _grid):
            def _launch(*, x, y, gs, cs, ns, ms, ht, ct, nt, mt, **_kw):
                y.copy_(x[:, :, 0])
                gs.copy_(x.float())
                cs.fill_(1.0)
                ns.fill_(2.0)
                ms.zero_()
                for t in (ht, ct, nt, mt):
                    if t is not None:
                        t.zero_()
            return _launch

    class _BwdKernel:
        def __getitem__(self, _grid):
            def _launch(*, dy, dgs, dh0, dc0, dn0, **_kw):
                dgs.copy_(dy.float().unsqueeze(2).expand_as(dgs))
                for t in (dh0, dc0, dn0):
                    if t is not None:
                        t.zero_()
            return _launch

    monkeypatch.setattr(slstm_fr, "fused_recurrent_slstm_fwd_kernel", _FwdKernel())
    monkeypatch.setattr(slstm_fr, "fused_recurrent_slstm_bwd_kernel", _BwdKernel())

    torch.manual_seed(0)
    B, T, H, D = 2, 6, 2, 16
    x_base = torch.randn(B, T, 4, H, D, dtype=dtype)
    w_base = torch.randn(H, 4, D, D, dtype=dtype)

    def run(use_compile: bool):
        x = x_base.clone().requires_grad_(True)
        w = w_base.clone().requires_grad_(True)

        def fn(x_in, w_in):
            y, _ = slstm_fr.fused_recurrent_slstm(x_in, w_in)
            return y

        runner = torch.compile(fn, backend=backend, fullgraph=True, dynamic=dynamic) if use_compile else fn
        y = runner(x, w)
        y.float().sum().backward()
        return y.detach(), x.grad.detach(), w.grad.detach()

    y_e, gx_e, gw_e = run(False)
    y_c, gx_c, gw_c = run(True)
    assert gw_c.is_contiguous()
    torch.testing.assert_close(y_c, y_e)
    torch.testing.assert_close(gx_c, gx_e)
    torch.testing.assert_close(gw_c, gw_e)


@pytest.mark.parametrize("backend", ["eager_direct", "aot_eager", "inductor"])
def test_cyfa_bwd_qk_rmsnorm_no_output_aliasing(monkeypatch, backend: str):
    import fla.ops.cyfa.chunk as cyfa_chunk

    class _QKNormBwdKernel:
        def __getitem__(self, _grid):
            def _launch(q, k, dq_out, dk_out, _qw, _kw, _qr, _kr, dq, dk, dweight, **_kwargs):
                dq.copy_(dq_out)
                dk.copy_(dk_out)
                dweight[0].fill_(1.5)
                dweight[1].fill_(2.5)
            return _launch

    monkeypatch.setattr(cyfa_chunk, "get_multiprocessor_count", lambda _idx: 2)
    monkeypatch.setattr(
        cyfa_chunk,
        "validate_cyfa_inputs",
        lambda q, k, v, g, delta, beta, readout, require_cuda=False: readout.shape[-1] + 1,
    )
    monkeypatch.setattr(cyfa_chunk, "_chunk_cyfa_qk_norm_bwd_kernel", _QKNormBwdKernel())
    monkeypatch.setattr(
        cyfa_chunk,
        "qk_rmsnorm_fwd",
        lambda q, k, qw, kw, *_a, **_kw: (
            q.clone(),
            k.clone(),
            torch.ones(q.numel() // q.shape[-1], dtype=torch.float32),
            torch.ones(k.numel() // k.shape[-1], dtype=torch.float32),
        ),
    )
    monkeypatch.setattr(cyfa_chunk, "chunk_local_cumsum", lambda g, **_kw: g.float().clone())
    monkeypatch.setattr(cyfa_chunk, "chunk_global_cumsum", lambda x, **_kw: x.float().clone())
    monkeypatch.setattr(cyfa_chunk, "cyfa_clock_cumsum", lambda delta, **_kw: delta.float().clone())
    monkeypatch.setattr(
        cyfa_chunk,
        "_point_write",
        lambda lambdas, _beta, M, dtype: torch.zeros((*lambdas.shape, M), dtype=dtype),
    )
    monkeypatch.setattr(
        cyfa_chunk,
        "_scalar_decay_fused_readout_fwd",
        lambda *, q, write, **_kw: (
            torch.zeros((*q.shape[:-1], write.shape[-1]), dtype=q.dtype),
            torch.zeros((*q.shape[:-1], write.shape[-1]), dtype=q.dtype),
            None,
        ),
    )
    monkeypatch.setattr(
        cyfa_chunk,
        "_scalar_decay_fwd",
        lambda *, v, **_kw: (v.clone(), None),
    )
    monkeypatch.setattr(
        cyfa_chunk,
        "_scalar_decay_bwd",
        lambda *, q, k, v, g_cumsum, do, **_kw: (
            torch.ones_like(q),
            torch.ones_like(k),
            torch.ones_like(v),
            torch.zeros_like(g_cumsum),
            None,
        ),
    )
    monkeypatch.setattr(
        cyfa_chunk,
        "_readout_backward",
        lambda lambdas, dweights, raw_logits, _rt: (
            torch.zeros_like(raw_logits),
            torch.zeros_like(raw_logits),
            torch.ones_like(raw_logits),
            torch.zeros_like(lambdas),
        ),
    )
    monkeypatch.setattr(
        cyfa_chunk,
        "_readout_table_grad_dual",
        lambda _l, _p, _dw, _dl, _rl, rt: torch.zeros_like(rt),
    )
    monkeypatch.setattr(
        cyfa_chunk,
        "_point_write_backward",
        lambda _dwk, _dwv, lambdas, beta: (torch.zeros_like(lambdas), torch.zeros_like(beta)),
    )

    B, T, H, K, V, M = 1, 8, 2, 16, 16, 4
    q = torch.randn(B, T, H, K, requires_grad=True)
    k = torch.randn(B, T, H, K, requires_grad=True)
    v = torch.randn(B, T, H, V, requires_grad=True)
    g = torch.randn(B, T, H, requires_grad=True)
    delta = torch.randn(B, T, H, requires_grad=True)
    beta = torch.randn(B, T, H, requires_grad=True)
    readout = torch.randn(H, M - 1, requires_grad=True)
    q_norm_weight = torch.randn(K, requires_grad=True)
    k_norm_weight = torch.randn(K, requires_grad=True)

    if backend == "eager_direct":
        rstd = torch.ones(B * T * H, dtype=torch.float32)
        raw = torch.zeros(B, T, H, M)
        readout_table = cyfa_chunk.build_readout_table(readout.detach())
        outs = cyfa_chunk._chunk_cyfa_bwd_op(
            q.detach(), k.detach(), v.detach(), q_norm_weight.detach(), k_norm_weight.detach(),
            delta.detach(), beta.detach(), g.detach(), delta.detach(), readout_table,
            raw, raw, None, None, None, rstd, rstd,
            torch.ones_like(v), None, None, None,
            1e-6, 1e-6, 1.0, None, None, True,
        )
        dq_w, dk_w = outs[7], outs[8]
        assert dq_w.untyped_storage().data_ptr() != dk_w.untyped_storage().data_ptr()
        assert torch.allclose(dq_w, torch.full((K,), 3.0))
        assert torch.allclose(dk_w, torch.full((K,), 5.0))
        return

    def fn(q, k, v, g, delta, beta, readout_in, q_norm_weight, k_norm_weight):
        out, _ = cyfa_chunk.chunk_cyfa(
            q=q, k=k, v=v, g=g, delta=delta, beta=beta,
            readout=readout_in,
            q_norm_weight=q_norm_weight,
            k_norm_weight=k_norm_weight,
            q_norm_eps=1e-6,
            k_norm_eps=1e-6,
        )
        return out.sum()

    compiled = torch.compile(fn, backend=backend, fullgraph=True)
    loss = compiled(q, k, v, g, delta, beta, readout, q_norm_weight, k_norm_weight)
    loss.backward()
    assert q_norm_weight.grad is not None and k_norm_weight.grad is not None
    assert q_norm_weight.grad.untyped_storage().data_ptr() != k_norm_weight.grad.untyped_storage().data_ptr()
    torch.testing.assert_close(q_norm_weight.grad, torch.full((K,), 3.0))
    torch.testing.assert_close(k_norm_weight.grad, torch.full((K,), 5.0))


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("view_kind", ["slice", "reshape"])
@pytest.mark.parametrize("op_name", ["gdn", "kda", "gdp", "log_linear"])
def test_varlen_contiguous_view_zero_backward_rebuilds(monkeypatch, backend: str, view_kind: str, op_name: str):
    import fla.ops.gated_delta_product.chunk as gdp_chunk
    import fla.ops.gated_delta_rule.chunk as gdn_chunk
    import fla.ops.kda.chunk as kda_chunk
    import fla.ops.log_linear_attn.chunk as lla_chunk
    import fla.ops.utils.index as index_mod

    stage = {"in_bwd": False}
    bwd_rebuilds = [0]
    orig_segmented_arange = index_mod._segmented_arange
    orig_diff = torch.diff

    def spy_segmented_arange(counts):
        if stage["in_bwd"]:
            bwd_rebuilds[0] += 1
        return orig_segmented_arange(counts)

    def spy_diff(*args, **kwargs):
        if stage["in_bwd"]:
            bwd_rebuilds[0] += 1
        return orig_diff(*args, **kwargs)

    monkeypatch.setattr(index_mod, "_segmented_arange", spy_segmented_arange)
    monkeypatch.setattr(torch, "diff", spy_diff)

    def make_cu(T: int, dtype: torch.dtype) -> torch.Tensor:
        if view_kind == "slice":
            cu = torch.tensor([-1, 0, T // 3, T, -1], dtype=dtype)[1:4]
        else:
            cu = torch.tensor([[0, T // 3, T]], dtype=dtype).reshape(-1)
        assert cu.is_contiguous()
        assert cu._base is not None
        return cu

    if op_name == "gdn":
        monkeypatch.setattr(
            gdn_chunk,
            "chunk_gated_delta_rule_fwd",
            lambda q, k, v, g, beta, scale, *_a, **_kw: (
                g.float().clone(), v * scale, k.new_empty(k.shape[0], k.shape[1], v.shape[2], 64),
                None, None, beta, None, None, None,
            ),
        )
        monkeypatch.setattr(
            gdn_chunk,
            "chunk_gated_delta_rule_bwd",
            lambda *, q, k, v, g, beta, do, scale, **_kw: (
                torch.zeros_like(q), torch.zeros_like(k), do * scale,
                torch.zeros_like(beta), torch.zeros_like(g), None, None, None,
            ),
        )
        T = 16
        cu = make_cu(T, torch.int32)
        inputs = (
            torch.randn(1, T, 2, 4, requires_grad=True),
            torch.randn(1, T, 2, 4, requires_grad=True),
            torch.randn(1, T, 2, 4, requires_grad=True),
            torch.randn(1, T, 2, requires_grad=True),
            torch.randn(1, T, 2, requires_grad=True),
            cu,
        )

        def fn(q, k, v, g, beta, cu):
            return gdn_chunk.chunk_gated_delta_rule(q, k, v, g, beta, cu_seqlens=cu)[0].sum()
    elif op_name == "kda":
        monkeypatch.setattr(
            kda_chunk,
            "chunk_kda_fwd",
            lambda q, k, v, g, beta, scale, *_a, **_kw: (
                v * scale, None, g.float().clone(),
                k.new_empty(k.shape[0], k.shape[1], v.shape[2], 64),
                k.new_empty(k.shape[0], k.shape[1], v.shape[2], 64),
                None, None, None, None, None, None, None,
            ),
        )
        monkeypatch.setattr(
            kda_chunk,
            "chunk_kda_bwd",
            lambda *, q, k, v, beta, scale, do, g, **_kw: (
                torch.zeros_like(q), torch.zeros_like(k), do * scale,
                torch.zeros_like(beta), torch.zeros_like(g), None, None, None,
            ),
        )
        T = 16
        cu = make_cu(T, torch.int32)
        inputs = (
            torch.randn(1, T, 2, 4, requires_grad=True),
            torch.randn(1, T, 2, 4, requires_grad=True),
            torch.randn(1, T, 2, 4, requires_grad=True),
            torch.randn(1, T, 2, 4, requires_grad=True),
            torch.randn(1, T, 2, requires_grad=True),
            cu,
        )

        def fn(q, k, v, g, beta, cu):
            return kda_chunk.chunk_kda(q, k, v, g, beta, cu_seqlens=cu)[0].sum()
    elif op_name == "gdp":
        monkeypatch.setattr(
            gdp_chunk,
            "chunk_gated_delta_product_fwd",
            lambda *, q, k, v, g, beta, scale, num_householder, **_kw: (
                g.float().clone(),
                beta.float().clone(),
                v[:, ::num_householder] * scale,
                k.new_empty(k.shape[0], k.shape[1], k.shape[2], 64),
                None,
                None,
            ),
        )
        monkeypatch.setattr(
            gdp_chunk,
            "chunk_gated_delta_product_bwd",
            lambda *, q, k, v, beta, **_kw: (
                torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v),
                torch.zeros_like(beta), torch.zeros_like(q[..., 0], dtype=torch.float32), None,
            ),
        )
        T = 16
        cu = make_cu(T, torch.int32)
        inputs = (
            torch.randn(1, T, 2, 4, dtype=torch.bfloat16, requires_grad=True),
            torch.randn(1, T * 2, 2, 4, dtype=torch.bfloat16, requires_grad=True),
            torch.randn(1, T * 2, 2, 4, dtype=torch.bfloat16, requires_grad=True),
            torch.randn(1, T, 2, dtype=torch.bfloat16, requires_grad=True),
            torch.randn(1, T * 2, 2, dtype=torch.bfloat16, requires_grad=True),
            cu,
        )

        def fn(q, k, v, g, beta, cu):
            return gdp_chunk.chunk_gated_delta_product(
                q, k, v, g, beta, num_householder=2, cu_seqlens=cu,
            )[0].float().sum()
    else:
        class _NoopKernel:
            def __getitem__(self, _grid):
                return lambda **_kwargs: None

        monkeypatch.setattr(lla_chunk, "chunkwise_fwd_kernel", _NoopKernel())
        monkeypatch.setattr(lla_chunk, "chunkwise_bwd_kernel_hdqgl", _NoopKernel())
        monkeypatch.setattr(lla_chunk, "chunkwise_bwd_kernel_dhg", _NoopKernel())
        monkeypatch.setattr(lla_chunk, "chunkwise_bwd_kernel_dkg", _NoopKernel())
        monkeypatch.setattr(lla_chunk, "chunkwise_bwd_kernel_dv", _NoopKernel())
        monkeypatch.setattr(lla_chunk, "chunkwise_bwd_kernel_diag", _NoopKernel())
        monkeypatch.setattr(lla_chunk, "chunk_local_cumsum", lambda g, **_kw: g.float().clone())

        T = 128
        cu = make_cu(T, torch.long)
        inputs = (
            torch.randn(1, T, 2, 64, requires_grad=True),
            torch.randn(1, T, 2, 64, requires_grad=True),
            torch.randn(1, T, 2, 4, requires_grad=True),
            torch.randn(1, T, 2, requires_grad=True),
            torch.randn(1, T, 2, 4, requires_grad=True),
            cu,
        )

        def fn(q, k, v, g, ls, cu):
            return lla_chunk.chunk_log_linear_attn(
                q, k, v, g, ls, output_final_state=False, cu_seqlens=cu,
            )[0].sum()

    compiled = torch.compile(fn, backend=backend, fullgraph=True)
    loss = compiled(*inputs)
    stage["in_bwd"] = True
    loss.backward()
    assert bwd_rebuilds[0] == 0, f"Expected 0 backward metadata rebuilds for {op_name} ({view_kind}), got {bwd_rebuilds[0]}"


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("train", [False, True])
def test_inductor_buffer_reuse_no_stale_chunk_indices(monkeypatch, dynamic: bool, train: bool):
    """Inductor may reuse a dead intermediate cu_seqlens buffer (same storage and
    _version == 0, overwritten bytes) across consecutive custom_op calls.
    Invocation-scoped caching must never return stale chunk indices from the earlier call."""
    import gc

    import fla.modules.causal_conv1d.cp as conv_cp
    import fla.modules.causal_conv1d.ops as conv_ops
    from fla.ops.cp.context import FLACPContext
    from fla.utils.custom_op import _OP_CACHE_STORE

    seen_num_chunks: list[int] = []

    class _PoisonedFwdKernel:
        def __getitem__(self, _grid):
            def _launch(*, x, y, weight, cu_seqlens, chunk_indices, BT, **_kw):
                y.fill_(float("nan"))
                seen_num_chunks.append(len(chunk_indices))
                for idx_n, idx_t in chunk_indices.tolist():
                    bos = int(cu_seqlens[idx_n].item())
                    eos = int(cu_seqlens[idx_n + 1].item())
                    start = bos + idx_t * BT
                    end = min(start + BT, eos)
                    y[:, start:end, :] = x[:, start:end, :] * weight[:, 0].view(1, 1, -1)
            return _launch

    class _PoisonedBwdKernel:
        def __getitem__(self, _grid):
            def _launch(*, dy, dx, dw, weight, cu_seqlens, chunk_indices, BT, **_kw):
                dx.fill_(float("nan"))
                for idx_n, idx_t in chunk_indices.tolist():
                    bos = int(cu_seqlens[idx_n].item())
                    eos = int(cu_seqlens[idx_n + 1].item())
                    start = bos + idx_t * BT
                    end = min(start + BT, eos)
                    dx[:, start:end, :] = dy[:, start:end, :] * weight[:, 0].view(1, 1, -1)
                if dw is not None:
                    dw.zero_()
            return _launch

    monkeypatch.setattr(conv_ops, "causal_conv1d_fwd_kernel", _PoisonedFwdKernel())
    monkeypatch.setattr(conv_ops, "causal_conv1d_bwd_kernel", _PoisonedBwdKernel())

    def fn(x1, x2, w, cu_raw1, cu_raw2):
        cu1 = cu_raw1 - 1
        cp1 = FLACPContext(
            cu_seqlens=cu1,
            pre_num_ranks=0,
            post_num_ranks=0,
            pre_num_conv_tokens=0,
            is_last_rank=True,
            is_first_rank=True,
            conv1d_kernel_size=3,
            group=None,
        )
        y1 = conv_cp.causal_conv1d_cp(x=x1, weight=w, cp_context=cp1, chunk_size=64)
        cu2 = cu_raw2 - 1
        cp2 = FLACPContext(
            cu_seqlens=cu2,
            pre_num_ranks=0,
            post_num_ranks=0,
            pre_num_conv_tokens=0,
            is_last_rank=True,
            is_first_rank=True,
            conv1d_kernel_size=3,
            group=None,
        )
        y2 = conv_cp.causal_conv1d_cp(x=x2, weight=w, cp_context=cp2, chunk_size=64)
        return y1 + y2

    torch.manual_seed(0)
    x1 = torch.randn(1, 128, 8, requires_grad=train)
    x2 = torch.randn(1, 128, 8, requires_grad=train)
    w = torch.randn(8, 3, requires_grad=train)
    cu_raw1 = torch.tensor([1, 65, 129], dtype=torch.int32)  # cu1=[0, 64, 128] -> 2 chunks
    cu_raw2 = torch.tensor([1, 66, 129], dtype=torch.int32)  # cu2=[0, 65, 128] -> 3 chunks

    compiled = torch.compile(fn, backend="inductor", fullgraph=True, dynamic=dynamic)

    gc.disable()
    try:
        seen_num_chunks.clear()
        with torch.set_grad_enabled(train):
            out = compiled(x1, x2, w, cu_raw1, cu_raw2)
        assert seen_num_chunks == [2, 3], f"Expected [2, 3] chunks, got {seen_num_chunks}"
        assert not torch.isnan(out).any(), "Stale chunk indices left unwritten NaN tokens in output"
        expected = (x1.detach() + x2.detach()) * w.detach()[:, 0].view(1, 1, -1)
        torch.testing.assert_close(out.detach(), expected)
        if train:
            out.sum().backward()
            assert not torch.isnan(x1.grad).any()
            assert not torch.isnan(x2.grad).any()
            torch.testing.assert_close(x1.grad, w.detach()[:, 0].view(1, 1, -1).expand_as(x1))
            torch.testing.assert_close(x2.grad, w.detach()[:, 0].view(1, 1, -1).expand_as(x2))
        del out
        assert len(_OP_CACHE_STORE) == 0
    finally:
        gc.enable()


def test_eager_tensor_cache_set_storage_aliasing_safe():
    """Eager tensor_cache uses tensor object identity so .set_() storage aliases with
    independent version counters cannot return stale chunk indices."""
    from fla.ops.utils.index import prepare_chunk_indices

    base = torch.tensor([0, 64, 128], dtype=torch.long)
    other = torch.empty(0, dtype=base.dtype).set_(base)

    assert len(prepare_chunk_indices(other, 64)) == 2
    base[1] = 65
    assert len(prepare_chunk_indices(base, 64)) == 3


def test_tensor_cache_shared_storage_views_bounded_retention():
    """1,024 distinct views of one long-lived cu_seqlens storage must stay bounded by
    FLA_TENSOR_CACHE_SIZE (matching main) and leave _OP_CACHE_STORE empty."""
    import fla.ops.utils.index as index_mod
    from fla import utils
    from fla.utils.custom_op import _OP_CACHE_STORE

    backing = torch.tensor([0, 64, 128], dtype=torch.long).repeat(1024, 1)
    backing_ptr = backing.untyped_storage().data_ptr()
    for i in range(1024):
        view = backing[i]
        assert view.untyped_storage().data_ptr() == backing_ptr
        index_mod.prepare_chunk_indices(view, 64)
        index_mod.prepare_chunk_offsets(view, 64)
        index_mod.prepare_lens(view)

    for helper in (
        index_mod.prepare_chunk_indices,
        index_mod.prepare_chunk_offsets,
        index_mod.prepare_lens,
        index_mod.prepare_position_ids,
        index_mod.prepare_sequence_ids,
        index_mod.prepare_token_indices,
    ):
        cell_deques = [
            cell.cell_contents
            for cell in (helper.__closure__ or ())
            if hasattr(cell.cell_contents, "maxlen")
        ]
        assert len(cell_deques) == 1
        assert cell_deques[0].maxlen == utils.FLA_TENSOR_CACHE_SIZE
        assert len(cell_deques[0]) <= utils.FLA_TENSOR_CACHE_SIZE
    assert len(_OP_CACHE_STORE) == 0


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("dynamic", [False, True])
def test_causal_conv1d_activation_recompute_forwards_chunk_size(monkeypatch, backend: str, dynamic: bool):
    """Activation recomputation inside causal_conv1d_bwd must forward chunk_size (not
    silently revert to 64) for both causal_conv1d_cp and CausalConv1dFunction."""
    import fla.modules.causal_conv1d.cp as conv_cp
    import fla.modules.causal_conv1d.ops as conv_ops
    from fla.ops.cp.context import FLACPContext

    fwd_bt_seen: list[int] = []
    bwd_bt_seen: list[int] = []

    class _FwdKernel:
        def __getitem__(self, _grid):
            def _launch(*, x, y, weight, cu_seqlens, chunk_indices, BT, ACTIVATION, **_kw):
                fwd_bt_seen.append(BT)
                y.fill_(float("nan"))
                # Mirror real Triton kernel: iterate over chunk_indices with stride BT.
                # If chunk_indices was built for BT=128 (1 chunk for T=96) but fwd is
                # wrongly invoked with BT=64, tokens [64:96] are left as NaN!
                if cu_seqlens is not None:
                    for idx_n, idx_t in chunk_indices.tolist():
                        bos = int(cu_seqlens[idx_n].item())
                        eos = int(cu_seqlens[idx_n + 1].item())
                        start = bos + idx_t * BT
                        end = min(start + BT, eos)
                        val = x[:, start:end, :] * weight[:, 0].view(1, 1, -1)
                        if ACTIVATION in ("silu", "swish"):
                            val = torch.nn.functional.silu(val)
                        y[:, start:end, :] = val
                else:
                    val = x * weight[:, 0].view(1, 1, -1)
                    if ACTIVATION in ("silu", "swish"):
                        val = torch.nn.functional.silu(val)
                    y.copy_(val)
            return _launch

    class _BwdKernel:
        def __getitem__(self, _grid):
            def _launch(*, y, dy, dx, dw, weight, BT, ACTIVATION, **_kw):
                bwd_bt_seen.append(BT)
                if ACTIVATION in ("silu", "swish"):
                    assert y is not None
                    sig = torch.sigmoid(y)
                    dsilu = sig * (1.0 + y * (1.0 - sig))
                    dx.copy_(dy * dsilu * weight[:, 0].view(1, 1, -1))
                else:
                    dx.copy_(dy * weight[:, 0].view(1, 1, -1))
                if dw is not None:
                    dw.zero_()
            return _launch

    monkeypatch.setattr(conv_ops, "causal_conv1d_fwd_kernel", _FwdKernel())
    monkeypatch.setattr(conv_ops, "causal_conv1d_bwd_kernel", _BwdKernel())

    cu = torch.tensor([0, 96], dtype=torch.int32)
    cp_ctx = FLACPContext(
        cu_seqlens=cu,
        pre_num_ranks=0,
        post_num_ranks=0,
        pre_num_conv_tokens=0,
        is_last_rank=True,
        is_first_rank=True,
        conv1d_kernel_size=3,
        group=None,
    )

    torch.manual_seed(0)
    x0 = torch.randn(1, 96, 8)
    w0 = torch.randn(8, 3)

    # 1) Compiled causal_conv1d_cp with activation="silu" and chunk_size=128.
    def fn(x_in, weight):
        return conv_cp.causal_conv1d_cp(
            x=x_in, weight=weight, activation="silu", cp_context=cp_ctx, chunk_size=128,
        )

    compiled = torch.compile(fn, backend=backend, fullgraph=True, dynamic=dynamic)
    x = x0.clone().requires_grad_(True)
    w = w0.clone().requires_grad_(True)
    fwd_bt_seen.clear()
    bwd_bt_seen.clear()
    y = compiled(x, w)
    y.sum().backward()
    assert fwd_bt_seen == [128, 128], f"Expected fwd+recompute BT=[128, 128], got {fwd_bt_seen}"
    assert bwd_bt_seen == [128], f"Expected bwd BT=[128], got {bwd_bt_seen}"
    assert not torch.isnan(x.grad).any()

    # Compare against exact PyTorch reference gradient.
    x_ref = x0.clone().requires_grad_(True)
    w_ref = w0.clone().requires_grad_(True)
    y_ref = torch.nn.functional.silu(x_ref * w_ref[:, 0].view(1, 1, -1))
    y_ref.sum().backward()
    torch.testing.assert_close(y.detach(), y_ref.detach())
    torch.testing.assert_close(x.grad, x_ref.grad)

    # 2) Direct CausalConv1dFunction with activation="silu" and chunk_size=128.
    x_fn = x0.clone().requires_grad_(True)
    w_fn = w0.clone().requires_grad_(True)
    fwd_bt_seen.clear()
    bwd_bt_seen.clear()
    y_fn, _ = conv_ops.CausalConv1dFunction.apply(
        x_fn, w_fn, None, None, None, False, "silu", cu, None, None, 128,
    )
    y_fn.sum().backward()
    assert fwd_bt_seen == [128, 128], f"Expected CausalConv1dFunction fwd+recompute BT=[128, 128], got {fwd_bt_seen}"
    assert bwd_bt_seen == [128], f"Expected CausalConv1dFunction bwd BT=[128], got {bwd_bt_seen}"
    assert not torch.isnan(x_fn.grad).any()
    torch.testing.assert_close(x_fn.grad, x_ref.grad)


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_compiled_retain_graph_switch_no_donated_meta_token(monkeypatch, backend: str):
    """Switching from backward(retain_graph=False) to backward(retain_graph=True) on the
    same compiled function must succeed on dense and explicit-index paths where no
    metadata token intermediate is needed."""
    import fla.modules.causal_conv1d.cp as conv_cp
    import fla.modules.causal_conv1d.ops as conv_ops
    import fla.modules.token_shift.ops as ts_ops
    import fla.ops.utils.index as index_mod
    from fla.ops.cp.context import FLACPContext

    monkeypatch.setattr(
        ts_ops,
        "token_shift_fwd",
        lambda x, cache=None, output_cache=False, **_kw: (x * 2.0, x[:, -1:].clone() if output_cache else None),
    )
    monkeypatch.setattr(
        ts_ops,
        "token_shift_bwd",
        lambda dy, dcache_out=None, **_kw: (dy * 2.0, dcache_out.clone() if dcache_out is not None else None),
    )
    monkeypatch.setattr(
        conv_ops,
        "causal_conv1d_fwd",
        lambda x, **_kw: (x.contiguous() * 2.0, None),
    )
    monkeypatch.setattr(
        conv_ops,
        "causal_conv1d_bwd",
        lambda x, dy, weight=None, bias=None, initial_state=None, **_kw: (
            dy.contiguous() * 2.0,
            torch.zeros_like(weight) if weight is not None else None,
            torch.zeros_like(bias) if bias is not None else None,
            None,
            torch.zeros_like(initial_state) if initial_state is not None else None,
        ),
    )

    # 1) Dense token_shift (no cu_seqlens)
    fn_ts_dense = torch.compile(ts_ops.token_shift, backend=backend, fullgraph=True)
    for retain in (False, True):
        x = torch.randn(2, 96, 8, requires_grad=True)
        out = fn_ts_dense(x)
        out.sum().backward(retain_graph=retain)
        if retain:
            out.sum().backward(retain_graph=False)
        assert x.grad is not None

    # 2) Varlen token_shift with explicit chunk_indices
    cu = torch.tensor([0, 36, 96], dtype=torch.long)
    idx = index_mod.prepare_chunk_indices(cu, 64)
    fn_ts_idx = torch.compile(
        lambda x_in: ts_ops.token_shift(x_in, cu_seqlens=cu, chunk_indices=idx),
        backend=backend,
        fullgraph=True,
    )
    for retain in (False, True):
        x = torch.randn(1, 96, 8, requires_grad=True)
        out = fn_ts_idx(x)
        out.sum().backward(retain_graph=retain)
        if retain:
            out.sum().backward(retain_graph=False)
        assert x.grad is not None

    # 3) causal_conv1d_cp with explicit chunk_indices
    cp_ctx = FLACPContext(cu_seqlens=cu, conv1d_kernel_size=3)
    fn_cp_idx = torch.compile(
        lambda x_in, w_in: conv_cp.causal_conv1d_cp(x_in, w_in, chunk_indices=idx, cp_context=cp_ctx),
        backend=backend,
        fullgraph=True,
    )
    for retain in (False, True):
        x = torch.randn(1, 96, 8, requires_grad=True)
        w = torch.randn(8, 3, requires_grad=True)
        out = fn_cp_idx(x, w)
        out.sum().backward(retain_graph=retain)
        if retain:
            out.sum().backward(retain_graph=False)
        assert x.grad is not None

    # 4) Implicit-index varlen token_shift (no explicit chunk_indices)
    fn_ts_implicit = torch.compile(
        lambda x_in: ts_ops.token_shift(x_in, cu_seqlens=cu),
        backend=backend,
        fullgraph=True,
    )
    for retain in (False, True):
        x = torch.randn(1, 96, 8, requires_grad=True)
        out = fn_ts_implicit(x)
        out.sum().backward(retain_graph=retain)
        if retain:
            out.sum().backward(retain_graph=False)
        assert x.grad is not None

    # 5) Implicit-index causal_conv1d_cp (no explicit chunk_indices)
    fn_cp_implicit = torch.compile(
        lambda x_in, w_in: conv_cp.causal_conv1d_cp(x_in, w_in, cp_context=cp_ctx),
        backend=backend,
        fullgraph=True,
    )
    for retain in (False, True):
        x = torch.randn(1, 96, 8, requires_grad=True)
        w = torch.randn(8, 3, requires_grad=True)
        out = fn_cp_implicit(x, w)
        out.sum().backward(retain_graph=retain)
        if retain:
            out.sum().backward(retain_graph=False)
        assert x.grad is not None


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("op_kind", ["gdn", "kda"])
def test_compiled_stacked_varlen_layers_share_metadata(
    monkeypatch, backend: str, dynamic: bool, op_kind: str
):
    """Consecutive stacked varlen layers sharing unchanged cu_seqlens must deduplicate
    fla::varlen_meta_token via CSE: 1 forward index build, 0 backward rebuilds, and
    empty _OP_CACHE_STORE once backward completes."""
    import gc

    import fla.ops.gated_delta_rule.chunk as gdn_chunk
    import fla.ops.kda.chunk as kda_chunk
    import fla.ops.utils.index as index_mod
    from fla.utils.custom_op import _OP_CACHE_STORE

    orig_seg = index_mod._segmented_arange
    counts = {"fwd": 0, "bwd": 0, "phase": "fwd"}

    def counted_seg(*args, **kwargs):
        counts[counts["phase"]] += 1
        return orig_seg(*args, **kwargs)

    monkeypatch.setattr(index_mod, "_segmented_arange", counted_seg)

    if op_kind == "gdn":
        def fake_gdn_fwd(q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, **_kw):
            if cu_seqlens is not None and chunk_indices is None:
                index_mod.prepare_chunk_indices(cu_seqlens, 64, cu_seqlens_cpu=cu_seqlens_cpu)
            if cu_seqlens is not None:
                index_mod.prepare_chunk_offsets(cu_seqlens, 64)
            B, T, _H, _K = q.shape
            HV = v.shape[2]
            return g.float().clone(), v * 2.0, k.new_zeros(B, T, HV, 64), None, None, None, None, None, None

        def fake_gdn_bwd(q, k, v, g, beta, A, scale, initial_state, do, dht, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, **_kw):
            if cu_seqlens is not None and chunk_indices is None:
                index_mod.prepare_chunk_indices(cu_seqlens, 64, cu_seqlens_cpu=cu_seqlens_cpu)
            if cu_seqlens is not None:
                index_mod.prepare_chunk_offsets(cu_seqlens, 64)
            return torch.zeros_like(q), torch.zeros_like(k), do * 2.0, torch.zeros_like(beta), torch.zeros_like(g), None, None, None

        monkeypatch.setattr(gdn_chunk, "chunk_gated_delta_rule_fwd", fake_gdn_fwd)
        monkeypatch.setattr(gdn_chunk, "chunk_gated_delta_rule_bwd", fake_gdn_bwd)

        def stacked(q, k, v, g, beta, cu):
            x = v
            for _ in range(4):
                x, _ = gdn_chunk.chunk_gated_delta_rule(q, k, x, g, beta, cu_seqlens=cu)
            return x

        g = -torch.rand(1, 96, 2, requires_grad=True)
    else:
        def fake_kda_fwd(q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, **_kw):
            if cu_seqlens is not None and chunk_indices is None:
                index_mod.prepare_chunk_indices(cu_seqlens, 64, cu_seqlens_cpu=cu_seqlens_cpu)
            if cu_seqlens is not None:
                index_mod.prepare_chunk_offsets(cu_seqlens, 64)
            B, T, _H, _K = q.shape
            HV = v.shape[2]
            z = k.new_zeros(B, T, HV, 64)
            return v * 2.0, None, g.float().clone(), z, z.clone(), None, None, None, None, None, None, None

        def fake_kda_bwd(q, k, v, g, beta, Aqk, Akk, scale, initial_state, do, dht, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, **_kw):
            if cu_seqlens is not None and chunk_indices is None:
                index_mod.prepare_chunk_indices(cu_seqlens, 64, cu_seqlens_cpu=cu_seqlens_cpu)
            if cu_seqlens is not None:
                index_mod.prepare_chunk_offsets(cu_seqlens, 64)
            return torch.zeros_like(q), torch.zeros_like(k), do * 2.0, torch.zeros_like(beta), torch.zeros_like(g), None, None, None

        monkeypatch.setattr(kda_chunk, "chunk_kda_fwd", fake_kda_fwd)
        monkeypatch.setattr(kda_chunk, "chunk_kda_bwd", fake_kda_bwd)

        def stacked(q, k, v, g, beta, cu):
            x = v
            for _ in range(4):
                x, _ = kda_chunk.chunk_kda(q, k, x, g, beta, cu_seqlens=cu)
            return x

        g = -torch.rand(1, 96, 2, 16, requires_grad=True)

    fn = torch.compile(stacked, backend=backend, fullgraph=True, dynamic=dynamic)
    q = torch.randn(1, 96, 2, 16, requires_grad=True)
    k = torch.randn(1, 96, 2, 16, requires_grad=True)
    v = torch.randn(1, 96, 2, 16, requires_grad=True)
    beta = torch.sigmoid(torch.randn(1, 96, 2)).detach().requires_grad_(True)
    cu = torch.tensor([0, 36, 96], dtype=torch.long)

    from fla.utils.custom_op import _CPU_VARLEN_CACHE, _CPU_VARLEN_LIVE

    _CPU_VARLEN_CACHE.clear()
    _CPU_VARLEN_LIVE.clear()
    counts["phase"] = "fwd"
    out = fn(q, k, v, g, beta, cu)
    counts["phase"] = "bwd"
    out.sum().backward()
    del out
    gc.collect()

    assert counts["fwd"] == 1, f"Expected 1 forward index build across 4 stacked {op_kind} layers, got {counts['fwd']}"
    assert counts["bwd"] == 0, f"Expected 0 backward index rebuilds across 4 stacked {op_kind} layers, got {counts['bwd']}"
    assert len(_OP_CACHE_STORE) == 0


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_causal_conv1d_cp_noncontiguous_cu_seqlens_no_bwd_rebuild(monkeypatch, backend: str):
    """Non-contiguous cu_seqlens in causal_conv1d_cp must be normalized before entering
    the custom_op (preventing backward index reconstruction) while keeping x non-contiguous."""
    import gc

    import fla.modules.causal_conv1d.cp as conv_cp
    import fla.modules.causal_conv1d.ops as conv_ops
    import fla.ops.utils.index as index_mod
    from fla.ops.cp.context import FLACPContext
    from fla.utils.custom_op import _CPU_VARLEN_CACHE, _CPU_VARLEN_LIVE, _OP_CACHE_STORE

    orig_seg = index_mod._segmented_arange
    counts = {"fwd": 0, "bwd": 0, "phase": "fwd"}
    x_layouts: list[tuple[bool, bool]] = []

    def counted_seg(*args, **kwargs):
        counts[counts["phase"]] += 1
        return orig_seg(*args, **kwargs)

    def fake_fwd(x, layout_fallback=False, **_kw):
        x_layouts.append((x.is_contiguous(), layout_fallback))
        return x.contiguous() * 2.0, None

    def fake_bwd(x, dy, weight=None, layout_fallback=False, **_kw):
        x_layouts.append((x.is_contiguous(), layout_fallback))
        return dy.contiguous() * 2.0, torch.zeros_like(weight) if weight is not None else None, None, None, None

    monkeypatch.setattr(index_mod, "_segmented_arange", counted_seg)
    monkeypatch.setattr(conv_ops, "causal_conv1d_fwd", fake_fwd)
    monkeypatch.setattr(conv_ops, "causal_conv1d_bwd", fake_bwd)

    def run_cp(x_in, w_in, cu_in):
        ctx = FLACPContext(cu_seqlens=cu_in, conv1d_kernel_size=3)
        return conv_cp.causal_conv1d_cp(x_in, w_in, activation="silu", cp_context=ctx)

    fn = torch.compile(run_cp, backend=backend, fullgraph=True)
    x = torch.randn(1, 96, 16, dtype=torch.bfloat16)[:, :, :8].detach().requires_grad_(True)
    assert not x.is_contiguous()
    w = torch.randn(8, 3, dtype=torch.bfloat16, requires_grad=True)
    cu = torch.tensor([0, 1, 36, 2, 96, 3], dtype=torch.long)[::2]
    assert not cu.is_contiguous()

    _CPU_VARLEN_CACHE.clear()
    _CPU_VARLEN_LIVE.clear()
    counts["phase"] = "fwd"
    out = fn(x, w, cu)
    counts["phase"] = "bwd"
    out.sum().backward()
    del out
    gc.collect()

    assert counts["fwd"] == 1, f"Expected 1 forward build, got {counts['fwd']}"
    assert counts["bwd"] == 0, f"Expected 0 backward rebuilds for non-contiguous cu_seqlens, got {counts['bwd']}"
    assert x_layouts == [(False, True), (False, True)], f"Expected non-contiguous x preserved, got {x_layouts}"
    assert len(_OP_CACHE_STORE) == 0


@pytest.mark.parametrize("h0_dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_fused_chunk_bwd_dh0_dtype_opcheck_and_inductor(monkeypatch, h0_dtype: torch.dtype):
    """_fused_chunk_bwd_fake must preserve initial_state.dtype (matching concrete
    fused_chunk_bwd's torch.empty_like(initial_state)) so Inductor never misinterprets
    FP16/BF16 dh0 storage as float32."""
    import fla.ops.common.fused_chunk as fc_mod

    def fake_fwd(q, k, v, g=None, g_gamma=None, scale=1.0, initial_state=None, output_final_state=False, **_kw):
        B, T, H, K = q.shape
        V = v.shape[-1]
        o = v.clone()
        ht = q.new_zeros(B, H, K, V, dtype=torch.float32) if output_final_state else None
        if initial_state is not None and ht is not None:
            ht = initial_state.float() * 2.0
        return o, ht

    def fake_bwd(q, k, v, g, g_gamma, do, scale, initial_state, dht, **_kw):
        dq = torch.zeros_like(q)
        dk = torch.zeros_like(k)
        dv = do.clone()
        dg = torch.zeros_like(g) if g is not None else None
        # Mirror real fused_chunk_bwd line 505: torch.empty_like(initial_state)
        dh0 = None
        if initial_state is not None:
            dh0 = torch.empty_like(initial_state)
            dh0.copy_((dht * 2.0).to(initial_state.dtype) if dht is not None else torch.ones_like(initial_state))
        return dq, dk, dv, dg, dh0

    monkeypatch.setattr(fc_mod, "fused_chunk_fwd", fake_fwd)
    monkeypatch.setattr(fc_mod, "fused_chunk_bwd", fake_bwd)

    B, T, H, K, V = 2, 16, 2, 8, 8
    q = torch.randn(B, T, H, K, dtype=h0_dtype)
    k = torch.randn(B, T, H, K, dtype=h0_dtype)
    v = torch.randn(B, T, H, V, dtype=h0_dtype)
    do = torch.randn(B, T, H, V, dtype=h0_dtype)
    h0 = torch.randn(B, H, K, V, dtype=h0_dtype)
    dht = torch.randn(B, H, K, V, dtype=torch.float32)

    # 1) opcheck validates concrete vs fake dtype/shape/stride agreement directly.
    torch.library.opcheck(
        torch.ops.fla.fused_chunk_bwd,
        (q, k, v, None, None, do, h0, dht, None, 1.0, 16),
        test_utils=("test_schema", "test_faketensor"),
    )

    # 2) End-to-end Inductor backward must produce exact finite dh0 (never NaN).
    def run_fc(q_in, k_in, v_in, h0_in):
        o, ht = fc_mod.fused_chunk(q_in, k_in, v_in, initial_state=h0_in, output_final_state=True)
        return o.float().sum() + (ht * dht).sum()

    compiled = torch.compile(run_fc, backend="inductor", fullgraph=True)
    q_c = q.clone().requires_grad_(True)
    k_c = k.clone().requires_grad_(True)
    v_c = v.clone().requires_grad_(True)
    h0_c = h0.clone().requires_grad_(True)
    loss = compiled(q_c, k_c, v_c, h0_c)
    loss.backward()
    assert h0_c.grad is not None
    assert h0_c.grad.dtype == h0_dtype
    assert torch.isfinite(h0_c.grad).all(), f"Non-finite dh0 for {h0_dtype}: {h0_c.grad}"
    torch.testing.assert_close(h0_c.grad, (dht * 2.0).to(h0_dtype))


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("op_kind", ["gdn", "kda"])
def test_compiled_stacked_varlen_inference_and_separate_blocks_share_metadata(
    monkeypatch, backend: str, dynamic: bool, op_kind: str
):
    """Stacked forward-only inference layers (no_grad & inference_mode) AND separately
    compiled layer blocks sharing cu_seqlens must build metadata only once."""
    import fla.ops.gated_delta_rule.chunk as gdn_chunk
    import fla.ops.kda.chunk as kda_chunk
    import fla.ops.utils.index as index_mod
    from fla import utils
    from fla.utils.custom_op import _CPU_VARLEN_CACHE, _CPU_VARLEN_LIVE, _OP_CACHE_STORE

    orig_seg = index_mod._segmented_arange
    counts = {"fwd": 0, "bwd": 0, "phase": "fwd"}

    def counted_seg(*args, **kwargs):
        counts[counts["phase"]] += 1
        return orig_seg(*args, **kwargs)

    monkeypatch.setattr(index_mod, "_segmented_arange", counted_seg)

    if op_kind == "gdn":
        def fake_fwd(q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, **_kw):
            if cu_seqlens is not None and chunk_indices is None:
                index_mod.prepare_chunk_indices(cu_seqlens, 64, cu_seqlens_cpu=cu_seqlens_cpu)
            if cu_seqlens is not None:
                index_mod.prepare_chunk_offsets(cu_seqlens, 64)
            B, T, _H, _K = q.shape
            return g.float().clone(), v * 2.0, k.new_zeros(B, T, v.shape[2], 64), None, None, None, None, None, None

        def fake_bwd(q, k, v, g, beta, A, scale, initial_state, do, dht, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, **_kw):
            if cu_seqlens is not None and chunk_indices is None:
                index_mod.prepare_chunk_indices(cu_seqlens, 64, cu_seqlens_cpu=cu_seqlens_cpu)
            if cu_seqlens is not None:
                index_mod.prepare_chunk_offsets(cu_seqlens, 64)
            return torch.zeros_like(q), torch.zeros_like(k), do * 2.0, torch.zeros_like(beta), torch.zeros_like(g), None, None, None

        monkeypatch.setattr(gdn_chunk, "chunk_gated_delta_rule_fwd", fake_fwd)
        monkeypatch.setattr(gdn_chunk, "chunk_gated_delta_rule_bwd", fake_bwd)

        def one_layer(q, k, v, g, beta, cu):
            return gdn_chunk.chunk_gated_delta_rule(q, k, v, g, beta, cu_seqlens=cu)[0]

        g_shape = (1, 96, 2)
    else:
        def fake_fwd(q, k, v, g, beta, scale, initial_state, output_final_state, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, **_kw):
            if cu_seqlens is not None and chunk_indices is None:
                index_mod.prepare_chunk_indices(cu_seqlens, 64, cu_seqlens_cpu=cu_seqlens_cpu)
            if cu_seqlens is not None:
                index_mod.prepare_chunk_offsets(cu_seqlens, 64)
            B, T, _H, _K = q.shape
            z = k.new_zeros(B, T, v.shape[2], 64)
            return v * 2.0, None, g.float().clone(), z, z.clone(), None, None, None, None, None, None, None

        def fake_bwd(q, k, v, g, beta, Aqk, Akk, scale, initial_state, do, dht, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, **_kw):
            if cu_seqlens is not None and chunk_indices is None:
                index_mod.prepare_chunk_indices(cu_seqlens, 64, cu_seqlens_cpu=cu_seqlens_cpu)
            if cu_seqlens is not None:
                index_mod.prepare_chunk_offsets(cu_seqlens, 64)
            return torch.zeros_like(q), torch.zeros_like(k), do * 2.0, torch.zeros_like(beta), torch.zeros_like(g), None, None, None

        monkeypatch.setattr(kda_chunk, "chunk_kda_fwd", fake_fwd)
        monkeypatch.setattr(kda_chunk, "chunk_kda_bwd", fake_bwd)

        def one_layer(q, k, v, g, beta, cu):
            return kda_chunk.chunk_kda(q, k, v, g, beta, cu_seqlens=cu)[0]

        g_shape = (1, 96, 2, 16)

    def stacked(q, k, v, g, beta, cu):
        x = v
        for _ in range(4):
            x = one_layer(q, k, x, g, beta, cu)
        return x

    q = torch.randn(1, 96, 2, 16)
    k = torch.randn(1, 96, 2, 16)
    v = torch.randn(1, 96, 2, 16)
    g = -torch.rand(*g_shape)
    beta = torch.sigmoid(torch.randn(1, 96, 2))
    cu = torch.tensor([0, 36, 96], dtype=torch.long)

    # 1) 4 stacked inference layers under torch.no_grad() and torch.inference_mode().
    compiled_stacked = torch.compile(stacked, backend=backend, fullgraph=True, dynamic=dynamic)
    for ctx_mgr in (torch.no_grad, torch.inference_mode):
        _CPU_VARLEN_CACHE.clear()
        _CPU_VARLEN_LIVE.clear()
        counts["fwd"] = 0
        counts["phase"] = "fwd"
        with ctx_mgr():
            compiled_stacked(q, k, v, g, beta, cu)
        assert counts["fwd"] == 1, f"Expected 1 inference build for {op_kind} ({ctx_mgr.__name__}), got {counts['fwd']}"

    # 2) 4 separately compiled blocks sharing cu_seqlens in training.
    compiled_blocks = [
        torch.compile(one_layer, backend=backend, fullgraph=True, dynamic=dynamic)
        for _ in range(4)
    ]
    q_t = q.clone().requires_grad_(True)
    k_t = k.clone().requires_grad_(True)
    v_t = v.clone().requires_grad_(True)
    g_t = g.clone().requires_grad_(True)
    beta_t = beta.clone().requires_grad_(True)

    _CPU_VARLEN_CACHE.clear()
    _CPU_VARLEN_LIVE.clear()
    counts["fwd"] = 0
    counts["bwd"] = 0
    counts["phase"] = "fwd"
    x = v_t
    for blk in compiled_blocks:
        x = blk(q_t, k_t, x, g_t, beta_t, cu)
    counts["phase"] = "bwd"
    x.sum().backward()

    assert counts["fwd"] == 1, f"Expected 1 build across 4 separately compiled {op_kind} blocks, got {counts['fwd']}"
    assert counts["bwd"] == 0, f"Expected 0 bwd rebuilds across 4 separately compiled {op_kind} blocks, got {counts['bwd']}"
    assert len(_CPU_VARLEN_CACHE) <= utils.FLA_TENSOR_CACHE_SIZE
    assert len(_OP_CACHE_STORE) == 0


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_compiled_fused_chunk_simple_gla_stacked_varlen_shares_metadata(monkeypatch, backend: str):
    """4 stacked fused_chunk_simple_gla varlen layers (training & inference) must share
    chunk_local_cumsum varlen metadata and build chunk indices only once."""
    import fla.ops.common.fused_chunk as fc_mod
    import fla.ops.simple_gla.fused_chunk as sgla_fc
    import fla.ops.utils.index as index_mod
    from fla.utils.custom_op import _CPU_VARLEN_CACHE, _CPU_VARLEN_LIVE

    orig_seg = index_mod._segmented_arange
    counts = {"fwd": 0, "bwd": 0, "phase": "fwd"}

    def counted_seg(*args, **kwargs):
        counts[counts["phase"]] += 1
        return orig_seg(*args, **kwargs)

    def fake_cumsum(g, chunk_size, scale=None, cu_seqlens=None, **_kw):
        if cu_seqlens is not None:
            index_mod.prepare_chunk_indices(cu_seqlens, chunk_size)
        return g.float().clone()

    monkeypatch.setattr(index_mod, "_segmented_arange", counted_seg)
    monkeypatch.setattr(fc_mod, "chunk_local_cumsum", fake_cumsum)
    monkeypatch.setattr(fc_mod, "fused_chunk_fwd", lambda q, k, v, **_kw: (v * 2.0, None))
    monkeypatch.setattr(
        fc_mod,
        "fused_chunk_bwd",
        lambda q, k, v, g, g_gamma, do, **_kw: (
            torch.zeros_like(q), torch.zeros_like(k), do * 2.0,
            torch.zeros_like(g) if g is not None else None, None,
        ),
    )

    def stacked(q, k, v, g, cu):
        x = v
        for _ in range(4):
            x, _ = sgla_fc.fused_chunk_simple_gla(q, k, x, g=g, cu_seqlens=cu)
        return x

    compiled = torch.compile(stacked, backend=backend, fullgraph=True)
    cu = torch.tensor([0, 36, 96], dtype=torch.long)

    # Training
    q = torch.randn(1, 96, 2, 16, requires_grad=True)
    k = torch.randn(1, 96, 2, 16, requires_grad=True)
    v = torch.randn(1, 96, 2, 16, requires_grad=True)
    g = -torch.rand(1, 96, 2, requires_grad=True)
    _CPU_VARLEN_CACHE.clear()
    _CPU_VARLEN_LIVE.clear()
    counts["fwd"] = 0
    counts["bwd"] = 0
    counts["phase"] = "fwd"
    out = compiled(q, k, v, g, cu)
    counts["phase"] = "bwd"
    out.sum().backward()
    assert counts["fwd"] == 1, f"Expected 1 training fwd build across 4 fused_chunk layers, got {counts['fwd']}"
    assert counts["bwd"] == 0

    # Inference
    _CPU_VARLEN_CACHE.clear()
    _CPU_VARLEN_LIVE.clear()
    counts["fwd"] = 0
    counts["phase"] = "fwd"
    with torch.no_grad():
        compiled(q.detach(), k.detach(), v.detach(), g.detach(), cu)
    assert counts["fwd"] == 1, f"Expected 1 inference fwd build across 4 fused_chunk layers, got {counts['fwd']}"


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("dynamic", [False, True])
def test_compiled_kda_use_graph_static_schedule_no_bwd_rebuild(monkeypatch, backend: str, dynamic: bool):
    """chunk_kda(..., use_graph=True) must save its static (chunk_indices, chunk_offsets)
    schedule from forward to backward so prepare_chunk_indices_static runs once in forward
    and zero times in backward (matching eager ChunkKDAFunction)."""
    import fla.ops.kda.chunk as kda_chunk

    orig_static = kda_chunk.prepare_chunk_indices_static
    counts = {"fwd": 0, "bwd": 0, "phase": "fwd"}
    bwd_received: dict[str, torch.Tensor | None] = {}

    def counted_static(*args, **kwargs):
        counts[counts["phase"]] += 1
        return orig_static(*args, **kwargs)

    def fake_kda_fwd(q, k, v, g, beta, **_kw):
        B, T, _H, _K = q.shape
        z = k.new_zeros(B, T, v.shape[2], 64)
        return v * 2.0, None, g.float().clone(), z, z.clone(), None, None, None, None, None, None, None

    def fake_kda_bwd(q, k, v, beta, Aqk, Akk, scale, initial_state, do, dht, g, chunk_indices=None, chunk_offsets=None, **_kw):
        bwd_received["chunk_indices"] = chunk_indices
        bwd_received["chunk_offsets"] = chunk_offsets
        return torch.zeros_like(q), torch.zeros_like(k), do * 2.0, torch.zeros_like(beta), torch.zeros_like(g), None, None, None

    monkeypatch.setattr(kda_chunk, "prepare_chunk_indices_static", counted_static)
    monkeypatch.setattr(kda_chunk, "chunk_kda_fwd", fake_kda_fwd)
    monkeypatch.setattr(kda_chunk, "chunk_kda_bwd", fake_kda_bwd)

    def run_kda(q_in, k_in, v_in, g_in, beta_in, cu_in):
        return kda_chunk.chunk_kda(
            q_in, k_in, v_in, g_in, beta_in,
            cu_seqlens=cu_in,
            use_graph=True,
            max_num_seqs=2,
        )[0]

    compiled = torch.compile(run_kda, backend=backend, fullgraph=True, dynamic=dynamic)
    q = torch.randn(1, 96, 2, 16, requires_grad=True)
    k = torch.randn(1, 96, 2, 16, requires_grad=True)
    v = torch.randn(1, 96, 2, 16, requires_grad=True)
    g = -torch.rand(1, 96, 2, 16, requires_grad=True)
    beta = torch.sigmoid(torch.randn(1, 96, 2)).detach().requires_grad_(True)
    cu = torch.tensor([0, 36, 96], dtype=torch.int32)

    counts["phase"] = "fwd"
    out = compiled(q, k, v, g, beta, cu)
    counts["phase"] = "bwd"
    out.sum().backward()

    assert counts["fwd"] == 1, f"Expected 1 prepare_chunk_indices_static call in fwd, got {counts['fwd']}"
    assert counts["bwd"] == 0, f"Expected 0 prepare_chunk_indices_static calls in bwd, got {counts['bwd']}"
    expected_idx, expected_off = orig_static(cu, 64, (96 + 63) // 64 + 2 - 1)
    torch.testing.assert_close(bwd_received["chunk_indices"], expected_idx)
    torch.testing.assert_close(bwd_received["chunk_offsets"], expected_off)


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("dynamic", [False, True])
def test_fused_recurrent_delta_rule_initial_state_grad_modes_opcheck_and_compile(
    monkeypatch, backend: str, dynamic: bool,
):
    """fused_recurrent_delta_rule_bwd must use explicit needs_initial_state_grad (not
    initial_state.requires_grad) so opcheck passes for frozen initial_state and
    AOTAutograd/Inductor passes for non-leaf/chained initial_state."""
    import fla.ops.delta_rule.fused_recurrent as dr_fr

    def fake_fwd(q, k, v, beta, scale, initial_state, output_final_state, cu_seqlens=None):
        o = v * 2.0
        if initial_state is not None:
            o = o + initial_state.sum(dim=-2).unsqueeze(1).to(v.dtype)
        u = v.clone()
        ht = initial_state * 3.0 if (output_final_state and initial_state is not None) else (
            q.new_zeros(q.shape[0], q.shape[2], q.shape[3], v.shape[-1], dtype=torch.float32) if output_final_state else None
        )
        return o, u, ht

    def fake_bwd(
        q, k, v, beta, dht, do, scale, initial_state, cu_seqlens=None, needs_initial_state_grad=None,
    ):
        if needs_initial_state_grad is None:
            needs_initial_state_grad = initial_state is not None and initial_state.requires_grad
        dh0 = (
            torch.full_like(initial_state, 2.5, dtype=torch.float32)
            if (initial_state is not None and needs_initial_state_grad)
            else None
        )
        return torch.zeros_like(q), torch.zeros_like(k), do * 2.0, torch.zeros_like(beta), dh0

    monkeypatch.setattr(dr_fr, "fused_recurrent_delta_rule_fwd", fake_fwd)
    monkeypatch.setattr(dr_fr, "fused_recurrent_delta_rule_bwd", fake_bwd)

    q = torch.randn(2, 8, 2, 16)
    k = torch.randn(2, 8, 2, 16)
    v = torch.randn(2, 8, 2, 16)
    beta = torch.sigmoid(torch.randn(2, 8, 2))
    do = torch.randn_like(v)
    h0_frozen = torch.randn(2, 2, 16, 16, requires_grad=False)
    h0_grad = torch.randn(2, 2, 16, 16, requires_grad=True)

    # 1) opcheck fake-tensor consistency for both frozen & active initial_state flags.
    for h0_sample in (h0_frozen, h0_grad):
        for needs_h0_grad in (False, True):
            torch.library.opcheck(
                torch.ops.fla.fused_recurrent_delta_rule_bwd,
                (q, None, k, None, v, beta, h0_sample, do, None, 0.25, False, None, needs_h0_grad),
                test_utils=("test_schema", "test_faketensor"),
            )

    # 2) Compiled forward+backward with frozen, leaf, and non-leaf (1.5 * h) initial_state.
    def run_frozen(q_i, k_i, v_i, b_i, h_i):
        return dr_fr.fused_recurrent_delta_rule(q_i, k_i, v_i, b_i, initial_state=h_i)[0].sum()

    def run_intermediate(q_i, k_i, v_i, b_i, h_i):
        h_mid = 1.5 * h_i
        return dr_fr.fused_recurrent_delta_rule(q_i, k_i, v_i, b_i, initial_state=h_mid)[0].sum()

    c_frozen = torch.compile(run_frozen, backend=backend, fullgraph=True, dynamic=dynamic)
    c_mid = torch.compile(run_intermediate, backend=backend, fullgraph=True, dynamic=dynamic)

    # Frozen initial_state
    qf, kf, vf, bf = [t.clone().requires_grad_(True) for t in (q, k, v, beta)]
    c_frozen(qf, kf, vf, bf, h0_frozen).backward()
    assert vf.grad is not None and h0_frozen.grad is None

    # Leaf initial_state
    ql, kl, vl, bl, hl = [t.clone().requires_grad_(True) for t in (q, k, v, beta, h0_frozen)]
    c_frozen(ql, kl, vl, bl, hl).backward()
    assert hl.grad is not None
    torch.testing.assert_close(hl.grad, torch.full_like(hl, 2.5))

    # Non-leaf / intermediate initial_state = 1.5 * h (AOTAutograd strips requires_grad on saved tensor)
    qm, km, vm, bm, hm = [t.clone().requires_grad_(True) for t in (q, k, v, beta, h0_frozen)]
    c_mid(qm, km, vm, bm, hm).backward()
    assert hm.grad is not None
    torch.testing.assert_close(hm.grad, torch.full_like(hm, 3.75))


def test_cpu_varlen_live_in_place_mutation_bounded_entries_and_finalizers():
    """In-place mutation of a persistent cu_seqlens must retire its prior live key
    immediately, register zero weakref.finalize objects, and keep at most 1 live entry
    and 1 weakref per tensor."""
    import gc
    import weakref

    import fla.utils as utils
    from fla.utils.custom_op import (
        _CPU_LIVE_OWNERS,
        _CPU_VARLEN_CACHE,
        _CPU_VARLEN_LIVE,
        custom_op_ctx,
    )

    _CPU_VARLEN_CACHE.clear()
    _CPU_VARLEN_LIVE.clear()
    _CPU_LIVE_OWNERS.clear()
    gc.collect()

    def _count_finalizers_for(obj) -> int:
        return sum(1 for info in weakref.finalize._registry.values() if info.weakref() is obj)

    ref = torch.empty(1)
    cu = torch.tensor([0, 32, 64], dtype=torch.long)

    for i in range(1, 257):
        cu.copy_(torch.tensor([0, i, i + 32], dtype=torch.long))
        with custom_op_ctx(ref, cu_seqlens=cu):
            pass

    assert len(_CPU_VARLEN_CACHE) <= utils.FLA_TENSOR_CACHE_SIZE
    assert len(_CPU_VARLEN_LIVE) == 1, f"Expected 1 live key after in-place mutations, got {len(_CPU_VARLEN_LIVE)}"
    assert len(_CPU_LIVE_OWNERS) == 1
    assert _count_finalizers_for(cu) == 0, f"Expected 0 finalizers on cu, got {_count_finalizers_for(cu)}"
    assert weakref.getweakrefcount(cu) == 1

    # Second tensor sharing the same value keeps the entry alive when the first mutates.
    cu2 = cu.clone()
    with custom_op_ctx(ref, cu_seqlens=cu2):
        pass
    assert len(_CPU_VARLEN_LIVE) == 1
    cu.copy_(torch.tensor([0, 5, 10], dtype=torch.long))
    with custom_op_ctx(ref, cu_seqlens=cu):
        pass
    assert len(_CPU_VARLEN_LIVE) == 2
    assert _count_finalizers_for(cu) == 0
    assert _count_finalizers_for(cu2) == 0
    assert weakref.getweakrefcount(cu) == 1
    assert weakref.getweakrefcount(cu2) == 1

    del cu, cu2
    gc.collect()
    assert len(_CPU_VARLEN_LIVE) == 0
    assert len(_CPU_LIVE_OWNERS) == 0


def test_bwd_cu_cache_bounded_finalizers_on_repeated_publish_and_eviction():
    """_publish_bwd_cu_cache must register zero weakref.finalize objects, keep at most
    1 weakref per live cu tensor, and detach owner refs immediately on LRU eviction."""
    import gc
    import weakref

    import fla.utils as utils
    from fla.utils.custom_op import (
        _BWD_CU_CACHE,
        _BWD_LIVE_OWNERS,
        _BWD_TENSOR_LAST_CDATA,
        _lookup_bwd_cu_cache,
        _publish_bwd_cu_cache,
        _varlen_live_limit,
    )

    _BWD_CU_CACHE.clear()
    _BWD_LIVE_OWNERS.clear()
    _BWD_TENSOR_LAST_CDATA.clear()
    gc.collect()

    def _count_finalizers_for(obj) -> int:
        return sum(1 for info in weakref.finalize._registry.values() if info.weakref() is obj)

    cu = torch.tensor([0, 32, 64], dtype=torch.long)
    for i in range(500):
        _publish_bwd_cu_cache(cu, {"step": i})
    assert len(_BWD_CU_CACHE) == 1
    assert len(_BWD_LIVE_OWNERS) == 1
    assert _count_finalizers_for(cu) == 0
    assert weakref.getweakrefcount(cu) == 1
    assert _lookup_bwd_cu_cache(cu) == {"step": 499}

    # In-place mutation changes _version/key -> retires old key & keeps 1 weakref.
    for i in range(100):
        cu[1] = 10 + (i % 20)
        _publish_bwd_cu_cache(cu, {"mut": i})
    assert len(_BWD_CU_CACHE) == 1
    assert len(_BWD_LIVE_OWNERS) == 1
    assert _count_finalizers_for(cu) == 0
    assert weakref.getweakrefcount(cu) == 1

    # Exceeding bwd_limit detaches evicted tensors' weakrefs immediately.
    bwd_limit = _varlen_live_limit(utils.FLA_TENSOR_CACHE_SIZE)
    tensors = [torch.tensor([0, i + 1, i + 2], dtype=torch.long) for i in range(bwd_limit + 20)]
    for idx, t in enumerate(tensors):
        _publish_bwd_cu_cache(t, {"idx": idx})
    assert len(_BWD_CU_CACHE) <= bwd_limit
    assert len(_BWD_LIVE_OWNERS) <= bwd_limit
    assert _count_finalizers_for(cu) == 0
    assert weakref.getweakrefcount(cu) == 0
    assert weakref.getweakrefcount(tensors[0]) == 0
    assert weakref.getweakrefcount(tensors[-1]) == 1

    del cu, tensors, t
    gc.collect()
    assert len(_BWD_CU_CACHE) == 0
    assert len(_BWD_LIVE_OWNERS) == 0


def test_cpu_int_tensor_snapshot_preserves_storage_resizability():
    """Snapshotting a contiguous CPU cu_seqlens (> 32 elems) must never mark its
    underlying storage non-resizable (calling .numpy() directly on caller storage would)."""
    import fla.ops.utils.index as index_mod
    from fla.utils.custom_op import custom_op_ctx
    from fla.utils.decorators import _cpu_int_tensor_snapshot

    ref = torch.empty(1)
    for dtype in (torch.int64, torch.int32):
        cu = torch.arange(0, 64 * 16, 16, dtype=dtype)
        assert cu.untyped_storage().resizable()
        snap = _cpu_int_tensor_snapshot(cu)
        assert isinstance(snap, bytes)
        with custom_op_ctx(ref, cu_seqlens=cu):
            index_mod.prepare_chunk_indices(cu, 64)
        assert cu.untyped_storage().resizable()
        cu.resize_(70)
        assert cu.shape == (70,)


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("op_kind", ["gdn", "kda"])
@pytest.mark.parametrize("non_contiguous", [False, True])
def test_compiled_device_only_varlen_fallback_token_and_bwd_cache(
    monkeypatch, backend: str, op_kind: str, non_contiguous: bool,
):
    """Exercise the exact device-only / oversized fallback path (_varlen_meta_token_op,
    _OP_CACHE_STORE, _BWD_CU_CACHE) across stacked training, no_grad, inference_mode,
    and retain_graph=False -> True -> False switching for both contiguous and
    non-contiguous cu_seqlens."""
    import gc

    import fla.ops.gated_delta_rule.chunk as gdn_chunk
    import fla.ops.kda.chunk as kda_chunk
    import fla.ops.utils.index as index_mod
    import fla.utils.custom_op as custom_op_mod
    import fla.utils.decorators as dec_mod

    # Force CPU tensors through the exact device-only fallback path (`varlen_meta_token`
    # -> `_OP_CACHE_STORE` -> `_BWD_CU_CACHE`).
    monkeypatch.setattr(dec_mod, "_CPU_SNAPSHOT_MAX_NUMEL", 0)
    monkeypatch.setattr(custom_op_mod, "_CPU_SNAPSHOT_MAX_NUMEL", 0)

    orig_seg = index_mod._segmented_arange
    counts = {"fwd": 0, "bwd": 0, "phase": "fwd"}

    def counted_seg(*args, **kwargs):
        counts[counts["phase"]] += 1
        return orig_seg(*args, **kwargs)

    monkeypatch.setattr(index_mod, "_segmented_arange", counted_seg)

    if op_kind == "gdn":
        def fake_gdn_fwd(q, k, v, g, beta, **_kw):
            return (
                g.float().clone(), v * 2.0, k.new_zeros(q.shape[0], q.shape[1], v.shape[2], 64),
                None, None, None, None, None, None,
            )

        def fake_gdn_bwd(q, k, v, g, beta, A, scale, initial_state, do, dht, **_kw):
            return (
                torch.zeros_like(q), torch.zeros_like(k), do * 2.0,
                torch.zeros_like(beta), torch.zeros_like(g), None, None, None,
            )

        monkeypatch.setattr(gdn_chunk, "chunk_gated_delta_rule_fwd", fake_gdn_fwd)
        monkeypatch.setattr(gdn_chunk, "chunk_gated_delta_rule_bwd", fake_gdn_bwd)

        def one_layer(q, k, v, g, beta, cu):
            return gdn_chunk.chunk_gated_delta_rule(q, k, v, g, beta, cu_seqlens=cu)[0]

        g_shape = (1, 96, 2)
    else:
        def fake_kda_fwd(q, k, v, g, beta, **_kw):
            z = k.new_zeros(q.shape[0], q.shape[1], v.shape[2], 64)
            return v * 2.0, None, g.float().clone(), z, z.clone(), None, None, None, None, None, None, None

        def fake_kda_bwd(q, k, v, beta, Aqk, Akk, scale, initial_state, do, dht, g, **_kw):
            return (
                torch.zeros_like(q), torch.zeros_like(k), do * 2.0,
                torch.zeros_like(beta), torch.zeros_like(g), None, None, None,
            )

        monkeypatch.setattr(kda_chunk, "chunk_kda_fwd", fake_kda_fwd)
        monkeypatch.setattr(kda_chunk, "chunk_kda_bwd", fake_kda_bwd)

        def one_layer(q, k, v, g, beta, cu):
            return kda_chunk.chunk_kda(q, k, v, g, beta, cu_seqlens=cu)[0]

        g_shape = (1, 96, 2, 16)

    def stacked(q, k, v, g, beta, cu):
        x = v
        for _ in range(4):
            x = one_layer(q, k, x, g, beta, cu)
        return x

    compiled = torch.compile(stacked, backend=backend, fullgraph=True)
    cu = (
        torch.tensor([0, 1, 36, 2, 96, 3], dtype=torch.long)[::2]
        if non_contiguous
        else torch.tensor([0, 36, 96], dtype=torch.long)
    )
    assert cu.is_contiguous() is (not non_contiguous)

    q = torch.randn(1, 96, 2, 16)
    k = torch.randn(1, 96, 2, 16)
    v = torch.randn(1, 96, 2, 16)
    g = -torch.rand(*g_shape)
    beta = torch.sigmoid(torch.randn(1, 96, 2))

    # 1) Training (4 stacked layers: 1 fwd build, 0 bwd rebuilds, 0 finalizers, 1 owner).
    import weakref

    custom_op_mod._BWD_CU_CACHE.clear()
    custom_op_mod._BWD_RECENT_CACHE.clear()
    custom_op_mod._BWD_LIVE_OWNERS.clear()
    custom_op_mod._OP_CACHE_STORE.clear()
    custom_op_mod._OP_CACHE_PAYLOAD_LRU.clear()
    for step in range(3):
        q_t, k_t, v_t, g_t, b_t = [t.clone().requires_grad_(True) for t in (q, k, v, g, beta)]
        counts["fwd"] = 0
        counts["bwd"] = 0
        counts["phase"] = "fwd"
        out = compiled(q_t, k_t, v_t, g_t, b_t, cu)
        assert len(custom_op_mod._OP_CACHE_PAYLOAD_LRU) == 1
        assert len(custom_op_mod._BWD_CU_CACHE) == 0
        counts["phase"] = "bwd"
        out.sum().backward()
        assert counts["fwd"] == 1, (
            f"Expected 1 device-only fwd build on step {step} ({op_kind}), got {counts['fwd']}"
        )
        assert counts["bwd"] == 0, f"Expected 0 device-only bwd rebuilds ({op_kind}), got {counts['bwd']}"
        # Completed training graph retires immediately from live token cache.
        assert len(custom_op_mod._OP_CACHE_PAYLOAD_LRU) == 0
        assert len(custom_op_mod._OP_CACHE_STORE) == 0
        assert len(custom_op_mod._BWD_LIVE_OWNERS) == 0
        assert len(custom_op_mod._BWD_CU_CACHE) == 0
    fin_count = sum(1 for info in weakref.finalize._registry.values() if info.weakref() is cu)
    assert fin_count == 0, f"Expected 0 finalizers on cu across repeated runs, got {fin_count}"

    # 2) Stacked inference under torch.no_grad() and torch.inference_mode() runs cleanly
    #    without aliasing or cache leaks (PyTorch's inference AOT path does not run
    #    joint-graph fx_graph_cse, so device-only sharing across inference stacks uses
    #    cu_seqlens_cpu or precomputed chunk_indices).
    for ctx_mgr in (torch.no_grad, torch.inference_mode):
        counts["fwd"] = 0
        counts["phase"] = "fwd"
        with ctx_mgr():
            out_inf = compiled(q, k, v, g, beta, cu)
        assert out_inf.shape == v.shape
        assert counts["fwd"] >= 1

    # 3) Zero donated buffers on device-only varlen_meta_token path (retain_graph=False -> True -> False).
    if op_kind == "gdn":
        import fla.modules.token_shift.ops as ts_ops

        def fake_ts_fwd(x, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, chunk_size=64, **_kw):
            if cu_seqlens is not None and chunk_indices is None:
                index_mod.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
            return x * 2.0, None

        def fake_ts_bwd(dy, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, chunk_size=64, **_kw):
            if cu_seqlens is not None and chunk_indices is None:
                index_mod.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
            return dy * 2.0, None

        monkeypatch.setattr(ts_ops, "token_shift_fwd", fake_ts_fwd)
        monkeypatch.setattr(ts_ops, "token_shift_bwd", fake_ts_bwd)
        c_ts = torch.compile(
            lambda x_i, cu_i: ts_ops.token_shift(x_i, cu_seqlens=cu_i),
            backend=backend,
            fullgraph=True,
        )
        custom_op_mod._BWD_RECENT_CACHE.clear()
        for retain in (False, True, False):
            x_t = torch.randn(1, 96, 16, requires_grad=True)
            counts["fwd"] = 0
            counts["bwd"] = 0
            counts["phase"] = "fwd"
            y_t = c_ts(x_t, cu)
            counts["phase"] = "bwd"
            y_t.sum().backward(retain_graph=retain)
            assert x_t.grad is not None
            assert counts["fwd"] == 1
            assert counts["bwd"] == 0

    del cu
    gc.collect()
    assert len(custom_op_mod._OP_CACHE_STORE) == 0


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("fullgraph", [True, False])
def test_compiled_non_contiguous_varlen_metadata_retain_graph_switch(
    monkeypatch, backend: str, dynamic: bool, fullgraph: bool,
):
    """Non-contiguous cu_seqlens / cu_seqlens_cpu must not create AOTAutograd donated
    buffers on token_shift or causal_conv1d_cp (retain_graph=False -> True -> False
    must pass across static/dynamic and fullgraph/non-fullgraph compilation) and must
    incur 0 backward chunk-index rebuilds."""
    import fla.modules.causal_conv1d.ops as conv_ops
    import fla.modules.token_shift.ops as ts_ops
    import fla.ops.utils.index as index_mod
    from fla.modules.causal_conv1d.cp import causal_conv1d_cp
    from fla.ops.cp.context import FLACPContext
    from fla.utils.custom_op import _CPU_LIVE_OWNERS, _CPU_VARLEN_CACHE, _CPU_VARLEN_LIVE

    orig_seg = index_mod._segmented_arange
    counts = {"fwd": 0, "bwd": 0, "phase": "fwd"}

    def counted_seg(*args, **kwargs):
        counts[counts["phase"]] += 1
        return orig_seg(*args, **kwargs)

    def fake_ts_fwd(x, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, chunk_size=64, **_kw):
        if cu_seqlens is not None and chunk_indices is None:
            index_mod.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        return x * 2.0, None

    def fake_ts_bwd(dy, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, chunk_size=64, **_kw):
        if cu_seqlens is not None and chunk_indices is None:
            index_mod.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        return dy * 2.0, None

    def fake_conv_fwd(x, chunk_indices=None, **_kw):
        assert chunk_indices is None or chunk_indices.is_contiguous()
        return x * 3.0, None

    def fake_conv_bwd(x, dy, weight=None, bias=None, residual=None, initial_state=None, chunk_indices=None, **_kw):
        assert chunk_indices is None or chunk_indices.is_contiguous()
        return (
            dy * 3.0,
            torch.zeros_like(weight) if weight is not None else None,
            torch.zeros_like(bias) if bias is not None else None,
            None,
            torch.zeros_like(initial_state) if initial_state is not None else None,
        )

    monkeypatch.setattr(index_mod, "_segmented_arange", counted_seg)
    monkeypatch.setattr(ts_ops, "token_shift_fwd", fake_ts_fwd)
    monkeypatch.setattr(ts_ops, "token_shift_bwd", fake_ts_bwd)
    monkeypatch.setattr(conv_ops, "causal_conv1d_fwd", fake_conv_fwd)
    monkeypatch.setattr(conv_ops, "causal_conv1d_bwd", fake_conv_bwd)

    cu = torch.tensor([0, 1, 36, 2, 96, 3], dtype=torch.long)[::2]
    cu_cpu = torch.tensor([0, 9, 36, 9, 96, 9], dtype=torch.long)[::2]
    assert not cu.is_contiguous() and not cu_cpu.is_contiguous()

    # 1) token_shift with non-contiguous cu_seqlens & cu_seqlens_cpu
    def run_ts(x_i, cu_i, cu_cpu_i):
        return ts_ops.token_shift(x_i, cu_seqlens=cu_i, cu_seqlens_cpu=cu_cpu_i)

    c_ts = torch.compile(run_ts, backend=backend, fullgraph=fullgraph, dynamic=dynamic)
    _CPU_VARLEN_CACHE.clear()
    _CPU_VARLEN_LIVE.clear()
    _CPU_LIVE_OWNERS.clear()
    for step, retain in enumerate((False, True, False)):
        x = torch.randn(1, 96, 16, requires_grad=True)
        counts["fwd"] = 0
        counts["bwd"] = 0
        counts["phase"] = "fwd"
        y = c_ts(x, cu, cu_cpu)
        counts["phase"] = "bwd"
        y.sum().backward(retain_graph=retain)
        assert x.grad is not None
        assert counts["fwd"] == (1 if step == 0 else 0)
        assert counts["bwd"] == 0

    # 2) causal_conv1d_cp with non-contiguous cu_seqlens & cu_seqlens_cpu
    cp_ctx = FLACPContext(
        group=None,
        cu_seqlens=cu,
        cu_seqlens_cpu=cu_cpu,
        layout="contiguous",
        is_first_rank=True,
        is_last_rank=True,
        pre_num_ranks=0,
        post_num_ranks=0,
        conv1d_kernel_size=4,
        pre_num_conv_tokens=0,
    )

    def run_conv_cp(x_i, w_i):
        return causal_conv1d_cp(x_i, w_i, cp_context=cp_ctx)

    c_conv = torch.compile(run_conv_cp, backend=backend, fullgraph=fullgraph, dynamic=dynamic)
    _CPU_VARLEN_CACHE.clear()
    _CPU_VARLEN_LIVE.clear()
    _CPU_LIVE_OWNERS.clear()
    for step, retain in enumerate((False, True, False)):
        x = torch.randn(1, 96, 16, requires_grad=True)
        w = torch.randn(16, 4, requires_grad=True)
        counts["fwd"] = 0
        counts["bwd"] = 0
        counts["phase"] = "fwd"
        y = c_conv(x, w)
        counts["phase"] = "bwd"
        y.sum().backward(retain_graph=retain)
        assert x.grad is not None and w.grad is not None
        assert counts["fwd"] == (1 if step == 0 else 0)
        assert counts["bwd"] == 0

    # 3) Explicit non-contiguous CP chunk_indices (stride == (4, 2)) via both
    #    causal_conv1d_cp and public causal_conv1d(..., cp_context=cp_ctx).
    base_idx = index_mod.prepare_chunk_indices(cu.contiguous(), 64)
    strided_idx = torch.stack([base_idx, base_idx], dim=2)[:, :, 0]
    assert strided_idx.stride() == (4, 2) and not strided_idx.is_contiguous()

    for run_explicit in (
        lambda x_i, w_i, idx_i: causal_conv1d_cp(x_i, w_i, chunk_indices=idx_i, cp_context=cp_ctx),
        lambda x_i, w_i, idx_i: conv_ops.causal_conv1d(x_i, w_i, chunk_indices=idx_i, cp_context=cp_ctx)[0],
    ):
        c_exp = torch.compile(run_explicit, backend=backend, fullgraph=fullgraph, dynamic=dynamic)
        for retain in (False, True, False):
            x = torch.randn(1, 96, 16, requires_grad=True)
            w = torch.randn(16, 4, requires_grad=True)
            y = c_exp(x, w, strided_idx)
            y.sum().backward(retain_graph=retain)
            if retain:
                y.sum().backward(retain_graph=False)
            assert x.grad is not None and w.grad is not None


def test_varlen_cache_cyclic_gc_no_deadlock_subprocess():
    """Cyclic GC triggered while populating _CPU_LIVE_OWNERS / _BWD_LIVE_OWNERS
    must never deadlock on _VARLEN_CACHE_LOCK."""
    import os
    import subprocess
    import sys

    script = """
import gc
import torch
import fla.utils.custom_op as cop

for thresh in (None, (50, 5, 5)):
    old_thresh = gc.get_threshold()
    try:
        if thresh is not None:
            gc.set_threshold(*thresh)
        for i in range(6000):
            cu = torch.tensor([0, 4 + (i % 7), 16], dtype=torch.long)
            cyc = [cu]
            cyc.append(cyc)
            cop._get_cpu_varlen_cache(cu, None)
        del cu, cyc
        for i in range(6000):
            cu = torch.tensor([0, 4 + (i % 7), 16], dtype=torch.long)
            cyc = [cu]
            cyc.append(cyc)
            cop._publish_bwd_cu_cache(cu, {"k": i})
        del cu, cyc
        gc.collect()
        assert len(cop._BWD_CU_CACHE) == 0, len(cop._BWD_CU_CACHE)
        assert len(cop._BWD_LIVE_OWNERS) == 0, len(cop._BWD_LIVE_OWNERS)
        assert len(cop._CPU_VARLEN_LIVE) == 0, len(cop._CPU_VARLEN_LIVE)
        assert len(cop._CPU_LIVE_OWNERS) == 0, len(cop._CPU_LIVE_OWNERS)
    finally:
        gc.set_threshold(*old_thresh)
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed ({proc.returncode}):\n{proc.stderr}"


def test_inner_op_cache_evicts_expired_temporary_storage_entries(monkeypatch):
    """Inner _OpCache dictionaries must prune expired storage-keyed ('T') entries
    for dead temporary tensors, and GDP chunk_fwd_h must derive chunk_offsets from
    the verified cu_seqlens without accumulating expired derived-tensor results."""
    import gc

    import fla.ops.gated_delta_product.chunk_fwd_h as gdp_fwd_h
    import fla.ops.utils.index as index_mod
    import fla.utils.custom_op as cop
    import fla.utils.decorators as dec

    # 1) Oversized CPU fallback with repeated temporary oversized tensors.
    cop._BWD_CU_CACHE.clear()
    cop._BWD_LIVE_OWNERS.clear()
    n_big = dec._CPU_SNAPSHOT_MAX_NUMEL + 32
    cu_big = torch.arange(0, n_big, dtype=torch.long) * 16
    with cop.custom_op_ctx(cu_big, cu_seqlens=cu_big):
        index_mod.prepare_chunk_indices(cu_big, 64)
        for _ in range(16):
            tmp_big = torch.arange(0, n_big, dtype=torch.long) * 8
            index_mod.prepare_chunk_indices(tmp_big, 64)
            del tmp_big
        gc.collect()
    outer_cache = cop._lookup_bwd_cu_cache(cu_big)
    assert outer_cache is not None
    expired = [k for k, (swrs, _, _) in outer_cache.items() if any(s.expired() for s in swrs)]
    assert len(expired) == 0
    assert len(outer_cache) == 2
    del cu_big, outer_cache
    gc.collect()
    assert len(cop._BWD_CU_CACHE) == 0

    # 2) GDP chunk_fwd_h under simulated device-style storage keying.
    class _DummyGrid:
        def __getitem__(self, _grid):
            return lambda *a, **kw: None

    monkeypatch.setattr(dec, "_cpu_int_tensor_snapshot", lambda _t: None)
    monkeypatch.setattr(gdp_fwd_h, "chunk_gated_delta_product_fwd_kernel_h_blockdim64", _DummyGrid())
    cu_gdp = torch.tensor([0, 64, 128], dtype=torch.long)
    cache_gdp = dec._OpCache()
    with dec._enter_op_cache(cache_gdp):
        for _ in range(16):
            k = torch.randn(1, 128, 2, 16)
            w = torch.randn(1, 128, 2, 16)
            u = torch.randn(1, 128, 2, 16)
            gdp_fwd_h.chunk_gated_delta_product_fwd_h(
                k=k,
                w=w,
                u=u,
                g=None,
                initial_state=None,
                output_final_state=False,
                chunk_size=64,
                save_new_value=False,
                cu_seqlens=cu_gdp,
                num_householder=2,
            )
    gc.collect()
    dec._prune_expired_op_cache(cache_gdp)
    expired_gdp = [k for k, (swrs, _, _) in cache_gdp.items() if any(s.expired() for s in swrs)]
    assert len(expired_gdp) == 0


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("dynamic", [False, True])
def test_bwd_cu_cache_temporary_view_and_post_gc_alias_safety(
    monkeypatch, backend: str, dynamic: bool,
):
    """Device-only backward cache must hit when forward receives a temporary
    contiguous view (`cu.view(-1)`) or a SavedVariable-only temporary tensor,
    must survive post-compile `gc.collect()` without being evicted by temporary
    alias collection, and must reclaim all entries once the backing storage dies."""
    import gc
    import weakref

    import fla.modules.token_shift.ops as ts_ops
    import fla.ops.utils.index as index_mod
    import fla.utils.custom_op as cop
    import fla.utils.decorators as dec

    monkeypatch.setattr(dec, "_CPU_SNAPSHOT_MAX_NUMEL", 0)
    monkeypatch.setattr(cop, "_CPU_SNAPSHOT_MAX_NUMEL", 0)

    orig_seg = index_mod._segmented_arange
    counts = {"fwd": 0, "bwd": 0, "phase": "fwd"}

    def counted_seg(*args, **kwargs):
        counts[counts["phase"]] += 1
        return orig_seg(*args, **kwargs)

    def fake_ts_fwd(x, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, chunk_size=64, **_kw):
        if cu_seqlens is not None and chunk_indices is None:
            index_mod.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        return x * 2.0, None

    def fake_ts_bwd(dy, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, chunk_size=64, **_kw):
        if cu_seqlens is not None and chunk_indices is None:
            index_mod.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        return dy * 2.0, None

    monkeypatch.setattr(index_mod, "_segmented_arange", counted_seg)
    monkeypatch.setattr(ts_ops, "token_shift_fwd", fake_ts_fwd)
    monkeypatch.setattr(ts_ops, "token_shift_bwd", fake_ts_bwd)

    torch._dynamo.reset()
    cop._BWD_CU_CACHE.clear()
    cop._BWD_LIVE_OWNERS.clear()
    compiled = torch.compile(
        lambda x_i, cu_i: ts_ops.token_shift(x_i, cu_seqlens=cu_i),
        backend=backend,
        fullgraph=True,
        dynamic=dynamic,
    )

    # 1) Temporary view `cu.view(-1)` passed directly into compiled callable.
    cu = torch.tensor([0, 8, 16], dtype=torch.long)
    x = torch.randn(1, 16, 8, requires_grad=True)
    counts["fwd"] = counts["bwd"] = 0
    counts["phase"] = "fwd"
    y = compiled(x, cu.view(-1))
    gc.collect()
    counts["phase"] = "bwd"
    y.sum().backward()
    assert counts["fwd"] == 1
    assert counts["bwd"] == 0

    # 2) Publishing through a temporary alias must not evict `cu`'s entry after GC,
    #    and repeated publishes must not accumulate weakrefs on `cu`.
    w0 = weakref.getweakrefcount(cu)
    for step in range(100):
        cop._publish_bwd_cu_cache(cu, {"k": step})
        cop._publish_bwd_cu_cache(cu.view(-1), {"k": step + 1000})
    gc.collect()
    assert weakref.getweakrefcount(cu) - w0 <= 1
    looked_up = cop._lookup_bwd_cu_cache(cu)
    assert looked_up is not None and looked_up["k"] == 1099

    # 3) SavedVariable-only temporary tensor (no Python ref alive during backward).
    x2 = torch.randn(1, 16, 8, requires_grad=True)
    counts["fwd"] = counts["bwd"] = 0
    counts["phase"] = "fwd"
    y2 = compiled(x2, torch.tensor([0, 8, 16], dtype=torch.long).view(-1))
    gc.collect()
    counts["phase"] = "bwd"
    y2.sum().backward()
    assert counts["fwd"] == 1
    assert counts["bwd"] == 0

    del x, y, x2, y2, cu
    gc.collect()
    assert len(cop._BWD_CU_CACHE) == 0
    assert len(cop._BWD_LIVE_OWNERS) == 0


def test_tensor_set_storage_swap_no_unbounded_cache_retention():
    """Repeated `Tensor.set_()` storage swaps on a persistent `cu_seqlens` must
    retire expired storages immediately without waiting for Python tensor death,
    while preserving live aliases and C++-only references."""
    import gc
    import weakref

    from fla.ops.utils.index import prepare_chunk_indices, prepare_chunk_offsets
    from fla.utils import custom_op as cop

    cop._CPU_VARLEN_CACHE.clear()
    cop._CPU_VARLEN_LIVE.clear()
    cop._CPU_LIVE_OWNERS.clear()
    cop._CPU_TENSOR_LAST_CDATA.clear()
    cop._WATCH_CPU_OWNERS.clear()
    cop._BWD_CU_CACHE.clear()
    cop._BWD_LIVE_OWNERS.clear()
    cop._BWD_TENSOR_LAST_CDATA.clear()
    cop._WATCH_BWD_OWNERS.clear()
    gc.collect()

    ref = torch.empty(1)
    cu = torch.tensor([0, 1, 256], dtype=torch.long)
    for step in range(1, 257):
        cu.set_(torch.tensor([0, step, 256], dtype=torch.long))
        with cop.custom_op_ctx(ref, cu_seqlens=cu):
            prepare_chunk_indices(cu, 64)
            prepare_chunk_offsets(cu, 64)
    gc.collect()
    assert len(cop._CPU_VARLEN_LIVE) == 1
    assert len(cop._CPU_LIVE_OWNERS) == 1
    assert sum(1 for swr, _, _ in cop._CPU_LIVE_OWNERS.values() if swr.expired()) == 0
    assert weakref.getweakrefcount(cu) == 1

    # Preserves valid alias when `cu.set_()` swaps away from shared storage.
    shared = torch.tensor([0, 16, 256], dtype=torch.long)
    alias = shared.view(-1)
    cu.set_(shared)
    del shared
    with cop.custom_op_ctx(ref, cu_seqlens=cu):
        idx_before = prepare_chunk_indices(cu, 64)
    cu.set_(torch.tensor([0, 32, 256], dtype=torch.long))
    with cop.custom_op_ctx(ref, cu_seqlens=cu):
        prepare_chunk_indices(cu, 64)
    gc.collect()
    assert len(cop._CPU_LIVE_OWNERS) == 2
    with cop.custom_op_ctx(ref, cu_seqlens=alias):
        idx_alias = prepare_chunk_indices(alias, 64)
    assert idx_alias is idx_before
    del alias
    gc.collect()
    assert len(cop._CPU_LIVE_OWNERS) == 1

    # Cross-path `set_()` (small CPU -> oversized CPU) detaches old CPU owner.
    cu.set_(torch.arange(65600, dtype=torch.long))
    with cop.custom_op_ctx(ref, cu_seqlens=cu):
        prepare_chunk_indices(cu, 64)
    gc.collect()
    assert len(cop._CPU_LIVE_OWNERS) == 0
    assert len(cop._BWD_LIVE_OWNERS) == 1

    # Repeated `set_()` on oversized BWD path keeps 1 entry and 0 expired owners.
    for step in range(1, 65):
        t = torch.arange(65600, dtype=torch.long)
        t[-1] = 65600 + step
        cu.set_(t)
        with cop.custom_op_ctx(ref, cu_seqlens=cu):
            prepare_chunk_indices(cu, 64)
    gc.collect()
    assert len(cop._BWD_CU_CACHE) == 1
    assert len(cop._BWD_LIVE_OWNERS) == 1
    assert sum(1 for swr, _, _ in cop._BWD_LIVE_OWNERS.values() if swr.expired()) == 0
    assert weakref.getweakrefcount(cu) == 1

    del cu, t
    gc.collect()
    assert len(cop._BWD_CU_CACHE) == 0
    assert len(cop._BWD_LIVE_OWNERS) == 0


def test_cyfa_recurrent_packed_length_validation_under_compile(monkeypatch):
    """Compiled `fused_recurrent_cyfa` must still validate `cu_seqlens[-1] == seq_len`
    rather than skipping the check globally inside `prepare_cu_seqlens`."""
    import fla.ops.cyfa.fused_recurrent as fr_mod
    from fla.ops.cyfa.fused_recurrent import fused_recurrent_cyfa
    from fla.ops.cyfa.utils import prepare_cu_seqlens

    # Helper validates under compiling=True unless defer_length_check=True (chunk path).
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    for bad_cu in ([0, 2, 3], [0, 2, 5]):
        bad = torch.tensor(bad_cu, dtype=torch.long)
        with pytest.raises(ValueError, match="cu_seqlens"):
            prepare_cu_seqlens(bad, batch_size=1, seq_len=4, device=torch.device("cpu"))
        out = prepare_cu_seqlens(
            bad,
            batch_size=1,
            seq_len=4,
            device=torch.device("cpu"),
            defer_length_check=True,
        )
        assert torch.equal(out, bad)
    monkeypatch.undo()

    # Public `fused_recurrent_cyfa` wrapper across eager, aot_eager, and inductor.
    B, T, H, K, V, C = 1, 4, 2, 8, 8, 1
    q = torch.randn(B, T, H, K)
    k = torch.randn(B, T, H, K)
    v = torch.randn(B, T, H, V)
    g = torch.randn(B, T, H)
    delta = torch.randn(B, T, H)
    beta = torch.randn(B, T, H)
    readout = torch.randn(H, C, C)
    qw = torch.ones(K)
    kw = torch.ones(K)

    orig_validate = fr_mod.validate_cyfa_inputs

    def _cpu_validate(*args, **kwargs):
        kwargs["require_cuda"] = False
        return orig_validate(*args, **kwargs)

    def _stub_qk_norm(q_in, k_in, *args, **kwargs):
        return q_in, k_in, torch.ones(q_in.shape[:-1]), torch.ones(k_in.shape[:-1])

    def _stub_fused_fwd(*args, **kwargs):
        return torch.zeros_like(args[5]), None

    monkeypatch.setattr(fr_mod, "validate_cyfa_inputs", _cpu_validate)
    monkeypatch.setattr(fr_mod, "qk_rmsnorm_fwd", _stub_qk_norm)
    monkeypatch.setattr(fr_mod.FusedRecurrentCyFAFunction, "apply", _stub_fused_fwd)

    for backend in (None, "aot_eager", "inductor"):
        torch._dynamo.reset()
        fn = fused_recurrent_cyfa if backend is None else torch.compile(fused_recurrent_cyfa, backend=backend)
        o, _ = fn(q, k, v, g, delta, beta, readout, qw, kw, 1e-5, 1e-5, cu_seqlens=torch.tensor([0, 2, 4]))
        assert o.shape == v.shape
        for bad_cu in ([0, 2, 3], [0, 2, 5]):
            with pytest.raises(ValueError, match="cu_seqlens"):
                fn(q, k, v, g, delta, beta, readout, qw, kw, 1e-5, 1e-5, cu_seqlens=torch.tensor(bad_cu))


def test_varlen_metadata_cache_stream_local_isolation(monkeypatch):
    """Accelerator varlen metadata caches must be stream-local (and fail closed
    when stream identity is unavailable) across CPU-mirror, meta_token, and BWD caches."""
    from types import SimpleNamespace

    from fla.ops.utils.index import prepare_chunk_indices, prepare_chunk_offsets
    from fla.utils import custom_op as cop

    # `_current_stream_key` extracts distinct stream identities from backend streams.
    fake_streams = {
        "a": SimpleNamespace(stream_id=7, cuda_stream=0x1000),
        "b": SimpleNamespace(stream_id=8, cuda_stream=0x2000),
    }
    active = ["a"]
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: fake_streams[active[0]])
    k_a = cop._current_stream_key(torch.device("cuda:0"))
    active[0] = "b"
    k_b = cop._current_stream_key(torch.device("cuda:0"))
    assert k_a == (7, 0x1000)
    assert k_b == (8, 0x2000)
    assert k_a != k_b
    assert cop._current_stream_key(torch.device("cpu")) == 0
    monkeypatch.undo()

    # Stream-local isolation across `_CPU_VARLEN_CACHE`, `_OP_CACHE_STORE`, and `_BWD_CU_CACHE`.
    ref = torch.empty(1)
    stream_id = [101]
    monkeypatch.setattr(cop, "_current_stream_key", lambda dev: stream_id[0])

    cu1 = torch.tensor([0, 4, 8], dtype=torch.long)
    cu2 = torch.tensor([0, 4, 8], dtype=torch.long)
    with cop.custom_op_ctx(ref, cu_seqlens=cu1):
        idx_a1 = prepare_chunk_indices(cu1, 4)
    with cop.custom_op_ctx(ref, cu_seqlens=cu2):
        idx_a2 = prepare_chunk_indices(cu2, 4)
    assert idx_a1 is idx_a2

    stream_id[0] = 202
    with cop.custom_op_ctx(ref, cu_seqlens=cu2):
        idx_b = prepare_chunk_indices(cu2, 4)
    assert idx_b is not idx_a1

    # `_OP_CACHE_STORE` + `_BWD_CU_CACHE` also isolate by stream.
    stream_id[0] = 101
    token = cop._varlen_meta_token_op(cu1, None)
    hit_same, verified_same, _ = cop._lookup_op_cache(token, cu1)
    assert hit_same is not None and verified_same
    cop._publish_bwd_cu_cache(cu1, {"stream": 101})
    assert cop._lookup_bwd_cu_cache(cu1) == {"stream": 101}

    stream_id[0] = 202
    hit_other, verified_other, _ = cop._lookup_op_cache(token, cu1)
    assert hit_other is None and not verified_other
    assert cop._lookup_bwd_cu_cache(cu1) is None

    # Fail closed when stream cannot be determined — including SSA `meta_token`.
    stream_id[0] = None
    with cop.custom_op_ctx(ref, cu_seqlens=cu1):
        idx_n1 = prepare_chunk_indices(cu1, 4)
    with cop.custom_op_ctx(ref, cu_seqlens=cu1):
        idx_n2 = prepare_chunk_indices(cu1, 4)
    assert idx_n1 is not idx_n2

    token_none = cop._varlen_meta_token_op(cu1, None)
    hit_none, verified_none, _ = cop._lookup_op_cache(token_none, cu1, ref_device=ref.device)
    assert (hit_none, verified_none) == (None, False)
    with cop.custom_op_ctx(ref, cu_seqlens=cu1, meta_token=token_none):
        off_n1 = prepare_chunk_offsets(cu1, 4)
    with cop.custom_op_ctx(ref, cu_seqlens=cu1, meta_token=token_none):
        off_n2 = prepare_chunk_offsets(cu1, 4)
    assert off_n1 is not off_n2

    # Stacked compiled layers must also fail closed when stream identity is unknown.
    import fla.modules.token_shift.ops as ts_ops
    from fla.ops.utils import index as index_mod

    builds = [0]
    orig_seg = index_mod._segmented_arange

    def counting_seg(*args, **kwargs):
        builds[0] += 1
        return orig_seg(*args, **kwargs)

    def fake_ts_fwd(x, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, chunk_size=64, **_kw):
        if cu_seqlens is not None and chunk_indices is None:
            index_mod.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        return x * 2.0, None

    monkeypatch.setattr(index_mod, "_segmented_arange", counting_seg)
    monkeypatch.setattr(ts_ops, "token_shift_fwd", fake_ts_fwd)

    def stacked(x, cu):
        y = ts_ops.token_shift(x, cu_seqlens=cu)
        y = ts_ops.token_shift(y, cu_seqlens=cu)
        return y

    big_cu = torch.zeros(65538, dtype=torch.long)
    big_cu[-2], big_cu[-1] = 4, 8
    for backend in ("aot_eager", "inductor"):
        torch._dynamo.reset()
        compiled_stacked = torch.compile(stacked, backend=backend, fullgraph=True)
        builds[0] = 0
        with torch.no_grad():
            compiled_stacked(torch.randn(1, 8, 4), big_cu)
            compiled_stacked(torch.randn(1, 8, 4), big_cu)
        assert builds[0] == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_varlen_metadata_cache_cuda_two_stream_isolation():
    """Two distinct CUDA streams with distinct input storages and identical
    `cu_seqlens_cpu` mirrors must not share unsynchronized device metadata."""
    from fla.ops.utils.index import prepare_chunk_indices, prepare_chunk_offsets
    from fla.utils.custom_op import custom_op_ctx

    device = torch.device("cuda")
    ref = torch.empty(1, device=device)
    cu_cpu = torch.tensor([0, 32, 64], dtype=torch.long)
    cu_a = cu_cpu.to(device)
    cu_b = cu_cpu.to(device)

    stream_a = torch.cuda.Stream(device=device)
    stream_b = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream_a):
        with custom_op_ctx(ref, cu_seqlens=cu_a, cu_seqlens_cpu=cu_cpu):
            idx_a = prepare_chunk_indices(cu_a, 16)
            off_a = prepare_chunk_offsets(cu_a, 16)
        with custom_op_ctx(ref, cu_seqlens=cu_b, cu_seqlens_cpu=cu_cpu):
            idx_a_reuse = prepare_chunk_indices(cu_b, 16)
            off_a_reuse = prepare_chunk_offsets(cu_b, 16)
    with torch.cuda.stream(stream_b), custom_op_ctx(ref, cu_seqlens=cu_b, cu_seqlens_cpu=cu_cpu):
        idx_b = prepare_chunk_indices(cu_b, 16)
        off_b = prepare_chunk_offsets(cu_b, 16)
    torch.cuda.synchronize(device)

    assert idx_a is idx_a_reuse
    assert off_a is off_a_reuse
    assert idx_b is not idx_a
    assert off_b is not off_a
    assert torch.equal(idx_b, idx_a)
    assert torch.equal(off_b, off_a)


def test_watched_storages_o1_amortized_reaping():
    """Temporary views backed by persistent storages move to `_WATCH_CPU_OWNERS`
    / `_WATCH_BWD_OWNERS` (strictly deduplicated `OrderedDict`s) and probe only
    `_WATCH_PROBE_BUDGET` alive entries per cache lookup (O(1)), while
    `gc.collect()` reclaims all expired watched owners immediately."""
    import gc

    from fla.ops.utils.index import prepare_chunk_indices
    from fla.utils import custom_op as cop

    cop._CPU_VARLEN_CACHE.clear()
    cop._CPU_VARLEN_LIVE.clear()
    cop._CPU_LIVE_OWNERS.clear()
    cop._CPU_TENSOR_LAST_CDATA.clear()
    cop._WATCH_CPU_OWNERS.clear()
    cop._BWD_CU_CACHE.clear()
    cop._BWD_LIVE_OWNERS.clear()
    cop._BWD_TENSOR_LAST_CDATA.clear()
    cop._WATCH_BWD_OWNERS.clear()
    gc.collect()

    ref = torch.empty(1)
    probe_cu = torch.tensor([0, 4, 8], dtype=torch.long)
    with cop.custom_op_ctx(ref, cu_seqlens=probe_cu):
        prepare_chunk_indices(probe_cu, 4)

    # Repeated temporary views of the SAME persistent backing storage must never
    # accumulate duplicate entries in `_WATCH_CPU_OWNERS` or `_WATCH_BWD_OWNERS`.
    persistent = torch.tensor([0, 4, 8], dtype=torch.long)
    for _ in range(1000):
        v = persistent.view(-1)
        with cop.custom_op_ctx(ref, cu_seqlens=v):
            prepare_chunk_indices(v, 4)
        cop._publish_bwd_cu_cache(v, {"k": 1})
    del v
    cop._get_cpu_varlen_cache(probe_cu, None, track_live=True)
    cop._lookup_bwd_cu_cache(probe_cu)
    assert len(cop._WATCH_CPU_OWNERS) == 1
    assert len(cop._WATCH_BWD_OWNERS) == 1
    del persistent
    gc.collect()
    assert len(cop._WATCH_CPU_OWNERS) == 0
    assert len(cop._WATCH_BWD_OWNERS) == 0

    bases = [torch.tensor([0, 4, 8], dtype=torch.long) for _ in range(128)]
    for b in bases:
        with cop.custom_op_ctx(ref, cu_seqlens=b.view(-1)):
            prepare_chunk_indices(b.view(-1), 4)
    del b

    # Drain newly dead view notifications into `_WATCH_CPU_OWNERS`.
    cop._get_cpu_varlen_cache(probe_cu, None, track_live=True)
    assert len(cop._WATCH_CPU_OWNERS) == 128

    # Each lookup rotates at most `_WATCH_PROBE_BUDGET` alive entries (strict O(1)).
    before = list(cop._WATCH_CPU_OWNERS)
    cop._get_cpu_varlen_cache(probe_cu, None, track_live=True)
    after = list(cop._WATCH_CPU_OWNERS)
    budget = cop._WATCH_PROBE_BUDGET
    assert after == before[budget:] + before[:budget]

    # Deleting the backing storages + GC sweeps and reclaims all watched owners.
    del bases
    gc.collect()
    assert len(cop._WATCH_CPU_OWNERS) == 0
    assert len(cop._CPU_LIVE_OWNERS) == 1  # only `probe_cu`

    del probe_cu
    gc.collect()
    assert len(cop._CPU_LIVE_OWNERS) == 0


def test_inflight_65_views_and_oversized_zero_backward_rebuilds(monkeypatch):
    """65 simultaneously in-flight compiled forwards with 65 distinct content
    keys followed by reverse-order backwards must incur 0 backward metadata
    rebuilds for both shared-storage row views and independent oversized CPU
    tensors."""
    import gc

    import fla.modules.token_shift.ops as ts_ops
    from fla.ops.utils import index as index_mod

    def fake_ts_fwd(x, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, chunk_size=64, **_kw):
        if cu_seqlens is not None and chunk_indices is None:
            index_mod.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        return x * 2.0, None

    def fake_ts_bwd(dy, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, chunk_size=64, **_kw):
        if cu_seqlens is not None and chunk_indices is None:
            index_mod.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        return dy * 2.0, None

    monkeypatch.setattr(ts_ops, "token_shift_fwd", fake_ts_fwd)
    monkeypatch.setattr(ts_ops, "token_shift_bwd", fake_ts_bwd)

    orig_seg = index_mod._segmented_arange
    counts = {"fwd": 0, "bwd": 0, "phase": "fwd"}

    def counting_seg(*args, **kwargs):
        counts[counts["phase"]] += 1
        return orig_seg(*args, **kwargs)

    monkeypatch.setattr(index_mod, "_segmented_arange", counting_seg)

    torch._dynamo.reset()
    compiled = torch.compile(ts_ops.token_shift, backend="inductor", fullgraph=True)

    # 1) 65 shared-storage row views with 65 distinct packed-length patterns.
    T = 140
    rows = torch.zeros((65, 3), dtype=torch.long)
    for i in range(65):
        rows[i] = torch.tensor([0, i + 1, T], dtype=torch.long)
    xs = [torch.randn(1, T, 4, requires_grad=True) for _ in range(65)]
    counts["fwd"] = counts["bwd"] = 0
    counts["phase"] = "fwd"
    ys = [compiled(xs[i], cu_seqlens=rows[i]) for i in range(65)]
    counts["phase"] = "bwd"
    for y in reversed(ys):
        y.sum().backward()
    assert counts["fwd"] == 65
    assert counts["bwd"] == 0

    del ys, xs, rows
    gc.collect()

    # 2) 65 independent oversized CPU tensors with 65 distinct patterns (`_BWD_CU_CACHE`).
    cus = []
    for i in range(65):
        c = torch.zeros(65538, dtype=torch.long)
        c[-2] = i + 1
        c[-1] = T
        cus.append(c)
    xs = [torch.randn(1, T, 4, requires_grad=True) for _ in range(65)]
    counts["fwd"] = counts["bwd"] = 0
    counts["phase"] = "fwd"
    ys = [compiled(xs[i], cu_seqlens=cus[i]) for i in range(65)]
    counts["phase"] = "bwd"
    for y in reversed(ys):
        y.sum().backward()
    assert counts["fwd"] == 65
    assert counts["bwd"] == 0


def test_inference_mode_and_no_grad_bounded_lru_no_live_retention(monkeypatch):
    """Forward-only inference (`torch.inference_mode`, `torch.no_grad`, or
    `save_for_bwd=False`) must stay bounded to the `FLA_TENSOR_CACHE_SIZE` LRU
    without retaining entries in `_CPU_VARLEN_LIVE` or `_BWD_CU_CACHE`, while
    still sharing metadata across stacked inference layers."""
    import gc
    import weakref

    import fla.modules.token_shift.ops as ts_ops
    from fla.ops.utils import index as index_mod
    from fla.utils import custom_op as cop

    cop._CPU_VARLEN_CACHE.clear()
    cop._CPU_VARLEN_LIVE.clear()
    cop._CPU_LIVE_OWNERS.clear()
    cop._CPU_TENSOR_LAST_CDATA.clear()
    cop._WATCH_CPU_OWNERS.clear()
    cop._BWD_CU_CACHE.clear()
    cop._BWD_LIVE_OWNERS.clear()
    cop._BWD_TENSOR_LAST_CDATA.clear()
    cop._WATCH_BWD_OWNERS.clear()
    gc.collect()

    ref = torch.empty(1)
    rows = torch.zeros((128, 3), dtype=torch.long)
    for i in range(128):
        rows[i] = torch.tensor([0, i + 1, 256], dtype=torch.long)

    # 1) Direct `custom_op_ctx` under `torch.inference_mode()` retains only the 4-entry LRU.
    wrefs = []
    with torch.inference_mode():
        for i in range(128):
            cu = rows[i]
            with cop.custom_op_ctx(ref, cu_seqlens=cu):
                idx = index_mod.prepare_chunk_indices(cu, 64)
                off = index_mod.prepare_chunk_offsets(cu, 64)
                wrefs.append(weakref.ref(idx))
                wrefs.append(weakref.ref(off))
                del idx, off
    gc.collect()
    alive = sum(1 for w in wrefs if w() is not None)
    assert alive == 8
    assert len(cop._CPU_VARLEN_LIVE) == 0
    assert len(cop._CPU_VARLEN_CACHE) == 4
    assert len(cop._BWD_CU_CACHE) == 0

    # 2) Compiled `token_shift` under `no_grad()` and `inference_mode()` retains
    #    zero live-storage entries while stacked layers still share LRU metadata.
    builds = [0]
    orig_seg = index_mod._segmented_arange

    def counting_seg(*args, **kwargs):
        builds[0] += 1
        return orig_seg(*args, **kwargs)

    def fake_ts_fwd(x, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, chunk_size=64, **_kw):
        if cu_seqlens is not None and chunk_indices is None:
            index_mod.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        return x * 2.0, None

    monkeypatch.setattr(index_mod, "_segmented_arange", counting_seg)
    monkeypatch.setattr(ts_ops, "token_shift_fwd", fake_ts_fwd)

    def stacked(x, cu):
        y = ts_ops.token_shift(x, cu_seqlens=cu)
        y = ts_ops.token_shift(y, cu_seqlens=cu)
        return y

    for mode_ctx in (torch.no_grad, torch.inference_mode):
        cop._CPU_VARLEN_CACHE.clear()
        cop._CPU_VARLEN_LIVE.clear()
        cop._BWD_CU_CACHE.clear()
        torch._dynamo.reset()
        compiled_stacked = torch.compile(stacked, backend="inductor", fullgraph=True)
        builds[0] = 0
        with mode_ctx():
            x = torch.randn(1, 256, 4)
            for i in range(64):
                compiled_stacked(x, rows[i])
        assert builds[0] == 64  # 2 stacked layers share 1 build per distinct row
        assert len(cop._CPU_VARLEN_LIVE) == 0
        assert len(cop._CPU_VARLEN_CACHE) <= 4
        assert len(cop._BWD_CU_CACHE) == 0


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_effectful_cp_ops_inference_no_dce_and_inference_mode_views(monkeypatch, backend: str):
    """[P1-1 / P1-2] Effectful CP collective ops must never be eliminated by
    Inductor or AOTAutograd during inference (`no_grad` and `inference_mode`)
    when `recv` is discarded, and views of their outputs must work inside
    `torch.inference_mode()` without FunctionalTensorMode storage KeyErrors."""
    import fla.modules.causal_conv1d.cp as conv_cp_mod
    import fla.modules.causal_conv1d.ops as conv_ops
    import fla.modules.token_shift.cp as ts_cp_mod
    import fla.modules.token_shift.ops as ts_ops
    import fla.ops.cp.comm as comm_mod
    from fla.ops.cp.context import FLACPContext

    comm_calls = [0]

    def fake_send_recv_fwd(x, group=None, reverse=False):
        comm_calls[0] += 1
        return x + 1.0

    def fake_send_recv_zigzag_fwd(front, back, group=None, reverse=False):
        comm_calls[0] += 1
        return front + 1.0, back + 2.0

    monkeypatch.setattr(comm_mod, "send_recv_fwd", fake_send_recv_fwd)
    monkeypatch.setattr(comm_mod, "send_recv_zigzag_fwd", fake_send_recv_zigzag_fwd)
    monkeypatch.setattr(comm_mod, "pack_process_group", lambda g: "fake_cp_pg" if g is not None else None)
    monkeypatch.setattr(comm_mod, "unpack_process_group", lambda name: "fake_pg_obj" if name else None)
    monkeypatch.setattr(
        conv_ops,
        "causal_conv1d_fwd",
        lambda x, weight, bias, residual, initial_state, output_final_state, activation, cu_seqlens, **kw: (x * 2.0, None),
    )
    monkeypatch.setattr(
        ts_ops,
        "token_shift_fwd",
        lambda x, cu_seqlens=None, cache=None, output_cache=False, **kw: (x * 2.0, None),
    )

    pg = object()
    ctx_r0 = FLACPContext(
        group=pg,
        cu_seqlens=torch.tensor([0, 8], dtype=torch.long),
        is_first_rank=True,
        is_last_rank=False,
        conv1d_kernel_size=4,
        pre_num_conv_tokens=0,
    )
    ctx_r1 = FLACPContext(
        group=pg,
        cu_seqlens=torch.tensor([0, 8], dtype=torch.long),
        is_first_rank=False,
        is_last_rank=True,
        conv1d_kernel_size=4,
        pre_num_conv_tokens=3,
    )

    def send_recv_discard(x):
        _ = comm_mod.send_recv(x, group=pg)
        return x * 2.0

    def send_recv_view(x):
        recv = comm_mod.send_recv(x, group=pg)
        return recv[:, -2:].contiguous()

    def send_recv_slice_discard(x):
        x_view, _ = comm_mod.send_recv(x, group=pg, length=2, dim=1)
        return x_view * 2.0

    def send_recv_zigzag_discard_and_view(x):
        _xv, _rf, rb = comm_mod.send_recv_zigzag(x, group=pg, length=2, dim=1)
        return rb[:, -1:].contiguous()

    def conv_r0(x, w):
        return conv_cp_mod.causal_conv1d_cp(x, w, cp_context=ctx_r0)

    def conv_r1(x, w):
        return conv_cp_mod.causal_conv1d_cp(x, w, cp_context=ctx_r1)

    def ts_r0(x):
        return ts_cp_mod.token_shift_cp(x, cp_context=ctx_r0)

    def ts_r1(x):
        return ts_cp_mod.token_shift_cp(x, cp_context=ctx_r1)

    x = torch.randn(1, 8, 4)
    w = torch.randn(4, 4)
    for mode_ctx in (torch.no_grad, torch.inference_mode):
        for fn, args in (
            (send_recv_discard, (x,)),
            (send_recv_view, (x,)),
            (send_recv_slice_discard, (x,)),
            (send_recv_zigzag_discard_and_view, (x,)),
            (conv_r0, (x, w)),
            (conv_r1, (x, w)),
            (ts_r0, (x,)),
            (ts_r1, (x,)),
        ):
            torch._dynamo.reset()
            compiled = torch.compile(fn, backend=backend, fullgraph=True)
            comm_calls[0] = 0
            with mode_ctx():
                out = compiled(*args)
            assert comm_calls[0] == 1, f"{fn.__name__} ({backend}, {mode_ctx.__name__}): calls={comm_calls[0]}"
            assert out.isfinite().all()


def _get_registered_effect(op):
    import torch._higher_order_ops.effects as eff

    if hasattr(eff, "SIDE_EFFECTS"):
        return eff.SIDE_EFFECTS.get(op)
    return eff._get_effect(op)


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_distributed_flce_effectful_no_dce_no_cse_and_pure_local_path(monkeypatch, backend: str):
    """[P1-3] Distributed FLCE (`process_group is not None`) must route to the
    effectful custom op so neither DCE nor CSE drops or merges collectives, while
    local FLCE (`process_group is None`) remains pure."""
    from torch._higher_order_ops.effects import _EffectType

    import fla.modules.fused_linear_cross_entropy.ops as flce_ops

    assert _get_registered_effect(torch.ops.fla.fused_linear_cross_entropy_fwd.default) is None
    assert _get_registered_effect(torch.ops.fla.fused_linear_cross_entropy_dist_fwd.default) is _EffectType.ORDERED

    calls = [0]
    seen_pg = []

    def fake_flce_fwd(
        x, target, weight, bias, ignore_index, label_smoothing, logit_scale,
        logit_softcapping, num_chunks, reduction, use_l2warp, l2_penalty_factor,
        accumulate_grad_in_fp32, process_group, **kw,
    ):
        calls[0] += 1
        seen_pg.append(process_group)
        loss = (x.float().sum() + weight.float().sum()) * 0.0 + 1.0
        dx = torch.ones_like(x)
        dw = torch.ones_like(weight)
        db = torch.ones_like(bias) if bias is not None else None
        return loss, dx, dw, db

    monkeypatch.setattr(flce_ops, "fused_linear_cross_entropy_fwd", fake_flce_fwd)
    monkeypatch.setattr(flce_ops, "pack_process_group", lambda pg: "fake_flce_pg" if pg is not None else None)
    monkeypatch.setattr(flce_ops, "unpack_process_group", lambda name: "fake_pg_obj" if name else None)

    pg = object()
    x = torch.randn(2, 4, 8)
    t = torch.zeros(2, 4, dtype=torch.long)
    w = torch.randn(16, 8)

    def discard_dist(xi, ti, wi):
        _ = flce_ops.fused_linear_cross_entropy_loss(xi, ti, wi, process_group=pg)
        return xi * 2.0

    def dup_dist(xi, ti, wi):
        l1 = flce_ops.fused_linear_cross_entropy_loss(xi, ti, wi, process_group=pg)
        l2 = flce_ops.fused_linear_cross_entropy_loss(xi, ti, wi, process_group=pg)
        return l1 + l2

    def view_dist(xi, ti, wi):
        loss = flce_ops.fused_linear_cross_entropy_loss(xi, ti, wi, process_group=pg)
        return loss.view(1).expand(4).contiguous()

    # Pure local path works without effectful wrapper
    torch._dynamo.reset()
    c_local = torch.compile(
        lambda xi, ti, wi: flce_ops.fused_linear_cross_entropy_loss(xi, ti, wi),
        backend=backend,
        fullgraph=True,
    )
    calls[0] = 0
    seen_pg.clear()
    with torch.no_grad():
        c_local(x, t, w)
    assert calls[0] == 1 and seen_pg == [None]

    # Distributed path: no DCE, no CSE, views work under inference_mode, and training works
    for mode_ctx in (torch.no_grad, torch.inference_mode):
        for fn, expected in ((discard_dist, 1), (dup_dist, 2), (view_dist, 1)):
            torch._dynamo.reset()
            c_fn = torch.compile(fn, backend=backend, fullgraph=True)
            calls[0] = 0
            seen_pg.clear()
            with mode_ctx():
                out = c_fn(x, t, w)
            assert calls[0] == expected, f"{fn.__name__} ({backend}, {mode_ctx.__name__}): calls={calls[0]}"
            assert seen_pg == ["fake_pg_obj"] * expected
            assert out.isfinite().all()

    # Training: duplicate identical distributed FLCE calls must both execute (no CSE)
    torch._dynamo.reset()
    c_dup_train = torch.compile(dup_dist, backend=backend, fullgraph=True)
    x_tr = x.clone().requires_grad_(True)
    w_tr = w.clone().requires_grad_(True)
    calls[0] = 0
    seen_pg.clear()
    out_tr = c_dup_train(x_tr, t, w_tr)
    out_tr.backward()
    assert calls[0] == 2
    assert seen_pg == ["fake_pg_obj", "fake_pg_obj"]
    assert x_tr.grad is not None and w_tr.grad is not None


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_cp_attention_effectful_vs_pure_local_no_dce_no_cse_and_views(monkeypatch, backend: str):
    """[P1-3 / P1-1 / P1-2] All 5 CP attention ops must register separate pure
    local vs effectful CP fwd/bwd custom ops, preserving collectives against
    DCE/CSE and supporting `torch.inference_mode()` views."""
    from torch._higher_order_ops.effects import _EffectType

    import fla.ops.gated_delta_product.chunk as gdp_chunk
    import fla.ops.gated_delta_rule.chunk as gdn_chunk
    import fla.ops.gdn2.chunk as gdn2_chunk
    import fla.ops.generalized_delta_rule.dplr.chunk as dplr_chunk
    import fla.ops.kda.chunk as kda_chunk
    import fla.utils.custom_op as cop
    from fla.ops.cp.context import FLACPContext

    # 1) Verify effect registry separation across all 5 CP attention op families.
    for pure_name, cp_name in (
        ("chunk_gated_delta_rule_fwd", "chunk_gated_delta_rule_cp_fwd"),
        ("chunk_gated_delta_rule_bwd", "chunk_gated_delta_rule_cp_bwd"),
        ("chunk_kda_fwd", "chunk_kda_cp_fwd"),
        ("chunk_kda_bwd", "chunk_kda_cp_bwd"),
        ("chunk_gated_delta_product_fwd", "chunk_gated_delta_product_cp_fwd"),
        ("chunk_gated_delta_product_bwd", "chunk_gated_delta_product_cp_bwd"),
        ("chunk_gdn2_fwd", "chunk_gdn2_cp_fwd"),
        ("chunk_gdn2_bwd", "chunk_gdn2_cp_bwd"),
        ("chunk_dplr_delta_rule_triton_fwd", "chunk_dplr_delta_rule_triton_cp_fwd"),
        ("chunk_dplr_delta_rule_triton_bwd", "chunk_dplr_delta_rule_triton_cp_bwd"),
    ):
        assert _get_registered_effect(getattr(torch.ops.fla, pure_name).default) is None, pure_name
        assert _get_registered_effect(getattr(torch.ops.fla, cp_name).default) is _EffectType.ORDERED, cp_name

    # Keep references to imported modules so ruff sees them as used.
    assert all(m is not None for m in (gdp_chunk, gdn_chunk, gdn2_chunk, dplr_chunk, kda_chunk))

    # 2) End-to-end compiled verification on GDN CP (discarded output, duplicate CSE,
    #    inference_mode views, and training fwd+bwd).
    monkeypatch.setattr(cop, "pack_process_group", lambda pg: "fake_cp_attn_pg" if pg is not None else None)
    monkeypatch.setattr(cop, "unpack_process_group", lambda name: "fake_pg_obj" if name else None)

    fwd_calls = [0]
    bwd_calls = [0]

    def fake_gdn_fwd(q, k, v, g, beta, cp_context=None, **_kw):
        fwd_calls[0] += 1
        cp_h0 = q.new_zeros(1, v.shape[2], q.shape[3], v.shape[3], dtype=torch.float32) if cp_context is not None else None
        return (
            g.float().clone(), v * 2.0, k.new_zeros(q.shape[0], q.shape[1], v.shape[2], 64),
            None, cp_h0, None, None, None, None,
        )

    def fake_gdn_bwd(q, k, v, g, beta, A, scale, initial_state, do, dht, cp_context=None, **_kw):
        bwd_calls[0] += 1
        return (
            torch.zeros_like(q), torch.zeros_like(k), do * 2.0,
            torch.zeros_like(beta), torch.zeros_like(g), None, None, None,
        )

    monkeypatch.setattr(gdn_chunk, "chunk_gated_delta_rule_fwd", fake_gdn_fwd)
    monkeypatch.setattr(gdn_chunk, "chunk_gated_delta_rule_bwd", fake_gdn_bwd)

    cu = torch.tensor([0, 8], dtype=torch.long)
    cp_ctx = FLACPContext(group=object(), cu_seqlens=cu, is_first_rank=False, is_last_rank=False)
    q = torch.randn(1, 8, 2, 16)
    k = torch.randn(1, 8, 2, 16)
    v = torch.randn(1, 8, 2, 16)
    g = -torch.rand(1, 8, 2)
    beta = torch.sigmoid(torch.randn(1, 8, 2))

    def cp_discard(qi, ki, vi, gi, bi):
        _ = gdn_chunk.chunk_gated_delta_rule(qi, ki, vi, gi, bi, cp_context=cp_ctx)
        return vi * 3.0

    def cp_dup_view(qi, ki, vi, gi, bi):
        o1, _ = gdn_chunk.chunk_gated_delta_rule(qi, ki, vi, gi, bi, cp_context=cp_ctx)
        o2, _ = gdn_chunk.chunk_gated_delta_rule(qi, ki, vi, gi, bi, cp_context=cp_ctx)
        return (o1[:, :4] + o2[:, 4:]).contiguous()

    for mode_ctx in (torch.no_grad, torch.inference_mode):
        for fn, expected in ((cp_discard, 1), (cp_dup_view, 2)):
            torch._dynamo.reset()
            c_fn = torch.compile(fn, backend=backend, fullgraph=True)
            fwd_calls[0] = 0
            with mode_ctx():
                out = c_fn(q, k, v, g, beta)
            assert fwd_calls[0] == expected, f"{fn.__name__} ({backend}, {mode_ctx.__name__}): {fwd_calls[0]}"
            assert out.isfinite().all()

    # Training with duplicate CP calls: both forwards AND both backwards execute (no CSE).
    torch._dynamo.reset()
    c_train = torch.compile(cp_dup_view, backend=backend, fullgraph=True)
    qt, kt, vt, gt, bt = [t.clone().requires_grad_(True) for t in (q, k, v, g, beta)]
    fwd_calls[0] = 0
    bwd_calls[0] = 0
    out_tr = c_train(qt, kt, vt, gt, bt)
    out_tr.sum().backward()
    assert fwd_calls[0] == 2
    assert bwd_calls[0] == 2
    assert vt.grad is not None


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_bwd_cu_cache_merges_heterogeneous_chunk_sizes_without_overwrite(monkeypatch, backend: str):
    """[P2-1] Different training ops with distinct chunk sizes (e.g. BT=128 and
    BT=64) sharing the same device-only/oversized `cu_seqlens` must merge their
    schedules in `_BWD_CU_CACHE` instead of overwriting, incurring 0 backward
    rebuilds in both separate compiled blocks and single fullgraph views."""
    import gc

    import fla.modules.causal_conv1d.cp as conv_cp_mod
    import fla.modules.causal_conv1d.ops as conv_ops
    import fla.modules.token_shift.ops as ts_ops
    import fla.ops.cp.comm as comm_mod
    import fla.ops.utils.index as index_mod
    import fla.utils.custom_op as cop
    import fla.utils.decorators as dec_mod
    from fla.ops.cp.context import FLACPContext

    monkeypatch.setattr(dec_mod, "_CPU_SNAPSHOT_MAX_NUMEL", 0)
    monkeypatch.setattr(cop, "_CPU_SNAPSHOT_MAX_NUMEL", 0)
    monkeypatch.setattr(comm_mod, "pack_process_group", lambda g: "fake_pg" if g is not None else None)
    monkeypatch.setattr(comm_mod, "unpack_process_group", lambda name: "fake_pg_obj" if name else None)
    monkeypatch.setattr(comm_mod, "send_recv_fwd", lambda x, group=None, reverse=False: x.clone())

    orig_seg = index_mod._segmented_arange
    counts = {"fwd": 0, "bwd": 0, "phase": "fwd"}

    def counted_seg(*args, **kwargs):
        counts[counts["phase"]] += 1
        return orig_seg(*args, **kwargs)

    monkeypatch.setattr(index_mod, "_segmented_arange", counted_seg)

    def fake_conv_fwd(x, weight, bias, residual, initial_state, output_final_state, activation, cu_seqlens, **kw):
        # `_causal_conv1d_cp_fwd_op` already computed `prepare_chunk_indices(cu_seqlens, chunk_size=128)`.
        assert kw.get("chunk_size") == 128 and kw.get("chunk_indices") is not None
        return x * 2.0, None

    def fake_conv_bwd(x, dy, dht, weight, bias, residual, initial_state, activation, cu_seqlens, **kw):
        assert kw.get("chunk_size") == 128 and kw.get("chunk_indices") is not None
        dh0 = torch.zeros_like(initial_state) if initial_state is not None else None
        return dy * 2.0, torch.zeros_like(weight), None, None, dh0

    def fake_ts_fwd(x, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, chunk_size=64, **kw):
        index_mod.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        return x * 2.0, None

    def fake_ts_bwd(dy, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, chunk_size=64, **kw):
        index_mod.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        return dy * 2.0, None

    monkeypatch.setattr(conv_ops, "causal_conv1d_fwd", fake_conv_fwd)
    monkeypatch.setattr(conv_ops, "causal_conv1d_bwd", fake_conv_bwd)
    monkeypatch.setattr(ts_ops, "token_shift_fwd", fake_ts_fwd)
    monkeypatch.setattr(ts_ops, "token_shift_bwd", fake_ts_bwd)

    cu = torch.tensor([0, 64, 192], dtype=torch.long)
    cp_ctx = FLACPContext(
        group=object(),
        cu_seqlens=cu,
        is_first_rank=False,
        is_last_rank=False,
        conv1d_kernel_size=4,
        pre_num_conv_tokens=3,
    )

    # Case 1: Two separately compiled blocks sharing the same `cu`.
    torch._dynamo.reset()
    c_conv = torch.compile(
        lambda xi, wi: conv_cp_mod.causal_conv1d_cp(xi, wi, cp_context=cp_ctx, chunk_size=128),
        backend=backend,
        fullgraph=True,
    )
    c_ts = torch.compile(lambda xi, cui: ts_ops.token_shift(xi, cu_seqlens=cui), backend=backend, fullgraph=True)

    cop._BWD_CU_CACHE.clear()
    cop._BWD_RECENT_CACHE.clear()
    x = torch.randn(1, 192, 4, requires_grad=True)
    w = torch.randn(4, 4, requires_grad=True)
    counts["fwd"] = counts["bwd"] = 0
    counts["phase"] = "fwd"
    y = c_ts(c_conv(x, w), cu)
    counts["phase"] = "bwd"
    y.sum().backward()
    assert counts["fwd"] == 2
    assert counts["bwd"] == 0

    # Case 2: Single fullgraph using `cu` and `cu.view(-1)` (distinct SSA tokens, same storage).
    torch._dynamo.reset()

    def combined(xi, wi, cui):
        h = conv_cp_mod.causal_conv1d_cp(xi, wi, cp_context=cp_ctx, chunk_size=128)
        return ts_ops.token_shift(h, cu_seqlens=cui.view(-1))

    c_combined = torch.compile(combined, backend=backend, fullgraph=True)
    cop._BWD_CU_CACHE.clear()
    cop._BWD_RECENT_CACHE.clear()
    x2 = torch.randn(1, 192, 4, requires_grad=True)
    w2 = torch.randn(4, 4, requires_grad=True)
    counts["fwd"] = counts["bwd"] = 0
    counts["phase"] = "fwd"
    y2 = c_combined(x2, w2, cu)
    counts["phase"] = "bwd"
    y2.sum().backward()
    assert counts["fwd"] == 2
    assert counts["bwd"] == 0

    del cu, x, w, y, x2, w2, y2
    gc.collect()
    assert len(cop._BWD_CU_CACHE) == 0


def test_completed_training_graphs_retire_live_metadata_and_global_cap(monkeypatch):
    """[P2-2] Completed training iterations must retire their live metadata
    entries immediately on backward completion (keeping only the bounded recent
    LRU for `retain_graph=True`), and abandoned forwards across distinct storages
    must obey a global live entry bound."""
    import gc

    import fla.modules.token_shift.ops as ts_ops
    import fla.ops.utils.index as index_mod
    import fla.utils.custom_op as cop

    orig_seg = index_mod._segmented_arange
    counts = {"fwd": 0, "bwd": 0, "phase": "fwd"}

    def counted_seg(*args, **kwargs):
        counts[counts["phase"]] += 1
        return orig_seg(*args, **kwargs)

    def fake_ts_fwd(x, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, chunk_size=64, **kw):
        if cu_seqlens is not None and chunk_indices is None:
            index_mod.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        return x * 2.0, None

    def fake_ts_bwd(dy, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, chunk_size=64, **kw):
        if cu_seqlens is not None and chunk_indices is None:
            index_mod.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        return dy * 2.0, None

    monkeypatch.setattr(index_mod, "_segmented_arange", counted_seg)
    monkeypatch.setattr(ts_ops, "token_shift_fwd", fake_ts_fwd)
    monkeypatch.setattr(ts_ops, "token_shift_bwd", fake_ts_bwd)

    for cache in (
        cop._CPU_VARLEN_CACHE,
        cop._CPU_VARLEN_LIVE,
        cop._CPU_LIVE_OWNERS,
        cop._CPU_TENSOR_LAST_CDATA,
        cop._WATCH_CPU_OWNERS,
        cop._BWD_CU_CACHE,
        cop._BWD_RECENT_CACHE,
        cop._BWD_LIVE_OWNERS,
        cop._BWD_TENSOR_LAST_CDATA,
        cop._WATCH_BWD_OWNERS,
    ):
        cache.clear()
    gc.collect()

    torch._dynamo.reset()
    compiled = torch.compile(ts_ops.token_shift, backend="inductor", fullgraph=True)

    # 1) 128 sequential completed training steps over one persistent backing storage:
    #    live caches retire to 0 after each backward, recent LRU stays <= 4, 0 bwd rebuilds.
    T = 256
    rows = torch.zeros((128, 3), dtype=torch.long)
    for i in range(128):
        rows[i] = torch.tensor([0, i + 1, T], dtype=torch.long)

    counts["fwd"] = counts["bwd"] = 0
    for i in range(128):
        x = torch.randn(1, T, 4, requires_grad=True)
        counts["phase"] = "fwd"
        y = compiled(x, cu_seqlens=rows[i])
        assert len(cop._CPU_VARLEN_LIVE) == 1
        counts["phase"] = "bwd"
        y.sum().backward()
        assert len(cop._CPU_VARLEN_LIVE) == 0
    assert counts["fwd"] == 128
    assert counts["bwd"] == 0
    assert len(cop._CPU_VARLEN_LIVE) == 0
    assert len(cop._CPU_VARLEN_CACHE) <= 4
    assert len(cop._BWD_CU_CACHE) == 0
    assert len(cop._BWD_RECENT_CACHE) <= 4

    # 2) `retain_graph=True` second backward still hits the recent LRU with 0 rebuilds.
    x_rg = torch.randn(1, T, 4, requires_grad=True)
    counts["fwd"] = counts["bwd"] = 0
    counts["phase"] = "fwd"
    y_rg = compiled(x_rg, cu_seqlens=rows[0])
    counts["phase"] = "bwd"
    y_rg.sum().backward(retain_graph=True)
    y_rg.sum().backward()
    assert counts["bwd"] == 0

    # 3) Global live bound across multiple distinct persistent storages without backward.
    monkeypatch.setattr(cop, "_varlen_live_limit", lambda _max_size: 16)
    cop._CPU_VARLEN_LIVE.clear()
    cop._CPU_LIVE_OWNERS.clear()
    cop._BWD_CU_CACHE.clear()
    cop._BWD_LIVE_OWNERS.clear()
    ref = torch.empty(1)
    storages = [torch.tensor([0, i + 1, T], dtype=torch.long) for i in range(40)]
    for s in storages:
        with cop.custom_op_ctx(ref, cu_seqlens=s, save_for_bwd=True):
            index_mod.prepare_chunk_indices(s, 64)
        cop._publish_bwd_cu_cache(s, {"k": 1})
    assert len(cop._CPU_VARLEN_LIVE) <= 16
    assert len(cop._BWD_CU_CACHE) <= 16


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_checkpointed_effectful_ops_compile(monkeypatch, backend: str):
    """[Round 15 P1] Compiled activation checkpointing (`use_reentrant=False`)
    over effectful distributed ops (`send_recv`, distributed FLCE, CP GDN)
    must compile and execute without token-lifting crashes or duplicate
    forward collectives in backward, while preserving inference-only DCE."""
    import torch.utils.checkpoint as ckpt

    import fla.modules.fused_linear_cross_entropy.ops as flce_ops
    import fla.ops.cp.comm as comm_mod
    import fla.ops.gated_delta_rule.chunk as gdn_chunk
    import fla.utils.custom_op as cop
    from fla.ops.cp.context import FLACPContext

    # 1) Checkpointed `send_recv`: Case A (bwd ignores recv), Case B (bwd uses recv),
    #    and chained + consecutive checkpointed blocks.
    class _FakePG:
        group_name = "r15_ckpt_pg"

    pg = _FakePG()
    monkeypatch.setitem(cop._MOCK_PG_REGISTRY, pg.group_name, pg)
    sr_calls = {"fwd": 0, "bwd": 0}

    def fake_sr_fwd(x, group=None, reverse=False):
        if not reverse:
            sr_calls["fwd"] += 1
            return x * 2.0 + 1.0
        sr_calls["bwd"] += 1
        return x * 2.0

    monkeypatch.setattr(comm_mod, "send_recv_fwd", fake_sr_fwd)

    torch._dynamo.reset()
    sr_calls["fwd"] = sr_calls["bwd"] = 0

    @torch.compile(backend=backend, fullgraph=True)
    def sr_case_a(x):
        def blk(t):
            r = comm_mod.send_recv(t, pg)
            return t * 3.0 + r * 0.0
        return ckpt.checkpoint(blk, x, use_reentrant=False)

    xa = torch.randn(2, 4, requires_grad=True)
    ya = sr_case_a(xa)
    ya.sum().backward()
    assert sr_calls == {"fwd": 1, "bwd": 1}, (backend, sr_calls)
    assert torch.allclose(xa.grad, torch.full_like(xa, 3.0))

    torch._dynamo.reset()
    sr_calls["fwd"] = sr_calls["bwd"] = 0

    @torch.compile(backend=backend, fullgraph=True)
    def sr_two_blocks(x):
        def blk1(t):
            r1 = comm_mod.send_recv(t, pg)
            r2 = comm_mod.send_recv(r1.relu(), pg)
            return r2.sin() + t

        def blk2(t):
            r = comm_mod.send_recv(t, pg)
            return r.cos() + t * 0.5

        h = ckpt.checkpoint(blk1, x, use_reentrant=False)
        return ckpt.checkpoint(blk2, h, use_reentrant=False)

    xb1 = torch.randn(2, 4, requires_grad=True)
    xb2 = xb1.detach().clone().requires_grad_(True)
    yb1 = sr_two_blocks(xb1)
    yb1.sum().backward()
    assert sr_calls == {"fwd": 3, "bwd": 3}, (backend, sr_calls)
    h_ref = (((xb2 * 2.0 + 1.0).relu()) * 2.0 + 1.0).sin() + xb2
    yb2 = (h_ref * 2.0 + 1.0).cos() + h_ref * 0.5
    yb2.sum().backward()
    assert torch.allclose(yb1, yb2, atol=1e-5, rtol=1e-5)
    assert torch.allclose(xb1.grad, xb2.grad, atol=1e-5, rtol=1e-5)

    # Inference-only DCE still preserves unused effectful ops (via `_sink_tokens`).
    torch._dynamo.reset()
    sr_calls["fwd"] = sr_calls["bwd"] = 0

    @torch.compile(backend=backend, fullgraph=True)
    def sr_unused_infer(x):
        _ = comm_mod.send_recv(x, pg)
        return x + 1.0

    with torch.inference_mode():
        sr_unused_infer(torch.randn(2, 4))
    assert sr_calls["fwd"] == 1
    with torch.no_grad():
        sr_unused_infer(torch.randn(2, 4))
    assert sr_calls["fwd"] == 2

    # 2) Checkpointed distributed FLCE.
    flce_calls = [0]

    def fake_flce_fwd(
        x, target, weight, bias, ignore_index, label_smoothing, logit_scale,
        logit_softcapping, num_chunks, reduction, use_l2warp, l2_penalty_factor,
        accumulate_grad_in_fp32, process_group, **kw,
    ):
        flce_calls[0] += 1
        loss = (x.float().sum() + weight.float().sum()) * 0.0 + 1.0
        return loss, torch.ones_like(x), torch.ones_like(weight), (torch.ones_like(bias) if bias is not None else None)

    monkeypatch.setattr(flce_ops, "fused_linear_cross_entropy_fwd", fake_flce_fwd)
    monkeypatch.setattr(flce_ops, "pack_process_group", lambda g: "r15_flce_pg" if g is not None else None)
    monkeypatch.setattr(flce_ops, "unpack_process_group", lambda name: "r15_flce_pg_obj" if name else None)

    torch._dynamo.reset()
    flce_calls[0] = 0

    @torch.compile(backend=backend, fullgraph=True)
    def ckpt_flce(xi, ti, wi):
        def blk(a, b):
            return flce_ops.fused_linear_cross_entropy_loss(a, ti, b, process_group=pg)
        return ckpt.checkpoint(blk, xi, wi, use_reentrant=False)

    xf = torch.randn(2, 4, 8, requires_grad=True)
    tf = torch.zeros(2, 4, dtype=torch.long)
    wf = torch.randn(16, 8, requires_grad=True)
    loss_f = ckpt_flce(xf, tf, wf)
    loss_f.backward()
    assert flce_calls[0] == 1, (backend, flce_calls)
    assert xf.grad is not None and wf.grad is not None

    # 3) Checkpointed CP GDN.
    gdn_calls = {"fwd": 0, "bwd": 0}
    monkeypatch.setattr(cop, "pack_process_group", lambda g: "r15_cp_gdn_pg" if g is not None else None)
    monkeypatch.setattr(cop, "unpack_process_group", lambda name: "r15_cp_gdn_pg_obj" if name else None)

    def fake_gdn_fwd(q, k, v, g, beta, cp_context=None, **_kw):
        gdn_calls["fwd"] += 1
        cp_h0 = q.new_zeros(1, v.shape[2], q.shape[3], v.shape[3], dtype=torch.float32) if cp_context is not None else None
        return (
            g.float().clone(), v * 2.0, k.new_zeros(q.shape[0], q.shape[1], v.shape[2], 64),
            None, cp_h0, None, None, None, None,
        )

    def fake_gdn_bwd(q, k, v, g, beta, A, scale, initial_state, do, dht, cp_context=None, **_kw):
        gdn_calls["bwd"] += 1
        return (
            torch.zeros_like(q), torch.zeros_like(k), do * 2.0,
            torch.zeros_like(beta), torch.zeros_like(g), None, None, None,
        )

    monkeypatch.setattr(gdn_chunk, "chunk_gated_delta_rule_fwd", fake_gdn_fwd)
    monkeypatch.setattr(gdn_chunk, "chunk_gated_delta_rule_bwd", fake_gdn_bwd)

    cu = torch.tensor([0, 8], dtype=torch.long)
    cp_ctx = FLACPContext(group=pg, cu_seqlens=cu, is_first_rank=False, is_last_rank=False)
    torch._dynamo.reset()

    @torch.compile(backend=backend, fullgraph=True)
    def ckpt_gdn(qi, ki, vi, gi, bi):
        def blk(q_, k_, v_, g_, b_):
            o, _ = gdn_chunk.chunk_gated_delta_rule(q_, k_, v_, g_, b_, cp_context=cp_ctx)
            return o.sin()
        return ckpt.checkpoint(blk, qi, ki, vi, gi, bi, use_reentrant=False)

    q = torch.randn(1, 8, 2, 16, requires_grad=True)
    k = torch.randn(1, 8, 2, 16, requires_grad=True)
    v = torch.randn(1, 8, 2, 16, requires_grad=True)
    g = (-torch.rand(1, 8, 2)).requires_grad_(True)
    beta = torch.sigmoid(torch.randn(1, 8, 2)).requires_grad_(True)
    out_gdn = ckpt_gdn(q, k, v, g, beta)
    out_gdn.sum().backward()
    assert gdn_calls == {"fwd": 1, "bwd": 1}, (backend, gdn_calls)
    assert v.grad is not None and torch.allclose(v.grad, 2.0 * (v.detach() * 2.0).cos(), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_cse_and_checkpoint_remat_retire_live_metadata(monkeypatch, backend: str):
    """[Round 15 P2-1] Backward CSE (2 fwds, 1 bwd) and activation checkpointing
    (2 fwds including remat, 1 bwd) must release autograd-graph leases cleanly
    after backward on both CPU-snapshot and `_BWD_CU_CACHE` paths, retaining
    only the `FLA_TENSOR_CACHE_SIZE` recent LRU and incurring 0 remat/bwd rebuilds."""
    import torch.utils.checkpoint as ckpt

    import fla.modules.token_shift.ops as ts_ops
    import fla.ops.utils.index as index_mod
    import fla.utils.custom_op as cop
    import fla.utils.decorators as dec_mod

    rebuilds = [0]
    orig_seg = index_mod._segmented_arange

    def counted_seg(*args, **kwargs):
        rebuilds[0] += 1
        return orig_seg(*args, **kwargs)

    def fake_ts_fwd(x, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, chunk_size=64, **kw):
        if cu_seqlens is not None and chunk_indices is None:
            index_mod.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        return x * 2.0, None

    def fake_ts_bwd(dy, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, chunk_size=64, **kw):
        if cu_seqlens is not None and chunk_indices is None:
            index_mod.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        return dy * 2.0, None

    monkeypatch.setattr(index_mod, "_segmented_arange", counted_seg)
    monkeypatch.setattr(ts_ops, "token_shift_fwd", fake_ts_fwd)
    monkeypatch.setattr(ts_ops, "token_shift_bwd", fake_ts_bwd)

    def _clear_all():
        for c in (
            cop._CPU_VARLEN_CACHE, cop._CPU_VARLEN_LIVE, cop._CPU_LIVE_OWNERS,
            cop._CPU_TENSOR_LAST_CDATA, cop._WATCH_CPU_OWNERS,
            cop._BWD_CU_CACHE, cop._BWD_RECENT_CACHE, cop._BWD_LIVE_OWNERS,
            cop._BWD_TENSOR_LAST_CDATA, cop._WATCH_BWD_OWNERS,
            cop._OP_CACHE_STORE, cop._OP_CACHE_PAYLOAD_LRU,
        ):
            c.clear()

    for mode, snap_limit in (("cpu", 65536), ("bwd_cu", 2)):
        monkeypatch.setattr(cop, "_CPU_SNAPSHOT_MAX_NUMEL", snap_limit)
        monkeypatch.setattr(dec_mod, "_CPU_SNAPSHOT_MAX_NUMEL", snap_limit)

        # 1) Backward CSE: `token_shift(x, cu) + token_shift(y, cu)` over 16 distinct views.
        torch._dynamo.reset()
        _clear_all()

        @torch.compile(backend=backend, fullgraph=True)
        def cse_fn(x, y, cu):
            return ts_ops.token_shift(x, cu_seqlens=cu) + ts_ops.token_shift(y, cu_seqlens=cu)

        cus = [torch.tensor([0, 4 + (i % 7), 16], dtype=torch.long) for i in range(16)]
        for cu in cus:
            x = torch.randn(1, 16, 4, requires_grad=True)
            y = torch.randn(1, 16, 4, requires_grad=True)
            out = cse_fn(x, y, cu)
            assert (len(cop._CPU_VARLEN_LIVE) if mode == "cpu" else len(cop._OP_CACHE_PAYLOAD_LRU)) == 1
            out.sum().backward()
            assert len(cop._CPU_VARLEN_LIVE) == 0 and len(cop._OP_CACHE_PAYLOAD_LRU) == 0 and len(cop._BWD_CU_CACHE) == 0
        assert len(cop._CPU_VARLEN_CACHE) <= 4 and len(cop._BWD_RECENT_CACHE) <= 4

        # 2) Activation checkpointing: rematerialized fwd + bwd incur 0 rebuilds and 0 live retention.
        torch._dynamo.reset()
        _clear_all()
        rebuilds[0] = 0

        @torch.compile(backend=backend, fullgraph=True)
        def ckpt_fn(x, cu):
            return ckpt.checkpoint(
                lambda t: ts_ops.token_shift(t, cu_seqlens=cu).sin(),
                x,
                use_reentrant=False,
            )

        for cu in cus:
            x = torch.randn(1, 16, 4, requires_grad=True)
            out = ckpt_fn(x, cu)
            assert (len(cop._CPU_VARLEN_LIVE) if mode == "cpu" else len(cop._OP_CACHE_PAYLOAD_LRU)) == 1
            after_fwd = rebuilds[0]
            out.sum().backward()
            assert rebuilds[0] == after_fwd, (mode, backend, "remat/bwd rebuilt!")
            assert len(cop._CPU_VARLEN_LIVE) == 0 and len(cop._OP_CACHE_PAYLOAD_LRU) == 0 and len(cop._BWD_CU_CACHE) == 0
        assert len(cop._CPU_VARLEN_CACHE) <= 4 and len(cop._BWD_RECENT_CACHE) <= 4


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_graph_scoped_leases_prevent_premature_retirement(monkeypatch, backend: str):
    """[Round 15 P2-2] Two overlapping graphs A and B sharing `cu_seqlens` must
    each hold an independent lease token: A running `backward(retain_graph=True)`
    twice or hitting forward CSE (1 fwd, 2 bwds) followed by 7 unrelated steps
    displacing the 4-entry LRU must never prematurely retire B's live metadata."""
    import fla.modules.token_shift.ops as ts_ops
    import fla.ops.utils.index as index_mod
    import fla.utils.custom_op as cop
    import fla.utils.decorators as dec_mod

    rebuilds = [0]
    orig_seg = index_mod._segmented_arange

    def counted_seg(*args, **kwargs):
        rebuilds[0] += 1
        return orig_seg(*args, **kwargs)

    def fake_ts_fwd(x, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, chunk_size=64, **kw):
        if cu_seqlens is not None and chunk_indices is None:
            index_mod.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        return x * 2.0, None

    def fake_ts_bwd(dy, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, chunk_size=64, **kw):
        if cu_seqlens is not None and chunk_indices is None:
            index_mod.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        return dy * 2.0, None

    monkeypatch.setattr(index_mod, "_segmented_arange", counted_seg)
    monkeypatch.setattr(ts_ops, "token_shift_fwd", fake_ts_fwd)
    monkeypatch.setattr(ts_ops, "token_shift_bwd", fake_ts_bwd)

    def _clear_all():
        for c in (
            cop._CPU_VARLEN_CACHE, cop._CPU_VARLEN_LIVE, cop._CPU_LIVE_OWNERS,
            cop._CPU_TENSOR_LAST_CDATA, cop._WATCH_CPU_OWNERS,
            cop._BWD_CU_CACHE, cop._BWD_RECENT_CACHE, cop._BWD_LIVE_OWNERS,
            cop._BWD_TENSOR_LAST_CDATA, cop._WATCH_BWD_OWNERS,
        ):
            c.clear()

    for mode, snap_limit in (("cpu", 65536), ("bwd_cu", 2)):
        monkeypatch.setattr(cop, "_CPU_SNAPSHOT_MAX_NUMEL", snap_limit)
        monkeypatch.setattr(dec_mod, "_CPU_SNAPSHOT_MAX_NUMEL", snap_limit)

        # 1) Graph A runs `retain_graph=True` twice, then 7 unrelated steps displace LRU -> Graph B hits with 0 rebuilds.
        torch._dynamo.reset()
        _clear_all()
        single_fn = torch.compile(lambda x, c: ts_ops.token_shift(x, cu_seqlens=c), backend=backend, fullgraph=True)
        cu_shared = torch.tensor([0, 6, 16], dtype=torch.long)
        rebuilds[0] = 0
        ya = single_fn(torch.randn(1, 16, 4, requires_grad=True), cu_shared)
        yb = single_fn(torch.randn(1, 16, 4, requires_grad=True), cu_shared)
        ya.sum().backward(retain_graph=True)
        ya.sum().backward(retain_graph=False)
        assert (len(cop._CPU_VARLEN_LIVE) if mode == "cpu" else len(cop._OP_CACHE_PAYLOAD_LRU)) == 1
        for i in range(7):
            cu_u = torch.tensor([0, 1 + i, 16], dtype=torch.long)
            single_fn(torch.randn(1, 16, 4, requires_grad=True), cu_u).sum().backward()
        before_b = rebuilds[0]
        yb.sum().backward()
        assert rebuilds[0] == before_b, (mode, backend, "retain_graph prematurely retired Graph B")
        assert len(cop._CPU_VARLEN_LIVE) == 0 and len(cop._OP_CACHE_PAYLOAD_LRU) == 0 and len(cop._BWD_CU_CACHE) == 0

        # 2) Graph A has forward CSE (1 fwd, 2 bwds), then 7 unrelated steps -> Graph B hits with 0 rebuilds.
        torch._dynamo.reset()
        _clear_all()

        @torch.compile(backend=backend, fullgraph=True)
        def fwd_cse_fn(x, cu):
            return ts_ops.token_shift(x, cu_seqlens=cu) + ts_ops.token_shift(x, cu_seqlens=cu)

        rebuilds[0] = 0
        ya = fwd_cse_fn(torch.randn(1, 16, 4, requires_grad=True), cu_shared)
        yb = single_fn(torch.randn(1, 16, 4, requires_grad=True), cu_shared)
        ya.sum().backward()
        for i in range(7):
            cu_u = torch.tensor([0, 1 + i, 16], dtype=torch.long)
            single_fn(torch.randn(1, 16, 4, requires_grad=True), cu_u).sum().backward()
        before_b = rebuilds[0]
        yb.sum().backward()
        assert rebuilds[0] == before_b, (mode, backend, "fwd-CSE prematurely retired Graph B")
        assert len(cop._CPU_VARLEN_LIVE) == 0 and len(cop._OP_CACHE_PAYLOAD_LRU) == 0 and len(cop._BWD_CU_CACHE) == 0

    # 3) Dropped graph, view/multi-output partial diff, `autograd.grad`, and pure in-place mutation.
    monkeypatch.setattr(cop, "_CPU_SNAPSHOT_MAX_NUMEL", 65536)
    monkeypatch.setattr(dec_mod, "_CPU_SNAPSHOT_MAX_NUMEL", 65536)
    torch._dynamo.reset()
    _clear_all()
    cu = torch.tensor([0, 6, 16], dtype=torch.long)
    c1 = torch.compile(lambda x, c: ts_ops.token_shift(x, cu_seqlens=c), backend=backend, fullgraph=True)
    y = c1(torch.randn(1, 16, 4, requires_grad=True), cu)
    assert len(cop._CPU_VARLEN_LIVE) == 1
    del y
    assert len(cop._CPU_VARLEN_LIVE) == 0

    def multi_view(x, c):
        out = ts_ops.token_shift(x, cu_seqlens=c)
        return out.transpose(1, 2), out.view(-1), torch.tensor(1)

    c2 = torch.compile(multi_view, backend=backend, fullgraph=True)
    o1, _o2, _ = c2(torch.randn(1, 16, 4, requires_grad=True), cu)
    assert len(cop._CPU_VARLEN_LIVE) == 1
    o1.sum().backward()
    assert len(cop._CPU_VARLEN_LIVE) == 0

    def mutate_only(x, c):
        x.add_(ts_ops.token_shift(x.clone(), cu_seqlens=c))

    c3 = torch.compile(mutate_only, backend=backend, fullgraph=True)
    y_mut = torch.randn(1, 16, 4, requires_grad=True).clone()
    c3(y_mut, cu)
    assert len(cop._CPU_VARLEN_LIVE) == 1
    y_mut.sum().backward()
    assert len(cop._CPU_VARLEN_LIVE) == 0


def test_global_cap_eviction_does_not_orphan_live_owners(monkeypatch):
    """[Round 15 P2-3] Inserting a second view of a storage at the global live cap
    must keep the storage registered in `_CPU_LIVE_OWNERS` / `_BWD_LIVE_OWNERS`
    so dying backing storages never leave orphaned entries behind."""
    import gc

    import fla.utils.custom_op as cop
    import fla.utils.decorators as dec_mod

    for c in (
        cop._CPU_VARLEN_CACHE, cop._CPU_VARLEN_LIVE, cop._CPU_LIVE_OWNERS,
        cop._CPU_TENSOR_LAST_CDATA, cop._WATCH_CPU_OWNERS,
        cop._BWD_CU_CACHE, cop._BWD_RECENT_CACHE, cop._BWD_LIVE_OWNERS,
        cop._BWD_TENSOR_LAST_CDATA, cop._WATCH_BWD_OWNERS,
    ):
        c.clear()

    # 1) CPU live cache (`_CPU_VARLEN_LIVE` + `_CPU_LIVE_OWNERS`) at full global cap.
    live_limit = cop._varlen_live_limit(cop._tensor_cache_max_size())
    x_ref = torch.zeros(1)
    tensors = [torch.tensor([[0, i + 1, 2000], [0, i + 100, 2000]], dtype=torch.long) for i in range(live_limit)]
    for t in tensors:
        with cop.custom_op_ctx(x_ref, cu_seqlens=t[0], save_for_bwd=True):
            pass
    assert len(cop._CPU_VARLEN_LIVE) == live_limit
    assert len(cop._CPU_LIVE_OWNERS) == live_limit

    for t in tensors:
        with cop.custom_op_ctx(x_ref, cu_seqlens=t[1], save_for_bwd=True):
            pass
    assert len(cop._CPU_VARLEN_LIVE) == live_limit
    assert len(cop._CPU_LIVE_OWNERS) == live_limit

    del tensors, t
    gc.collect()
    assert len(cop._CPU_VARLEN_LIVE) == 0
    assert len(cop._CPU_LIVE_OWNERS) == 0

    # 2) Backward-only cache (`_BWD_CU_CACHE` + `_BWD_LIVE_OWNERS`) at full global cap.
    monkeypatch.setattr(cop, "_CPU_SNAPSHOT_MAX_NUMEL", 2)
    monkeypatch.setattr(dec_mod, "_CPU_SNAPSHOT_MAX_NUMEL", 2)
    tensors = [torch.tensor([[0, i + 1, 2000], [0, i + 100, 2000]], dtype=torch.long) for i in range(live_limit)]
    for t in tensors:
        cop._publish_bwd_cu_cache(t[0], {"k": 1})
    assert len(cop._BWD_CU_CACHE) == live_limit
    assert len(cop._BWD_LIVE_OWNERS) == live_limit

    for t in tensors:
        cop._publish_bwd_cu_cache(t[1], {"k": 2})
    assert len(cop._BWD_CU_CACHE) == live_limit
    assert len(cop._BWD_LIVE_OWNERS) == live_limit

    del tensors, t
    gc.collect()
    assert len(cop._BWD_CU_CACHE) == 0
    assert len(cop._BWD_LIVE_OWNERS) == 0


def test_cold_import_fla_does_not_monkeypatch_aot_autograd():
    """[Round 16 P1-1 / P2-3] Cold `import fla` must succeed cleanly without
    monkeypatching `AOTDispatchAutograd.post_compile` or installing process-wide
    AOTAutograd lease hooks (avoiding PyTorch 2.15 import cycles and imposing
    zero overhead on unrelated models)."""
    import subprocess
    import sys

    code = (
        "import fla\n"
        "import fla.utils.custom_op as co\n"
        "assert not hasattr(co, '_install_graph_lease_hooks')\n"
        "from torch._functorch._aot_autograd import runtime_wrappers\n"
        "assert not getattr(runtime_wrappers.AOTDispatchAutograd.post_compile, '_fla_lease_wrapped', False)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_token_scoped_leases_mixed_outputs_compiled_autograd_nested_grad_and_retain(
    monkeypatch,
    backend: str,
):
    """[Round 16 P1-2 / P2-1 / P2-2] Token-scoped varlen leases saved in
    `ctx.save_for_backward` must handle:
    1) Mixed outputs including tensors from an unrelated upstream compiled graph
       (no unbounded retention across 64 iterations and no premature retirement
       when the upstream graph runs backward first).
    2) Fullgraph Compiled Autograd (`torch._dynamo.compiled_autograd._enable`).
    3) Nested `with torch.no_grad(): compiled_fn()` with internal `enable_grad()`.
    4) Switching `backward(retain_graph=False)` -> `backward(retain_graph=True)`
       under Inductor (including `dynamic=True`) without donated-buffer errors.
    """
    import gc

    import fla.modules.token_shift.ops as ts_ops
    import fla.ops.utils.index as index_mod
    import fla.utils.custom_op as cop
    import fla.utils.decorators as dec_mod

    rebuilds = [0]
    orig_seg = index_mod._segmented_arange

    def counted_seg(*args, **kwargs):
        rebuilds[0] += 1
        return orig_seg(*args, **kwargs)

    def fake_ts_fwd(x, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, chunk_size=64, **kw):
        if cu_seqlens is not None and chunk_indices is None:
            index_mod.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        return x * 2.0, None

    def fake_ts_bwd(dy, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, chunk_size=64, **kw):
        if cu_seqlens is not None and chunk_indices is None:
            index_mod.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        return dy * 2.0, None

    monkeypatch.setattr(index_mod, "_segmented_arange", counted_seg)
    monkeypatch.setattr(ts_ops, "token_shift_fwd", fake_ts_fwd)
    monkeypatch.setattr(ts_ops, "token_shift_bwd", fake_ts_bwd)

    def _clear_all():
        for c in (
            cop._CPU_VARLEN_CACHE,
            cop._CPU_VARLEN_LIVE,
            cop._CPU_LIVE_OWNERS,
            cop._CPU_TENSOR_LAST_CDATA,
            cop._WATCH_CPU_OWNERS,
            cop._BWD_CU_CACHE,
            cop._BWD_RECENT_CACHE,
            cop._BWD_LIVE_OWNERS,
            cop._BWD_TENSOR_LAST_CDATA,
            cop._WATCH_BWD_OWNERS,
            cop._OP_CACHE_STORE,
            cop._OP_CACHE_PAYLOAD_LRU,
        ):
            c.clear()

    for mode, snap_limit in (("cpu", 65536), ("bwd_cu", 2)):
        monkeypatch.setattr(cop, "_CPU_SNAPSHOT_MAX_NUMEL", snap_limit)
        monkeypatch.setattr(dec_mod, "_CPU_SNAPSHOT_MAX_NUMEL", snap_limit)

        # 1) Mixed outputs with unrelated upstream compiled graph.
        torch._dynamo.reset()
        _clear_all()
        upstream = torch.compile(lambda t: t.cos(), backend=backend, fullgraph=True)
        compiled_pressure = torch.compile(
            lambda x, c: ts_ops.token_shift(x, cu_seqlens=c),
            backend=backend,
            fullgraph=True,
        )

        @torch.compile(backend=backend, fullgraph=True)
        def mixed_block(first, second, cu):
            out = ts_ops.token_shift(second, cu_seqlens=cu)
            return first.view(-1), out.transpose(1, 2), out.view(-1)

        first = upstream(torch.randn(1, 16, 4, requires_grad=True))
        cu = torch.tensor([0, 6, 16], dtype=torch.long)
        for _ in range(64):
            sec = torch.randn(1, 16, 4, requires_grad=True)
            _fv, _ot, ov = mixed_block(first, sec, cu)
            ov.sum().backward()
        gc.collect()
        assert len(cop._CPU_VARLEN_LIVE) == 0
        assert len(cop._BWD_CU_CACHE) == 0
        assert len(cop._OP_CACHE_STORE) == 0
        assert len(cop._OP_CACHE_PAYLOAD_LRU) == 0

        # Running `first`'s backward must not retire `out`'s lease even after compiled LRU eviction.
        _clear_all()
        rebuilds[0] = 0
        first = upstream(torch.randn(1, 16, 4, requires_grad=True))
        sec = torch.randn(1, 16, 4, requires_grad=True)
        fv, _ot, ov = mixed_block(first, sec, cu)
        assert rebuilds[0] == 1
        target_cpu_key = next(iter(cop._CPU_VARLEN_CACHE)) if mode == "cpu" else None
        fv.sum().backward()
        for split in (1, 2, 3, 4, 5, 7, 8):
            with torch.no_grad():
                compiled_pressure(
                    torch.randn(1, 16, 4),
                    torch.tensor([0, split, 16], dtype=torch.long),
                )
        if mode == "cpu":
            assert target_cpu_key not in cop._CPU_VARLEN_CACHE
            assert target_cpu_key in cop._CPU_VARLEN_LIVE
        else:
            assert len(cop._OP_CACHE_PAYLOAD_LRU) == 1
        before_bwd = rebuilds[0]
        ov.sum().backward()
        assert rebuilds[0] == before_bwd, (mode, backend, "upstream backward retired downstream lease")
        gc.collect()
        assert len(cop._CPU_VARLEN_LIVE) == 0
        assert len(cop._BWD_CU_CACHE) == 0
        assert len(cop._OP_CACHE_STORE) == 0
        assert len(cop._OP_CACHE_PAYLOAD_LRU) == 0

        # 2) Fullgraph Compiled Autograd.
        torch._dynamo.reset()
        _clear_all()
        compiled_ts = torch.compile(
            lambda x, c: ts_ops.token_shift(x, cu_seqlens=c),
            backend=backend,
            fullgraph=True,
        )
        with torch._dynamo.compiled_autograd._enable(torch.compile(backend=backend, fullgraph=True)):
            x_ca = torch.randn(1, 16, 4, requires_grad=True)
            y_ca = compiled_ts(x_ca, cu)
            y_ca.sum().backward()
            assert x_ca.grad is not None
        gc.collect()
        assert len(cop._CPU_VARLEN_LIVE) == 0
        assert len(cop._BWD_CU_CACHE) == 0
        assert len(cop._OP_CACHE_STORE) == 0
        assert len(cop._OP_CACHE_PAYLOAD_LRU) == 0

        # 3) Nested `no_grad()` -> `enable_grad()` with real compiled LRU eviction pressure.
        torch._dynamo.reset()
        _clear_all()
        rebuilds[0] = 0
        compiled_pressure = torch.compile(
            lambda x, c: ts_ops.token_shift(x, cu_seqlens=c),
            backend=backend,
            fullgraph=True,
        )

        @torch.compile(backend=backend, fullgraph=True)
        def nested_enable_grad(x, c):
            with torch.enable_grad():
                return ts_ops.token_shift(x, cu_seqlens=c)

        with torch.no_grad():
            x_ng = torch.randn(1, 16, 4, requires_grad=True)
            y_ng = nested_enable_grad(x_ng, cu)
        assert y_ng.requires_grad
        assert (len(cop._CPU_VARLEN_LIVE) if mode == "cpu" else len(cop._OP_CACHE_PAYLOAD_LRU)) == 1
        target_cpu_key = next(iter(cop._CPU_VARLEN_CACHE)) if mode == "cpu" else None
        for split in (1, 2, 3, 4, 5, 7, 8):
            with torch.no_grad():
                compiled_pressure(
                    torch.randn(1, 16, 4),
                    torch.tensor([0, split, 16], dtype=torch.long),
                )
        if mode == "cpu":
            assert target_cpu_key not in cop._CPU_VARLEN_CACHE
            assert target_cpu_key in cop._CPU_VARLEN_LIVE
        else:
            assert len(cop._OP_CACHE_PAYLOAD_LRU) == 1
        before_ng = rebuilds[0]
        y_ng.sum().backward()
        assert rebuilds[0] == before_ng, (mode, backend, "nested enable_grad rebuilt metadata")
        gc.collect()
        assert len(cop._CPU_VARLEN_LIVE) == 0
        assert len(cop._BWD_CU_CACHE) == 0
        assert len(cop._OP_CACHE_STORE) == 0
        assert len(cop._OP_CACHE_PAYLOAD_LRU) == 0

        # 4) `retain_graph=False` -> `retain_graph=True` -> `retain_graph=False` with `dynamic=True`.
        torch._dynamo.reset()
        _clear_all()
        rebuilds[0] = 0
        dyn_ts = torch.compile(
            lambda x, c: ts_ops.token_shift(x, cu_seqlens=c),
            backend=backend,
            fullgraph=True,
            dynamic=True,
        )
        dyn_ts(torch.randn(1, 16, 4, requires_grad=True), cu).sum().backward(retain_graph=False)
        cu_dyn = torch.tensor([0, 7, 20], dtype=torch.long)
        y_dyn = dyn_ts(torch.randn(1, 20, 4, requires_grad=True), cu_dyn)
        y_dyn.sum().backward(retain_graph=True)
        assert (len(cop._CPU_VARLEN_LIVE) if mode == "cpu" else len(cop._OP_CACHE_PAYLOAD_LRU)) == 1
        y_dyn.sum().backward(retain_graph=False)
        gc.collect()
        assert len(cop._CPU_VARLEN_LIVE) == 0
        assert len(cop._BWD_CU_CACHE) == 0
        assert len(cop._OP_CACHE_STORE) == 0
        assert len(cop._OP_CACHE_PAYLOAD_LRU) == 0


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_mutated_backing_storage_set_never_reuses_stale_varlen_indices(monkeypatch, backend: str):
    """[Round 17 P1] Mutating a shared backing storage in place and re-wrapping
    via `torch.empty(0).set_(backing)` (same `storage._cdata` and reset `_version == 1`)
    must never inherit stale `chunk_indices` from a previous completed iteration."""
    import fla.modules.token_shift.ops as ts_ops
    import fla.ops.utils.index as index_mod

    seen: list[tuple[str, list[list[int]]]] = []

    def spy_ts_fwd(x, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, chunk_size=64, **_kw):
        ci = index_mod.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        seen.append(("fwd", ci.tolist()))
        return x * float(len(ci)), None

    def spy_ts_bwd(dy, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, chunk_size=64, **_kw):
        ci = index_mod.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        seen.append(("bwd", ci.tolist()))
        return dy * float(len(ci)), None

    monkeypatch.setattr(ts_ops, "token_shift_fwd", spy_ts_fwd)
    monkeypatch.setattr(ts_ops, "token_shift_bwd", spy_ts_bwd)

    torch._dynamo.reset()
    run = torch.compile(lambda x, c: ts_ops.token_shift(x, cu_seqlens=c), backend=backend, fullgraph=True)

    backing = torch.full((65537,), 128, dtype=torch.int64)
    backing[0] = 0
    expected = {64: [[0, 0], [1, 0]], 65: [[0, 0], [0, 1], [1, 0]]}
    for split in (64, 65, 64):
        backing[1] = split
        cu = torch.empty(0, dtype=torch.int64).set_(backing)
        x = torch.randn(1, 128, 4, requires_grad=True)
        y = run(x, cu)
        y.sum().backward()
        assert seen[-2] == ("fwd", expected[split]), (backend, split, seen[-2])
        assert seen[-1] == ("bwd", expected[split]), (backend, split, seen[-1])
        assert torch.allclose(y, x * float(len(expected[split])))
        assert torch.allclose(x.grad, torch.full_like(x, float(len(expected[split]))))


def test_token_payload_global_cap_and_cpu_snapshot_deduplication(monkeypatch):
    """[Round 17 P2-1 & P2-2]
    1. Simultaneously in-flight oversized graphs must obey `_varlen_live_limit`
       across `_OP_CACHE_PAYLOAD_LRU` (evicting oldest cached metadata tensors
       while allowing evicted graphs to rebuild safely in backward).
    2. Many separately compiled blocks sharing the same CPU `cu_seqlens` must
       deduplicate to a single canonical `bytes` snapshot across all token
       leases, `_CPU_VARLEN_LIVE`, and `_CPU_VARLEN_CACHE`."""
    import gc

    import fla.modules.token_shift.ops as ts_ops
    import fla.ops.utils.index as index_mod
    import fla.utils.custom_op as cop

    def fake_ts_fwd(x, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, chunk_size=64, **_kw):
        if cu_seqlens is not None and chunk_indices is None:
            index_mod.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        return x * 2.0, None

    def fake_ts_bwd(dy, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, chunk_size=64, **_kw):
        if cu_seqlens is not None and chunk_indices is None:
            index_mod.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        return dy * 2.0, None

    monkeypatch.setattr(ts_ops, "token_shift_fwd", fake_ts_fwd)
    monkeypatch.setattr(ts_ops, "token_shift_bwd", fake_ts_bwd)

    # 1) Global payload cap across 1,280 in-flight oversized graphs.
    torch._dynamo.reset()
    cop._OP_CACHE_STORE.clear()
    cop._OP_CACHE_PAYLOAD_LRU.clear()
    live_limit = cop._varlen_live_limit(cop._tensor_cache_max_size())
    run = torch.compile(lambda x, c: ts_ops.token_shift(x, cu_seqlens=c), backend="aot_eager", fullgraph=True)

    outs = []
    cus = []
    for _ in range(live_limit + 256):
        cu_i = torch.full((65537,), 128, dtype=torch.int64)
        cu_i[0] = 0
        cu_i[1] = 64
        x_i = torch.randn(1, 128, 4, requires_grad=True)
        outs.append(run(x_i, cu_i))
        cus.append(cu_i)

    non_empty_tokens = sum(1 for entry in cop._OP_CACHE_STORE.values() if entry[2])
    assert len(cop._OP_CACHE_PAYLOAD_LRU) == live_limit
    assert non_empty_tokens == live_limit
    # [Round 18 P2-1] Retained backwards on evicted early graphs must re-track
    # payloads in `_OP_CACHE_PAYLOAD_LRU` so live non-empty token caches stay
    # strictly capped at `live_limit` instead of growing to `live_limit + 256`.
    for i in range(256):
        outs[i].sum().backward(retain_graph=True)
    non_empty_after_ret = sum(1 for entry in cop._OP_CACHE_STORE.values() if entry[2])
    assert len(cop._OP_CACHE_PAYLOAD_LRU) == live_limit
    assert non_empty_after_ret == live_limit
    # Evicted early graph still completes non-retained backward cleanly.
    outs[0].sum().backward()
    outs.clear()
    cus.clear()
    gc.collect()
    assert len(cop._OP_CACHE_STORE) == 0
    assert len(cop._OP_CACHE_PAYLOAD_LRU) == 0

    # 2) 64 separately compiled blocks sharing a 65,536-elem CPU `cu_seqlens` hold 1 bytes snapshot
    #    across BOTH outer caches AND inner `_OpCache` keys (no duplicate per-helper snapshots),
    #    and lease entries hold only lightweight integer entry IDs (no `bytes` snapshots).
    def _collect_all_bytes_ids() -> set[int]:
        ids: set[int] = set()

        def _walk(obj):
            if isinstance(obj, bytes):
                ids.add(id(obj))
            elif isinstance(obj, (tuple, list, set)):
                for item in obj:
                    _walk(item)
            elif isinstance(obj, dict):
                for dk, dv in obj.items():
                    _walk(dk)
                    if isinstance(dv, dict):
                        _walk(dv)

        _walk(cop._CPU_VARLEN_LIVE)
        for live_entry in cop._CPU_VARLEN_LIVE.values():
            _walk(live_entry[0])
        _walk(cop._CPU_LIVE_KEY_BY_ID)
        _walk(cop._CPU_VARLEN_CACHE)
        for recent_cache in cop._CPU_VARLEN_CACHE.values():
            _walk(recent_cache)
        for store_entry in cop._OP_CACHE_STORE.values():
            _walk(store_entry[2])
            if store_entry[4] is not None:
                _walk(store_entry[4].entries)
        return ids

    cop._CPU_VARLEN_CACHE.clear()
    cop._CPU_VARLEN_LIVE.clear()
    cop._CPU_LIVE_KEY_BY_ID.clear()
    cop._OP_CACHE_STORE.clear()
    cu64 = torch.full((65536,), 128, dtype=torch.long)
    cu64[0] = 0
    cu64[1] = 64
    h = torch.randn(1, 128, 4, requires_grad=True)
    for _ in range(64):
        h = run(h, cu64)
    for entry in cop._OP_CACHE_STORE.values():
        lease = entry[4]
        if lease is not None:
            for kind, ref in lease.entries:
                if kind == "cpu":
                    assert isinstance(ref, int), f"Lease must store int handle, got {type(ref)}"
    snap_ids = _collect_all_bytes_ids()
    assert len(cop._OP_CACHE_STORE) == 64
    assert len(snap_ids) == 1, f"Expected 1 canonical snapshot across outer + inner _OpCache, got {len(snap_ids)}"
    h.sum().backward()
    del h
    gc.collect()
    assert len(cop._CPU_VARLEN_LIVE) == 0
    assert len(cop._CPU_LIVE_KEY_BY_ID) == 0
    assert len(cop._OP_CACHE_STORE) == 0
    assert len(_collect_all_bytes_ids()) == 1

    # 3) [Round 18 P2-2 / Round 19 P2-3] 1,280 distinct-content 65,536-elem CPU forwards must not
    #    retain evicted `bytes` snapshots inside surviving `_VarlenTokenLease` entries or duplicate
    #    snapshots inside inner `_OpCache` keys.
    cop._CPU_VARLEN_CACHE.clear()
    outs_cpu = []
    cus_cpu = []
    for i in range(live_limit + 256):
        cu_d = torch.full((65536,), 128, dtype=torch.int32)
        cu_d[0] = 0
        cu_d[1] = 1 + (i % 127)
        cu_d[2] = min(128, int(cu_d[1]) + 1 + (i // 127))
        x_d = torch.randn(1, 128, 4, requires_grad=True)
        outs_cpu.append(run(x_d, cu_d))
        cus_cpu.append(cu_d)
    assert len(cop._CPU_VARLEN_LIVE) == live_limit
    assert len(cop._CPU_LIVE_KEY_BY_ID) == live_limit
    for entry in cop._OP_CACHE_STORE.values():
        lease = entry[4]
        if lease is not None:
            for kind, ref in lease.entries:
                if kind == "cpu":
                    assert isinstance(ref, int)
    distinct_snaps = _collect_all_bytes_ids()
    assert len(distinct_snaps) <= live_limit, (
        f"Expected <= {live_limit} distinct bytes snapshots (outer + inner _OpCache), got {len(distinct_snaps)}"
    )
    outs_cpu.clear()
    cus_cpu.clear()
    gc.collect()
    assert len(cop._CPU_VARLEN_LIVE) == 0
    assert len(cop._CPU_LIVE_KEY_BY_ID) == 0
    assert len(cop._OP_CACHE_STORE) == 0
    assert len(_collect_all_bytes_ids()) <= 4


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_saved_tensors_hooks_detach_save_on_cpu_and_clone(monkeypatch, backend: str):
    """[Round 17 P2-3] Storage-preserving `saved_tensors_hooks` (`pack=detach`
    and `save_on_cpu()`) must preserve token leases across compiled LRU pressure
    with 0 backward rebuilds and synchronous post-backward cleanup; storage-
    replacing `pack=clone` must release immediately on pack (0 leaks) and
    complete backward safely."""
    import gc

    import fla.modules.token_shift.ops as ts_ops
    import fla.ops.utils.index as index_mod
    import fla.utils.custom_op as cop

    rebuilds = [0]
    orig_seg = index_mod._segmented_arange

    def counted_seg(*args, **kwargs):
        rebuilds[0] += 1
        return orig_seg(*args, **kwargs)

    def fake_ts_fwd(x, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, chunk_size=64, **_kw):
        if cu_seqlens is not None and chunk_indices is None:
            index_mod.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        return x * 2.0, None

    def fake_ts_bwd(dy, cu_seqlens=None, cu_seqlens_cpu=None, chunk_indices=None, chunk_size=64, **_kw):
        if cu_seqlens is not None and chunk_indices is None:
            index_mod.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)
        return dy * 2.0, None

    monkeypatch.setattr(index_mod, "_segmented_arange", counted_seg)
    monkeypatch.setattr(ts_ops, "token_shift_fwd", fake_ts_fwd)
    monkeypatch.setattr(ts_ops, "token_shift_bwd", fake_ts_bwd)

    torch._dynamo.reset()
    run = torch.compile(lambda x, c: ts_ops.token_shift(x, cu_seqlens=c), backend=backend, fullgraph=True)

    for cu_mode, cu_h in (
        ("cpu", torch.tensor([0, 64, 128], dtype=torch.long)),
        ("oversized", torch.cat([torch.tensor([0, 64], dtype=torch.long), torch.full((65535,), 128, dtype=torch.long)])),
    ):
        for hook_name, hook_ctx in (
            ("detach", lambda: torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), lambda t: t)),
            ("save_on_cpu", lambda: torch.autograd.graph.save_on_cpu()),
        ):
            cop._CPU_VARLEN_CACHE.clear()
            cop._CPU_VARLEN_LIVE.clear()
            cop._OP_CACHE_STORE.clear()
            cop._OP_CACHE_PAYLOAD_LRU.clear()
            rebuilds[0] = 0
            x_h = torch.randn(1, 128, 4, requires_grad=True)
            with hook_ctx():
                y_h = run(x_h, cu_h)
            assert rebuilds[0] == 1
            target_cpu_key = next(iter(cop._CPU_VARLEN_CACHE)) if cu_mode == "cpu" else None
            for k in range(7):
                with torch.no_grad():
                    run(torch.randn(1, 128, 4), torch.tensor([0, 1 + k, 128], dtype=torch.long))
            if cu_mode == "cpu":
                assert target_cpu_key not in cop._CPU_VARLEN_CACHE
                assert target_cpu_key in cop._CPU_VARLEN_LIVE
            before_bwd = rebuilds[0]
            y_h.sum().backward()
            assert rebuilds[0] == before_bwd, (backend, cu_mode, hook_name, "rebuilt metadata in backward")
            assert len(cop._CPU_VARLEN_LIVE) == 0
            assert len(cop._OP_CACHE_STORE) == 0
            assert len(cop._OP_CACHE_PAYLOAD_LRU) == 0

        # Storage-replacing `clone()` hook releases immediately on pack (0 leaks) and safely finishes bwd.
        x_c = torch.randn(1, 128, 4, requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(lambda t: t.clone(), lambda t: t):
            y_c = run(x_c, cu_h)
        y_c.sum().backward()
        assert x_c.grad is not None
        gc.collect()
        assert len(cop._CPU_VARLEN_LIVE) == 0
        assert len(cop._OP_CACHE_STORE) == 0
        assert len(cop._OP_CACHE_PAYLOAD_LRU) == 0


def test_unrelated_aot_function_inference_mode_after_import_fla():
    """[Round 18 P1] Importing `fla` (which installs `_install_effectful_op_compat`)
    must never break unrelated pure-PyTorch `aot_function` or `torch.compile`
    graphs under `torch.inference_mode()` on PyTorch 2.7 or 2.15+."""
    from torch._functorch.aot_autograd import aot_function

    import fla  # noqa: F401
    import fla.utils.custom_op as cop

    # Ensure effectful compat shim is installed (idempotent).
    cop._install_effectful_op_compat()

    x = torch.randn(4)
    with torch.inference_mode():
        out_aot = aot_function(lambda t: (t.sin(),), fw_compiler=lambda gm, _i: gm.forward)(x)
    assert torch.allclose(out_aot[0], x.sin())

    torch._dynamo.reset()
    fn = torch.compile(lambda t: t.sin() + t.cos(), backend="aot_eager", fullgraph=True)
    with torch.inference_mode():
        out_comp = fn(x)
    assert torch.allclose(out_comp, x.sin() + x.cos())


def test_varlen_meta_token_preserves_cuda_graph_eligibility(monkeypatch):
    """[Round 18 P2-3] `fla::varlen_meta_token` must stay device-local (0-element
    device tensor on CUDA, 1-byte host `_TokenBuf` on CPU), and explicit-schedule /
    `use_graph=True` public API paths (`token_shift` with explicit `chunk_indices`,
    GDN/KDA with `use_graph=True`) must omit `varlen_meta_token` altogether so
    Inductor keeps a single `{cuda:0}` device set and passes
    `check_lowering_disable_cudagraph`."""
    from torch._inductor.cudagraph_utils import check_lowering_disable_cudagraph
    from torch._inductor.graph import GraphLowering
    from torch._inductor.virtualized import V
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    import fla.modules.token_shift.ops as ts_ops
    import fla.ops.gated_delta_rule.chunk as gdn_chunk
    import fla.ops.kda.chunk as kda_chunk

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

    def _lower_and_check_cuda(fn, example_inputs, *, expect_no_token: bool = False):
        with FakeTensorMode(allow_non_fake_inputs=False) as fm:
            fake_inputs = [
                torch.empty(shape, dtype=dtype, device="cuda")
                for shape, dtype in example_inputs
            ]
            gm = make_fx(fn)(*fake_inputs)
            tok_nodes = [
                n for n in gm.graph.nodes
                if n.target is torch.ops.fla.varlen_meta_token.default
            ]
            if expect_no_token:
                assert not tok_nodes, f"Unexpected varlen_meta_token nodes: {tok_nodes}"
            else:
                assert len(tok_nodes) == 1, f"Expected 1 varlen_meta_token node, got {tok_nodes}"
            gl = GraphLowering(gm, example_inputs=fake_inputs)
            with V.set_fake_mode(fm), V.set_graph_handler(gl):
                gl.run(*fake_inputs)
            reason = check_lowering_disable_cudagraph(gl.device_node_mapping)
            assert list(gl.device_node_mapping.keys()) == [torch.device("cuda", 0)], gl.device_node_mapping
            assert reason is None, f"CUDA Graph disabled: {reason}"

    # 1) Dynamic `token_shift` emits a device-local 0-element CUDA token and stays CUDA-Graph eligible.
    _lower_and_check_cuda(
        lambda x, cu: ts_ops.token_shift(x, cu_seqlens=cu),
        [((1, 64, 8), torch.bfloat16), ((3,), torch.int32)],
        expect_no_token=False,
    )

    # 2) `token_shift` with explicit `chunk_indices` emits zero `varlen_meta_token` nodes.
    _lower_and_check_cuda(
        lambda x, cu, ci: ts_ops.token_shift(x, cu_seqlens=cu, chunk_indices=ci),
        [((1, 64, 8), torch.bfloat16), ((3,), torch.int32), ((1, 2), torch.int32)],
        expect_no_token=True,
    )

    # 3) `chunk_gated_delta_rule` and `chunk_kda` with `use_graph=True` emit zero tokens and stay `{cuda:0}`.
    _lower_and_check_cuda(
        lambda q, k, v, g, beta, cu: gdn_chunk.chunk_gated_delta_rule(
            q, k, v, g, beta, cu_seqlens=cu, use_graph=True,
        )[0],
        [
            ((1, 64, 2, 16), torch.bfloat16),
            ((1, 64, 2, 16), torch.bfloat16),
            ((1, 64, 2, 16), torch.bfloat16),
            ((1, 64, 2), torch.float32),
            ((1, 64, 2), torch.bfloat16),
            ((3,), torch.int32),
        ],
        expect_no_token=True,
    )
    _lower_and_check_cuda(
        lambda q, k, v, g, beta, cu: kda_chunk.chunk_kda(
            q, k, v, g, beta, cu_seqlens=cu, use_graph=True, max_num_seqs=2,
        )[0],
        [
            ((1, 64, 2, 16), torch.bfloat16),
            ((1, 64, 2, 16), torch.bfloat16),
            ((1, 64, 2, 16), torch.bfloat16),
            ((1, 64, 2, 16), torch.float32),
            ((1, 64, 2), torch.bfloat16),
            ((3,), torch.int32),
        ],
        expect_no_token=True,
    )


def test_stateful_normalize_fp64_z_init_and_empty_dense_fake_parity(monkeypatch):
    """[Round 19 P1 / P2-1] `fla::stateful_normalize_fwd` fake must:
    1. Promote varlen `z_state_out` dtype to `torch.promote_types(float32, z_init.dtype)`
       so FP64 `z_init` matches eager under Inductor (and passes `opcheck`) for both
       `chunk_linear_attn` and `fused_chunk_linear_attn`.
    2. Match dense `T=0` slice length `0` (not `1`) for both `reverse=False` and
       `reverse=True` under Inductor and `opcheck`.
    """
    import fla.ops.linear_attn.chunk as la_chunk
    import fla.ops.linear_attn.fused_chunk as la_fused
    import fla.ops.linear_attn.utils as la_utils

    def _ref_global_cumsum(x, reverse=False, cu_seqlens=None, output_dtype=None, **_kw):
        dtype = output_dtype if output_dtype is not None else x.dtype
        out = x.to(dtype).clone()
        if out.shape[1] == 0:
            return out
        if cu_seqlens is None:
            if reverse:
                return torch.flip(torch.cumsum(torch.flip(out, [1]), dim=1), [1])
            return torch.cumsum(out, dim=1)
        res = torch.empty_like(out)
        for i in range(len(cu_seqlens) - 1):
            s, e = int(cu_seqlens[i]), int(cu_seqlens[i + 1])
            seg = out[:, s:e]
            if reverse:
                seg = torch.flip(torch.cumsum(torch.flip(seg, [1]), dim=1), [1])
            else:
                seg = torch.cumsum(seg, dim=1)
            res[:, s:e] = seg
        return res

    def _fake_simple_gla(q, k, v, scale=None, initial_state=None, output_final_state=False, cu_seqlens=None, **_kw):
        ht = initial_state.clone() if (output_final_state and initial_state is not None) else None
        return torch.ones_like(v), ht

    monkeypatch.setattr(la_utils, "chunk_global_cumsum", _ref_global_cumsum)
    monkeypatch.setattr(la_chunk, "chunk_simple_gla", _fake_simple_gla)
    monkeypatch.setattr(la_fused, "fused_chunk_simple_gla", _fake_simple_gla)

    # 1) Varlen FP64 `z_init`: `opcheck` + Inductor exact numerical match on both public APIs.
    q = torch.ones(1, 128, 1, 16, dtype=torch.float16)
    k = torch.ones(1, 128, 1, 16, dtype=torch.float16)
    v = torch.ones(1, 128, 1, 16, dtype=torch.float16)
    kv = torch.zeros(2, 1, 16, 16, dtype=torch.float32)
    z = torch.ones(2, 1, 1, 16, dtype=torch.float64)
    cu = torch.tensor([0, 64, 128], dtype=torch.long)

    torch.library.opcheck(
        la_utils._stateful_normalize_fwd_op,
        (torch.ones_like(v), q, k, 1.0, z, False, cu, True, None),
        test_utils=("test_schema", "test_faketensor"),
    )
    for fn_op in (la_chunk.chunk_linear_attn, la_fused.fused_chunk_linear_attn):
        def _run_norm(q_, k_, v_, kv_, z_, cu_, _op=fn_op):
            _, (_, z_out) = _op(
                q_, k_, v_, initial_state=(kv_, z_), output_final_state=True, normalize=True, cu_seqlens=cu_,
            )
            return z_out * 2

        eager_z = _run_norm(q, k, v, kv, z, cu)
        torch._dynamo.reset()
        comp_z = torch.compile(_run_norm, backend="inductor", fullgraph=True)(q, k, v, kv, z, cu)
        assert eager_z.dtype == comp_z.dtype == torch.float64
        assert torch.equal(eager_z, comp_z)

    # 2) Dense `T=0` (`reverse=False` and `reverse=True`): `opcheck` + Inductor shape consistency.
    for rev in (False, True):
        o0 = torch.empty(1, 0, 1, 16, dtype=torch.float32)
        q0 = torch.empty(1, 0, 1, 16, dtype=torch.float32)
        k0 = torch.empty(1, 0, 1, 16, dtype=torch.float32)
        torch.library.opcheck(
            la_utils._stateful_normalize_fwd_op,
            (o0, q0, k0, 1.0, None, rev, None, True, None),
            test_utils=("test_schema", "test_faketensor"),
        )
        torch._dynamo.reset()

        def _run_t0(o_, q_, k_, _r=rev):
            _, zs, _, _ = la_utils._stateful_normalize_fwd_op(o_, q_, k_, 1.0, None, _r, None, True, None)
            return zs, zs.shape[1]

        e_zs, e_len = _run_t0(o0, q0, k0)
        c_zs, c_len = torch.compile(_run_t0, backend="inductor", fullgraph=True)(o0, q0, k0)
        assert e_zs.shape == c_zs.shape == (1, 0, 1, 16)
        assert e_len == c_len == 0


def test_gdn_kda_retain_graph_toggle_preserves_non_fla_donated_buffers(monkeypatch):
    """[Round 19 P2-2] FLA custom ops (GDN, KDA, dense & varlen) must preserve `main`-parity
    `retain_graph=False -> True -> False` transitions under `torch.compile(backend="inductor", dynamic=True)`
    while non-FLA PyTorch graphs continue to keep donated buffers enabled."""
    import fla.ops.gated_delta_rule.chunk as gdn_mod
    import fla.ops.kda.chunk as kda_mod

    def _fake_gdn_fwd(q, k, v, g, beta, scale, initial_state, output_final_state, **kw):
        B, T, H, _K = q.shape
        V = v.shape[-1]
        g_cumsum = torch.zeros_like(g, dtype=torch.float32)
        o = torch.zeros((B, T, H, V), dtype=v.dtype, device=v.device)
        A = torch.zeros((B, T, H, 64), dtype=k.dtype, device=q.device)
        return g_cumsum, o, A, None, None, g, None, None, None

    def _fake_gdn_bwd(q, k, v, g, beta, A, scale, initial_state, do, dht, **kw):
        return (
            torch.ones_like(q),
            torch.ones_like(k),
            torch.ones_like(v),
            torch.ones_like(beta),
            torch.ones_like(g),
            torch.ones_like(initial_state) if initial_state is not None else None,
            None,
            None,
        )

    def _fake_kda_fwd(q, k, v, g, beta, scale, initial_state, output_final_state, **kw):
        B, T, H, _K = q.shape
        V = v.shape[-1]
        g_cumsum = torch.zeros_like(g, dtype=torch.float32)
        o = torch.zeros((B, T, H, V), dtype=v.dtype, device=v.device)
        Aqk = torch.zeros((B, T, H, 64), dtype=q.dtype, device=q.device)
        Akk = torch.zeros((B, T, H, 64), dtype=q.dtype, device=q.device)
        return o, None, g_cumsum, Aqk, Akk, None, None, None, None, None, None, None

    def _fake_kda_bwd(q, k, v, g, beta, Aqk, Akk, scale, initial_state, do, dht, **kw):
        return (
            torch.ones_like(q),
            torch.ones_like(k),
            torch.ones_like(v),
            torch.ones_like(beta),
            torch.ones_like(g),
            torch.ones_like(initial_state) if initial_state is not None else None,
            None,
            None,
        )

    monkeypatch.setattr(gdn_mod, "chunk_gated_delta_rule_fwd", _fake_gdn_fwd)
    monkeypatch.setattr(gdn_mod, "chunk_gated_delta_rule_bwd", _fake_gdn_bwd)
    monkeypatch.setattr(kda_mod, "chunk_kda_fwd", _fake_kda_fwd)
    monkeypatch.setattr(kda_mod, "chunk_kda_bwd", _fake_kda_bwd)

    def _make_gdn_varlen_inputs():
        return (
            torch.randn(1, 128, 1, 16, dtype=torch.float16, requires_grad=True),
            torch.randn(1, 128, 1, 16, dtype=torch.float16, requires_grad=True),
            torch.randn(1, 128, 1, 16, dtype=torch.float16, requires_grad=True),
            -torch.rand(1, 128, 1, dtype=torch.float32, requires_grad=True),
            torch.sigmoid(torch.randn(1, 128, 1, dtype=torch.float16)).detach().requires_grad_(True),
            torch.tensor([0, 64, 128], dtype=torch.long),
        )

    def _make_kda_varlen_inputs():
        return (
            torch.randn(1, 128, 1, 16, dtype=torch.float16, requires_grad=True),
            torch.randn(1, 128, 1, 16, dtype=torch.float16, requires_grad=True),
            torch.randn(1, 128, 1, 16, dtype=torch.float16, requires_grad=True),
            -torch.rand(1, 128, 1, 16, dtype=torch.float32, requires_grad=True),
            torch.sigmoid(torch.randn(1, 128, 1, dtype=torch.float16)).detach().requires_grad_(True),
            torch.tensor([0, 64, 128], dtype=torch.long),
        )

    def _make_gdn_packed_noncontig_inputs():
        packed = torch.randn(1, 128, 3, 1, 16, dtype=torch.float16) * 0.1
        q, k, v = [t.detach().requires_grad_() for t in packed.unbind(2)]
        assert not q.is_contiguous() and not k.is_contiguous() and not v.is_contiguous()
        return (
            q,
            k,
            v,
            -torch.rand(1, 128, 1, dtype=torch.float32, requires_grad=True),
            torch.sigmoid(torch.randn(1, 128, 1, dtype=torch.float16)).detach().requires_grad_(True),
            torch.tensor([0, 64, 128], dtype=torch.long),
        )

    def _make_kda_packed_noncontig_inputs():
        packed = torch.randn(1, 128, 3, 1, 16, dtype=torch.float16) * 0.1
        q, k, v = [t.detach().requires_grad_() for t in packed.unbind(2)]
        assert not q.is_contiguous() and not k.is_contiguous() and not v.is_contiguous()
        return (
            q,
            k,
            v,
            -torch.rand(1, 128, 1, 16, dtype=torch.float32, requires_grad=True),
            torch.sigmoid(torch.randn(1, 128, 1, dtype=torch.float16)).detach().requires_grad_(True),
            torch.tensor([0, 64, 128], dtype=torch.long),
        )

    for fn, mk in (
        (lambda q, k, v, g, b, cu: gdn_mod.chunk_gated_delta_rule(q, k, v, g, b, cu_seqlens=cu)[0], _make_gdn_varlen_inputs),
        (lambda q, k, v, g, b: gdn_mod.chunk_gated_delta_rule(q, k, v, g, b)[0], lambda: _make_gdn_varlen_inputs()[:-1]),
        (lambda q, k, v, g, b, cu: gdn_mod.chunk_gated_delta_rule(q, k, v, g, b, cu_seqlens=cu)[0], _make_gdn_packed_noncontig_inputs),
        (lambda q, k, v, g, b: gdn_mod.chunk_gated_delta_rule(q, k, v, g, b)[0], lambda: _make_gdn_packed_noncontig_inputs()[:-1]),
        (lambda q, k, v, g, b, cu: kda_mod.chunk_kda(q, k, v, g, b, cu_seqlens=cu)[0], _make_kda_varlen_inputs),
        (lambda q, k, v, g, b: kda_mod.chunk_kda(q, k, v, g, b)[0], lambda: _make_kda_varlen_inputs()[:-1]),
        (lambda q, k, v, g, b, cu: kda_mod.chunk_kda(q, k, v, g, b, cu_seqlens=cu)[0], _make_kda_packed_noncontig_inputs),
        (lambda q, k, v, g, b: kda_mod.chunk_kda(q, k, v, g, b)[0], lambda: _make_kda_packed_noncontig_inputs()[:-1]),
    ):
        torch._dynamo.reset()
        compiled = torch.compile(fn, backend="inductor", dynamic=True)
        inp1 = mk()
        compiled(*inp1).sum().backward(retain_graph=False)
        inp2 = mk()
        out = compiled(*inp2)
        out.sum().backward(retain_graph=True)
        out.sum().backward()
        assert inp2[0].grad is not None

    # Non-FLA pure-PyTorch graphs (including `aten.clone` via `.contiguous()`) must still retain donated buffers.
    torch._dynamo.reset()

    def _pure_fn(x, w1, w2):
        c = x.contiguous()
        return torch.matmul(torch.matmul(c, w1).relu(), w2)

    compiled_pure = torch.compile(_pure_fn, backend="aot_eager")
    w1 = torch.randn(16, 16, requires_grad=True)
    w2 = torch.randn(16, 16, requires_grad=True)
    compiled_pure(torch.randn(16, 16).t().detach().requires_grad_(), w1, w2).sum().backward(retain_graph=False)
    out_pure = compiled_pure(torch.randn(16, 16).t().detach().requires_grad_(), w1, w2)
    with pytest.raises(RuntimeError, match="donated buffer"):
        out_pure.sum().backward(retain_graph=True)


def test_flce_default_compiled_backward_reuses_gradient_storage(monkeypatch):
    """[Round 20 P1 / Round 22 P2-1] Default `torch.compile(fused_linear_cross_entropy_loss)`
    backward must keep AOTAutograd/Inductor buffer donation enabled on precomputed `dx`/`dw`/`db`
    (zero large extra allocation), while retained backward (`retain_graph=True`) must not mutate
    saved gradients. Explicitly disables persistent FX/AOTAutograd caches in-process so each
    in-process compilation phase is deterministic regardless of environment cache settings."""
    import contextlib

    import torch._functorch.config as _ft_cfg
    from torch.profiler import ProfilerActivity, profile

    import fla.modules.fused_linear_cross_entropy.ops as flce_ops

    def _stub_flce_fwd_impl(x, target, weight, bias, *rest):
        loss = (x.float().mean() + weight.float().mean())
        if bias is not None:
            loss = loss + bias.float().mean()
        dx = torch.ones_like(x) * 0.25
        dw = torch.ones_like(weight) * 0.5
        db = torch.ones_like(bias) * 0.75 if bias is not None else flce_ops.empty_dummy(x)
        return loss, dx, dw, db

    with contextlib.ExitStack() as stack:
        stack.enter_context(torch._inductor.config.patch(force_disable_caches=True))
        compiler_cfg = getattr(torch.compiler, "config", None)
        if compiler_cfg is not None and hasattr(compiler_cfg, "force_disable_caches"):
            stack.enter_context(compiler_cfg.patch(force_disable_caches=True))

        for dtype in (torch.bfloat16, torch.float32):
            for with_bias in (False, True):
                torch._dynamo.reset()
                saved_ptrs: dict[str, int] = {}

                def _spy_impl(*args, _with_bias=with_bias, **kwargs):
                    loss, dx, dw, db = _stub_flce_fwd_impl(*args, **kwargs)
                    saved_ptrs["dx"] = dx.data_ptr()
                    saved_ptrs["dw"] = dw.data_ptr()
                    if _with_bias:
                        saved_ptrs["db"] = db.data_ptr()
                    return loss, dx, dw, db

                monkeypatch.setattr(flce_ops, "_fused_linear_cross_entropy_fwd_impl", _spy_impl)
                t = torch.arange(16, dtype=torch.long)
                compiled = torch.compile(flce_ops.fused_linear_cross_entropy_loss, backend="inductor")
                # Warmup compile
                x1 = torch.randn(16, 1024, dtype=dtype, requires_grad=True)
                w1 = torch.randn(8192, 1024, dtype=dtype, requires_grad=True)
                b1 = torch.randn(8192, dtype=dtype, requires_grad=True) if with_bias else None
                compiled(x1, t, w1, b1).backward()

                # Measure steady-state default backward storage reuse and allocations
                x2 = torch.randn(16, 1024, dtype=dtype, requires_grad=True)
                w2 = torch.randn(8192, 1024, dtype=dtype, requires_grad=True)
                b2 = torch.randn(8192, dtype=dtype, requires_grad=True) if with_bias else None
                saved_ptrs.clear()
                loss2 = compiled(x2, t, w2, b2)
                with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
                    loss2.backward()

                assert x2.grad.data_ptr() == saved_ptrs["dx"]
                assert w2.grad.data_ptr() == saved_ptrs["dw"]
                if with_bias:
                    assert b2.grad.data_ptr() == saved_ptrs["db"]
                large_allocs = [
                    (e.key, e.cpu_memory_usage)
                    for e in prof.key_averages()
                    if e.cpu_memory_usage >= 1024 * 1024
                ]
                assert not large_allocs, f"Unexpected large backward allocations: {large_allocs}"

        # Under PyTorch's default `donated_buffer=True`, switching `retain_graph=False -> True` on the
        # same compiled FLCE function follows PyTorch's native donated-buffer contract (`RuntimeError`).
        torch._dynamo.reset()
        monkeypatch.setattr(flce_ops, "_fused_linear_cross_entropy_fwd_impl", _stub_flce_fwd_impl)
        t_sw = torch.arange(8, dtype=torch.long)
        compiled_sw = torch.compile(flce_ops.fused_linear_cross_entropy_loss, backend="inductor")
        compiled_sw(
            torch.randn(8, 64, dtype=torch.float32, requires_grad=True),
            t_sw,
            torch.randn(128, 64, dtype=torch.float32, requires_grad=True),
            torch.randn(128, dtype=torch.float32, requires_grad=True),
        ).backward(retain_graph=False)
        with pytest.raises(RuntimeError, match="donated buffers"):
            compiled_sw(
                torch.randn(8, 64, dtype=torch.float32, requires_grad=True),
                t_sw,
                torch.randn(128, 64, dtype=torch.float32, requires_grad=True),
                torch.randn(128, dtype=torch.float32, requires_grad=True),
            ).backward(retain_graph=True)

        # First-call retained backward must scale functionally without mutating saved precomputed gradients.
        torch._dynamo.reset()
        monkeypatch.setattr(flce_ops, "_fused_linear_cross_entropy_fwd_impl", _stub_flce_fwd_impl)
        x_r = torch.randn(8, 64, dtype=torch.float32, requires_grad=True)
        w_r = torch.randn(128, 64, dtype=torch.float32, requires_grad=True)
        b_r = torch.randn(128, dtype=torch.float32, requires_grad=True)
        t_r = torch.arange(8, dtype=torch.long)
        compiled_r = torch.compile(flce_ops.fused_linear_cross_entropy_loss, backend="inductor")
        loss_r = compiled_r(x_r, t_r, w_r, b_r)
        (loss_r * 2.0).backward(retain_graph=True)
        g1 = (x_r.grad.clone(), w_r.grad.clone(), b_r.grad.clone())
        x_r.grad = w_r.grad = b_r.grad = None
        (loss_r * 3.0).backward()
        g2 = (x_r.grad.clone(), w_r.grad.clone(), b_r.grad.clone())
        for a, b_ in zip(g1, g2):
            assert torch.allclose(a * 1.5, b_, rtol=1e-5, atol=1e-5)

        # With `torch._functorch.config.donated_buffer = False` set before first compilation, the same
        # compiled FLCE function supports full `retain_graph=False -> True (2x -> 3x) -> False` switching
        # with exact non-mutating gradients.
        with _ft_cfg.patch(donated_buffer=False):
            torch._dynamo.reset()
            compiled_opt = torch.compile(flce_ops.fused_linear_cross_entropy_loss, backend="inductor")
            compiled_opt(
                torch.randn(8, 64, dtype=torch.float32, requires_grad=True),
                t_r,
                torch.randn(128, 64, dtype=torch.float32, requires_grad=True),
                torch.randn(128, dtype=torch.float32, requires_grad=True),
            ).backward(retain_graph=False)
            x_o = torch.randn(8, 64, dtype=torch.float32, requires_grad=True)
            w_o = torch.randn(128, 64, dtype=torch.float32, requires_grad=True)
            b_o = torch.randn(128, dtype=torch.float32, requires_grad=True)
            loss_o = compiled_opt(x_o, t_r, w_o, b_o)
            (loss_o * 2.0).backward(retain_graph=True)
            go1 = (x_o.grad.clone(), w_o.grad.clone(), b_o.grad.clone())
            x_o.grad = w_o.grad = b_o.grad = None
            (loss_o * 3.0).backward()
            go2 = (x_o.grad.clone(), w_o.grad.clone(), b_o.grad.clone())
            for a, b_ in zip(go1, go2):
                assert torch.allclose(a * 1.5, b_, rtol=1e-5, atol=1e-5)
            compiled_opt(
                torch.randn(8, 64, dtype=torch.float32, requires_grad=True),
                t_r,
                torch.randn(128, 64, dtype=torch.float32, requires_grad=True),
                torch.randn(128, dtype=torch.float32, requires_grad=True),
            ).backward(retain_graph=False)


def test_flce_cache_reuse_and_donated_buffer_isolation(tmp_path):
    """[Round 21 P2-1 / Round 22 P3] Persistent Inductor cache preserves FLCE gradient-storage reuse
    across default `donated_buffer=True` processes (`autograd_cache_hit >= 1`), and preserves exact
    `False -> True -> False` switching across `donated_buffer=False` processes on the exact same
    dtype/shape/stride/bias graph signature (`autograd_cache_hit >= 1`) in both execution orders."""
    import os
    import subprocess
    import sys

    def _run_flce_proc(donated_buffer: bool, cache_dir: str, *, expect_cache_hit: bool = False) -> None:
        env = os.environ.copy()
        env["TORCHINDUCTOR_CACHE_DIR"] = cache_dir
        env["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"
        env["TORCHINDUCTOR_AUTOGRAD_CACHE"] = "1"
        script = (
            "import torch, torch._functorch.config as _ft_cfg\n"
            "try:\n"
            "    import triton\n"
            "    import triton.compiler.compiler as _tc\n"
            "    if not hasattr(_tc, 'triton_key'):\n"
            "        _tc.triton_key = lambda: triton.__version__\n"
            "except Exception:\n"
            "    pass\n"
            "from torch._dynamo.utils import counters\n"
            f"_ft_cfg.donated_buffer = {donated_buffer!r}\n"
            "from fla.modules.fused_linear_cross_entropy import ops as flce_ops\n"
            "saved = {}\n"
            "def spy(x, target, weight, bias, *rest):\n"
            "    loss = x.float().mean() + weight.float().mean() + bias.float().mean()\n"
            "    dx = torch.ones_like(x) * 0.25\n"
            "    dw = torch.ones_like(weight) * 0.5\n"
            "    db = torch.ones_like(bias) * 0.75\n"
            "    saved['dx'], saved['dw'], saved['db'] = dx.data_ptr(), dw.data_ptr(), db.data_ptr()\n"
            "    return loss, dx, dw, db\n"
            "flce_ops._fused_linear_cross_entropy_fwd_impl = spy\n"
            "c = torch.compile(flce_ops.fused_linear_cross_entropy_loss, backend='inductor')\n"
            "t = torch.arange(8, dtype=torch.long)\n"
            "def mk():\n"
            "    return (\n"
            "        torch.randn(8, 64, dtype=torch.float32, requires_grad=True),\n"
            "        t,\n"
            "        torch.randn(128, 64, dtype=torch.float32, requires_grad=True),\n"
            "        torch.randn(128, dtype=torch.float32, requires_grad=True),\n"
            "    )\n"
            "x1, t1, w1, b1 = mk()\n"
            "c(x1, t1, w1, b1).backward(retain_graph=False)\n"
            f"if {expect_cache_hit!r}:\n"
            "    assert counters['aot_autograd']['autograd_cache_hit'] >= 1, dict(counters['aot_autograd'])\n"
            "if _ft_cfg.donated_buffer:\n"
            "    assert x1.grad.data_ptr() == saved['dx']\n"
            "    assert w1.grad.data_ptr() == saved['dw']\n"
            "    assert b1.grad.data_ptr() == saved['db']\n"
            "else:\n"
            "    x2, t2, w2, b2 = mk()\n"
            "    loss = c(x2, t2, w2, b2)\n"
            "    (loss * 2.0).backward(retain_graph=True)\n"
            "    g1 = (x2.grad.clone(), w2.grad.clone(), b2.grad.clone())\n"
            "    x2.grad = w2.grad = b2.grad = None\n"
            "    (loss * 3.0).backward()\n"
            "    for a, b_ in zip(g1, (x2.grad, w2.grad, b2.grad)):\n"
            "        assert torch.allclose(a * 1.5, b_, rtol=1e-5, atol=1e-5)\n"
            "    c(*mk()).backward(retain_graph=False)\n"
            "print('FLCE_CACHE_PROC_OK')\n"
        )
        res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env)
        assert res.returncode == 0 and "FLCE_CACHE_PROC_OK" in res.stdout, res.stdout + res.stderr

    # 1) Order A: default donated_buffer=True (write + warm cache hit), then opt-out donated_buffer=False (write + warm cache hit).
    dir_t1 = str(tmp_path / "default_t1")
    dir_f1 = str(tmp_path / "optout_f1")
    _run_flce_proc(True, dir_t1)
    _run_flce_proc(True, dir_t1, expect_cache_hit=True)
    _run_flce_proc(False, dir_f1)
    _run_flce_proc(False, dir_f1, expect_cache_hit=True)

    # 2) Order B (reverse): opt-out donated_buffer=False (write + warm cache hit), then default donated_buffer=True (write + warm cache hit).
    dir_f2 = str(tmp_path / "optout_f2")
    dir_t2 = str(tmp_path / "default_t2")
    _run_flce_proc(False, dir_f2)
    _run_flce_proc(False, dir_f2, expect_cache_hit=True)
    _run_flce_proc(True, dir_t2)
    _run_flce_proc(True, dir_t2, expect_cache_hit=True)


def test_compile_compat_shim_cold_start_order_independent():
    """[Round 20/21 P2-2] `_install_varlen_token_compile_compat()` must install deterministically at
    module import time on both PyTorch 2.7 and 2.15+, regardless of whether `torch._dynamo` was
    pre-imported and regardless of whether the first compiled op creates any `empty_dummy` or
    `varlen_meta_token`."""
    import os
    import subprocess
    import sys

    env = os.environ.copy()
    env.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "0")

    # 1) Cold & dynamo-preloaded HGRN with `initial_state != None, output_final_state=True`:
    #    zero `empty_dummy`, zero `varlen_meta_token` — must install at import time before compile.
    for preload_dynamo in (False, True):
        preload_line = "import torch._dynamo\n" if preload_dynamo else ""
        cold_hgrn_script = (
            preload_line
            + "import torch\n"
            + "from fla.ops.hgrn import fused_recurrent as hgrn\n"
            + "from fla.utils import custom_op as cop\n"
            + "assert cop._VARLEN_TOKEN_DONATED_COMPAT_INSTALLED is True, (\n"
            + f"    'shim not installed at import time (preload={preload_dynamo!r})'\n"
            + ")\n"
            + "hgrn.fused_recurrent_hgrn_fwd = lambda x, g, initial_state, output_final_state, cu_seqlens=None: (\n"
            + "    (x * g.exp()).clone(), (initial_state + x[:, -1]).clone()\n"
            + ")\n"
            + "hgrn.fused_recurrent_hgrn_bwd = lambda g, o, do, dht, initial_state, cu_seqlens=None: (\n"
            + "    do.clone(), (do * o).clone(), dht.clone()\n"
            + ")\n"
            + "def loss_fn(x, g, h0):\n"
            + "    out, ht = hgrn.fused_recurrent_hgrn(x, g, initial_state=h0, output_final_state=True)\n"
            + "    return out.sum() + ht.sum()\n"
            + "compiled = torch.compile(loss_fn, backend='inductor', fullgraph=True)\n"
            + "def mk(seed):\n"
            + "    torch.manual_seed(seed)\n"
            + "    return (\n"
            + "        torch.randn(2, 8, 32, dtype=torch.float32, requires_grad=True),\n"
            + "        (-torch.rand(2, 8, 32, dtype=torch.float32)).requires_grad_(),\n"
            + "        torch.randn(2, 32, dtype=torch.float32, requires_grad=True),\n"
            + "    )\n"
            + "compiled(*mk(1)).backward(retain_graph=False)\n"
            + "x, g, h0 = mk(2)\n"
            + "out = compiled(x, g, h0)\n"
            + "(out * 2.0).backward(retain_graph=True)\n"
            + "g1 = (x.grad.clone(), g.grad.clone(), h0.grad.clone())\n"
            + "x.grad = g.grad = h0.grad = None\n"
            + "(out * 3.0).backward()\n"
            + "g2 = (x.grad.clone(), g.grad.clone(), h0.grad.clone())\n"
            + "for a, b in zip(g1, g2):\n"
            + "    assert torch.allclose(a * 1.5, b, rtol=1e-5, atol=1e-5)\n"
            + "compiled(*mk(3)).backward(retain_graph=False)\n"
            + "print('COLD_HGRN_OK')\n"
        )
        res_hgrn = subprocess.run([sys.executable, "-c", cold_hgrn_script], capture_output=True, text=True, env=env)
        assert res_hgrn.returncode == 0 and "COLD_HGRN_OK" in res_hgrn.stdout, res_hgrn.stdout + res_hgrn.stderr

    cold_gdn_script = (
        "import torch\n"
        "from fla.ops.gated_delta_rule import chunk as gdn\n"
        "gdn.chunk_gated_delta_rule_fwd = lambda q, k, v, g, beta, scale, initial_state, output_final_state, **kw: (\n"
        "    g.float().clone(), (q.float() * v.float()).to(v.dtype),\n"
        "    torch.zeros((q.shape[0], q.shape[1], q.shape[2], 64), dtype=q.dtype),\n"
        "    torch.zeros((q.shape[0], q.shape[2], q.shape[3], v.shape[3]), dtype=torch.float32),\n"
        "    None, g, None, None, None,\n"
        ")\n"
        "gdn.chunk_gated_delta_rule_bwd = lambda q, k, v, g, beta, A, scale, initial_state, do, dht, **kw: (\n"
        "    do.to(q.dtype).clone(), do.to(k.dtype).clone(), do.to(v.dtype).clone(),\n"
        "    torch.ones_like(beta), torch.ones_like(g), torch.zeros_like(initial_state), None, None,\n"
        ")\n"
        "def fn(q, k, v, g, beta, h0):\n"
        "    o, ht = gdn.chunk_gated_delta_rule(q, k, v, g, beta, initial_state=h0, output_final_state=True)\n"
        "    return o.sum() + ht.sum()\n"
        "compiled = torch.compile(fn, backend='inductor', fullgraph=True)\n"
        "def mk():\n"
        "    packed = torch.randn(1, 64, 3, 1, 16, dtype=torch.float16) * 0.1\n"
        "    q, k, v = [t.detach().requires_grad_() for t in packed.unbind(2)]\n"
        "    g = (-torch.rand(1, 64, 1, dtype=torch.float32) * 0.5).requires_grad_()\n"
        "    beta = (torch.rand(1, 64, 1, dtype=torch.float16) * 0.5).requires_grad_()\n"
        "    h0 = torch.randn(1, 1, 16, 16, dtype=torch.float32, requires_grad=True)\n"
        "    return q, k, v, g, beta, h0\n"
        "compiled(*mk()).backward(retain_graph=False)\n"
        "out = compiled(*mk())\n"
        "out.backward(retain_graph=True)\n"
        "out.backward()\n"
        "print('COLD_GDN_OK')\n"
    )
    res_gdn = subprocess.run([sys.executable, "-c", cold_gdn_script], capture_output=True, text=True, env=env)
    assert res_gdn.returncode == 0 and "COLD_GDN_OK" in res_gdn.stdout, res_gdn.stdout + res_gdn.stderr

    cold_flce_script = (
        "import torch\n"
        "from fla.modules.fused_linear_cross_entropy import ops as flce_ops\n"
        "for with_bias in (True, False):\n"
        "    torch._dynamo.reset()\n"
        "    saved = {}\n"
        "    def spy(x, target, weight, bias, *rest, _wb=with_bias):\n"
        "        loss = x.float().mean() + weight.float().mean()\n"
        "        dx = torch.ones_like(x)\n"
        "        dw = torch.ones_like(weight)\n"
        "        db = torch.ones_like(bias) if bias is not None else flce_ops.empty_dummy(x)\n"
        "        saved['dx'], saved['dw'] = dx.data_ptr(), dw.data_ptr()\n"
        "        if _wb:\n"
        "            saved['db'] = db.data_ptr()\n"
        "        return loss, dx, dw, db\n"
        "    flce_ops._fused_linear_cross_entropy_fwd_impl = spy\n"
        "    c = torch.compile(flce_ops.fused_linear_cross_entropy_loss, backend='inductor')\n"
        "    t = torch.arange(8, dtype=torch.long)\n"
        "    x = torch.randn(8, 64, dtype=torch.bfloat16, requires_grad=True)\n"
        "    w = torch.randn(128, 64, dtype=torch.bfloat16, requires_grad=True)\n"
        "    b = torch.randn(128, dtype=torch.bfloat16, requires_grad=True) if with_bias else None\n"
        "    c(x, t, w, b).backward()\n"
        "    assert x.grad.data_ptr() == saved['dx'] and w.grad.data_ptr() == saved['dw']\n"
        "    if with_bias:\n"
        "        assert b.grad.data_ptr() == saved['db']\n"
        "print('COLD_FLCE_OK')\n"
    )
    res_flce = subprocess.run([sys.executable, "-c", cold_flce_script], capture_output=True, text=True, env=env)
    assert res_flce.returncode == 0 and "COLD_FLCE_OK" in res_flce.stdout, res_flce.stdout + res_flce.stderr


def test_stateful_normalize_varlen_z_init_zero_host_sync(monkeypatch):
    """[Round 20 P2 Risk] `normalize_with_z_state` varlen + `z_init` forward and backward must pass
    explicit `output_size` to `repeat_interleave` so neither path performs implicit `aten::item` /
    `aten::_local_scalar_dense` host synchronization."""
    from torch.profiler import ProfilerActivity, profile

    import fla.ops.linear_attn.utils as la_utils

    def _ref_global_cumsum(x, reverse=False, cu_seqlens=None, output_dtype=None):
        dt = output_dtype if output_dtype is not None else x.dtype
        out = torch.zeros_like(x, dtype=dt)
        if cu_seqlens is None:
            return x.to(dt).flip(1).cumsum(1).flip(1) if reverse else x.to(dt).cumsum(1)
        for i in range(cu_seqlens.shape[0] - 1):
            bos, eos = int(cu_seqlens[i].item()), int(cu_seqlens[i + 1].item())
            if eos > bos:
                seg = x[:, bos:eos].to(dt)
                out[:, bos:eos] = seg.flip(1).cumsum(1).flip(1) if reverse else seg.cumsum(1)
        return out

    # Use a pure-tensor reference cumsum without `.item()` so profiler counts only `normalize_with_z_state` syncs.
    def _nosync_global_cumsum(x, reverse=False, cu_seqlens=None, output_dtype=None):
        dt = output_dtype if output_dtype is not None else x.dtype
        return x.to(dt).flip(1).cumsum(1).flip(1) if reverse else x.to(dt).cumsum(1)

    for cu_list in ([0, 2, 2, 4], [0, 0, 0]):
        cu = torch.tensor(cu_list, dtype=torch.long)
        T = cu_list[-1]
        N = len(cu_list) - 1
        o = torch.randn(1, T, 2, 8, dtype=torch.float32, requires_grad=True)
        q = torch.randn(1, T, 2, 8, dtype=torch.float32, requires_grad=True)
        k = torch.randn(1, T, 2, 8, dtype=torch.float32, requires_grad=True)
        z = torch.randn(N, 1, 2, 8, dtype=torch.float32, requires_grad=True)

        # 1) Numerical parity with eager `StatefulNormalizeFunction` using real per-segment cumsum.
        monkeypatch.setattr(la_utils, "chunk_global_cumsum", _ref_global_cumsum)
        torch._dynamo.reset()
        compiled_ref = torch.compile(la_utils.normalize_with_z_state, backend="inductor", fullgraph=True)
        out_c, z_c = compiled_ref(o, q, k, 0.5, z, False, cu)
        (out_c.sum() + z_c.sum()).backward()
        grads_c = tuple(t.grad.clone() for t in (o, q, k, z))
        for t in (o, q, k, z):
            t.grad = None
        out_e, z_e = la_utils.StatefulNormalizeFunction.apply(o, q, k, 0.5, z, False, cu)
        (out_e.sum() + z_e.sum()).backward()
        assert torch.allclose(out_c, out_e, rtol=1e-5, atol=1e-5)
        assert torch.allclose(z_c, z_e, rtol=1e-5, atol=1e-5)
        for gc_, ge_ in zip(grads_c, (o.grad, q.grad, k.grad, z.grad)):
            assert torch.allclose(gc_, ge_, rtol=1e-5, atol=1e-5)

        # 2) Zero `aten::item` / `aten::_local_scalar_dense` in steady-state forward + backward.
        monkeypatch.setattr(la_utils, "chunk_global_cumsum", _nosync_global_cumsum)
        torch._dynamo.reset()
        compiled_ns = torch.compile(la_utils.normalize_with_z_state, backend="inductor", fullgraph=True)
        out_w, z_w = compiled_ns(o, q, k, 0.5, z, False, cu)
        (out_w.sum() + z_w.sum()).backward()
        for t in (o, q, k, z):
            t.grad = None
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            out_p, z_p = compiled_ns(o, q, k, 0.5, z, False, cu)
            (out_p.sum() + z_p.sum()).backward()
        sync_ops = {
            e.key: e.count
            for e in prof.key_averages()
            if e.key in ("aten::item", "aten::_local_scalar_dense")
        }
        assert not sync_ops, f"Unexpected host syncs for cu={cu_list}: {sync_ops}"


def test_gdp_derived_cu_seqlens_deduplicates_cpu_snapshots():
    """[Round 20 P3] `_prepare_dp_chunk_indices` must derive chunk counts from `prepare_lens(src)`
    on the verified `cu_seqlens` instead of caching duplicate internal CPU `bytes` snapshots for
    `cu_seqlens * num_householder`."""
    from fla.ops.gated_delta_product.chunk import _prepare_dp_chunk_indices
    from fla.ops.utils.index import prepare_chunk_indices
    from fla.utils import custom_op as cop

    cu_small = torch.tensor([0, 30, 30, 95, 200], dtype=torch.int32)
    assert torch.equal(
        _prepare_dp_chunk_indices(cu_small, num_householder=3, chunk_size=64),
        prepare_chunk_indices(cu_small * 3, chunk_size=64),
    )

    cop._CPU_VARLEN_CACHE.clear()
    cop._CPU_VARLEN_LIVE.clear()
    cu_big = torch.arange(65536, dtype=torch.int32)
    with cop.custom_op_ctx(cu_big, cu_seqlens=cu_big, save_for_bwd=False):
        _prepare_dp_chunk_indices(cu_big, num_householder=2, chunk_size=64)
        prepare_chunk_indices(cu_big, chunk_size=64)

    byte_objs: dict[int, int] = {}
    seen: set[int] = set()

    def _walk(obj):
        oid = id(obj)
        if oid in seen:
            return
        seen.add(oid)
        if isinstance(obj, bytes):
            byte_objs[oid] = len(obj)
        elif isinstance(obj, dict):
            for k, v in list(obj.items()):
                _walk(k)
                _walk(v)
        elif isinstance(obj, (list, tuple, set)):
            for x in obj:
                _walk(x)
        elif hasattr(obj, "__dict__"):
            _walk(obj.__dict__)

    _walk(cop._CPU_VARLEN_CACHE)
    _walk(cop._CPU_VARLEN_LIVE)
    big_snaps = {k: v for k, v in byte_objs.items() if v >= 65536}
    assert len(big_snaps) == 1 and list(big_snaps.values()) == [65536 * 4], f"Unexpected GDP snapshots: {big_snaps}"


def test_segmented_arange_rejects_cuda_graph_capture(monkeypatch):
    """[Round 19 P2 Risk] `_segmented_arange` (called by implicit varlen `prepare_chunk_indices`)
    must fail fast with an actionable `RuntimeError` if invoked on CUDA during active CUDA Graph
    capture rather than triggering an opaque host-synchronization error."""
    import fla.ops.utils.index as index_mod

    class _FakeCudaCounts:
        device = torch.device("cuda", 0)

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="CUDA Graph capture"):
        index_mod._segmented_arange(_FakeCudaCounts())
