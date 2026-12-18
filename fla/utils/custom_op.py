# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Helpers for registering `torch.library.custom_op` wrappers under the `fla` namespace."""

from __future__ import annotations

import contextlib
import functools
import gc
import importlib
import inspect
import operator
import sys
import threading
import weakref
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from typing import Any

import torch
from torch.multiprocessing.reductions import StorageWeakRef as _StorageWeakRef

from fla.utils.decorators import (
    _CPU_SNAPSHOT_MAX_NUMEL,
    _cpu_int_tensor_snapshot,
    _enter_op_cache,
    _is_fake_tensor,
    _note_verified_cu_contig,
    _OpCache,
    _prune_expired_op_cache,
)
from fla.utils.env import FLA_DISABLE_TENSOR_CACHE, FLA_TENSOR_CACHE_SIZE
from fla.utils.hardware import custom_device_ctx

# Fallback registry for non-c10d mock ProcessGroup objects used in unit tests.
_MOCK_PG_REGISTRY: weakref.WeakValueDictionary[str, Any] = weakref.WeakValueDictionary()

# Non-reentrant lock paired with strictly non-blocking GC/weakref callbacks
# (`acquire(blocking=False)` or lock-free pending lists), making cyclic-GC
# deadlocks and same-thread reentrant dict corruption impossible.
_VARLEN_CACHE_LOCK = threading.Lock()
_PENDING_OP_REAP: list[tuple[int, weakref.ReferenceType[Any]]] = []
_PENDING_CPU_TIDS: list[tuple[int, weakref.ReferenceType[torch.Tensor]]] = []
_PENDING_BWD_TIDS: list[tuple[int, weakref.ReferenceType[torch.Tensor]]] = []

# Long-lived storage watches: storages whose Python tensor weakrefs are all gone
# while their C++ `StorageImpl` is still alive (e.g. held by a persistent base
# tensor passed via temporary `.view(-1)` or by a C++ AOTAutograd `SavedVariable`).
# Probed with a strict O(1) alive-probe budget per cache call and swept completely on GC stop.
_WATCH_PROBE_BUDGET = 2
_WATCH_MAX_EXPIRED_REAPS = 64
_WATCH_OP_TOKENS: OrderedDict[int, None] = OrderedDict()
_WATCH_CPU_OWNERS: OrderedDict[int, None] = OrderedDict()
_WATCH_BWD_OWNERS: OrderedDict[int, None] = OrderedDict()

# Per-tensor last-known storage tracking (`id(cu) -> (tensor_wref, cdata)`) so
# `Tensor.set_()` storage swaps immediately retire/watch the previous storage in
# O(1) without leaking expired owners or creating duplicate weakrefs.
_CPU_TENSOR_LAST_CDATA: dict[int, tuple[weakref.ReferenceType[torch.Tensor], int]] = {}
_BWD_TENSOR_LAST_CDATA: dict[int, tuple[weakref.ReferenceType[torch.Tensor], int]] = {}


class _TokenBuf(bytearray):
    """1-byte writable host buffer backing CPU `fla::varlen_meta_token` tensors.

    Passed to `torch.frombuffer(buf, dtype=torch.int8)` when `cu_seqlens` is on
    CPU so the token's C++ `StorageImpl` `DataPtr` deleter owns the sole strong
    reference to `buf`. When the final C++ reference to that `StorageImpl` drops
    (on non-retained `PyNode::release_variables()`, graph drop, or
    `saved_tensors_hooks` `pack=clone`), C++ destroys `StorageImpl` and decrefs
    `buf`, firing `buf`'s weakref callback synchronously even with cyclic GC
    disabled — while storage-preserving aliases (`detach()`, or `save_on_cpu()`
    when both token and `cu_seqlens` remain on CPU without reallocation) keep
    `buf` alive for the full backward lifetime.
    """

    __slots__ = ('__weakref__',)


class _VarlenTokenLease:
    """Lease scoped to the lifetime of a saved `fla::varlen_meta_token`.

    Because `meta_token` is saved in `ctx.save_for_backward` (and consumed by
    backward custom ops), PyTorch C++ autograd keeps its backing `StorageImpl`
    alive across `retain_graph=True`, checkpoint rematerialization,
    forward/backward CSE, Compiled Autograd, and storage-preserving
    `saved_tensors_hooks` (such as `detach()`, or `save_on_cpu()` when both
    token and `cu_seqlens` remain on CPU without reallocation), and frees it on
    non-retained backward completion (`PyNode::release_variables()`) or graph
    drop. Holds only lightweight lease tokens and entry handles (no tensor
    references and no copied CPU `bytes` snapshots) so it cannot form reference
    cycles or pin evicted CPU snapshots after `_CPU_VARLEN_LIVE` eviction.
    """

    __slots__ = ('token', 'entries')

    def __init__(self) -> None:
        self.token: object = object()
        self.entries: set[tuple[str, Any]] = set()


# SSA-scoped metadata cache store keyed by `meta_token.untyped_storage()._cdata`:
# - CPU tokens (`swr is None`) are backed by `_TokenBuf` via `torch.frombuffer`
#   and guarded by a weakref on `_TokenBuf` (owned by C++ `StorageImpl`'s
#   `DataPtr` deleter), so retirement is synchronous even with cyclic GC disabled.
# - Non-CPU tokens (CUDA/XPU/NPU/MLU/meta) are 0-element tensors on
#   `cu_seqlens.device` (0 device bytes, keeping a single device set in Inductor
#   for CUDA Graph eligibility) guarded by a tensor weakref plus `StorageWeakRef`
#   (`swr`) and watched in `_WATCH_OP_TOKENS` if the Python wrapper dies while
#   `StorageImpl` remains alive (e.g. `pack=detach` / C++ `SavedVariable`).
# Each entry also stores `_cu_identity_key(cu_seqlens)` so `custom_op_ctx` can
# verify identity and stream even under `torch.inference_mode()`.
_OP_CACHE_STORE: dict[
    int,
    tuple[
        weakref.ReferenceType[Any],
        _StorageWeakRef | None,
        dict[Any, Any],
        tuple[Any, ...] | None,
        _VarlenTokenLease | None,
    ],
] = {}
# Global LRU of non-empty token-scoped `op_cache` payloads (device-only / oversized
# `cu_seqlens`), strictly capped at `_varlen_live_limit(FLA_TENSOR_CACHE_SIZE)`
# across both forward and retained-backward rebuilds so many simultaneously
# in-flight training graphs cannot exceed the global memory bound. Evicting an
# entry clears its cached metadata tensors in place while preserving the token's
# tiny lease record; evicted graphs safely rebuild in backward.
_OP_CACHE_PAYLOAD_LRU: OrderedDict[int, dict[Any, Any]] = OrderedDict()

# Stream-local, content-verified caches for CPU `cu_seqlens` and accelerator
# `cu_seqlens` paired with `cu_seqlens_cpu`:
# - `_CPU_VARLEN_CACHE`: recent bounded LRU (`<= FLA_TENSOR_CACHE_SIZE`), holds no
#   references to input tensors so short-lived contiguous temps still share across
#   stacked inference layers and separately compiled blocks on the same stream.
# - `_CPU_VARLEN_LIVE` + `_CPU_LIVE_OWNERS`: C++ `StorageWeakRef`-backed live
#   tracking keyed by `storage._cdata` (immune to temporary view destruction,
#   `Tensor.set_()`, and Python `UntypedStorage` wrapper collection under
#   `torch.compile` + GC). Immediately retires superseded keys when a tensor is
#   mutated in place or swapped via `set_()`.
_CPU_VARLEN_CACHE: OrderedDict[tuple[Any, ...], dict[Any, Any]] = OrderedDict()
# In-flight training live cache: maps
# `key -> [cache, owners, lease_tokens, unscoped, canonical_key, entry_id]`,
# globally bounded to `_varlen_live_limit(FLA_TENSOR_CACHE_SIZE)` across all storages.
# Entries leased by autograd graphs retire immediately when the last owning
# autograd graph finishes its non-retained backward or is garbage-collected,
# leaving only the `FLA_TENSOR_CACHE_SIZE` recent LRU in `_CPU_VARLEN_CACHE`.
_CPU_VARLEN_LIVE: OrderedDict[tuple[Any, ...], list[Any]] = OrderedDict()
# Reverse index `entry_id -> canonical_key` so `_VarlenTokenLease.entries` stores
# only a lightweight `int` (`entry_id`) instead of the full key tuple containing
# the copied `bytes` snapshot. Evicting from `_CPU_VARLEN_LIVE` pops `entry_id`
# here immediately so evicted `bytes` snapshots are never pinned by old leases.
_CPU_LIVE_KEY_BY_ID: dict[int, tuple[Any, ...]] = {}
_CPU_LIVE_NEXT_ID: int = 0
_CPU_LIVE_OWNERS: dict[
    int,
    tuple[
        _StorageWeakRef,
        OrderedDict[tuple[Any, ...], tuple[tuple[Any, ...], dict[Any, Any]]],
        dict[int, weakref.ReferenceType[torch.Tensor]],
    ],
] = {}

# Stream-local backward-only cache for device-only `cu_seqlens` (without
# `cu_seqlens_cpu`) and oversized CPU `cu_seqlens` (> `_CPU_SNAPSHOT_MAX_NUMEL`),
# populated by forward and read by backward (and checkpoint recomputation) so
# backward hits its paired forward's cache without saving `meta_token` in
# `ctx.save_for_backward` (preventing AOTAutograd donated buffers on
# implicit-index varlen ops). Multiple training forwards sharing the same
# verified `(storage, view, version, stream)` key merge their schedule entries
# into a detached `_OpCache` rather than overwriting earlier schedules. Active
# entries track the set of live autograd-graph lease tokens and retire into
# `_BWD_RECENT_CACHE` (bounded to `FLA_TENSOR_CACHE_SIZE`) as soon as every
# owning autograd graph finishes its non-retained backward or is destroyed.
_BWD_CU_CACHE: OrderedDict[
    tuple[Any, ...],
    tuple[int, tuple[Any, ...], _StorageWeakRef, _OpCache, set[object], bool],
] = OrderedDict()
_BWD_RECENT_CACHE: OrderedDict[
    tuple[Any, ...],
    tuple[_StorageWeakRef, _OpCache],
] = OrderedDict()
_BWD_LIVE_OWNERS: dict[
    int,
    tuple[
        _StorageWeakRef,
        dict[tuple[Any, ...], tuple[Any, ...]],
        dict[int, weakref.ReferenceType[torch.Tensor]],
    ],
] = {}


def _tensor_cache_max_size() -> int:
    utils_module = sys.modules.get('fla.utils')
    if getattr(utils_module, 'FLA_DISABLE_TENSOR_CACHE', FLA_DISABLE_TENSOR_CACHE):
        return 0
    return max(0, int(getattr(utils_module, 'FLA_TENSOR_CACHE_SIZE', FLA_TENSOR_CACHE_SIZE)))


def _varlen_live_limit(max_size: int) -> int:
    return max(1024, max_size * 256)


def _current_stream_key(device: torch.device) -> Any:
    """Return a stream identity key for `device` so accelerator metadata caches
    are strictly stream-local and never share unsynchronized device tensors
    across concurrent streams. Returns `0` for synchronous host/meta devices,
    or `None` (fail-closed, bypassing shared caching) if an accelerator's
    current stream cannot be determined."""
    dev_type = device.type
    if dev_type in ('cpu', 'meta'):
        return 0
    stream = None
    backend = getattr(torch, dev_type, None)
    get_stream = getattr(backend, 'current_stream', None) if backend is not None else None
    if get_stream is not None:
        try:
            stream = get_stream(device)
        except Exception:
            stream = None
    if stream is None:
        accel = getattr(torch, 'accelerator', None)
        get_accel_stream = getattr(accel, 'current_stream', None) if accel is not None else None
        if get_accel_stream is not None:
            try:
                stream = get_accel_stream(device)
            except Exception:
                stream = None
    if stream is None:
        return None
    for attr in ('cuda_stream', 'sycl_queue', 'npu_stream', 'mlu_stream', 'stream_id'):
        val = getattr(stream, attr, None)
        if isinstance(val, int) and not isinstance(val, bool):
            sid = getattr(stream, 'stream_id', None)
            if attr != 'stream_id' and isinstance(sid, int) and not isinstance(sid, bool):
                return (sid, val)
            return val
    return None


def _ctx_stream_key(
    cu_device: torch.device,
    ref_device: torch.device | None = None,
) -> Any:
    cu_key = _current_stream_key(cu_device)
    if cu_key is None:
        return None
    if ref_device is None or ref_device == cu_device or ref_device.type in ('cpu', 'meta'):
        return cu_key
    ref_key = _current_stream_key(ref_device)
    if ref_key is None:
        return None
    if cu_device.type in ('cpu', 'meta'):
        return (ref_device, ref_key)
    return (cu_key, ref_device, ref_key)


def _cu_identity_key(
    cu: torch.Tensor,
    *,
    allow_inference: bool,
    ref_device: torch.device | None = None,
) -> tuple[Any, ...] | None:
    if (
        (not allow_inference and cu.is_inference())
        or _is_fake_tensor(cu)
        or cu.layout != torch.strided
        or cu.device.type == 'meta'
    ):
        return None
    stream_key = _ctx_stream_key(cu.device, ref_device)
    if stream_key is None:
        return None
    try:
        storage = cu.untyped_storage()
    except (RuntimeError, NotImplementedError):
        return None
    version = None if cu.is_inference() else cu._version
    return (
        storage._cdata,
        storage.data_ptr(),
        cu.device,
        stream_key,
        cu.dtype,
        tuple(cu.shape),
        tuple(cu.stride()),
        cu.storage_offset(),
        version,
    )


def _release_token_lease_locked(lease: _VarlenTokenLease | None, max_size: int) -> None:
    if lease is None or not lease.entries:
        return
    entries = tuple(lease.entries)
    lease.entries.clear()
    _apply_lease_release_locked(lease.token, entries, max_size)


def _clear_op_cache(op_cache: dict[Any, Any]) -> None:
    op_cache.clear()
    if isinstance(op_cache, _OpCache):
        op_cache._storage_keys.clear()


def _is_token_entry_alive(
    wref: weakref.ReferenceType[Any],
    swr: _StorageWeakRef | None,
) -> bool:
    if swr is not None:
        return not swr.expired()
    return wref() is not None


def _retire_token_cdata_locked(cdata: int, max_size: int) -> None:
    _WATCH_OP_TOKENS.pop(cdata, None)
    entry = _OP_CACHE_STORE.pop(cdata, None)
    ev_payload = _OP_CACHE_PAYLOAD_LRU.pop(cdata, None)
    if ev_payload is not None:
        _clear_op_cache(ev_payload)
    if entry is not None:
        _clear_op_cache(entry[2])
        _release_token_lease_locked(entry[4], max_size)


def _handle_token_wref_dead_locked(
    cdata: int,
    expected_ref: weakref.ReferenceType[Any],
    max_size: int,
) -> None:
    entry = _OP_CACHE_STORE.get(cdata)
    if entry is None or entry[0] is not expected_ref:
        return
    swr = entry[1]
    if swr is None or swr.expired():
        _retire_token_cdata_locked(cdata, max_size)
    else:
        _WATCH_OP_TOKENS[cdata] = None


def _reap_expired_op_tokens_locked(*, sweep_all_watched: bool = False) -> None:
    if not _WATCH_OP_TOKENS:
        return
    max_size = _tensor_cache_max_size()
    if sweep_all_watched:
        for _ in range(len(_WATCH_OP_TOKENS)):
            cdata, _ = _WATCH_OP_TOKENS.popitem(last=False)
            entry = _OP_CACHE_STORE.get(cdata)
            if entry is None:
                continue
            swr = entry[1]
            if swr is None or swr.expired():
                _retire_token_cdata_locked(cdata, max_size)
            elif entry[0]() is None:
                _WATCH_OP_TOKENS[cdata] = None
        return

    alive_probes = 0
    expired_reaps = 0
    max_iters = min(len(_WATCH_OP_TOKENS), _WATCH_PROBE_BUDGET + _WATCH_MAX_EXPIRED_REAPS)
    for _ in range(max_iters):
        if alive_probes >= _WATCH_PROBE_BUDGET or expired_reaps >= _WATCH_MAX_EXPIRED_REAPS:
            break
        if not _WATCH_OP_TOKENS:
            break
        cdata, _ = _WATCH_OP_TOKENS.popitem(last=False)
        entry = _OP_CACHE_STORE.get(cdata)
        if entry is None:
            continue
        swr = entry[1]
        if swr is None or swr.expired():
            _retire_token_cdata_locked(cdata, max_size)
            expired_reaps += 1
        elif entry[0]() is None:
            _WATCH_OP_TOKENS[cdata] = None
            alive_probes += 1


def _drain_pending_op_reap_locked() -> None:
    if _PENDING_OP_REAP:
        pending = tuple(_PENDING_OP_REAP)
        _PENDING_OP_REAP.clear()
        max_size = _tensor_cache_max_size()
        for cdata, expected_ref in pending:
            _handle_token_wref_dead_locked(cdata, expected_ref, max_size)
    if _WATCH_OP_TOKENS:
        _reap_expired_op_tokens_locked()


def _evict_op_cache(
    cdata: int,
    expected_ref: weakref.ReferenceType[Any],
) -> None:
    if sys.is_finalizing():
        return
    if _VARLEN_CACHE_LOCK.acquire(blocking=False):
        try:
            _handle_token_wref_dead_locked(cdata, expected_ref, _tensor_cache_max_size())
        finally:
            _VARLEN_CACHE_LOCK.release()
    else:
        _PENDING_OP_REAP.append((cdata, expected_ref))


def _token_storage_cdata(token: torch.Tensor) -> int | None:
    if _is_fake_tensor(token) or token.layout != torch.strided:
        return None
    try:
        cdata = token.untyped_storage()._cdata
    except (RuntimeError, NotImplementedError):
        return None
    return cdata or None


def _bind_op_cache(
    token: torch.Tensor,
    op_cache: dict[Any, Any],
    cu_key: tuple[Any, ...] | None = None,
    lease: _VarlenTokenLease | None = None,
    *,
    owner: Any = None,
) -> None:
    cdata = _token_storage_cdata(token)
    if cdata is None:
        return
    target = owner if owner is not None else token
    try:
        wref = weakref.ref(target, functools.partial(_evict_op_cache, cdata))
        swr = _StorageWeakRef(token.untyped_storage()) if owner is None else None
    except (RuntimeError, NotImplementedError, TypeError):
        return
    with _VARLEN_CACHE_LOCK:
        _drain_pending_op_reap_locked()
        if cdata in _OP_CACHE_STORE:
            _retire_token_cdata_locked(cdata, _tensor_cache_max_size())
        _OP_CACHE_STORE[cdata] = (wref, swr, op_cache, cu_key, lease)


def _track_token_payload(token: torch.Tensor, op_cache: dict[Any, Any]) -> None:
    if not op_cache:
        return
    max_size = _tensor_cache_max_size()
    if max_size <= 0:
        return
    cdata = _token_storage_cdata(token)
    if cdata is None:
        return
    live_limit = _varlen_live_limit(max_size)
    with _VARLEN_CACHE_LOCK:
        _drain_pending_op_reap_locked()
        entry = _OP_CACHE_STORE.get(cdata)
        if entry is None or not _is_token_entry_alive(entry[0], entry[1]) or entry[2] is not op_cache:
            return
        _OP_CACHE_PAYLOAD_LRU[cdata] = op_cache
        _OP_CACHE_PAYLOAD_LRU.move_to_end(cdata)
        while len(_OP_CACHE_PAYLOAD_LRU) > live_limit:
            _, ev_cache = _OP_CACHE_PAYLOAD_LRU.popitem(last=False)
            _clear_op_cache(ev_cache)


def _lookup_op_cache(
    token: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None = None,
    *,
    ref_device: torch.device | None = None,
) -> tuple[dict[Any, Any] | None, bool, _VarlenTokenLease | None]:
    if token is None or _tensor_cache_max_size() <= 0:
        return None, False, None
    cdata = _token_storage_cdata(token)
    if cdata is None:
        return None, False, None
    with _VARLEN_CACHE_LOCK:
        _drain_pending_op_reap_locked()
        entry = _OP_CACHE_STORE.get(cdata)
        if entry is None:
            return None, False, None
        wref, swr, op_cache, expected_cu_key, lease = entry
        if not _is_token_entry_alive(wref, swr):
            _retire_token_cdata_locked(cdata, _tensor_cache_max_size())
            return None, False, None
    if ref_device is not None and _current_stream_key(ref_device) is None:
        return None, False, lease
    if cu_seqlens is None:
        return op_cache, False, lease
    if expected_cu_key is None:
        return None, False, lease
    actual_cu_key = _cu_identity_key(cu_seqlens, allow_inference=True)
    if actual_cu_key is None or actual_cu_key != expected_cu_key:
        return None, False, lease
    return op_cache, True, lease


def _cpu_varlen_key(
    cu_seqlens: torch.Tensor,
    cu_seqlens_cpu: torch.Tensor | None,
    stream_key: Any,
) -> tuple[Any, ...] | None:
    if stream_key is None:
        return None
    if cu_seqlens.device.type == 'cpu':
        snap = _cpu_int_tensor_snapshot(cu_seqlens)
        if snap is None:
            return None
        if cu_seqlens_cpu is not None and cu_seqlens_cpu is not cu_seqlens:
            cpu_snap = _cpu_int_tensor_snapshot(cu_seqlens_cpu)
            if cpu_snap is None:
                return None
            return (
                cu_seqlens.device,
                stream_key,
                cu_seqlens.dtype,
                tuple(cu_seqlens.shape),
                snap,
                cu_seqlens_cpu.dtype,
                tuple(cu_seqlens_cpu.shape),
                cpu_snap,
            )
        return (cu_seqlens.device, stream_key, cu_seqlens.dtype, tuple(cu_seqlens.shape), snap)
    if cu_seqlens_cpu is not None:
        cpu_snap = _cpu_int_tensor_snapshot(cu_seqlens_cpu)
        if cpu_snap is None:
            return None
        return (
            cu_seqlens.device,
            stream_key,
            cu_seqlens.dtype,
            tuple(cu_seqlens.shape),
            cu_seqlens_cpu.dtype,
            tuple(cu_seqlens_cpu.shape),
            cpu_snap,
        )
    return None


def _cpu_view_sig(cu: torch.Tensor, stream_key: Any) -> tuple[Any, ...]:
    return (
        cu.device,
        stream_key,
        cu.dtype,
        tuple(cu.shape),
        tuple(cu.stride()),
        cu.storage_offset(),
    )


def _mark_cpu_tid_dead(tid: int, dead_ref: weakref.ReferenceType[torch.Tensor]) -> None:
    _PENDING_CPU_TIDS.append((tid, dead_ref))


def _mark_bwd_tid_dead(tid: int, dead_ref: weakref.ReferenceType[torch.Tensor]) -> None:
    _PENDING_BWD_TIDS.append((tid, dead_ref))


def _detach_cpu_live_owner_locked(
    key: tuple[Any, ...],
    expected_cache: dict[Any, Any],
    owner_tag: tuple[int, tuple[Any, ...]],
    expected_swr: _StorageWeakRef,
) -> None:
    entry = _CPU_VARLEN_LIVE.get(key)
    if entry is None or entry[0] is not expected_cache:
        return
    owners = entry[1]
    if owners.get(owner_tag) is expected_swr:
        owners.pop(owner_tag, None)
    if not owners:
        popped = _CPU_VARLEN_LIVE.pop(key, None)
        if popped is not None:
            _CPU_LIVE_KEY_BY_ID.pop(popped[5], None)


def _evict_cpu_live_entry_locked(
    key: tuple[Any, ...],
    cache: dict[Any, Any],
    owners: dict[tuple[int, tuple[Any, ...]], _StorageWeakRef],
) -> None:
    for (ow_cdata, ow_view_sig), ow_swr in tuple(owners.items()):
        ow_state = _CPU_LIVE_OWNERS.get(ow_cdata)
        if ow_state is None or ow_state[0] is not ow_swr:
            continue
        ow_views = ow_state[1]
        cur = ow_views.get(ow_view_sig)
        if cur is not None and cur[0] == key and cur[1] is cache:
            ow_views.pop(ow_view_sig, None)
        if not ow_views:
            _evict_cpu_owner_locked(ow_cdata, ow_state)


def _attach_cpu_live_owner_locked(
    key: tuple[Any, ...],
    cache: dict[Any, Any],
    owner_tag: tuple[int, tuple[Any, ...]],
    swr: _StorageWeakRef,
    *,
    lease_token: object | None,
    live_limit: int,
) -> tuple[tuple[Any, ...], int]:
    global _CPU_LIVE_NEXT_ID
    entry = _CPU_VARLEN_LIVE.get(key)
    if entry is None or entry[0] is not cache:
        if entry is not None:
            _CPU_LIVE_KEY_BY_ID.pop(entry[5], None)
        owners: dict[tuple[int, tuple[Any, ...]], _StorageWeakRef] = {owner_tag: swr}
        lease_tokens: set[object] = {lease_token} if lease_token is not None else set()
        unscoped = 0 if lease_token is not None else 1
        canonical_key = key
        _CPU_LIVE_NEXT_ID += 1
        entry_id = _CPU_LIVE_NEXT_ID
        _CPU_VARLEN_LIVE[canonical_key] = [cache, owners, lease_tokens, unscoped, canonical_key, entry_id]
        _CPU_LIVE_KEY_BY_ID[entry_id] = canonical_key
        if canonical_key in _CPU_VARLEN_CACHE:
            _CPU_VARLEN_CACHE.pop(canonical_key, None)
            _CPU_VARLEN_CACHE[canonical_key] = cache
    else:
        entry[1][owner_tag] = swr
        if lease_token is not None:
            entry[2].add(lease_token)
        else:
            entry[3] += 1
        canonical_key = entry[4]
        entry_id = entry[5]
    _CPU_VARLEN_LIVE.move_to_end(canonical_key)
    while len(_CPU_VARLEN_LIVE) > live_limit:
        ev_key, (ev_cache, ev_owners, _, _, _, ev_id) = _CPU_VARLEN_LIVE.popitem(last=False)
        _CPU_LIVE_KEY_BY_ID.pop(ev_id, None)
        _evict_cpu_live_entry_locked(ev_key, ev_cache, ev_owners)
    return canonical_key, entry_id


def _release_cpu_lease_locked(key: tuple[Any, ...], lease_token: object | None) -> None:
    entry = _CPU_VARLEN_LIVE.get(key)
    if entry is None:
        return
    if lease_token is not None:
        entry[2].discard(lease_token)
    elif entry[3] > 0:
        entry[3] -= 1
    else:
        return
    if not entry[2] and entry[3] <= 0:
        cache, owners, _, _, _, ev_id = _CPU_VARLEN_LIVE.pop(key)
        _CPU_LIVE_KEY_BY_ID.pop(ev_id, None)
        _evict_cpu_live_entry_locked(key, cache, owners)


def _release_cpu_lease_by_id_locked(entry_id: int, lease_token: object) -> None:
    key = _CPU_LIVE_KEY_BY_ID.get(entry_id)
    if key is None:
        return
    if key not in _CPU_VARLEN_LIVE:
        _CPU_LIVE_KEY_BY_ID.pop(entry_id, None)
        return
    _release_cpu_lease_locked(key, lease_token)


def _release_cpu_unscoped_key(key: tuple[Any, ...] | None) -> None:
    if key is None:
        return
    with _VARLEN_CACHE_LOCK:
        _drain_pending_op_reap_locked()
        _release_cpu_lease_locked(key, None)


def _watch_cpu_owner_locked(cdata: int) -> None:
    _WATCH_CPU_OWNERS[cdata] = None


def _evict_cpu_owner_locked(
    cdata: int,
    owner_state: tuple[
        _StorageWeakRef,
        OrderedDict[tuple[Any, ...], tuple[tuple[Any, ...], dict[Any, Any]]],
        dict[int, weakref.ReferenceType[torch.Tensor]],
    ],
) -> None:
    swr, view_entries, tensor_wrefs = owner_state
    _CPU_LIVE_OWNERS.pop(cdata, None)
    _WATCH_CPU_OWNERS.pop(cdata, None)
    for view_sig, (key, cache) in tuple(view_entries.items()):
        _detach_cpu_live_owner_locked(key, cache, (cdata, view_sig), swr)
    for ev_tid, ev_wref in tuple(tensor_wrefs.items()):
        prev = _CPU_TENSOR_LAST_CDATA.get(ev_tid)
        if prev is not None and prev[0] is ev_wref and prev[1] == cdata:
            _CPU_TENSOR_LAST_CDATA.pop(ev_tid, None)


def _detach_tid_from_cpu_owner_locked(
    tid: int,
    expected_ref: weakref.ReferenceType[torch.Tensor],
    old_cdata: int,
) -> None:
    owner_state = _CPU_LIVE_OWNERS.get(old_cdata)
    if owner_state is None:
        return
    swr, _, tensor_wrefs = owner_state
    if tensor_wrefs.get(tid) is expected_ref:
        tensor_wrefs.pop(tid, None)
    if swr.expired():
        _evict_cpu_owner_locked(old_cdata, owner_state)
    elif not tensor_wrefs:
        _watch_cpu_owner_locked(old_cdata)


def _reap_expired_cpu_locked(*, sweep_all_watched: bool = False) -> None:
    if _PENDING_CPU_TIDS:
        pending = tuple(_PENDING_CPU_TIDS)
        _PENDING_CPU_TIDS.clear()
        for tid, dead_ref in pending:
            prev = _CPU_TENSOR_LAST_CDATA.get(tid)
            if prev is not None and prev[0] is dead_ref:
                _CPU_TENSOR_LAST_CDATA.pop(tid, None)
                _detach_tid_from_cpu_owner_locked(tid, dead_ref, prev[1])

    if not _WATCH_CPU_OWNERS:
        return
    if sweep_all_watched:
        for _ in range(len(_WATCH_CPU_OWNERS)):
            cdata, _ = _WATCH_CPU_OWNERS.popitem(last=False)
            owner_state = _CPU_LIVE_OWNERS.get(cdata)
            if owner_state is None:
                continue
            swr, _, tensor_wrefs = owner_state
            if swr.expired():
                _evict_cpu_owner_locked(cdata, owner_state)
            elif not tensor_wrefs:
                _WATCH_CPU_OWNERS[cdata] = None
        return

    alive_probes = 0
    expired_reaps = 0
    max_iters = min(len(_WATCH_CPU_OWNERS), _WATCH_PROBE_BUDGET + _WATCH_MAX_EXPIRED_REAPS)
    for _ in range(max_iters):
        if alive_probes >= _WATCH_PROBE_BUDGET or expired_reaps >= _WATCH_MAX_EXPIRED_REAPS:
            break
        if not _WATCH_CPU_OWNERS:
            break
        cdata, _ = _WATCH_CPU_OWNERS.popitem(last=False)
        owner_state = _CPU_LIVE_OWNERS.get(cdata)
        if owner_state is None:
            continue
        swr, _, tensor_wrefs = owner_state
        if swr.expired():
            _evict_cpu_owner_locked(cdata, owner_state)
            expired_reaps += 1
        elif not tensor_wrefs:
            _WATCH_CPU_OWNERS[cdata] = None
            alive_probes += 1


def _unbind_cpu_tid_from_prev_locked(
    tid: int,
    new_cdata: int,
    new_cu: torch.Tensor,
    *,
    rebind: bool,
) -> weakref.ReferenceType[torch.Tensor] | None:
    prev = _CPU_TENSOR_LAST_CDATA.get(tid)
    if prev is None:
        return None
    prev_ref, prev_cdata = prev
    if prev_cdata == new_cdata and prev_ref() is new_cu:
        return prev_ref
    _detach_tid_from_cpu_owner_locked(tid, prev_ref, prev_cdata)
    if prev_ref() is new_cu:
        if rebind:
            _CPU_TENSOR_LAST_CDATA[tid] = (prev_ref, new_cdata)
        else:
            _CPU_TENSOR_LAST_CDATA.pop(tid, None)
        return prev_ref
    _CPU_TENSOR_LAST_CDATA.pop(tid, None)
    return None


def _update_cpu_live_view_locked(
    cdata: int,
    view_sig: tuple[Any, ...],
    key: tuple[Any, ...],
    cache: dict[Any, Any],
    swr: _StorageWeakRef,
    view_entries: OrderedDict[tuple[Any, ...], tuple[tuple[Any, ...], dict[Any, Any]]],
    *,
    track_live: bool,
    lease_token: object | None,
    view_limit: int,
) -> tuple[tuple[Any, ...] | None, int | None]:
    owner_tag = (cdata, view_sig)
    prev = view_entries.get(view_sig)
    if prev is not None:
        old_key, old_cache = prev
        if old_key == key and old_cache is cache:
            view_entries.move_to_end(view_sig)
            if track_live:
                canonical_key, entry_id = _attach_cpu_live_owner_locked(
                    old_key,
                    cache,
                    owner_tag,
                    swr,
                    lease_token=lease_token,
                    live_limit=view_limit,
                )
                if canonical_key is not old_key:
                    view_entries[view_sig] = (canonical_key, cache)
                return canonical_key, entry_id
            return old_key, None
        _detach_cpu_live_owner_locked(old_key, old_cache, owner_tag, swr)
        if not track_live:
            view_entries.pop(view_sig, None)
            if not view_entries:
                owner_state = _CPU_LIVE_OWNERS.get(cdata)
                if owner_state is not None and owner_state[0] is swr:
                    _evict_cpu_owner_locked(cdata, owner_state)
            return None, None

    if not track_live:
        return None, None

    live_entry = _CPU_VARLEN_LIVE.get(key)
    canonical_key = live_entry[4] if (live_entry is not None and live_entry[0] is cache) else key

    # Register `view_sig` in `view_entries` BEFORE global-cap eviction inside
    # `_attach_cpu_live_owner_locked` so evicting an older view of the same
    # storage `cdata` does not treat `view_entries` as empty and evict `cdata`
    # from `_CPU_LIVE_OWNERS` (which would orphan the newly inserted entry).
    view_entries[view_sig] = (canonical_key, cache)
    view_entries.move_to_end(view_sig)
    while len(view_entries) > view_limit:
        ev_view_sig, (ev_key, ev_cache) = view_entries.popitem(last=False)
        _detach_cpu_live_owner_locked(ev_key, ev_cache, (cdata, ev_view_sig), swr)
    canonical_key, entry_id = _attach_cpu_live_owner_locked(
        canonical_key,
        cache,
        owner_tag,
        swr,
        lease_token=lease_token,
        live_limit=view_limit,
    )
    view_entries[view_sig] = (canonical_key, cache)
    return canonical_key, entry_id


def _detach_stale_cpu_tid_if_swapped(cu: torch.Tensor) -> None:
    tid = id(cu)
    if tid not in _CPU_TENSOR_LAST_CDATA:
        return
    cur_cdata: int | None = None
    if not _is_fake_tensor(cu) and cu.layout == torch.strided:
        try:
            cur_cdata = cu.untyped_storage()._cdata
        except (RuntimeError, NotImplementedError):
            cur_cdata = None
    with _VARLEN_CACHE_LOCK:
        prev = _CPU_TENSOR_LAST_CDATA.get(tid)
        if prev is None:
            return
        prev_ref, prev_cdata = prev
        if prev_ref() is not cu or cur_cdata != prev_cdata:
            _CPU_TENSOR_LAST_CDATA.pop(tid, None)
            _detach_tid_from_cpu_owner_locked(tid, prev_ref, prev_cdata)


def _detach_stale_bwd_tid_if_swapped(cu: torch.Tensor) -> None:
    tid = id(cu)
    if tid not in _BWD_TENSOR_LAST_CDATA:
        return
    cur_cdata: int | None = None
    if not _is_fake_tensor(cu) and cu.layout == torch.strided:
        try:
            cur_cdata = cu.untyped_storage()._cdata
        except (RuntimeError, NotImplementedError):
            cur_cdata = None
    with _VARLEN_CACHE_LOCK:
        prev = _BWD_TENSOR_LAST_CDATA.get(tid)
        if prev is None:
            return
        prev_ref, prev_cdata = prev
        if prev_ref() is not cu or cur_cdata != prev_cdata:
            _BWD_TENSOR_LAST_CDATA.pop(tid, None)
            _detach_tid_from_bwd_owner_locked(tid, prev_ref, prev_cdata)


def _get_cpu_varlen_cache_with_key(
    cu_seqlens: torch.Tensor,
    cu_seqlens_cpu: torch.Tensor | None,
    *,
    track_live: bool = True,
    lease: _VarlenTokenLease | None = None,
    ref_device: torch.device | None = None,
) -> tuple[dict[Any, Any] | None, tuple[Any, ...] | None]:
    max_size = _tensor_cache_max_size()
    if max_size <= 0:
        return None, None
    stream_key = _ctx_stream_key(cu_seqlens.device, ref_device)
    key = _cpu_varlen_key(cu_seqlens, cu_seqlens_cpu, stream_key)
    if key is None:
        _detach_stale_cpu_tid_if_swapped(cu_seqlens)
        return None, None
    view_limit = _varlen_live_limit(max_size)
    lease_token = lease.token if (track_live and lease is not None) else None

    storage: torch.UntypedStorage | None = None
    view_sig: tuple[Any, ...] | None = None
    cdata = 0
    if not _is_fake_tensor(cu_seqlens) and cu_seqlens.layout == torch.strided:
        try:
            storage = cu_seqlens.untyped_storage()
            cdata = storage._cdata
            view_sig = _cpu_view_sig(cu_seqlens, stream_key)
        except (RuntimeError, NotImplementedError):
            storage = None

    tid = id(cu_seqlens)
    need_swr = False
    need_wref = False
    reused_wref: weakref.ReferenceType[torch.Tensor] | None = None
    canonical_key = key
    with _VARLEN_CACHE_LOCK:
        _drain_pending_op_reap_locked()
        _reap_expired_cpu_locked()
        cache = _CPU_VARLEN_CACHE.get(key)
        live_entry = _CPU_VARLEN_LIVE.get(key)
        if live_entry is not None:
            canonical_key = live_entry[4]
        if cache is None:
            cache = live_entry[0] if live_entry is not None else _OpCache()
            _CPU_VARLEN_CACHE[canonical_key] = cache
        else:
            _CPU_VARLEN_CACHE.move_to_end(canonical_key)
        while len(_CPU_VARLEN_CACHE) > max_size:
            _CPU_VARLEN_CACHE.popitem(last=False)

        if storage is not None and view_sig is not None:
            reused_wref = _unbind_cpu_tid_from_prev_locked(
                tid,
                cdata,
                cu_seqlens,
                rebind=track_live,
            )
            owner_state = _CPU_LIVE_OWNERS.get(cdata)
            if owner_state is not None and not owner_state[0].expired():
                swr, view_entries, tensor_wrefs = owner_state
                if track_live and reused_wref is None:
                    # Defer `_update_cpu_live_view_locked` to the second lock block
                    # after allocating `tensor_wref` so attachment runs once.
                    need_wref = True
                else:
                    attached_key, attached_id = _update_cpu_live_view_locked(
                        cdata,
                        view_sig,
                        canonical_key,
                        cache,
                        swr,
                        view_entries,
                        track_live=track_live,
                        lease_token=lease_token,
                        view_limit=view_limit,
                    )
                    if attached_key is not None:
                        canonical_key = attached_key
                    if track_live and lease is not None and attached_id is not None:
                        lease.entries.add(('cpu', attached_id))
                    if track_live and reused_wref is not None:
                        tensor_wrefs[tid] = reused_wref
                        _WATCH_CPU_OWNERS.pop(cdata, None)
            else:
                if owner_state is not None:
                    _evict_cpu_owner_locked(cdata, owner_state)
                if track_live:
                    need_swr = True
                    need_wref = reused_wref is None

    if (need_swr or need_wref) and storage is not None and view_sig is not None:
        # Allocate weakref & StorageWeakRef outside `_VARLEN_CACHE_LOCK`.
        try:
            tensor_wref = (
                weakref.ref(cu_seqlens, functools.partial(_mark_cpu_tid_dead, tid))
                if need_wref
                else reused_wref
            )
            new_swr = _StorageWeakRef(storage) if need_swr else None
        except (RuntimeError, NotImplementedError, TypeError):
            return cache, canonical_key
        if tensor_wref is None:
            return cache, canonical_key
        with _VARLEN_CACHE_LOCK:
            _drain_pending_op_reap_locked()
            live_entry = _CPU_VARLEN_LIVE.get(canonical_key)
            if live_entry is not None:
                cache = live_entry[0]
                canonical_key = live_entry[4]
                _CPU_VARLEN_CACHE[canonical_key] = cache
                _CPU_VARLEN_CACHE.move_to_end(canonical_key)
                while len(_CPU_VARLEN_CACHE) > max_size:
                    _CPU_VARLEN_CACHE.popitem(last=False)
            owner_state = _CPU_LIVE_OWNERS.get(cdata)
            if owner_state is not None and not owner_state[0].expired():
                swr, view_entries, tensor_wrefs = owner_state
            else:
                if owner_state is not None:
                    _evict_cpu_owner_locked(cdata, owner_state)
                if new_swr is None:
                    try:
                        new_swr = _StorageWeakRef(storage)
                    except (RuntimeError, NotImplementedError, TypeError):
                        return cache, canonical_key
                swr = new_swr
                view_entries = OrderedDict()
                tensor_wrefs = {}
                _CPU_LIVE_OWNERS[cdata] = (swr, view_entries, tensor_wrefs)
            tensor_wrefs[tid] = tensor_wref
            _CPU_TENSOR_LAST_CDATA[tid] = (tensor_wref, cdata)
            _WATCH_CPU_OWNERS.pop(cdata, None)
            attached_key, attached_id = _update_cpu_live_view_locked(
                cdata,
                view_sig,
                canonical_key,
                cache,
                swr,
                view_entries,
                track_live=True,
                lease_token=lease_token,
                view_limit=view_limit,
            )
            if attached_key is not None:
                canonical_key = attached_key
            if lease is not None and attached_id is not None:
                lease.entries.add(('cpu', attached_id))

    return cache, canonical_key


def _get_cpu_varlen_cache(
    cu_seqlens: torch.Tensor,
    cu_seqlens_cpu: torch.Tensor | None,
    *,
    track_live: bool = True,
    ref_device: torch.device | None = None,
) -> dict[Any, Any] | None:
    cache, _ = _get_cpu_varlen_cache_with_key(
        cu_seqlens,
        cu_seqlens_cpu,
        track_live=track_live,
        ref_device=ref_device,
    )
    return cache


def _cu_storage_key(
    cu: torch.Tensor,
    *,
    ref_device: torch.device | None = None,
) -> tuple[Any, ...] | None:
    return _cu_identity_key(cu, allow_inference=False, ref_device=ref_device)


def _watch_bwd_owner_locked(cdata: int) -> None:
    _WATCH_BWD_OWNERS[cdata] = None


def _copy_op_cache(src: dict[Any, Any]) -> _OpCache:
    dst = _OpCache()
    dst.update(src)
    if isinstance(src, _OpCache) and src._storage_keys:
        dst._storage_keys.update(src._storage_keys)
    return dst


def _merge_op_cache(dst: _OpCache, src: dict[Any, Any]) -> None:
    if not src:
        return
    dst.update(src)
    if isinstance(src, _OpCache) and src._storage_keys:
        dst._storage_keys.update(src._storage_keys)
    _prune_expired_op_cache(dst)


def _evict_bwd_owner_locked(
    cdata: int,
    owner_state: tuple[
        _StorageWeakRef,
        dict[tuple[Any, ...], tuple[Any, ...]],
        dict[int, weakref.ReferenceType[torch.Tensor]],
    ],
) -> None:
    swr, view_keys, tensor_wrefs = owner_state
    _BWD_LIVE_OWNERS.pop(cdata, None)
    _WATCH_BWD_OWNERS.pop(cdata, None)
    for key in tuple(view_keys.values()):
        entry = _BWD_CU_CACHE.get(key)
        if entry is not None and entry[0] == cdata and entry[2] is swr:
            _BWD_CU_CACHE.pop(key, None)
        recent = _BWD_RECENT_CACHE.get(key)
        if recent is not None and recent[0] is swr:
            _BWD_RECENT_CACHE.pop(key, None)
    for ev_tid, ev_wref in tuple(tensor_wrefs.items()):
        prev = _BWD_TENSOR_LAST_CDATA.get(ev_tid)
        if prev is not None and prev[0] is ev_wref and prev[1] == cdata:
            _BWD_TENSOR_LAST_CDATA.pop(ev_tid, None)


def _detach_tid_from_bwd_owner_locked(
    tid: int,
    expected_ref: weakref.ReferenceType[torch.Tensor],
    old_cdata: int,
) -> None:
    owner_state = _BWD_LIVE_OWNERS.get(old_cdata)
    if owner_state is None:
        return
    swr, _, tensor_wrefs = owner_state
    if tensor_wrefs.get(tid) is expected_ref:
        tensor_wrefs.pop(tid, None)
    if swr.expired():
        _evict_bwd_owner_locked(old_cdata, owner_state)
    elif not tensor_wrefs:
        _watch_bwd_owner_locked(old_cdata)


def _reap_expired_bwd_locked(*, sweep_all_watched: bool = False) -> None:
    if _BWD_RECENT_CACHE:
        for rk in tuple(_BWD_RECENT_CACHE):
            r_entry = _BWD_RECENT_CACHE.get(rk)
            if r_entry is not None and r_entry[0].expired():
                _BWD_RECENT_CACHE.pop(rk, None)

    if _PENDING_BWD_TIDS:
        pending = tuple(_PENDING_BWD_TIDS)
        _PENDING_BWD_TIDS.clear()
        for tid, dead_ref in pending:
            prev = _BWD_TENSOR_LAST_CDATA.get(tid)
            if prev is not None and prev[0] is dead_ref:
                _BWD_TENSOR_LAST_CDATA.pop(tid, None)
                _detach_tid_from_bwd_owner_locked(tid, dead_ref, prev[1])

    if _BWD_RECENT_CACHE:
        for r_key in [k for k, (r_swr, _) in _BWD_RECENT_CACHE.items() if r_swr.expired()]:
            _BWD_RECENT_CACHE.pop(r_key, None)

    if not _WATCH_BWD_OWNERS:
        return
    if sweep_all_watched:
        for _ in range(len(_WATCH_BWD_OWNERS)):
            cdata, _ = _WATCH_BWD_OWNERS.popitem(last=False)
            owner_state = _BWD_LIVE_OWNERS.get(cdata)
            if owner_state is None:
                continue
            swr, _, tensor_wrefs = owner_state
            if swr.expired():
                _evict_bwd_owner_locked(cdata, owner_state)
            elif not tensor_wrefs:
                _WATCH_BWD_OWNERS[cdata] = None
        return

    alive_probes = 0
    expired_reaps = 0
    max_iters = min(len(_WATCH_BWD_OWNERS), _WATCH_PROBE_BUDGET + _WATCH_MAX_EXPIRED_REAPS)
    for _ in range(max_iters):
        if alive_probes >= _WATCH_PROBE_BUDGET or expired_reaps >= _WATCH_MAX_EXPIRED_REAPS:
            break
        if not _WATCH_BWD_OWNERS:
            break
        cdata, _ = _WATCH_BWD_OWNERS.popitem(last=False)
        owner_state = _BWD_LIVE_OWNERS.get(cdata)
        if owner_state is None:
            continue
        swr, _, tensor_wrefs = owner_state
        if swr.expired():
            _evict_bwd_owner_locked(cdata, owner_state)
            expired_reaps += 1
        elif not tensor_wrefs:
            _WATCH_BWD_OWNERS[cdata] = None
            alive_probes += 1


def _unbind_bwd_tid_from_prev_locked(
    tid: int,
    new_cdata: int,
    new_cu: torch.Tensor,
) -> weakref.ReferenceType[torch.Tensor] | None:
    prev = _BWD_TENSOR_LAST_CDATA.get(tid)
    if prev is None:
        return None
    prev_ref, prev_cdata = prev
    if prev_cdata == new_cdata and prev_ref() is new_cu:
        return prev_ref
    _detach_tid_from_bwd_owner_locked(tid, prev_ref, prev_cdata)
    if prev_ref() is new_cu:
        _BWD_TENSOR_LAST_CDATA[tid] = (prev_ref, new_cdata)
        return prev_ref
    _BWD_TENSOR_LAST_CDATA.pop(tid, None)
    return None


def _insert_bwd_entry_locked(
    cdata: int,
    view_sig: tuple[Any, ...],
    key: tuple[Any, ...],
    swr: _StorageWeakRef,
    view_keys: dict[tuple[Any, ...], tuple[Any, ...]],
    op_cache: dict[Any, Any],
    bwd_limit: int,
    *,
    lease_token: object | None,
) -> None:
    prev_key = view_keys.get(view_sig)
    if prev_key is not None and prev_key != key:
        prev_entry = _BWD_CU_CACHE.get(prev_key)
        if prev_entry is not None and prev_entry[0] == cdata and prev_entry[2] is swr:
            _BWD_CU_CACHE.pop(prev_key, None)
        prev_recent = _BWD_RECENT_CACHE.get(prev_key)
        if prev_recent is not None and prev_recent[0] is swr:
            _BWD_RECENT_CACHE.pop(prev_key, None)
    view_keys[view_sig] = key

    existing = _BWD_CU_CACHE.get(key)
    if existing is not None and existing[0] == cdata and existing[2] is swr:
        _merge_op_cache(existing[3], op_cache)
        if lease_token is not None:
            existing[4].add(lease_token)
        else:
            existing[5] += 1
    else:
        # Never inherit unverified entries from `_BWD_RECENT_CACHE` on a new
        # forward publish: mutating a shared backing storage and re-wrapping via
        # `Tensor.set_(backing)` resets `_version` to 1 with different contents.
        _BWD_RECENT_CACHE.pop(key, None)
        bwd_cache = _copy_op_cache(op_cache)
        lease_tokens: set[object] = {lease_token} if lease_token is not None else set()
        unscoped = 0 if lease_token is not None else 1
        _BWD_CU_CACHE[key] = [cdata, view_sig, swr, bwd_cache, lease_tokens, unscoped]
    _BWD_CU_CACHE.move_to_end(key)

    while len(_BWD_CU_CACHE) > bwd_limit:
        evicted_key, (ev_cdata, ev_view_sig, ev_swr, _, _, _) = _BWD_CU_CACHE.popitem(last=False)
        ev_owner = _BWD_LIVE_OWNERS.get(ev_cdata)
        if ev_owner is not None and ev_owner[0] is ev_swr:
            ev_view_keys = ev_owner[1]
            if ev_view_keys.get(ev_view_sig) == evicted_key:
                ev_view_keys.pop(ev_view_sig, None)
            if not ev_view_keys:
                _evict_bwd_owner_locked(ev_cdata, ev_owner)


def _publish_bwd_cu_cache(
    cu: torch.Tensor,
    op_cache: dict[Any, Any],
    *,
    lease: _VarlenTokenLease | None = None,
    ref_device: torch.device | None = None,
) -> tuple[Any, ...] | None:
    max_size = _tensor_cache_max_size()
    if max_size <= 0:
        return None
    key = _cu_storage_key(cu, ref_device=ref_device)
    if key is None:
        return None
    lease_token = lease.token if lease is not None else None
    if not op_cache:
        # Even when a layer received precomputed `chunk_indices` (empty `op_cache`),
        # attach this token's lease if an earlier layer already published `key` so
        # the entry remains live until all dependent autograd graphs finish.
        with _VARLEN_CACHE_LOCK:
            _drain_pending_op_reap_locked()
            existing = _BWD_CU_CACHE.get(key)
            if existing is not None and not existing[2].expired():
                if lease_token is not None:
                    existing[4].add(lease_token)
                    lease.entries.add(('bwd', key))  # type: ignore[union-attr]
                else:
                    existing[5] += 1
                return key
        return None
    try:
        storage = cu.untyped_storage()
    except (RuntimeError, NotImplementedError):
        return None
    cdata = key[0]
    view_sig = key[1:8]
    tid = id(cu)
    bwd_limit = _varlen_live_limit(max_size)

    need_swr = False
    need_wref = False
    reused_wref: weakref.ReferenceType[torch.Tensor] | None = None
    with _VARLEN_CACHE_LOCK:
        _drain_pending_op_reap_locked()
        _reap_expired_bwd_locked()
        reused_wref = _unbind_bwd_tid_from_prev_locked(tid, cdata, cu)
        owner_state = _BWD_LIVE_OWNERS.get(cdata)
        if owner_state is not None and not owner_state[0].expired():
            swr, view_keys, tensor_wrefs = owner_state
            if reused_wref is not None:
                _insert_bwd_entry_locked(
                    cdata,
                    view_sig,
                    key,
                    swr,
                    view_keys,
                    op_cache,
                    bwd_limit,
                    lease_token=lease_token,
                )
                if lease is not None:
                    lease.entries.add(('bwd', key))
                tensor_wrefs[tid] = reused_wref
                _WATCH_BWD_OWNERS.pop(cdata, None)
                return key
            # Defer `_insert_bwd_entry_locked` to the second lock block after
            # allocating `tensor_wref` so insertion runs once.
            need_wref = True
        else:
            if owner_state is not None:
                _evict_bwd_owner_locked(cdata, owner_state)
            need_swr = True
            need_wref = reused_wref is None

    if not need_swr and not need_wref:
        return None

    # Allocate weakref & StorageWeakRef outside `_VARLEN_CACHE_LOCK`.
    try:
        tensor_wref = (
            weakref.ref(cu, functools.partial(_mark_bwd_tid_dead, tid))
            if need_wref
            else reused_wref
        )
        new_swr = _StorageWeakRef(storage) if need_swr else None
    except (RuntimeError, NotImplementedError, TypeError):
        return None
    if tensor_wref is None:
        return None

    with _VARLEN_CACHE_LOCK:
        _drain_pending_op_reap_locked()
        owner_state = _BWD_LIVE_OWNERS.get(cdata)
        if owner_state is not None and not owner_state[0].expired():
            swr, view_keys, tensor_wrefs = owner_state
        else:
            if owner_state is not None:
                _evict_bwd_owner_locked(cdata, owner_state)
            if new_swr is None:
                try:
                    new_swr = _StorageWeakRef(storage)
                except (RuntimeError, NotImplementedError, TypeError):
                    return None
            swr = new_swr
            view_keys = {}
            tensor_wrefs = {}
            _BWD_LIVE_OWNERS[cdata] = (swr, view_keys, tensor_wrefs)
        tensor_wrefs[tid] = tensor_wref
        _BWD_TENSOR_LAST_CDATA[tid] = (tensor_wref, cdata)
        _WATCH_BWD_OWNERS.pop(cdata, None)
        _insert_bwd_entry_locked(
            cdata,
            view_sig,
            key,
            swr,
            view_keys,
            op_cache,
            bwd_limit,
            lease_token=lease_token,
        )
        if lease is not None:
            lease.entries.add(('bwd', key))
    return key


def _lookup_bwd_cu_cache_with_key(
    cu: torch.Tensor,
    *,
    ref_device: torch.device | None = None,
) -> tuple[dict[Any, Any] | None, tuple[Any, ...] | None]:
    if _tensor_cache_max_size() <= 0:
        return None, None
    key = _cu_storage_key(cu, ref_device=ref_device)
    if key is None:
        return None, None
    with _VARLEN_CACHE_LOCK:
        _drain_pending_op_reap_locked()
        _reap_expired_bwd_locked()
        entry = _BWD_CU_CACHE.get(key)
        if entry is not None:
            cdata, view_sig, swr, op_cache, _, _ = entry
            if not swr.expired():
                _BWD_CU_CACHE.move_to_end(key)
                return op_cache, key
            _BWD_CU_CACHE.pop(key, None)
            owner_state = _BWD_LIVE_OWNERS.get(cdata)
            if owner_state is not None and owner_state[0] is swr:
                owner_view_keys = owner_state[1]
                if owner_view_keys.get(view_sig) == key:
                    owner_view_keys.pop(view_sig, None)
                if not owner_view_keys:
                    _evict_bwd_owner_locked(cdata, owner_state)
        recent = _BWD_RECENT_CACHE.get(key)
        if recent is not None:
            r_swr, r_cache = recent
            if not r_swr.expired():
                _BWD_RECENT_CACHE.move_to_end(key)
                return r_cache, None
            _BWD_RECENT_CACHE.pop(key, None)
    return None, None


def _lookup_bwd_cu_cache(
    cu: torch.Tensor,
    *,
    ref_device: torch.device | None = None,
) -> dict[Any, Any] | None:
    cache, _ = _lookup_bwd_cu_cache_with_key(cu, ref_device=ref_device)
    return cache


def _release_bwd_lease_locked(
    key: tuple[Any, ...],
    lease_token: object | None,
    max_size: int,
) -> None:
    entry = _BWD_CU_CACHE.get(key)
    if entry is None:
        return
    cdata, view_sig, swr, bwd_cache, lease_tokens, unscoped = entry
    if lease_token is not None:
        lease_tokens.discard(lease_token)
    elif unscoped > 0:
        entry[5] = unscoped - 1
    else:
        return
    if lease_tokens or entry[5] > 0:
        return
    _BWD_CU_CACHE.pop(key, None)
    owner_state = _BWD_LIVE_OWNERS.get(cdata)
    if owner_state is not None and owner_state[0] is swr:
        owner_view_keys = owner_state[1]
        if owner_view_keys.get(view_sig) == key:
            owner_view_keys.pop(view_sig, None)
        if not owner_view_keys:
            _evict_bwd_owner_locked(cdata, owner_state)
    if bwd_cache and max_size > 0 and not swr.expired():
        _BWD_RECENT_CACHE[key] = (swr, bwd_cache)
        _BWD_RECENT_CACHE.move_to_end(key)
        while len(_BWD_RECENT_CACHE) > max_size:
            _BWD_RECENT_CACHE.popitem(last=False)


def _release_bwd_unscoped_key(key: tuple[Any, ...] | None) -> None:
    if key is None:
        return
    max_size = _tensor_cache_max_size()
    with _VARLEN_CACHE_LOCK:
        _drain_pending_op_reap_locked()
        _release_bwd_lease_locked(key, None, max_size)


def _apply_lease_release_locked(
    token: object,
    entries: tuple[tuple[str, Any], ...],
    max_size: int,
) -> None:
    for kind, ref in entries:
        if kind == 'cpu':
            _release_cpu_lease_by_id_locked(ref, token)
        else:
            _release_bwd_lease_locked(ref, token, max_size)


def _on_gc_stop(phase: str, _info: dict[str, Any]) -> None:
    if phase != 'stop' or sys.is_finalizing():
        return
    if not (
        _PENDING_OP_REAP
        or _WATCH_OP_TOKENS
        or _PENDING_CPU_TIDS
        or _PENDING_BWD_TIDS
        or _WATCH_CPU_OWNERS
        or _WATCH_BWD_OWNERS
        or _BWD_RECENT_CACHE
    ):
        return
    if not _VARLEN_CACHE_LOCK.acquire(blocking=False):
        return
    try:
        _drain_pending_op_reap_locked()
        _reap_expired_op_tokens_locked(sweep_all_watched=True)
        _reap_expired_cpu_locked(sweep_all_watched=True)
        _reap_expired_bwd_locked(sweep_all_watched=True)
    finally:
        _VARLEN_CACHE_LOCK.release()


gc.callbacks.append(_on_gc_stop)


_VARLEN_TOKEN_DONATED_COMPAT_INSTALLED = False


def _install_varlen_token_compile_compat() -> None:
    """Install compile-time-only PyTorch compatibility shims for FLA custom ops.

    Installed deterministically at `fla.utils.custom_op` module import time on
    PyTorch 2.7+ (checking `sys.modules` first and importing the version's
    AOTAutograd module directly if not yet loaded, independent of whether
    `torch._dynamo` was imported beforehand or whether any op creates
    `empty_dummy` / `varlen_meta_token`), with a lightweight lazy retry from
    `_varlen_meta_token_fake` / `empty_dummy` as a fallback for future PyTorch
    module layouts:

    1. Ensures `torch._functorch.partitioners.cleanup_recompute_tags` marks
       forward `fla::varlen_meta_token` nodes (1-byte host on CPU, 0-element
       device tensor on accelerators) as `CheckpointPolicy.MUST_SAVE` so
       activation checkpointing reuses the exact saved forward token across
       rematerialization and backward.
    2. Wraps `collect_bw_donated_buffer_idxs` (on `jit_compile_runtime_wrappers`
       for PyTorch 2.7 and `graph_compile` for PyTorch 2.15+) to exclude ONLY
       saved backward placeholders whose sole consumers in `bw_module` are
       opaque `torch.ops.fla.*` custom ops (including `fla::varlen_meta_token`,
       GDN/KDA `g_cumsum`/`A`/`Aqk`/`Akk`, HGRN/other recurrent states, and
       `call_contiguous_op`'s `aten.clone` inputs consumed exclusively by
       `fla::*_bwd`). Opaque custom ops cannot donate/reuse input buffers in
       Inductor anyway (0 bytes saved), whereas saved tensors consumed by
       Inductor-lowered ATen ops (such as FLCE's precomputed `dx`/`dw`/`db`
       scaled by `_scale_ce_grad`, and all non-FLA PyTorch ops) intentionally
       remain in `bw_donated_idxs` under PyTorch's standard `donated_buffer`
       and `AOTAutogradCache` contract so default training preserves full
       in-place buffer reuse (workloads that mix `retain_graph=False` and
       `retain_graph=True` on compiled FLCE opt out by setting
       `torch._functorch.config.donated_buffer = False` before first
       compilation in a fresh process with a dedicated
       `TORCHINDUCTOR_CACHE_DIR` — never toggling it on existing compiled
       graphs — matching native PyTorch ops).
    """
    global _VARLEN_TOKEN_DONATED_COMPAT_INSTALLED
    _install_checkpoint_compat()
    if _VARLEN_TOKEN_DONATED_COMPAT_INSTALLED:
        return
    installed_any = False
    target_mod_names = (
        'torch._functorch._aot_autograd.jit_compile_runtime_wrappers',
        'torch._functorch._aot_autograd.graph_compile',
    )
    candidate_mods = [
        mod
        for mod_name in target_mod_names
        if (mod := sys.modules.get(mod_name)) is not None
        and getattr(mod, 'collect_bw_donated_buffer_idxs', None) is not None
    ]
    if not candidate_mods:
        for mod_name in target_mod_names:
            try:
                mod = importlib.import_module(mod_name)
            except Exception:
                continue
            if getattr(mod, 'collect_bw_donated_buffer_idxs', None) is not None:
                candidate_mods.append(mod)
                break
    for mod in candidate_mods:
        orig_fn = getattr(mod, 'collect_bw_donated_buffer_idxs', None)
        if orig_fn is None or getattr(orig_fn, '_fla_varlen_wrapped', False):
            if orig_fn is not None:
                installed_any = True
            continue

        def _make_wrapper(orig: Any) -> Any:
            _passthrough_targets = (
                operator.getitem,
                torch.ops.aten.detach.default,
                torch.ops.aten.alias.default,
            )

            def _is_fla_saved_node(node: Any) -> bool:
                with_effects_op = getattr(torch.ops.higher_order, 'with_effects', None)
                cur = node
                for _ in range(6):
                    target = getattr(cur, 'target', None)
                    if getattr(target, 'namespace', None) == 'fla':
                        return True
                    if target in _passthrough_targets and getattr(cur, 'args', None):
                        cur = cur.args[0]
                        continue
                    if with_effects_op is not None and target is with_effects_op and len(getattr(cur, 'args', ())) >= 2:
                        return getattr(cur.args[1], 'namespace', None) == 'fla'
                    break
                return False

            def _is_opaque_fla_bwd_only_input(bw_ph: Any, fw_node: Any) -> bool:
                with_effects_op = getattr(torch.ops.higher_order, 'with_effects', None)
                users = list(bw_ph.users)
                if not users:
                    return _is_fla_saved_node(fw_node)
                stack = list(users)
                seen: set[Any] = set()
                while stack:
                    user = stack.pop()
                    if user in seen:
                        continue
                    seen.add(user)
                    target = getattr(user, 'target', None)
                    if getattr(target, 'namespace', None) == 'fla':
                        continue
                    if (
                        with_effects_op is not None
                        and target is with_effects_op
                        and len(getattr(user, 'args', ())) >= 2
                        and getattr(user.args[1], 'namespace', None) == 'fla'
                    ):
                        continue
                    if target in _passthrough_targets:
                        sub_users = list(user.users)
                        if sub_users:
                            stack.extend(sub_users)
                            continue
                        if _is_fla_saved_node(fw_node):
                            continue
                    return False
                return True

            @functools.wraps(orig)
            def _fla_collect_bw_donated_buffer_idxs(
                fw_module: Any,
                bw_module: Any,
                fw_metadata: Any,
            ) -> list[int]:
                idxs = orig(fw_module, bw_module, fw_metadata)
                if not idxs:
                    return idxs
                out_nodes = next(reversed(fw_module.graph.find_nodes(op='output'))).args[0]
                saved_nodes = out_nodes[fw_metadata.tensors_saved_for_backwards_slice]
                bw_placeholders = bw_module.graph.find_nodes(op='placeholder')
                num_symints = fw_metadata.num_symints_saved_for_bw or 0
                return [
                    idx
                    for idx in idxs
                    if not (
                        0 <= idx < len(bw_placeholders)
                        and 0 <= (idx - num_symints) < len(saved_nodes)
                        and _is_opaque_fla_bwd_only_input(
                            bw_placeholders[idx],
                            saved_nodes[idx - num_symints],
                        )
                    )
                ]

            _fla_collect_bw_donated_buffer_idxs._fla_varlen_wrapped = True  # type: ignore[attr-defined]
            return _fla_collect_bw_donated_buffer_idxs

        mod.collect_bw_donated_buffer_idxs = _make_wrapper(orig_fn)
        installed_any = True
    if installed_any:
        _VARLEN_TOKEN_DONATED_COMPAT_INSTALLED = True


def _make_varlen_meta_token(cu_seqlens: torch.Tensor) -> tuple[torch.Tensor, _TokenBuf | None]:
    # CPU `cu_seqlens`: a 1-byte host buffer backed by `_TokenBuf` via
    # `torch.frombuffer` gives each token a distinct C++ `StorageImpl` whose
    # `DataPtr` deleter owns the sole reference to `buf`, firing `buf`'s weakref
    # synchronously the instant the final C++ `StorageImpl` reference drops
    # (even with cyclic GC disabled).
    # Non-CPU `cu_seqlens` (CUDA/XPU/NPU/MLU/meta): a 0-element tensor on
    # `cu_seqlens.device` allocates 0 device bytes and keeps a single device in
    # Inductor `GraphLowering` (preserving CUDA Graph capture eligibility),
    # tracked via `StorageWeakRef` so `detach()` / `SavedVariable` preserve
    # token identity across forward -> backward.
    if cu_seqlens.device.type == 'cpu':
        buf = _TokenBuf(1)
        return torch.frombuffer(buf, dtype=torch.int8), buf
    return torch.empty((0,), dtype=torch.int8, device=cu_seqlens.device), None


@torch.library.custom_op("fla::varlen_meta_token", mutates_args=())
def _varlen_meta_token_op(
    cu_seqlens: torch.Tensor,
    cu_seqlens_cpu: torch.Tensor | None = None,
) -> torch.Tensor:
    token, buf = _make_varlen_meta_token(cu_seqlens)
    if _tensor_cache_max_size() > 0:
        cu_key = _cu_identity_key(cu_seqlens, allow_inference=True)
        lease = _VarlenTokenLease() if not torch.is_inference_mode_enabled() else None
        _bind_op_cache(token, _OpCache(), cu_key, lease, owner=buf)
    return token


@_varlen_meta_token_op.register_fake
def _varlen_meta_token_fake(
    cu_seqlens: torch.Tensor,
    cu_seqlens_cpu: torch.Tensor | None = None,
) -> torch.Tensor:
    _install_varlen_token_compile_compat()
    shape = (1,) if cu_seqlens.device.type == 'cpu' else (0,)
    return torch.empty(shape, dtype=torch.int8, device=cu_seqlens.device)


def _cpu_snapshot_eligible(t: torch.Tensor) -> bool:
    if (
        t.device.type != 'cpu'
        or t.is_floating_point()
        or t.is_complex()
        or t.layout != torch.strided
    ):
        return False
    numel = t.numel()
    # Keep SymInt symbolic shapes eligible without adding a Dynamo guard; concrete
    # oversized tensors (`> _CPU_SNAPSHOT_MAX_NUMEL`) fall back to `varlen_meta_token`.
    return not (isinstance(numel, int) and numel > _CPU_SNAPSHOT_MAX_NUMEL)


def varlen_meta_token(
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Return a device-local SSA token for varlen caching and autograd lease scoping, else `None`.

    Returns `None` on dense paths (`cu_seqlens is None`) and on forward-only
    (`no_grad` / `inference_mode`) paths whenever `cu_seqlens` is an eligible CPU
    tensor (`numel <= 65536`) or paired with an eligible `cu_seqlens_cpu` mirror
    (where `_CPU_VARLEN_CACHE` provides zero-sync sharing with zero extra graph
    nodes).

    When autograd is enabled (or on device-only / oversized `cu_seqlens` paths),
    emits `fla::varlen_meta_token` on `cu_seqlens.device` — a 1-byte `_TokenBuf`
    host tensor on CPU, or a 0-element device tensor on accelerators (0 device
    bytes, keeping a single device set in Inductor for CUDA Graph eligibility) —
    so AOTAutograd's joint-graph FX CSE merges stacked layers inside a compiled
    graph while distinct SSA intermediates keep separate tokens (preventing
    Inductor buffer-reuse aliasing). Saving the token in `ctx.save_for_backward`
    ties live varlen metadata leases directly to PyTorch C++ autograd's
    `saved_tensors` `StorageImpl` lifecycle — automatically handling
    forward/backward CSE, activation checkpointing, `retain_graph=True`, dropped
    graphs, mixed outputs, nested `no_grad`/`enable_grad`, storage-preserving
    `saved_tensors_hooks` (`detach()`, or `save_on_cpu()` when both token and
    `cu_seqlens` remain on CPU without reallocation; `save_on_cpu(pin_memory=True)`
    or accelerator offload copies `cu_seqlens` storage and safely falls back to
    `_CPU_VARLEN_CACHE` or recomputation), and fullgraph Compiled Autograd with
    no process-wide AOTAutograd runtime lease hooks and zero donated buffers.

    Compatibility shims:
    - `_install_varlen_token_compile_compat()` (`collect_bw_donated_buffer_idxs`
      excluding ONLY saved backward placeholders whose sole consumers in
      `bw_module` are opaque `torch.ops.fla.*` custom ops — such as
      `fla::varlen_meta_token`, GDN/KDA `g_cumsum`/`A`/`Aqk`/`Akk`, and
      `call_contiguous_op`'s `aten.clone` inputs consumed exclusively by
      `fla::*_bwd` — while preserving Inductor donated-buffer reuse for FLCE's
      precomputed `dx`/`dw`/`db` and all non-FLA ops, plus
      `cleanup_recompute_tags` for `fla::varlen_meta_token`) installs
      deterministically at `fla.utils.custom_op` module import time (with a
      lazy retry from `_varlen_meta_token_fake` / `empty_dummy` if AOTAutograd
      was not yet loaded).
    - `_install_effectful_op_compat()` (`_sink_tokens` impurity,
      `cleanup_recompute_tags` for `with_effects`, and PyTorch-version-adaptive
      `FunctionalTensorMode.__torch_dispatch__` for `inference_mode` views)
      installs when `register_effectful_op()` is invoked during module import.
    """
    if cu_seqlens is None:
        return None
    # `torch.is_grad_enabled()` is False under both `no_grad()` and `inference_mode()`,
    # and unlike `torch.is_inference_mode_enabled()`, Dynamo traces it without graph breaks.
    if not torch.is_grad_enabled():
        if cu_seqlens_cpu is not None and _cpu_snapshot_eligible(cu_seqlens_cpu):
            if cu_seqlens.device.type != 'cpu' or _cpu_snapshot_eligible(cu_seqlens):
                return None
        elif _cpu_snapshot_eligible(cu_seqlens):
            return None
    return _varlen_meta_token_op(cu_seqlens, None)


def pack_process_group(group: Any) -> str | None:
    """Serialize a `torch.distributed.ProcessGroup` into a schema-legal `str | None`."""
    if group is None:
        return None
    name = getattr(group, 'group_name', None)
    if name is not None:
        return name
    key = f"__fla_mock_pg_{id(group)}"
    _MOCK_PG_REGISTRY[key] = group
    return key


def unpack_process_group(group_name: str | None) -> Any:
    """Resolve a serialized process group name back into a `ProcessGroup`."""
    if group_name is None:
        return None
    mock = _MOCK_PG_REGISTRY.get(group_name)
    if mock is not None:
        return mock
    import torch.distributed.distributed_c10d as c10d

    return c10d._resolve_process_group(group_name)


def _opt_int(val: int | bool | None) -> int:
    return -1 if val is None else int(val)


def _unopt_int(val: int) -> int | None:
    return None if val == -1 else val


def _unopt_bool(val: int) -> bool | None:
    return None if val == -1 else bool(val)


def pack_cp_context(
    cp_context: Any,
) -> tuple[str | None, list[int] | None, torch.Tensor | None, torch.Tensor | None]:
    """Serialize a `FLACPContext` into schema-legal custom_op arguments.

    `cu_seqlens` and `cu_seqlens_cpu` are already passed as explicit tensor arguments
    to each op, so only the process group name, scalar metadata, and optional CUDA-graph
    device rank counters need to be carried here.
    """
    if cp_context is None:
        return None, None, None, None
    group_name = pack_process_group(cp_context.group)
    pre_part = cp_context.pre_num_ranks_by_part
    post_part = cp_context.post_num_ranks_by_part
    first_part = cp_context.is_first_by_part
    last_part = cp_context.is_last_by_part
    conv_part = cp_context.pre_num_conv_tokens_by_part
    meta = [
        1 if cp_context.layout == 'zigzag' else 0,
        _opt_int(cp_context.is_first_rank),
        _opt_int(cp_context.is_last_rank),
        _opt_int(cp_context.pre_num_ranks),
        _opt_int(cp_context.post_num_ranks),
        _opt_int(cp_context.conv1d_kernel_size),
        _opt_int(cp_context.pre_num_conv_tokens),
        _opt_int(cp_context.part_len),
        _opt_int(cp_context.front_num_seqs),
        _opt_int(pre_part[0]) if pre_part is not None else -1,
        _opt_int(pre_part[1]) if pre_part is not None else -1,
        _opt_int(post_part[0]) if post_part is not None else -1,
        _opt_int(post_part[1]) if post_part is not None else -1,
        _opt_int(first_part[0]) if first_part is not None else -1,
        _opt_int(first_part[1]) if first_part is not None else -1,
        _opt_int(last_part[0]) if last_part is not None else -1,
        _opt_int(last_part[1]) if last_part is not None else -1,
        _opt_int(conv_part[0]) if conv_part is not None else -1,
        _opt_int(conv_part[1]) if conv_part is not None else -1,
    ]
    return group_name, meta, cp_context.pre_num_ranks_dev, cp_context.post_num_ranks_dev


def unpack_cp_context(
    group_name: str | None,
    meta: Sequence[int] | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    pre_num_ranks_dev: torch.Tensor | None,
    post_num_ranks_dev: torch.Tensor | None,
) -> Any:
    """Reconstruct a `FLACPContext` inside a custom_op from packed arguments."""
    if meta is None:
        return None
    from fla.ops.cp.context import FLACPContext

    return FLACPContext(
        group=unpack_process_group(group_name),
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        layout='zigzag' if meta[0] == 1 else 'contiguous',
        is_first_rank=_unopt_bool(meta[1]),
        is_last_rank=_unopt_bool(meta[2]),
        pre_num_ranks=_unopt_int(meta[3]),
        post_num_ranks=_unopt_int(meta[4]),
        conv1d_kernel_size=_unopt_int(meta[5]),
        pre_num_conv_tokens=_unopt_int(meta[6]),
        part_len=_unopt_int(meta[7]),
        front_num_seqs=_unopt_int(meta[8]),
        pre_num_ranks_by_part=(meta[9], meta[10]) if meta[9] != -1 else None,
        post_num_ranks_by_part=(meta[11], meta[12]) if meta[11] != -1 else None,
        is_first_by_part=(bool(meta[13]), bool(meta[14])) if meta[13] != -1 else None,
        is_last_by_part=(bool(meta[15]), bool(meta[16])) if meta[15] != -1 else None,
        pre_num_conv_tokens_by_part=(meta[17], meta[18]) if meta[17] != -1 else None,
        pre_num_ranks_dev=pre_num_ranks_dev,
        post_num_ranks_dev=post_num_ranks_dev,
    )


def cp_h0_batch_size(group_name: str | None, meta: Sequence[int] | None) -> int:
    """Return the static batch dimension of compressed CP boundary states (`compress_h0`).

    When CP communication is active (`group_name` and `meta` are non-None), `compress_h0`
    keeps 2 states for zigzag layout (one per part) and 1 state for contiguous layout.
    Returns 0 when CP communication is inactive (no `cp_h0` tensor produced).
    """
    if group_name is None or meta is None:
        return 0
    return 2 if meta[0] == 1 else 1


@contextlib.contextmanager
def custom_op_ctx(
    ref: torch.Tensor,
    *,
    disable_autocast: bool = True,
    meta_token: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_cpu: torch.Tensor | None = None,
    for_backward: bool = False,
    save_for_bwd: bool | None = None,
) -> Iterator[None]:
    """Enter the input tensor's device context, optionally disabling autocast, and
    scope `@tensor_cache` lookups to a safe varlen metadata cache.

    Mirrors the runtime behavior of `@input_guard` + `@autocast_custom_fwd` /
    `@autocast_custom_bwd` inside `torch.library.custom_op` implementations.

    When `cu_seqlens` is an eligible CPU tensor (`numel <= 65536`) or paired with
    an eligible `cu_seqlens_cpu`, metadata is shared across stacked training
    layers, forward-only `no_grad`/`inference_mode` layers, and separately
    compiled blocks on the same execution stream via the stream-local,
    content-verified bounded LRU cache (`_CPU_VARLEN_CACHE`, zero device sync,
    immune to Inductor buffer reuse, `Tensor.set_()`, and in-place mutation).
    Only in-flight training forwards (scoped to a saved device-local `meta_token`
    from `varlen_meta_token`, or grad-enabled direct contexts outside
    `inference_mode`) retain entries in `_CPU_VARLEN_LIVE` (globally bounded
    across all storages to `max(1024, FLA_TENSOR_CACHE_SIZE * 256)`, with all
    leases referencing a single canonical snapshot key per unique content via
    lightweight integer entry handles so evicted snapshots are released
    immediately). Each entry's lease is bound to `meta_token`'s `StorageImpl`
    lifetime in PyTorch C++ autograd's `saved_tensors` and retired when the
    owning backward finishes (`retain_graph=False`) or the graph is dropped
    (synchronously on CPU via `_TokenBuf`, and via `StorageWeakRef` on
    accelerators; immune to forward/backward CSE, activation checkpointing,
    `retain_graph=True`, dropped graphs, mixed outputs, nested
    `no_grad`/`enable_grad`, storage-preserving `saved_tensors_hooks` such as
    `detach()`, or `save_on_cpu()` when both token and `cu_seqlens` remain on
    CPU without reallocation, and fullgraph Compiled Autograd), leaving only the
    `FLA_TENSOR_CACHE_SIZE` recent LRU in `_CPU_VARLEN_CACHE`; storage-replacing
    `saved_tensors_hooks` (`clone()`) and `save_on_cpu(pin_memory=True)` /
    accelerator offload retire or bypass the original lease without leaks and
    safely fall back to `_CPU_VARLEN_CACHE` or backward recomputation.
    Forward-only inference stays bounded by `FLA_TENSOR_CACHE_SIZE` with zero
    live-storage retention.

    When `cu_seqlens` is device-only without `cu_seqlens_cpu` (or oversized
    `numel > 65536`), each autograd graph's metadata is strictly scoped to its
    own saved `meta_token` (`_OP_CACHE_STORE`, shared across stacked layers in
    one compiled graph by FX CSE and across checkpoint remat / backward via
    `MUST_SAVE` + `saved_tensors`, with non-empty payloads globally capped in
    `_OP_CACHE_PAYLOAD_LRU` to `max(1024, FLA_TENSOR_CACHE_SIZE * 256)`). New
    forwards never inherit unverified cross-graph metadata from `_BWD_CU_CACHE`
    or `_BWD_RECENT_CACHE`, preventing stale index reuse if a caller mutates a
    shared backing storage and re-wraps it with `Tensor.set_(backing)`. Direct
    non-token callers (`meta_token=None`) continue to use `_BWD_CU_CACHE` for
    forward-to-backward sharing. Exceeding the live payload bound evicts the
    oldest entry and safely rebuilds metadata in backward (which on device-only
    inputs can incur a host synchronization unless `cu_seqlens_cpu` or
    precomputed `chunk_indices` is passed). For zero-sync sharing across stacked
    inference layers or separately compiled blocks on accelerators, pass
    `cu_seqlens_cpu` or precomputed `chunk_indices`. Dense ops receive a fresh
    per-invocation cache isolated from Inductor buffer reuse.
    """
    with contextlib.ExitStack() as stack:
        stack.enter_context(custom_device_ctx(ref.device.index))
        device_type = ref.device.type
        if disable_autocast and device_type != 'meta':
            stack.enter_context(torch.amp.autocast(device_type=device_type, enabled=False))

        token_op_cache: dict[Any, Any] | None = None
        token_cu_verified = False
        token_lease: _VarlenTokenLease | None = None
        if meta_token is not None:
            token_op_cache, token_cu_verified, token_lease = _lookup_op_cache(
                meta_token,
                cu_seqlens,
                ref_device=ref.device,
            )

        if for_backward or torch.is_inference_mode_enabled():
            track_live = False
        elif token_lease is not None:
            track_live = bool(save_for_bwd) if save_for_bwd is not None else True
        else:
            track_live = torch.is_grad_enabled() and (save_for_bwd is not False)

        active_lease = token_lease if track_live else None

        op_cache: dict[Any, Any] | None = None
        verified_cu: torch.Tensor | None = None
        verified_cu_cpu: torch.Tensor | None = None
        publish_cu: torch.Tensor | None = None
        track_token_payload = False
        release_cpu_unscoped_key: tuple[Any, ...] | None = None
        release_bwd_unscoped_key: tuple[Any, ...] | None = None

        if cu_seqlens is not None:
            op_cache, cpu_key = _get_cpu_varlen_cache_with_key(
                cu_seqlens,
                cu_seqlens_cpu,
                track_live=track_live,
                lease=active_lease,
                ref_device=ref.device,
            )
            if op_cache is not None:
                _detach_stale_bwd_tid_if_swapped(cu_seqlens)
                verified_cu = cu_seqlens
                verified_cu_cpu = cu_seqlens_cpu
                if for_backward and meta_token is None:
                    release_cpu_unscoped_key = cpu_key
            elif meta_token is not None:
                # Device-only (without `cu_seqlens_cpu`) or oversized `cu_seqlens`:
                # strictly bind metadata to this graph's saved `meta_token` so
                # unverified cross-graph storage reuse (e.g. `set_(backing)` after
                # mutating `backing`) can never alias stale schedules.
                if token_op_cache is not None and token_cu_verified:
                    op_cache = token_op_cache
                    verified_cu = cu_seqlens
                    track_token_payload = True
                else:
                    op_cache = _OpCache()
                    verified_cu = cu_seqlens
            elif for_backward:
                op_cache, bwd_key = _lookup_bwd_cu_cache_with_key(
                    cu_seqlens,
                    ref_device=ref.device,
                )
                if op_cache is not None:
                    verified_cu = cu_seqlens
                release_bwd_unscoped_key = bwd_key
            else:
                op_cache = _OpCache()
                verified_cu = cu_seqlens
                if track_live:
                    publish_cu = cu_seqlens
        elif meta_token is not None:
            op_cache = token_op_cache

        if op_cache is None:
            op_cache = _OpCache()
        stack.enter_context(
            _enter_op_cache(op_cache, verified_cu=verified_cu, verified_cu_cpu=verified_cu_cpu)
        )
        try:
            yield
        finally:
            _prune_expired_op_cache(op_cache)
            if track_token_payload and meta_token is not None and op_cache:
                _track_token_payload(meta_token, op_cache)
            if publish_cu is not None:
                _publish_bwd_cu_cache(
                    publish_cu,
                    op_cache,
                    lease=active_lease,
                    ref_device=ref.device,
                )
            if release_cpu_unscoped_key is not None:
                _release_cpu_unscoped_key(release_cpu_unscoped_key)
            if release_bwd_unscoped_key is not None:
                _release_bwd_unscoped_key(release_bwd_unscoped_key)


_INFERENCE_MODE_EFFECTS_COMPAT_INSTALLED = False
_CHECKPOINT_EFFECTS_COMPAT_INSTALLED = False


def _install_checkpoint_compat() -> None:
    """Wrap `torch._functorch.partitioners.cleanup_recompute_tags` idempotently.

    1. Marks forward `higher_order.with_effects` nodes (and any recomputable
       `operator.getitem` users) as `CheckpointPolicy.MUST_SAVE` so activation
       checkpointing (`torch.utils.checkpoint.checkpoint`) saves distributed
       collective outputs rather than rematerializing forward collectives in
       backward (which would duplicate collectives and cut the forward input
       token into `saved_values`, breaking AOTAutograd `unlift_tokens`). Note:
       this preserves the full output tuple of an effectful custom op across
       checkpoint boundaries; separating pure recomputable work from the
       collective boundary is required if you need lower saved activation memory.
    2. Marks forward `fla::varlen_meta_token` nodes (1-byte host on CPU,
       0-element device tensor on accelerators) as `CheckpointPolicy.MUST_SAVE`
       so checkpoint rematerialization and backward reuse the exact same saved
       forward token (0 metadata rebuilds and exact `saved_tensors`-scoped lease
       release).
    """
    global _CHECKPOINT_EFFECTS_COMPAT_INSTALLED
    if _CHECKPOINT_EFFECTS_COMPAT_INSTALLED:
        return
    try:
        import torch._functorch.partitioners as _part
        from torch.utils.checkpoint import CheckpointPolicy as _CheckpointPolicy

        _orig_cleanup = _part.cleanup_recompute_tags
        if getattr(_orig_cleanup, '_fla_ckpt_wrapped', False):
            _CHECKPOINT_EFFECTS_COMPAT_INSTALLED = True
            return

        @functools.wraps(_orig_cleanup)
        def _fla_cleanup_recompute_tags(joint_module: Any, *args: Any, **kwargs: Any) -> Any:
            joint_module = _orig_cleanup(joint_module, *args, **kwargs)
            tok_op = torch.ops.fla.varlen_meta_token.default
            for node in joint_module.graph.nodes:
                if _part._has_tag_is_backward(node):
                    continue
                if node.target is tok_op:
                    if _part.must_recompute(node):
                        node.meta["recompute"] = _CheckpointPolicy.MUST_SAVE
                    continue
                if _part.is_with_effects(node):
                    if _part.must_recompute(node):
                        node.meta["recompute"] = _CheckpointPolicy.MUST_SAVE
                    for user in node.users:
                        if (
                            user.target is operator.getitem
                            and not _part._has_tag_is_backward(user)
                            and _part.must_recompute(user)
                        ):
                            user.meta["recompute"] = _CheckpointPolicy.MUST_SAVE
            return joint_module

        _fla_cleanup_recompute_tags._fla_ckpt_wrapped = True  # type: ignore[attr-defined]
        _part.cleanup_recompute_tags = _fla_cleanup_recompute_tags
        _CHECKPOINT_EFFECTS_COMPAT_INSTALLED = True
    except Exception:
        pass


def _install_effectful_op_compat() -> None:
    """Install idempotent PyTorch 2.7+ compatibility shims for effectful custom ops:

    1. Mark `prims._sink_tokens.default` (and NOT `higher_order.with_effects`)
       as impure in `torch.fx.node._side_effectful_functions` so Inductor's FX
       `eliminate_dead_code()` preserves inference-only collective chains via
       the terminal `_sink_tokens` node without blocking dead-code elimination
       of unreachable `with_effects` nodes inside `bwd_graph`.
    2. Install `_install_checkpoint_compat()` so forward `with_effects` nodes
       (and their `operator.getitem` users) are saved rather than recomputed
       under activation checkpointing.
    3. Register base `FunctionalTensor` outputs returned by `handle_effects`
       into the active `FunctionalTensorMode._storage_to_base` under
       `torch.inference_mode()` (in PyTorch 2.7, `handle_effects` wraps outputs
       with a throwaway `PythonFunctionalizeAPI()` mode, causing subsequent
       view ops like `unbind` / slicing / indexing on effectful outputs to
       raise `KeyError` on `_storage_to_base`).
    """
    global _INFERENCE_MODE_EFFECTS_COMPAT_INSTALLED
    try:
        import torch.fx.node as _fx_node
        _fx_node._side_effectful_functions.add(torch.ops.prims._sink_tokens.default)
    except Exception:
        pass

    _install_checkpoint_compat()

    if _INFERENCE_MODE_EFFECTS_COMPAT_INSTALLED:
        return
    try:
        import torch._subclasses.functional_tensor as _ft
        from torch._higher_order_ops.effects import has_effects as _has_effects
        from torch.utils import _pytree as _pytree

        _orig_dispatch = _ft.FunctionalTensorMode.__torch_dispatch__
        if getattr(_orig_dispatch, '_fla_ftm_wrapped', False):
            _INFERENCE_MODE_EFFECTS_COMPAT_INSTALLED = True
            return

        _sig = inspect.signature(_has_effects)
        _pos_params = sum(
            1
            for p in _sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        )
        _has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in _sig.parameters.values())
        if _pos_params == 1 and not _has_varargs:
            def _check_has_effects(func: Any, _args: Any, _kwargs: Any) -> bool:
                return bool(_has_effects(func))
        else:
            def _check_has_effects(func: Any, args: Any, kwargs: Any) -> bool:
                return bool(_has_effects(func, args, kwargs))

        @functools.wraps(_orig_dispatch)
        def _fla_ftm_dispatch(self, func, types, args=(), kwargs=None):
            res = _orig_dispatch(self, func, types, args, kwargs)
            if (
                not self.export
                and torch.is_inference_mode_enabled()
                and hasattr(self, "_storage_to_base")
                and _check_has_effects(func, args, kwargs or {})
            ):
                def _register_base(t: Any) -> None:
                    if isinstance(t, _ft.FunctionalTensor) and t.is_base_tensor():
                        st = t.elem.untyped_storage()
                        if st not in self._storage_to_base:
                            self._storage_to_base[st] = t

                _pytree.tree_map_only(_ft.FunctionalTensor, _register_base, res)
            return res

        _fla_ftm_dispatch._fla_ftm_wrapped = True  # type: ignore[attr-defined]
        _ft.FunctionalTensorMode.__torch_dispatch__ = _fla_ftm_dispatch
        _INFERENCE_MODE_EFFECTS_COMPAT_INSTALLED = True
    except Exception:
        pass


def register_effectful_op(op: Any) -> None:
    """Mark a custom op as having ordered side effects (e.g. distributed collectives).

    Prevents AOTAutograd / Inductor dead-code elimination and CSE from dropping
    or merging collective ops across ranks (including inference-only lowering
    and `torch.inference_mode()` views on PyTorch 2.7).
    """
    overload = getattr(op, '_opoverload', op)
    try:
        from torch._higher_order_ops.effects import _EffectType, _register_effectful_op
        _register_effectful_op(overload, _EffectType.ORDERED)
    except Exception:
        pass
    try:
        import torch.fx.node
        torch.fx.node.has_side_effect(overload)
    except Exception:
        pass
    _install_effectful_op_compat()


def _make_contiguous_one(x: torch.Tensor | None) -> torch.Tensor | None:
    if x is None:
        return None
    y = x.contiguous()
    if y is not x:
        _note_verified_cu_contig(x, y)
    return y


def make_contiguous(*xs: torch.Tensor | None) -> Any:
    """Return contiguous tensor(s) when non-None, else `None`."""
    if len(xs) == 1:
        return _make_contiguous_one(xs[0])
    return tuple(_make_contiguous_one(x) for x in xs)


def call_contiguous_op(op: Any, *args: Any) -> Any:
    """Invoke a `custom_op` with floating-point/complex tensor inputs made contiguous up front.

    Mirroring `@input_guard` on eager `torch.autograd.Function.forward`, making
    non-contiguous activation/parameter inputs (e.g. `qkv.unbind()`) contiguous
    before calling the `custom_op` ensures `setup_context` saves contiguous data
    tensors so the backward pass incurs zero redundant copies. Integer/boolean
    metadata tensors (`cu_seqlens`, `cu_seqlens_cpu`, `chunk_indices`, etc.) are
    left untouched so `ctx.save_for_backward` saves the original graph input
    rather than a newly materialized FX intermediate (preventing AOTAutograd
    donated buffers on non-contiguous metadata); concrete ops make metadata
    contiguous internally via `make_contiguous`.
    """
    return op(*(
        a.contiguous() if (isinstance(a, torch.Tensor) and (a.is_floating_point() or a.is_complex())) else a
        for a in args
    ))


def empty_dummy(ref: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Return a freshly allocated 0-element non-aliasing placeholder tensor."""
    if not _VARLEN_TOKEN_DONATED_COMPAT_INSTALLED and _is_fake_tensor(ref):
        _install_varlen_token_compile_compat()
    return ref.new_empty((0,), dtype=dtype if dtype is not None else ref.dtype)


def needs_backward(*tensors: torch.Tensor | None) -> bool:
    """Whether autograd may later run a backward pass for any of the given tensors."""
    if not torch.is_grad_enabled():
        return False
    return any(isinstance(t, torch.Tensor) and t.requires_grad for t in tensors)


def varlen_nt_max(T: int, chunk_size: int, cu_seqlens: torch.Tensor) -> int:
    """Tight upper bound on the varlen chunk count: `ceil(T / chunk_size) + N - 1`.

    For any sequence lengths summing to `T` across `N = cu_seqlens.shape[0] - 1`
    segments, `sum(ceil(len_i / chunk_size)) <= ceil(T / chunk_size) + N - 1`.
    Using this static upper bound for internal backward-only state tensors avoids
    data-dependent `new_dynamic_size()` outputs under `torch.compile(fullgraph=True)`.
    """
    return (T + chunk_size - 1) // chunk_size + cu_seqlens.shape[0] - 2


def pad_varlen_h(h: torch.Tensor, nt_max: int) -> torch.Tensor:
    """Pad dim 1 of an internal varlen state tensor `(B, NT, ...)` up to `nt_max`."""
    nt = h.shape[1]
    if nt == nt_max:
        return h
    out = h.new_empty((h.shape[0], nt_max, *h.shape[2:]))
    out[:, :nt].copy_(h)
    return out


def unpad_varlen_h(h: torch.Tensor | None, chunk_indices: torch.Tensor | None) -> torch.Tensor | None:
    """Zero-copy slice of an upper-bound-padded varlen state tensor back to `len(chunk_indices)`."""
    if h is None or chunk_indices is None:
        return h
    nt = chunk_indices.shape[0]
    if h.shape[1] == nt:
        return h
    return h[:, :nt].contiguous()


_install_varlen_token_compile_compat()


__all__ = [
    'call_contiguous_op',
    'cp_h0_batch_size',
    'custom_op_ctx',
    'empty_dummy',
    'make_contiguous',
    'needs_backward',
    'pack_cp_context',
    'pack_process_group',
    'pad_varlen_h',
    'register_effectful_op',
    'unpack_cp_context',
    'unpack_process_group',
    'unpad_varlen_h',
    'varlen_nt_max',
]
