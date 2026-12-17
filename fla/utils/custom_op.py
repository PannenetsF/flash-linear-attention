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
# (`acquire(blocking=False)` or lock-free pending sets), making cyclic-GC
# deadlocks and same-thread reentrant dict corruption impossible.
_VARLEN_CACHE_LOCK = threading.Lock()
_PENDING_OP_REAP: list[tuple[int, weakref.ReferenceType[torch.Tensor]]] = []
_PENDING_CPU_REAP: set[int] = set()
_PENDING_BWD_REAP: set[int] = set()

# SSA-scoped metadata cache store keyed by `id(meta_token)` and guarded by
# weakrefs so entries are reclaimed automatically as soon as `meta_token` dies.
# Each entry also stores `_cu_identity_key(cu_seqlens)` so `custom_op_ctx` can
# verify identity even under `torch.inference_mode()` where `_version` is absent.
_OP_CACHE_STORE: dict[
    int,
    tuple[weakref.ReferenceType[torch.Tensor], dict[Any, Any], tuple[Any, ...] | None],
] = {}

# Content-verified caches for CPU `cu_seqlens` and CUDA `cu_seqlens` paired with
# `cu_seqlens_cpu`:
# - `_CPU_VARLEN_CACHE`: recent bounded LRU (`<= FLA_TENSOR_CACHE_SIZE`), holds no
#   references to input tensors so short-lived contiguous temps still share across
#   stacked inference layers and separately compiled blocks.
# - `_CPU_VARLEN_LIVE` + `_CPU_LIVE_OWNERS`: C++ `StorageWeakRef`-backed live
#   tracking keyed by `storage._cdata` (immune to temporary view destruction and
#   Python `UntypedStorage` wrapper collection under `torch.compile` + GC).
#   Immediately retires superseded keys when a tensor is mutated in place.
_CPU_VARLEN_CACHE: OrderedDict[tuple[Any, ...], dict[Any, Any]] = OrderedDict()
_CPU_VARLEN_LIVE: dict[
    tuple[Any, ...],
    tuple[dict[Any, Any], dict[tuple[int, tuple[Any, ...]], _StorageWeakRef]],
] = {}
_CPU_LIVE_OWNERS: dict[
    int,
    tuple[
        _StorageWeakRef,
        OrderedDict[tuple[Any, ...], tuple[tuple[Any, ...], dict[Any, Any]]],
        dict[int, weakref.ReferenceType[torch.Tensor]],
    ],
] = {}

# Backward-only cache for device-only `cu_seqlens` (without `cu_seqlens_cpu`) and
# oversized CPU `cu_seqlens` (> `_CPU_SNAPSHOT_MAX_NUMEL`), populated by forward and
# read exclusively by `for_backward=True` so backward hits its paired forward's cache
# without saving `meta_token` in `ctx.save_for_backward` (preventing AOTAutograd
# donated buffers on implicit-index varlen ops). `_BWD_LIVE_OWNERS` tracks lifetime
# on the underlying C++ `c10::StorageImpl` via `StorageWeakRef` (surviving temporary
# views like `cu.view(-1)`, C++ AOTAutograd `SavedVariable`s, and Python
# `UntypedStorage` wrapper GC) with zero `weakref.finalize` objects.
_BWD_CU_CACHE: OrderedDict[
    tuple[Any, ...],
    tuple[int, tuple[Any, ...], _StorageWeakRef, dict[Any, Any]],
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


def _cu_identity_key(cu: torch.Tensor, *, allow_inference: bool) -> tuple[Any, ...] | None:
    if (
        (not allow_inference and cu.is_inference())
        or _is_fake_tensor(cu)
        or cu.layout != torch.strided
        or cu.device.type == 'meta'
    ):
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
        cu.dtype,
        tuple(cu.shape),
        tuple(cu.stride()),
        cu.storage_offset(),
        version,
    )


def _drain_pending_op_reap_locked() -> None:
    if not _PENDING_OP_REAP:
        return
    pending = tuple(_PENDING_OP_REAP)
    _PENDING_OP_REAP.clear()
    for tid, expected_ref in pending:
        entry = _OP_CACHE_STORE.get(tid)
        if entry is not None and entry[0] is expected_ref:
            _OP_CACHE_STORE.pop(tid, None)


def _evict_op_cache(tid: int, expected_ref: weakref.ReferenceType[torch.Tensor]) -> None:
    if _VARLEN_CACHE_LOCK.acquire(blocking=False):
        try:
            entry = _OP_CACHE_STORE.get(tid)
            if entry is not None and entry[0] is expected_ref:
                _OP_CACHE_STORE.pop(tid, None)
        finally:
            _VARLEN_CACHE_LOCK.release()
    else:
        _PENDING_OP_REAP.append((tid, expected_ref))


def _bind_op_cache(
    token: torch.Tensor,
    op_cache: dict[Any, Any],
    cu_key: tuple[Any, ...] | None = None,
) -> None:
    tid = id(token)
    ref = weakref.ref(token, functools.partial(_evict_op_cache, tid))
    with _VARLEN_CACHE_LOCK:
        _drain_pending_op_reap_locked()
        _OP_CACHE_STORE[tid] = (ref, op_cache, cu_key)


def _lookup_op_cache(
    token: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None = None,
) -> tuple[dict[Any, Any] | None, bool]:
    if token is None or _tensor_cache_max_size() <= 0:
        return None, False
    with _VARLEN_CACHE_LOCK:
        _drain_pending_op_reap_locked()
        entry = _OP_CACHE_STORE.get(id(token))
        if entry is None or entry[0]() is not token:
            return None, False
        _, op_cache, expected_cu_key = entry
    if cu_seqlens is None or expected_cu_key is None:
        return op_cache, False
    actual_cu_key = _cu_identity_key(cu_seqlens, allow_inference=True)
    if actual_cu_key != expected_cu_key:
        return None, False
    return op_cache, True


def _cpu_varlen_key(
    cu_seqlens: torch.Tensor,
    cu_seqlens_cpu: torch.Tensor | None,
) -> tuple[Any, ...] | None:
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
                cu_seqlens.dtype,
                tuple(cu_seqlens.shape),
                snap,
                cu_seqlens_cpu.dtype,
                tuple(cu_seqlens_cpu.shape),
                cpu_snap,
            )
        return (cu_seqlens.device, cu_seqlens.dtype, tuple(cu_seqlens.shape), snap)
    if cu_seqlens_cpu is not None:
        cpu_snap = _cpu_int_tensor_snapshot(cu_seqlens_cpu)
        if cpu_snap is None:
            return None
        return (
            cu_seqlens.device,
            cu_seqlens.dtype,
            tuple(cu_seqlens.shape),
            cu_seqlens_cpu.dtype,
            tuple(cu_seqlens_cpu.shape),
            cpu_snap,
        )
    return None


def _cpu_view_sig(cu: torch.Tensor) -> tuple[Any, ...]:
    return (
        cu.device,
        cu.dtype,
        tuple(cu.shape),
        tuple(cu.stride()),
        cu.storage_offset(),
    )


def _mark_cpu_reap(cdata: int, _dead_ref: Any) -> None:
    _PENDING_CPU_REAP.add(cdata)


def _mark_bwd_reap(cdata: int, _dead_ref: Any) -> None:
    _PENDING_BWD_REAP.add(cdata)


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
        _CPU_VARLEN_LIVE.pop(key, None)


def _attach_cpu_live_owner_locked(
    key: tuple[Any, ...],
    cache: dict[Any, Any],
    owner_tag: tuple[int, tuple[Any, ...]],
    swr: _StorageWeakRef,
) -> None:
    entry = _CPU_VARLEN_LIVE.get(key)
    if entry is None or entry[0] is not cache:
        owners: dict[tuple[int, tuple[Any, ...]], _StorageWeakRef] = {owner_tag: swr}
        _CPU_VARLEN_LIVE[key] = (cache, owners)
    else:
        entry[1][owner_tag] = swr


def _reap_expired_cpu_locked() -> None:
    if not _PENDING_CPU_REAP:
        return
    pending = tuple(_PENDING_CPU_REAP)
    _PENDING_CPU_REAP.clear()
    still_watch: list[int] = []
    for cdata in pending:
        owner_state = _CPU_LIVE_OWNERS.get(cdata)
        if owner_state is None:
            continue
        swr, view_entries, tensor_wrefs = owner_state
        if swr.expired():
            _CPU_LIVE_OWNERS.pop(cdata, None)
            for view_sig, (key, cache) in tuple(view_entries.items()):
                _detach_cpu_live_owner_locked(key, cache, (cdata, view_sig), swr)
            continue
        for tid in [tid for tid, w in tensor_wrefs.items() if w() is None]:
            tensor_wrefs.pop(tid, None)
        if not tensor_wrefs:
            still_watch.append(cdata)
    if still_watch:
        _PENDING_CPU_REAP.update(still_watch)


def _update_cpu_live_view_locked(
    cdata: int,
    view_sig: tuple[Any, ...],
    key: tuple[Any, ...],
    cache: dict[Any, Any],
    swr: _StorageWeakRef,
    view_entries: OrderedDict[tuple[Any, ...], tuple[tuple[Any, ...], dict[Any, Any]]],
    *,
    track_live: bool,
    view_limit: int,
) -> None:
    owner_tag = (cdata, view_sig)
    prev = view_entries.get(view_sig)
    if prev is not None:
        old_key, old_cache = prev
        if old_key == key and old_cache is cache:
            view_entries.move_to_end(view_sig)
            return
        _detach_cpu_live_owner_locked(old_key, old_cache, owner_tag, swr)
        if not track_live:
            view_entries.pop(view_sig, None)
            if not view_entries:
                owner_state = _CPU_LIVE_OWNERS.get(cdata)
                if owner_state is not None and owner_state[0] is swr:
                    _CPU_LIVE_OWNERS.pop(cdata, None)
                    _PENDING_CPU_REAP.discard(cdata)
            return

    if not track_live:
        return

    _attach_cpu_live_owner_locked(key, cache, owner_tag, swr)
    view_entries[view_sig] = (key, cache)
    view_entries.move_to_end(view_sig)
    while len(view_entries) > view_limit:
        ev_view_sig, (ev_key, ev_cache) = view_entries.popitem(last=False)
        _detach_cpu_live_owner_locked(ev_key, ev_cache, (cdata, ev_view_sig), swr)


def _get_cpu_varlen_cache(
    cu_seqlens: torch.Tensor,
    cu_seqlens_cpu: torch.Tensor | None,
    *,
    track_live: bool = True,
) -> dict[Any, Any] | None:
    max_size = _tensor_cache_max_size()
    if max_size <= 0:
        return None
    key = _cpu_varlen_key(cu_seqlens, cu_seqlens_cpu)
    if key is None:
        return None
    view_limit = max(64, max_size * 16)

    storage: torch.UntypedStorage | None = None
    view_sig: tuple[Any, ...] | None = None
    cdata = 0
    if not _is_fake_tensor(cu_seqlens) and cu_seqlens.layout == torch.strided:
        try:
            storage = cu_seqlens.untyped_storage()
            cdata = storage._cdata
            view_sig = _cpu_view_sig(cu_seqlens)
        except (RuntimeError, NotImplementedError):
            storage = None

    tid = id(cu_seqlens)
    need_registration = False
    with _VARLEN_CACHE_LOCK:
        _reap_expired_cpu_locked()
        cache = _CPU_VARLEN_CACHE.get(key)
        live_entry = _CPU_VARLEN_LIVE.get(key)
        if cache is None:
            cache = live_entry[0] if live_entry is not None else _OpCache()
            _CPU_VARLEN_CACHE[key] = cache
        else:
            _CPU_VARLEN_CACHE.move_to_end(key)
        while len(_CPU_VARLEN_CACHE) > max_size:
            _CPU_VARLEN_CACHE.popitem(last=False)

        if storage is not None and view_sig is not None:
            owner_state = _CPU_LIVE_OWNERS.get(cdata)
            if owner_state is not None and not owner_state[0].expired():
                swr, view_entries, tensor_wrefs = owner_state
                _update_cpu_live_view_locked(
                    cdata,
                    view_sig,
                    key,
                    cache,
                    swr,
                    view_entries,
                    track_live=track_live,
                    view_limit=view_limit,
                )
                if track_live:
                    existing_tw = tensor_wrefs.get(tid)
                    if existing_tw is None or existing_tw() is not cu_seqlens:
                        need_registration = True
            else:
                if owner_state is not None:
                    old_swr, old_views, _ = owner_state
                    _CPU_LIVE_OWNERS.pop(cdata, None)
                    for old_vs, (old_k, old_c) in tuple(old_views.items()):
                        _detach_cpu_live_owner_locked(old_k, old_c, (cdata, old_vs), old_swr)
                need_registration = track_live

    if need_registration and storage is not None and view_sig is not None:
        # Allocate weakref & StorageWeakRef outside `_VARLEN_CACHE_LOCK`.
        try:
            tensor_wref = weakref.ref(cu_seqlens, functools.partial(_mark_cpu_reap, cdata))
            new_swr = _StorageWeakRef(storage)
        except (RuntimeError, NotImplementedError, TypeError):
            return cache
        with _VARLEN_CACHE_LOCK:
            live_entry = _CPU_VARLEN_LIVE.get(key)
            if live_entry is not None:
                cache = live_entry[0]
                _CPU_VARLEN_CACHE[key] = cache
                _CPU_VARLEN_CACHE.move_to_end(key)
                while len(_CPU_VARLEN_CACHE) > max_size:
                    _CPU_VARLEN_CACHE.popitem(last=False)
            owner_state = _CPU_LIVE_OWNERS.get(cdata)
            if owner_state is not None and not owner_state[0].expired():
                swr, view_entries, tensor_wrefs = owner_state
            else:
                if owner_state is not None:
                    old_swr, old_views, _ = owner_state
                    _CPU_LIVE_OWNERS.pop(cdata, None)
                    for old_vs, (old_k, old_c) in tuple(old_views.items()):
                        _detach_cpu_live_owner_locked(old_k, old_c, (cdata, old_vs), old_swr)
                swr = new_swr
                view_entries = OrderedDict()
                tensor_wrefs = {}
                _CPU_LIVE_OWNERS[cdata] = (swr, view_entries, tensor_wrefs)
            for dead_tid in [k for k, w in tensor_wrefs.items() if w() is None]:
                tensor_wrefs.pop(dead_tid, None)
            tensor_wrefs[tid] = tensor_wref
            _update_cpu_live_view_locked(
                cdata,
                view_sig,
                key,
                cache,
                swr,
                view_entries,
                track_live=True,
                view_limit=view_limit,
            )

    return cache


def _cu_storage_key(cu: torch.Tensor) -> tuple[Any, ...] | None:
    return _cu_identity_key(cu, allow_inference=False)


def _reap_expired_bwd_locked() -> None:
    if not _PENDING_BWD_REAP:
        return
    pending = tuple(_PENDING_BWD_REAP)
    _PENDING_BWD_REAP.clear()
    still_watch: list[int] = []
    for cdata in pending:
        owner_state = _BWD_LIVE_OWNERS.get(cdata)
        if owner_state is None:
            continue
        swr, view_keys, tensor_wrefs = owner_state
        if swr.expired():
            _BWD_LIVE_OWNERS.pop(cdata, None)
            for key in tuple(view_keys.values()):
                entry = _BWD_CU_CACHE.get(key)
                if entry is not None and entry[0] == cdata and entry[2] is swr:
                    _BWD_CU_CACHE.pop(key, None)
            continue
        for tid in [tid for tid, w in tensor_wrefs.items() if w() is None]:
            tensor_wrefs.pop(tid, None)
        if not tensor_wrefs:
            still_watch.append(cdata)
    if still_watch:
        _PENDING_BWD_REAP.update(still_watch)


def _insert_bwd_entry_locked(
    cdata: int,
    view_sig: tuple[Any, ...],
    key: tuple[Any, ...],
    swr: _StorageWeakRef,
    view_keys: dict[tuple[Any, ...], tuple[Any, ...]],
    op_cache: dict[Any, Any],
    bwd_limit: int,
) -> None:
    prev_key = view_keys.get(view_sig)
    if prev_key is not None and prev_key != key:
        prev_entry = _BWD_CU_CACHE.get(prev_key)
        if prev_entry is not None and prev_entry[0] == cdata and prev_entry[2] is swr:
            _BWD_CU_CACHE.pop(prev_key, None)
    view_keys[view_sig] = key
    _BWD_CU_CACHE[key] = (cdata, view_sig, swr, op_cache)
    _BWD_CU_CACHE.move_to_end(key)

    while len(_BWD_CU_CACHE) > bwd_limit:
        evicted_key, (ev_cdata, ev_view_sig, ev_swr, _) = _BWD_CU_CACHE.popitem(last=False)
        ev_owner = _BWD_LIVE_OWNERS.get(ev_cdata)
        if ev_owner is not None and ev_owner[0] is ev_swr:
            ev_view_keys = ev_owner[1]
            if ev_view_keys.get(ev_view_sig) == evicted_key:
                ev_view_keys.pop(ev_view_sig, None)
            if not ev_view_keys:
                _BWD_LIVE_OWNERS.pop(ev_cdata, None)
                _PENDING_BWD_REAP.discard(ev_cdata)


def _publish_bwd_cu_cache(cu: torch.Tensor, op_cache: dict[Any, Any]) -> None:
    max_size = _tensor_cache_max_size()
    if max_size <= 0 or not op_cache:
        return
    key = _cu_storage_key(cu)
    if key is None:
        return
    try:
        storage = cu.untyped_storage()
    except (RuntimeError, NotImplementedError):
        return
    cdata = key[0]
    view_sig = key[1:7]
    tid = id(cu)
    bwd_limit = max(64, max_size * 16)

    need_registration = False
    with _VARLEN_CACHE_LOCK:
        _reap_expired_bwd_locked()
        owner_state = _BWD_LIVE_OWNERS.get(cdata)
        if owner_state is not None and not owner_state[0].expired():
            swr, view_keys, tensor_wrefs = owner_state
            _insert_bwd_entry_locked(cdata, view_sig, key, swr, view_keys, op_cache, bwd_limit)
            existing_tw = tensor_wrefs.get(tid)
            if existing_tw is None or existing_tw() is not cu:
                need_registration = True
            else:
                return
        else:
            need_registration = True

    if not need_registration:
        return

    # Allocate weakref & StorageWeakRef outside `_VARLEN_CACHE_LOCK`.
    try:
        tensor_wref = weakref.ref(cu, functools.partial(_mark_bwd_reap, cdata))
        new_swr = _StorageWeakRef(storage)
    except (RuntimeError, NotImplementedError, TypeError):
        return

    with _VARLEN_CACHE_LOCK:
        owner_state = _BWD_LIVE_OWNERS.get(cdata)
        if owner_state is not None and not owner_state[0].expired():
            swr, view_keys, tensor_wrefs = owner_state
        else:
            if owner_state is not None:
                old_swr, old_view_keys, _ = owner_state
                _BWD_LIVE_OWNERS.pop(cdata, None)
                for old_key in tuple(old_view_keys.values()):
                    old_entry = _BWD_CU_CACHE.get(old_key)
                    if old_entry is not None and old_entry[0] == cdata and old_entry[2] is old_swr:
                        _BWD_CU_CACHE.pop(old_key, None)
            swr = new_swr
            view_keys = {}
            tensor_wrefs = {}
            _BWD_LIVE_OWNERS[cdata] = (swr, view_keys, tensor_wrefs)
        for dead_tid in [k for k, w in tensor_wrefs.items() if w() is None]:
            tensor_wrefs.pop(dead_tid, None)
        tensor_wrefs[tid] = tensor_wref
        _insert_bwd_entry_locked(cdata, view_sig, key, swr, view_keys, op_cache, bwd_limit)


def _lookup_bwd_cu_cache(cu: torch.Tensor) -> dict[Any, Any] | None:
    if _tensor_cache_max_size() <= 0:
        return None
    key = _cu_storage_key(cu)
    if key is None:
        return None
    with _VARLEN_CACHE_LOCK:
        _reap_expired_bwd_locked()
        entry = _BWD_CU_CACHE.get(key)
        if entry is None:
            return None
        cdata, view_sig, swr, op_cache = entry
        if not swr.expired():
            _BWD_CU_CACHE.move_to_end(key)
            return op_cache
        _BWD_CU_CACHE.pop(key, None)
        owner_state = _BWD_LIVE_OWNERS.get(cdata)
        if owner_state is not None and owner_state[0] is swr:
            owner_view_keys = owner_state[1]
            if owner_view_keys.get(view_sig) == key:
                owner_view_keys.pop(view_sig, None)
            if not owner_view_keys:
                _BWD_LIVE_OWNERS.pop(cdata, None)
                _PENDING_BWD_REAP.discard(cdata)
    return None


def _on_gc_stop(phase: str, _info: dict[str, Any]) -> None:
    if phase != 'stop' or sys.is_finalizing():
        return
    if not _PENDING_OP_REAP and not _PENDING_CPU_REAP and not _PENDING_BWD_REAP:
        return
    if not _VARLEN_CACHE_LOCK.acquire(blocking=False):
        return
    try:
        _drain_pending_op_reap_locked()
        _reap_expired_cpu_locked()
        _reap_expired_bwd_locked()
    finally:
        _VARLEN_CACHE_LOCK.release()


gc.callbacks.append(_on_gc_stop)


@torch.library.custom_op("fla::varlen_meta_token", mutates_args=())
def _varlen_meta_token_op(
    cu_seqlens: torch.Tensor,
    cu_seqlens_cpu: torch.Tensor | None = None,
) -> torch.Tensor:
    token = empty_dummy(cu_seqlens, dtype=torch.int8)
    if _tensor_cache_max_size() > 0:
        _bind_op_cache(token, _OpCache(), _cu_identity_key(cu_seqlens, allow_inference=True))
    return token


@_varlen_meta_token_op.register_fake
def _varlen_meta_token_fake(
    cu_seqlens: torch.Tensor,
    cu_seqlens_cpu: torch.Tensor | None = None,
) -> torch.Tensor:
    return empty_dummy(cu_seqlens, dtype=torch.int8)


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
    """Return a 0-byte SSA token for device-only or oversized `cu_seqlens`, else `None`.

    Returns `None` on dense paths (`cu_seqlens is None`) and whenever `cu_seqlens`
    is an eligible CPU tensor (`numel <= 65536`) or paired with an eligible
    `cu_seqlens_cpu` mirror (where `custom_op_ctx` uses the zero-sync,
    content-verified `_CPU_VARLEN_CACHE` across stacked training layers, stacked
    `no_grad`/`inference_mode` layers, and separately compiled blocks with zero
    extra graph nodes).

    On device-only varlen paths without `cu_seqlens_cpu` (or oversized CPU
    `cu_seqlens`), emits `fla::varlen_meta_token` so AOTAutograd's joint-graph
    FX CSE merges stacked forward layers inside a compiled training graph while
    distinct SSA intermediates keep separate tokens (preventing Inductor
    buffer-reuse aliasing). Tokens are never saved in `ctx.save_for_backward`, so
    AOTAutograd never adds donated buffers; backward reuses forward metadata via
    `_BWD_CU_CACHE`. PyTorch's inference-only AOT path does not run `fx_graph_cse`,
    so for zero-sync sharing across stacked inference layers or *separately
    compiled* blocks on accelerators, pass `cu_seqlens_cpu` or precomputed
    `chunk_indices`.
    """
    if cu_seqlens is None:
        return None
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
) -> Iterator[None]:
    """Enter the input tensor's device context, optionally disabling autocast, and
    scope `@tensor_cache` lookups to a safe varlen metadata cache.

    Mirrors the runtime behavior of `@input_guard` + `@autocast_custom_fwd` /
    `@autocast_custom_bwd` inside `torch.library.custom_op` implementations.

    When `cu_seqlens` is an eligible CPU tensor (`numel <= 65536`) or paired with
    an eligible `cu_seqlens_cpu`, metadata is shared across stacked training
    layers, forward-only `no_grad`/`inference_mode` layers, and separately
    compiled blocks via the content-verified bounded LRU cache
    (`_CPU_VARLEN_CACHE`, zero device sync, immune to Inductor buffer reuse and
    in-place mutation). When `cu_seqlens` is device-only without `cu_seqlens_cpu`
    (or oversized), forward ops use the SSA-scoped `meta_token` cache (merged
    across stacked training layers in one compiled graph by AOTAutograd's
    joint-graph FX CSE) and publish it to the backward-only `_BWD_CU_CACHE` so
    backward ops reuse it without saving `meta_token` in `ctx.save_for_backward`
    (keeping AOTAutograd's donated-buffer set untouched for `retain_graph=True`
    switching). For zero-sync sharing across stacked inference layers or
    separately compiled blocks on accelerators, pass `cu_seqlens_cpu` or
    precomputed `chunk_indices`. Dense ops receive a fresh per-invocation cache
    isolated from Inductor buffer reuse.
    """
    with contextlib.ExitStack() as stack:
        stack.enter_context(custom_device_ctx(ref.device.index))
        device_type = ref.device.type
        if disable_autocast and device_type != 'meta':
            stack.enter_context(torch.amp.autocast(device_type=device_type, enabled=False))

        op_cache: dict[Any, Any] | None = None
        verified_cu: torch.Tensor | None = None
        publish_cu: torch.Tensor | None = None

        if cu_seqlens is not None:
            op_cache = _get_cpu_varlen_cache(
                cu_seqlens,
                cu_seqlens_cpu,
                track_live=not for_backward,
            )
            if op_cache is not None:
                verified_cu = cu_seqlens
            elif for_backward:
                op_cache = _lookup_bwd_cu_cache(cu_seqlens)
                if op_cache is not None:
                    verified_cu = cu_seqlens
            else:
                op_cache, cu_verified = _lookup_op_cache(meta_token, cu_seqlens)
                if op_cache is None:
                    op_cache = _OpCache()
                    verified_cu = cu_seqlens
                elif cu_verified:
                    verified_cu = cu_seqlens
                if verified_cu is cu_seqlens:
                    publish_cu = cu_seqlens
        elif meta_token is not None:
            op_cache, _ = _lookup_op_cache(meta_token)

        if op_cache is None:
            op_cache = _OpCache()
        stack.enter_context(_enter_op_cache(op_cache, verified_cu=verified_cu))
        try:
            yield
        finally:
            _prune_expired_op_cache(op_cache)
            if publish_cu is not None and op_cache:
                _publish_bwd_cu_cache(publish_cu, op_cache)


def register_effectful_op(op: Any) -> None:
    """Mark a custom op as having ordered side effects (e.g. distributed collectives).

    Prevents AOTAutograd / Inductor dead-code elimination from dropping a collective op
    on ranks whose local computation does not consume the received tensor.
    """
    try:
        from torch._higher_order_ops.effects import _EffectType, _register_effectful_op
        _register_effectful_op(op, _EffectType.ORDERED)
    except Exception:
        pass
    try:
        import torch.fx.node
        torch.fx.node.has_side_effect(op)
    except Exception:
        pass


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
    'unpack_cp_context',
    'unpack_process_group',
    'unpad_varlen_h',
    'varlen_nt_max',
]
