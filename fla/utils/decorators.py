# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import contextlib
import functools
import inspect
import sys
import threading
import warnings
from collections import deque
from collections.abc import Callable
from enum import Enum
from typing import Any

import torch
from packaging import version as package_version
from torch._subclasses.fake_tensor import is_fake as _is_fake_tensor
from torch.multiprocessing.reductions import StorageWeakRef as _StorageWeakRef

from fla import __version__
from fla.utils.env import FLA_DISABLE_TENSOR_CACHE, FLA_TENSOR_CACHE_SIZE
from fla.utils.hardware import custom_device_ctx

_OP_CACHE_LOCK = threading.Lock()
_ACTIVE_OP_CACHE_DEPTH = 0
_OP_CACHE_LOCAL = threading.local()
_CPU_SNAPSHOT_MAX_NUMEL = 65536


class _OpCache(dict):
    """Dict subclass tracking storage-keyed entries for fast expired-entry pruning."""

    __slots__ = ("_storage_keys",)

    def __init__(self) -> None:
        super().__init__()
        self._storage_keys: set[Any] = set()


def _prune_expired_op_cache(op_cache: dict[Any, Any]) -> None:
    """Remove any storage-keyed entries whose backing C++ `StorageImpl` has expired."""
    if isinstance(op_cache, _OpCache):
        storage_keys = op_cache._storage_keys
        if not storage_keys:
            return
        for key in tuple(storage_keys):
            entry = op_cache.get(key)
            if entry is None:
                storage_keys.discard(key)
                continue
            swrs = entry[0]
            if not swrs or any(swr.expired() for swr in swrs):
                op_cache.pop(key, None)
                storage_keys.discard(key)
        return
    for key, entry in list(op_cache.items()):
        swrs = entry[0]
        if swrs and any(swr.expired() for swr in swrs):
            op_cache.pop(key, None)


def _tensor_version_or_none(t: torch.Tensor | None) -> int | None:
    if t is None or t.is_inference() or _is_fake_tensor(t):
        return None
    return t._version


def _matches_verified(
    arg: torch.Tensor,
    target: torch.Tensor | None,
    expected_ver: int | None,
) -> bool:
    if target is None or arg is not target:
        return False
    return expected_ver is None or (not arg.is_inference() and arg._version == expected_ver)


@contextlib.contextmanager
def _enter_op_cache(
    op_cache: dict[Any, Any],
    *,
    verified_cu: torch.Tensor | None = None,
    verified_cu_cpu: torch.Tensor | None = None,
):
    """Bind an invocation-scoped metadata cache for `@tensor_cache` on the current thread."""
    global _ACTIVE_OP_CACHE_DEPTH
    prev_cache = getattr(_OP_CACHE_LOCAL, 'cache', None)
    prev_cu = getattr(_OP_CACHE_LOCAL, 'verified_cu', None)
    prev_cu_ver = getattr(_OP_CACHE_LOCAL, 'verified_cu_ver', None)
    prev_cu_contig = getattr(_OP_CACHE_LOCAL, 'verified_cu_contig', None)
    prev_cu_contig_ver = getattr(_OP_CACHE_LOCAL, 'verified_cu_contig_ver', None)
    prev_cu_cpu = getattr(_OP_CACHE_LOCAL, 'verified_cu_cpu', None)
    prev_cu_cpu_ver = getattr(_OP_CACHE_LOCAL, 'verified_cu_cpu_ver', None)
    prev_cu_cpu_contig = getattr(_OP_CACHE_LOCAL, 'verified_cu_cpu_contig', None)
    prev_cu_cpu_contig_ver = getattr(_OP_CACHE_LOCAL, 'verified_cu_cpu_contig_ver', None)
    _OP_CACHE_LOCAL.cache = op_cache
    _OP_CACHE_LOCAL.verified_cu = verified_cu
    _OP_CACHE_LOCAL.verified_cu_ver = _tensor_version_or_none(verified_cu)
    _OP_CACHE_LOCAL.verified_cu_contig = None
    _OP_CACHE_LOCAL.verified_cu_contig_ver = None
    _OP_CACHE_LOCAL.verified_cu_cpu = verified_cu_cpu
    _OP_CACHE_LOCAL.verified_cu_cpu_ver = _tensor_version_or_none(verified_cu_cpu)
    _OP_CACHE_LOCAL.verified_cu_cpu_contig = None
    _OP_CACHE_LOCAL.verified_cu_cpu_contig_ver = None
    with _OP_CACHE_LOCK:
        _ACTIVE_OP_CACHE_DEPTH += 1
    try:
        yield op_cache
    finally:
        _OP_CACHE_LOCAL.cache = prev_cache
        _OP_CACHE_LOCAL.verified_cu = prev_cu
        _OP_CACHE_LOCAL.verified_cu_ver = prev_cu_ver
        _OP_CACHE_LOCAL.verified_cu_contig = prev_cu_contig
        _OP_CACHE_LOCAL.verified_cu_contig_ver = prev_cu_contig_ver
        _OP_CACHE_LOCAL.verified_cu_cpu = prev_cu_cpu
        _OP_CACHE_LOCAL.verified_cu_cpu_ver = prev_cu_cpu_ver
        _OP_CACHE_LOCAL.verified_cu_cpu_contig = prev_cu_cpu_contig
        _OP_CACHE_LOCAL.verified_cu_cpu_contig_ver = prev_cu_cpu_contig_ver
        with _OP_CACHE_LOCK:
            _ACTIVE_OP_CACHE_DEPTH -= 1


def _note_verified_cu_contig(src: torch.Tensor, contig: torch.Tensor) -> None:
    """Propagate verified `cu_seqlens` / `cu_seqlens_cpu` identity across an internal `.contiguous()` copy."""
    if contig is src:
        return
    if getattr(_OP_CACHE_LOCAL, 'verified_cu', None) is src:
        _OP_CACHE_LOCAL.verified_cu_contig = contig
        _OP_CACHE_LOCAL.verified_cu_contig_ver = _tensor_version_or_none(contig)
    if getattr(_OP_CACHE_LOCAL, 'verified_cu_cpu', None) is src:
        _OP_CACHE_LOCAL.verified_cu_cpu_contig = contig
        _OP_CACHE_LOCAL.verified_cu_cpu_contig_ver = _tensor_version_or_none(contig)


def _cpu_int_tensor_snapshot(t: torch.Tensor) -> tuple[int, ...] | bytes | None:
    """Return an immutable content snapshot for small strided CPU non-float tensors.

    Zero device sync: only inspects CPU tensors. Returns `None` for non-CPU,
    floating-point, complex, fake, or oversized tensors.
    """
    if (
        t.device.type != 'cpu'
        or t.is_floating_point()
        or t.is_complex()
        or _is_fake_tensor(t)
        or t.layout != torch.strided
        or t.numel() > _CPU_SNAPSHOT_MAX_NUMEL
    ):
        return None
    if t.numel() <= 32:
        return tuple(t.detach().reshape(-1).tolist())
    try:
        # Clone before `.numpy()` so we never mark the caller's CPU storage non-resizable.
        return t.detach().clone(memory_format=torch.contiguous_format).reshape(-1).view(torch.uint8).numpy().tobytes()
    except (ImportError, RuntimeError):
        return tuple(t.detach().reshape(-1).tolist())


class _SelfResultRef:
    __slots__ = ("index",)

    def __init__(self, index: int) -> None:
        self.index = index


def _aliases_any_storage(value: Any, storage_cdatas: set[int]) -> bool:
    if isinstance(value, torch.Tensor):
        if _is_fake_tensor(value) or value.layout != torch.strided:
            return False
        try:
            return value.untyped_storage()._cdata in storage_cdatas
        except (RuntimeError, NotImplementedError):
            return False
    if isinstance(value, (tuple, list)):
        return any(_aliases_any_storage(item, storage_cdatas) for item in value)
    return False


def _op_cache_call(
    op_cache: dict[Any, Any],
    fn: Callable[..., Any],
    sig: inspect.Signature,
    has_var_args: bool,
    param_names: tuple[str, ...],
    param_defaults: dict[str, Any],
    n_params: int,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    """Lookup/populate a per-custom_op invocation metadata cache.

    Keyed by `(fn, canonicalized_args)` with storage identity, view geometry,
    and mutation versions so AOTAutograd-reconstructed view wrappers in backward
    hit the paired forward invocation's metadata without sharing entries across
    separate custom_op calls (preventing Inductor buffer-reuse aliasing).
    """
    utils_module = sys.modules.get('fla.utils')
    if getattr(utils_module, 'FLA_TENSOR_CACHE_SIZE', FLA_TENSOR_CACHE_SIZE) <= 0:
        return fn(*args, **kwargs)
    if torch.compiler.is_compiling():
        return fn(*args, **kwargs)

    if not has_var_args:
        if not kwargs and len(args) == n_params:
            bound = args
        else:
            n_pos = len(args)
            if n_pos > n_params:
                return fn(*args, **kwargs)
            bound_list = list(args)
            matched_kw = 0
            for name in param_names[n_pos:]:
                if name in kwargs:
                    bound_list.append(kwargs[name])
                    matched_kw += 1
                elif name in param_defaults:
                    bound_list.append(param_defaults[name])
                else:
                    return fn(*args, **kwargs)
            if matched_kw != len(kwargs):
                return fn(*args, **kwargs)
            bound = tuple(bound_list)
    else:
        try:
            bound_obj = sig.bind(*args, **kwargs)
        except TypeError:
            return fn(*args, **kwargs)
        bound_obj.apply_defaults()
        bound = tuple(bound_obj.arguments.values())

    verified_cu = getattr(_OP_CACHE_LOCAL, 'verified_cu', None)
    verified_cu_ver = getattr(_OP_CACHE_LOCAL, 'verified_cu_ver', None)
    verified_cu_contig = getattr(_OP_CACHE_LOCAL, 'verified_cu_contig', None)
    verified_cu_contig_ver = getattr(_OP_CACHE_LOCAL, 'verified_cu_contig_ver', None)
    verified_cu_cpu = getattr(_OP_CACHE_LOCAL, 'verified_cu_cpu', None)
    verified_cu_cpu_ver = getattr(_OP_CACHE_LOCAL, 'verified_cu_cpu_ver', None)
    verified_cu_cpu_contig = getattr(_OP_CACHE_LOCAL, 'verified_cu_cpu_contig', None)
    verified_cu_cpu_contig_ver = getattr(_OP_CACHE_LOCAL, 'verified_cu_cpu_contig_ver', None)
    all_tensors: list[tuple[int, torch.Tensor, torch.UntypedStorage]] = []
    storage_tensors: list[tuple[int, torch.Tensor, torch.UntypedStorage]] = []
    key_parts: list[Any] = [fn]
    for idx, arg in enumerate(bound):
        if isinstance(arg, torch.Tensor):
            if (
                _is_fake_tensor(arg)
                or arg.layout != torch.strided
                or arg.device.type == 'meta'
            ):
                return fn(*args, **kwargs)
            try:
                storage = arg.untyped_storage()
            except (RuntimeError, NotImplementedError):
                return fn(*args, **kwargs)
            all_tensors.append((idx, arg, storage))
            if _matches_verified(arg, verified_cu, verified_cu_ver) or _matches_verified(
                arg, verified_cu_contig, verified_cu_contig_ver
            ):
                key_parts.append(("CU", arg.device, arg.dtype, tuple(arg.shape)))
            elif _matches_verified(arg, verified_cu_cpu, verified_cu_cpu_ver) or _matches_verified(
                arg, verified_cu_cpu_contig, verified_cu_cpu_contig_ver
            ):
                key_parts.append(("CU_CPU", arg.device, arg.dtype, tuple(arg.shape)))
            else:
                cpu_snap = _cpu_int_tensor_snapshot(arg)
                if cpu_snap is not None:
                    key_parts.append(("C", arg.dtype, tuple(arg.shape), cpu_snap))
                else:
                    if arg.is_inference():
                        return fn(*args, **kwargs)
                    storage_tensors.append((idx, arg, storage))
                    key_parts.append((
                        "T",
                        storage._cdata,
                        storage.data_ptr(),
                        arg.device,
                        arg.dtype,
                        tuple(arg.shape),
                        tuple(arg.stride()),
                        arg.storage_offset(),
                    ))
        else:
            try:
                hash(arg)
            except TypeError:
                return fn(*args, **kwargs)
            key_parts.append(("V", type(arg), arg))

    if not all_tensors:
        return fn(*args, **kwargs)

    key = tuple(key_parts)
    versions = tuple(t._version for _, t, _ in storage_tensors)

    entry = op_cache.get(key)
    if entry is not None:
        swrs, cached_versions, cached_result = entry
        if cached_versions == versions and not any(swr.expired() for swr in swrs):
            if isinstance(cached_result, _SelfResultRef):
                return bound[cached_result.index]
            return cached_result
        if swrs and any(swr.expired() for swr in swrs):
            op_cache.pop(key, None)
            if isinstance(op_cache, _OpCache):
                op_cache._storage_keys.discard(key)

    result = fn(*args, **kwargs)

    all_storage_cdatas = {s._cdata for _, _, s in all_tensors}
    stored_result: Any = result
    for idx, t, _ in all_tensors:
        if result is t:
            stored_result = _SelfResultRef(idx)
            break
    else:
        if _aliases_any_storage(stored_result, all_storage_cdatas):
            return result

    if storage_tensors:
        _prune_expired_op_cache(op_cache)
        unique_storages: dict[int, torch.UntypedStorage] = {}
        for _, _, s in storage_tensors:
            unique_storages.setdefault(s._cdata, s)
        try:
            swrs = tuple(_StorageWeakRef(s) for s in unique_storages.values())
        except (RuntimeError, NotImplementedError, TypeError):
            return result
        op_cache[key] = (swrs, versions, stored_result)
        if isinstance(op_cache, _OpCache):
            op_cache._storage_keys.add(key)
    else:
        op_cache[key] = ((), versions, stored_result)
    return result


class Action(Enum):
    NONE = "none"
    NOTIFY = "notify"
    NOTIFY_ALWAYS = "notify_always"
    RAISE = "raise"


def tensor_cache(
    fn: Callable[..., torch.Tensor],
) -> Callable[..., torch.Tensor]:
    """
    Memoize recent results by argument identity and tensor mutation version.

    The decorator keeps up to ``FLA_TENSOR_CACHE_SIZE`` (default 4) recent ``(args, kwargs, versions, result)`` entries.
    A hit requires matching positional argument counts and keyword names, identical argument objects,
    and tensor mutation versions matching the snapshots saved at insertion.
    On a hit the cached result is returned; on a miss ``fn`` is invoked and a new entry is appended,
    evicting the oldest when the queue is full.

    Inside a ``custom_op_ctx`` invocation, lookups are scoped to a stream-local varlen metadata cache
    rather than sharing the global queue, avoiding Inductor buffer-reuse aliasing and cross-stream hazards.
    For CPU ``cu_seqlens`` (``numel <= 65536``) or accelerator ``cu_seqlens`` paired with ``cu_seqlens_cpu``,
    metadata is shared across stacked forward layers via a ``FLA_TENSOR_CACHE_SIZE``-bounded LRU; in-flight
    training forwards (``save_for_bwd=True``) additionally retain entries in the content-verified live cache
    (globally bounded across all storages to ``max(1024, FLA_TENSOR_CACHE_SIZE * 256)``) and retire them
    immediately upon backward completion so completed training iterations stay bounded to
    ``FLA_TENSOR_CACHE_SIZE``, while forward-only inference (``save_for_bwd=False``, ``no_grad``,
    ``inference_mode``) stays strictly bounded by ``FLA_TENSOR_CACHE_SIZE`` with zero live-storage retention.
    For device-only or oversized ``cu_seqlens``, each compiled graph's metadata is
    strictly scoped to its saved device-local ``meta_token`` (merged across stacked
    layers via FX CSE and preserved across checkpoint rematerialization and
    backward, with non-empty token payloads globally capped in
    ``_OP_CACHE_PAYLOAD_LRU`` to ``max(1024, FLA_TENSOR_CACHE_SIZE * 256)``
    across both forward and retained-backward rebuilds;
    direct non-token callers fall back to ``_BWD_CU_CACHE`` with the same global
    cap; exceeding that many simultaneously in-flight graphs evicts the oldest
    payload and safely rebuilds metadata in backward, which on device-only inputs
    can incur a host synchronization unless ``cu_seqlens_cpu`` or precomputed
    ``chunk_indices`` is passed).

    Calls with inference tensor inputs bypass the cache because those tensors have no mutation counter.
    Dynamic metadata in captured graphs must use graph-compatible preparation, such as ``prepare_chunk_indices_static``.

    Caching is fully bypassed when the ``FLA_DISABLE_TENSOR_CACHE`` environment variable is
    set to ``'1'``.

    Args:
        fn (Callable[..., torch.Tensor]):
            The function to be decorated. Intended for functions whose inputs are tensors
            (or other objects compared by identity) and whose output is a tensor.

    Returns:
        Callable[..., torch.Tensor]:
            A wrapped version of ``fn`` backed by a mutation-aware bounded cache.
    """
    cached: deque = deque(maxlen=max(0, FLA_TENSOR_CACHE_SIZE))
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    has_var_args = any(
        p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        for p in params
    )
    param_names = tuple(p.name for p in params)
    param_defaults = {
        p.name: p.default
        for p in params
        if p.default is not inspect.Parameter.empty
    }
    n_params = len(param_names)

    def cache_disabled() -> bool:
        utils_module = sys.modules.get('fla.utils')
        return getattr(utils_module, 'FLA_DISABLE_TENSOR_CACHE', FLA_DISABLE_TENSOR_CACHE)

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if cache_disabled():
            return fn(*args, **kwargs)

        if _ACTIVE_OP_CACHE_DEPTH:
            op_cache = getattr(_OP_CACHE_LOCAL, 'cache', None)
            if op_cache is not None:
                return _op_cache_call(
                    op_cache, fn, sig, has_var_args, param_names, param_defaults, n_params, args, kwargs,
                )

        versions = {}
        for arg in (*args, *kwargs.values()):
            if isinstance(arg, torch.Tensor):
                if arg.is_inference():
                    return fn(*args, **kwargs)
                versions[id(arg)] = arg._version

        for cached_args, cached_kwargs, cached_versions, cached_result in cached:
            if versions != cached_versions:
                continue
            if len(args) != len(cached_args) or len(kwargs) != len(cached_kwargs):
                continue
            if all(a is b for a, b in zip(args, cached_args, strict=False)) and \
                    all(k in cached_kwargs and v is cached_kwargs[k] for k, v in kwargs.items()):
                return cached_result

        result = fn(*args, **kwargs)
        cached.append((args, kwargs, versions, result))
        return result

    return wrapper


def _skip_contiguous(
    no_guard_contiguous: bool | list[str] | tuple[str, ...] | set[str],
    param_name: str,
    skip_params: set[str],
) -> bool:
    return no_guard_contiguous is True or param_name in skip_params


def _contiguous_if_needed(arg: Any, skip: bool) -> Any:
    if isinstance(arg, torch.Tensor) and not skip:
        return arg.contiguous()
    return arg


def input_guard(
    fn: Callable[..., torch.Tensor] | None = None,
    *,
    no_guard_contiguous: bool | list[str] | tuple[str, ...] | set[str] = False,
) -> Callable[[Callable[..., torch.Tensor]], Callable[..., torch.Tensor]] | Callable[..., torch.Tensor]:
    """
    A decorator to make sure all input tensors are contiguous and set the device based on input tensors.

    Args:
        no_guard_contiguous (bool | list[str] | tuple[str, ...] | set[str]):
            If True, skip all contiguous checks. If a list/tuple/set of parameter names, skip contiguous check for those parameters.
    """

    def decorator(fn: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
        # Get function signature for parameter name mapping
        sig = inspect.signature(fn)
        param_names = list(sig.parameters.keys())
        skip_params = set(no_guard_contiguous) if isinstance(no_guard_contiguous, (list, tuple, set)) else set()

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            # Process args with parameter name mapping
            processed_args = []
            for i, arg in enumerate(args):
                if i < len(param_names):
                    param_name = param_names[i]
                else:
                    # For *args beyond signature, use position as name
                    param_name = f"__arg_{i}"

                processed_args.append(_contiguous_if_needed(
                    arg, _skip_contiguous(no_guard_contiguous, param_name, skip_params)))

            # Process kwargs
            processed_kwargs = {}
            for k, v in kwargs.items():
                processed_kwargs[k] = _contiguous_if_needed(v, _skip_contiguous(no_guard_contiguous, k, skip_params))

            tensor = None
            for arg in args:
                if isinstance(arg, torch.Tensor):
                    tensor = arg
                    break
            if tensor is None:
                for value in kwargs.values():
                    if isinstance(value, torch.Tensor):
                        tensor = value
                        break

            if tensor is not None and not torch.compiler.is_compiling():
                ctx = custom_device_ctx(tensor.device.index)
            else:
                ctx = contextlib.nullcontext()

            with ctx:
                return fn(*processed_args, **processed_kwargs)

        return wrapper

    # Handle direct usage without parentheses: @input_guard
    if fn is not None:
        return decorator(fn)

    return decorator


def assert_inference_only(*tensors: torch.Tensor | None) -> None:
    """Reject autograd-enabled inputs on inference-only in-place buffer paths."""
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors):
        raise NotImplementedError(
            "`out=` and `inplace_final_state=True` are inference-only; run under `torch.no_grad()` or use chunk mode for training."
        )


def contiguous(fn: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
    """Alias for input_guard() without parameters."""
    return input_guard(fn)


def require_version(version, hint):
    """
    Perform a runtime check of the dependency versions, using the exact same syntax used by pip.
    """
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(ctx, *args, **kwargs):
            from transformers.utils.versions import require_version
            require_version(version, hint)
            return fn(
                ctx,
                *(i if not isinstance(i, torch.Tensor) else i.contiguous() for i in args),
                **{k: (v if not isinstance(v, torch.Tensor) else v.contiguous()) for k, v in kwargs.items()},
            )
        return wrapper
    return decorator


def deprecate_kwarg(
    old_name: str,
    version: str,
    new_name: str | None = None,
    warn_if_greater_or_equal_version: bool = False,
    raise_if_greater_or_equal_version: bool = False,
    raise_if_both_names: bool = False,
    additional_message: str | None = None,
):
    """
    Decorator to notify users about deprecated keyword arguments, replacing them with a new name if specified.

    This decorator allows you to:
    - Notify users when a keyword argument is deprecated.
    - Automatically replace deprecated keyword arguments with new ones.
    - Raise an error if deprecated arguments are used, depending on the specified conditions.

    By default, the decorator notifies the user about the deprecated argument while the `fla.__version__` < specified `version`
    in the decorator. To keep notifications with any version `warn_if_greater_or_equal_version=True` can be set.

    Args:
        old_name (`str`):
            Name of the deprecated keyword argument.
        version (`str`):
            The version in which the keyword argument was (or will be) deprecated.
        new_name (`Optional[str]`, *optional*):
            The new name for the deprecated keyword argument.
            If specified, the deprecated keyword argument will be replaced with this new name.
        warn_if_greater_or_equal_version (`bool`, *optional*, defaults to `False`):
            Whether to show warning if current `fla` version is greater or equal to the deprecated version.
        raise_if_greater_or_equal_version (`bool`, *optional*, defaults to `False`):
            Whether to raise `ValueError` if current `fla` version is greater or equal to the deprecated version.
        raise_if_both_names (`bool`, *optional*, defaults to `False`):
            Whether to raise `ValueError` if both deprecated and new keyword arguments are set.
        additional_message (`Optional[str]`, *optional*):
            An additional message to append to the default deprecation message.

    Raises:
        ValueError:
            If `raise_if_greater_or_equal_version` is `True` and the current version >= the deprecated one,
            or if `raise_if_both_names` is `True` and both old and new keyword arguments are provided.

    Returns:
        Callable:
            A wrapped function that handles the deprecated keyword arguments according to the specified parameters.

    Example usage with renaming argument:

        ```python
        @deprecate_kwarg("reduce_labels", new_name="do_reduce_labels", version="6.0.0")
        def my_function(do_reduce_labels):
            print(do_reduce_labels)

        my_function(reduce_labels=True)  # Will show a deprecation warning and use do_reduce_labels=True
        ```

    Example usage without renaming argument:

        ```python
        @deprecate_kwarg("max_size", version="6.0.0")
        def my_function(max_size):
            print(max_size)

        my_function(max_size=1333)  # Will show a deprecation warning
        ```

    """
    deprecated_version = package_version.parse(version)
    current_version = package_version.parse(__version__)
    is_greater_or_equal_version = current_version >= deprecated_version

    if is_greater_or_equal_version:
        version_message = f"and removed starting from version {version}"
    else:
        version_message = f"and will be removed in version {version}"

    def wrapper(func):
        # Required for better warning message
        sig = inspect.signature(func)
        function_named_args = set(sig.parameters.keys())
        is_instance_method = "self" in function_named_args
        is_class_method = "cls" in function_named_args

        @functools.wraps(func)
        def wrapped_func(*args, **kwargs):
            # Get class + function name (just for better warning message)
            func_name = func.__name__
            if is_instance_method:
                func_name = f"{args[0].__class__.__name__}.{func_name}"
            elif is_class_method:
                func_name = f"{args[0].__name__}.{func_name}"

            minimum_action = Action.NONE
            message = None

            # deprecated kwarg and its new version are set for function call -> replace it with new name
            if old_name in kwargs and new_name in kwargs:
                minimum_action = Action.RAISE if raise_if_both_names else Action.NOTIFY_ALWAYS
                message = (
                    f"Both `{old_name}` and `{new_name}` are set for `{func_name}`. "
                    f"Using `{new_name}={kwargs[new_name]}` and ignoring deprecated `{old_name}={kwargs[old_name]}`."
                )
                kwargs.pop(old_name)

            # only deprecated kwarg is set for function call -> replace it with new name
            elif old_name in kwargs and new_name is not None and new_name not in kwargs:
                minimum_action = Action.NOTIFY
                message = (
                    f"`{old_name}` is deprecated {version_message} for `{func_name}`. "
                    f"Use `{new_name}` instead."
                )
                kwargs[new_name] = kwargs.pop(old_name)

            # deprecated kwarg is not set for function call and new name is not specified -> just notify
            elif old_name in kwargs:
                minimum_action = Action.NOTIFY
                message = f"`{old_name}` is deprecated {version_message} for `{func_name}`."

            if message is not None and additional_message is not None:
                message = f"{message} {additional_message}"

            # update minimum_action if argument is ALREADY deprecated (current version >= deprecated version)
            if is_greater_or_equal_version:
                # change to (NOTIFY, NOTIFY_ALWAYS) -> RAISE if specified
                # in case we want to raise error for already deprecated arguments
                if raise_if_greater_or_equal_version and minimum_action != Action.NONE:
                    minimum_action = Action.RAISE

                # change to NOTIFY -> NONE if specified (NOTIFY_ALWAYS can't be changed to NONE)
                elif not warn_if_greater_or_equal_version and minimum_action == Action.NOTIFY:
                    minimum_action = Action.NONE

            # raise error or notify user
            if minimum_action == Action.RAISE:
                raise ValueError(message)
            elif minimum_action in (Action.NOTIFY, Action.NOTIFY_ALWAYS):
                # DeprecationWarning is ignored by default, so we use FutureWarning instead
                warnings.warn(message, FutureWarning, stacklevel=2)

            return func(*args, **kwargs)

        return wrapped_func

    return wrapper


def checkpoint(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return torch.utils.checkpoint.checkpoint(fn, *args, **kwargs)
    return wrapper
