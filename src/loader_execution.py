"""Preserve provider execution contracts and isolate scopes between async steps."""

import inspect
from collections.abc import Callable
from functools import wraps
from typing import Any, NamedTuple

import torch


class _LoaderState(NamedTuple):
    device: Any
    text_encoder_device: Any
    unet_offload_device: Any
    cuda_device: int | None


def _snapshot() -> _LoaderState:
    from . import (
        get_current_device,
        get_current_text_encoder_device,
        get_current_unet_offload_device,
    )

    return _LoaderState(
        get_current_device(),
        get_current_text_encoder_device(),
        get_current_unet_offload_device(),
        torch.cuda.current_device() if torch.cuda.is_initialized() else None,
    )


def _restore(state: _LoaderState):
    from . import (
        set_current_device,
        set_current_text_encoder_device,
        set_current_unet_offload_device,
    )

    set_current_device(state.device)
    set_current_text_encoder_device(state.text_encoder_device)
    set_current_unet_offload_device(state.unet_offload_device)
    if state.cuda_device is not None:
        torch.cuda.set_device(state.cuda_device)


class _ScopedAwaitable:
    """Save task-local loader state while returning ambient state to the executor.

    CUDA's current device is thread state, so a
    ContextVar alone cannot isolate it when a provider yields to another node.
    """

    def __init__(self, coroutine):
        self.coroutine = coroutine

    def __await__(self):
        iterator = self.coroutine.__await__()
        state = _snapshot()
        value = None
        error = None
        try:
            while True:
                ambient = _snapshot()
                try:
                    _restore(state)
                    try:
                        pending = (
                            iterator.throw(error) if error is not None else iterator.send(value)
                        )
                    except StopIteration as done:
                        return done.value
                    finally:
                        state = _snapshot()
                finally:
                    _restore(ambient)
                try:
                    value = yield pending
                    error = None
                except BaseException as caught:
                    value = None
                    error = caught
        finally:
            ambient = _snapshot()
            try:
                _restore(state)
                iterator.close()
            finally:
                _restore(ambient)


def adapt_loader_execution(provider, scoped_loader, *, direct_model=False) -> Callable[..., Any]:
    """Keep synchronous providers synchronous; await async providers before output handling."""

    from . import cuda_device_guard

    def routed(self, args, kwargs):

        target = kwargs.get("compute_device") or kwargs.get("device")
        if target is None or not str(target).startswith("cuda:"):
            out = yield from scoped_loader(self, *args, **kwargs)
        else:
            with cuda_device_guard(target, reason=provider.__name__):
                out = yield from scoped_loader(self, *args, **kwargs)
        if isinstance(out, (tuple, list)):
            for index, value in enumerate(out):
                patcher = getattr(value, "patcher", value)
                if callable(getattr(patcher, "add_callback_with_key", None)):
                    from .clip_runtime_device_guard import route_output

                    routed_options = {"direct_model": True} if direct_model and index == 0 else {}
                    routed_value = route_output(
                        value,
                        target if index == 0 else None,
                        kwargs.get("offload_device") if index == 0 else None,
                        **routed_options,
                    )
                    if routed_value is not value:
                        out = list(out)
                        out[index] = routed_value
                        out = tuple(out)
        return out

    if inspect.iscoroutinefunction(getattr(provider, getattr(provider, "FUNCTION", ""), None)):

        async def run(self, *args, **kwargs):
            scope = routed(self, args, kwargs)
            try:
                fn, call_args, call_kwargs = next(scope)
                try:
                    result = await fn(*call_args, **call_kwargs)
                except BaseException as error:
                    scope.throw(error)
                    raise
                try:
                    scope.send(result)
                except StopIteration as done:
                    return done.value
                raise RuntimeError("Loader scope yielded more than one provider call")
            finally:
                scope.close()

        @wraps(scoped_loader)
        async def asynchronous(self, *args, **kwargs):
            return await _ScopedAwaitable(run(self, *args, **kwargs))

        return asynchronous

    @wraps(scoped_loader)
    def synchronous(self, *args, **kwargs):
        scope = routed(self, args, kwargs)
        try:
            fn, call_args, call_kwargs = next(scope)
            try:
                result = fn(*call_args, **call_kwargs)
            except BaseException as error:
                scope.throw(error)
                raise
            try:
                scope.send(result)
            except StopIteration as done:
                return done.value
            raise RuntimeError("Loader scope yielded more than one provider call")
        finally:
            scope.close()

    return synchronous
