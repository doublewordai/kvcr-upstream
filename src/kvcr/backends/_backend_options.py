# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Validation, normalization, and merging of NIXL backend options."""

from collections.abc import Mapping
from types import MappingProxyType

_EMPTY_OPTIONS: Mapping[str, str] = MappingProxyType({})
_POSIX_IO_MODE_KEYS = ("use_uring", "use_aio", "use_posix_aio")
_LIBFABRIC_BOOL_KEYS = ("striped_mem", "mr_cache_enable")
_LIBFABRIC_NONEMPTY_KEYS = ("provider", "domain")
_TRUE_VALUES = frozenset({"true", "1"})
_FALSE_VALUES = frozenset({"false", "0"})


def _normalize_bool_option(backend: str, key: str, value: str) -> str:
    lowered = value.strip().lower()
    if lowered in _TRUE_VALUES:
        return "true"
    if lowered in _FALSE_VALUES:
        return "false"
    raise ValueError(
        f"invalid boolean option {key!r} for NIXL backend {backend}: {value!r}"
    )


def validate_backend_options(
    backend: str, options: Mapping[str, str]
) -> dict[str, str]:
    """Validate a NIXL backend name and its string-to-string option mapping."""
    if not isinstance(backend, str) or not backend.strip():
        raise ValueError("NIXL backend must be a non-empty string")
    if backend != backend.strip():
        raise ValueError(
            f"NIXL backend must not have leading or trailing whitespace: {backend!r}"
        )
    if not isinstance(options, Mapping):
        raise TypeError("NIXL backend options must be a mapping of strings to strings")
    validated: dict[str, str] = {}
    for key, value in options.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError(f"{backend} backend options must map strings to strings")
        if not key.strip():
            raise ValueError(f"{backend} backend option keys must be non-empty")
        if key != key.strip():
            raise ValueError(
                f"{backend} backend option key must not have leading or trailing "
                f"whitespace: {key!r}"
            )
        validated[key] = value
    return validated


def normalize_backend_options(
    backend: str,
    options: Mapping[str, str] = _EMPTY_OPTIONS,
) -> dict[str, str]:
    """Validate and apply backend-specific defaults and canonical forms."""
    normalized = validate_backend_options(backend, options)
    if backend == "POSIX":
        if not any(key in normalized for key in _POSIX_IO_MODE_KEYS):
            normalized["use_aio"] = "true"
        for key in _POSIX_IO_MODE_KEYS:
            if key in normalized:
                normalized[key] = _normalize_bool_option(backend, key, normalized[key])
    elif backend == "LIBFABRIC":
        for key in _LIBFABRIC_NONEMPTY_KEYS:
            if key in normalized:
                stripped = normalized[key].strip()
                if not stripped:
                    raise ValueError(f"NIXL LIBFABRIC option {key!r} must be non-empty")
                normalized[key] = stripped
        for key in _LIBFABRIC_BOOL_KEYS:
            if key in normalized:
                normalized[key] = _normalize_bool_option(backend, key, normalized[key])
    return normalized


def merge_backend_options(
    *entries: tuple[str, Mapping[str, str]],
) -> dict[str, dict[str, str]]:
    """Normalize and merge options per NIXL backend, rejecting conflicting values."""
    merged: dict[str, dict[str, str]] = {}
    for backend, options in entries:
        normalized = normalize_backend_options(backend, options)
        existing = merged.setdefault(backend, {})
        for key, value in normalized.items():
            if key in existing and existing[key] != value:
                raise ValueError(f"incompatible options for NIXL backend {backend}")
            existing[key] = value
    return merged
