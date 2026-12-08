# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Unit tests for pluggable NIXL backend options across all KVCR tiers."""

from __future__ import annotations

import ctypes
import mmap
import os
import threading
from contextlib import nullcontext
from pathlib import Path
from types import MappingProxyType
from unittest.mock import Mock

import msgspec
import pytest
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    FakePrimaryPinning,
    _new_kvcr,
    _PrefixAdapter,
    free_port,
)

from kvcr import KVCR, KVCRBindings, KVCRClient, KVCRServiceError
from kvcr.backends._backend_options import (
    merge_backend_options,
)
from kvcr.backends._backend_options import (
    normalize_backend_options as backend_normalize_options,
)
from kvcr.backends._backend_options import (
    validate_backend_options as backend_validate_options,
)
from kvcr.backends.local_disk import _G3, _normalize_g3_backend_options
from kvcr.config import (
    G3Options,
    KVCRBackendConfigs,
    KVCRConfig,
    KVCRGuardConfig,
    LocalDramOptions,
    RemoteFWDramOptions,
    normalize_backend_options,
    validate_backend_options,
)
from kvcr.runtime import progress as progress_module
from kvcr.runtime.core import _KVCRCore
from kvcr.runtime.progress import _KVCRProgress
from kvcr.service import guard as guard_module
from kvcr.service import recovery_journal
from kvcr.service.memory import KVCRPoolSpec
from kvcr.service.protocol import _G3Config, _TierConfig
from kvcr.service.server import (
    _KVCRService,
    _parse_args,
    _parse_backend_options,
)
from kvcr.types import RegionDescriptor

_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")


class _ConfigurableNixlAgent(FakeNixlAgent):
    """Fake NIXL agent supporting plugin checks and explicit backend creation."""

    def __init__(
        self,
        name: str = "",
        config: dict[str, object] | None = None,
        *,
        plugins: list[str] | None = None,
        existing_backends: dict[str, dict[str, str]] | None = None,
    ) -> None:
        super().__init__()
        self.name = name
        self.config = config
        self._plugins = (
            ["UCX", "LIBFABRIC", "POSIX", "GDS_MT"]
            if plugins is None
            else list(plugins)
        )
        self.backends: dict[str, dict[str, str]] = (
            {}
            if existing_backends is None
            else {k: dict(v) for k, v in existing_backends.items()}
        )
        self.created_backends: list[tuple[str, dict[str, str]]] = []
        self.prep_backends: list[list[str]] = []

    def get_plugin_list(self) -> list[str]:
        return list(self._plugins)

    def create_backend(self, backend: str, options: dict[str, str]) -> None:
        copied = dict(options)
        self.created_backends.append((backend, copied))
        self.backends[backend] = copied

    def get_backend_params(self, backend: str) -> dict[str, str]:
        return dict(self.backends[backend])

    def prep_xfer_dlist(self, agent_name, descs, *, mem_type, backends):
        self.prep_backends.append(list(backends))
        return super().prep_xfer_dlist(
            agent_name, descs, mem_type=mem_type, backends=backends
        )


def _service_cli_args(*extra: str) -> list[str]:
    return [
        "--socket-path",
        "/tmp/kvcr-test.sock",
        "--pool-dir",
        "/tmp",
        "--guard-count",
        "1",
        "--pool-sizes-gb",
        "1",
        "--compatibility-digest",
        "digest",
        *extra,
    ]


# ---------------------------------------------------------------------------
# 1. Validation, normalization, and merge helpers
# ---------------------------------------------------------------------------


def test_config_reexports_backend_option_helpers() -> None:
    assert normalize_backend_options is backend_normalize_options
    assert validate_backend_options is backend_validate_options


@pytest.mark.parametrize("bad_backend", ["", "   ", None, 123])
def test_validate_backend_options_rejects_invalid_backend(bad_backend) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        validate_backend_options(bad_backend, {})


@pytest.mark.parametrize("bad_options", [None, [("a", "b")], ["a=b"], 42])
def test_validate_backend_options_rejects_non_mapping(bad_options) -> None:
    with pytest.raises(TypeError, match="mapping"):
        validate_backend_options("UCX", bad_options)


@pytest.mark.parametrize(
    "bad_options",
    [{1: "v"}, {None: "v"}, {"k": 1}, {"k": True}, {"k": None}],
)
def test_validate_backend_options_rejects_non_string_entries(bad_options) -> None:
    with pytest.raises(TypeError, match="strings to strings"):
        validate_backend_options("UCX", bad_options)


@pytest.mark.parametrize("bad_key", ["", "   "])
def test_validate_backend_options_rejects_empty_keys(bad_key: str) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        validate_backend_options("UCX", {bad_key: "val"})


def test_validate_backend_options_returns_fresh_dict_from_readonly_mapping() -> None:
    source = MappingProxyType({"ucx_devices": "mlx5_0"})
    result = validate_backend_options("UCX", source)
    assert result == {"ucx_devices": "mlx5_0"}
    assert isinstance(result, dict)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ({}, {"use_aio": "true"}),
        ({"kernel_queue_size": "64"}, {"kernel_queue_size": "64", "use_aio": "true"}),
        ({"use_aio": "1"}, {"use_aio": "true"}),
        ({"use_aio": "FALSE"}, {"use_aio": "false"}),
        ({"use_uring": "TRUE"}, {"use_uring": "true"}),
        ({"use_uring": "0"}, {"use_uring": "false"}),
        ({"use_posix_aio": " True "}, {"use_posix_aio": "true"}),
    ],
)
def test_normalize_posix_options(raw: dict[str, str], expected: dict[str, str]) -> None:
    original = dict(raw)
    assert normalize_backend_options("POSIX", raw) == expected
    assert raw == original


def test_normalize_posix_default_without_options_arg() -> None:
    assert normalize_backend_options("POSIX") == {"use_aio": "true"}


@pytest.mark.parametrize("key", ["use_uring", "use_aio", "use_posix_aio"])
@pytest.mark.parametrize("bad_value", ["yes", "no", "maybe", ""])
def test_normalize_posix_rejects_invalid_boolean(key: str, bad_value: str) -> None:
    with pytest.raises(ValueError, match="invalid boolean option"):
        normalize_backend_options("POSIX", {key: bad_value})


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ({}, {}),
        (
            {
                "provider": "cxi",
                "domain": "cxi0",
                "striped_mem": "1",
                "num_workers": "4",
            },
            {
                "provider": "cxi",
                "domain": "cxi0",
                "striped_mem": "true",
                "num_workers": "4",
            },
        ),
        (
            {
                "provider": "efa",
                "domain": "rdmap0s31-rdm",
                "striped_mem": "0",
                "mr_cache_enable": "TRUE",
            },
            {
                "provider": "efa",
                "domain": "rdmap0s31-rdm",
                "striped_mem": "false",
                "mr_cache_enable": "true",
            },
        ),
    ],
)
def test_normalize_libfabric_options(
    raw: dict[str, str], expected: dict[str, str]
) -> None:
    original = dict(raw)
    assert normalize_backend_options("LIBFABRIC", raw) == expected
    assert raw == original


@pytest.mark.parametrize("key", ["provider", "domain"])
@pytest.mark.parametrize("bad_value", ["", "   "])
def test_normalize_libfabric_rejects_empty_provider_or_domain(
    key: str, bad_value: str
) -> None:
    with pytest.raises(ValueError, match=f"LIBFABRIC option {key!r} must be non-empty"):
        normalize_backend_options("LIBFABRIC", {key: bad_value})


@pytest.mark.parametrize("key", ["striped_mem", "mr_cache_enable"])
def test_normalize_libfabric_rejects_invalid_boolean(key: str) -> None:
    with pytest.raises(ValueError, match="invalid boolean option"):
        normalize_backend_options("LIBFABRIC", {key: "enabled"})


@pytest.mark.parametrize(
    ("backend", "options"),
    [
        ("UCX", {"ucx_devices": "", "num_workers": "2"}),
        ("GDS_MT", {"batch_pool_size": "128", "threads": "4"}),
    ],
)
def test_normalize_ucx_and_gds_mt_options(
    backend: str, options: dict[str, str]
) -> None:
    result = normalize_backend_options(backend, options)
    assert result == options
    assert result is not options


def test_g3_normalize_delegates_to_shared_helper(tmp_path: Path) -> None:
    g3 = G3Options(
        paths=(tmp_path / "g3.data",),
        capacity_bytes_per_file=_PAGE_SIZE,
        backend="POSIX",
        backend_options={"use_uring": "1"},
    )
    assert _normalize_g3_backend_options(g3) == {"use_uring": "true"}


def test_merge_backend_options_merges_compatible_and_rejects_conflicts() -> None:
    merged = merge_backend_options(
        ("LIBFABRIC", {"provider": "cxi", "striped_mem": "1"}),
        ("LIBFABRIC", {"domain": "cxi0", "striped_mem": "TRUE"}),
        ("UCX", {"ucx_devices": "mlx5_0"}),
    )
    assert merged == {
        "LIBFABRIC": {
            "provider": "cxi",
            "domain": "cxi0",
            "striped_mem": "true",
        },
        "UCX": {"ucx_devices": "mlx5_0"},
    }

    with pytest.raises(ValueError, match="incompatible options for NIXL backend UCX"):
        merge_backend_options(
            ("UCX", {"num_workers": "2"}),
            ("UCX", {"num_workers": "4"}),
        )

    with pytest.raises(
        ValueError, match="incompatible options for NIXL backend LIBFABRIC"
    ):
        merge_backend_options(
            ("LIBFABRIC", {"striped_mem": "1"}),
            ("LIBFABRIC", {"striped_mem": "false"}),
        )


# ---------------------------------------------------------------------------
# 2. Tier option validation on LocalDramOptions, RemoteFWDramOptions, G3Options
# ---------------------------------------------------------------------------


def test_dram_options_preserve_positional_construction_and_defaults() -> None:
    pools = [("", 4096, 4096)]
    assert LocalDramOptions(pools) == LocalDramOptions(pools, "UCX", {})
    assert LocalDramOptions(pools, "LIBFABRIC") == LocalDramOptions(
        pools, "LIBFABRIC", {}
    )
    local_opts = LocalDramOptions(pools, "LIBFABRIC", {"provider": "cxi"})
    assert local_opts.backend_options == {"provider": "cxi"}
    assert RemoteFWDramOptions() == RemoteFWDramOptions(True, False, 100, "UCX", {})
    assert RemoteFWDramOptions(
        False, True, 50, "LIBFABRIC", {"provider": "efa"}
    ).backend_options == {"provider": "efa"}


@pytest.mark.parametrize(
    ("bad_options", "exc_type"),
    [
        ({1: "x"}, TypeError),
        ({"provider": 1}, TypeError),
        ({"": "cxi"}, ValueError),
        ({"provider": ""}, ValueError),
    ],
)
def test_local_dram_options_validation_in_core(bad_options, exc_type) -> None:
    buf = ctypes.create_string_buffer(_PAGE_SIZE)
    with pytest.raises(exc_type):
        _KVCRCore(
            KVCRConfig(
                nixl_agent_name="node",
                pool_layouts=[("", _PAGE_SIZE)],
                nixl_listen_port=1,
            ),
            KVCRBindings(),
            KVCRBackendConfigs(
                local_dram=LocalDramOptions(
                    [("", ctypes.addressof(buf), _PAGE_SIZE)],
                    "LIBFABRIC",
                    bad_options,
                ),
            ),
        )


@pytest.mark.parametrize(
    ("bad_options", "exc_type"),
    [
        ({1: "x"}, TypeError),
        ({"domain": None}, TypeError),
        ({"": "cxi0"}, ValueError),
        ({"domain": "   "}, ValueError),
    ],
)
def test_remote_fw_dram_options_validation_in_core(bad_options, exc_type) -> None:
    buf = ctypes.create_string_buffer(_PAGE_SIZE)
    with pytest.raises(exc_type):
        _KVCRCore(
            KVCRConfig(
                nixl_agent_name="node",
                pool_layouts=[("", _PAGE_SIZE)],
                nixl_listen_port=1,
            ),
            KVCRBindings(),
            KVCRBackendConfigs(
                local_dram=LocalDramOptions(
                    [("", ctypes.addressof(buf), _PAGE_SIZE)], "UCX"
                ),
                remote_fw_dram=RemoteFWDramOptions(
                    backend="LIBFABRIC",
                    backend_options=bad_options,
                ),
            ),
        )


@pytest.mark.parametrize(
    ("backend", "bad_options", "exc_type"),
    [
        ("GDS_MT", {1: "2"}, TypeError),
        ("GDS_MT", {"threads": 2}, TypeError),
        ("GDS_MT", {"": "2"}, ValueError),
        ("POSIX", {"use_uring": "notabool"}, ValueError),
    ],
)
def test_g3_options_validation(tmp_path: Path, backend, bad_options, exc_type) -> None:
    config = G3Options(
        paths=(tmp_path / "g3.data",),
        capacity_bytes_per_file=_PAGE_SIZE,
        backend=backend,
        backend_options=bad_options,
    )
    with pytest.raises(exc_type):
        _G3(Mock(), config, _PAGE_SIZE)


def test_core_rejects_conflicting_dram_backend_options_on_same_backend() -> None:
    buf = ctypes.create_string_buffer(_PAGE_SIZE)
    with pytest.raises(
        ValueError, match="incompatible options for NIXL backend LIBFABRIC"
    ):
        _KVCRCore(
            KVCRConfig(
                nixl_agent_name="node",
                pool_layouts=[("", _PAGE_SIZE)],
                nixl_listen_port=1,
            ),
            KVCRBindings(framework_control=FakeBytesControl()),
            KVCRBackendConfigs(
                local_dram=LocalDramOptions(
                    [("", ctypes.addressof(buf), _PAGE_SIZE)],
                    "LIBFABRIC",
                    {"provider": "cxi", "domain": "cxi0"},
                ),
                remote_fw_dram=RemoteFWDramOptions(
                    backend="LIBFABRIC",
                    backend_options={"provider": "efa"},
                ),
            ),
        )


def test_core_merges_compatible_dram_options_and_keeps_distinct_backends() -> None:
    buf = ctypes.create_string_buffer(_PAGE_SIZE)
    core = _KVCRCore(
        KVCRConfig(
            nixl_agent_name="node",
            pool_layouts=[("", _PAGE_SIZE)],
            nixl_listen_port=1,
        ),
        KVCRBindings(framework_control=FakeBytesControl()),
        KVCRBackendConfigs(
            local_dram=LocalDramOptions(
                [("", ctypes.addressof(buf), _PAGE_SIZE)],
                "LIBFABRIC",
                {"provider": "cxi", "striped_mem": "1"},
            ),
            remote_fw_dram=RemoteFWDramOptions(
                backend="LIBFABRIC",
                backend_options={"domain": "cxi0", "striped_mem": "true"},
            ),
        ),
    )
    assert core._progress._dram_backends == ["LIBFABRIC"]
    assert core._progress._dram_backend_options == {
        "LIBFABRIC": {
            "provider": "cxi",
            "domain": "cxi0",
            "striped_mem": "true",
        }
    }


# ---------------------------------------------------------------------------
# 3. Propagation into _KVCRProgress & NIXL create_backend
# ---------------------------------------------------------------------------


def test_progress_empty_options_uses_nixl_agent_config_backends(monkeypatch) -> None:
    created_agents: list[FakeNixlAgent] = []
    configs: list[dict[str, object]] = []

    def make_agent(name: str, cfg: dict[str, object]) -> FakeNixlAgent:
        agent = FakeNixlAgent()
        agent.name = name
        created_agents.append(agent)
        configs.append(cfg)
        return agent

    monkeypatch.setattr(progress_module, "nixl_agent", make_agent)
    monkeypatch.setattr(progress_module, "nixl_agent_config", lambda **kwargs: kwargs)

    progress = _KVCRProgress(
        lambda _: None,
        lambda _, __: ({}, False),
        list,
        lambda: None,
        nixl_agent_name="node",
        nixl_listen_port=5555,
        dram_backends=["UCX"],
        dram_backend_options={"UCX": {}},
    )
    progress._initialize_nixl()

    assert len(created_agents) == 1
    assert configs[0]["backends"] == ["UCX"]
    assert progress._dram_backends == ["UCX"]


def test_progress_non_empty_options_creates_backend_explicitly(monkeypatch) -> None:
    created: list[_ConfigurableNixlAgent] = []

    def make_agent(name: str, cfg: dict[str, object]) -> _ConfigurableNixlAgent:
        agent = _ConfigurableNixlAgent(name, cfg)
        created.append(agent)
        return agent

    monkeypatch.setattr(progress_module, "nixl_agent", make_agent)
    monkeypatch.setattr(progress_module, "nixl_agent_config", lambda **kwargs: kwargs)

    progress = _KVCRProgress(
        lambda _: None,
        lambda _, __: ({}, False),
        list,
        lambda: None,
        nixl_agent_name="node",
        nixl_listen_port=5555,
        dram_backends=["UCX", "LIBFABRIC"],
        dram_backend_options={
            "UCX": {},
            "LIBFABRIC": {
                "provider": "cxi",
                "domain": "cxi0",
                "striped_mem": "1",
            },
        },
        memory_regions=({}, {"": RegionDescriptor(addr=128, size=128, count=2)}),
    )
    progress.start()
    try:
        assert len(created) == 1
        agent = created[0]
        assert agent.config["backends"] == ["UCX"]
        assert agent.created_backends == [
            (
                "LIBFABRIC",
                {
                    "provider": "cxi",
                    "domain": "cxi0",
                    "striped_mem": "true",
                    "num_threads": "4",
                },
            )
        ]
        # prep_xfer_dlist must receive every configured DRAM backend.
        assert agent.prep_backends == [
            ["UCX", "LIBFABRIC"],
            ["UCX", "LIBFABRIC"],
        ]
    finally:
        progress.close()


def test_progress_raises_when_configured_plugin_missing(monkeypatch) -> None:
    def make_agent(name: str, cfg: dict[str, object]) -> _ConfigurableNixlAgent:
        return _ConfigurableNixlAgent(name, cfg, plugins=["UCX"])

    monkeypatch.setattr(progress_module, "nixl_agent", make_agent)
    monkeypatch.setattr(progress_module, "nixl_agent_config", lambda **kwargs: kwargs)

    progress = _KVCRProgress(
        lambda _: None,
        lambda _, __: ({}, False),
        list,
        lambda: None,
        nixl_agent_name="node",
        nixl_listen_port=5555,
        dram_backends=["LIBFABRIC"],
        dram_backend_options={"LIBFABRIC": {"provider": "cxi"}},
    )
    with pytest.raises(RuntimeError, match="NIXL LIBFABRIC plugin is not available"):
        progress._initialize_nixl()


@pytest.mark.parametrize("matches", [True, False])
def test_progress_validates_existing_backend_params(monkeypatch, matches: bool) -> None:
    existing = {"provider": "cxi", "domain": "cxi0" if matches else "cxi1"}
    created: list[_ConfigurableNixlAgent] = []

    def make_agent(name: str, cfg: dict[str, object]) -> _ConfigurableNixlAgent:
        agent = _ConfigurableNixlAgent(
            name, cfg, existing_backends={"LIBFABRIC": existing}
        )
        created.append(agent)
        return agent

    monkeypatch.setattr(progress_module, "nixl_agent", make_agent)
    monkeypatch.setattr(progress_module, "nixl_agent_config", lambda **kwargs: kwargs)

    progress = _KVCRProgress(
        lambda _: None,
        lambda _, __: ({}, False),
        list,
        lambda: None,
        nixl_agent_name="node",
        nixl_listen_port=5555,
        dram_backends=["LIBFABRIC"],
        dram_backend_options={"LIBFABRIC": {"provider": "cxi", "domain": "cxi0"}},
    )
    if matches:
        progress._initialize_nixl()
        assert created[0].created_backends == []
    else:
        with pytest.raises(
            ValueError, match="incompatible options for NIXL backend LIBFABRIC"
        ):
            progress._initialize_nixl()


def test_kvcr_end_to_end_propagates_libfabric_options_to_nixl(monkeypatch) -> None:
    created: list[_ConfigurableNixlAgent] = []

    def make_agent(name: str, cfg: dict[str, object]) -> _ConfigurableNixlAgent:
        agent = _ConfigurableNixlAgent(name, cfg)
        created.append(agent)
        return agent

    monkeypatch.setattr(progress_module, "nixl_agent", make_agent)
    monkeypatch.setattr(progress_module, "nixl_agent_config", lambda **kwargs: kwargs)
    local = ctypes.create_string_buffer(_PAGE_SIZE)
    pinning = FakePrimaryPinning()
    kvcr = KVCR(
        KVCRConfig(
            nixl_agent_name="gh200-node",
            pool_layouts=[("", _PAGE_SIZE)],
            nixl_listen_port=1,
        ),
        KVCRBindings(
            pinning.request_pin,
            pinning.poll_pin_results,
            pinning.release_pin,
            framework_control=FakeBytesControl(),
            key_adapter=_PrefixAdapter(),
        ),
        KVCRBackendConfigs(
            local_dram=LocalDramOptions(
                [("", ctypes.addressof(local), len(local))],
                "LIBFABRIC",
                {"provider": "cxi", "domain": "cxi0"},
            ),
            remote_fw_dram=RemoteFWDramOptions(
                backend="LIBFABRIC",
                backend_options={"provider": "cxi", "striped_mem": "1"},
            ),
        ),
    )
    try:
        assert len(created) == 1
        assert created[0].config["backends"] == []
        assert created[0].created_backends == [
            (
                "LIBFABRIC",
                {
                    "provider": "cxi",
                    "domain": "cxi0",
                    "striped_mem": "true",
                    "num_threads": "4",
                },
            )
        ]
    finally:
        kvcr.close()


# ---------------------------------------------------------------------------
# 4. kvcr-service CLI, _TierConfig, KVCRClient.claim, and _Guard plumbing
# ---------------------------------------------------------------------------


def test_parse_backend_options_helper() -> None:
    assert _parse_backend_options(None) == {}
    assert _parse_backend_options([]) == {}
    assert _parse_backend_options(
        ["provider=cxi", "domain=cxi0", "extra=a=b", "ucx_devices="]
    ) == {
        "provider": "cxi",
        "domain": "cxi0",
        "extra": "a=b",
        "ucx_devices": "",
    }
    with pytest.raises(ValueError, match="KEY=VALUE"):
        _parse_backend_options(["no_equals_sign"])
    with pytest.raises(ValueError, match="non-empty"):
        _parse_backend_options(["=value"])
    with pytest.raises(ValueError, match="non-empty"):
        _parse_backend_options(["   =value"])


def test_service_cli_dram_backend_and_repeatable_options() -> None:
    default_args = _parse_args(_service_cli_args())
    assert default_args.dram_backend is None
    assert default_args.dram_backend_options == {}

    parsed = _parse_args(
        _service_cli_args(
            "--dram-backend",
            "LIBFABRIC",
            "--dram-backend-option",
            "provider=cxi",
            "--dram-backend-option",
            "domain=cxi0",
            "--dram-backend-option",
            "striped_mem=1",
            "--dram-backend-option",
            "num_workers=4",
        )
    )
    assert parsed.dram_backend == "LIBFABRIC"
    assert parsed.dram_backend_options == {
        "provider": "cxi",
        "domain": "cxi0",
        "striped_mem": "true",
        "num_workers": "4",
    }

    without_backend = _parse_args(
        _service_cli_args("--dram-backend-option", "num_workers=2")
    )
    assert without_backend.dram_backend is None
    assert without_backend.dram_backend_options == {"num_workers": "2"}


@pytest.mark.parametrize(
    "bad_cli",
    [
        ("--dram-backend", ""),
        ("--dram-backend", "   "),
        ("--dram-backend-option", "missing_equals"),
        ("--dram-backend-option", "=missing_key"),
        ("--dram-backend-option", "  =blank_key"),
        ("--dram-backend", "LIBFABRIC", "--dram-backend-option", "provider="),
        ("--dram-backend", "LIBFABRIC", "--dram-backend-option", "striped_mem=maybe"),
    ],
)
def test_service_cli_rejects_invalid_dram_backend_flags(
    bad_cli: tuple[str, ...],
) -> None:
    with pytest.raises(SystemExit):
        _parse_args(_service_cli_args(*bad_cli))


def test_tier_config_normalizes_and_validates_backend_options() -> None:
    raw = {"provider": "cxi", "striped_mem": "1"}
    tier = _TierConfig([("pool0", _PAGE_SIZE)], None, "LIBFABRIC", raw)
    assert tier.remote_fw_dram_backend == "LIBFABRIC"
    assert tier.remote_fw_dram_backend_options == {
        "provider": "cxi",
        "striped_mem": "true",
    }
    assert raw == {"provider": "cxi", "striped_mem": "1"}
    decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(tier), type=_TierConfig)
    assert decoded == tier

    with pytest.raises(ValueError, match="non-empty"):
        _TierConfig([("pool0", _PAGE_SIZE)], None, "LIBFABRIC", {"": "x"})
    with pytest.raises(ValueError, match="LIBFABRIC option 'provider'"):
        _TierConfig([("pool0", _PAGE_SIZE)], None, "LIBFABRIC", {"provider": ""})
    with pytest.raises(ValueError, match="invalid boolean option"):
        _G3Config(("/tmp/g3.data",), _PAGE_SIZE, "POSIX", {"use_uring": "bogus"})


def test_client_claim_and_recovery_journal_pass_dram_backend_options(
    monkeypatch, tmp_path: Path
) -> None:
    captured_claim = {}

    class _FakeClient:
        def __init__(self, socket_path: str) -> None:
            captured_claim["socket_path"] = socket_path

        def claim(
            self,
            guard_index,
            pool_layouts,
            compatibility_digest,
            control_bind,
            g3=None,
            remote_fw_dram_backend="UCX",
            remote_fw_dram_backend_options=None,
        ):
            captured_claim["backend"] = remote_fw_dram_backend
            captured_claim["options"] = remote_fw_dram_backend_options
            return Mock(_attachment=Mock(), _pools=())

    monkeypatch.setattr(recovery_journal, "KVCRClient", _FakeClient)
    monkeypatch.setattr(recovery_journal, "read_handback", lambda *_: Mock())
    control = Mock(
        control_bind_address=Mock(return_value=("127.0.0.1", 5555)),
        adopt_listener=Mock(),
    )
    recovery_journal.claim_guarded_pool(
        KVCRConfig("node", [("pool0", _PAGE_SIZE)]),
        KVCRGuardConfig(str(tmp_path / "s.sock"), 0, "digest"),
        KVCRBindings(framework_control=control),
        KVCRBackendConfigs(
            remote_fw_dram=RemoteFWDramOptions(
                backend="LIBFABRIC",
                backend_options={"provider": "efa", "mr_cache_enable": "true"},
            )
        ),
    )
    assert captured_claim["backend"] == "LIBFABRIC"
    assert captured_claim["options"] == {"provider": "efa", "mr_cache_enable": "true"}


def test_guard_enforces_dram_backend_merges_options_and_prepares_core(
    tmp_path: Path, monkeypatch
) -> None:
    pool_dir = tmp_path / "pools"
    pool_dir.mkdir()
    socket_path = Path("/tmp") / f"kvcr-opts-{os.getpid()}-{free_port()}.sock"
    prepared_backends: list[KVCRBackendConfigs] = []

    def fake_core(config, bindings, backends):
        prepared_backends.append(backends)
        core = Mock()
        core.is_quiescent.return_value = True
        core._progress._prepare_ready.is_set.return_value = True
        return core

    def fake_channel(duplicate):
        duplicate.close()
        return Mock(recv=Mock(return_value=[]))

    monkeypatch.setattr(guard_module, "_KVCRCore", fake_core)
    monkeypatch.setattr(
        guard_module.ZmqPeerControlChannel,
        "from_shared_listener",
        staticmethod(fake_channel),
    )

    service = _KVCRService(
        socket_path,
        pool_dir,
        guard_count=1,
        pool_sizes_bytes=(2 * _PAGE_SIZE,),
        compatibility_digest="digest",
        journal_bytes=2 * _PAGE_SIZE,
        dram_backend="LIBFABRIC",
        dram_backend_options={"provider": "cxi", "striped_mem": "1"},
    )
    thread = threading.Thread(target=service.serve_forever)
    thread.start()
    client = KVCRClient(socket_path)
    bind = ("127.0.0.1", free_port())
    try:
        # Mismatched DRAM backend is refused cleanly.
        with pytest.raises(KVCRServiceError, match="expects DRAM backend 'LIBFABRIC'"):
            client.claim(
                0,
                [("pool0", _PAGE_SIZE)],
                "digest",
                bind,
                remote_fw_dram_backend="UCX",
            )

        # Conflicting option value with service-level option is refused cleanly.
        with pytest.raises(
            KVCRServiceError, match="incompatible options for NIXL backend LIBFABRIC"
        ):
            client.claim(
                0,
                [("pool0", _PAGE_SIZE)],
                "digest",
                bind,
                remote_fw_dram_backend="LIBFABRIC",
                remote_fw_dram_backend_options={"provider": "efa"},
            )

        # Compatible claim succeeds and merges service + claim options in Guard core.
        hold = client.claim(
            0,
            [("pool0", _PAGE_SIZE)],
            "digest",
            bind,
            remote_fw_dram_backend="LIBFABRIC",
            remote_fw_dram_backend_options={"domain": "cxi0", "striped_mem": "TRUE"},
        )
        try:
            assert hold.local_dram.backend == "LIBFABRIC"
            assert hold.local_dram.backend_options == {
                "domain": "cxi0",
                "striped_mem": "true",
            }
            assert len(prepared_backends) == 1
            expected_merged = {
                "provider": "cxi",
                "domain": "cxi0",
                "striped_mem": "true",
            }
            assert prepared_backends[0].local_dram is not None
            assert prepared_backends[0].local_dram.backend == "LIBFABRIC"
            assert prepared_backends[0].local_dram.backend_options == expected_merged
            assert prepared_backends[0].remote_fw_dram.backend == "LIBFABRIC"
            assert (
                prepared_backends[0].remote_fw_dram.backend_options == expected_merged
            )
        finally:
            hold.release()
    finally:
        service.shutdown()
        thread.join(timeout=5)
        service.close()
        assert not thread.is_alive()


def test_guard_prepare_core_direct_merges_and_detects_conflicts(monkeypatch) -> None:
    generation = "a" * 32
    spec = KVCRPoolSpec(
        pool_id="pool_0",
        path=f"/tmp/kvcr-pool_0-{generation}",
        generation=generation,
        device=1,
        inode=2,
        mapping_bytes=4 * mmap.PAGESIZE,
        journal_bytes=2 * mmap.PAGESIZE,
    )
    attachment = Mock(address=8192, _spec=spec)
    attachment.mapped_snapshot.return_value = nullcontext(None)
    monkeypatch.setattr(
        guard_module.KVCRPoolAttachment, "attach", lambda *_, **__: attachment
    )
    monkeypatch.setattr(guard_module, "RecoveryJournal", Mock())
    captured: list[KVCRBackendConfigs] = []

    def fake_core(_config, _bindings, backends):
        captured.append(backends)
        return Mock()

    monkeypatch.setattr(guard_module, "_KVCRCore", fake_core)

    guard = guard_module._Guard(
        spec,
        compatibility_digest="digest",
        pool_sizes_bytes=(2 * mmap.PAGESIZE,),
    )
    guard.configure_dram_backend("LIBFABRIC", {"provider": "efa"})
    guard._recovery.prepare()
    guard._recovery.configure([("pool0", mmap.PAGESIZE)])
    guard._configured = _TierConfig(
        [("pool0", mmap.PAGESIZE)],
        None,
        "LIBFABRIC",
        {"domain": "rdmap0s31-rdm", "mr_cache_enable": "1"},
    )
    guard._prepare_core()

    assert len(captured) == 1
    expected = {
        "provider": "efa",
        "domain": "rdmap0s31-rdm",
        "mr_cache_enable": "true",
    }
    assert captured[0].local_dram is not None
    assert captured[0].local_dram.backend == "LIBFABRIC"
    assert captured[0].local_dram.backend_options == expected
    assert captured[0].remote_fw_dram.backend == "LIBFABRIC"
    assert captured[0].remote_fw_dram.backend_options == expected

    # Guard also refuses conflicting service vs tier options in direct _prepare_core().
    guard._configured = _TierConfig(
        [("pool0", mmap.PAGESIZE)],
        None,
        "LIBFABRIC",
        {"provider": "cxi"},
    )
    with pytest.raises(
        KVCRServiceError, match="incompatible options for NIXL backend LIBFABRIC"
    ):
        guard._prepare_core()
    guard._recovery.close()


def test_fake_nixl_agent_compat_with_empty_backend_options() -> None:
    # FakeNixlAgent lacks get_plugin_list/create_backend and must stay compatible.
    kvcr = _new_kvcr(FakeNixlAgent(), FakePrimaryPinning(), FakeBytesControl())
    assert _TierConfig([("", 16)], None).remote_fw_dram_backend_options == {}
    kvcr.close()


# ---------------------------------------------------------------------------
# 5. Adversarial review regression tests (4.1 - 4.5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("backend", "base_options", "thread_key", "default_value", "override_value"),
    [
        ("UCX", {"ucx_devices": "mlx5_0"}, "num_threads", "4", "8"),
        ("LIBFABRIC", {"provider": "efa"}, "num_threads", "4", "6"),
        ("OBJ", {"bucket": "kvcr"}, "num_threads", "4", "2"),
        ("GDS_MT", {"batch_pool_size": "128"}, "thread_count", "4", "8"),
        ("UCCL", {"interface": "eth0"}, "num_cpus", "4", "6"),
    ],
)
def test_progress_injects_default_thread_count_and_respects_override(
    monkeypatch,
    backend: str,
    base_options: dict[str, str],
    thread_key: str,
    default_value: str,
    override_value: str,
) -> None:
    created: list[_ConfigurableNixlAgent] = []

    def make_agent(name: str, cfg: dict[str, object]) -> _ConfigurableNixlAgent:
        agent = _ConfigurableNixlAgent(
            name,
            cfg,
            plugins=["UCX", "LIBFABRIC", "OBJ", "GDS_MT", "UCCL", "CUSTOM"],
        )
        created.append(agent)
        return agent

    monkeypatch.setattr(progress_module, "nixl_agent", make_agent)
    monkeypatch.setattr(progress_module, "nixl_agent_config", lambda **kwargs: kwargs)

    progress_default = _KVCRProgress(
        lambda _: None,
        lambda _, __: ({}, False),
        list,
        lambda: None,
        nixl_agent_name="node-default",
        nixl_listen_port=5555,
        dram_backends=[backend],
        dram_backend_options={backend: dict(base_options)},
    )
    progress_default._initialize_nixl()
    assert created[-1].created_backends == [
        (backend, {**base_options, thread_key: default_value})
    ]

    override_options = {**base_options, thread_key: override_value}
    progress_override = _KVCRProgress(
        lambda _: None,
        lambda _, __: ({}, False),
        list,
        lambda: None,
        nixl_agent_name="node-override",
        nixl_listen_port=5556,
        dram_backends=[backend],
        dram_backend_options={backend: override_options},
    )
    progress_override._initialize_nixl()
    assert created[-1].created_backends == [(backend, override_options)]


def test_progress_does_not_inject_thread_count_for_unknown_backend(monkeypatch) -> None:
    created: list[_ConfigurableNixlAgent] = []

    def make_agent(name: str, cfg: dict[str, object]) -> _ConfigurableNixlAgent:
        agent = _ConfigurableNixlAgent(name, cfg, plugins=["CUSTOM"])
        created.append(agent)
        return agent

    monkeypatch.setattr(progress_module, "nixl_agent", make_agent)
    monkeypatch.setattr(progress_module, "nixl_agent_config", lambda **kwargs: kwargs)

    progress = _KVCRProgress(
        lambda _: None,
        lambda _, __: ({}, False),
        list,
        lambda: None,
        nixl_agent_name="node-custom",
        nixl_listen_port=5555,
        dram_backends=["CUSTOM"],
        dram_backend_options={"CUSTOM": {"mode": "fast"}},
    )
    progress._initialize_nixl()
    assert created[0].created_backends == [("CUSTOM", {"mode": "fast"})]


def test_g3_config_persists_normalized_options_and_prevents_dict_aliasing() -> None:
    raw = {"use_aio": "1"}
    g3_cfg = _G3Config(("/tmp/g3.data",), _PAGE_SIZE, "POSIX", raw)
    assert g3_cfg.backend_options == {"use_aio": "true"}

    raw["use_aio"] = "0"
    raw["extra"] = "mutated"
    assert g3_cfg.backend_options == {"use_aio": "true"}

    default_cfg = _G3Config(("/tmp/g3.data",), _PAGE_SIZE, "POSIX", {})
    assert default_cfg.backend_options == {"use_aio": "true"}
    assert default_cfg == g3_cfg
    decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(g3_cfg), type=_G3Config)
    assert decoded == g3_cfg


def test_g3_stores_normalized_options_and_resists_post_init_mutation(
    tmp_path: Path,
) -> None:
    raw = {"use_uring": "1"}
    config = G3Options(
        paths=(tmp_path / "g3.data",),
        capacity_bytes_per_file=_PAGE_SIZE,
        backend="POSIX",
        backend_options=raw,
    )
    g3 = _G3(Mock(), config, _PAGE_SIZE)
    try:
        assert g3._backend_options == {"use_uring": "true"}

        # Mutate the caller's dict after _G3.__init__().
        raw["use_uring"] = "notabool"
        raw["injected"] = "evil"

        class _MutatingNixlAgent(_ConfigurableNixlAgent):
            def create_backend(self, backend: str, options: dict[str, str]) -> None:
                super().create_backend(backend, options)
                options["corrupted"] = "1"

            def register_memory(self, *args, **kwargs):
                return ("reg", args, kwargs)

            def deregister_memory(self, *args, **kwargs):
                return True

        agent = _MutatingNixlAgent()
        progress = Mock(nixl_agent=agent)
        g3.initialize_progress(progress)
        try:
            assert agent.created_backends == [("POSIX", {"use_uring": "true"})]
            assert g3._backend_options == {"use_uring": "true"}
        finally:
            g3.close_progress()
    finally:
        g3._close_files()


@pytest.mark.parametrize("bad_backend", [" UCX", "UCX ", "\tLIBFABRIC\n"])
def test_validate_backend_options_rejects_backend_surrounding_whitespace(
    bad_backend: str,
) -> None:
    with pytest.raises(ValueError, match="leading or trailing whitespace"):
        validate_backend_options(bad_backend, {})
    with pytest.raises(ValueError, match="leading or trailing whitespace"):
        normalize_backend_options(bad_backend, {})
    with pytest.raises(SystemExit):
        _parse_args(_service_cli_args("--dram-backend", bad_backend))


@pytest.mark.parametrize("bad_key", [" provider", "provider ", "\tuse_aio\n"])
def test_validate_backend_options_rejects_key_surrounding_whitespace(
    bad_key: str,
) -> None:
    with pytest.raises(ValueError, match="leading or trailing whitespace"):
        validate_backend_options("LIBFABRIC", {bad_key: "efa"})
    with pytest.raises(ValueError, match="leading or trailing whitespace"):
        normalize_backend_options("LIBFABRIC", {bad_key: "efa"})
    with pytest.raises(ValueError, match="leading or trailing whitespace"):
        _parse_backend_options([f"{bad_key}=efa"])
    with pytest.raises(SystemExit):
        _parse_args(_service_cli_args("--dram-backend-option", f"{bad_key}=efa"))


def test_service_validates_dram_backend_options_eagerly(tmp_path: Path) -> None:
    pool_dir = tmp_path / "pools"
    pool_dir.mkdir()
    socket_path = tmp_path / "kvcr.sock"
    with pytest.raises(ValueError, match="leading or trailing whitespace"):
        _KVCRService(
            socket_path,
            pool_dir,
            guard_count=1,
            pool_sizes_bytes=(2 * _PAGE_SIZE,),
            compatibility_digest="digest",
            journal_bytes=2 * _PAGE_SIZE,
            dram_backend=" LIBFABRIC ",
        )
    assert list(pool_dir.iterdir()) == []
    assert not socket_path.exists()

    with pytest.raises(ValueError, match="leading or trailing whitespace"):
        _KVCRService(
            socket_path,
            pool_dir,
            guard_count=1,
            pool_sizes_bytes=(2 * _PAGE_SIZE,),
            compatibility_digest="digest",
            journal_bytes=2 * _PAGE_SIZE,
            dram_backend_options={" provider": "efa"},
        )
    assert list(pool_dir.iterdir()) == []
    assert not socket_path.exists()


def test_normalize_libfabric_strips_provider_and_domain_whitespace() -> None:
    assert normalize_backend_options(
        "LIBFABRIC",
        {"provider": " efa ", "domain": "\trdmap0s31-rdm\n", "striped_mem": " 1 "},
    ) == {
        "provider": "efa",
        "domain": "rdmap0s31-rdm",
        "striped_mem": "true",
    }
    assert merge_backend_options(
        ("LIBFABRIC", {"provider": " efa "}),
        ("LIBFABRIC", {"provider": "efa", "domain": " cxi0 "}),
    ) == {"LIBFABRIC": {"provider": "efa", "domain": "cxi0"}}

    parsed = _parse_args(
        _service_cli_args(
            "--dram-backend",
            "LIBFABRIC",
            "--dram-backend-option",
            "provider= efa ",
            "--dram-backend-option",
            "domain= cxi0 ",
        )
    )
    assert parsed.dram_backend_options == {"provider": "efa", "domain": "cxi0"}


def test_guard_refuse_incompatible_compares_effective_merged_dram_options() -> None:
    generation = "b" * 32
    spec = KVCRPoolSpec(
        pool_id="pool_0",
        path=f"/tmp/kvcr-pool_0-{generation}",
        generation=generation,
        device=1,
        inode=2,
        mapping_bytes=4 * mmap.PAGESIZE,
        journal_bytes=2 * mmap.PAGESIZE,
    )
    guard = guard_module._Guard(
        spec,
        compatibility_digest="digest",
        pool_sizes_bytes=(2 * mmap.PAGESIZE,),
    )
    guard.configure_dram_backend("LIBFABRIC", {"provider": "efa"})

    tier_empty = _TierConfig([("pool0", _PAGE_SIZE)], None, "LIBFABRIC", {})
    tier_explicit = _TierConfig(
        [("pool0", _PAGE_SIZE)], None, "LIBFABRIC", {"provider": "efa"}
    )
    tier_padded = _TierConfig(
        [("pool0", _PAGE_SIZE)], None, "LIBFABRIC", {"provider": " efa "}
    )

    # First claim with {}, replacement with {"provider": "efa"} or padded equivalent.
    guard._configured = tier_empty
    guard._refuse_incompatible(tier_explicit)
    guard._refuse_incompatible(tier_padded)

    # Reverse order: first claim with {"provider": "efa"}, replacement with {}.
    guard._configured = tier_explicit
    guard._refuse_incompatible(tier_empty)

    # Genuinely conflicting option with service config is still refused.
    tier_conflict = _TierConfig(
        [("pool0", _PAGE_SIZE)], None, "LIBFABRIC", {"provider": "cxi"}
    )
    with pytest.raises(
        KVCRServiceError, match="incompatible options for NIXL backend LIBFABRIC"
    ):
        guard._refuse_incompatible(tier_conflict)

    # Extra differing option changes effective merged options and is refused.
    tier_extra = _TierConfig(
        [("pool0", _PAGE_SIZE)],
        None,
        "LIBFABRIC",
        {"provider": "efa", "domain": "rdmap0s31-rdm"},
    )
    with pytest.raises(
        guard_module.RecoveryMirrorError,
        match="KVCR pool was claimed with another tier configuration",
    ):
        guard._refuse_incompatible(tier_extra)

    # Different pool_layouts is still refused.
    tier_diff_layout = _TierConfig(
        [("pool0", 2 * _PAGE_SIZE)], None, "LIBFABRIC", {"provider": "efa"}
    )
    with pytest.raises(
        guard_module.RecoveryMirrorError,
        match="KVCR pool was claimed with another tier configuration",
    ):
        guard._refuse_incompatible(tier_diff_layout)

    # Different G3 config is still refused.
    tier_diff_g3 = _TierConfig(
        [("pool0", _PAGE_SIZE)],
        _G3Config(("/tmp/g3.data",), _PAGE_SIZE, "POSIX", {}),
        "LIBFABRIC",
        {"provider": "efa"},
    )
    with pytest.raises(
        guard_module.RecoveryMirrorError,
        match="KVCR pool was claimed with another tier configuration",
    ):
        guard._refuse_incompatible(tier_diff_g3)


def test_service_accepts_replacement_worker_matching_effective_merged_options(
    tmp_path: Path, monkeypatch
) -> None:
    pool_dir = tmp_path / "pools"
    pool_dir.mkdir()
    socket_path = Path("/tmp") / f"kvcr-merge-{os.getpid()}-{free_port()}.sock"
    prepared_backends: list[KVCRBackendConfigs] = []

    def fake_core(config, bindings, backends):
        prepared_backends.append(backends)
        core = Mock()
        core.is_quiescent.return_value = True
        core._progress._prepare_ready.is_set.return_value = True
        return core

    def fake_channel(duplicate):
        duplicate.close()
        return Mock(recv=Mock(return_value=[]))

    monkeypatch.setattr(guard_module, "_KVCRCore", fake_core)
    monkeypatch.setattr(
        guard_module.ZmqPeerControlChannel,
        "from_shared_listener",
        staticmethod(fake_channel),
    )

    service = _KVCRService(
        socket_path,
        pool_dir,
        guard_count=1,
        pool_sizes_bytes=(2 * _PAGE_SIZE,),
        compatibility_digest="digest",
        journal_bytes=2 * _PAGE_SIZE,
        dram_backend="LIBFABRIC",
        dram_backend_options={"provider": "efa"},
    )
    thread = threading.Thread(target=service.serve_forever)
    thread.start()
    client = KVCRClient(socket_path)
    bind = ("127.0.0.1", free_port())
    try:
        # Worker 1 claims with {} while service supplies {"provider": "efa"}.
        hold1 = client.claim(
            0,
            [("pool0", _PAGE_SIZE)],
            "digest",
            bind,
            remote_fw_dram_backend="LIBFABRIC",
            remote_fw_dram_backend_options={},
        )
        hold1.release()

        # Replacement Worker 2 claims with {"provider": "efa"} (same effective opts).
        hold2 = client.claim(
            0,
            [("pool0", _PAGE_SIZE)],
            "digest",
            bind,
            remote_fw_dram_backend="LIBFABRIC",
            remote_fw_dram_backend_options={"provider": "efa"},
        )
        try:
            assert len(prepared_backends) == 2
            assert prepared_backends[0].local_dram.backend_options == {
                "provider": "efa"
            }
            assert prepared_backends[1].local_dram.backend_options == {
                "provider": "efa"
            }
        finally:
            hold2.release()

        # Worker 3 adds an extra option -> effective options differ -> refused.
        with pytest.raises(
            KVCRServiceError,
            match="KVCR pool was claimed with another tier configuration",
        ):
            client.claim(
                0,
                [("pool0", _PAGE_SIZE)],
                "digest",
                bind,
                remote_fw_dram_backend="LIBFABRIC",
                remote_fw_dram_backend_options={"provider": "efa", "domain": "efa0"},
            )
    finally:
        service.shutdown()
        thread.join(timeout=5)
        service.close()
        assert not thread.is_alive()
