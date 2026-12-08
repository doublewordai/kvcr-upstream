# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Unit and Guard-lifecycle tests for KVCR inventory_snapshot()."""

import ctypes
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import zmq
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    FakePrimaryPinning,
    _buffer_region,
    _invalidate,
    _mem_descriptor,
    _new_kvcr,
    _new_local_kvcr,
    _poll_until,
    _recovered_record,
    _use_nixl_agent,
    _wait_until,
    free_port,
)

from kvcr import KVCR, KVCRBindings
from kvcr.backends.local_disk import _G3Residency
from kvcr.backends.local_dram_pools import _LocalDramResidency, _LocalDramState
from kvcr.config import (
    G3Options,
    KVCRBackendConfigs,
    KVCRConfig,
    KVCRGuardConfig,
    LocalDramOptions,
    RemoteFWDramOptions,
)
from kvcr.policy import G3FIFOPolicy
from kvcr.runtime import progress as kvcr_progress
from kvcr.runtime.control_channels import ZmqPeerControlChannel
from kvcr.runtime.core import _BlockRecord, _snapshot_block_records
from kvcr.service.guard import (
    _POLL_SECONDS,
    _SNAPSHOT_MAX_POLL_BATCHES,
    _Command,
    _Guard,
    _Phase,
)
from kvcr.service.memory import KVCRPoolSpec
from kvcr.service.recovery_journal import _RecoveryMirror
from kvcr.service.server import _KVCRService
from kvcr.types import (
    BlockKey,
    CacheTier,
    InventoryEvent,
    QueryStatus,
    RegionDescriptor,
)

_TIMEOUT_SECONDS = 5
_DIGEST = "02" * 32
_KEY_ADAPTER = SimpleNamespace(encode_to_router=lambda key: key[-1])


class _FileBackedNixlAgent(FakeNixlAgent):
    """Fake NIXL agent backed by real files for G3 and memmove for local DRAM."""

    def __init__(self) -> None:
        super().__init__(b"snapshot-guard-md")
        self.state = "DONE"
        self.backends: dict[str, dict[str, str]] = {}

    def create(self, name: str, _config: object) -> "_FileBackedNixlAgent":
        self.name = name
        return self

    def get_plugin_list(self) -> list[str]:
        return ["MOCK"]

    def create_backend(self, backend: str, options: dict[str, str]) -> None:
        self.backends[backend] = dict(options)

    def get_backend_params(self, backend: str) -> dict[str, str]:
        return self.backends[backend]

    def register_memory(self, descs, mem_type="DRAM", backends=None):
        return super().register_memory(descs, mem_type)

    def deregister_memory(self, handle, backends=None):
        return super().deregister_memory(handle)

    def transfer(self, handle):
        operation, local_descs, local_indices, remote_descs, _, _ = self.xfers[
            handle - 1
        ]
        if self.xfer_backends[handle - 1] != ["MOCK"]:
            return super().transfer(handle)
        self.transfers.append(handle)
        for index in local_indices:
            address, memory_bytes, _ = local_descs[index]
            offset, file_bytes, direct_fd = remote_descs[index]
            byte_count = min(memory_bytes, file_bytes)
            fd = os.open(f"/proc/self/fd/{direct_fd}", os.O_RDWR | os.O_CLOEXEC)
            try:
                if operation == "WRITE":
                    os.pwrite(fd, ctypes.string_at(address, byte_count), offset)
                else:
                    data = os.pread(fd, byte_count, offset)
                    ctypes.memmove(address, data, len(data))
            finally:
                os.close(fd)
        return self.state


def _new_g3_kvcr(
    tmp_path: Path,
    local: ctypes.Array,
    *,
    agent: _FileBackedNixlAgent | None = None,
    slot_count: int = 2,
    g3_slot_count: int = 3,
    framework_regions: list[RegionDescriptor] | None = None,
    inventory_sink=None,
) -> tuple[KVCR, _FileBackedNixlAgent]:
    page_size = os.sysconf("SC_PAGE_SIZE")
    nixl_agent = agent or _FileBackedNixlAgent()
    kvcr = _new_kvcr(
        nixl_agent,
        FakePrimaryPinning(),
        FakeBytesControl(),
        config=KVCRConfig(
            nixl_agent_name="target",
            pool_layouts=[("", len(local) // slot_count)],
        ),
        local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))]),
        g3=G3Options(
            paths=(tmp_path / "g3.data",),
            capacity_bytes_per_file=page_size * g3_slot_count,
            backend="MOCK",
        ),
        policy=G3FIFOPolicy(),
        inventory_sink=inventory_sink,
        framework_regions=framework_regions,
    )
    return kvcr, nixl_agent


def _deposit_and_wait(
    kvcr: KVCR,
    key: BlockKey,
    refs: list,
    *,
    no_evict: bool = False,
    expected_layout: list[str] | None = None,
):
    op = kvcr.deposit(
        {key: refs},
        no_evict=no_evict,
        expected_layout=expected_layout,
    )
    results = dict(_poll_until(kvcr, bool))
    assert results[op][key].success, key
    return results[op][key]


def test_inventory_snapshot_empty_closed_and_failed() -> None:
    agent = FakeNixlAgent()
    agent.state = "DONE"
    local = ctypes.create_string_buffer(32)
    source = ctypes.create_string_buffer(16)
    kvcr = _new_local_kvcr(
        agent,
        local,
        slot_count=2,
        framework_regions=[_buffer_region(source, 16)],
    )
    assert kvcr.inventory_snapshot() == []

    # Framework-only KVCR (no managed local DRAM / G3) also snapshots empty.
    fw_only = _new_kvcr(FakeNixlAgent(), FakePrimaryPinning(), FakeBytesControl())
    assert fw_only.inventory_snapshot() == []

    # Deposit a block, then verify failed progress raises and closed returns [].
    key = BlockKey(b"k1")
    _deposit_and_wait(kvcr, key, [_mem_descriptor()])
    assert kvcr.inventory_snapshot() == [
        InventoryEvent((key,), CacheTier.LOCAL_G2, False)
    ]

    kvcr._core._progress._failure = RuntimeError("progress boom")
    try:
        with pytest.raises(RuntimeError, match="progress boom"):
            kvcr.inventory_snapshot()
    finally:
        kvcr._core._progress._failure = None

    kvcr.close()
    assert kvcr.inventory_snapshot() == []


def test_inventory_snapshot_local_g2_deterministic_ordering() -> None:
    agent = FakeNixlAgent()
    agent.state = "DONE"
    local = ctypes.create_string_buffer(64)
    source = ctypes.create_string_buffer(16)
    kvcr = _new_local_kvcr(
        agent,
        local,
        slot_count=4,
        framework_regions=[_buffer_region(source, 16)],
    )

    # Deposit in non-lexicographic order.
    keys = [BlockKey(b"k-zeta"), BlockKey(b"k-alpha"), BlockKey(b"k-mid")]
    for key in keys:
        _deposit_and_wait(kvcr, key, [_mem_descriptor()])

    assert kvcr.inventory_snapshot() == [
        InventoryEvent(
            (BlockKey(b"k-alpha"), BlockKey(b"k-mid"), BlockKey(b"k-zeta")),
            CacheTier.LOCAL_G2,
            False,
        )
    ]


def test_inventory_snapshot_tiers_filter_and_validation(tmp_path: Path) -> None:
    page_size = os.sysconf("SC_PAGE_SIZE")
    local = ctypes.create_string_buffer(page_size)
    source = ctypes.create_string_buffer(page_size)
    kvcr, _ = _new_g3_kvcr(
        tmp_path,
        local,
        slot_count=1,
        g3_slot_count=2,
        framework_regions=[_buffer_region(source, page_size)],
    )

    k1 = BlockKey(b"k1")
    k2 = BlockKey(b"k2")
    _deposit_and_wait(kvcr, k1, [_mem_descriptor()])
    _deposit_and_wait(kvcr, k2, [_mem_descriptor()])

    expected_g2 = InventoryEvent((k2,), CacheTier.LOCAL_G2, False)
    expected_g3 = InventoryEvent((k1,), CacheTier.G3, False)

    assert kvcr.inventory_snapshot() == [expected_g2, expected_g3]
    assert kvcr.inventory_snapshot(tiers=(CacheTier.LOCAL_G2,)) == [expected_g2]
    assert kvcr.inventory_snapshot(tiers=(CacheTier.G3,)) == [expected_g3]
    # Reversed and duplicate tier arguments still produce canonical order.
    assert kvcr.inventory_snapshot(
        tiers=[CacheTier.G3, CacheTier.LOCAL_G2, CacheTier.G3]
    ) == [expected_g2, expected_g3]
    assert kvcr.inventory_snapshot(tiers=()) == []

    for invalid in (
        (CacheTier.FW_G1,),
        (CacheTier.FW_G2,),
        (CacheTier.REMOTE_G2,),
        (CacheTier.LOCAL_G2, CacheTier.FW_G1),
        ("DRAM",),
        (None,),
    ):
        with pytest.raises(ValueError, match="LOCAL_G2"):
            kvcr.inventory_snapshot(tiers=invalid)  # type: ignore[arg-type]


def test_inventory_snapshot_multi_tier_and_dual_residency(tmp_path: Path) -> None:
    page_size = os.sysconf("SC_PAGE_SIZE")
    local = ctypes.create_string_buffer(2 * page_size)
    source = ctypes.create_string_buffer(page_size)
    kvcr, _ = _new_g3_kvcr(
        tmp_path,
        local,
        slot_count=2,
        g3_slot_count=3,
        framework_regions=[_buffer_region(source, page_size)],
    )

    k_d = BlockKey(b"block-d")
    k_b = BlockKey(b"block-b")
    k_c = BlockKey(b"block-c")
    k_a = BlockKey(b"block-a")
    for key, marker in ((k_d, b"D"), (k_b, b"B"), (k_c, b"C"), (k_a, b"A")):
        ctypes.memmove(ctypes.addressof(source), marker * page_size, page_size)
        _deposit_and_wait(kvcr, key, [_mem_descriptor()])

    # FIFO spilled k_d and k_b to G3; k_c and k_a remain in LOCAL_G2.
    assert kvcr.inventory_snapshot() == [
        InventoryEvent((k_a, k_c), CacheTier.LOCAL_G2, False),
        InventoryEvent((k_b, k_d), CacheTier.G3, False),
    ]

    # Fetch k_d from G3 back into LOCAL_G2 (evicting k_c to G3).
    fetch_op = kvcr.fetch([k_d])
    fetch_res = dict(_poll_until(kvcr, bool))[fetch_op][k_d]
    assert fetch_res.success and fetch_res.release_handle is not None
    handle = fetch_res.release_handle
    assert kvcr.release([handle]) == [(handle, True)]

    # k_a is LOCAL_G2-only, k_b and k_c are G3-only, and k_d is in BOTH tiers.
    assert kvcr.inventory_snapshot() == [
        InventoryEvent((k_a, k_d), CacheTier.LOCAL_G2, False),
        InventoryEvent((k_b, k_c, k_d), CacheTier.G3, False),
    ]
    assert kvcr.inventory_snapshot(tiers=(CacheTier.LOCAL_G2,)) == [
        InventoryEvent((k_a, k_d), CacheTier.LOCAL_G2, False)
    ]
    assert kvcr.inventory_snapshot(tiers=(CacheTier.G3,)) == [
        InventoryEvent((k_b, k_c, k_d), CacheTier.G3, False)
    ]


def test_inventory_snapshot_g2_to_g3_eviction_transition(tmp_path: Path) -> None:
    page_size = os.sysconf("SC_PAGE_SIZE")
    local = ctypes.create_string_buffer(page_size)
    source = ctypes.create_string_buffer(page_size)
    agent = _FileBackedNixlAgent()
    kvcr, _ = _new_g3_kvcr(
        tmp_path,
        local,
        agent=agent,
        slot_count=1,
        g3_slot_count=2,
        framework_regions=[_buffer_region(source, page_size)],
    )

    k1 = BlockKey(b"k1")
    k2 = BlockKey(b"k2")
    _deposit_and_wait(kvcr, k1, [_mem_descriptor()])
    assert kvcr.inventory_snapshot() == [
        InventoryEvent((k1,), CacheTier.LOCAL_G2, False)
    ]

    # Hold the G3 store transfer in PROC so k1 is in _pending_keys before commit.
    agent.state = "PROC"
    op2 = kvcr.deposit({k2: [_mem_descriptor()]})
    _wait_until(lambda: k1 in kvcr._core._g3._pending_keys)
    assert kvcr.inventory_snapshot() == [
        InventoryEvent((k1,), CacheTier.LOCAL_G2, False)
    ]

    # Complete the G3 spill and k2 deposit: k1 moves from LOCAL_G2 to G3.
    agent.state = "DONE"
    results = dict(_poll_until(kvcr, bool))
    assert results[op2][k2].success
    assert kvcr.inventory_snapshot() == [
        InventoryEvent((k2,), CacheTier.LOCAL_G2, False),
        InventoryEvent((k1,), CacheTier.G3, False),
    ]


def test_inventory_snapshot_excludes_partial_multipart_deposits() -> None:
    agent = FakeNixlAgent()
    agent.state = "DONE"
    local = ctypes.create_string_buffer(64)
    source = ctypes.create_string_buffer(32)
    kvcr = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        FakeBytesControl(),
        config=KVCRConfig(
            nixl_agent_name="target",
            pool_layouts=[("a", 16)],
        ),
        local_dram=LocalDramOptions([("a", ctypes.addressof(local), len(local))]),
        framework_regions=[
            RegionDescriptor(
                addr=ctypes.addressof(source), size=16, count=2, label="a:*"
            )
        ],
    )

    key = BlockKey(b"multi-part")
    layout = ["a:0", "a:1"]

    # Deposit only part a:0; state becomes READY but a:1 is still pending.
    _deposit_and_wait(
        kvcr,
        key,
        [_mem_descriptor(element_index=0, label="a:0")],
        expected_layout=layout,
    )
    record = kvcr._core._block_record_map[key]
    assert record.local_dram is not None
    assert record.local_dram.state is _LocalDramState.READY
    assert record.local_dram.pending_labels == {"a:1"}
    assert kvcr.query((key,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    assert kvcr.inventory_snapshot() == []

    # Deposit the remaining part a:1; the complete block now appears.
    _deposit_and_wait(
        kvcr,
        key,
        [_mem_descriptor(element_index=1, label="a:1")],
        expected_layout=layout,
    )
    assert kvcr.inventory_snapshot() == [
        InventoryEvent((key,), CacheTier.LOCAL_G2, False)
    ]


def test_inventory_snapshot_excludes_pending_invalidation(tmp_path: Path) -> None:
    page_size = os.sysconf("SC_PAGE_SIZE")
    local = ctypes.create_string_buffer(2 * page_size)
    source = ctypes.create_string_buffer(page_size)
    kvcr, _ = _new_g3_kvcr(
        tmp_path,
        local,
        slot_count=2,
        g3_slot_count=2,
        framework_regions=[_buffer_region(source, page_size)],
    )

    k1 = BlockKey(b"k1")
    k2 = BlockKey(b"k2")
    k3 = BlockKey(b"k3")
    for key in (k1, k2, k3):
        _deposit_and_wait(kvcr, key, [_mem_descriptor()])
    # Fetch k1 back so it resides in both LOCAL_G2 and G3 with an active reader claim.
    fetch_op = kvcr.fetch([k1])
    fetch_res = dict(_poll_until(kvcr, bool))[fetch_op][k1]
    assert fetch_res.success and fetch_res.release_handle is not None
    assert kvcr.inventory_snapshot() == [
        InventoryEvent((k1, k3), CacheTier.LOCAL_G2, False),
        InventoryEvent((k1, k2), CacheTier.G3, False),
    ]

    # Submit G2-only invalidation while the fetch claim holds k1 open.
    _invalidate(kvcr, [k1])
    record = kvcr._core._block_record_map[k1]
    assert record.pending_invalidation is True
    assert record.local_dram is not None
    assert record.g3 is not None
    # G2-only pending invalidation hides k1 from LOCAL_G2 while keeping G3 intact.
    assert kvcr.inventory_snapshot() == [
        InventoryEvent((k3,), CacheTier.LOCAL_G2, False),
        InventoryEvent((k1, k2), CacheTier.G3, False),
    ]

    # When an invalidation handler reports G3 is also targeted, hide k1 from G3 too.
    kvcr._core._invalidation_handler.targets_g3 = lambda key: key == k1
    try:
        assert kvcr.inventory_snapshot() == [
            InventoryEvent((k3,), CacheTier.LOCAL_G2, False),
            InventoryEvent((k2,), CacheTier.G3, False),
        ]
        # When targets_g3 returns False, G3 residency remains visible.
        kvcr._core._invalidation_handler.targets_g3 = lambda _key: False
        assert kvcr.inventory_snapshot() == [
            InventoryEvent((k3,), CacheTier.LOCAL_G2, False),
            InventoryEvent((k1, k2), CacheTier.G3, False),
        ]
    finally:
        del kvcr._core._invalidation_handler.targets_g3

    # Reopening a cancelled invalidation restores k1 to LOCAL_G2 immediately.
    with kvcr._core._state_lock:
        kvcr._core._invalidation_handler.reopen([k1])
    assert kvcr.inventory_snapshot() == [
        InventoryEvent((k1, k3), CacheTier.LOCAL_G2, False),
        InventoryEvent((k1, k2), CacheTier.G3, False),
    ]

    # Re-invalidate and release the reader claim: G2 copy drops, G3 remains.
    _invalidate(kvcr, [k1])
    handle = fetch_res.release_handle
    assert kvcr.release([handle]) == [(handle, True)]
    assert kvcr.inventory_snapshot() == [
        InventoryEvent((k3,), CacheTier.LOCAL_G2, False),
        InventoryEvent((k1, k2), CacheTier.G3, False),
    ]


def test_snapshot_block_records_g3_pending_invalidation_cases() -> None:
    k_g3_only = BlockKey(b"k-g3-only")
    k_dual = BlockKey(b"k-dual")
    k_ready = BlockKey(b"k-ready")
    g3_only_rec = _recovered_record(g3=0)
    g3_only_rec.pending_invalidation = True
    dual_rec = _recovered_record(g2=[("", 0)], g3=1)
    dual_rec.pending_invalidation = True
    ready_rec = _recovered_record(g2=[("", 1)], g3=2)
    records = {
        k_g3_only: g3_only_rec,
        k_dual: dual_rec,
        k_ready: ready_rec,
    }
    tiers = (CacheTier.LOCAL_G2, CacheTier.G3)

    # Without g3_pending_check: G3-only pending invalidation hides G3, while
    # dual-resident pending invalidation hides LOCAL_G2 and keeps G3.
    assert _snapshot_block_records(records, tiers) == [
        InventoryEvent((k_ready,), CacheTier.LOCAL_G2, False),
        InventoryEvent((k_dual, k_ready), CacheTier.G3, False),
    ]

    # With g3_pending_check returning True for k_dual: k_dual is hidden from G3 too.
    assert _snapshot_block_records(
        records, tiers, g3_pending_check=lambda key: key == k_dual
    ) == [
        InventoryEvent((k_ready,), CacheTier.LOCAL_G2, False),
        InventoryEvent((k_g3_only, k_ready), CacheTier.G3, False),
    ]

    # With g3_pending_check returning True for both pending keys: both hidden from G3.
    assert _snapshot_block_records(
        records, tiers, g3_pending_check=lambda key: key in (k_g3_only, k_dual)
    ) == [
        InventoryEvent((k_ready,), CacheTier.LOCAL_G2, False),
        InventoryEvent((k_ready,), CacheTier.G3, False),
    ]


def test_inventory_snapshot_excludes_non_ready_and_mismatched_states() -> None:
    agent = FakeNixlAgent()
    agent.state = "DONE"
    local = ctypes.create_string_buffer(64)
    source = ctypes.create_string_buffer(16)
    kvcr = _new_local_kvcr(
        agent,
        local,
        slot_count=4,
        framework_regions=[_buffer_region(source, 16)],
    )

    k_ready = BlockKey(b"k-ready")
    k_retire = BlockKey(b"k-retire")
    k_filling = BlockKey(b"k-filling")
    _deposit_and_wait(kvcr, k_ready, [_mem_descriptor()])
    _deposit_and_wait(kvcr, k_retire, [_mem_descriptor()])

    # Hold a fetch claim on k_retire and mark retire_on_release.
    fetch_op = kvcr.fetch([k_retire])
    fetch_res = dict(_poll_until(kvcr, bool))[fetch_op][k_retire]
    assert fetch_res.success and fetch_res.release_handle is not None
    with kvcr._core._state_lock:
        kvcr._core._local_dram._pools.retire_sources((k_retire,))

    # Start a deposit for k_filling and keep it in FILLING state.
    agent.state = "PROC"
    fill_op = kvcr.deposit({k_filling: [_mem_descriptor()]})
    filling_dram = kvcr._core._block_record_map[k_filling].local_dram
    assert filling_dram is not None and filling_dram.state is _LocalDramState.FILLING

    # Inject synthetic DISCARDING and layout-mismatched records to verify guards.
    k_discarding = BlockKey(b"k-discarding")
    k_mismatch = BlockKey(b"k-mismatch")
    with kvcr._core._state_lock:
        kvcr._core._block_record_map[k_discarding] = _BlockRecord(
            local_dram=_LocalDramResidency([("", 3)], _LocalDramState.DISCARDING)
        )
        kvcr._core._block_record_map[k_mismatch] = _BlockRecord(
            local_dram=_LocalDramResidency(
                [("", 3)], _LocalDramState.READY, key_layout=("", "")
            )
        )

    assert kvcr.inventory_snapshot() == [
        InventoryEvent((k_ready,), CacheTier.LOCAL_G2, False)
    ]

    # Clean up synthetic entries and finish in-flight work before fixture teardown.
    with kvcr._core._state_lock:
        kvcr._core._block_record_map.pop(k_discarding)
        kvcr._core._block_record_map.pop(k_mismatch)
    agent.state = "DONE"
    assert dict(_poll_until(kvcr, bool))[fill_op][k_filling].success
    handle = fetch_res.release_handle
    assert kvcr.release([handle]) == [(handle, True)]
    assert kvcr.inventory_snapshot() == [
        InventoryEvent((k_filling, k_ready), CacheTier.LOCAL_G2, False)
    ]


def test_guard_inventory_snapshot_states_and_reservation_safety() -> None:
    spec = KVCRPoolSpec(
        pool_id="pool_0",
        path="/tmp/kvcr-pool_0-" + "b" * 32,
        generation="b" * 32,
        device=0,
        inode=0,
        mapping_bytes=8192 + 64,
        journal_bytes=8192,
    )
    guard = _Guard(
        spec,
        compatibility_digest=_DIGEST,
        pool_sizes_bytes=(spec.data_bytes,),
    )
    # Unconfigured guard with no mirror returns [].
    assert guard.inventory_snapshot() == []
    assert guard.inventory_snapshot(include_retained_g3=True) == []

    # Standby mirror with LOCAL_G2-only, G3-only, and dual-resident keys.
    k_g2 = BlockKey(b"k-g2")
    k_g3 = BlockKey(b"k-g3")
    k_both = BlockKey(b"k-both")
    mirror = _RecoveryMirror(("",))
    mirror.adopt(
        {
            k_g2: _recovered_record(g2=[("", 0)]),
            k_g3: _recovered_record(g3=0),
            k_both: _recovered_record(g2=[("", 1)], g3=1),
        }
    )
    guard._recovery.mirror = mirror
    guard._phase = _Phase.PRIMARY

    assert guard.inventory_snapshot() == [
        InventoryEvent((k_both, k_g2), CacheTier.LOCAL_G2, False)
    ]
    assert guard.inventory_snapshot(include_retained_g3=True) == [
        InventoryEvent((k_both, k_g2), CacheTier.LOCAL_G2, False),
        InventoryEvent((k_both, k_g3), CacheTier.G3, False),
    ]

    # Serving guard splits retained G3 out of core._block_record_map.
    serving_core = Mock()
    serving_core.inventory_snapshot.return_value = [
        InventoryEvent((k_both, k_g2), CacheTier.LOCAL_G2, False)
    ]
    guard._core = serving_core
    guard._serving = True
    guard._recovery._g3_records = {
        k_g3: _G3Residency(("",), (0,)),
        k_both: _G3Residency(("",), (1,)),
    }
    assert guard.inventory_snapshot() == [
        InventoryEvent((k_both, k_g2), CacheTier.LOCAL_G2, False)
    ]
    assert guard.inventory_snapshot(include_retained_g3=True) == [
        InventoryEvent((k_both, k_g2), CacheTier.LOCAL_G2, False),
        InventoryEvent((k_both, k_g3), CacheTier.G3, False),
    ]
    serving_core.inventory_snapshot.assert_called_with(tiers=(CacheTier.LOCAL_G2,))

    # Verify read-only actor dispatch never clobbers an active transition reservation.
    observed_reserved: list[_Phase | None] = []
    guard._reserved = _Phase.CLAIMING
    cmd = _Command("inventory_snapshot", (True,))
    guard._commands.put(cmd)
    guard._commands.put(_Command("close"))
    guard._close = Mock(  # type: ignore[method-assign]
        side_effect=lambda: observed_reserved.append(guard._reserved)
    )
    guard._ops["close"] = guard._close
    guard._serve_commands()
    assert observed_reserved == [_Phase.CLAIMING]
    assert cmd.future.result(timeout=1) == [
        InventoryEvent((k_both, k_g2), CacheTier.LOCAL_G2, False),
        InventoryEvent((k_both, k_g3), CacheTier.G3, False),
    ]
    # Failed guard propagates its failure; closed guard returns [].
    guard._phase = _Phase.CLOSED
    guard._closed = True
    assert guard.inventory_snapshot() == []

    guard._closed = False
    guard._phase = _Phase.FAILED
    guard._failure = RuntimeError("guard failed")
    with pytest.raises(RuntimeError, match="guard failed"):
        guard.inventory_snapshot()


def _new_test_guard() -> _Guard:
    spec = KVCRPoolSpec(
        pool_id="pool_0",
        path="/tmp/kvcr-pool_0-" + "c" * 32,
        generation="c" * 32,
        device=0,
        inode=0,
        mapping_bytes=8192 + 64,
        journal_bytes=8192,
    )
    return _Guard(
        spec,
        compatibility_digest=_DIGEST,
        pool_sizes_bytes=(spec.data_bytes,),
    )


def test_guard_rapid_inventory_snapshot_does_not_starve_maintenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Back-to-back inventory_snapshot commands still run _observe_holder and _poll."""
    guard = _new_test_guard()
    k1 = BlockKey(b"k1")
    mirror = _RecoveryMirror(("",))
    mirror.adopt({k1: _recovered_record(g2=[("", 0)])})
    guard._recovery.mirror = mirror
    guard._phase = _Phase.PRIMARY

    now = [100.0]

    def fake_monotonic() -> float:
        return now[0]

    monkeypatch.setattr("kvcr.service.guard.time.monotonic", fake_monotonic)

    observe_calls = 0
    poll_calls = 0

    def fake_observe() -> None:
        nonlocal observe_calls
        observe_calls += 1

    def fake_poll() -> bool:
        nonlocal poll_calls
        poll_calls += 1
        return False

    orig_snapshot = guard._inventory_snapshot

    def timed_snapshot(include_retained_g3: bool = False) -> list[InventoryEvent]:
        # Each snapshot advances monotonic time by half a poll interval, so
        # every two back-to-back commands must trigger maintenance even though
        # the command queue is never empty.
        now[0] += _POLL_SECONDS * 0.6
        return orig_snapshot(include_retained_g3)

    guard._observe_holder = fake_observe  # type: ignore[method-assign]
    guard._poll = fake_poll  # type: ignore[method-assign]
    guard._ops["inventory_snapshot"] = timed_snapshot
    guard._ops["close"] = lambda: None

    commands = [_Command("inventory_snapshot", (False,)) for _ in range(6)]
    for cmd in commands:
        guard._commands.put(cmd)
    guard._commands.put(_Command("close"))

    guard._serve_commands()

    for cmd in commands:
        assert cmd.future.result(timeout=1) == [
            InventoryEvent((k1,), CacheTier.LOCAL_G2, False)
        ]
    assert observe_calls >= 3
    assert poll_calls == observe_calls


def test_guard_inventory_snapshot_drains_recovery_poll_before_mirror_read() -> None:
    """Non-serving Guard snapshots poll freshly journaled primary updates first."""
    guard = _new_test_guard()
    k_existing = BlockKey(b"k-existing")
    k_fresh = BlockKey(b"k-fresh")
    mirror = _RecoveryMirror(("",))
    mirror.adopt({k_existing: _recovered_record(g2=[("", 0)])})
    guard._recovery.mirror = mirror
    guard._phase = _Phase.PRIMARY

    polled = 0

    def fake_poll() -> bool:
        nonlocal polled
        polled += 1
        if polled == 1:
            mirror.adopt(
                {
                    k_existing: _recovered_record(g2=[("", 0)]),
                    k_fresh: _recovered_record(g2=[("", 1)], g3=0),
                }
            )
        elif polled == 2:
            # Simulate recovery being dropped on a corrupt journal frame.
            guard._recovery.mirror = None
        return False

    guard._recovery.poll = fake_poll  # type: ignore[method-assign]

    assert guard.inventory_snapshot(include_retained_g3=True) == [
        InventoryEvent((k_existing, k_fresh), CacheTier.LOCAL_G2, False),
        InventoryEvent((k_fresh,), CacheTier.G3, False),
    ]
    assert polled == 1
    assert guard.inventory_snapshot(include_retained_g3=True) == []
    assert polled == 2


def test_guard_inventory_snapshot_drains_multi_batch_and_bounds_polling() -> None:
    """Snapshot drains multi-batch journal bursts but caps polling against floods."""
    guard = _new_test_guard()
    k1 = BlockKey(b"k-batch-1")
    k2 = BlockKey(b"k-batch-2")
    k3 = BlockKey(b"k-batch-3")
    mirror = _RecoveryMirror(("",))
    guard._recovery.mirror = mirror
    guard._phase = _Phase.PRIMARY

    batches = [
        (True, {k1: _recovered_record(g2=[("", 0)])}),
        (
            True,
            {k1: _recovered_record(g2=[("", 0)]), k2: _recovered_record(g2=[("", 1)])},
        ),
        (
            False,
            {
                k1: _recovered_record(g2=[("", 0)]),
                k2: _recovered_record(g2=[("", 1)]),
                k3: _recovered_record(g2=[("", 2)]),
            },
        ),
    ]
    calls = 0

    def multi_batch_poll() -> bool:
        nonlocal calls
        more, state = batches[calls]
        calls += 1
        mirror.adopt(state)
        return more

    guard._recovery.poll = multi_batch_poll  # type: ignore[method-assign]
    assert guard.inventory_snapshot() == [
        InventoryEvent((k1, k2, k3), CacheTier.LOCAL_G2, False)
    ]
    assert calls == 3

    # Under a continuous journal flood, polling stops at _SNAPSHOT_MAX_POLL_BATCHES.
    flood_calls = 0

    def flood_poll() -> bool:
        nonlocal flood_calls
        flood_calls += 1
        return True

    guard._recovery.poll = flood_poll  # type: ignore[method-assign]
    assert guard.inventory_snapshot() == [
        InventoryEvent((k1, k2, k3), CacheTier.LOCAL_G2, False)
    ]
    assert flood_calls == _SNAPSHOT_MAX_POLL_BATCHES


def test_guard_inventory_snapshot_concurrent_with_start() -> None:
    """inventory_snapshot() synchronizes with Guard.start() under _phase_lock."""
    guard = _new_test_guard()
    prepare_entered = threading.Event()
    allow_prepare_finish = threading.Event()

    def slow_prepare() -> None:
        prepare_entered.set()
        assert allow_prepare_finish.wait(timeout=_TIMEOUT_SECONDS)

    guard._recovery.prepare = slow_prepare  # type: ignore[method-assign]

    snapshot_threads: list[threading.Thread] = []
    orig_snapshot = guard._inventory_snapshot

    def tracked_snapshot(include_retained_g3: bool = False) -> list[InventoryEvent]:
        snapshot_threads.append(threading.current_thread())
        return orig_snapshot(include_retained_g3)

    guard._inventory_snapshot = tracked_snapshot  # type: ignore[method-assign]
    guard._ops["inventory_snapshot"] = tracked_snapshot

    start_error: list[BaseException] = []

    def run_start() -> None:
        try:
            guard.start()
        except BaseException as error:  # noqa: BLE001 - captured for assertion
            start_error.append(error)

    starter = threading.Thread(target=run_start)
    starter.start()
    try:
        assert prepare_entered.wait(timeout=_TIMEOUT_SECONDS)

        # Duplicate start while prepare() is in progress is rejected cleanly.
        with pytest.raises(RuntimeError, match="already attempted"):
            guard.start()

        # Concurrent inventory_snapshot during prepare() returns [] without
        # touching _inventory_snapshot() inline while start() is mutating recovery.
        assert guard.inventory_snapshot() == []
        assert snapshot_threads == []

        allow_prepare_finish.set()
        starter.join(timeout=_TIMEOUT_SECONDS)
        assert not starter.is_alive()
        assert start_error == []

        # Once started, inventory_snapshot() dispatches onto the actor thread.
        assert guard.inventory_snapshot() == []
        assert snapshot_threads == [guard._thread]
    finally:
        allow_prepare_finish.set()
        starter.join(timeout=_TIMEOUT_SECONDS)
        guard.close()


def _make_guarded_kvcr(
    socket_path: str,
    g3_path: str,
    control_port: int | str,
    agent_name: str,
    *,
    agent: _FileBackedNixlAgent,
    framework: ctypes.Array,
    inventory_sink=None,
) -> KVCR:
    page_size = os.sysconf("SC_PAGE_SIZE")
    pinning = FakePrimaryPinning()
    with _use_nixl_agent(agent):
        return KVCR(
            KVCRConfig(
                nixl_agent_name=agent_name,
                pool_layouts=[("", page_size)],
                nixl_listen_port=0,
            ),
            KVCRBindings(
                pinning.request_pin,
                pinning.poll_pin_results,
                pinning.release_pin,
                key_adapter=_KEY_ADAPTER,
                inventory_sink=inventory_sink,
                policy=G3FIFOPolicy(),
                framework_control=ZmqPeerControlChannel(
                    "127.0.0.1", int(control_port), "127.0.0.1"
                ),
            ),
            KVCRBackendConfigs(
                framework_regions=[_buffer_region(framework, page_size)],
                g3=G3Options(
                    paths=(Path(g3_path),),
                    capacity_bytes_per_file=3 * page_size,
                    backend="MOCK",
                ),
                remote_fw_dram=RemoteFWDramOptions(eager_ctrl_connect=False),
            ),
            KVCRGuardConfig(
                kvcr_service_socket_path=socket_path,
                guard_index=0,
                compatibility_digest=_DIGEST,
            ),
        )


def _snapshot_primary_child(socket_path: str, g3_path: str, control_port: str) -> None:
    """Populate G2-only, G3-only, and dual-resident blocks, verify snapshot, wait."""
    page_size = os.sysconf("SC_PAGE_SIZE")
    agent = _FileBackedNixlAgent()
    source = ctypes.create_string_buffer(page_size)
    kvcr = _make_guarded_kvcr(
        socket_path,
        g3_path,
        control_port,
        "snapshot-primary",
        agent=agent,
        framework=source,
    )

    k_d = BlockKey(b"block-d")
    k_b = BlockKey(b"block-b")
    k_c = BlockKey(b"block-c")
    k_a = BlockKey(b"block-a")
    for key, marker in ((k_d, b"D"), (k_b, b"B"), (k_c, b"C"), (k_a, b"A")):
        ctypes.memmove(ctypes.addressof(source), marker * page_size, page_size)
        op = kvcr.deposit({key: [_mem_descriptor(end_point_name="snapshot-primary")]})
        assert dict(_poll_until(kvcr, bool))[op][key].success, key

    # Fetch k_d from G3 back into LOCAL_G2 so k_d is resident in both tiers.
    fetch_op = kvcr.fetch([k_d])
    fetch_res = dict(_poll_until(kvcr, bool))[fetch_op][k_d]
    assert fetch_res.success and fetch_res.release_handle is not None
    handle = fetch_res.release_handle
    assert kvcr.release([handle]) == [(handle, True)]

    assert kvcr.inventory_snapshot() == [
        InventoryEvent((k_a, k_d), CacheTier.LOCAL_G2, False),
        InventoryEvent((k_b, k_c, k_d), CacheTier.G3, False),
    ]
    print("ready", flush=True)
    time.sleep(60)


@pytest.fixture
def _zmq_context(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    context = zmq.Context()
    monkeypatch.setattr(zmq.Context, "instance", classmethod(lambda cls: context))
    yield
    context.term()


@pytest.fixture
def live_service(
    tmp_path: Path,
    _zmq_context: None,
) -> Iterator[tuple[_KVCRService, Callable[..., subprocess.Popen[str]]]]:
    pool_dir = tmp_path / "pools"
    pool_dir.mkdir()
    page_size = os.sysconf("SC_PAGE_SIZE")
    service = _KVCRService(
        tmp_path / "service.sock",
        pool_dir,
        guard_count=1,
        pool_sizes_bytes=(2 * page_size,),
        journal_bytes=2 * page_size,
        compatibility_digest=_DIGEST,
    )
    server_thread = threading.Thread(target=service.serve_forever)
    server_thread.start()
    children: list[subprocess.Popen[str]] = []

    def spawn(child_function: str, *args: object) -> subprocess.Popen[str]:
        bootstrap = (
            "import sys; "
            "sys.path.insert(0, sys.argv[1]); "
            f"from test_inventory_snapshot import {child_function}; "
            f"{child_function}(*sys.argv[2:])"
        )
        child = subprocess.Popen(
            [
                sys.executable,
                "-c",
                bootstrap,
                str(Path(__file__).parent),
                *(str(arg) for arg in args),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        children.append(child)
        return child

    yield service, spawn
    for child in children:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=_TIMEOUT_SECONDS)
        for stream in (child.stdin, child.stdout, child.stderr):
            if stream is not None:
                stream.close()
    service.shutdown()
    server_thread.join(timeout=_TIMEOUT_SECONDS)
    service.close()
    assert not server_thread.is_alive()


def _await_marker(
    child: subprocess.Popen[str], marker: str, timeout: float = _TIMEOUT_SECONDS
) -> None:
    lines: queue.Queue[str] = queue.Queue()

    def drain() -> None:
        assert child.stdout is not None
        for line in child.stdout:
            lines.put(line.strip())

    threading.Thread(target=drain, daemon=True).start()
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            line = lines.get(timeout=min(remaining, 0.1))
        except queue.Empty:
            if child.poll() is not None:
                break
            continue
        if line == marker:
            return
    stderr = child.stderr.read() if child.stderr is not None else ""
    raise AssertionError(f"child exited before {marker!r}: {stderr}")


def test_inventory_snapshot_guard_takeover_and_replacement_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live_service: tuple[_KVCRService, Callable[..., subprocess.Popen[str]]],
) -> None:
    """Snapshot stays consistent across primary -> Guard promotion -> replacement."""
    page_size = os.sysconf("SC_PAGE_SIZE")
    g3_path = tmp_path / "g3.data"
    control_port = free_port()
    guard_agent = _FileBackedNixlAgent()
    monkeypatch.setattr(kvcr_progress, "nixl_agent_config", lambda **kwargs: kwargs)
    monkeypatch.setattr(kvcr_progress, "nixl_agent", guard_agent.create)
    service, spawn = live_service

    k_a = BlockKey(b"block-a")
    k_b = BlockKey(b"block-b")
    k_c = BlockKey(b"block-c")
    k_d = BlockKey(b"block-d")
    expected_g2 = InventoryEvent((k_a, k_d), CacheTier.LOCAL_G2, False)
    expected_g3 = InventoryEvent((k_b, k_c, k_d), CacheTier.G3, False)

    primary = spawn(
        "_snapshot_primary_child", service.socket_path, g3_path, control_port
    )
    _await_marker(primary, "ready")
    guard = service._registry._guards[0]

    # Standby Guard mirror catches up and matches ground truth before crash.
    _wait_until(
        lambda: (
            guard.inventory_snapshot(include_retained_g3=True)
            == [expected_g2, expected_g3]
        ),
        timeout=_TIMEOUT_SECONDS,
    )
    assert guard.inventory_snapshot() == [expected_g2]

    # Primary dies -> Guard promotes and serves surviving LOCAL_G2 while retaining G3.
    primary.kill()
    primary.wait(timeout=_TIMEOUT_SECONDS)
    _wait_until(lambda: guard._serving, timeout=_TIMEOUT_SECONDS)

    assert guard.inventory_snapshot() == [expected_g2]
    assert guard.inventory_snapshot(include_retained_g3=True) == [
        expected_g2,
        expected_g3,
    ]

    # Replacement primary claims the pool back; no incremental events are emitted,
    # so inventory_snapshot() provides the exact restored G2 + G3 resync state.
    replacement_events: list[InventoryEvent] = []
    replacement_agent = _FileBackedNixlAgent()
    destination = ctypes.create_string_buffer(page_size)
    replacement = _make_guarded_kvcr(
        str(service.socket_path),
        str(g3_path),
        control_port,
        "snapshot-replacement",
        agent=replacement_agent,
        framework=destination,
        inventory_sink=replacement_events.append,
    )
    try:
        assert guard._serving is False
        assert replacement_events == []
        assert replacement.inventory_snapshot() == [expected_g2, expected_g3]
        assert replacement.inventory_snapshot(tiers=(CacheTier.LOCAL_G2,)) == [
            expected_g2
        ]
        assert replacement.inventory_snapshot(tiers=(CacheTier.G3,)) == [expected_g3]

        # Confirm every recovered block is readable with its original payload.
        for key, marker in ((k_a, b"A"), (k_b, b"B"), (k_c, b"C"), (k_d, b"D")):
            ctypes.memset(ctypes.addressof(destination), 0, page_size)
            op = replacement.deliver(
                {key: [_mem_descriptor(end_point_name="snapshot-replacement")]}
            )
            result = dict(_poll_until(replacement, bool))[op][key]
            assert result.success, key
            assert destination.raw == marker * page_size, key
    finally:
        replacement.close()
