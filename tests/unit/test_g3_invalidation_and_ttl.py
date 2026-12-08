# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Unit tests for G3 invalidation parity, disk scrubbing, and sliding idle-TTL."""

import ctypes
import errno
import logging
import mmap
import os
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    FakePrimaryPinning,
    _buffer_region,
    _has_outstanding_operations,
    _mem_descriptor,
    _new_kvcr,
    _poll_until,
    _PrefixAdapter,
    _record_hint_results,
    _recovered_record,
    _router_hint,
    _wait_until,
)

from kvcr import KVCR, KVCRBindings
from kvcr.backends import local_disk
from kvcr.config import (
    G3Options,
    KVCRBackendConfigs,
    KVCRConfig,
    LocalDramOptions,
)
from kvcr.hints.results import HintStatus
from kvcr.policy import G3LRUPolicy
from kvcr.service import guard as guard_module
from kvcr.service.guard import _Guard, _Phase
from kvcr.service.memory import KVCRPoolSpec
from kvcr.service.protocol import _TierConfig
from kvcr.service.recovery_journal import install_recovery_records
from kvcr.service.server import _KVCRService, _parse_args, _PoolRegistry
from kvcr.types import BlockKey, CacheTier, InventoryEvent, QueryStatus


class _FileBackedG3Agent(FakeNixlAgent):
    """Fake NIXL agent that writes/reads real bytes to/from G3 files on disk."""

    def __init__(
        self,
        g3_paths: Sequence[Path],
        *,
        hold_g3_reads: bool = False,
        hold_g3_writes: bool = False,
    ) -> None:
        super().__init__()
        self.state = "DONE"
        self.backends: dict[str, dict[str, str]] = {}
        self._xfer_backends: dict[int, tuple[str, ...]] = {}
        self._g3_paths = tuple(Path(path).resolve() for path in g3_paths)
        self._fd_to_path: dict[int, Path] = {}
        self.hold_g3_reads = hold_g3_reads
        self.hold_g3_writes = hold_g3_writes

    def get_plugin_list(self) -> list[str]:
        return ["MOCK"]

    def create_backend(self, backend: str, options: dict[str, str]) -> None:
        self.backends[backend] = dict(options)

    def get_backend_params(self, backend: str) -> dict[str, str]:
        return self.backends[backend]

    def register_memory(self, descs, mem_type="DRAM", backends=None):
        descs = list(descs)
        if mem_type == "FILE":
            assert len(descs) == len(self._g3_paths)
            for path, (_, _, fd, _) in zip(self._g3_paths, descs, strict=True):
                self._fd_to_path[fd] = path
        self.registrations.append((descs, mem_type))
        return len(self.registrations)

    def deregister_memory(self, handle, backends=None):
        self.deregistered.append(handle)

    def initialize_xfer(
        self,
        op,
        local_descs,
        remote_descs,
        remote_agent,
        notif_msg=b"",
        backends=None,
    ):
        handle = super().initialize_xfer(
            op,
            local_descs,
            remote_descs,
            remote_agent,
            notif_msg,
            backends,
        )
        self._xfer_backends[handle] = tuple(backends or ())
        return handle

    def _is_held(self, handle: int) -> bool:
        if self._xfer_backends.get(handle) != ("MOCK",):
            return False
        operation = self.xfers[handle - 1][0]
        return (operation == "READ" and self.hold_g3_reads) or (
            operation == "WRITE" and self.hold_g3_writes
        )

    def transfer(self, handle: int):
        if self._xfer_backends.get(handle) != ("MOCK",):
            return super().transfer(handle)
        self.transfers.append(handle)
        operation, local_descs, local_indices, remote_descs, _, _ = self.xfers[
            handle - 1
        ]
        for index in local_indices:
            local_addr, local_size, _ = local_descs[index]
            file_offset, file_size, file_fd = remote_descs[index]
            size = min(local_size, file_size)
            path = self._fd_to_path[file_fd]
            with path.open("r+b") as handle_file:
                handle_file.seek(file_offset)
                if operation == "WRITE":
                    handle_file.write(ctypes.string_at(local_addr, size))
                else:
                    data = handle_file.read(size)
                    ctypes.memmove(local_addr, data, size)
        return "PROC" if self._is_held(handle) else self.state

    def check_xfer_state(self, handle: int):
        if self._is_held(handle):
            return "PROC"
        return self.state


class _TrackingG3LRUPolicy(G3LRUPolicy):
    def __init__(self) -> None:
        self.removed: list[BlockKey] = []

    def on_remove(self, meta) -> None:
        self.removed.append(meta.block_key)


def _key_hash(key: BlockKey) -> int:
    return int.from_bytes(key[:8], "big")


def _new_g3_runner(
    tmp_path: Path,
    local: ctypes.Array[ctypes.c_char],
    primary: ctypes.Array[ctypes.c_char],
    *,
    slot_count: int = 1,
    g3_slot_count: int = 2,
    g3_file_count: int = 1,
    idle_ttl_ms: int | None = None,
    ttl_sweep_interval_ms: int = 5000,
    policy=None,
    inventory_sink=None,
    hold_g3_reads: bool = False,
    hold_g3_writes: bool = False,
):
    page = os.sysconf("SC_PAGE_SIZE")
    paths = tuple(tmp_path / f"g3-{i}.data" for i in range(g3_file_count))
    agent = _FileBackedG3Agent(
        paths,
        hold_g3_reads=hold_g3_reads,
        hold_g3_writes=hold_g3_writes,
    )
    kvcr = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        FakeBytesControl(),
        config=KVCRConfig(
            nixl_agent_name="target",
            pool_layouts=[("", len(local) // slot_count)],
            idle_ttl_ms=idle_ttl_ms,
            ttl_sweep_interval_ms=ttl_sweep_interval_ms,
        ),
        framework_regions=[_buffer_region(primary, page)],
        local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))]),
        g3=G3Options(
            paths=paths,
            capacity_bytes_per_file=page * g3_slot_count,
            backend="MOCK",
        ),
        policy=policy,
        inventory_sink=inventory_sink,
    )
    return kvcr, agent, paths


def _deposit_sync(
    kvcr: KVCR,
    key: BlockKey,
    index: int,
    *,
    no_evict: bool = False,
    ttl_ms: int | None = None,
):
    handle = kvcr.deposit(
        {key: [_mem_descriptor(index)]},
        no_evict=no_evict,
        ttl_ms=ttl_ms,
    )
    return dict(_poll_until(kvcr, lambda done: handle in dict(done)))[handle][key]


def _slot_bytes(paths: Sequence[Path], slot: int, slot_size: int) -> bytes:
    file_index = slot % len(paths)
    file_slot = slot // len(paths)
    data = paths[file_index].read_bytes()
    start = file_slot * slot_size
    return data[start : start + slot_size]


# ---------------------------------------------------------------------------
# 1. G3 Invalidation Parity & Disk Scrubbing
# ---------------------------------------------------------------------------


def test_kv_invalidate_g2_only_g3_only_and_g2_plus_g3_scrubs_disk(
    tmp_path: Path, monkeypatch
) -> None:
    page = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(4 * page)
    primary.raw = b"A" * page + b"B" * page + b"C" * page + b"D" * page
    local = ctypes.create_string_buffer(page)
    events: list[InventoryEvent] = []
    policy = _TrackingG3LRUPolicy()
    kvcr, _, paths = _new_g3_runner(
        tmp_path,
        local,
        primary,
        slot_count=1,
        g3_slot_count=3,
        policy=policy,
        inventory_sink=events.append,
    )
    reports = _record_hint_results(monkeypatch, kvcr)

    k1 = BlockKey(b"key-0001")
    k2 = BlockKey(b"key-0002")
    k3 = BlockKey(b"key-0003")

    # Deposit k1 (G2-only), then invalidate via kv.invalidate.
    assert _deposit_sync(kvcr, k1, 0).success
    events.clear()
    kvcr.submit_hint(_router_hint(None, (_key_hash(k1),), action_type="kv.invalidate"))
    report = reports.pop()
    assert report.status is HintStatus.COMPLETED and report.failures is None
    assert kvcr.query((k1,)) == [(QueryStatus.MISS, None)]
    assert k1 not in kvcr._core._block_record_map
    assert events == [InventoryEvent((k1,), CacheTier.LOCAL_G2, removed=True)]
    assert policy.removed == [k1]

    # Deposit k1 then k2: k1 spills to G3 (G3-only), k2 stays in G2.
    policy.removed.clear()
    assert _deposit_sync(kvcr, k1, 0).success
    assert _deposit_sync(kvcr, k2, 1).success
    assert kvcr.query((k1, k2)) == [
        (QueryStatus.FETCHABLE, CacheTier.G3),
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
    ]
    k1_slot = kvcr._core._block_record_map[k1].g3.slots[0]
    assert _slot_bytes(paths, k1_slot, page) == b"A" * page

    # Invalidate G3-only k1: disk slot is zeroed, G3 removal event emitted, k2 stays.
    events.clear()
    kvcr.submit_hint(_router_hint(None, (_key_hash(k1),), action_type="kv.invalidate"))
    report = reports.pop()
    assert report.status is HintStatus.COMPLETED and report.failures is None
    assert kvcr.query((k1, k2)) == [
        (QueryStatus.MISS, None),
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
    ]
    assert k1 not in kvcr._core._block_record_map
    assert _key_hash(k1) not in kvcr._core._block_hash_map
    assert _slot_bytes(paths, k1_slot, page) == b"\x00" * page
    assert events == [InventoryEvent((k1,), CacheTier.G3, removed=True)]
    assert policy.removed == [k1]
    assert len(kvcr._core._g3._free_slots) == 3

    # Deposit k3 so k2 spills to G3; deposit k1 so k3 spills to G3; then fetch k2
    # back into G2 so k2 is resident in BOTH G2 and G3 while k3 remains in G3.
    policy.removed.clear()
    assert _deposit_sync(kvcr, k3, 2).success
    assert _deposit_sync(kvcr, k1, 0).success
    fetch_handle = kvcr.fetch((k2,))
    fetch_entry = dict(_poll_until(kvcr, lambda d: fetch_handle in dict(d)))[
        fetch_handle
    ][k2]
    assert fetch_entry.success and fetch_entry.release_handle is not None
    assert kvcr.release((fetch_entry.release_handle,)) == [
        (fetch_entry.release_handle, True)
    ]

    record_k2 = kvcr._core._block_record_map[k2]
    assert record_k2.local_dram is not None and record_k2.g3 is not None
    k2_slot = record_k2.g3.slots[0]
    k3_slot = kvcr._core._block_record_map[k3].g3.slots[0]
    assert _slot_bytes(paths, k2_slot, page) == b"B" * page
    assert _slot_bytes(paths, k3_slot, page) == b"C" * page

    # Invalidate G2+G3 k2: BOTH tiers dropped, BOTH InventoryEvents emitted,
    # policy.on_remove called once, k2's G3 slot zeroed, k3's G3 slot untouched!
    events.clear()
    policy.removed.clear()
    kvcr.submit_hint(_router_hint(None, (_key_hash(k2),), action_type="kv.invalidate"))
    report = reports.pop()
    assert report.status is HintStatus.COMPLETED and report.failures is None
    assert kvcr.query((k2, k3)) == [
        (QueryStatus.MISS, None),
        (QueryStatus.FETCHABLE, CacheTier.G3),
    ]
    assert k2 not in kvcr._core._block_record_map
    assert _key_hash(k2) not in kvcr._core._block_hash_map
    assert _slot_bytes(paths, k2_slot, page) == b"\x00" * page
    assert _slot_bytes(paths, k3_slot, page) == b"C" * page
    assert {(e.keys, e.tier, e.removed) for e in events} == {
        ((k2,), CacheTier.LOCAL_G2, True),
        ((k2,), CacheTier.G3, True),
    }
    assert policy.removed == [k2]
    assert not _has_outstanding_operations(kvcr)


def test_g3_chunked_multi_file_scrubbing_only_zeroes_target_slots(
    tmp_path: Path, monkeypatch
) -> None:
    """Bounded-chunk scrubbing zeroes every slot across files and leaves neighbors."""
    page = os.sysconf("SC_PAGE_SIZE")
    monkeypatch.setattr(local_disk, "_SCRUB_CHUNK_BYTES", page)
    slot_size = 2 * page
    primary = {
        "full": ctypes.create_string_buffer(6 * slot_size),
        "swa": ctypes.create_string_buffer(6 * slot_size),
    }
    local = {
        "full": ctypes.create_string_buffer(2 * slot_size),
        "swa": ctypes.create_string_buffer(2 * slot_size),
    }
    primary["full"].raw = (
        b"F" * (2 * slot_size) + b"G" * (2 * slot_size) + b"H" * (2 * slot_size)
    )
    primary["swa"].raw = (
        b"a" * slot_size + b"b" * slot_size + b"c" * slot_size + b"d" * slot_size
    )
    paths = (tmp_path / "disk-0.data", tmp_path / "disk-1.data")
    agent = _FileBackedG3Agent(paths)
    kvcr = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        FakeBytesControl(),
        config=KVCRConfig(
            nixl_agent_name="target",
            pool_layouts=[("full", 2 * slot_size), ("swa", slot_size)],
        ),
        framework_regions=[
            _buffer_region(primary["full"], 2 * slot_size, "full"),
            _buffer_region(primary["swa"], slot_size, "swa:*"),
        ],
        local_dram=LocalDramOptions(
            [(name, ctypes.addressof(buf), len(buf)) for name, buf in local.items()]
        ),
        g3=G3Options(
            paths=paths,
            capacity_bytes_per_file=6 * slot_size,
            backend="MOCK",
        ),
    )
    reports = _record_hint_results(monkeypatch, kvcr)

    def refs(index: int):
        return [
            _mem_descriptor(index, "full"),
            _mem_descriptor(2 * index, "swa:a"),
            _mem_descriptor(2 * index + 1, "swa:b"),
        ]

    k0, k1, k2 = BlockKey(b"hyb-0000"), BlockKey(b"hyb-0001"), BlockKey(b"hyb-0002")
    for idx, key in enumerate((k0, k1, k2)):
        h = kvcr.deposit({key: refs(idx)})
        assert dict(_poll_until(kvcr, lambda d, h=h: h in dict(d)))[h][key].success

    # k0 and k1 spilled to G3 across both files (4 slots each, each slot 2 pages).
    k0_slots = kvcr._core._block_record_map[k0].g3.slots
    k1_slots = kvcr._core._block_record_map[k1].g3.slots
    assert len(k0_slots) == 4 and len(k1_slots) == 4
    assert len({slot % len(paths) for slot in k0_slots}) == 2
    for slot in k0_slots:
        assert _slot_bytes(paths, slot, slot_size) != b"\x00" * slot_size
    k1_before = {slot: _slot_bytes(paths, slot, slot_size) for slot in k1_slots}

    kvcr.submit_hint(_router_hint(None, (_key_hash(k0),), action_type="kv.invalidate"))
    assert reports.pop().status is HintStatus.COMPLETED
    for slot in k0_slots:
        assert _slot_bytes(paths, slot, slot_size) == b"\x00" * slot_size
    for slot, expected in k1_before.items():
        assert _slot_bytes(paths, slot, slot_size) == expected


def test_g2_only_invalidation_preserves_g3_for_move_semantics(tmp_path: Path) -> None:
    """include_g3=False (used by kv.move/evict_on_fetch) must leave G3 intact."""
    page = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(2 * page)
    primary.raw = b"M" * page + b"N" * page
    local = ctypes.create_string_buffer(page)
    events: list[InventoryEvent] = []
    kvcr, _, paths = _new_g3_runner(
        tmp_path,
        local,
        primary,
        slot_count=1,
        g3_slot_count=2,
        inventory_sink=events.append,
    )
    k1, k2 = BlockKey(b"move-001"), BlockKey(b"move-002")
    assert _deposit_sync(kvcr, k1, 0).success
    assert _deposit_sync(kvcr, k2, 1).success  # k1 spills to G3
    h = kvcr.fetch((k1,))  # k1 now in both G2 and G3
    entry = dict(_poll_until(kvcr, lambda d: h in dict(d)))[h][k1]
    assert kvcr.release((entry.release_handle,)) == [(entry.release_handle, True)]

    k1_slot = kvcr._core._block_record_map[k1].g3.slots[0]
    events.clear()
    with kvcr._core._state_lock:
        kvcr._core._invalidation_handler.submit((k1,))  # default include_g3=False
        kvcr._core._drain_invalidation()

    assert kvcr.query((k1,)) == [(QueryStatus.FETCHABLE, CacheTier.G3)]
    assert _slot_bytes(paths, k1_slot, page) == b"M" * page
    assert events == [InventoryEvent((k1,), CacheTier.LOCAL_G2, removed=True)]
    assert kvcr._core._g3._evictable.score(k1) is not None


def test_reopen_restores_g3_evictable_after_g3_reader_releases(
    tmp_path: Path,
) -> None:
    """Reopening a failed G2-only move must restore G3 evictability."""
    page = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(3 * page)
    primary.raw = b"R" * page + b"S" * page + b"\x00" * page
    local = ctypes.create_string_buffer(page)
    kvcr, agent, paths = _new_g3_runner(
        tmp_path, local, primary, slot_count=1, g3_slot_count=2
    )
    k1, k2 = BlockKey(b"reo-0001"), BlockKey(b"reo-0002")
    assert _deposit_sync(kvcr, k1, 0).success
    assert _deposit_sync(kvcr, k2, 1).success  # k1 spills to G3
    k1_slot = kvcr._core._block_record_map[k1].g3.slots[0]

    # Hold a G3 deliver in flight, re-deposit k1 into G2 so a G2-only move
    # targets k1 while the G3 reader is active, then reopen before drain.
    agent.hold_g3_reads = True
    dlv = kvcr.deliver({k1: [_mem_descriptor(2)]})
    _wait_until(lambda: any(agent.xfers[h - 1][0] == "READ" for h in agent.transfers))
    assert _deposit_sync(kvcr, k1, 0).success
    with kvcr._core._state_lock:
        assert kvcr._core._invalidation_handler.submit((k1,), include_g3=False) == (k1,)

    # Reopen before drain finishes: once deliver completes, G3 becomes evictable
    # again and its disk bytes remain intact.
    with kvcr._core._state_lock:
        kvcr._core._invalidation_handler.reopen((k1,))
    agent.hold_g3_reads = False
    assert dict(_poll_until(kvcr, lambda d: dlv in dict(d)))[dlv][k1].success
    assert kvcr.query((k1,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    assert kvcr._core._g3._evictable.score(k1) is not None
    assert _slot_bytes(paths, k1_slot, page) == b"R" * page

    # Also test reopen AFTER G3 reader finished while pending_invalidation was True.
    h = kvcr.fetch((k1,))
    fetch_entry = dict(_poll_until(kvcr, lambda d: h in dict(d)))[h][k1]
    assert fetch_entry.release_handle is not None
    with kvcr._core._state_lock:
        assert kvcr._core._invalidation_handler.submit((k1,), include_g3=False) == (k1,)
        # Simulate G3 evictable removal while G2 fetch claim keeps drain waiting.
        kvcr._core._g3._remove_evictable(k1)
        assert kvcr._core._g3._evictable.score(k1) is None
        kvcr._core._invalidation_handler.reopen((k1,))
    assert kvcr._core._g3._evictable.score(k1) is not None
    assert kvcr.release((fetch_entry.release_handle,)) == [
        (fetch_entry.release_handle, True)
    ]


def test_g3_drop_guards_claims_and_supports_scrub_flag(tmp_path: Path) -> None:
    page = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(2 * page)
    primary.raw = b"V" * page + b"W" * page
    local = ctypes.create_string_buffer(page)
    kvcr, _, paths = _new_g3_runner(
        tmp_path, local, primary, slot_count=1, g3_slot_count=2
    )
    k1, k2 = BlockKey(b"drp-0001"), BlockKey(b"drp-0002")
    assert _deposit_sync(kvcr, k1, 0).success
    assert _deposit_sync(kvcr, k2, 1).success  # k1 spills to G3
    record = kvcr._core._block_record_map[k1]
    k1_slot = record.g3.slots[0]

    record.g3.claim_count = 1
    with pytest.raises(RuntimeError, match="not ready to drop"):
        kvcr._core._g3.drop(k1)
    record.g3.claim_count = 0

    record.add_in_flight_op(("g3_deliver", 1))
    with pytest.raises(RuntimeError, match="not ready to drop"):
        kvcr._core._g3.drop(k1)
    record.discard_in_flight_op(("g3_deliver", 1))

    # scrub=False drops metadata & frees slot without zeroing bytes on disk.
    kvcr._core._g3.drop(k1, scrub=False)
    assert k1 not in kvcr._core._block_record_map
    assert k1_slot in kvcr._core._g3._free_slots
    assert _slot_bytes(paths, k1_slot, page) == b"V" * page


# ---------------------------------------------------------------------------
# 2. In-flight G3 Reader (deliver / fill) & Store Drain Safety
# ---------------------------------------------------------------------------


def test_inflight_g3_deliver_drains_before_scrub_and_rejects_new_reads(
    tmp_path: Path, monkeypatch
) -> None:
    page = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(3 * page)
    primary.raw = b"X" * page + b"Y" * page + b"\x00" * page
    local = ctypes.create_string_buffer(page)
    events: list[InventoryEvent] = []
    kvcr, agent, paths = _new_g3_runner(
        tmp_path,
        local,
        primary,
        slot_count=1,
        g3_slot_count=2,
        inventory_sink=events.append,
    )
    reports = _record_hint_results(monkeypatch, kvcr)

    k1, k2 = BlockKey(b"dlv-0001"), BlockKey(b"dlv-0002")
    assert _deposit_sync(kvcr, k1, 0).success
    assert _deposit_sync(kvcr, k2, 1).success  # k1 is now G3-only
    k1_slot = kvcr._core._block_record_map[k1].g3.slots[0]
    assert _slot_bytes(paths, k1_slot, page) == b"X" * page

    # Start an in-flight G3 deliver and hold it in PROC.
    agent.hold_g3_reads = True
    deliver_handle = kvcr.deliver({k1: [_mem_descriptor(2)]})
    _wait_until(lambda: any(agent.xfers[h - 1][0] == "READ" for h in agent.transfers))
    assert kvcr._core._block_record_map[k1].g3.claim_count == 1

    # Invalidate while the G3 deliver is in flight.
    events.clear()
    kvcr.submit_hint(_router_hint(None, (_key_hash(k1),), action_type="kv.invalidate"))
    assert reports.pop().status is HintStatus.COMPLETED
    assert kvcr._core._invalidation_handler.has_pending()
    assert kvcr.query((k1,)) == [(QueryStatus.MISS, None)]
    assert not kvcr._core._g3.is_ready(k1)

    # New reads / deposits are rejected while draining.
    rejected = [
        kvcr.deliver({k1: [_mem_descriptor(2)]}),
        kvcr.fetch((k1,)),
        kvcr.deposit({k1: [_mem_descriptor(0)]}),
    ]
    completed = dict(kvcr.poll_completed())
    assert all(not completed[h][k1].success for h in rejected)

    # Slot is NOT scrubbed or freed, and no removal event emitted yet.
    assert _slot_bytes(paths, k1_slot, page) == b"X" * page
    assert k1_slot not in kvcr._core._g3._free_slots
    assert not any(e.removed and e.tier is CacheTier.G3 for e in events)

    # Let the in-flight G3 deliver complete.
    agent.hold_g3_reads = False
    done = dict(_poll_until(kvcr, lambda d: deliver_handle in dict(d)))
    assert done[deliver_handle][k1].success
    assert primary.raw[2 * page : 3 * page] == b"X" * page

    # Drain scrubbed the slot, freed it, emitted G3 removal, and pruned the record.
    assert not kvcr._core._invalidation_handler.has_pending()
    assert k1 not in kvcr._core._block_record_map
    assert _slot_bytes(paths, k1_slot, page) == b"\x00" * page
    assert k1_slot in kvcr._core._g3._free_slots
    assert InventoryEvent((k1,), CacheTier.G3, removed=True) in events
    assert not _has_outstanding_operations(kvcr)


def test_inflight_g3_fill_drains_cleanly_before_dropping_both_tiers(
    tmp_path: Path, monkeypatch
) -> None:
    page = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(2 * page)
    primary.raw = b"P" * page + b"Q" * page
    local = ctypes.create_string_buffer(page)
    events: list[InventoryEvent] = []
    kvcr, agent, paths = _new_g3_runner(
        tmp_path,
        local,
        primary,
        slot_count=1,
        g3_slot_count=2,
        inventory_sink=events.append,
    )
    reports = _record_hint_results(monkeypatch, kvcr)

    k1, k2 = BlockKey(b"fil-0001"), BlockKey(b"fil-0002")
    assert _deposit_sync(kvcr, k1, 0).success
    assert _deposit_sync(kvcr, k2, 1).success  # k1 spills to G3
    k1_slot = kvcr._core._block_record_map[k1].g3.slots[0]

    # Start a G3 fill (fetch) and hold the G3 READ in flight.
    agent.hold_g3_reads = True
    fetch_handle = kvcr.fetch((k1,))
    _poll_until(
        kvcr,
        lambda _: any(
            op.kind == "fill" and op.transfer_id is not None
            for op in kvcr._core._g3._active.values()
        ),
    )

    # Invalidate while fill is in flight.
    events.clear()
    kvcr.submit_hint(_router_hint(None, (_key_hash(k1),), action_type="kv.invalidate"))
    assert reports.pop().status is HintStatus.COMPLETED
    assert kvcr.query((k1,)) == [(QueryStatus.MISS, None)]
    assert _slot_bytes(paths, k1_slot, page) == b"P" * page

    # Complete the G3 fill; caller still holds the fetch claim on G2.
    agent.hold_g3_reads = False
    entry = dict(_poll_until(kvcr, lambda d: fetch_handle in dict(d)))[fetch_handle][k1]
    assert entry.success and entry.release_handle is not None
    assert local.raw == b"P" * page
    assert kvcr._core._invalidation_handler.has_pending()
    assert _slot_bytes(paths, k1_slot, page) == b"P" * page

    # Release the fetch claim -> both G2 and G3 drop and G3 is scrubbed.
    events.clear()
    assert kvcr.release((entry.release_handle,)) == [(entry.release_handle, True)]
    assert not kvcr._core._invalidation_handler.has_pending()
    assert k1 not in kvcr._core._block_record_map
    assert _slot_bytes(paths, k1_slot, page) == b"\x00" * page
    assert {(e.keys, e.tier, e.removed) for e in events} == {
        ((k1,), CacheTier.LOCAL_G2, True),
        ((k1,), CacheTier.G3, True),
    }


def test_inflight_g3_store_scrubs_and_drops_on_commit_when_invalidated(
    tmp_path: Path, monkeypatch
) -> None:
    page = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(2 * page)
    primary.raw = b"S" * page + b"T" * page
    local = ctypes.create_string_buffer(page)
    events: list[InventoryEvent] = []
    kvcr, agent, paths = _new_g3_runner(
        tmp_path,
        local,
        primary,
        slot_count=1,
        g3_slot_count=2,
        inventory_sink=events.append,
    )
    reports = _record_hint_results(monkeypatch, kvcr)

    k1, k2 = BlockKey(b"sto-0001"), BlockKey(b"sto-0002")
    assert _deposit_sync(kvcr, k1, 0).success

    # Hold G3 store in flight while depositing k2 triggers k1's spill to G3.
    agent.hold_g3_writes = True
    k2_handle = kvcr.deposit({k2: [_mem_descriptor(1)]})
    _poll_until(kvcr, lambda _: k1 in kvcr._core._g3._pending_keys)
    store_op = next(iter(kvcr._core._g3._active.values()))
    reserved_slot = store_op.reservations[0].residency.slots[0]

    events.clear()
    kvcr.submit_hint(_router_hint(None, (_key_hash(k1),), action_type="kv.invalidate"))
    assert reports.pop().status is HintStatus.COMPLETED
    assert kvcr._core._invalidation_handler.has_pending()

    # Finish the G3 store: _commit attaches and notifies invalidation without
    # publishing G3 stored=True, then drain immediately scrubs and drops it.
    agent.hold_g3_writes = False
    done = dict(_poll_until(kvcr, lambda d: k2_handle in dict(d)))
    assert done[k2_handle][k2].success
    assert not kvcr._core._invalidation_handler.has_pending()
    assert kvcr.query((k1, k2)) == [
        (QueryStatus.MISS, None),
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
    ]
    assert k1 not in kvcr._core._block_record_map
    assert _slot_bytes(paths, reserved_slot, page) == b"\x00" * page
    assert reserved_slot in kvcr._core._g3._free_slots
    # Neither G3 stored (removed=False) nor spurious G3 removed=True is emitted
    # because the G3 copy was never published before being scrubbed and dropped.
    assert not any(e.tier is CacheTier.G3 and k1 in e.keys for e in events)


# ---------------------------------------------------------------------------
# 3. no_evict Protection (Invalidation + Idle TTL)
# ---------------------------------------------------------------------------


def test_no_evict_protects_g2_and_g3_from_invalidation_and_ttl_until_release(
    tmp_path: Path, monkeypatch
) -> None:
    page = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(2 * page)
    primary.raw = b"N" * page + b"O" * page
    local = ctypes.create_string_buffer(page)
    events: list[InventoryEvent] = []
    kvcr, _, paths = _new_g3_runner(
        tmp_path,
        local,
        primary,
        slot_count=1,
        g3_slot_count=2,
        idle_ttl_ms=500,
        ttl_sweep_interval_ms=100,
        inventory_sink=events.append,
    )
    reports = _record_hint_results(monkeypatch, kvcr)
    now = [0.0]
    kvcr._core._clock = lambda: now[0]

    k1, k2 = BlockKey(b"pin-0001"), BlockKey(b"pin-0002")
    # Deposit k1, spill to G3 by depositing k2, then re-deposit k1 with no_evict=True
    # so k1 resides in BOTH G2 (with retention claim) and G3.
    assert _deposit_sync(kvcr, k1, 0).success
    assert _deposit_sync(kvcr, k2, 1).success
    entry = _deposit_sync(kvcr, k1, 0, no_evict=True)
    assert entry.success and entry.release_handle is not None
    retention = entry.release_handle
    k1_slot = kvcr._core._block_record_map[k1].g3.slots[0]
    assert _slot_bytes(paths, k1_slot, page) == b"N" * page

    # kv.invalidate must fail with "protected" and leave both G2 and G3 intact.
    kvcr.submit_hint(_router_hint(None, (_key_hash(k1),), action_type="kv.invalidate"))
    report = reports.pop()
    assert report.status is HintStatus.FAILED
    assert report.failures == {_key_hash(k1): "protected"}
    assert kvcr.query((k1,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    assert kvcr._core._block_record_map[k1].g3 is not None
    assert _slot_bytes(paths, k1_slot, page) == b"N" * page

    # Idle TTL far past 500ms must also leave k1 intact in both G2 and G3
    # (while unprotected G3-only k2 expires).
    now[0] = 5.0
    kvcr.poll_completed()
    assert kvcr.query((k1, k2)) == [
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
        (QueryStatus.MISS, None),
    ]
    assert _slot_bytes(paths, k1_slot, page) == b"N" * page

    # Release the retention claim -> next TTL sweep expires BOTH G2 and G3!
    events.clear()
    assert kvcr.release((retention,)) == [(retention, True)]
    now[0] = 5.2
    kvcr.poll_completed()
    assert kvcr.query((k1,)) == [(QueryStatus.MISS, None)]
    assert k1 not in kvcr._core._block_record_map
    assert _slot_bytes(paths, k1_slot, page) == b"\x00" * page
    assert {(e.keys, e.tier, e.removed) for e in events} == {
        ((k1,), CacheTier.LOCAL_G2, True),
        ((k1,), CacheTier.G3, True),
    }


def test_no_evict_released_becomes_eligible_for_kv_invalidate(
    tmp_path: Path, monkeypatch
) -> None:
    page = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(2 * page)
    primary.raw = b"R" * page + b"S" * page
    local = ctypes.create_string_buffer(page)
    kvcr, _, paths = _new_g3_runner(tmp_path, local, primary)
    reports = _record_hint_results(monkeypatch, kvcr)

    k1, k2 = BlockKey(b"rel-0001"), BlockKey(b"rel-0002")
    assert _deposit_sync(kvcr, k1, 0).success
    assert _deposit_sync(kvcr, k2, 1).success
    entry = _deposit_sync(kvcr, k1, 0, no_evict=True)
    assert entry.release_handle is not None
    k1_slot = kvcr._core._block_record_map[k1].g3.slots[0]

    assert kvcr.release((entry.release_handle,)) == [(entry.release_handle, True)]
    kvcr.submit_hint(_router_hint(None, (_key_hash(k1),), action_type="kv.invalidate"))
    assert reports.pop().status is HintStatus.COMPLETED
    assert kvcr.query((k1,)) == [(QueryStatus.MISS, None)]
    assert _slot_bytes(paths, k1_slot, page) == b"\x00" * page


# ---------------------------------------------------------------------------
# 4. Sliding last_access Renewal (G2 & G3) and Recovered Blocks
# ---------------------------------------------------------------------------


def test_sliding_idle_ttl_renews_on_g2_deliver_and_fetch_hit(tmp_path: Path) -> None:
    page = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(3 * page)
    primary.raw = b"1" * page + b"2" * page + b"\x00" * page
    local = ctypes.create_string_buffer(2 * page)
    events: list[InventoryEvent] = []
    kvcr, _, _ = _new_g3_runner(
        tmp_path,
        local,
        primary,
        slot_count=2,
        g3_slot_count=2,
        idle_ttl_ms=1000,
        ttl_sweep_interval_ms=100,
        inventory_sink=events.append,
    )
    now = [0.0]
    kvcr._core._clock = lambda: now[0]

    active = BlockKey(b"act-0001")
    idle = BlockKey(b"idl-0001")
    assert _deposit_sync(kvcr, active, 0).success
    assert _deposit_sync(kvcr, idle, 1).success

    # Renew active via deliver at t=0.6s.
    now[0] = 0.6
    dlv = kvcr.deliver({active: [_mem_descriptor(2)]})
    assert dict(_poll_until(kvcr, lambda d: dlv in dict(d)))[dlv][active].success
    assert primary.raw[2 * page : 3 * page] == b"1" * page

    # At t=1.0s: idle expires, active stays alive (age=0.4s).
    events.clear()
    now[0] = 1.0
    kvcr.poll_completed()
    assert kvcr.query((active, idle)) == [
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
        (QueryStatus.MISS, None),
    ]
    assert events == [InventoryEvent((idle,), CacheTier.LOCAL_G2, removed=True)]

    # Renew active via fetch hit at t=1.4s.
    now[0] = 1.4
    fh = kvcr.fetch((active,))
    entry = dict(kvcr.poll_completed())[fh][active]
    assert entry.success and entry.release_handle is not None
    assert kvcr.release((entry.release_handle,)) == [(entry.release_handle, True)]

    # At t=2.0s: active is still alive (age=0.6s).
    now[0] = 2.0
    kvcr.poll_completed()
    assert kvcr.query((active,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]

    # At t=2.4s: active expires (age=1.0s).
    events.clear()
    now[0] = 2.4
    kvcr.poll_completed()
    assert kvcr.query((active,)) == [(QueryStatus.MISS, None)]
    assert events == [InventoryEvent((active,), CacheTier.LOCAL_G2, removed=True)]


def test_sliding_idle_ttl_renews_on_g3_deliver_and_expires_idle_g3_blocks(
    tmp_path: Path,
) -> None:
    page = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(4 * page)
    primary.raw = b"A" * page + b"B" * page + b"C" * page + b"\x00" * page
    local = ctypes.create_string_buffer(page)
    events: list[InventoryEvent] = []
    kvcr, _, paths = _new_g3_runner(
        tmp_path,
        local,
        primary,
        slot_count=1,
        g3_slot_count=2,
        idle_ttl_ms=1000,
        ttl_sweep_interval_ms=100,
        inventory_sink=events.append,
    )
    now = [0.0]
    kvcr._core._clock = lambda: now[0]

    k1, k2, k3 = BlockKey(b"g3a-0001"), BlockKey(b"g3b-0002"), BlockKey(b"g2c-0003")
    assert _deposit_sync(kvcr, k1, 0).success
    assert _deposit_sync(kvcr, k2, 1).success  # k1 -> G3
    assert _deposit_sync(kvcr, k3, 2).success  # k2 -> G3, k3 in G2
    assert kvcr.query((k1, k2, k3)) == [
        (QueryStatus.FETCHABLE, CacheTier.G3),
        (QueryStatus.FETCHABLE, CacheTier.G3),
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
    ]
    k1_slot = kvcr._core._block_record_map[k1].g3.slots[0]
    k2_slot = kvcr._core._block_record_map[k2].g3.slots[0]

    # Renew G3-only k1 via G3 deliver at t=0.6s.
    now[0] = 0.6
    dlv = kvcr.deliver({k1: [_mem_descriptor(3)]})
    assert dict(_poll_until(kvcr, lambda d: dlv in dict(d)))[dlv][k1].success
    assert primary.raw[3 * page : 4 * page] == b"A" * page

    # At t=1.0s: idle G3-only k2 and idle G2 k3 expire; renewed G3-only k1 stays.
    events.clear()
    now[0] = 1.0
    kvcr.poll_completed()
    assert kvcr.query((k1, k2, k3)) == [
        (QueryStatus.FETCHABLE, CacheTier.G3),
        (QueryStatus.MISS, None),
        (QueryStatus.MISS, None),
    ]
    assert _slot_bytes(paths, k1_slot, page) == b"A" * page
    assert _slot_bytes(paths, k2_slot, page) == b"\x00" * page
    assert {(e.keys, e.tier, e.removed) for e in events} == {
        ((k2,), CacheTier.G3, True),
        ((k3,), CacheTier.LOCAL_G2, True),
    }

    # At t=1.6s: k1 expires from G3 too and is scrubbed on disk.
    events.clear()
    now[0] = 1.6
    kvcr.poll_completed()
    assert kvcr.query((k1,)) == [(QueryStatus.MISS, None)]
    assert _slot_bytes(paths, k1_slot, page) == b"\x00" * page
    assert events == [InventoryEvent((k1,), CacheTier.G3, removed=True)]


def test_ttl_sweep_seeds_last_access_for_recovered_blocks_instead_of_dropping(
    tmp_path: Path,
) -> None:
    page = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(page)
    local = ctypes.create_string_buffer(page)
    events: list[InventoryEvent] = []
    kvcr, _, paths = _new_g3_runner(
        tmp_path,
        local,
        primary,
        slot_count=1,
        g3_slot_count=2,
        idle_ttl_ms=500,
        ttl_sweep_interval_ms=100,
        inventory_sink=events.append,
    )
    now = [10.0]
    kvcr._core._clock = lambda: now[0]

    g2_key = BlockKey(b"rec-g2-0")
    g3_key = BlockKey(b"rec-g3-1")
    with paths[0].open("r+b") as f:
        f.seek(0)
        f.write(b"Z" * page)
    install_recovery_records(
        kvcr._core,
        {
            g2_key: _recovered_record(g2=[("", 0)]),
            g3_key: _recovered_record(g3=0),
        },
    )
    assert kvcr._core._block_record_map[g2_key].last_access is None
    assert kvcr._core._block_record_map[g3_key].last_access is None

    # First sweep at t=10.0 seeds last_access = 10.0 without dropping.
    kvcr.poll_completed()
    assert kvcr._core._block_record_map[g2_key].last_access == 10.0
    assert kvcr._core._block_record_map[g3_key].last_access == 10.0
    assert kvcr.query((g2_key, g3_key)) == [
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
        (QueryStatus.FETCHABLE, CacheTier.G3),
    ]

    # At t=10.4 still alive.
    now[0] = 10.4
    kvcr.poll_completed()
    assert kvcr.query((g2_key, g3_key)) == [
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
        (QueryStatus.FETCHABLE, CacheTier.G3),
    ]

    # At t=10.5 both expire cleanly and G3 slot is scrubbed.
    now[0] = 10.5
    kvcr.poll_completed()
    assert kvcr.query((g2_key, g3_key)) == [
        (QueryStatus.MISS, None),
        (QueryStatus.MISS, None),
    ]
    assert _slot_bytes(paths, 0, page) == b"\x00" * page
    assert {(e.keys, e.tier, e.removed) for e in events} == {
        ((g2_key,), CacheTier.LOCAL_G2, True),
        ((g3_key,), CacheTier.G3, True),
    }


# ---------------------------------------------------------------------------
# 5. Per-deposit ttl_ms Overrides & Sweep Cadence Clamping
# ---------------------------------------------------------------------------


def test_per_deposit_ttl_override_shorter_and_longer_than_global_ttl(
    tmp_path: Path,
) -> None:
    page = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(3 * page)
    primary.raw = b"1" * page + b"2" * page + b"3" * page
    local = ctypes.create_string_buffer(3 * page)
    # Default 5000ms sweep interval must clamp to shortest active TTL (200ms).
    kvcr, _, _ = _new_g3_runner(
        tmp_path,
        local,
        primary,
        slot_count=3,
        g3_slot_count=2,
        idle_ttl_ms=1000,
        ttl_sweep_interval_ms=5000,
    )
    now = [0.0]
    kvcr._core._clock = lambda: now[0]

    short_key = BlockKey(b"ttl-shrt")
    default_key = BlockKey(b"ttl-dflt")
    long_key = BlockKey(b"ttl-long")
    assert _deposit_sync(kvcr, short_key, 0, ttl_ms=200).success
    assert _deposit_sync(kvcr, default_key, 1).success
    assert _deposit_sync(kvcr, long_key, 2, ttl_ms=3000).success

    # At t=0.2s: short_key expires promptly (without waiting 5s); others survive.
    now[0] = 0.2
    kvcr.poll_completed()
    assert kvcr.query((short_key, default_key, long_key)) == [
        (QueryStatus.MISS, None),
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
    ]

    # At t=1.2s: default_key expires; long_key still alive.
    now[0] = 1.2
    kvcr.poll_completed()
    assert kvcr.query((default_key, long_key)) == [
        (QueryStatus.MISS, None),
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
    ]

    # At t=3.2s: long_key expires.
    now[0] = 3.2
    kvcr.poll_completed()
    assert kvcr.query((long_key,)) == [(QueryStatus.MISS, None)]
    assert not kvcr._core._ttl_keys


def test_per_deposit_ttl_when_global_idle_ttl_is_none_including_g3_spill(
    tmp_path: Path,
) -> None:
    page = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(2 * page)
    primary.raw = b"E" * page + b"P" * page
    local = ctypes.create_string_buffer(page)
    events: list[InventoryEvent] = []
    kvcr, _, paths = _new_g3_runner(
        tmp_path,
        local,
        primary,
        slot_count=1,
        g3_slot_count=2,
        idle_ttl_ms=None,
        ttl_sweep_interval_ms=5000,
        inventory_sink=events.append,
    )
    now = [0.0]
    kvcr._core._clock = lambda: now[0]

    ephemeral = BlockKey(b"eph-0001")
    permanent = BlockKey(b"prm-0002")
    assert _deposit_sync(kvcr, ephemeral, 0, ttl_ms=250).success
    # Spill ephemeral to G3 at t=0.1s while depositing permanent with no TTL.
    now[0] = 0.1
    assert _deposit_sync(kvcr, permanent, 1).success
    assert kvcr.query((ephemeral, permanent)) == [
        (QueryStatus.FETCHABLE, CacheTier.G3),
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
    ]
    eph_slot = kvcr._core._block_record_map[ephemeral].g3.slots[0]
    assert _slot_bytes(paths, eph_slot, page) == b"E" * page

    # At t=0.25s: ephemeral expires from G3 and is scrubbed; permanent survives.
    events.clear()
    now[0] = 0.25
    kvcr.poll_completed()
    assert kvcr.query((ephemeral, permanent)) == [
        (QueryStatus.MISS, None),
        (QueryStatus.HIT, CacheTier.LOCAL_G2),
    ]
    assert _slot_bytes(paths, eph_slot, page) == b"\x00" * page
    assert events == [InventoryEvent((ephemeral,), CacheTier.G3, removed=True)]
    assert not kvcr._core._ttl_keys

    # Long after: permanent still survives.
    now[0] = 1000.0
    kvcr.poll_completed()
    assert kvcr.query((permanent,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]


def test_ttl_expiry_waits_for_transient_fetch_claim_and_emits_both_tier_events(
    tmp_path: Path,
) -> None:
    page = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(2 * page)
    primary.raw = b"T" * page + b"U" * page
    local = ctypes.create_string_buffer(page)
    events: list[InventoryEvent] = []
    kvcr, _, paths = _new_g3_runner(
        tmp_path,
        local,
        primary,
        slot_count=1,
        g3_slot_count=2,
        idle_ttl_ms=500,
        ttl_sweep_interval_ms=100,
        inventory_sink=events.append,
    )
    now = [0.0]
    kvcr._core._clock = lambda: now[0]

    k1, k2 = BlockKey(b"trn-0001"), BlockKey(b"trn-0002")
    assert _deposit_sync(kvcr, k1, 0).success
    assert _deposit_sync(kvcr, k2, 1).success  # k1 -> G3
    # Fetch k1 back into G2 and hold the non-retention fetch claim.
    fh = kvcr.fetch((k1,))
    entry = dict(_poll_until(kvcr, lambda d: fh in dict(d)))[fh][k1]
    assert entry.success and entry.release_handle is not None
    k1_slot = kvcr._core._block_record_map[k1].g3.slots[0]

    # Expire k1 while fetch claim is held -> queued, not yet dropped/scrubbed.
    events.clear()
    now[0] = 0.6
    kvcr.poll_completed()
    assert kvcr._core._invalidation_handler.has_pending()
    assert kvcr.query((k1,)) == [(QueryStatus.MISS, None)]
    assert _slot_bytes(paths, k1_slot, page) == b"T" * page
    assert not any(e.removed and k1 in e.keys for e in events)

    # Release fetch claim -> both G2 and G3 drop, G3 scrubbed, both events emitted.
    assert kvcr.release((entry.release_handle,)) == [(entry.release_handle, True)]
    assert not kvcr._core._invalidation_handler.has_pending()
    assert k1 not in kvcr._core._block_record_map
    assert _slot_bytes(paths, k1_slot, page) == b"\x00" * page
    assert {(e.keys, e.tier, e.removed) for e in events if k1 in e.keys} == {
        ((k1,), CacheTier.LOCAL_G2, True),
        ((k1,), CacheTier.G3, True),
    }


def test_ttl_expiry_waits_for_inflight_g3_deliver_before_scrubbing(
    tmp_path: Path,
) -> None:
    page = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(3 * page)
    primary.raw = b"G" * page + b"H" * page + b"\x00" * page
    local = ctypes.create_string_buffer(page)
    events: list[InventoryEvent] = []
    kvcr, agent, paths = _new_g3_runner(
        tmp_path,
        local,
        primary,
        slot_count=1,
        g3_slot_count=2,
        idle_ttl_ms=500,
        ttl_sweep_interval_ms=100,
        inventory_sink=events.append,
    )
    now = [0.0]
    kvcr._core._clock = lambda: now[0]

    k1, k2 = BlockKey(b"g3t-0001"), BlockKey(b"g3t-0002")
    assert _deposit_sync(kvcr, k1, 0).success
    assert _deposit_sync(kvcr, k2, 1).success  # k1 is G3-only
    k1_slot = kvcr._core._block_record_map[k1].g3.slots[0]

    # Start an in-flight G3 deliver before TTL elapses.
    now[0] = 0.4
    agent.hold_g3_reads = True
    dlv = kvcr.deliver({k1: [_mem_descriptor(2)]})
    _wait_until(lambda: any(agent.xfers[h - 1][0] == "READ" for h in agent.transfers))

    # TTL elapses while G3 deliver is in flight -> queued, not scrubbed yet.
    events.clear()
    now[0] = 0.6
    kvcr.poll_completed()
    assert kvcr._core._invalidation_handler.has_pending()
    assert kvcr.query((k1,)) == [(QueryStatus.MISS, None)]
    assert _slot_bytes(paths, k1_slot, page) == b"G" * page

    # Deliver finishes with intact bytes, then invalidation scrubs and drops G3.
    agent.hold_g3_reads = False
    done = dict(_poll_until(kvcr, lambda d: dlv in dict(d)))
    assert done[dlv][k1].success
    assert primary.raw[2 * page : 3 * page] == b"G" * page
    assert not kvcr._core._invalidation_handler.has_pending()
    assert k1 not in kvcr._core._block_record_map
    assert _slot_bytes(paths, k1_slot, page) == b"\x00" * page
    assert InventoryEvent((k1,), CacheTier.G3, removed=True) in events


# ---------------------------------------------------------------------------
# 6. Config Validation, Deposit ttl_ms Validation, and kvcr-service CLI/Guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_ttl", [0, -1, True, False, 1.5])
def test_config_rejects_invalid_idle_ttl_ms(bad_ttl) -> None:
    with pytest.raises(ValueError, match="idle_ttl_ms"):
        KVCR(
            KVCRConfig("ttl-test", [("", 16)], idle_ttl_ms=bad_ttl),
            KVCRBindings(key_adapter=_PrefixAdapter()),
            KVCRBackendConfigs(),
        )


@pytest.mark.parametrize("bad_interval", [0, -5, True, False, 1.5, None])
def test_config_rejects_invalid_ttl_sweep_interval_ms(bad_interval) -> None:
    with pytest.raises(ValueError, match="ttl_sweep_interval_ms"):
        KVCR(
            KVCRConfig("ttl-test", [("", 16)], ttl_sweep_interval_ms=bad_interval),
            KVCRBindings(key_adapter=_PrefixAdapter()),
            KVCRBackendConfigs(),
        )


@pytest.mark.parametrize("bad_ttl", [0, -10, True, False, 1.5, "100"])
def test_deposit_rejects_invalid_ttl_ms(tmp_path: Path, bad_ttl) -> None:
    page = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(page)
    local = ctypes.create_string_buffer(page)
    kvcr, _, _ = _new_g3_runner(tmp_path, local, primary)
    with pytest.raises(ValueError, match="ttl_ms"):
        kvcr.deposit({BlockKey(b"bad-ttl0"): [_mem_descriptor(0)]}, ttl_ms=bad_ttl)


def _service_args(*extra: str) -> list[str]:
    return [
        "--socket-path",
        "s",
        "--pool-dir",
        "d",
        "--guard-count",
        "1",
        "--pool-sizes-gb",
        "1",
        "--compatibility-digest",
        "digest",
        *extra,
    ]


def test_service_cli_idle_ttl_and_sweep_interval_parsing() -> None:
    defaults = _parse_args(_service_args())
    assert defaults.idle_ttl_ms is None
    assert defaults.ttl_sweep_interval_ms == 5000

    configured = _parse_args(
        _service_args("--idle-ttl-ms", "30000", "--ttl-sweep-interval-ms", "250")
    )
    assert configured.idle_ttl_ms == 30000
    assert configured.ttl_sweep_interval_ms == 250

    for bad_flag in (
        ("--idle-ttl-ms", "0"),
        ("--idle-ttl-ms", "-1"),
        ("--ttl-sweep-interval-ms", "0"),
        ("--ttl-sweep-interval-ms", "-5"),
    ):
        with pytest.raises(SystemExit):
            _parse_args(_service_args(*bad_flag))


def test_guard_and_service_plumb_idle_ttl_into_core_config(
    tmp_path: Path, monkeypatch
) -> None:
    spec = KVCRPoolSpec(
        pool_id="pool_0",
        path="/tmp/kvcr-pool_0-" + "a" * 32,
        generation="a" * 32,
        device=0,
        inode=0,
        mapping_bytes=8192 + 32,
        journal_bytes=8192,
    )
    for bad in (0, -1, True):
        with pytest.raises(ValueError, match="idle_ttl_ms"):
            _Guard(
                spec,
                compatibility_digest="d",
                pool_sizes_bytes=(32,),
                idle_ttl_ms=bad,
            )
        with pytest.raises(ValueError, match="ttl_sweep_interval_ms"):
            _Guard(
                spec,
                compatibility_digest="d",
                pool_sizes_bytes=(32,),
                ttl_sweep_interval_ms=bad,
            )

    core = Mock(_block_record_map={})
    mock_core_cls = Mock(return_value=core)
    monkeypatch.setattr(guard_module, "_KVCRCore", mock_core_cls)
    guard = _Guard(
        spec,
        compatibility_digest="d",
        pool_sizes_bytes=(32,),
        idle_ttl_ms=12000,
        ttl_sweep_interval_ms=250,
    )
    guard._phase = _Phase.IDLE
    attachment = Mock(address=1234, _spec=spec)
    attachment.mapped_snapshot.return_value = nullcontext(None)
    guard._recovery.attachment = attachment
    guard._recovery._journal = SimpleNamespace(
        reset=lambda: None, read_next=lambda: None
    )
    guard._adopt(Mock(), _TierConfig([("", 16)], None, "UCX"))

    passed_config = mock_core_cls.call_args.args[0]
    assert passed_config.idle_ttl_ms == 12000
    assert passed_config.ttl_sweep_interval_ms == 250

    # Verify _KVCRService -> _PoolRegistry -> _Guard forwarding.
    pool_dir = tmp_path / "pools"
    pool_dir.mkdir()
    sock = Path("/tmp") / f"kvcr-ttl-test-{os.getpid()}.sock"
    page = os.sysconf("SC_PAGE_SIZE")
    journal_mock = Mock(read_next=Mock(return_value=None))
    with (
        patch(
            "kvcr.service.guard.KVCRPoolAttachment.attach",
            return_value=attachment,
        ),
        patch("kvcr.service.guard.RecoveryJournal", return_value=journal_mock),
    ):
        service = _KVCRService(
            sock,
            pool_dir,
            guard_count=1,
            pool_sizes_bytes=(2 * page,),
            compatibility_digest="d",
            journal_bytes=2 * page,
            idle_ttl_ms=45000,
            ttl_sweep_interval_ms=750,
        )
        try:
            assert isinstance(service._registry, _PoolRegistry)
            reg_guard = service._registry._guards[0]
            assert reg_guard._idle_ttl_ms == 45000
            assert reg_guard._ttl_sweep_interval_ms == 750
        finally:
            service.close()


# ---------------------------------------------------------------------------
# 7. Adversarial Review Regressions (1.1 - 1.5)
# ---------------------------------------------------------------------------


def test_g3_commit_during_g2_only_invalidation_publishes_journal_and_inventory(
    tmp_path: Path,
) -> None:
    """[1.1] G3 commit during G2-only move publishes journal & inventory, skips
    evictable until settle/reopen."""
    page = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(2 * page)
    primary.raw = b"J" * page + b"K" * page
    local = ctypes.create_string_buffer(page)
    events: list[InventoryEvent] = []
    kvcr, agent, paths = _new_g3_runner(
        tmp_path,
        local,
        primary,
        slot_count=1,
        g3_slot_count=2,
        inventory_sink=events.append,
    )
    observed: list[tuple[BlockKey, bool]] = []
    kvcr._core._g3.observe_residency(
        lambda key, record: observed.append((key, record.g3 is not None))
    )

    k1, k2 = BlockKey(b"g2m-0001"), BlockKey(b"g2m-0002")
    assert _deposit_sync(kvcr, k1, 0).success

    # Hold G3 store in flight while depositing k2 triggers k1's spill to G3.
    agent.hold_g3_writes = True
    k2_handle = kvcr.deposit({k2: [_mem_descriptor(1)]})
    _poll_until(kvcr, lambda _: k1 in kvcr._core._g3._pending_keys)

    # Queue a G2-only move invalidation (include_g3=False) while G3 store is in flight.
    # Also hold a synthetic in-flight op so drain does not settle immediately on commit.
    events.clear()
    observed.clear()
    with kvcr._core._state_lock:
        assert kvcr._core._invalidation_handler.submit((k1,), include_g3=False) == (k1,)
        assert not kvcr._core._invalidation_handler.targets_g3(k1)
        kvcr._core._block_record_map[k1].add_in_flight_op(("move_hold", 1))

    # Finish G3 store while G2-only invalidation is still pending.
    agent.hold_g3_writes = False
    done = dict(_poll_until(kvcr, lambda d: k2_handle in dict(d)))
    assert done[k2_handle][k2].success

    # Journal observer and G3 stored inventory event MUST have fired (published=True),
    # while G3 stays non-evictable until settle/reopen.
    rec_k1 = kvcr._core._block_record_map[k1]
    assert rec_k1.g3 is not None and rec_k1.g3.published is True
    assert (k1, True) in observed
    assert InventoryEvent((k1,), CacheTier.G3, removed=False) in events
    assert kvcr._core._g3._evictable.score(k1) is None

    # Reopen the G2-only move: G3 becomes evictable without duplicate publish.
    events.clear()
    with kvcr._core._state_lock:
        rec_k1.discard_in_flight_op(("move_hold", 1))
        kvcr._core._invalidation_handler.reopen((k1,))
    assert kvcr._core._g3._evictable.score(k1) is not None
    assert not any(e.tier is CacheTier.G3 and k1 in e.keys for e in events)
    assert kvcr.query((k1,)) == [(QueryStatus.FETCHABLE, CacheTier.G3)]
    assert _slot_bytes(paths, rec_k1.g3.slots[0], page) == b"J" * page


def test_g3_commit_during_include_g3_publishes_on_keep_settle_and_omits_spurious_remove(
    tmp_path: Path,
) -> None:
    """[1.1] Unpublished G3 residency publishes on surviving settle (keep=True),
    and omits spurious G3 removed=True when dropped alongside G2."""
    page = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(3 * page)
    primary.raw = b"U" * page + b"V" * page + b"W" * page
    local = ctypes.create_string_buffer(page)
    events: list[InventoryEvent] = []
    kvcr, agent, paths = _new_g3_runner(
        tmp_path,
        local,
        primary,
        slot_count=1,
        g3_slot_count=3,
        inventory_sink=events.append,
    )
    observed: list[tuple[BlockKey, bool]] = []
    kvcr._core._g3.observe_residency(
        lambda key, record: observed.append((key, record.g3 is not None))
    )

    k1, k2 = BlockKey(b"pub-0001"), BlockKey(b"pub-0002")
    assert _deposit_sync(kvcr, k1, 0).success

    # Hold G3 store in flight while depositing k2 triggers k1's spill.
    agent.hold_g3_writes = True
    k2_handle = kvcr.deposit({k2: [_mem_descriptor(1)]})
    _poll_until(kvcr, lambda _: k1 in kvcr._core._g3._pending_keys)

    # Submit include_g3=True while holding an extra op so drain waits after commit.
    events.clear()
    observed.clear()
    with kvcr._core._state_lock:
        assert kvcr._core._invalidation_handler.submit((k1,), include_g3=True) == (k1,)
        assert kvcr._core._invalidation_handler.targets_g3(k1)
        kvcr._core._block_record_map[k1].add_in_flight_op(("hold", 1))

    agent.hold_g3_writes = False
    assert dict(_poll_until(kvcr, lambda d: k2_handle in dict(d)))[k2_handle][
        k2
    ].success

    # Commit suppressed journal and inventory because targets_g3=True.
    rec_k1 = kvcr._core._block_record_map[k1]
    assert rec_k1.g3 is not None and rec_k1.g3.published is False
    assert (k1, True) not in observed
    assert not any(e.tier is CacheTier.G3 and k1 in e.keys for e in events)
    assert kvcr._core._g3._evictable.score(k1) is None

    # Simulate surviving settle (e.g. keep=True when retention claim is granted):
    # _settle(drop=False) must mark published=True, notify observer, emit
    # removed=False, and make G3 evictable!
    with kvcr._core._state_lock:
        rec_k1.discard_in_flight_op(("hold", 1))
        kvcr._core._invalidation_handler._settle(
            k1, rec_k1, drop=False, include_g3=True
        )

    assert rec_k1.g3.published is True
    assert (k1, True) in observed
    assert InventoryEvent((k1,), CacheTier.G3, removed=False) in events
    assert kvcr._core._g3._evictable.score(k1) is not None
    assert _slot_bytes(paths, rec_k1.g3.slots[0], page) == b"U" * page

    # Also verify G2+G3 drop path in _settle() suppresses spurious G3 removed=True
    # when record.g3.published is False.
    fh = kvcr.fetch((k1,))
    entry = dict(_poll_until(kvcr, lambda d: fh in dict(d)))[fh][k1]
    assert entry.success and entry.release_handle is not None
    events.clear()
    with kvcr._core._state_lock:
        kvcr._core._block_record_map[k1].g3.published = False
        assert kvcr._core._invalidation_handler.submit((k1,), include_g3=True) == (k1,)
    assert kvcr.release((entry.release_handle,)) == [(entry.release_handle, True)]
    assert k1 not in kvcr._core._block_record_map
    assert InventoryEvent((k1,), CacheTier.LOCAL_G2, removed=True) in events
    assert not any(e.tier is CacheTier.G3 and k1 in e.keys for e in events)


def test_g3_scrub_oserror_detaches_record_quarantines_slots_and_drops_g2(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """[1.2] Mid-scrub OSError detaches G3 & updates journal first, quarantines
    unscrubbed slots, and still drops G2 cleanly without leaving state stranded."""
    page = os.sysconf("SC_PAGE_SIZE")
    primary = {
        "full": ctypes.create_string_buffer(4 * page),
        "swa": ctypes.create_string_buffer(4 * page),
    }
    local = {
        "full": ctypes.create_string_buffer(2 * page),
        "swa": ctypes.create_string_buffer(2 * page),
    }
    primary["full"].raw = b"A" * (2 * page) + b"B" * (2 * page)
    primary["swa"].raw = b"c" * page + b"d" * page + b"e" * page + b"f" * page
    paths = (tmp_path / "err-0.data", tmp_path / "err-1.data")
    events: list[InventoryEvent] = []
    policy = _TrackingG3LRUPolicy()
    agent = _FileBackedG3Agent(paths)
    kvcr = _new_kvcr(
        agent,
        FakePrimaryPinning(),
        FakeBytesControl(),
        config=KVCRConfig(
            nixl_agent_name="target",
            pool_layouts=[("full", 2 * page), ("swa", page)],
        ),
        framework_regions=[
            _buffer_region(primary["full"], 2 * page, "full"),
            _buffer_region(primary["swa"], page, "swa:*"),
        ],
        local_dram=LocalDramOptions(
            [(name, ctypes.addressof(buf), len(buf)) for name, buf in local.items()]
        ),
        g3=G3Options(
            paths=paths,
            capacity_bytes_per_file=6 * page,
            backend="MOCK",
        ),
        policy=policy,
        inventory_sink=events.append,
    )
    reports = _record_hint_results(monkeypatch, kvcr)
    journal_calls: list[tuple[BlockKey, bool]] = []
    kvcr._core._g3.observe_residency(
        lambda key, record: journal_calls.append((key, record.g3 is not None))
    )

    def refs(index: int):
        return [
            _mem_descriptor(index, "full"),
            _mem_descriptor(2 * index, "swa:a"),
            _mem_descriptor(2 * index + 1, "swa:b"),
        ]

    k0, k1 = BlockKey(b"err-0000"), BlockKey(b"err-0001")
    h0 = kvcr.deposit({k0: refs(0)})
    assert dict(_poll_until(kvcr, lambda d: h0 in dict(d)))[h0][k0].success
    h1 = kvcr.deposit({k1: refs(1)})
    assert dict(_poll_until(kvcr, lambda d: h1 in dict(d)))[h1][k1].success

    # Bring k0 back into G2 so k0 resides in BOTH G2 and G3 (4 G3 slots).
    fh = kvcr.fetch((k0,), expected_layout=["full", "swa:a", "swa:b"])
    entry = dict(_poll_until(kvcr, lambda d: fh in dict(d)))[fh][k0]
    assert entry.success and entry.release_handle is not None
    assert kvcr.release((entry.release_handle,)) == [(entry.release_handle, True)]

    k0_slots = kvcr._core._block_record_map[k0].g3.slots
    assert len(k0_slots) == 4
    real_pwrite = os.pwrite
    call_count = 0

    def fail_on_second_slot(fd, buf, offset):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            # Verify record.g3 was ALREADY detached & journal updated before scrub!
            rec = kvcr._core._block_record_map.get(k0)
            assert rec is not None and rec.g3 is None
            assert (k0, False) in journal_calls
            raise OSError(errno.EIO, "simulated disk I/O error mid-scrub")
        return real_pwrite(fd, buf, offset)

    events.clear()
    journal_calls.clear()
    policy.removed.clear()
    monkeypatch.setattr(os, "pwrite", fail_on_second_slot)
    with caplog.at_level(logging.ERROR):
        kvcr.submit_hint(
            _router_hint(None, (_key_hash(k0),), action_type="kv.invalidate")
        )
    assert reports.pop().status is HintStatus.COMPLETED

    # Half-zeroed G3 data is NOT readable; G2 was ALSO dropped cleanly;
    # unscrubbed slots are quarantined (not returned to _free_slots).
    assert kvcr.query((k0,)) == [(QueryStatus.MISS, None)]
    assert k0 not in kvcr._core._block_record_map
    assert not _has_outstanding_operations(kvcr)
    assert kvcr._core._g3._evictable.score(k0) is None
    assert all(slot not in kvcr._core._g3._free_slots for slot in k0_slots)
    assert set(k0_slots).issubset(kvcr._core._g3._quarantined_slots)
    assert {(e.keys, e.tier, e.removed) for e in events} == {
        ((k0,), CacheTier.LOCAL_G2, True),
        ((k0,), CacheTier.G3, True),
    }
    assert policy.removed == [k0]
    assert any("quarantining slots" in rec.message for rec in caplog.records)

    # Also verify G3-only drop() with OSError quarantines slots and finishes drop.
    # Deposit k0 again to push k1 into G3-only.
    monkeypatch.setattr(os, "pwrite", real_pwrite)
    h0_again = kvcr.deposit({k0: refs(0)})
    assert dict(_poll_until(kvcr, lambda d: h0_again in dict(d)))[h0_again][k0].success
    k1_slots = kvcr._core._block_record_map[k1].g3.slots
    events.clear()
    policy.removed.clear()
    monkeypatch.setattr(
        os,
        "pwrite",
        lambda fd, buf, offset: (_ for _ in ()).throw(
            OSError(errno.EIO, "disk failure on G3-only drop")
        ),
    )
    kvcr.submit_hint(_router_hint(None, (_key_hash(k1),), action_type="kv.invalidate"))
    assert reports.pop().status is HintStatus.COMPLETED
    assert kvcr.query((k1,)) == [(QueryStatus.MISS, None)]
    assert k1 not in kvcr._core._block_record_map
    assert all(slot not in kvcr._core._g3._free_slots for slot in k1_slots)
    assert set(k1_slots).issubset(kvcr._core._g3._quarantined_slots)
    assert InventoryEvent((k1,), CacheTier.G3, removed=True) in events
    assert policy.removed == [k1]

    # Also verify _rollback() with OSError quarantines slots without crashing.
    k2 = BlockKey(b"err-0002")
    monkeypatch.setattr(os, "pwrite", real_pwrite)
    agent.hold_g3_writes = True
    h_rb = kvcr.deposit({k2: refs(0)})
    _poll_until(kvcr, lambda _: k0 in kvcr._core._g3._pending_keys)
    rb_op = next(iter(kvcr._core._g3._active.values()))
    rb_slots = rb_op.reservations[0].residency.slots
    with kvcr._core._state_lock:
        kvcr._core._invalidation_handler.submit((k0,), include_g3=True)
    monkeypatch.setattr(
        os,
        "pwrite",
        lambda fd, buf, offset: (_ for _ in ()).throw(
            OSError(errno.EIO, "disk failure on rollback scrub")
        ),
    )
    rb_op.deadline = kvcr._core._clock() - 1
    agent.hold_g3_writes = False
    _poll_until(kvcr, lambda _: k0 not in kvcr._core._g3._pending_keys)
    assert all(slot not in kvcr._core._g3._free_slots for slot in rb_slots)
    assert set(rb_slots).issubset(kvcr._core._g3._quarantined_slots)
    assert dict(_poll_until(kvcr, lambda d: h_rb in dict(d)))[h_rb][k2].success


def test_kv_invalidate_upgrades_inflight_g2_move_and_survives_reopen(
    tmp_path: Path, monkeypatch
) -> None:
    """[1.3] Explicit kv.invalidate upgrades an in-flight G2-only move to G2+G3
    without double-counting outstanding ops, and reopen() cannot cancel it."""
    page = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(2 * page)
    primary.raw = b"M" * page + b"N" * page
    local = ctypes.create_string_buffer(page)
    events: list[InventoryEvent] = []
    kvcr, _, paths = _new_g3_runner(
        tmp_path,
        local,
        primary,
        slot_count=1,
        g3_slot_count=2,
        inventory_sink=events.append,
    )
    reports = _record_hint_results(monkeypatch, kvcr)

    k1, k2 = BlockKey(b"upg-0001"), BlockKey(b"upg-0002")
    assert _deposit_sync(kvcr, k1, 0).success
    assert _deposit_sync(kvcr, k2, 1).success  # k1 spills to G3
    fh = kvcr.fetch((k1,))  # k1 is now in BOTH G2 and G3
    entry = dict(_poll_until(kvcr, lambda d: fh in dict(d)))[fh][k1]
    assert entry.success and entry.release_handle is not None
    assert kvcr.release((entry.release_handle,)) == [(entry.release_handle, True)]

    k1_slot = kvcr._core._block_record_map[k1].g3.slots[0]
    assert _slot_bytes(paths, k1_slot, page) == b"M" * page

    # Simulate an in-flight G2-only kv.move holding an op dependency on k1.
    move_op_id = ("source_pin", 99)
    with kvcr._core._state_lock:
        kvcr._core._block_record_map[k1].add_in_flight_op(move_op_id)
        marked = kvcr._core._invalidation_handler.submit(
            (k1,), key_layout=("",), include_g3=False
        )
        assert marked == (k1,)
        assert not kvcr._core._invalidation_handler.targets_g3(k1)
        outstanding_before = kvcr._core._outstanding_operations

    # Explicit kv.invalidate arrives while G2-only move is in flight!
    events.clear()
    kvcr.submit_hint(_router_hint(None, (_key_hash(k1),), action_type="kv.invalidate"))
    report = reports.pop()
    assert report.status is HintStatus.COMPLETED
    assert report.failures is None
    assert kvcr._core._invalidation_handler.targets_g3(k1)
    assert kvcr._core._outstanding_operations == outstanding_before

    # The G2-only move fails and calls reopen((k1,)): MUST NOT cancel explicit
    # invalidation!
    with kvcr._core._state_lock:
        kvcr._core._invalidation_handler.reopen((k1,))
    assert kvcr._core._invalidation_handler.has_pending()
    assert kvcr._core._invalidation_handler.targets_g3(k1)
    assert kvcr.query((k1,)) == [(QueryStatus.MISS, None)]

    # Once the failed move releases its op dependency, drain drops BOTH G2 and G3!
    with kvcr._core._state_lock:
        kvcr._core._block_record_map[k1].discard_in_flight_op(move_op_id)
        kvcr._core._invalidation_handler.notify(k1)
        kvcr._core._drain_invalidation()

    assert not kvcr._core._invalidation_handler.has_pending()
    assert not _has_outstanding_operations(kvcr)
    assert k1 not in kvcr._core._block_record_map
    assert _slot_bytes(paths, k1_slot, page) == b"\x00" * page
    assert {(e.keys, e.tier, e.removed) for e in events} == {
        ((k1,), CacheTier.LOCAL_G2, True),
        ((k1,), CacheTier.G3, True),
    }

    # Also verify G2-only block (no G3 copy) upgrades during in-flight move and
    # survives reopen().
    k3 = BlockKey(b"upg-0003")
    assert _deposit_sync(kvcr, k3, 0).success
    assert kvcr._core._block_record_map[k3].g3 is None
    with kvcr._core._state_lock:
        kvcr._core._block_record_map[k3].add_in_flight_op(("source_pin", 100))
        assert kvcr._core._invalidation_handler.submit(
            (k3,), key_layout=("",), include_g3=False
        ) == (k3,)
        outstanding_k3 = kvcr._core._outstanding_operations
    kvcr.submit_hint(_router_hint(None, (_key_hash(k3),), action_type="kv.invalidate"))
    assert reports.pop().status is HintStatus.COMPLETED
    assert kvcr._core._invalidation_handler.targets_g3(k3)
    assert kvcr._core._outstanding_operations == outstanding_k3
    with kvcr._core._state_lock:
        kvcr._core._invalidation_handler.reopen((k3,))
        assert kvcr._core._invalidation_handler.targets_g3(k3)
        kvcr._core._block_record_map[k3].discard_in_flight_op(("source_pin", 100))
        kvcr._core._invalidation_handler.notify(k3)
        kvcr._core._drain_invalidation()
    assert k3 not in kvcr._core._block_record_map
    assert not _has_outstanding_operations(kvcr)


def test_g3_scrub_uses_o_direct_buffer_and_falls_back_on_einval(
    tmp_path: Path, monkeypatch
) -> None:
    """[1.4] _scrub_slots writes via reusable page-aligned mmap on _direct_fds,
    falls back to _owner_fds + fdatasync on EINVAL, and closes mmap on close."""
    page = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(3 * page)
    primary.raw = b"D" * page + b"E" * page + b"F" * page
    local = ctypes.create_string_buffer(page)
    kvcr, _, paths = _new_g3_runner(
        tmp_path, local, primary, slot_count=1, g3_slot_count=3
    )
    reports = _record_hint_results(monkeypatch, kvcr)
    g3 = kvcr._core._g3

    k1, k2, k3 = BlockKey(b"dir-0001"), BlockKey(b"dir-0002"), BlockKey(b"dir-0003")
    assert _deposit_sync(kvcr, k1, 0).success
    assert _deposit_sync(kvcr, k2, 1).success  # k1 spills to G3
    assert _deposit_sync(kvcr, k3, 2).success  # k2 spills to G3
    k1_slot = kvcr._core._block_record_map[k1].g3.slots[0]
    k2_slot = kvcr._core._block_record_map[k2].g3.slots[0]

    # Case A: O_DIRECT path uses _direct_fds and reusable mmap buffer.
    real_pwrite = os.pwrite
    real_fdatasync = os.fdatasync
    pwrite_calls: list[tuple[int, int, int]] = []
    fdatasync_fds: list[int] = []

    def spy_pwrite(fd, buf, offset):
        pwrite_calls.append((fd, len(buf), offset))
        return real_pwrite(fd, buf, offset)

    def spy_fdatasync(fd):
        fdatasync_fds.append(fd)
        return real_fdatasync(fd)

    monkeypatch.setattr(os, "pwrite", spy_pwrite)
    monkeypatch.setattr(os, "fdatasync", spy_fdatasync)
    kvcr.submit_hint(_router_hint(None, (_key_hash(k1),), action_type="kv.invalidate"))
    assert reports.pop().status is HintStatus.COMPLETED
    assert _slot_bytes(paths, k1_slot, page) == b"\x00" * page
    assert g3._scrub_buffer is not None and isinstance(g3._scrub_buffer, mmap.mmap)
    first_buf_id = id(g3._scrub_buffer)
    assert any(fd in g3._direct_fds for fd, _, _ in pwrite_calls)
    for _, length, offset in pwrite_calls:
        assert length % page == 0 and offset % page == 0

    # Case B: EINVAL on _direct_fds falls back to _owner_fds + fdatasync and
    # reuses the mmap buffer.
    pwrite_calls.clear()
    fdatasync_fds.clear()

    def einval_on_direct(fd, buf, offset):
        pwrite_calls.append((fd, len(buf), offset))
        if fd in g3._direct_fds:
            raise OSError(errno.EINVAL, "O_DIRECT rejected")
        return real_pwrite(fd, buf, offset)

    monkeypatch.setattr(os, "pwrite", einval_on_direct)
    kvcr.submit_hint(_router_hint(None, (_key_hash(k2),), action_type="kv.invalidate"))
    assert reports.pop().status is HintStatus.COMPLETED
    assert _slot_bytes(paths, k2_slot, page) == b"\x00" * page
    assert id(g3._scrub_buffer) == first_buf_id
    assert any(fd in g3._direct_fds for fd, _, _ in pwrite_calls)
    assert any(fd in g3._owner_fds for fd, _, _ in pwrite_calls)
    assert g3._owner_fds[0] in fdatasync_fds

    # Closing KVCR closes the cached zero mmap cleanly.
    kvcr.close()
    assert g3._scrub_buffer is None


def test_short_ttl_no_evict_block_does_not_pin_sweep_interval_and_releases_promptly(
    tmp_path: Path, monkeypatch
) -> None:
    """[1.5] A no_evict block with ttl_ms=1 must NOT pin _next_ttl_sweep_at to 1ms,
    and releasing its retention claim pulls the next sweep so it expires promptly."""
    page = os.sysconf("SC_PAGE_SIZE")
    primary = ctypes.create_string_buffer(3 * page)
    primary.raw = b"1" * page + b"2" * page + b"3" * page
    local = ctypes.create_string_buffer(3 * page)
    kvcr, _, _ = _new_g3_runner(
        tmp_path,
        local,
        primary,
        slot_count=3,
        g3_slot_count=2,
        idle_ttl_ms=None,
        ttl_sweep_interval_ms=5000,
    )
    now = [0.0]
    kvcr._core._clock = lambda: now[0]

    sweep_calls: list[float] = []
    real_sweep = kvcr._core._sweep_idle_ttl

    def counted_sweep(current=None):
        sweep_calls.append(now[0] if current is None else current)
        return real_sweep(current)

    monkeypatch.setattr(kvcr._core, "_sweep_idle_ttl", counted_sweep)

    # Deposit a no_evict block with ttl_ms=1: must NOT pull sweep to 0.001s!
    k_pinned = BlockKey(b"pin-1ms0")
    pin_entry = _deposit_sync(kvcr, k_pinned, 0, no_evict=True, ttl_ms=1)
    assert pin_entry.success and pin_entry.release_handle is not None
    assert kvcr._core._next_ttl_sweep_at == pytest.approx(5.0)

    # Polling repeatedly over 4.9 seconds performs ZERO O(N) sweeps.
    for step_ms in (1, 5, 20, 100, 1000, 4900):
        now[0] = step_ms / 1000
        kvcr.poll_completed()
    assert sweep_calls == []
    assert kvcr.query((k_pinned,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]

    # At t=5.0s, one sweep runs and reschedules to t=10.0s (NOT t=5.001s!).
    now[0] = 5.0
    kvcr.poll_completed()
    assert sweep_calls == [5.0]
    assert kvcr._core._next_ttl_sweep_at == pytest.approx(10.0)
    assert kvcr.query((k_pinned,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]

    # Releasing the no_evict claim immediately pulls _next_ttl_sweep_at so the
    # next poll expires k_pinned promptly without waiting until t=10.0s!
    now[0] = 5.1
    assert kvcr.release((pin_entry.release_handle,)) == [
        (pin_entry.release_handle, True)
    ]
    assert kvcr._core._next_ttl_sweep_at is not None
    assert kvcr._core._next_ttl_sweep_at <= 5.1
    kvcr.poll_completed()
    assert kvcr.query((k_pinned,)) == [(QueryStatus.MISS, None)]
    assert not kvcr._core._ttl_keys

    # Also test releasing a no_evict block BEFORE its per-block TTL elapses:
    # deposited at t=10.0 with ttl_ms=200, released at t=10.05 -> expires at t=10.2!
    now[0] = 10.0
    k_future = BlockKey(b"pin-200m")
    entry2 = _deposit_sync(kvcr, k_future, 1, no_evict=True, ttl_ms=200)
    assert entry2.success and entry2.release_handle is not None
    assert kvcr._core._next_ttl_sweep_at == pytest.approx(15.0)
    now[0] = 10.05
    assert kvcr.release((entry2.release_handle,)) == [(entry2.release_handle, True)]
    assert kvcr._core._next_ttl_sweep_at == pytest.approx(10.2)
    now[0] = 10.15
    kvcr.poll_completed()
    assert kvcr.query((k_future,)) == [(QueryStatus.HIT, CacheTier.LOCAL_G2)]
    now[0] = 10.2
    kvcr.poll_completed()
    assert kvcr.query((k_future,)) == [(QueryStatus.MISS, None)]

    # Verify the same non-pinning invariant when global idle_ttl_ms is ALSO enabled.
    local_global = ctypes.create_string_buffer(2 * page)
    kvcr_global, _, _ = _new_g3_runner(
        tmp_path / "global",
        local_global,
        primary,
        slot_count=2,
        g3_slot_count=2,
        idle_ttl_ms=1000,
        ttl_sweep_interval_ms=5000,
    )
    now_g = [0.0]
    kvcr_global._core._clock = lambda: now_g[0]
    pin_g = _deposit_sync(
        kvcr_global, BlockKey(b"gpin-1ms"), 0, no_evict=True, ttl_ms=1
    )
    assert pin_g.success and pin_g.release_handle is not None
    kvcr_global.poll_completed()
    # Must schedule at global idle_ttl_ms (1.0s), NOT pinned to 0.001s!
    assert kvcr_global._core._next_ttl_sweep_at == pytest.approx(1.0)
    kvcr_global.close()
