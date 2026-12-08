# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Drop invalidated or moved G2/G3 copies after readers and transfers drain."""

from collections.abc import Collection
from typing import TYPE_CHECKING

from ..types import BlockKey, CacheTier, OpEntryResult
from .progress import _FAILED_RESULT

if TYPE_CHECKING:
    from .core import _BlockRecord, _KVCRCore


class _InvalidationHandler:
    """Remove sources under the owner lock after existing readers drain.
    Submission rejects new reads and deposits; a failed move reopens its keys.
    """

    def __init__(self, core: "_KVCRCore") -> None:
        self._core = core
        # (record, key_layout, include_g3, explicit): key_layout=None means
        # unrestricted removal; explicit=True prevents a failed move's reopen()
        # from cancelling an explicit or upgraded invalidation.
        self._pending: dict[
            BlockKey, tuple["_BlockRecord", tuple[str, ...] | None, bool, bool]
        ] = {}
        # Recheck only on submission or release, not every idle poll.
        self._dirty: dict[BlockKey, None] = {}

    def has_pending(self) -> bool:
        return bool(self._pending)

    def targets_g3(self, key: BlockKey) -> bool:
        pending = self._pending.get(key)
        return bool(pending is not None and pending[2])

    def rejected_entries(
        self, keys: Collection[BlockKey]
    ) -> dict[BlockKey, OpEntryResult]:
        """Check new requests once; admitted operations may resume during removal."""
        if not self._pending:
            return {}
        return {key: _FAILED_RESULT for key in keys if key in self._pending}

    def close(self) -> None:
        """Abandon pending removals after progress stops."""
        for record, _, _, _ in self._pending.values():
            record.pending_invalidation = False
        self._core._outstanding_operations -= len(self._pending)
        self._pending.clear()
        self._dirty.clear()

    def submit(
        self,
        keys: Collection[BlockKey],
        *,
        key_layout: tuple[str, ...] | None = None,
        include_g3: bool = False,
    ) -> tuple[BlockKey, ...]:
        """Queue removal of G2 (and optionally G3) copies; return the keys marked.

        Keys protected by no_evict or held in another complete layout are left
        alone. When ``include_g3`` is False (moves / evict-on-fetch), only G2
        copies (or in-flight local deposits/fetches) are targeted and G3 is
        never touched. When ``include_g3`` is True (explicit invalidation and
        idle-TTL expiry), G3-only, G2+G3, and in-flight G3-store blocks are
        also eligible while still honoring no_evict retention claims; an
        existing G2-only pending move is upgraded in place to an unrestricted
        G2+G3 invalidation.
        """
        core = self._core
        local_dram = core._local_dram
        g3 = core._g3 if include_g3 else None
        if local_dram is None and g3 is None:
            return ()
        marked: list[tuple[BlockKey, "_BlockRecord"]] = []
        upgraded: list[BlockKey] = []
        for key in dict.fromkeys(keys):
            record = core._block_record_map.get(key)
            if record is None:
                continue
            existing = self._pending.get(key)
            if existing is not None:
                existing_record, existing_layout, existing_include_g3, _ = existing
                local = existing_record.local_dram
                if (
                    include_g3
                    and (
                        not existing_include_g3
                        or (key_layout is None and existing_layout is not None)
                    )
                    and not (local is not None and local.retention_claims)
                ):
                    self._pending[key] = (existing_record, None, True, True)
                    self._dirty[key] = None
                    upgraded.append(key)
                continue
            local = record.local_dram
            if local is not None and (
                local.retention_claims
                or (key_layout is not None and local.key_layout != key_layout)
            ):
                continue
            if (
                local is None
                and g3 is not None
                and record.g3 is not None
                and key_layout is not None
                and record.g3.layout != key_layout
            ):
                continue
            has_local = local is not None or (
                local_dram is not None
                and any(
                    (op := local_dram._pending_residency_ops.get(op_id)) is not None
                    and key not in op.results
                    for op_id in record.active_op_ids
                )
            )
            has_g3 = g3 is not None and (
                record.g3 is not None or key in g3._pending_keys
            )
            if not (has_local or has_g3):
                continue
            self._pending[key] = (record, key_layout, include_g3, include_g3)
            core._outstanding_operations += 1
            self._dirty[key] = None
            marked.append((key, record))
        if marked:
            # Close admission atomically with progress acquiring readers, once
            # per batch. No slot reclamation or callbacks run under this lock.
            if local_dram is not None:
                state = local_dram._pools._source_state
                with state.lock:
                    for key, record in marked:
                        record.pending_invalidation = True
                        state.index.pop(key, None)
            else:
                for _, record in marked:
                    record.pending_invalidation = True
        return (*(key for key, _ in marked), *upgraded)

    def reopen(self, keys: Collection[BlockKey]) -> None:
        """Cancel a failed move's own pending keys; their copies stay readable."""
        for key in keys:
            pending = self._pending.get(key)
            if pending is None:
                continue
            if pending[3] or pending[2]:
                self._dirty[key] = None
                continue
            self._settle(key, pending[0], drop=False, include_g3=pending[2])

    def _restore_surviving_g3(self, key: BlockKey, record: "_BlockRecord") -> None:
        core = self._core
        g3 = core._g3
        if (
            g3 is None
            or core._block_record_map.get(key) is not record
            or record.g3 is None
            or record.pending_invalidation
        ):
            return
        if not record.g3.published:
            record.g3.published = True
            g3._residency_observer(key, record)
            core._publish_inventory((key,), CacheTier.G3, removed=False)
        if (
            core._block_record_map.get(key) is record
            and record.g3 is not None
            and not record.g3.claim_count
            and not record.pending_invalidation
        ):
            g3._make_evictable(key)

    def _settle(
        self,
        key: BlockKey,
        record: "_BlockRecord",
        *,
        drop: bool,
        include_g3: bool = False,
    ) -> bool:
        """Clear the pending mark, then drop or republish the copy; True if
        G2 capacity changed."""
        core = self._core
        pools = core._local_dram._pools if core._local_dram is not None else None
        g3 = core._g3
        # Clear intent before callbacks can redeposit this key or poll again.
        del self._pending[key]
        self._dirty.pop(key, None)
        record.pending_invalidation = False
        core._outstanding_operations -= 1
        local = record.local_dram
        if drop:
            if include_g3 and g3 is not None and record.g3 is not None:
                if local is not None and pools is not None:
                    # Detach and scrub G3 before any G2 removal callback runs so
                    # re-entrant callbacks cannot observe or race with G3.
                    _, residency = g3._detach_for_drop(key, scrub=True)
                    pools._drop(key)
                    current = core._block_record_map.get(key)
                    if residency.published and (current is None or current.g3 is None):
                        core._publish_inventory((key,), CacheTier.G3, removed=True)
                    core._prune_block_record(key)
                    return True
                g3.drop(key, scrub=True)
                return False
            if local is not None and pools is not None:
                pools._drop(key)
                self._restore_surviving_g3(key, record)
                return True
            self._restore_surviving_g3(key, record)
            core._prune_block_record(key)
            return False
        capacity_changed = False
        if local is not None and pools is not None:
            pools._publish_source(key, local)
            if not local.retention_claims and not local.source_readers:
                pools._make_evictable(key)
                capacity_changed = True
        self._restore_surviving_g3(key, record)
        if local is None or pools is None:
            core._prune_block_record(key)
        return capacity_changed

    def notify(self, key: BlockKey) -> None:
        if key in self._pending:
            self._dirty[key] = None

    @staticmethod
    def _is_ready(record: "_BlockRecord") -> bool:
        # Submission withdrew the source under the reader lock; its reader count
        # can now only decrease during owner-side completion processing.
        local = record.local_dram
        g3 = record.g3
        return not (
            record.in_flight_ops
            or (
                local is not None
                and (local.claim_count > local.retention_claims or local.source_readers)
            )
            or (g3 is not None and g3.claim_count > 0)
        )

    def drain(self) -> None:
        pools = (
            self._core._local_dram._pools
            if self._core._local_dram is not None
            else None
        )
        dirty, self._dirty = self._dirty, {}
        capacity_changed = False
        for key in dirty:
            # A preceding callback may have removed this key.
            pending = self._pending.get(key)
            if pending is None:
                continue
            record, layout, include_g3, _ = pending
            if not self._is_ready(record):
                continue
            local = record.local_dram
            # An earlier producer can grant retention or create a layout the
            # destination never held; keep that copy and reopen admission.
            keep = local is not None and (
                local.retention_claims
                or (layout is not None and local.key_layout != layout)
            )
            capacity_changed |= self._settle(
                key, record, drop=not keep, include_g3=include_g3
            )
        if capacity_changed and pools is not None:
            pools._resume_capacity_waiters()
            pools._update_capacity_pressure()
