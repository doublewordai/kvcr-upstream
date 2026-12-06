# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The tracer's OTLP export (KVCR_TRACER_EXPORTER=otlp): aggregation, flushing
and exporter configuration."""

import ctypes
import gc
import threading
import time

import pytest
from _kvcr_test_utils import FakeNixlAgent, _buffer_region, _new_local_kvcr

from kvcr import _nvtx

pytest.importorskip("numpy")
otlp_export = pytest.importorskip("kvcr._nvtx.otlp_export")

from opentelemetry.exporter.otlp.proto.common._internal.metrics_encoder import (  # noqa: E402
    encode_metrics,
)
from opentelemetry.sdk.metrics.export import (  # noqa: E402
    AggregationTemporality,
    MetricExporter,
    MetricExportResult,
)

BLOCK = 16


class MemoryExporter(MetricExporter):
    def __init__(self):
        super().__init__()
        self.exported = []
        self.fail = False

    def export(self, metrics_data, timeout_millis=10_000, **kwargs):
        if self.fail:
            return MetricExportResult.FAILURE
        self.exported.append(metrics_data)
        return MetricExportResult.SUCCESS

    def force_flush(self, timeout_millis=10_000):
        return True

    def shutdown(self, timeout_millis=30_000, **kwargs):
        pass


@pytest.fixture
def otlp(monkeypatch):
    """Selects the OTLP exporter, with an in-memory metric exporter that the
    thread never ticks."""
    exporters = []

    def exporter():
        exporters.append(MemoryExporter())
        return exporters[-1]

    monkeypatch.setenv("KVCR_NVTX_LEVEL", "low")
    monkeypatch.setenv("KVCR_TRACER_EXPORTER", "otlp")
    monkeypatch.setenv("OTEL_METRIC_EXPORT_INTERVAL", "3600000")
    monkeypatch.setattr(otlp_export, "_PIPELINE", None)
    monkeypatch.setattr(otlp_export, "_metric_exporter", lambda timeout_ms: exporter())

    class Otlp:
        def tracer(self):
            return _nvtx.create_tracer()

        @property
        def metric_exporter(self):
            return exporters[-1]

        @property
        def pipeline(self):
            return otlp_export._PIPELINE

    yield Otlp()
    if otlp_export._PIPELINE is not None:
        otlp_export._PIPELINE._stop.set()


def _points(metrics_data):
    """{(metric, attributes): value, or (count, buckets) for histograms}."""
    (resource_metrics,) = metrics_data.resource_metrics
    (scope_metrics,) = resource_metrics.scope_metrics
    points = {}
    for metric in scope_metrics.metrics:
        for point in metric.data.data_points:
            key = (metric.name, tuple(sorted(point.attributes.items())))
            if hasattr(point, "bucket_counts"):
                points[key] = (point.count, list(point.bucket_counts))
            else:
                points[key] = point.value
    return points


def _event(name, status, reason="none"):
    return (
        "kvcr.trace.events",
        (("event", name), ("reason", reason), ("status", status)),
    )


def _count(metric, event, field):
    return (f"kvcr.trace.{metric}", (("event", event), ("field", field)))


def _span(name):
    return ("kvcr.trace.span.duration", (("span", name),))


def _mark(tracer, name, **fields):
    tracer._emit(name, 1, fields, method=tracer.domain.mark)


def _push(tracer, name):
    tracer._emit(name, 1, {}, method=tracer.domain.push_range)


def _histogram(metrics_data, name):
    """The span histogram data point for one range name."""
    for metric in metrics_data.resource_metrics[0].scope_metrics[0].metrics:
        for point in metric.data.data_points:
            if point.attributes.get("span") == name:
                return point
    raise KeyError(name)


def test_events_counts_and_spans(otlp):
    tracer = otlp.tracer()
    trace = tracer.begin(4)
    tracer.pop(trace.push())
    trace.finish("success", completed_blocks=3)
    tracer.begin(2).finish("miss")
    _mark(tracer, "target.write_done.received", completed_blocks=0, completed_bytes=-1)

    assert otlp.pipeline.flush()
    (data,) = otlp.metric_exporter.exported
    points = _points(data)
    assert points[_event("source.pin.completed", "partial", "unknown")] == 1
    assert points[_event("source.pin.completed", "miss", "not_resident")] == 1
    assert points[_event("target.write_done.received", "pending")] == 1
    assert points[_count("blocks", "source.pin.completed", "completed")] == 3
    # Zero and unknown (-1) values are not counted.
    assert _count("blocks", "target.write_done.received", "completed") not in points
    assert _count("bytes", "target.write_done.received", "completed") not in points
    assert points[_span("source.pin.framework")][0] == 1
    span_count, buckets = points[_span("source.pin.wait")]
    assert span_count == 2 and sum(buckets) == 2
    assert len(buckets) == len(otlp_export.SPAN_BUCKETS) + 1


def test_context_marks_are_not_counted(otlp):
    tracer = otlp.tracer()
    tracer._emit("request.context", 7, {}, method=tracer.domain.mark, context=True)
    _mark(tracer, "hint.discarded")
    otlp.pipeline.flush()
    points = _points(otlp.metric_exporter.exported[0])
    assert list(points) == [_event("hint.discarded", "pending")]


def test_identities_and_categories_add_no_attributes(otlp):
    tracer = otlp.tracer()
    tracer._emit(
        "source.pin.waiter",
        7,
        {"source_op_id": 3, "op_handle": 9},
        method=tracer.domain.mark,
        category=tracer.category,
    )
    range_id = tracer._emit(
        "nixl.write", 8, {"transfer_id": 5}, method=tracer.domain.start_range
    )
    tracer.domain.end_range(range_id)
    otlp.pipeline.flush()
    points = _points(otlp.metric_exporter.exported[0])
    assert set(points) == {_event("source.pin.waiter", "pending"), _span("nixl.write")}


def test_start_and_end_ranges_record_durations_across_threads(otlp):
    tracer = otlp.tracer()
    domain = tracer.domain
    range_id = tracer._emit("nixl.write", 5, {}, method=domain.start_range)
    ender = threading.Thread(target=domain.end_range, args=(range_id,))
    ender.start()
    ender.join()

    otlp.pipeline.flush()
    assert _points(otlp.metric_exporter.exported[0])[_span("nixl.write")][0] == 1


def test_counts_from_a_finished_thread_are_still_exported(otlp):
    tracer = otlp.tracer()
    worker = threading.Thread(
        target=_mark,
        args=(tracer, "target.write_done.received"),
        kwargs={"completed_blocks": 3},
    )
    worker.start()
    worker.join()
    del worker
    gc.collect()

    otlp.pipeline.flush()
    points = _points(otlp.metric_exporter.exported[0])
    assert points[_event("target.write_done.received", "pending")] == 1
    assert points[_count("blocks", "target.write_done.received", "completed")] == 3


def test_span_buckets_are_upper_inclusive_with_an_overflow_bucket(otlp):
    tracer = otlp.tracer()
    durations = (0.0, 1e-6, 1.5e-6, 1e-3, 30.0, 31.0)
    for seconds in durations:
        tracer.domain._span("target.main.consume", seconds)

    otlp.pipeline.flush()
    point = _histogram(otlp.metric_exporter.exported[0], "target.main.consume")
    expected = [0] * (len(otlp_export.SPAN_BUCKETS) + 1)
    for bucket in (0, 0, 1, otlp_export.SPAN_BUCKETS.index(1e-3), -2, -1):
        expected[bucket] += 1
    assert list(point.bucket_counts) == expected
    assert list(point.explicit_bounds) == list(otlp_export.SPAN_BUCKETS)
    assert point.count == len(durations)
    assert point.sum == pytest.approx(sum(durations))
    assert (point.min, point.max) == (0.0, 31.0)


def test_status_and_reason_outside_the_enums_still_get_labels(otlp):
    tracer = otlp.tracer()
    tracer.domain.mark("source.write.completed", 0, {"status": 99, "reason": "custom"})
    otlp.pipeline.flush()
    assert _points(otlp.metric_exporter.exported[0]) == {
        _event("source.write.completed", "unknown", "custom"): 1
    }


def test_unbalanced_pop_neither_raises_nor_disturbs_later_ranges(otlp):
    tracer = otlp.tracer()
    tracer.pop(True)
    _push(tracer, "target.main.consume")
    _push(tracer, "nixl.write.submit")
    tracer.pop(True)
    tracer.pop(True)

    otlp.pipeline.flush()
    points = _points(otlp.metric_exporter.exported[0])
    assert (
        points[_span("target.main.consume")][0]
        == points[_span("nixl.write.submit")][0]
        == 1
    )


def test_a_range_open_during_an_export_is_counted_once_after_it_ends(otlp):
    tracer = otlp.tracer()
    _push(tracer, "target.main.consume")
    otlp.pipeline.flush()
    assert not otlp.metric_exporter.exported
    time.sleep(0.02)
    tracer.pop(True)

    otlp.pipeline.flush()
    (data,) = otlp.metric_exporter.exported
    point = _histogram(data, "target.main.consume")
    assert point.count == 1 and point.min >= 0.02


def test_a_failed_export_is_resent_in_full(otlp):
    tracer = otlp.tracer()
    otlp.metric_exporter.fail = True
    _mark(tracer, "hint.discarded")
    assert not otlp.pipeline.flush()
    otlp.metric_exporter.fail = False
    _mark(tracer, "hint.discarded")
    assert otlp.pipeline.flush()

    (data,) = otlp.metric_exporter.exported
    assert _points(data)[_event("hint.discarded", "pending")] == 2


def test_byte_totals_above_32_bits_are_encoded_as_integers(otlp):
    tracer = otlp.tracer()
    copied = 118_769_057_792
    for _ in range(3):
        _mark(
            tracer,
            "source.write.completed",
            status=_nvtx.Status.SUCCESS,
            completed_blocks=16181,
            completed_bytes=copied,
        )
    otlp.pipeline.flush()

    request = encode_metrics(otlp.metric_exporter.exported[0])
    (scope_metrics,) = request.resource_metrics[0].scope_metrics
    (byte_sums,) = [m for m in scope_metrics.metrics if m.name == "kvcr.trace.bytes"]
    (point,) = byte_sums.sum.data_points
    assert point.WhichOneof("value") == "as_int"
    assert point.as_int == 3 * copied


def test_totals_are_exact_while_the_export_thread_runs(otlp, monkeypatch):
    monkeypatch.setenv("OTEL_METRIC_EXPORT_INTERVAL", "2")
    tracer = otlp.tracer()
    threads, per_thread = 4, 5000

    def emit():
        for _ in range(per_thread):
            _mark(
                tracer,
                "target.write_done.received",
                completed_blocks=2,
                completed_bytes=7,
            )
            _push(tracer, "target.main.consume")
            tracer.pop(True)

    emitters = [threading.Thread(target=emit) for _ in range(threads)]
    for thread in emitters:
        thread.start()
    for thread in emitters:
        thread.join()
    otlp.pipeline.flush()

    exported = list(otlp.metric_exporter.exported)
    assert len(exported) > 1
    totals = {}
    for key, value in _points(exported[-1]).items():
        if key[0] == "kvcr.trace.span.duration":
            count, buckets = value
            assert sum(buckets) == count
            value = count
        totals[key] = value
    emitted = threads * per_thread
    assert totals == {
        _event("target.write_done.received", "pending"): emitted,
        _count("blocks", "target.write_done.received", "completed"): 2 * emitted,
        _count("bytes", "target.write_done.received", "completed"): 7 * emitted,
        _span("target.main.consume"): emitted,
    }


def test_each_export_sends_cumulative_totals_from_process_start(otlp):
    tracer = otlp.tracer()
    _mark(tracer, "hint.discarded")
    otlp.pipeline.flush()
    _mark(tracer, "hint.discarded")
    otlp.pipeline.flush()
    otlp.pipeline.flush()

    key = _event("hint.discarded", "pending")
    assert [_points(data)[key] for data in otlp.metric_exporter.exported] == [1, 2, 2]
    (resource_metrics,) = otlp.metric_exporter.exported[0].resource_metrics
    metrics = resource_metrics.scope_metrics[0].metrics
    assert metrics[0].data.aggregation_temporality == AggregationTemporality.CUMULATIVE
    starts = {
        data.resource_metrics[0]
        .scope_metrics[0]
        .metrics[0]
        .data.data_points[0]
        .start_time_unix_nano
        for data in otlp.metric_exporter.exported
    }
    assert len(starts) == 1


def _local_kvcr(buffers):
    agent = FakeNixlAgent()
    agent.state = "DONE"
    framework = ctypes.create_string_buffer(BLOCK * 2)
    memory = ctypes.create_string_buffer(BLOCK * 2)
    buffers.extend((framework, memory))
    return _new_local_kvcr(
        agent,
        memory,
        2,
        local_dram_backend="LOCAL",
        framework_regions=[_buffer_region(framework, BLOCK)],
    )


def test_instances_share_the_pipeline_and_a_close_drops_nothing(otlp):
    otlp.tracer()
    buffers = []
    first, second = _local_kvcr(buffers), _local_kvcr(buffers)
    assert first._core._nvtx.domain._shards is second._core._nvtx.domain._shards
    _mark(first._core._nvtx, "hint.discarded")
    first.close()
    _mark(second._core._nvtx, "hint.discarded")

    otlp.pipeline.flush()
    (data,) = otlp.metric_exporter.exported
    assert _points(data)[_event("hint.discarded", "pending")] == 2
    second.close()


def test_resource_carries_the_standard_attributes(otlp, monkeypatch):
    monkeypatch.setenv("OTEL_SERVICE_NAME", "kvcr-worker")
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "benchmark.run=r1,kvcr.mode=inproc")
    tracer = otlp.tracer()
    _mark(tracer, "hint.discarded")
    otlp.pipeline.flush()
    (resource_metrics,) = otlp.metric_exporter.exported[0].resource_metrics
    attributes = resource_metrics.resource.attributes
    assert attributes["service.name"] == "kvcr-worker"
    assert attributes["benchmark.run"] == "r1"
    assert attributes["kvcr.mode"] == "inproc"
    assert attributes["service.instance.id"]

    monkeypatch.delenv("OTEL_SERVICE_NAME")
    monkeypatch.delenv("OTEL_RESOURCE_ATTRIBUTES")
    other = otlp_export._resource().attributes
    assert other["service.name"] == "kvcr"
    assert other["service.instance.id"] != attributes["service.instance.id"]


def test_interval_comes_from_the_standard_variable(monkeypatch):
    monkeypatch.setenv("OTEL_METRIC_EXPORT_INTERVAL", "250")
    assert otlp_export._milliseconds("OTEL_METRIC_EXPORT_INTERVAL", 60000) == 250
    monkeypatch.delenv("OTEL_METRIC_EXPORT_INTERVAL")
    assert otlp_export._milliseconds("OTEL_METRIC_EXPORT_INTERVAL", 60000) == 60000
    for invalid in ("soon", "0"):
        monkeypatch.setenv("OTEL_METRIC_EXPORT_INTERVAL", invalid)
        with pytest.raises(ValueError):
            otlp_export._milliseconds("OTEL_METRIC_EXPORT_INTERVAL", 60000)


def test_export_deadline_comes_from_the_metric_export_timeout(monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_METRICS_TIMEOUT", "3600")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TIMEOUT", "3600")
    assert otlp_export._metric_exporter(2500)._timeout == 2.5


def test_invalid_setting_leaves_tracing_off(monkeypatch, caplog):
    monkeypatch.setenv("KVCR_NVTX_LEVEL", "low")
    monkeypatch.setenv("KVCR_TRACER_EXPORTER", "otlp")
    monkeypatch.setenv("OTEL_METRIC_EXPORT_TIMEOUT", "soon")
    monkeypatch.setattr(otlp_export, "_PIPELINE", None)
    monkeypatch.setattr(_nvtx, "_WARNED", set())
    assert _nvtx.create_tracer() is None
    assert "KVCR OTLP metrics unavailable" in caplog.text
    assert otlp_export._PIPELINE is None


def test_the_thread_exports_every_interval(otlp, monkeypatch):
    monkeypatch.setenv("OTEL_METRIC_EXPORT_INTERVAL", "20")
    tracer = otlp.tracer()
    _mark(tracer, "hint.discarded")
    deadline = time.monotonic() + 5
    while not otlp.metric_exporter.exported and time.monotonic() < deadline:
        time.sleep(0.01)
    points = _points(otlp.metric_exporter.exported[0])
    assert points[_event("hint.discarded", "pending")] == 1


def test_marks_racing_a_take_are_counted_exactly_once():
    aggregator = otlp_export.Aggregator()
    key, threads, per_thread = ("hint.discarded", 1, b""), 4, 20000
    done = threading.Event()
    totals = []

    def collect():
        while not done.is_set():
            totals.append(aggregator.take()[0].get(key, 0))

    def emit():
        shard = aggregator.local.shard
        for _ in range(per_thread):
            shard.mark(key, [(("hint.discarded", "requested_blocks"), 1)])

    collector = threading.Thread(target=collect)
    collector.start()
    emitters = [threading.Thread(target=emit) for _ in range(threads)]
    for thread in emitters:
        thread.start()
    for thread in emitters:
        thread.join()
    done.set()
    collector.join()
    totals.append(aggregator.take()[0].get(key, 0))
    assert sum(totals) == threads * per_thread
