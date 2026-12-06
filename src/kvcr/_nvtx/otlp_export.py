# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Export of KVCR's trace annotations as OTLP metrics, in place of NVTX.

Emitting threads only add to their own in-process aggregates. A daemon
thread exports them over OTLP/gRPC every ``OTEL_METRIC_EXPORT_INTERVAL``.
Configuration is the standard ``OTEL_*`` environment; the OpenTelemetry SDK
reads the endpoint, headers and resource attributes. See
docs/otlp-trace-export.md.
"""

import logging
import os
import time
from bisect import bisect_left
from itertools import count
from threading import Event, Lock, Thread, local
from uuid import uuid4

from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.sdk.metrics.export import (
    AggregationTemporality,
    Histogram,
    HistogramDataPoint,
    Metric,
    MetricExportResult,
    MetricsData,
    NumberDataPoint,
    ResourceMetrics,
    ScopeMetrics,
    Sum,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.util.instrumentation import InstrumentationScope

from ..types import Reason
from .payload import Status

_LOGGER = logging.getLogger(__name__)

# Upper bounds in seconds. The microsecond buckets keep short scopes such as
# nixl.write.submit apart instead of all landing in the first bucket.
SPAN_BUCKETS = (
    1e-6,
    2.5e-6,
    5e-6,
    1e-5,
    2.5e-5,
    5e-5,
    1e-4,
    2.5e-4,
    5e-4,
    1e-3,
    2.5e-3,
    5e-3,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
)
_STATUS_NAMES = {int(status): status.name.lower() for status in Status}
_COUNT_SUFFIXES = ("_blocks", "_bytes")
_PIPELINE = None
_PIPELINE_LOCK = Lock()


def create_exporter():
    """An exporter for one tracer; all share this process's export thread.

    Raises when a setting is invalid.
    """
    global _PIPELINE
    with _PIPELINE_LOCK:
        if _PIPELINE is None:
            interval = _milliseconds("OTEL_METRIC_EXPORT_INTERVAL", 60000)
            timeout = _milliseconds("OTEL_METRIC_EXPORT_TIMEOUT", 30000)
            _PIPELINE = Pipeline(
                _metric_exporter(timeout), _resource(), interval, timeout
            )
        return OtlpExporter(_PIPELINE)


def _milliseconds(variable, default):
    milliseconds = int(os.environ.get(variable) or default)
    if milliseconds <= 0:
        raise ValueError(f"{variable} must be positive")
    return milliseconds


def _metric_exporter(timeout_ms):
    """OTLP over gRPC, as Dynamo exports; the SDK reads its OTEL_* settings.

    The SDK exporter ignores the timeout passed to export() and takes its deadline
    from OTEL_EXPORTER_OTLP[_METRICS]_TIMEOUT, which the Python SDK reads in
    seconds where the spec says milliseconds. So the deadline comes from
    OTEL_METRIC_EXPORT_TIMEOUT, in milliseconds as everywhere else.
    """
    return OTLPMetricExporter(timeout=timeout_ms / 1000)


def _resource():
    """OTEL_SERVICE_NAME and OTEL_RESOURCE_ATTRIBUTES, plus a per-process ID.

    The ID keeps the streams of several engine processes, which share one
    environment, apart; it is not configurable.
    """
    resource = Resource.create({"service.instance.id": str(uuid4())})
    if str(resource.attributes.get("service.name", "")).startswith("unknown_service"):
        resource = resource.merge(Resource({"service.name": "kvcr"}))
    return resource


class _ThreadRanges(local):
    def __init__(self):
        self.stack = []


class OtlpExporter:
    """Takes the NVTX domain's place in the tracer and aggregates each annotation.

    With ``takes_fields`` set, the tracer passes each annotation's name,
    trace ID and field values instead of building an NVTX payload; context
    marks are not passed at all. Only totals per export interval are kept:
    nothing identifies a call, a request or a peer. docs/profiling.md lists
    what each call keeps.

    Emitting threads share no lock: under the GIL a thread that blocks on a
    lock held by a descheduled thread starts a convoy, after which every
    annotation hands the GIL over. So each thread adds to its own shard.
    """

    takes_fields = True

    def __init__(self, pipeline):
        self._shards = pipeline.aggregator.local
        self._range_ids = count()
        self._ranges = {}
        self._thread = _ThreadRanges()

    def get_category_id(self, name):
        """NVTX categories have no metric attribute."""
        return 0

    def mark(self, name, trace_id, fields):
        """Counts by name, status and reason, and adds ``*_blocks`` and
        ``*_bytes`` values above 0. The trace ID and other fields are ignored."""
        self._shards.shard.mark(
            (
                name,
                fields.get("status", Status.PENDING),
                fields.get("reason", Reason.NONE),
            ),
            [
                ((name, field), value)
                for field, value in fields.items()
                if field.endswith(_COUNT_SUFFIXES) and value > 0
            ],
        )

    def push_range(self, name, trace_id, fields):
        """Times a scope by name; the trace ID and fields are ignored."""
        self._thread.stack.append((name, time.perf_counter()))

    def pop_range(self):
        ended = time.perf_counter()
        name, started = self._thread.stack.pop()
        self._span(name, ended - started)

    def start_range(self, name, trace_id, fields):
        """Times a range by name, ending on any thread; the trace ID and
        fields are ignored."""
        range_id = next(self._range_ids)
        self._ranges[range_id] = (name, time.perf_counter())
        return range_id

    def end_range(self, range_id):
        ended = time.perf_counter()
        name, started = self._ranges.pop(range_id)
        self._span(name, ended - started)

    def _span(self, name, seconds):
        self._shards.shard.span(name, bisect_left(SPAN_BUCKETS, seconds), seconds)


class SpanHistogram:
    """Bucket counts over SPAN_BUCKETS, with sum, count, min and max."""

    __slots__ = ("buckets", "count", "sum", "min", "max")

    def __init__(self):
        self.buckets = [0] * (len(SPAN_BUCKETS) + 1)
        self.count = 0
        self.sum = 0.0
        self.min = float("inf")
        self.max = float("-inf")

    def observe(self, bucket, seconds):
        self.buckets[bucket] += 1
        self.count += 1
        self.sum += seconds
        if seconds < self.min:
            self.min = seconds
        if seconds > self.max:
            self.max = seconds

    def merge(self, other):
        self.buckets = [a + b for a, b in zip(self.buckets, other.buckets)]
        self.count += other.count
        self.sum += other.sum
        self.min = min(self.min, other.min)
        self.max = max(self.max, other.max)


class Shard:
    """One thread's event counts, count-field sums and span histograms.

    Its lock is shared only with the exporting thread, once per interval.
    ``take`` swaps in empty dictionaries made before locking.
    """

    __slots__ = ("lock", "events", "counts", "spans")

    def __init__(self):
        self.lock = Lock()
        self.events, self.counts, self.spans = {}, {}, {}

    def mark(self, event, counts):
        with self.lock:
            events = self.events
            events[event] = events.get(event, 0) + 1
            if counts:
                sums = self.counts
                for key, value in counts:
                    sums[key] = sums.get(key, 0) + value

    def span(self, name, bucket, seconds):
        with self.lock:
            histogram = self.spans.get(name)
            if histogram is None:
                histogram = self.spans[name] = SpanHistogram()
            histogram.observe(bucket, seconds)

    def take(self):
        empty = {}, {}, {}
        with self.lock:
            taken = self.events, self.counts, self.spans
            self.events, self.counts, self.spans = empty
        return taken


class _ThreadShard(local):
    def __init__(self, register):
        self.shard = Shard()
        register(self.shard)


class Aggregator:
    """All threads' shards; ``local.shard`` is the calling thread's."""

    def __init__(self):
        self._shards = []
        self._shards_lock = Lock()
        self.local = _ThreadShard(self._register)

    def _register(self, shard):
        with self._shards_lock:
            self._shards.append(shard)

    def take(self):
        """Everything recorded since the last take, merged across threads."""
        with self._shards_lock:
            shards = list(self._shards)
        batch = {}, {}, {}
        for shard in shards:
            _merge(batch, shard.take())
        return batch


def _merge(into, batch):
    events, counts, spans = into
    for key, value in batch[0].items():
        events[key] = events.get(key, 0) + value
    for key, value in batch[1].items():
        counts[key] = counts.get(key, 0) + value
    for key, histogram in batch[2].items():
        held = spans.get(key)
        if held is None:
            spans[key] = histogram
        else:
            held.merge(histogram)


class Pipeline:
    """One per process: the aggregator and the thread that exports it.

    Every export carries the totals since process start (cumulative
    temporality, as Dynamo's export does), so after a failed export the next
    one carries everything again.
    """

    def __init__(self, metric_exporter, resource, interval_ms, timeout_ms):
        self.aggregator = Aggregator()
        self._metric_exporter = metric_exporter
        self._resource = resource
        self._scope = InstrumentationScope("kvcr")
        self._interval = interval_ms / 1000
        self._timeout_ms = timeout_ms
        self._totals = {}, {}, {}
        self._flush_lock = Lock()
        self._start_ns = time.time_ns()
        self._warned = False
        self._stop = Event()
        # Nothing exports at exit: the daemon thread dies with the process, so
        # what was recorded since its last export, at most one interval, is lost.
        Thread(target=self._run, name="kvcr-otlp", daemon=True).start()

    def _run(self):
        while not self._stop.wait(self._interval):
            self.flush()

    def flush(self):
        """Export what was recorded since the last export; never raises."""
        with self._flush_lock:
            try:
                return self._flush()
            except Exception:
                _LOGGER.debug("KVCR OTLP metrics flush failed.", exc_info=True)
                return False

    def _flush(self):
        _merge(self._totals, self.aggregator.take())
        if not any(self._totals):
            return True
        try:
            result = self._metric_exporter.export(
                self._metrics_data(self._totals, self._start_ns, time.time_ns()),
                timeout_millis=self._timeout_ms,
            )
        except Exception as error:
            result = error
        if result is MetricExportResult.SUCCESS:
            return True
        if self._warned:
            _LOGGER.debug("KVCR OTLP metrics export failed: %s", result)
        else:
            self._warned = True
            _LOGGER.warning("KVCR OTLP metrics export failed (%s).", result)
        return False

    def _metrics_data(self, batch, start, now):
        events, counts, spans = batch
        temporality = AggregationTemporality.CUMULATIVE
        metrics = []
        if events:
            points = [
                NumberDataPoint(
                    attributes={
                        "event": name,
                        "status": _STATUS_NAMES.get(status, "unknown"),
                        "reason": getattr(reason, "value", str(reason)),
                    },
                    start_time_unix_nano=start,
                    time_unix_nano=now,
                    value=value,
                )
                for (name, status, reason), value in events.items()
            ]
            metrics.append(
                Metric(
                    name="kvcr.trace.events",
                    description="KVCR trace marks by event, status and reason.",
                    unit="{event}",
                    data=Sum(points, temporality, True),
                )
            )
        sums = {"_blocks": [], "_bytes": []}
        for (name, field), value in counts.items():
            label, _, unit = field.rpartition("_")
            sums["_" + unit].append(
                NumberDataPoint(
                    attributes={"event": name, "field": label},
                    start_time_unix_nano=start,
                    time_unix_nano=now,
                    value=value,
                )
            )
        for suffix, name, unit, what in (
            ("_blocks", "kvcr.trace.blocks", "{block}", "block"),
            ("_bytes", "kvcr.trace.bytes", "By", "byte"),
        ):
            if sums[suffix]:
                metrics.append(
                    Metric(
                        name=name,
                        description=f"Known {what} counts on KVCR trace marks, "
                        "by event and count field.",
                        unit=unit,
                        data=Sum(sums[suffix], temporality, True),
                    )
                )
        if spans:
            points = [
                HistogramDataPoint(
                    attributes={"span": name},
                    start_time_unix_nano=start,
                    time_unix_nano=now,
                    count=histogram.count,
                    sum=histogram.sum,
                    bucket_counts=list(histogram.buckets),
                    explicit_bounds=SPAN_BUCKETS,
                    min=histogram.min,
                    max=histogram.max,
                )
                for name, histogram in spans.items()
            ]
            metrics.append(
                Metric(
                    name="kvcr.trace.span.duration",
                    description="KVCR trace range durations by range.",
                    unit="s",
                    data=Histogram(points, temporality),
                )
            )
        return MetricsData(
            [
                ResourceMetrics(
                    self._resource, [ScopeMetrics(self._scope, metrics, "")], ""
                )
            ]
        )
