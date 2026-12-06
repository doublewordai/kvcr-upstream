<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Trace export over OTLP: aggregation and overhead

With `KVCR_TRACER_EXPORTER=otlp`, KVCR's tracer sends its annotations to an in-process aggregator instead of NVTX and pushes the totals as OpenTelemetry metrics over OTLP. NVTX and the `nvtx` package are not involved. [Profiling](profiling.md#export-as-otlp-metrics) covers the metrics and the configuration. This document explains how the annotations are aggregated and why the cost on KVCR's own threads stays small. The code is in `src/kvcr/_nvtx/otlp_export.py`.

The design rests on one split: an emitting thread only increments numbers in memory it alone writes, and a background thread does everything else once per export interval.

```mermaid
sequenceDiagram
  participant Code as KVCR code
  participant Exporter as OtlpExporter
  participant Shard as Calling thread's shard
  participant Flush as kvcr-otlp thread
  participant Exp as OTel SDK metric exporter
  Code->>Exporter: mark, push_range, pop_range, start_range or end_range with field values
  Exporter->>Shard: increment a count or a histogram bucket
  loop every OTEL_METRIC_EXPORT_INTERVAL
    Flush->>Shard: take swaps in empty dictionaries
    Flush->>Flush: merge shards, build MetricsData
    Flush->>Exp: export
  end
```

## On the emitting thread

The tracer calls are the same as with NVTX: `begin`, `pop`, and the trace objects' `mark`, `push`, `start` and `end`. With NVTX, `_PayloadEmitter._emit` fills a reusable NumPy structured payload for each call, and NVTX copies it. `OtlpExporter` takes the NVTX domain's place in the tracer and sets `takes_fields`, so the tracer replaces `_emit` with `_emit_fields` once, when it is built. From then on each annotation passes its name, trace ID and the keyword arguments the caller already collected straight to the exporter. Neither path checks for the other on each call, and context marks stop there. [What the metrics keep](profiling.md#what-the-metrics-keep) lists what each call keeps and ignores.

A **mark** then does the following:

1. It builds the key `(name, status, reason)`. Status and reason stay enum members; their strings are made once per series at export time.
2. It collects the `*_blocks` and `*_bytes` fields above 0.
3. It takes the calling thread's shard lock, which no other emitting thread uses, and adds to two dictionaries.

A **range** stores its name and `time.perf_counter()` on open: same-thread scopes in a thread-local stack, start/end ranges in a dictionary under a new range ID. On close it computes the duration, finds the bucket with `bisect`, and adds to the shard's histogram for that name. Spans carry no outcome; the marks in `kvcr.trace.events` do.

Kept off the emitting thread:

- The NumPy payload. It is about 1.06 µs of the NVTX path, more than the whole OTLP aggregation.
- Attribute dictionaries and attribute strings. They are built per series at export time, not per event.
- The OpenTelemetry SDK instruments. With attributes, one `Counter.add` measured about 5 µs and one `Histogram.record` 5.2 µs (SDK 1.46.1). A mark with two counts would cost 15.4 µs through three instruments, against about 1.1 µs through `OtlpExporter`.
- Protobuf encoding, the network, retries and timeouts.

The only allocations per annotation are the key tuple and the short list of counts. A series' first annotation in an interval also creates its dictionary entry or histogram.

## No lock shared between emitting threads

The first version used one process-wide lock, held for 0.1 to 0.6 µs per annotation. With two threads emitting, it caused 225 to 1505 voluntary context switches per 1000 annotations, against about 25 without tracing. The cause is a lock convoy under the GIL:

1. Every 5 ms, CPython makes the running thread release the GIL. Sometimes that thread is holding the aggregator lock at that moment.
2. The other thread then blocks on the aggregator lock and releases the GIL.
3. From then on the threads tend to take turns through the lock, and every annotation hands the GIL over with an operating-system context switch.

The aggregation therefore uses no lock shared between emitting threads. Each emitting thread gets its own `Shard` through a `threading.local`, registered with the process's `Aggregator` on first use. Only the export thread also takes a shard's lock, once per interval, and holds it for a few attribute stores. A thread that ends leaves its small shard registered; KVCR's threads are long-lived.

After the change, two emitting threads cause 25 to 31 voluntary context switches per 1000 annotations, the same as with tracing off.

## The export thread

The first tracer created with the OTLP exporter builds the process's pipeline: the SDK metric exporter, the resource, the aggregator, and the daemon thread `kvcr-otlp`. Every KVCR instance in the process shares it; a Guard with `--guard-count` above 1, for example, runs several cores in one process.

Each interval, the thread:

1. Swaps every shard's dictionaries for empty ones made before taking the shard's lock, and adds them to the process's totals.
2. Builds `MetricsData` with the four metrics and calls the OTLP/gRPC exporter. The exporter ignores the timeout passed to `export()`, so KVCR builds it with `OTEL_METRIC_EXPORT_TIMEOUT` as its deadline.

The temporality is always cumulative: each export carries the totals since process start, as Dynamo's export does, so the two streams read the same way in a backend. The totals hold one entry per series, and the series are few.

The metrics are not critical, so the pipeline stays simple: it neither retries nor buffers a failed export. The SDK exporter retries transient errors itself until the deadline. After that, the next export carries the totals again. KVCR logs its first failure as a warning and later ones at debug level; the SDK logs each retry and failure.

Exports never overlap; a lock serializes them. Closing a KVCR instance does not export: what it recorded goes out with the next interval, together with the other instances in the process. Nothing exports at exit either. The daemon thread dies with the process, so what was recorded after its last export, at most one interval, is lost; the metrics are not critical, and the exit never waits for the endpoint.

**Fork is not supported.** A child process forked after the pipeline exists inherits the shards and the gRPC channel but not the export thread, so it exports nothing. Dynamo and the vLLM CLI start processes with `spawn`, vLLM starts its workers before the scheduler builds KVCR, and KVCR itself never forks.

**The GIL during an export.** Building and encoding the export is Python work: about 2 to 3 ms for 200 series (about 17.8 KB of OTLP) on a busy host, and about 50 to 70 ms for the first export, which imports the protobuf modules. The export thread takes the GIL in 5 ms slices, so once per interval an emitting thread can wait up to about one slice. This shows in the maximum latency, not in the median or the 99.9th percentile.

## Measured costs

Measured on `swx-proton01` (AMD EPYC 7343, Python 3.12.11, OpenTelemetry SDK 1.46.1) with a cumulative exporter that encodes the OTLP protobuf but does not send it. The host was shared, with a load average of about 15. Times are per call.

| Configuration | A mark | A push/pop range |
| --- | --- | --- |
| `KVCR_NVTX_LEVEL=off` (the call site's `is None` check) | 0.03 µs | 0.03 µs |
| NVTX payload, domain that discards it | 1.06 µs | 0.73 µs |
| OTLP exporter | 1.39 µs | 0.95 µs |

The second row is NVTX's cost before the NVTX library call itself, so the OTLP exporter costs about 0.2 to 0.3 µs more than building an NVTX payload.

Mark latency over 6 s, with 40 event names, 200 series, and the export thread running:

| Threads | Configuration | Median | 99th percentile | 99.9th percentile |
| --- | --- | --- | --- | --- |
| 1 | NVTX payload, discarded | 1.09 µs | 1.21 µs | 2.19 µs |
| 1 | OTLP, 1000 ms interval | 1.40 µs | 2.92 µs | 4.43 µs |
| 2 | NVTX payload, discarded | 1.11 µs | 2.46 µs | 3.56 µs |
| 2 | OTLP, 1000 ms interval | 1.41 µs | 2.44 µs | 4.42 µs |

The maximum was 1 to 25 ms in every row, including the ones without OTLP; it comes from GIL hand-overs and the shared host. Each export took a median of about 2.4 ms with one thread emitting, and up to about 24 ms with two busy threads competing for the GIL.

The cost is proportional to the number of annotations, so a request's cost is roughly its annotation count times 1 to 1.4 µs; the annotations do not grow with the number of blocks. With two threads emitting once per 60 µs of other Python work, neither NVTX nor the OTLP exporter reduced throughput measurably (within ±3%). At once per 10 µs, the NVTX payload alone cost 7% and the OTLP exporter 16 to 19%.

## Checking the overhead in a benchmark

- Run the same load with `KVCR_NVTX_LEVEL=off` and with `low` and `KVCR_TRACER_EXPORTER=otlp`, and compare throughput and latency. At a 1-second interval, Dynamo's own export also runs every second in the worker, so that cost is included in the comparison.
- Cross-check the counts against KVCR's telemetry. On a target, `kvcr.trace.blocks` for `event=target.write_done.received`, `field=completed` should track the growth of `vllm:kvcr_transfer_blocks_total` for the target's scope over the same window. They count at slightly different points, so expect them to agree closely, not exactly.
- Look at `kvcr.trace.span.duration` for `nixl.write.submit` and the other short scopes: the microsecond buckets show the scope durations with the tracer's own cost included.
