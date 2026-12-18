"""Streaming evidence primitives for large continuous-session audits.

The module deliberately separates three concerns that used to be coupled in
memory-resident cold-test harnesses:

* per-input records are appended to JSONL shards as they are produced;
* checkpoints contain only the current increment, a cursor, compact state
  summaries, memory watermarks and a hash chain;
* final reports consume shard/checkpoint manifests as streams instead of
  rehydrating every record into one object graph.

The primitives are evidence infrastructure only.  They do not intercept or
change the semantics of the rule-intelligence system under test.
"""
from __future__ import annotations

import ctypes
from dataclasses import asdict, is_dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
try:
    import resource
except ImportError:  # Windows has no resource module; RSS uses the Win32 API below.
    resource = None
import sys
import tracemalloc
from typing import Any, Iterable, Iterator


def json_safe(value: Any) -> Any:
    if is_dataclass(value):
        return json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, set):
        return sorted(json_safe(item) for item in value)
    if hasattr(value, "value") and type(value).__module__ == "enum":
        return value.value
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def canonical_dumps(value: Any) -> str:
    return json.dumps(json_safe(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def canonical_bytes(value: Any) -> bytes:
    return canonical_dumps(value).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            size += len(chunk)
            digest.update(chunk)
    return {"path": str(path), "bytes": size, "sha256": digest.hexdigest()}


def write_json_direct(path: Path, value: Any, *, indent: int | None = None) -> dict[str, Any]:
    """Streaming JSON write for documents already constructed as JSON data.

    Unlike ``write_json`` this does not first deep-copy/sanitize the complete
    object graph.  It is intended for finalization exports whose rows are
    already primitive JSON values; unknown leaf objects still degrade to repr.
    """

    def default(value: Any) -> Any:
        if is_dataclass(value):
            return asdict(value)
        if isinstance(value, set):
            return sorted(value, key=repr)
        if hasattr(value, "value") and type(value).__module__ == "enum":
            return value.value
        return repr(value)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=indent, separators=(",", ":") if indent is None else None, default=default)
    return sha256_file(path)


def write_json(path: Path, value: Any, *, indent: int | None = None) -> dict[str, Any]:
    """Write JSON incrementally instead of materializing a second document string.

    ``json.dump`` emits encoded chunks directly to the file object.  This keeps
    the evidence bytes unchanged while removing the final-report peak caused by
    holding a complete serialized copy beside the source object graph.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    safe_value = json_safe(value)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(safe_value, handle, ensure_ascii=False, sort_keys=True, indent=indent, separators=(",", ":") if indent is None else None)
    return sha256_file(path)


def hash_json_items(items: Iterable[Any]) -> dict[str, Any]:
    """Hash an iterable one element at a time without materializing a joined document."""

    digest = hashlib.sha256()
    count = 0
    for item in items:
        data = canonical_bytes(item)
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
        count += 1
    return {"count": count, "sha256": digest.hexdigest()}


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                row = json.loads(line)
                row.setdefault("_line_number", line_number)
                yield row


def memory_snapshot(*, include_object_count: bool = True) -> dict[str, Any]:
    """Return a cross-platform memory watermark.

    Windows uses GetProcessMemoryInfo, which exposes both working-set RSS and
    peak working set.  POSIX uses resource.getrusage; Linux reports ru_maxrss
    in KiB.  The tracemalloc fields are zero when tracing is not active.
    """

    rss = 0
    peak = 0
    provider = "unavailable"
    if sys.platform.startswith("win"):
        class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        try:
            counters = PROCESS_MEMORY_COUNTERS_EX()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
            ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p  # type: ignore[attr-defined]
            process = ctypes.windll.kernel32.GetCurrentProcess()  # type: ignore[attr-defined]
            ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX), ctypes.c_ulong]  # type: ignore[attr-defined]
            ctypes.windll.psapi.GetProcessMemoryInfo.restype = ctypes.c_int  # type: ignore[attr-defined]
            if ctypes.windll.psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb):  # type: ignore[attr-defined]
                rss = int(counters.WorkingSetSize)
                peak = int(counters.PeakWorkingSetSize)
                provider = "windows:psapi.GetProcessMemoryInfo"
        except Exception:
            provider = "windows:unavailable"
    else:
        try:
            usage = resource.getrusage(resource.RUSAGE_SELF)
            peak = int(usage.ru_maxrss) * 1024
            rss = peak
            provider = "posix:resource.ru_maxrss_as_lower_bound"
        except Exception:
            provider = "posix:unavailable"

    traced_current = 0
    traced_peak = 0
    if tracemalloc.is_tracing():
        traced_current, traced_peak = tracemalloc.get_traced_memory()
    row = {
        "rss_bytes": rss,
        "peak_rss_bytes": peak,
        "provider": provider,
        "python_object_count": len(gc.get_objects()) if include_object_count else None,
        "tracemalloc_current_bytes": int(traced_current),
        "tracemalloc_peak_bytes": int(traced_peak),
        "tracemalloc_enabled": bool(tracemalloc.is_tracing()),
    }
    return row


class EvidenceStageError(RuntimeError):
    """Evidence failure annotated as serialization or write_file.

    The original exception is preserved as ``__cause__`` and in the
    ``original_type``/``original_repr`` fields, so a crash report can distinguish
    evidence serialization from durable-file writing without hiding MemoryError.
    """

    def __init__(self, stage: str, original: BaseException) -> None:
        self.stage = stage
        self.original_type = type(original).__name__
        self.original_repr = repr(original)
        super().__init__(f"{stage}: {self.original_type}: {self.original_repr}")


class MemoryBudgetExceeded(RuntimeError):
    """Controlled evidence-collection stop at an item/checkpoint boundary."""


class MemoryBudget:
    """Explicit collection-process memory budget and degradation policy.

    The policy is deliberately evidence-only: warning pressure causes an early
    shard flush, checkpoint and garbage-collection release point; critical
    pressure stops collection at the same boundary and marks unprocessed rows
    as engineering_missing.  It never changes system answers or silently drops
    rows that were already written.
    """

    def __init__(self, warning_bytes: int = 1_250_000_000, critical_bytes: int = 2_000_000_000) -> None:
        if warning_bytes <= 0 or critical_bytes <= warning_bytes:
            raise ValueError("memory budget requires 0 < warning_bytes < critical_bytes")
        self.warning_bytes = int(warning_bytes)
        self.critical_bytes = int(critical_bytes)

    def level(self, snapshot: dict[str, Any]) -> str:
        rss = int(snapshot.get("rss_bytes") or 0)
        if rss >= self.critical_bytes:
            return "critical"
        if rss >= self.warning_bytes:
            return "warning"
        return "normal"

    def as_dict(self) -> dict[str, Any]:
        return {
            "warning_bytes": self.warning_bytes,
            "critical_bytes": self.critical_bytes,
            "degradation_policy": "at an item boundary flush and rotate the shard, write an emergency incremental checkpoint, run gc.collect; if critical pressure remains, stop collection and mark unprocessed rows engineering_missing",
            "semantic_behavior_mutation": False,
        }


class JsonlShardWriter:
    """Append canonical JSON objects to size-bounded JSONL shards."""

    def __init__(
        self,
        directory: Path,
        prefix: str,
        *,
        max_records_per_shard: int = 50,
        fsync_on_finalize: bool = True,
    ) -> None:
        if max_records_per_shard <= 0:
            raise ValueError("max_records_per_shard must be positive")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.max_records_per_shard = int(max_records_per_shard)
        self.fsync_on_finalize = fsync_on_finalize
        self.manifest_path = self.directory / (prefix + "_shard_manifest.jsonl")
        self._manifest_handle = open(self.manifest_path, "wb", buffering=0)
        self._manifest_chain = "genesis"
        self._shard_sequence = 0
        self._handle = None
        self._current_path: Path | None = None
        self._current_digest = hashlib.sha256()
        self._current_count = 0
        self._current_bytes = 0
        self._first_line: int | None = None
        self.total_records = 0
        self.total_bytes = 0
        self._open_shard()

    def _open_shard(self) -> None:
        self._shard_sequence += 1
        self._current_path = self.directory / f"{self.prefix}_{self._shard_sequence:06d}.jsonl"
        self._handle = open(self._current_path, "wb", buffering=0)
        self._current_digest = hashlib.sha256()
        self._current_count = 0
        self._current_bytes = 0
        self._first_line = None

    def append(self, row: Any) -> dict[str, Any]:
        if self._handle is None or self._current_path is None:
            self._open_shard()
        assert self._handle is not None and self._current_path is not None
        try:
            object_bytes = canonical_bytes(row)
        except BaseException as exc:
            raise EvidenceStageError("serialization", exc) from exc
        data = object_bytes + b"\n"
        offset = self._current_bytes
        try:
            view = memoryview(data)
            written = 0
            while written < len(data):
                result = self._handle.write(view[written:])
                if result is None:
                    result = len(data) - written
                if result <= 0:
                    raise OSError("zero-length shard write")
                written += int(result)
            self._handle.flush()
        except BaseException as exc:
            raise EvidenceStageError("write_file", exc) from exc
        self._current_digest.update(data)
        self._current_count += 1
        self._current_bytes += len(data)
        self.total_records += 1
        self.total_bytes += len(data)
        if self._first_line is None:
            self._first_line = self.total_records
        ref = {
            "shard_path": str(self._current_path),
            "shard_sequence": self._shard_sequence,
            "line_in_shard": self._current_count,
            "global_record_sequence": self.total_records,
            "byte_offset": offset,
            "byte_length": len(data),
            "record_sha256": sha256_bytes(object_bytes),
        }
        if self._current_count >= self.max_records_per_shard:
            self.finalize_current_shard()
        return ref

    def finalize_current_shard(self) -> dict[str, Any] | None:
        if self._handle is None or self._current_path is None:
            return None
        if self.fsync_on_finalize:
            try:
                os.fsync(self._handle.fileno())
            except OSError:
                pass
        self._handle.close()
        self._handle = None
        row = {
            "format": "jsonl_shard_manifest_row.v1",
            "prefix": self.prefix,
            "shard_sequence": self._shard_sequence,
            "path": str(self._current_path),
            "record_count": self._current_count,
            "first_global_record_sequence": self._first_line,
            "last_global_record_sequence": (self._first_line or 0) + self._current_count - 1 if self._current_count else None,
            "bytes": self._current_bytes,
            "sha256": self._current_digest.hexdigest(),
            "previous_shard_chain_hash": self._manifest_chain,
        }
        chain_input = canonical_bytes({key: value for key, value in row.items() if key != "shard_chain_hash"})
        row["shard_chain_hash"] = sha256_bytes(self._manifest_chain.encode("utf-8") + chain_input)
        self._manifest_chain = row["shard_chain_hash"]
        encoded = canonical_bytes(row) + b"\n"
        self._manifest_handle.write(encoded)
        self._manifest_handle.flush()
        if self.fsync_on_finalize:
            try:
                os.fsync(self._manifest_handle.fileno())
            except OSError:
                pass
        return row

    def rotate(self) -> dict[str, Any] | None:
        row = self.finalize_current_shard()
        self._open_shard()
        return row

    def current_file_state(self) -> dict[str, Any]:
        path = self._current_path
        return {
            "path": str(path) if path else None,
            "exists": bool(path and path.exists()),
            "bytes_on_disk": path.stat().st_size if path and path.exists() else 0,
            "open": self._handle is not None,
            "records_written_to_open_shard": self._current_count,
            "sha256_of_completed_bytes_in_open_shard": self._current_digest.hexdigest(),
        }

    def close(self) -> None:
        self.finalize_current_shard()
        self._manifest_handle.close()


def verify_shard_manifest(manifest_path: Path) -> dict[str, Any]:
    rows = []
    errors = []
    previous = "genesis"
    total_records = 0
    total_bytes = 0
    for row in iter_jsonl(manifest_path):
        path = Path(row["path"])
        actual = sha256_file(path) if path.exists() else {"sha256": None, "bytes": 0}
        chain_input = canonical_bytes({key: value for key, value in row.items() if key not in {"shard_chain_hash", "_line_number"}})
        expected_chain = sha256_bytes(previous.encode("utf-8") + chain_input)
        ok = actual["sha256"] == row["sha256"] and actual["bytes"] == row["bytes"] and expected_chain == row["shard_chain_hash"] and row["previous_shard_chain_hash"] == previous
        rows.append({"path": row["path"], "valid": ok, "record_count": row["record_count"], "bytes": row["bytes"]})
        if not ok:
            errors.append({"path": row["path"], "expected_sha256": row["sha256"], "actual_sha256": actual["sha256"], "chain_valid": expected_chain == row["shard_chain_hash"]})
        previous = row["shard_chain_hash"]
        total_records += int(row["record_count"])
        total_bytes += int(row["bytes"])
    return {
        "manifest_path": str(manifest_path),
        "shard_count": len(rows),
        "total_records": total_records,
        "total_bytes": total_bytes,
        "rows": rows,
        "errors": errors,
        "valid": not errors,
    }


def record_list_root(record_refs: Iterable[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    count = 0
    for ref in record_refs:
        data = bytes.fromhex(ref["record_sha256"])
        digest.update(len(data).to_bytes(4, "big"))
        digest.update(data)
        count += 1
    digest.update(count.to_bytes(8, "big"))
    return digest.hexdigest()


class IncrementalCheckpointWriter:
    """Write checkpoint files whose size is proportional to one increment."""

    def __init__(self, directory: Path, phase: str, *, interval: int = 50, evidence_tag: str = "r25", embed_increment_records: bool = True) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.phase = phase
        self.interval = int(interval)
        self.evidence_tag = evidence_tag
        self.embed_increment_records = bool(embed_increment_records)
        self.manifest_path = self.directory / f"{evidence_tag}_ckpt_{phase}_manifest.jsonl"
        self._manifest_handle = open(self.manifest_path, "wb", buffering=0)
        self.previous_file_sha256: str | None = None
        self.previous_chain_hash = "genesis"
        self.checkpoint_count = 0

    def write(
        self,
        *,
        processed_count: int,
        increment_records: list[dict[str, Any]],
        increment_refs: list[dict[str, Any]],
        cursor: dict[str, Any],
        state_summary: dict[str, Any],
        memory: dict[str, Any],
        budget: MemoryBudget,
        emergency_reason: str | None = None,
    ) -> dict[str, Any]:
        root = record_list_root(increment_refs)
        checkpoint_name = f"{self.phase}_{processed_count:04d}"
        path = self.directory / f"{self.evidence_tag}_ckpt_{checkpoint_name}.json"
        hash_chain = {
            "previous_checkpoint_file_sha256": self.previous_file_sha256,
            "previous_checkpoint_chain_hash": self.previous_chain_hash,
            "increment_records_root": root,
        }
        embedded_records = increment_records if self.embed_increment_records else []
        payload = {
            "format": "r25.incremental_checkpoint.v1" if self.embed_increment_records else "r30.incremental_checkpoint.refonly.v1",
            "checkpoint": checkpoint_name,
            "phase": self.phase,
            "processed_count": processed_count,
            "checkpoint_interval": self.interval,
            "emergency_reason": emergency_reason,
            "increment": {
                "count": len(increment_records),
                "record_sha256_root": root,
                "shard_refs": increment_refs,
                "records": embedded_records,
                "records_embedded": self.embed_increment_records,
                "records_omitted_count": 0 if self.embed_increment_records else len(increment_records),
                "omission_reason": "" if self.embed_increment_records else "r30 ref-only checkpoint cost-control mode; canonical records remain in hash-chained JSONL shards addressed by shard_refs and record_sha256_root",
                "note": "only this batch increment is embedded; earlier records are addressed through JSONL shard refs and previous checkpoint hashes" if self.embed_increment_records else "no row payloads are duplicated in this checkpoint; every row remains recoverable through hash-chained JSONL shard refs",
            },
            "cursor": cursor,
            "state_summary": state_summary,
            "memory": memory,
            "memory_budget": budget.as_dict(),
            "hash_chain": hash_chain,
        }
        payload_core = dict(payload)
        payload_core["hash_chain"] = dict(hash_chain)
        try:
            payload_sha = sha256_bytes(canonical_bytes(payload_core))
            chain_hash = sha256_bytes(self.previous_chain_hash.encode("utf-8") + payload_sha.encode("utf-8"))
            payload["hash_chain"]["checkpoint_payload_sha256"] = payload_sha
            payload["hash_chain"]["chain_hash"] = chain_hash
            encoded = canonical_bytes(payload)
        except BaseException as exc:
            raise EvidenceStageError("serialization", exc) from exc
        try:
            with open(path, "wb", buffering=0) as handle:
                view = memoryview(encoded)
                written = 0
                while written < len(encoded):
                    result = handle.write(view[written:])
                    if result is None:
                        result = len(encoded) - written
                    if result <= 0:
                        raise OSError("zero-length checkpoint write")
                    written += int(result)
                handle.flush()
                os.fsync(handle.fileno())
        except BaseException as exc:
            raise EvidenceStageError("write_file", exc) from exc
        file_digest = sha256_file(path)
        self.previous_file_sha256 = file_digest["sha256"]
        self.previous_chain_hash = chain_hash
        self.checkpoint_count += 1
        row = {
            "format": "r25_checkpoint_manifest_row.v1",
            "checkpoint": checkpoint_name,
            "phase": self.phase,
            "processed_count": processed_count,
            "path": str(path),
            "bytes": file_digest["bytes"],
            "sha256": file_digest["sha256"],
            "chain_hash": chain_hash,
            "increment_count": len(increment_records),
            "emergency_reason": emergency_reason,
            "rss_bytes": memory.get("before_release", memory).get("rss_bytes") if isinstance(memory, dict) else None,
            "peak_rss_bytes": memory.get("before_release", memory).get("peak_rss_bytes") if isinstance(memory, dict) else None,
        }
        encoded_row = canonical_bytes(row) + b"\n"
        self._manifest_handle.write(encoded_row)
        self._manifest_handle.flush()
        os.fsync(self._manifest_handle.fileno())
        return row

    def close(self) -> None:
        self._manifest_handle.close()


def verify_checkpoint_payload(payload: dict[str, Any], previous_chain_hash: str) -> bool:
    chain = payload.get("hash_chain") or {}
    payload_core = dict(payload)
    payload_core["hash_chain"] = {
        "previous_checkpoint_file_sha256": chain.get("previous_checkpoint_file_sha256"),
        "previous_checkpoint_chain_hash": chain.get("previous_checkpoint_chain_hash"),
        "increment_records_root": chain.get("increment_records_root"),
    }
    payload_sha = sha256_bytes(canonical_bytes(payload_core))
    expected_chain = sha256_bytes(previous_chain_hash.encode("utf-8") + payload_sha.encode("utf-8"))
    return payload_sha == chain.get("checkpoint_payload_sha256") and expected_chain == chain.get("chain_hash")


def verify_checkpoint_manifest(manifest_path: Path) -> dict[str, Any]:
    rows = []
    errors = []
    previous_chain = "genesis"
    total_bytes = 0
    max_bytes = 0
    for row in iter_jsonl(manifest_path):
        path = Path(row["path"])
        valid_file = path.exists()
        file_info = sha256_file(path) if valid_file else {"sha256": None, "bytes": 0}
        chain_valid = False
        increment_count = None
        if valid_file:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                chain_valid = (payload.get("hash_chain") or {}).get("previous_checkpoint_chain_hash") == previous_chain and verify_checkpoint_payload(payload, previous_chain)
                increment_count = payload.get("increment", {}).get("count")
                previous_chain = (payload.get("hash_chain") or {}).get("chain_hash", previous_chain)
            except Exception as exc:
                errors.append({"path": row["path"], "parse_error": repr(exc)})
                valid_file = False
        file_valid = file_info["sha256"] == row["sha256"] and file_info["bytes"] == row["bytes"] and chain_valid and increment_count == row["increment_count"]
        rows.append({"checkpoint": row["checkpoint"], "valid": bool(file_valid), "bytes": row["bytes"], "processed_count": row["processed_count"]})
        if not file_valid:
            errors.append({"checkpoint": row["checkpoint"], "file_hash_matches": file_info["sha256"] == row["sha256"], "chain_valid": chain_valid, "increment_count": increment_count})
        total_bytes += int(row["bytes"])
        max_bytes = max(max_bytes, int(row["bytes"]))
    return {
        "manifest_path": str(manifest_path),
        "checkpoint_count": len(rows),
        "total_bytes": total_bytes,
        "max_checkpoint_bytes": max_bytes,
        "rows": rows,
        "errors": errors,
        "valid": not errors,
    }


def compact_session_summary(system: Any, *, tail_count: int = 3) -> dict[str, Any]:
    """Compact, hash-oriented session state summary with no full history embedding."""

    state = system.session
    entries_items = list(state.entries.items())
    facts = list(state.quantity_facts)
    conflicts = list(state.quantity_conflicts)
    fact_tail = facts[-tail_count:] if tail_count else []
    return {
        "session_id": state.session_id,
        "turn": state.turn,
        "entry_count": len(state.entries),
        "entries_hash": hash_json_items(entries_items),
        "pending": None if state.pending is None else {
            "domain": state.pending.domain,
            "missing_slots": list(state.pending.missing_slots),
            "active": state.pending.active,
            "binding_count": len(state.pending.bindings),
        },
        "pending_confirmation": None if state.pending_confirmation is None else {
            "kind": state.pending_confirmation.kind,
            "name": state.pending_confirmation.name,
        },
        "recent_entities_count": len(state.recent_entities),
        "recent_entities_tail": list(state.recent_entities[-tail_count:]) if tail_count else [],
        "closed_topics_count": len(state.closed_topics),
        "closed_topics_hash": hash_json_items(sorted(state.closed_topics)),
        "quantity_fact_count": len(facts),
        "quantity_facts_hash": hash_json_items(facts),
        "quantity_facts_tail": json_safe(fact_tail),
        "quantity_conflict_count": len(conflicts),
        "quantity_conflicts_hash": hash_json_items(conflicts),
        "quantity_memory_index_audit": system.conversation.quantity_memory.index_audit(state),
    }


def compact_shadow_summary(system: Any, *, tail_count: int = 3) -> dict[str, Any]:
    events = list(system.control_plane.shadow.events)
    tail = events[-tail_count:] if tail_count else []
    insertion_counts: dict[str, int] = {}
    channel_counts: dict[str, int] = {}
    for event in events:
        insertion_counts[event.insertion_point] = insertion_counts.get(event.insertion_point, 0) + 1
        channel_counts[event.channel] = channel_counts.get(event.channel, 0) + 1
    return {
        "event_count": len(events),
        "events_hash": hash_json_items(events),
        "insertion_point_counts": insertion_counts,
        "channel_counts": channel_counts,
        "tail_event_hashes": [sha256_bytes(canonical_bytes(event)) for event in tail],
        "full_events_embedded": False,
    }


def compact_runtime_summary(system: Any, gate: Any | None = None) -> dict[str, Any]:
    registry = getattr(system.control_plane, "generated_rule_registry", {})
    row = {
        "generated_rule_count": len(registry),
        "generated_rule_ids": sorted(registry),
        "generated_recognizer_count": len(system.control_plane.syntax.generated_recognizers),
    }
    if gate is not None:
        row.update({
            "approved_proposal_count": len(gate.approved_proposals),
            "rejected_proposal_count": len(gate.rejected_proposals),
            "pending_proposal_count": len(gate.pending),
            "approval_record_count": len(gate.approvals),
        })
    return row


def combined_state_summary(system: Any, gate: Any | None = None) -> dict[str, Any]:
    return {
        "session": compact_session_summary(system),
        "shadow": compact_shadow_summary(system),
        "runtime": compact_runtime_summary(system, gate),
        "full_session_embedded": False,
        "full_shadow_embedded": False,
    }


class PhaseEvidenceRecorder:
    """Coordinate per-record shards and incremental checkpoints for one phase."""

    def __init__(
        self,
        directory: Path,
        phase: str,
        *,
        checkpoint_interval: int = 50,
        memory_budget: MemoryBudget | None = None,
        evidence_tag: str = "r25",
        embed_checkpoint_records: bool = True,
    ) -> None:
        self.directory = Path(directory)
        self.phase = phase
        self.memory_budget = memory_budget or MemoryBudget()
        self.evidence_tag = evidence_tag
        self.embed_checkpoint_records = bool(embed_checkpoint_records)
        self.shards = JsonlShardWriter(self.directory, evidence_tag + "_" + phase + "_records", max_records_per_shard=checkpoint_interval)
        self.checkpoints = IncrementalCheckpointWriter(self.directory, phase, interval=checkpoint_interval, evidence_tag=evidence_tag, embed_increment_records=embed_checkpoint_records)
        self.increment_records: list[dict[str, Any]] = []
        self.increment_refs: list[dict[str, Any]] = []
        self.processed_count = 0
        self.status_counts: dict[str, int] = {}
        self.operation_counts: dict[str, int] = {}
        self.rule_answer_counts: dict[str, int] = {}
        self.premise_flagged_count = 0
        self.premise_suppression_count = 0
        self.premise_corrected_answer_count = 0
        self.premise_flagged_numeric_answer_count = 0
        self.epistemic_outcome_counts: dict[str, int] = {}
        self.reference_row_count = 0
        self.fabrication_count = 0
        self.noise_numeric_answer_count = 0
        self.checkpoint_rows: list[dict[str, Any]] = []
        self.memory_events: list[dict[str, Any]] = []

    def append(self, record: dict[str, Any]) -> dict[str, Any]:
        ref = self.shards.append(record)
        self.increment_records.append(record)
        self.increment_refs.append(ref)
        self.processed_count += 1
        response = record.get("response") or {}
        status = response.get("status") or "missing"
        self.status_counts[status] = self.status_counts.get(status, 0) + 1
        hypothesis = response.get("hypothesis") or {}
        if status == "answered" and hypothesis.get("operation"):
            operation = str(hypothesis["operation"])
            self.operation_counts[operation] = self.operation_counts.get(operation, 0) + 1
        if status == "answered" and response.get("rule_id"):
            rule_id = str(response["rule_id"])
            self.rule_answer_counts[rule_id] = self.rule_answer_counts.get(rule_id, 0) + 1
        if response.get("premise_report_types"):
            self.premise_flagged_count += 1
        premise_gate = response.get("premise_gate") or {}
        epistemology = response.get("epistemology") or {}
        outcome = str(epistemology.get("outcome") or "missing_epistemic_contract")
        self.epistemic_outcome_counts[outcome] = self.epistemic_outcome_counts.get(outcome, 0) + 1
        if premise_gate.get("action") == "suppress_answer":
            self.premise_suppression_count += 1
        if premise_gate.get("action") == "corrected_answer":
            self.premise_corrected_answer_count += 1
        if response.get("premise_report_types") and status == "answered" and response.get("answer_value") is not None and premise_gate.get("action") != "corrected_answer":
            self.premise_flagged_numeric_answer_count += 1
        if response.get("reference_resolution_chain"):
            self.reference_row_count += 1
        if response.get("fabricated_value") is True:
            self.fabrication_count += 1
        if response.get("noise_class") and status == "answered" and response.get("answer_value") is not None:
            self.noise_numeric_answer_count += 1
        return ref

    def memory_level(self) -> tuple[str, dict[str, Any]]:
        snapshot = memory_snapshot(include_object_count=False)
        return self.memory_budget.level(snapshot), snapshot

    def write_checkpoint(
        self,
        *,
        cursor: dict[str, Any],
        state_summary: dict[str, Any],
        emergency_reason: str | None = None,
    ) -> dict[str, Any]:
        before = memory_snapshot(include_object_count=True)
        memory = {"before_release": before, "memory_level_before_release": self.memory_budget.level(before)}
        row = self.checkpoints.write(
            processed_count=self.processed_count,
            increment_records=self.increment_records,
            increment_refs=self.increment_refs,
            cursor=cursor,
            state_summary=state_summary,
            memory=memory,
            budget=self.memory_budget,
            emergency_reason=emergency_reason,
        )
        self.increment_records = []
        self.increment_refs = []
        collected = gc.collect()
        after = memory_snapshot(include_object_count=True)
        memory["after_release"] = after
        memory["objects_collected_at_release_point"] = collected
        memory["memory_level_after_release"] = self.memory_budget.level(after)
        # Rewrite only the small manifest row in memory; the checkpoint already
        # contains the required pre-release watermark.  Post-release information
        # is represented in the final memory timeline rather than mutating a
        # hash-finalized checkpoint file.
        row["post_release_rss_bytes"] = after["rss_bytes"]
        row["post_release_python_object_count"] = after["python_object_count"]
        self.memory_events.append({
            "checkpoint": row["checkpoint"],
            "processed_count": row["processed_count"],
            "before_release": before,
            "after_release": after,
            "objects_collected_at_release_point": collected,
            "memory_level_before_release": memory["memory_level_before_release"],
            "memory_level_after_release": memory["memory_level_after_release"],
        })
        self.checkpoint_rows.append(row)
        return row

    def controlled_memory_stop(self, item_count: int, cursor: dict[str, Any]) -> dict[str, Any]:
        missing = max(0, item_count - self.processed_count)
        return {
            "engineering_missing_count": missing,
            "processed_count": self.processed_count,
            "item_count": item_count,
            "cursor": cursor,
            "reason": "memory_budget_critical_controlled_stop",
        }

    def close(self) -> None:
        self.shards.close()
        self.checkpoints.close()

    def summary(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "processed_count": self.processed_count,
            "status_counts": dict(self.status_counts),
            "operation_counts": dict(self.operation_counts),
            "rule_answer_counts": dict(self.rule_answer_counts),
            "premise_flagged_count": self.premise_flagged_count,
            "premise_suppression_count": self.premise_suppression_count,
            "premise_corrected_answer_count": self.premise_corrected_answer_count,
            "premise_flagged_numeric_answer_count": self.premise_flagged_numeric_answer_count,
            "epistemic_outcome_counts": dict(self.epistemic_outcome_counts),
            "reference_row_count": self.reference_row_count,
            "fabrication_count": self.fabrication_count,
            "noise_numeric_answer_count": self.noise_numeric_answer_count,
            "shard_manifest": str(self.shards.manifest_path),
            "checkpoint_manifest": str(self.checkpoints.manifest_path),
            "checkpoint_count": len(self.checkpoint_rows),
            "memory_events": list(self.memory_events),
        }
