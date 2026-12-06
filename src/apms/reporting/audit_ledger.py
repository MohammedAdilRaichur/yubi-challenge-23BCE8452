"""SHA-256 hash-chained immutable audit ledger."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from apms.models.messages import AuditEntry

GENESIS_HASH = "0" * 64


def _compute_entry_hash(
    seq_id: int,
    day_index: int,
    client_id: str | None,
    agent_name: str,
    event_type: str,
    payload: dict[str, Any],
    prev_hash: str,
) -> str:
    canonical = json.dumps(
        {
            "seq_id": seq_id,
            "day_index": day_index,
            "client_id": client_id,
            "agent_name": agent_name,
            "event_type": event_type,
            "payload": payload,
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    digest_input = f"{prev_hash}{canonical}".encode()
    return hashlib.sha256(digest_input).hexdigest()


class AuditLedger:
    """Append-only cryptographic ledger recording every agent action and compliance decision."""

    def __init__(self) -> None:
        self._entries: list[AuditEntry] = []

    @property
    def entries(self) -> list[AuditEntry]:
        """Return read-only view of all audit entries."""
        return list(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def append(
        self,
        day_index: int,
        agent_name: str,
        event_type: str,
        payload: dict[str, Any],
        client_id: str | None = None,
    ) -> AuditEntry:
        """Append a new hash-chained record to the ledger."""
        seq_id = len(self._entries)
        prev_hash = self._entries[-1].entry_hash if self._entries else GENESIS_HASH
        # Normalize payload via JSON round-trip so verification on re-loaded JSONL is exact
        normalized_payload = json.loads(json.dumps(payload, default=str))
        entry_hash = _compute_entry_hash(
            seq_id=seq_id,
            day_index=day_index,
            client_id=client_id,
            agent_name=agent_name,
            event_type=event_type,
            payload=normalized_payload,
            prev_hash=prev_hash,
        )
        entry = AuditEntry(
            seq_id=seq_id,
            day_index=day_index,
            client_id=client_id,
            agent_name=agent_name,
            event_type=event_type,
            payload=normalized_payload,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
        )
        self._entries.append(entry)
        return entry

    def verify_chain(self) -> bool:
        """Verify sequential linkage and SHA-256 hashes across the entire ledger."""
        return self.verify_entries(self._entries)

    @staticmethod
    def verify_entries(entries: list[AuditEntry]) -> bool:
        """Verify hash-chain integrity for a list of AuditEntry objects."""
        expected_prev = GENESIS_HASH
        for idx, entry in enumerate(entries):
            if entry.seq_id != idx:
                return False
            if entry.prev_hash != expected_prev:
                return False
            recomputed = _compute_entry_hash(
                seq_id=entry.seq_id,
                day_index=entry.day_index,
                client_id=entry.client_id,
                agent_name=entry.agent_name,
                event_type=entry.event_type,
                payload=entry.payload,
                prev_hash=entry.prev_hash,
            )
            if entry.entry_hash != recomputed:
                return False
            expected_prev = entry.entry_hash
        return True

    def export_jsonl(self, path: str | Path) -> Path:
        """Write all audit entries as newline-delimited JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            for entry in self._entries:
                fh.write(entry.model_dump_json() + "\n")
        return out_path

    @classmethod
    def verify_jsonl(cls, path: str | Path) -> bool:
        """Load a JSONL audit log from disk and verify its hash chain."""
        entries = [
            AuditEntry.model_validate_json(line)
            for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return cls.verify_entries(entries)
