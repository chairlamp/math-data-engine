from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional

@dataclass
class DatasetManifest:
    dataset_id: str
    version: str
    n_samples: int
    created_at: str
    dataset_path: str
    source_campaigns: List[str]
    config_hash: Optional[str] = None
    stats_path: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "dataset_id": self.dataset_id,
            "version": self.version,
            "n_samples": self.n_samples,
            "created_at": self.created_at,
            "dataset_path": self.dataset_path,
            "source_campaigns": self.source_campaigns,
            "config_hash": self.config_hash,
            "stats_path": self.stats_path,
        }


def create_manifest(records: List[dict], params: object) -> DatasetManifest:
    dataset_path = getattr(params, "out_path", None)
    source_campaigns = getattr(params, "source_campaigns", None) or []
    config_hash = getattr(params, "config_hash", None)
    version = getattr(params, "version", "v1")
    dataset_id = getattr(params, "dataset_id", "mathde")
    stats_path = getattr(params, "stats_path", None)
    return DatasetManifest(
        dataset_id=dataset_id,
        version=str(version),
        n_samples=len(records),
        created_at=datetime.utcnow().isoformat(),
        dataset_path=str(dataset_path) if dataset_path else "",
        source_campaigns=list(source_campaigns),
        config_hash=config_hash,
        stats_path=str(stats_path) if stats_path else None,
    )


def write_manifest(path: Path, manifest: DatasetManifest) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.to_dict(), indent=2))
