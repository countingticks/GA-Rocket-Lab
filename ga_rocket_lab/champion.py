"""Champion files (SPEC 8.1): a trained genome plus everything needed to run it."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = "ga-rocket-lab/champion@1"


@dataclass
class Champion:
    name: str
    hidden: tuple[int, ...]
    activation: str
    genome: np.ndarray
    trained_on: dict[str, Any] = field(default_factory=dict)
    source: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    path: Path | None = None

    @property
    def val_score(self) -> float | None:
        return self.source.get("val_score")

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": FORMAT,
            "name": self.name,
            "network": {"hidden": list(self.hidden), "activation": self.activation},
            "genome": [float(x) for x in self.genome],
            "trained_on": self.trained_on,
            "source": self.source,
            "created_at": self.created_at,
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        self.path = path
        return path


def load_champion(path: str | Path) -> Champion:
    path = Path(path)
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("format") != FORMAT:
        raise ValueError(f"{path.name}: not a champion file (format={d.get('format')!r})")
    net = d["network"]
    genome = np.asarray(d["genome"], dtype=np.float64)
    from .nn.mlp import MLP  # local import keeps this module light

    mlp = MLP([8, *net["hidden"], 4], net["activation"])
    if mlp.n_genes != len(genome):
        raise ValueError(f"{path.name}: genome has {len(genome)} values but the network needs {mlp.n_genes}")
    return Champion(d.get("name", path.stem), tuple(net["hidden"]), net["activation"], genome,
                    d.get("trained_on", {}), d.get("source", {}), d.get("created_at", ""), path)


def load_champions(folder: str | Path) -> tuple[list[Champion], list[str]]:
    """Load every valid champion file in a folder; returns (champions, warnings)."""
    out: list[Champion] = []
    warnings: list[str] = []
    folder = Path(folder)
    if not folder.exists():
        return out, warnings
    for p in sorted(folder.glob("*.json")):
        try:
            out.append(load_champion(p))
        except Exception as exc:  # invalid files must never crash the app
            warnings.append(f"Skipped {p.name}: {exc}")
    return out, warnings
