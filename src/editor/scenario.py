"""Saved sets of obstacles (FR-E7)."""
from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from src.core.obstacle import Obstacle
from src.editor.obstacle_factory import create_obstacle

FIELDS = {"type", "x", "y", "w", "h"}


@dataclass(frozen=True)
class Scenario:
    name: str
    obstacles: tuple[Obstacle, ...]


def load_scenario(path: str | Path) -> Scenario:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("obstacles"), list):
        raise ValueError(f"{path}: expected an object with a list called 'obstacles'")
    obstacles = []
    for index, item in enumerate(raw["obstacles"]):
        if not isinstance(item, dict) or set(item) != FIELDS:
            raise ValueError(f"{path}: obstacle {index} needs exactly {sorted(FIELDS)}")
        try:
            obstacles.append(create_obstacle(item["type"], *(item[k] for k in "xywh")))
        except (TypeError, ValueError) as problem:
            raise ValueError(f"{path}: obstacle {index}: {problem}") from problem
    return Scenario(str(raw.get("name", Path(path).stem)), tuple(obstacles))


def save_scenario(path: str | Path, name: str, obstacles: Iterable[Obstacle]) -> None:
    rows = [{"type": o.kind, "x": round(o.x, 2), "y": round(o.y, 2),
             "w": round(o.w, 2), "h": round(o.h, 2)} for o in obstacles]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"name": name, "obstacles": rows}, indent=2) + "\n",
                          encoding="utf-8")
