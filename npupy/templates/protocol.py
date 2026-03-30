"""Template protocol and Config dataclass."""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from typing import Protocol, runtime_checkable, Any, Callable

from npupy.regions import Region


@dataclass(frozen=True)
class Config:
    tile_m: int
    tile_k: int
    tile_n: int

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    def __str__(self) -> str:
        return f"tile={self.tile_m}x{self.tile_k}x{self.tile_n}"


@runtime_checkable
class Template(Protocol):
    name: str

    def match(self, region: Region) -> bool: ...

    def config_space(self, region: Region) -> list[Config]: ...

    def lower(self, region: Region, config: Config) -> Callable: ...
