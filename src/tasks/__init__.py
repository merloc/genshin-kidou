"""Task runners for genshin-kidou (Milestone 2: domain farm, Milestone 3: world hunt & routes)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.tasks.domain_detectors import frames_are_similar, has_enemy_hp_hint, is_loading_screen
from src.tasks.domain_farm import DomainFarmReport, DomainFarmTask

if TYPE_CHECKING:
    from src.tasks.material_route import MaterialRouteReport, MaterialRouteTask
    from src.tasks.world_hunt import WorldHuntReport, WorldHuntTask

__all__ = [
    "DomainFarmReport",
    "DomainFarmTask",
    "MaterialRouteReport",
    "MaterialRouteTask",
    "WorldHuntReport",
    "WorldHuntTask",
    "frames_are_similar",
    "has_enemy_hp_hint",
    "is_loading_screen",
]


def __getattr__(name: str) -> Any:
    if name in ("MaterialRouteReport", "MaterialRouteTask"):
        from src.tasks import material_route

        return getattr(material_route, name)
    if name in ("WorldHuntReport", "WorldHuntTask"):
        from src.tasks import world_hunt

        return getattr(world_hunt, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
