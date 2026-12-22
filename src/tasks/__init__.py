"""Task runners for genshin-kidou (Milestone 2: domain farming)."""

from src.tasks.domain_detectors import frames_are_similar, has_enemy_hp_hint, is_loading_screen
from src.tasks.domain_farm import DomainFarmReport, DomainFarmTask

__all__ = [
    "DomainFarmReport",
    "DomainFarmTask",
    "frames_are_similar",
    "has_enemy_hp_hint",
    "is_loading_screen",
]
