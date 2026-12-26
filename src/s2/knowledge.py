"""Read-only Genshin material & monster knowledge base with BetterGI JSON import & route matching."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.bridge.bgi_assets import BgiRouteSummary, scan_bgi_routes_dir


@dataclass(frozen=True)
class MaterialEntry:
    name: str
    kind: str  # specialty | monster | domain
    anchors: tuple[str, ...]
    tips: str = ""
    bgi_path: str = ""
    terrain_tags: tuple[str, ...] = ()
    target_count: int = 0


_BUILTIN_ENTRIES: tuple[MaterialEntry, ...] = (
    MaterialEntry(
        name="清心",
        kind="specialty",
        anchors=("庆云顶锚点", "绝云间锚点", "奥藏山锚点"),
        tips="多生长在璃月高山岩顶；靠近悬崖注意防跌落。",
    ),
    MaterialEntry(
        name="风车菊",
        kind="specialty",
        anchors=("风起地七天神像", "星落湖七天神像", "风龙废墟锚点"),
        tips="多位于蒙德草地平地，适合快速采集。",
    ),
    MaterialEntry(
        name="深渊法师",
        kind="monster",
        anchors=("冒险之证讨伐追踪",),
        tips="使用 F1 打开冒险之证切换讨伐页追踪；掉落地脉的旧枝/枯叶/新芽。",
    ),
    MaterialEntry(
        name="丘丘人",
        kind="monster",
        anchors=("冒险之证讨伐追踪",),
        tips="优先选平地营地，掉落破损/污秽/不祥的面具。",
    ),
)


class MaterialKnowledgeBase:
    """Provides concise read-only anchor hints, terrain tags, and BetterGI route matching to S2."""

    def __init__(self, extra_json_dir: Path | None = None) -> None:
        self._entries: dict[str, MaterialEntry] = {e.name: e for e in _BUILTIN_ENTRIES}
        self._bgi_routes: dict[str, list[str]] = {}
        self._bgi_route_summaries: dict[str, list[BgiRouteSummary]] = {}
        if extra_json_dir is not None and extra_json_dir.exists():
            self.load_json_dir(extra_json_dir)

    def load_json_dir(self, directory: Path) -> int:
        """Recursively import BetterGI pathing JSON or legacy route metadata files."""
        summaries = scan_bgi_routes_dir(directory)
        for summ in summaries:
            name = summ.material or summ.name
            if not name:
                continue
            self._bgi_routes.setdefault(name, []).append(summ.rel_path)
            self._bgi_route_summaries.setdefault(name, []).append(summ)

            existing = self._entries.get(name)
            if existing is None:
                anchors = (summ.recommended_anchor,) if summ.recommended_anchor else ()
                self._entries[name] = MaterialEntry(
                    name=name,
                    kind="specialty",
                    anchors=anchors,
                    tips=summ.description[:80] if summ.description else "",
                    bgi_path=summ.rel_path,
                    terrain_tags=summ.terrain_tags,
                    target_count=summ.target_count,
                )
            else:
                merged_anchors = list(existing.anchors)
                if summ.recommended_anchor and summ.recommended_anchor not in merged_anchors:
                    merged_anchors.append(summ.recommended_anchor)
                merged_tags = list(existing.terrain_tags)
                for tag in summ.terrain_tags:
                    if tag not in merged_tags:
                        merged_tags.append(tag)
                self._entries[name] = MaterialEntry(
                    name=existing.name,
                    kind=existing.kind,
                    anchors=tuple(merged_anchors),
                    tips=existing.tips,
                    bgi_path=existing.bgi_path or summ.rel_path,
                    terrain_tags=tuple(merged_tags),
                    target_count=max(existing.target_count, summ.target_count),
                )
        return len(summaries)

    def query(self, text: str) -> MaterialEntry | None:
        q = text.strip()
        if not q:
            return None
        if q in self._entries:
            return self._entries[q]
        for name, entry in self._entries.items():
            if name in q or q in name:
                return entry
        return None

    def find_best_bgi_route(self, goal_text: str) -> BgiRouteSummary | None:
        """Return the highest-yield matching BetterGI route summary for a goal, if any."""
        q = goal_text.strip()
        if not q:
            return None
        candidates: list[BgiRouteSummary] = []
        for name, routes in self._bgi_route_summaries.items():
            if name in q or q in name:
                candidates.extend(routes)
        if not candidates:
            for routes in self._bgi_route_summaries.values():
                for r in routes:
                    if r.name and (r.name in q or q in r.name):
                        candidates.append(r)
        if not candidates:
            return None
        return max(candidates, key=lambda r: (r.target_count, r.waypoint_count))

    def format_hint(self, goal_text: str, include_bgi_routes: bool = True) -> str:
        entry = self.query(goal_text)
        if entry is None:
            return ""
        anchors = ", ".join(entry.anchors) if entry.anchors else "无"
        tags_str = f" terrain=[{','.join(entry.terrain_tags)}]" if entry.terrain_tags else ""
        extra = ""
        if include_bgi_routes and entry.name in self._bgi_routes:
            extra = f" | BGI路线: {','.join(self._bgi_routes[entry.name])}"
        return f"Prior({entry.name}/{entry.kind}): anchors=[{anchors}]{tags_str} {entry.tips}{extra}".strip()
