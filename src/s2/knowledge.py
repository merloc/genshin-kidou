"""Read-only Genshin material & monster knowledge base with optional BetterGI JSON import."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class MaterialEntry:
    name: str
    kind: str  # specialty | monster | domain
    anchors: tuple[str, ...]
    tips: str = ""
    bgi_path: str = ""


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
    """Provides concise read-only anchor hints and optional BetterGI route mappings to S2."""

    def __init__(self, extra_json_dir: Path | None = None) -> None:
        self._entries: dict[str, MaterialEntry] = {e.name: e for e in _BUILTIN_ENTRIES}
        self._bgi_routes: dict[str, list[str]] = {}
        if extra_json_dir is not None and extra_json_dir.exists():
            self.load_json_dir(extra_json_dir)

    def load_json_dir(self, directory: Path) -> int:
        """Import route metadata / BetterGI-exported JSON files from a directory."""
        loaded = 0
        for p in sorted(directory.glob("*.json")):
            try:
                data: Any = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            info = data.get("info") if isinstance(data.get("info"), dict) else data
            name = str(info.get("material") or info.get("name") or p.stem).strip()
            anchor = str(info.get("teleport_hint") or "").strip()
            if name:
                self._bgi_routes.setdefault(name, []).append(str(p.name))
                if name not in self._entries:
                    self._entries[name] = MaterialEntry(
                        name=name,
                        kind="specialty",
                        anchors=(anchor,) if anchor else (),
                        bgi_path=str(p.name),
                    )
                loaded += 1
        return loaded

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

    def format_hint(self, goal_text: str) -> str:
        entry = self.query(goal_text)
        if entry is None:
            return ""
        anchors = ", ".join(entry.anchors) if entry.anchors else "无"
        extra = f" | BGI路线: {','.join(self._bgi_routes[entry.name])}" if entry.name in self._bgi_routes else ""
        return f"Prior({entry.name}/{entry.kind}): anchors=[{anchors}] {entry.tips}{extra}".strip()
