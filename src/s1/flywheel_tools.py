"""Flywheel Phase 1 offline tools: clip summary, pseudo-labeling, and YOLO dataset export."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import yaml

from src.runtime.types import DetectionBox


def _safe_imread(path: Path) -> np.ndarray | None:
    buf = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size > 0 else None


def summarize_clips(clips_dir: Path) -> dict[str, Any]:
    """Summarize collected flywheel clips by trigger type and total frames."""
    summary: dict[str, Any] = {"total_clips": 0, "total_frames": 0, "by_trigger": {}}
    if not clips_dir.exists():
        return summary
    for sub in sorted(clips_dir.iterdir()):
        if not sub.is_dir():
            continue
        meta_file = sub / "metadata.json"
        if not meta_file.exists():
            continue
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        trig = str(meta.get("trigger", "UNKNOWN"))
        frames = len(list(sub.glob("frame_*.jpg")))
        summary["total_clips"] += 1
        summary["total_frames"] += frames
        summary["by_trigger"][trig] = summary["by_trigger"].get(trig, 0) + 1
    return summary


def pseudo_label_clip(
    clip_dir: Path,
    labeler_fn: Callable[[np.ndarray], list[DetectionBox]],
) -> Path:
    """Run an offline pseudo-labeler (e.g., cloud VLM/UI-TARS) over a clip's frames."""
    annotations: dict[str, list[dict[str, Any]]] = {}
    for img_path in sorted(clip_dir.glob("frame_*.jpg")):
        bgr = _safe_imread(img_path)
        if bgr is None:
            continue
        boxes = labeler_fn(bgr)
        annotations[img_path.name] = [
            {
                "label": b.label,
                "conf": b.conf,
                "x1_norm": b.x1_norm,
                "y1_norm": b.y1_norm,
                "x2_norm": b.x2_norm,
                "y2_norm": b.y2_norm,
            }
            for b in boxes
        ]
    out_path = clip_dir / "annotations.json"
    out_path.write_text(json.dumps(annotations, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def export_yolo_dataset(
    clips_dir: Path,
    out_dir: Path,
    class_names: list[str] | None = None,
) -> Path:
    """Export annotated flywheel clips into standard Ultralytics YOLO format + data.yaml."""
    images_dir = out_dir / "images" / "train"
    labels_dir = out_dir / "labels" / "train"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    discovered: list[str] = list(class_names or [])
    cls_to_id: dict[str, int] = {name: idx for idx, name in enumerate(discovered)}
    exported = 0

    if clips_dir.exists():
        for sub in sorted(clips_dir.iterdir()):
            ann_path = sub / "annotations.json"
            if not sub.is_dir() or not ann_path.exists():
                continue
            try:
                annotations = json.loads(ann_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            for img_name, boxes in annotations.items():
                src_img = sub / img_name
                if not src_img.exists():
                    continue
                stem = f"{sub.name}_{src_img.stem}"
                dst_img = images_dir / f"{stem}{src_img.suffix}"
                shutil.copy2(src_img, dst_img)
                lines: list[str] = []
                for b in boxes:
                    lbl = str(b.get("label", "")).strip()
                    if not lbl:
                        continue
                    if lbl not in cls_to_id:
                        cls_to_id[lbl] = len(discovered)
                        discovered.append(lbl)
                    cid = cls_to_id[lbl]
                    x1, y1 = float(b["x1_norm"]) / 1000.0, float(b["y1_norm"]) / 1000.0
                    x2, y2 = float(b["x2_norm"]) / 1000.0, float(b["y2_norm"]) / 1000.0
                    cx = max(0.0, min(1.0, (x1 + x2) / 2.0))
                    cy = max(0.0, min(1.0, (y1 + y2) / 2.0))
                    bw = max(0.0, min(1.0, x2 - x1))
                    bh = max(0.0, min(1.0, y2 - y1))
                    if bw > 0 and bh > 0:
                        lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                (labels_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
                exported += 1

    yaml_path = out_dir / "data.yaml"
    data_cfg = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/train",
        "names": {idx: name for idx, name in enumerate(discovered)},
        "exported_images": exported,
    }
    yaml_path.write_text(yaml.safe_dump(data_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return yaml_path
