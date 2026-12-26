"""Export quality-filtered S2 decision logs into Qwen3-VL QLoRA multimodal SFT JSONL."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2
import numpy as np

from src.brain.prompts import build_stream_s2_system_prompt  # noqa: E402
from src.s0.event_recorder import downsample_for_s2  # noqa: E402
from src.s2.protocol import VALID_OPS  # noqa: E402

_ENEMY_KEYWORDS = ("enemy", "monster", "abyss", "hilichurl", "slime", "boss", "mage")


def _has_enemy_det(labels: list[str]) -> bool:
    for lbl in labels:
        low = str(lbl).lower()
        if any(k in low for k in _ENEMY_KEYWORDS):
            return True
    return False


def is_high_quality_s2_record(rec: dict[str, Any]) -> bool:
    """Filter hallucinated/low-value teacher or sidecar S2 records."""
    op = str(rec.get("dsl_op") or "").strip().upper()
    dsl_raw = str(rec.get("dsl_raw") or "").strip()
    if not op or not dsl_raw or op not in VALID_OPS:
        return False
    if bool(rec.get("in_loading")) or str(rec.get("screen_state") or "") == "loading":
        return False
    if str(rec.get("post_outcome_2s") or "").strip().lower() == "fail":
        return False

    source = str(rec.get("source") or "").strip()
    is_override = source.upper() == "HUMAN_OVERRIDE"
    if is_override:
        return True

    interact_items = rec.get("interact_items") or []
    det_labels = rec.get("det_labels") or []
    enemy_hp = bool(rec.get("enemy_hp_present"))

    if op == "KEY" and dsl_raw.lower().strip() == "key f" and not interact_items:
        return False
    if (
        op == "COMBAT"
        and not enemy_hp
        and not _has_enemy_det(det_labels)
        and source not in ("bgi_sidecar", "bgi_inferred")
    ):
        return False
    return True


def export_s2_sft_jsonl(
    input_path: Path,
    output_path: Path,
    override_weight: int = 3,
    bgi_enabled: bool = False,
    low_graphics_aug: bool = False,
    target_size: tuple[int, int] = (640, 360),
    high_res_width_threshold: int = 1600,
) -> dict[str, Any]:
    """Filter s2_decisions.jsonl and emit Qwen3-VL multimodal chat SFT JSONL with stats."""
    sys_prompt = build_stream_s2_system_prompt(bgi_enabled=bgi_enabled)
    stats: dict[str, Any] = {
        "total_read": 0,
        "dropped": 0,
        "exported": 0,
        "low_gfx_augmented": 0,
        "by_op": {},
        "by_source": {},
    }
    op_counter: Counter[str] = Counter()
    src_counter: Counter[str] = Counter()
    records_out: list[dict[str, Any]] = []

    if input_path.exists():
        with input_path.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    rec = json.loads(raw)
                except Exception:
                    stats["dropped"] += 1
                    continue
                if not isinstance(rec, dict):
                    stats["dropped"] += 1
                    continue
                stats["total_read"] += 1
                if not is_high_quality_s2_record(rec):
                    stats["dropped"] += 1
                    continue

                source = str(rec.get("source") or "s2_teacher")
                op = str(rec.get("dsl_op") or "").strip().upper()
                weight = max(1, int(override_weight)) if source.upper() == "HUMAN_OVERRIDE" else 1
                user_content: list[dict[str, Any]] = []
                frame_path = str(rec.get("frame_path") or "").strip()
                if frame_path:
                    user_content.append({"type": "image", "image": frame_path})
                user_content.append({"type": "text", "text": str(rec.get("state_summary") or "")})

                sample = {
                    "source": source,
                    "op": op,
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_content},
                        {"role": "assistant", "content": str(rec.get("dsl_raw") or "").strip()},
                    ],
                }
                for _ in range(weight):
                    records_out.append(sample)
                    op_counter[op] += 1
                    src_counter[source] += 1

                # Optional low-graphics domain-alignment augmentation for high-res captures.
                if low_graphics_aug and frame_path:
                    src_w_list = rec.get("source_window_size") or rec.get("source_frame_size") or []
                    src_w = int(src_w_list[0]) if (isinstance(src_w_list, list) and len(src_w_list) >= 1) else 0
                    if src_w >= int(high_res_width_threshold):
                        abs_img = input_path.parent / frame_path
                        if abs_img.exists():
                            buf = np.fromfile(str(abs_img), dtype=np.uint8)
                            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size > 0 else None
                            if bgr is not None:
                                deg = downsample_for_s2(
                                    bgr,
                                    target_size=target_size,
                                    simulate_low_graphics=True,
                                )
                                aug_dir = output_path.parent / "s2_frames_lowgfx"
                                aug_dir.mkdir(parents=True, exist_ok=True)
                                aug_name = f"lowgfx_{abs_img.name}"
                                aug_path = aug_dir / aug_name
                                ok, enc = cv2.imencode(".jpg", deg, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                                if ok:
                                    enc.tofile(str(aug_path))
                                    aug_sample = {
                                        "source": source,
                                        "op": op,
                                        "augmented": "low_graphics",
                                        "messages": [
                                            {"role": "system", "content": sys_prompt},
                                            {
                                                "role": "user",
                                                "content": [
                                                    {"type": "image", "image": f"s2_frames_lowgfx/{aug_name}"},
                                                    {"type": "text", "text": str(rec.get("state_summary") or "")},
                                                ],
                                            },
                                            {"role": "assistant", "content": str(rec.get("dsl_raw") or "").strip()},
                                        ],
                                    }
                                    records_out.append(aug_sample)
                                    op_counter[op] += 1
                                    src_counter[source] += 1
                                    stats["low_gfx_augmented"] += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for item in records_out:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    stats["exported"] = len(records_out)
    stats["by_op"] = dict(op_counter)
    stats["by_source"] = dict(src_counter)
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export quality-filtered S2 SFT JSONL for QLoRA")
    parser.add_argument("--input", default="logs/flywheel/s2_decisions.jsonl")
    parser.add_argument("--output", default="logs/s2_sft.jsonl")
    parser.add_argument("--override-weight", type=int, default=3)
    parser.add_argument("--bgi-enabled", action="store_true")
    parser.add_argument("--low-graphics-aug", action="store_true", help="Generate low-graphics 640x360 copies for high-res captures")
    args = parser.parse_args(argv)

    summary = export_s2_sft_jsonl(
        input_path=Path(args.input),
        output_path=Path(args.output),
        override_weight=args.override_weight,
        bgi_enabled=args.bgi_enabled,
        low_graphics_aug=args.low_graphics_aug,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
