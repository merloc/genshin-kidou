"""10-15Hz S1PerceptionThread fusing minimap geometry, OCR, 4-sector depth, detector, and VRAM watchdog."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

import numpy as np

from src.capture.screen import crop_minimap
from src.config import GameConfig
from src.nav.minimap import (
    detect_oculus_star,
    detect_player_heading,
    detect_yellow_tracking_marker,
    minimap_displacement_score,
)
from src.nav.screen_state import (
    classify_hunt_screen,
    count_dead_party_members,
    detect_revive_modal,
    get_alive_party_slots,
    is_gliding_or_climbing,
    is_stamina_low,
)
from src.runtime.bus import RuntimeBus
from src.runtime.types import ExecutionFeedback, FramePacket, WorldState
from src.s1.depth import DepthObstacleEstimator
from src.s1.detector import TargetDetector
from src.s1.ocr import AsyncOCRWorker, DEFAULT_GENSHIN_LEXICON, PickupOCR
from src.s1.visual_servo import VisualServo
from src.s1.vram_guard import VramWatchdog
from src.tasks.domain_detectors import find_enemy_hp_center_x_norm, is_loading_screen


class S1PerceptionThread:
    """Async S1 perception & visual servo worker publishing WorldState and MotionIntent."""

    def __init__(
        self,
        bus: RuntimeBus,
        game_config: GameConfig,
        servo_logic: VisualServo,
        ocr: PickupOCR | None = None,
        depth: DepthObstacleEstimator | None = None,
        detector: TargetDetector | None = None,
        vram_guard: VramWatchdog | None = None,
        flywheel_recorder: Any | None = None,
        hz: int = 12,
        async_ocr: bool = False,
        bgi_observer: Any | None = None,
        bgi_progress_fn: Callable[[], dict[str, Any] | None] | None = None,
    ) -> None:
        self.bus = bus
        self.game_config = game_config
        self.servo_logic = servo_logic
        self.ocr = ocr or PickupOCR(enabled=True)
        self.depth = depth or DepthObstacleEstimator(enabled=False)
        self.detector = detector or TargetDetector(enabled=False)
        self.vram_guard = vram_guard or VramWatchdog()
        self.flywheel_recorder = flywheel_recorder
        self.hz = max(1, int(hz))
        self.async_ocr = bool(async_ocr)
        self.bgi_observer = bgi_observer
        self.bgi_progress_fn = bgi_progress_fn
        self._async_ocr_worker: AsyncOCRWorker | None = None
        self._was_bgi_locked: bool = False

        self._prev_mm: np.ndarray | None = None
        self._last_toasts: tuple[str, ...] = ()
        self._last_async_ocr_ts: float = -1e9
        self._prev_screen_state: str = ""
        self._prev_enemy_hp: bool = False
        self._prev_dead_count: int = 0
        self._prev_has_dets: bool = False
        self._dead_streak: int = 0
        self._tick_idx = 0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def step_once(self, now_mono: float | None = None) -> WorldState | None:
        now = time.monotonic() if now_mono is None else now_mono
        pkt = self.bus.get_latest_frame()
        if pkt is None:
            return None

        self._tick_idx += 1
        bgr = pkt.bgr
        ep = self.bus.epoch_id
        vram = self.vram_guard.check(now)

        in_loading = is_loading_screen(bgr)
        screen_state = "loading" if in_loading else classify_hunt_screen(bgr)
        revive_open = (
            False
            if screen_state in ("loading", "overworld", "paimon_menu", "world_map", "map_teleport_popup", "handbook")
            else detect_revive_modal(bgr)
        )
        enemy_x = None if (in_loading or revive_open) else find_enemy_hp_center_x_norm(bgr)
        enemy_hp = enemy_x is not None
        raw_dead_cnt = 0 if (in_loading or revive_open) else count_dead_party_members(bgr)
        if raw_dead_cnt >= 1:
            self._dead_streak += 1
        else:
            self._dead_streak = 0
        dead_cnt = raw_dead_cnt if self._dead_streak >= 2 else 0
        alive_slots = (1, 2, 3, 4) if (in_loading or revive_open) else tuple(get_alive_party_slots(bgr))
        gliding = False if (in_loading or revive_open) else is_gliding_or_climbing(bgr)
        stamina_low = False if (in_loading or revive_open) else is_stamina_low(bgr)

        mm = crop_minimap(bgr, self.game_config.minimap_roi)
        heading = None if in_loading else detect_player_heading(mm)
        marker = None if in_loading else detect_yellow_tracking_marker(mm)
        oculus = False if in_loading else (detect_oculus_star(mm) is not None)

        stuck_score = 0.0
        if self._prev_mm is not None and not in_loading:
            disp = minimap_displacement_score(self._prev_mm, mm)
            stuck_score = max(0.0, min(1.0, 1.0 - (disp / 4.0)))
        self._prev_mm = mm

        sectors = None
        if not in_loading and not revive_open and (self.depth.enabled or self.depth._estimator_fn is not None):
            sectors = self.depth.estimate_sectors(bgr, throttled=vram.throttle_depth)

        dets = ()
        low_dets = ()
        if not in_loading and not revive_open:
            dets, low_dets = self.detector.detect(bgr, disabled_by_vram=vram.disable_detector)

        # Async OCR when worker is running; synchronous throttled fallback otherwise (deterministic tests).
        subgoal = self.bus.get_subgoal(now)
        ocr_period = 3 if (subgoal is not None and subgoal.op in ("LOOT", "APPROACH")) else 10
        interact_items: tuple[str, ...] = ()
        pickup_toasts: tuple[str, ...] = ()
        if not in_loading and not revive_open:
            if self._async_ocr_worker is not None:
                if self._tick_idx % ocr_period == 1:
                    self._async_ocr_worker.submit(bgr, ts_mono=now)
                a_interact, a_toasts, a_ts = self._async_ocr_worker.latest()
                interact_items = a_interact
                pickup_toasts = a_toasts
                if a_ts > self._last_async_ocr_ts:
                    self._last_async_ocr_ts = a_ts
                    new_toasts = [
                        t
                        for t in pickup_toasts
                        if t not in self._last_toasts
                        and any(term in t for term in DEFAULT_GENSHIN_LEXICON if len(term) >= 2)
                    ]
                    if new_toasts:
                        self.bus.push_feedback(
                            ExecutionFeedback(
                                epoch_id=ep,
                                ts_mono=now,
                                pickup_confirmed=new_toasts,
                                note=f"ocr_pickup:{','.join(new_toasts)}",
                            )
                        )
                    self._last_toasts = pickup_toasts
            elif self._tick_idx % ocr_period == 1:
                interact_items = self.ocr.read_interact_items(bgr)
                pickup_toasts = self.ocr.read_pickup_toasts(bgr)
                new_toasts = [
                    t
                    for t in pickup_toasts
                    if t not in self._last_toasts
                    and any(term in t for term in DEFAULT_GENSHIN_LEXICON if len(term) >= 2)
                ]
                if new_toasts:
                    self.bus.push_feedback(
                        ExecutionFeedback(
                            epoch_id=ep,
                            ts_mono=now,
                            pickup_confirmed=new_toasts,
                            note=f"ocr_pickup:{','.join(new_toasts)}",
                        )
                    )
                self._last_toasts = pickup_toasts

        ws = WorldState(
            ts_mono=now,
            epoch_id=ep,
            heading_deg=heading,
            depth_sectors=sectors,
            detections=dets,
            low_conf_detections=low_dets,
            interact_items=interact_items,
            pickup_toasts=pickup_toasts,
            enemy_hp_present=enemy_hp,
            party_dead_count=dead_cnt,
            alive_party_slots=alive_slots,
            revive_modal_open=revive_open,
            in_loading=in_loading,
            gliding=gliding,
            stuck_score=round(stuck_score, 3),
            vram_free_gb=vram.free_gb,
            marker_angle_deg=marker.angle_deg if marker is not None else None,
            marker_norm_dist=marker.norm_dist if marker is not None else None,
            marker_elev=marker.elevation if marker is not None else "unknown",
            stamina_low=stamina_low,
            oculus_detected=oculus,
            screen_state=screen_state,
            enemy_hp_x_norm=enemy_x,
        )
        self.bus.set_world_state(ws)

        # Immediately wake S2 on sharp state transitions (combat, death, screen change, new detection).
        has_dets = bool(dets)
        if (
            (screen_state != self._prev_screen_state)
            or (enemy_hp != self._prev_enemy_hp)
            or (dead_cnt > self._prev_dead_count)
            or (has_dets and not self._prev_has_dets)
        ):
            self.bus.wakeup_event.set()
        self._prev_screen_state = screen_state
        self._prev_enemy_hp = enemy_hp
        self._prev_dead_count = dead_cnt
        self._prev_has_dets = has_dets

        if self.flywheel_recorder is not None:
            self.flywheel_recorder.record_state(ws)

        if self.bgi_observer is not None:
            if self.bus.bgi_locked:
                prog = self.bgi_progress_fn() if self.bgi_progress_fn is not None else None
                self.bgi_observer.step_once(pkt, ws, bgi_progress=prog, now_mono=now)
                self._was_bgi_locked = True
            elif self._was_bgi_locked:
                self._was_bgi_locked = False
                if hasattr(self.bgi_observer, "reset_sequence"):
                    self.bgi_observer.reset_sequence()

        intent, triggers = self.servo_logic.compute_intent(
            subgoal=subgoal,
            state=ws,
            frame_bgr=bgr,
            dt_sec=1.0 / self.hz,
            now_mono=now,
        )
        if intent is not None and not self.bus.bgi_locked:
            self.bus.publish_intent(intent)
            if self.flywheel_recorder is not None:
                self.flywheel_recorder.record_intent(intent)

        if self.flywheel_recorder is not None:
            for trig in set(triggers):
                self.flywheel_recorder.trigger(
                    trig,
                    {
                        "epoch_id": ep,
                        "stuck_score": ws.stuck_score,
                        "depth_sectors": ws.depth_sectors,
                        "revive_modal_open": ws.revive_modal_open,
                    },
                    now_mono=now,
                )
        return ws

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        if self.async_ocr and self.ocr.enabled and self.ocr._ocr_fn is None and self._async_ocr_worker is None:
            self._async_ocr_worker = AsyncOCRWorker(self.ocr)
            self._async_ocr_worker.start()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="kidou-s1", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        if self._async_ocr_worker is not None:
            self._async_ocr_worker.stop()
            self._async_ocr_worker = None

    def _run(self) -> None:
        interval = 1.0 / self.hz
        fps_t0 = time.monotonic()
        fps_cnt = 0
        while not self._stop_event.is_set():
            t0 = time.monotonic()
            try:
                self.step_once(t0)
                fps_cnt += 1
                elapsed = time.monotonic() - fps_t0
                if elapsed >= 1.0:
                    self.bus.s1_fps = round(fps_cnt / elapsed, 1)
                    fps_cnt = 0
                    fps_t0 = time.monotonic()
            except Exception:
                pass
            rem = interval - (time.monotonic() - t0)
            if rem > 0:
                self._stop_event.wait(timeout=rem)
