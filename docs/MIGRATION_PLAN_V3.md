# Genshin Kidou v3.0 代码修改与增量迁移方案

> **配套架构文档**：[ARCHITECTURE_V3.md](./ARCHITECTURE_V3.md)  
> **基线仓库**：`/home/jb/codex_cli/else/genshin`（`main` 分支，HEAD `1560315`）  
> **迁移策略**：**平滑演进、不破坏现有 CLI 与 `tests/test_milestone1~4.py`**，通过新模块 `src/runtime/`、`src/s0/`、`src/s1/`、`src/s2/` 分阶段（M5 → M9）接管，旧版 `src/tasks/` 在过渡期内保持可用。

---

## 1. 现状代码盘点与去留/改造矩阵

对当前 `src/` 全部 22 个 Python 模块逐一评估处置策略：

| 现有文件 | 核心符号 | 处置策略 | 改造说明与发现的现有问题 |
| :--- | :--- | :--- | :--- |
| `src/config.py` | `AppConfig`, `BackendConfig`, `load_config` | **保留增强** | 新增 `runtime`, `s0`, `s1`, `s2`, `bgi_bridge` 配置 dataclass，保留全部旧字段兼容 |
| `src/capture/screen.py` | `ScreenCapturer`, `WindowRect`, `crop_minimap` | **保留增强** | 封装进单线程 `CaptureThread`（规避 `dxcam` COM 跨线程问题），增加 `motion_score` 与 `FrameRingBuffer` |
| `src/control/win_input.py` | `WinInputDriver`, `SCAN_CODES`, `INPUT` | **核心增强** | 所有注入事件统一写入 `dwExtraInfo = KIDOU_INJECT_MAGIC (0x4B49444F)`，供 `HumanOverrideHook` 精确区分“AI 注入”与“人类物理输入” |
| `src/control/safety.py` | `SafetyGuard`, `EmergencyStopTriggered` | **保留增强** | 增加 `on_preempt` 回调、失焦自动暂停、`release_all()` 与 `HumanOverrideHook` 联动 |
| `src/control/primitives.py` | `ActionPrimitives` | **降级为兼容层** | v2.0 中 `move_forward` / `scan_and_collect_nearby` 内部阻塞 `sleep`，保留给旧任务；v3.0 全部走非阻塞 `ServoController` |
| `src/combat/profile.py` | `CombatProfile`, `load_combat_profile` | **保留复用** | 现有 YAML 配队格式良好，直接供 S0 `CombatStepper` 复用 |
| `src/combat/runner.py` | `CombatRunner.run_loop` | **重构（新增步进版）** | `run_loop` 是阻塞 `while` 循环；抽离出无阻塞 `step(dt, state)` 的 `src/s0/combat_stepper.py`，保留 `run_loop` 兼容旧测试 |
| `src/nav/minimap.py` | `detect_player_heading`, `detect_monster_badge_marker`, `detect_oculus_star`, `minimap_displacement_score` | **降级为特征算子** | 迁入 S1 几何特征提取分支，提供 `heading_deg` 与 `stuck_score`，不再直接驱动流程控制 |
| `src/nav/screen_state.py` | `classify_hunt_screen`, `find_world_map_*`, `is_handbook_stop_tracking_button`, `count_dead_party_members` | **逐步废弃** | 强耦合 `1280×720` 与 HSV 规则。过渡期仅保留 `count_dead_party_members` / `is_gliding_or_climbing` 作 S0 安全辅助，UI 分类与点击逐步移交 `UI-TARS` + `RapidOCR` |
| `src/nav/tracker.py` | `TrackingNavigator.follow_tracking_marker` | **深度重构 / 废弃** | 旧版阻塞贪心直走且无 3D 避障；由 S1 `VisualServo` + `DepthAnything` + S0 `ServoController` 替代 |
| `src/nav/recorder.py` | `RouteRecorder`, `RouteReplayer`, `events_to_waypoints` | **深度重构（M9）** | **现存缺陷**：`RouteRecorder.record`（第 258~280 行）仅监听 `w/shift/f/space`，**未录制 `a/s/d` 与鼠标相对位移**，且仅在 `w` 按下时采样一次朝向。M9 升级为 10Hz 全模态 Teleop / DAgger 数据采集器 |
| `src/brain/client.py` | `VLMBrainClient`, `decide_from_frame`, `read_text_from_crop` | **保留并封装** | 作为 Track A 准流式适配器（`src/s2/quasi_stream.py`）的底层 HTTP 客户端，增加滚动多帧拼装与可取消信号 |
| `src/brain/prompts.py` | `DOMAIN_FARM_SYSTEM_PROMPT`, `WORLD_HUNT_SYSTEM_PROMPT`, `MATERIAL_ROUTE_SYSTEM_PROMPT` | **新增 v3 极简版** | 新增 `STREAM_S2_DSL_PROMPT`（固定前缀利好 Prefix Cache），要求只输出单行 `CompactDSL` |
| `src/brain/tools.py` | `MILESTONE1_TOOLS` 等及 `parse_tool_calls_from_message` | **保留 + 新增 DSL** | 旧 JSON Tool Schema 留给 legacy 任务；新增轻量 `src/s2/protocol.py` 解析 5~15 token 单行 DSL |
| `src/brain/cost.py` | `CostTracker` | **保留复用** | 增加线程安全锁（供异步 S2 与预算熔断共用） |
| `src/brain/benchmark.py` | 多后端基准对比工具 | **保留增强** | 后续增加 TTFT 与 DSL 解析率统计 |
| `src/tasks/domain_detectors.py` | `is_loading_screen`, `frames_are_similar`, `has_enemy_hp_hint` | **保留复用** | 迁移/被 S1 调用作零算力快速预筛选与加载帧门控 |
| `src/tasks/domain_farm.py` | `DomainFarmTask` | **M7 迁移适配** | 保持 legacy 可用；新入口以 Goal Spec 驱动 `AgentRuntime` |
| `src/tasks/world_hunt.py` | `WorldHuntTask` | **M7 迁移 + 修复 bug** | **现存 bug**：第 838~852 行（VLM 回退 `click_ui` 分支）误写入 `fast_action`/`fast_result`/`fast_settle` 而非 `result_text`/`settle_after`（虽执行了点击但日志与 settle 丢失）。过渡期先修复，M7 由统一 `AgentRuntime` 接管 |
| `src/tasks/material_route.py` | `MaterialRouteTask` | **M7 迁移适配** | 旧路线文件作为先验 hint 供 S2 查询，不再依赖无坐标开环回放 |
| `src/ui/hud.py` | `HudOverlay`, `HudEventBridge` | **保留增强（M7）** | 增加可选非透明输入条/热键输入框（`Enter` 发送 Barge-in 指令给 S2）、实时 `epoch_id` / `S1 FPS` / `pickup_count` / `PREEMPTED` 徽章 |
| `src/main.py` | CLI 子命令集合 | **保留增强** | 保留现有全部 14 个子命令；新增 `agent`（启动 v3 异步闭环）、`calibrate-mouse`（S0 转向标定）、`collect-demo`（M9 全模态采集）、`bgi-bridge`（可选 BetterGI 本地 HTTP 队列服务） |

---

## 2. v3.0 目标目录结构

```text
genshin-kidou/
├── DESIGN_PLAN.md                 # 保留 v2.0 历史设计
├── docs/
│   ├── ARCHITECTURE_V3.md         # v3.0 最终架构与数据流
│   └── MIGRATION_PLAN_V3.md       # 本文档：代码修改与迁移方案
├── config.yaml                    # 新增 runtime/s0/s1/s2/bgi_bridge 配置段
├── pyproject.toml                 # 新增 optional-dependencies: s1-vision, realtime, s1-act
├── src/
│   ├── runtime/                   # [新增] v3.0 异步总线与生命周期
│   │   ├── types.py               # FramePacket, WorldState, MotionIntent, ExecutionFeedback, GoalSpec
│   │   ├── bus.py                 # RuntimeBus (RingBuffer, 最新态原子槽, epoch_id 管理, Barge-in 队列)
│   │   ├── engine.py              # AgentRuntime (拉起/协调 4 线程并安全停机)
│   │   └── calibration.py         # 鼠标灵敏度闭环标定 (利用 minimap heading 实测 deg/px)
│   ├── s0/                        # [新增] 60Hz 精密确定性执行层 (类 SuperServo)
│   │   ├── capture_thread.py      # 独占 dxcam/mss 的 CaptureThread + 帧差计算
│   │   ├── preemption.py          # HumanOverrideHook (WH_MOUSE_LL / WH_KEYBOARD_LL + dwExtraInfo 过滤)
│   │   ├── servo.py               # ServoController (60Hz Tick, 平滑斜坡滤波, TTL 过期与 epoch 校验)
│   │   ├── combat_stepper.py      # 非阻塞可中断 YAML 配队连招步进器（跳过阵亡角色）
│   │   └── event_recorder.py      # [M5 前置] 事件驱动环形切片录制器（DAgger / 难例数据飞轮埋点）
│   ├── s1/                        # [新增] 10-15Hz 神经感知与局部视觉伺服
│   │   ├── perception.py          # S1PerceptionThread 调度与优雅降级
│   │   ├── vram_guard.py          # [M6] RTX 4070 Ti 12GB 显存看门狗
│   │   ├── ocr.py                 # RapidOCR 封装 (右侧 F 交互列表、拾取弹窗、背包数)
│   │   ├── depth.py               # Depth Anything V2 Small (L/C/R/脚底悬崖 4 扇区通行深度)
│   │   ├── detector.py            # YOLO11n / YOLO-World 统一检测接口 (模板/颜色降级)
│   │   ├── grounding.py           # UI 语义定位封装 (锚点名/OCR/模板/可选 UI-TARS)
│   │   ├── visual_servo.py        # 基于检测框/4扇区深度/朝向的连续 MotionIntent 生成器
│   │   ├── flywheel_tools.py      # [M6] 难例切片伪标注与 Ultralytics YOLO 数据集导出工具
│   │   └── act_policy.py          # [M8-Local] Goal-Conditioned ACT 策略头推理接口
│   ├── s2/                        # [新增] 0.5-2Hz 流式语义大脑 (类 Skydive)
│   │   ├── base.py                # BaseBrainStream Protocol
│   │   ├── protocol.py            # CompactDSL 数据结构与抗漂移解析器（自动剥离 <think>）
│   │   ├── memory.py              # 滚动关键帧池 + 周期性文本记忆压缩
│   │   ├── quasi_stream.py        # Track A: REST 异步准流式 (本地 Qwen 优先验证 / 云端多帧滑窗)
│   │   ├── live_stream.py         # [M9-Cloud 可选] Track B: Gemini Live / 火山 veRTC 原生全双工适配器
│   │   └── knowledge.py           # 只读材料点位坐标查询 + 可选 BetterGI JSON 导入
│   ├── bridge/                    # [可选] 外部执行器互斥桥接
│   │   ├── bgi_http_server.py     # 本地任务队列 HTTP 服务 (供 BetterGI JS http.request 拉取)
│   │   └── bgi_bridge.js          # 放入 BetterGI 的常驻 ClearScript V8 脚本模板
│   ├── capture/                   # [保留增强] ScreenCapturer / WindowRect
│   ├── control/                   # [保留增强] WinInputDriver (+ dwExtraInfo), SafetyGuard, legacy ActionPrimitives
│   ├── combat/                    # [保留复用] CombatProfile YAML 与加载器
│   ├── nav/                       # [保留 geom + 逐步替换] minimap.py 复用; recorder.py M9 重构
│   ├── brain/                     # [保留复用] VLMBrainClient, CostTracker, benchmark.py
│   ├── tasks/                     # [legacy 过渡] 保留旧命令可用，修复 world_hunt.py 笔误
│   └── ui/                        # [保留增强] HUD + Barge-in 输入条
└── tests/
    ├── test_milestone1~4.py       # 保持 30 个旧单测全部通过
    ├── test_v3_s0_runtime.py      # [M5] epoch 抢占、TTL 过期、平滑滤波、CombatStepper 单测
    ├── test_v3_s1_servo.py        # [M6] OCR 拾取判定、深度避障转向、降级回退单测
    └── test_v3_s2_stream.py       # [M7] CompactDSL 解析、记忆压缩、在途响应丢弃单测
```

---

## 3. 核心接口与数据结构代码蓝图

### 3.1 统一状态与控制契约（`src/runtime/types.py`）

```python
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from src.capture.screen import WindowRect


@dataclass(frozen=True)
class FramePacket:
    frame_id: int
    ts_mono: float
    bgr: np.ndarray
    window_rect: WindowRect
    motion_score: float = 0.0
    capture_backend: str = "dxcam"


@dataclass(frozen=True)
class DetectionBox:
    label: str
    conf: float
    x1_norm: int  # 0..1000
    y1_norm: int
    x2_norm: int
    y2_norm: int

    @property
    def center_norm(self) -> tuple[int, int]:
        return ((self.x1_norm + self.x2_norm) // 2, (self.y1_norm + self.y2_norm) // 2)


@dataclass(frozen=True)
class WorldState:
    ts_mono: float
    epoch_id: int
    heading_deg: float | None = None
    depth_sectors: tuple[float, float, float] | None = None  # (left, center, right) 归一化可通行度 0~1
    detections: tuple[DetectionBox, ...] = ()
    interact_items: tuple[str, ...] = ()  # RapidOCR 读取的右侧 F 拾取列表
    enemy_hp_present: bool = False
    party_dead_count: int = 0
    in_loading: bool = False
    gliding: bool = False
    stuck_score: float = 0.0  # 0=正常位移, 1=完全卡死


@dataclass(frozen=True)
class MotionIntent:
    epoch_id: int
    base_frame_ts: float
    source: Literal["s1", "s2", "combat", "safety"]
    ttl_sec: float = 0.5
    move_x: float = 0.0        # -1(A) .. +1(D)
    move_y: float = 0.0        # -1(S) .. +1(W)
    sprint: bool = False
    jump: bool = False
    yaw_rate_dps: float = 0.0  # 连续角速度 (deg/s)，由 ServoController 平滑滤波积分
    pitch_rate_dps: float = 0.0
    tap_keys: tuple[str, ...] = ()
    click_norm_xy: tuple[int, int] | None = None
    click_button: Literal["left", "right"] = "left"


@dataclass
class ExecutionFeedback:
    epoch_id: int
    ts_mono: float
    last_command: str = ""
    effective_disp: float = 0.0
    preempted_by_human: bool = False
    dropped_stale_count: int = 0
    pickup_confirmed: list[str] = field(default_factory=list)
    note: str = ""
```

### 3.2 原子 `epoch_id` 与共享总线（`src/runtime/bus.py`）

```python
import queue
import threading
import time
from collections import deque

from src.runtime.types import ExecutionFeedback, FramePacket, MotionIntent, WorldState


class RuntimeBus:
    def __init__(self, frame_buf_size: int = 6) -> None:
        self._lock = threading.Lock()
        self._epoch_id: int = 1
        self._frames: deque[FramePacket] = deque(maxlen=frame_buf_size)
        self._world_state: WorldState | None = None
        self._latest_intent: MotionIntent | None = None
        self._feedback: deque[ExecutionFeedback] = deque(maxlen=32)
        self.user_messages: queue.Queue[str] = queue.Queue()
        self.dropped_stale_count: int = 0

    @property
    def epoch_id(self) -> int:
        with self._lock:
            return self._epoch_id

    def bump_epoch(self, reason: str = "") -> int:
        """人类抢占 / Barge-in / 急停时调用：原子递增 epoch 并清空在途旧意图。"""
        with self._lock:
            self._epoch_id += 1
            self._latest_intent = None
            new_epoch = self._epoch_id
            self._feedback.append(
                ExecutionFeedback(
                    epoch_id=new_epoch,
                    ts_mono=time.monotonic(),
                    preempted_by_human=("human" in reason.lower()),
                    note=reason,
                )
            )
            return new_epoch

    def publish_intent(self, intent: MotionIntent) -> bool:
        """严格拦截一切过期 epoch_id 指令，避免网络延迟导致的旧动作回放。"""
        with self._lock:
            if intent.epoch_id != self._epoch_id:
                self.dropped_stale_count += 1
                return False
            self._latest_intent = intent
            return True

    def consume_active_intent(self, now_mono: float) -> MotionIntent | None:
        with self._lock:
            it = self._latest_intent
            if it is None:
                return None
            if it.epoch_id != self._epoch_id or (now_mono - it.base_frame_ts) > it.ttl_sec:
                return None
            return it
```

### 3.3 `dwExtraInfo` 魔数注入与人类物理抢占（`src/control/win_input.py` + `src/s0/preemption.py`）
- 在 `src/control/win_input.py` 顶部定义常量 `KIDOU_INJECT_MAGIC = 0x4B49444F`（ASCII `"KIDO"`）。
- 所有 `KEYBDINPUT` 与 `MOUSEINPUT` 构造处统一将 `dwExtraInfo=0` 改为 `dwExtraInfo=KIDOU_INJECT_MAGIC`。
- `HumanOverrideHook` 在 Windows 上安装低级钩子（`WH_MOUSE_LL` / `WH_KEYBOARD_LL`）：
  - 当事件携带 `dwExtraInfo == KIDOU_INJECT_MAGIC` 时**立刻放行且不触发抢占**；
  - 当检测到真实物理鼠标位移超过死区（如 `>18px`）或任意非 `F12` 物理按键按下时，**在 `<10ms` 内**调用 `bus.bump_epoch("human_override")` + `driver.release_all()`，并置位 `cooldown_until = now + 2.0s`（供用户操作，同时向 DAgger 录制器发出 `intervention_start` 信号）。

### 3.4 S2 抽象接口与 `CompactDSL` 解析（`src/s2/base.py` & `src/s2/protocol.py`）

```python
from typing import Protocol
from dataclasses import dataclass

from src.runtime.types import ExecutionFeedback, FramePacket, WorldState


@dataclass(frozen=True)
class CompactCommand:
    op: str  # NOOP | UI_CLICK | KEY | NAV | APPROACH | STEER | COMBAT | WAIT | DONE | ASK_BGI
    args: dict[str, object]
    raw: str
    epoch_id: int
    base_frame_ts: float


class BaseBrainStream(Protocol):
    def start(self) -> None: ...
    def push_frame(self, frame: FramePacket, state: WorldState) -> None: ...
    def push_user_message(self, text: str, epoch_id: int) -> None: ...
    def push_feedback(self, fb: ExecutionFeedback) -> None: ...
    def poll_command(self) -> CompactCommand | None: ...
    def stop(self) -> None: ...
```

---

## 4. `config.yaml` 与依赖扩展建议

在 `config.yaml` 末尾增量追加（不删除任何旧字段）：

```yaml
runtime:
  mode: "v2"               # v2 (兼容旧任务) | v3 (异步 S2+S1+S0)
  capture_fps: 30
  servo_hz: 60
  s1_hz: 12

s0:
  human_override_enabled: true
  mouse_preempt_px: 18
  override_cooldown_sec: 2.0
  yaw_gain_px_per_deg: 8.5 # 由 calibrate-mouse 自动写入 config.local.yaml
  max_yaw_rate_dps: 180.0
  yaw_smoothing_alpha: 0.35

s1:
  enable_ocr: true
  enable_depth: false      # M6 装完 optional 依赖后开启（未装自动回退 CV 启发式）
  enable_detector: false   # M6 装完权重后开启（未装自动回退模板/颜色检测）
  vram_min_free_gb: 1.5    # 4070 Ti 12GB 共存看门狗：余量低于此值自动降频深度/禁用检测
  grounding_backend: "volcengine_ui_tars"
  grounding_model: "doubao-1-5-ui-tars-250328"

s2:
  transport: "quasi_stream" # quasi_stream | gemini_live | volc_vertc
  primary_verify_backend: "ollama"  # Phase 1 先以本地 qwen3-vl:4b 验证，稳定后再切 volcengine
  local_frame_size: [640, 360]      # 本地 4B 纯文本 DSL 单帧尺寸（控 KV-Cache）
  history_frames: 2
  history_size: [320, 180]
  current_size: [960, 540]
  min_interval_sec: 0.8
  max_idle_sec: 3.5
  motion_gate_threshold: 2.0
  compact_every_steps: 12

flywheel:
  enabled: true
  output_dir: "logs/flywheel"
  ring_buffer_sec: 5.0
  clip_cooldown_sec: 4.0
  low_conf_min: 0.25
  low_conf_max: 0.55

bgi_bridge:
  enabled: false
  host: "127.0.0.1"
  port: 18765
```

在 `pyproject.toml` 中增加可选依赖组，避免拖慢基础安装：
- `s1-vision = ["rapidocr-onnxruntime", "onnxruntime-gpu", "ultralytics", "transformers", "torch"]`
- `realtime = ["websockets>=13.0", "aiohttp>=3.10"]`
- `s1-act = ["h5py>=3.11", "pyarrow>=16.0"]`

---

## 5. 分阶段增量迁移路线（M5 → M9-Cloud，数据飞轮前置）

每完成一个 Milestone 必须保证 **`pytest` 全绿（含历史 `test_milestone1~4.py`）** 并暂停验收。**第一阶段（M5~M7）默认先以本地 `ollama` (`qwen3-vl:4b`，纯文本 `CompactDSL` 无 Tool Schema) 为第一闭环验证后端**，稳定后再切换云端 `doubao-seed-2-1-lite` 验收提速与复杂插话。

### M5（v3.0-alpha）：异步运行时底座 + S0 60Hz 伺服 + 人类物理抢占 + 飞轮埋点
- **改动文件**：
  - 修改 `src/control/win_input.py`（写入 `KIDOU_INJECT_MAGIC`）、`src/control/safety.py`（新增 `notify_preempt` 回调）与 `src/config.py`（新配置段）。
  - 修改 `src/nav/screen_state.py`（新增 `detect_revive_modal` 与 `get_alive_party_slots`）并修复 `src/tasks/world_hunt.py` 第 850~852 行变量名笔误与复苏弹窗保护。
  - 新增 `src/runtime/{types,bus,engine,calibration}.py`、`src/s0/{capture_thread,preemption,servo,combat_stepper,event_recorder}.py`。
  - 在 `src/main.py` 新增 `calibrate-mouse` 命令。
- **验证**：`tests/test_v3_s0_runtime.py` 覆盖 `epoch_id` 过期丢弃、TTL 自动停键、平滑角速度滤波、`dwExtraInfo` 过滤、`CombatStepper` 跳过阵亡角色与随时中断、`EventFlywheelRecorder` 4 类事件切片落盘；实机 `calibrate-mouse` 误差 `<5°`。

### M6（v3.0-beta）：S1 感知与 OCR 拾取闭环 + 4 扇区避崖 + 飞轮第 1 阶
- **改动文件**：
  - 新增 `src/s1/{perception,vram_guard,ocr,depth,detector,grounding,visual_servo,flywheel_tools}.py`。
  - 所有重型模型采用**懒加载 + 缺失优雅降级**，并通过 `VramWatchdog` 保护 4070 Ti 12GB 显存（余量 `<1.5 GB` 自动降频）。
  - `flywheel_tools.py` 支持汇总切片、离线伪标注并导出标准 Ultralytics YOLO 数据集，便于在 4070 Ti 上微调 `YOLO11n`。
- **验证**：`tests/test_v3_s1_servo.py` 测试模拟检测框伺服收敛、4 扇区深度避障与悬崖急刹、右侧 `F` 交互项匹配才触发 `F` 拾取、灰区置信度/拾取失败触发飞轮切片、显存看门狗降频及 YOLO 数据集导出。

### M7（v3.0-rc）：S2 准流式大脑（本地 Qwen 优先）+ 极简 DSL + HUD 实时插话 + BetterGI Bridge + 飞轮第 2 阶
- **改动文件**：
  - `src/brain/cost.py` 增加线程安全锁；`src/brain/prompts.py` 新增固定前缀 `STREAM_S2_DSL_PROMPT`。
  - 新增 `src/s2/{base,protocol,memory,quasi_stream,knowledge}.py` 与 `src/bridge/{bgi_http_server,bgi_bridge.js}`。
  - `quasi_stream.py` 针对本地 `ollama` (`qwen3-vl:4b`) 采用无 Tool Schema 纯文本 `CompactDSL` + `<think>` 剥离 + `640×360` 单帧输入；云端后端使用 2 帧 `320×180` 滑窗 + 1 帧 `960×540` 高清图。
  - 在 `src/ui/hud.py` 增加轻量 Barge-in 输入条，展示 `epoch`、`S1 FPS`、拾取数、`VRAM` 与 `PREEMPTED` 状态。
  - 在 `src/main.py` 新增 `agent`（默认 `--backend ollama`）、`bgi-bridge` 与 `flywheel-export` 命令。
- **验证**：`tests/test_v3_s2_stream.py` 验证 DSL 容错解析（含 `<think>` 剥离与 JSON 回退）、记忆摘要压缩、静态帧门控、慢响应 100% 丢弃、Barge-in 唤醒及 BetterGI HTTP 互斥队列；第一阶段先以本地 `qwen3-vl:4b` 验证闭环，再切 `doubao-seed-2-1-lite` 对比提速。

### M8-Local（v3.1）：DAgger 数据飞轮第 3 阶 + 本地 Goal-Conditioned ACT S1（跳过真流式）
- **改动文件**：
  - 利用 M5~M7 积累的 `HUMAN_OVERRIDE` / `STUCK_OR_FALL` 切片（补充 10Hz 全模态采样），新增 `src/s1/act_policy.py`：冻结轻量视觉骨干 + `10M~30M` ACT 策略头。
  - **算力说明**：离线微调在关掉游戏时使用 4070 Ti 满算力；在线推理仅额外占 `~0.5~1.0 GB` 显存、`<15ms`。
- **架构收益**：**完全不依赖 M9-Cloud 真流式**，直接将本地 4070 Ti 算力投入最影响成功率的 S1 避障与操作闭环。

### M9-Cloud（v3.2 可选）：云端原生全双工真流式适配器
- **改动文件**：新增 `src/s2/live_stream.py`，实现 `BaseBrainStream`，接入 `Gemini Multimodal Live API` 或火山引擎实时多模态通道，支持 `<noop>` 与语音实时打断。
- **架构收益**：**S0 和 S1 一行代码都不用改**，仅切换 `config.yaml` 的 `s2.transport`。

---

## 6. 关键工程坑点与风控清单

1. **`dxcam` COM 线程亲和性**：`dxcam.create()` 与 `grab()` 必须**严格创建和运行在同一条 `CaptureThread` 内**，绝不可跨线程共享 `_camera` 实例；若失败再回退 `mss`。
2. **Win32 低级钩子超时保护**：`WH_MOUSE_LL` / `WH_KEYBOARD_LL` 回调耗时必须 `<1ms`（只读 `dwExtraInfo` 与坐标并将事件塞入无锁队列），否则 Windows 会静默摘除钩子或导致全局鼠标卡顿。
3. **绝对点击与 3D 相对转向并发互斥**：执行 `UI_CLICK`（`MOUSEEVENTF_ABSOLUTE`）前，`ServoController` 必须先挂起 3D `yaw_rate_dps` 输出至少 2 个 Tick，避免鼠标瞬移与视角旋转打架。
4. **4070 Ti (12GB) 显存看门狗**：M6 启用 GPU 模型后周期记录 `torch.cuda.mem_get_info()`，剩余显存 `<1.5GB` 时自动降频 `DepthAnything` 或回退 CPU OCR，防止把《原神》顶崩溃。
5. **BetterGI Bridge 互斥锁**：一旦 `ASK_BGI` 下发任务，必须立即停用 `ServoController` 与 `HumanOverrideHook` 自动重接，直至 BetterGI 回报完成或用户主动按下接管键。
6. **测试环境兼容**：本项目实机运行依赖 Windows Win32 API，所有新模块在无 `ctypes.windll` / 无 GPU 环境下必须支持 `--dry-run` 与纯 Mock 单元测试（确保 Linux CI 环境下 `pytest` 可跑通）。
