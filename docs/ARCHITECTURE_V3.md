# Genshin Kidou v3.0 架构与数据流方案文档

> **文档定位**：面向 **Skydive / MiniSkydive / StreamRUA（全双工实时多模态 Agent）+ SuperServo（精密高频 System 0）** 范式的下一代架构蓝图。  
> **适用仓库**：`genshin-kidou`（基线版本 `1560315` / v2.0）  
> **最新实机验证**：[V3_LIVE_VERIFICATION_REPORT.md](./V3_LIVE_VERIFICATION_REPORT.md)（纯 VLM + 完整神经 S1 对比、问题诊断与解决方案）  
> **目标硬件**：单卡 `RTX 4070 Ti (12GB)` + Windows `1280×720` 16:9 窗口化《原神》 + 云端/本地双模 VLM  
> **安全红线**：严格坚持纯视觉截屏 + Win32 标准硬件扫描码键鼠模拟（非侵入式），绝不读内存、绝不注入 DLL；保留全局 `F12` 急停与人类物理抢占最高优先级。

---

## 1. 演进背景与核心设计原则（v2.0 → v3.0）

### 1.1 v2.0 的结构性瓶颈
v2.0（`DESIGN_PLAN.md`）建立了“大脑 + 中脑 + 小脑”的雏形，但在大世界材料收集与动态交互场景暴露出 5 个根本瓶颈：
1. **半双工同步回合制**：`VLMBrainClient.decide_from_frame` 每次拍单张静态截图、同步等待 1~3s，再阻塞执行 `move_forward(3.5)` 等开环动作；动作执行期间系统“睁眼瞎”，无法边走边改。
2. **业务规则型“中脑”不可泛化**：`src/nav/screen_state.py` 依赖大量硬编码 HSV 阈值、固定 `1280×720` ROI 和面积启发式判断（`classify_hunt_screen`、`is_handbook_stop_tracking_button`、`find_world_map_waypoints` 等），遇到光照变化、地形遮挡或新界面立即失灵。
3. **无闭环拾取与验收**：`ActionPrimitives.scan_and_collect_nearby` 仅盲转 35° 并连按 `F`，不识别地面掉落物/特产，也不校验右侧 `F` 交互列表或背包数量。
4. **开环 S0 执行器**：`mouse_sensitivity_scale: 8.5` 写死、`CombatRunner.run_loop` 固定盲打 12~14s、`move_forward` 内部 `sleep` 不可中途变向。
5. **缺乏人类抢占与过期指令作废机制**：用户手动挪鼠标或插话无法毫秒级打断在途动作，也无法丢弃网络返回前的过期 VLM 指令。

### 1.2 v3.0 五大核心设计原则
1. **全异步并发解耦**：将抓帧、神经感知/伺服、语义规划、底层执行拆成 4 条独立线程/协程，各自以最优频率运行，通过共享有界缓冲与单调递增 `epoch_id` 通信，**彻底消灭跨层阻塞等待**。
2. **废除脆弱业务规则中脑**：把 `if/elif + HSV` 规则中枢替换为 **“流式 S2（语义与规划）+ 轻量神经 S1（感知/定位/视觉伺服）+ 精密确定性 S0（60Hz 连续执行）”**。
3. **SuperServo 式 S0 契约**：S0 只做好“纯物理/控制层”——低维语义化接口、鼠标灵敏度自标定、在线动作平滑覆盖（可随时变道）、毫秒级安全护栏与 `dwExtraInfo` 人类物理抢占。
4. **Skydive 式 S2 契约**：
   - 支持**双轨流式输入**（立即可用的 OpenAI 兼容 REST 准流式 + 后续无缝接入的 WebSocket/WebRTC 原生全双工真流式）；
   - 使用 **3~15 Tokens 的极简单行 DSL** 替代冗长 JSON Tool Calling；
   - 强制校验 `epoch_id` + `base_frame_ts`，丢弃一切过期指令；
   - 支持运行中随时文字/语音插话（**Barge-in**）。
5. **开放先验与工具解耦**：智能内核不绑死外挂路线；将社区材料点位坐标库（如 `bettergi-scripts-list` 导出的 JSON 点位）作为 S2 只读查询工具，可选通过外部 **BetterGI JS Bridge** 执行批量长程搬砖任务，两者通过 `HumanOverride / Mutex` 互斥。

---

## 2. 最终三层架构全景

```mermaid
flowchart LR
    User["用户语音或文字指令 (随时插话 Barge-in)"] --> S2

    subgraph S2["S2 大脑 0.5-2Hz (云端为主)"]
        Mem["工作记忆与周期性摘要压缩"]
        Know["只读先验知识 (材料点位库与锚点)"]
        OptTool["可选外部工具 (BetterGI JS Bridge)"]
        Trans["双轨流式传输 (Track A 准流式 / Track B 真流式)"]
        DSL["Compact DSL 极简动作解码器"]
        Mem --> Trans
        Know --> Trans
        Trans --> DSL
        Trans --> OptTool
    end

    subgraph S1["S1 神经感知与视觉伺服 10-15Hz (本地 4070 Ti)"]
        Det["目标检测 (YOLO11n / YOLO-World)"]
        OCR["拾取与界面文字 (RapidOCR CPU)"]
        Depth["单目深度避障 (Depth Anything V2 Small)"]
        Ground["UI 语义定位 (UI-TARS 按需触发)"]
        ACT["M8-Local 扩展: Goal-Conditioned ACT 策略头"]
        Det --> S1Out["WorldState + 局部 MotionIntent"]
        OCR --> S1Out
        Depth --> S1Out
        Ground --> S1Out
        ACT --> S1Out
    end

    subgraph S0["S0 精密执行器 60Hz (纯 CPU 确定性底座)"]
        Cap["CaptureThread 30-60Hz (dxcam + RingBuffer)"]
        Servo["ServoController 60Hz (在线平滑覆盖与自标定)"]
        Hook["HumanOverrideHook (dwExtraInfo 注入过滤)"]
        Shield["SafetyShield (F12 急停 / 失焦 / 阵亡保护)"]
        Rec["EventFlywheelRecorder (事件驱动环形切片录制)"]
        Win["WinInputDriver (SendInput 硬件扫描码)"]
        Servo --> Shield --> Win
        Hook -->|"epoch_id++ 并清空在途指令"| Servo
        Hook -->|"HUMAN_OVERRIDE 切片"| Rec
    end

    Cap -->|"FramePacket"| S1
    Cap -->|"按帧差与预算抽帧"| Trans
    DSL -->|"Subgoal / 高层 DSL (带 epoch_id)"| S1
    DSL -->|"UI 点击 / 瞬时按键 / 紧急停止"| Servo
    S1Out -->|"MotionIntent (可随时覆写)"| Servo
    Servo -->|"ExecutionFeedback"| Mem
    Win -.->|"游戏画面变化闭环"| Cap
```

### 各层职责与边界

| 层级 | 运行位置 | 频率 | 核心输入 | 核心输出 | 严格边界（禁止做什么） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **S2 大脑** | 云端（默认火山方舟 / 可切 Gemini Live / OpenCode / 本地 Qwen3-VL） | `0.5~2 Hz`（事件驱动+变化门控） | 滚动历史低清帧 + 当前高清帧、`WorldState` 摘要、`ExecutionFeedback`、用户插话、知识库查询结果 | 极简单行 `CompactDSL` 子目标（`approach`、`nav`、`ui`、`combat`、`pickup`、`stop`、`noop`） | **禁止**直接 `sleep` 等待、**禁止**逐帧微操键盘 `W` 时长、**禁止**吐长篇解释和冗长 JSON |
| **S1 感知与伺服** | 本地 RTX 4070 Ti（FP16）+ CPU（ONNX RapidOCR） | `10~15 Hz`（按需模块异步降频） | 最新 `FramePacket` + S2 下发的当前 `Subgoal`（如“接近清心”“绕左避障”“锁定深渊法师”） | 结构化 `WorldState`（目标框、F 列表文本、左/中/右通行深度、小地图朝向、敌我血量趋势）+ 连续 `MotionIntent` | **禁止**做长程任务规划、**禁止**依赖硬编码 HSV 面板猜 UI 业务含义 |
| **S0 执行器** | 本地 CPU（高优先级线程） | `30~60 Hz` 抓帧，`60 Hz` 控制 Tick | `MotionIntent`（目标偏航角速度/目标像素、移动矢量、按键脉冲、连招步进）+ `HumanOverrideHook` 事件 | Win32 `SendInput` 硬件扫描码键鼠流 + `ExecutionFeedback` + `ExecutionTrace`（可选 DAgger 录制） | **禁止**调用任何网络/VLM 接口、**禁止**持有阻塞 `sleep(>20ms)`、**禁止**执行过期 `epoch_id` 指令 |

> **关键设计**：v2.0 保留的 `src/nav/minimap.py` 数学/几何工具（如箭头朝向角计算 `detect_player_heading`、小地图帧差）仍可作为 **S1 的轻量几何特征分支**，但它不再拥有流程控制权。

---

## 3. 端到端数据流与并发时序

### 3.1 核心数据结构契约

| 数据对象 | 生产方 → 消费方 | 关键字段 | 作用 |
| :--- | :--- | :--- | :--- |
| `FramePacket` | `CaptureThread` → `S1` / `S2` / `Recorder` | `frame_id`, `ts_mono`, `bgr`, `window_rect`, `motion_score`, `capture_backend` | 统一物理时间轴与帧差评分，避免重复编码静态帧 |
| `WorldState` | `S1` → `S2` / `HUD` / `Recorder` | `ts_mono`, `epoch_id`, `heading_deg`, `depth_sectors (L/C/R)`, `detections[]`, `interact_items[]`, `enemy_hp_ratio`, `party_alive`, `in_loading`, `gliding`, `stuck_score`, `inventory_delta` | 给大脑和策略提供结构化、高可观测性的世界状态 |
| `MotionIntent` | `S1` / `S2` → `ServoController` | `epoch_id`, `base_frame_ts`, `source (s1/s2/combat)`, `ttl_sec`, `move_x`, `move_y`, `sprint`, `jump`, `glide`, `yaw_rate_dps`, `pitch_rate_dps`, `target_norm_xy`, `tap_keys[]`, `click_norm_xy` | **可抢占、可平滑融合、带过期 TTL** 的连续控制量 |
| `ExecutionFeedback` | `ServoController` → `S2` / `HUD` | `epoch_id`, `last_cmd`, `effective_disp`, `heading_delta`, `preempted_by_human`, `dropped_stale_count`, `pickup_confirmed[]`, `error` | 让 S2 在线感知“指令是否真的生效”（支持类似手柄反转的在线自纠） |

### 3.2 极简单行动作协议（`CompactDSL`）
对标 Skydive 与 StreamRUA，抛弃几十个 Token 的 JSON Schema，每次 S2 只输出 **1 行（5~15 Tokens）**，同时兼容 JSON 回退：

| DSL 指令 | 示例 | 执行层 | 语义 |
| :--- | :--- | :--- | :--- |
| `NOOP` | `NOOP` | S2 | 当前无需干预，继续让 S1/S0 执行（原生流式静默态） |
| `UI_CLICK` | `UI_CLICK "冒险之证讨伐标签"` 或 `UI_CLICK 150 495` | S1 Grounding → S0 | 语义描述交由 `UI-TARS` 精定位后点击；直接坐标则直接点击 |
| `KEY` | `KEY f1` / `KEY esc` / `KEY m` | S0 | 点按单键（经安全白名单校验） |
| `NAV` | `NAV bearing=120 sprint=1 bias=left ttl=3.0` | S1 → S0 | 朝小地图方位角持续奔跑，允许 S1 根据 `DepthAnything` 动态偏左避障 |
| `APPROACH` | `APPROACH target="清心" action=pickup ttl=5.0` | S1 → S0 | 视觉伺服锁定检测到的目标框，自动走近并在 `RapidOCR` 见目标名时触发 `F` |
| `STEER` | `STEER dx=-25 dy=0 dur=0.6` | S0 | 相对平滑视角修正（用于脱困或试探朝向，可被新指令即时覆盖） |
| `COMBAT` | `COMBAT profile=nahida_hyperbloom mode=engage ttl=8.0` | S0 CombatStepper | 启动非阻塞可中断配队连招步进器，期间遇怪消失/阵亡立即退出 |
| `WAIT` | `WAIT 1.5` | S2 | 仅让 S2 延后下次唤醒（不阻塞 S0/S1） |
| `DONE` | `DONE "已采集 10/10 朵清心"` | Runtime | 正常结束并输出账单与拾取统计 |
| `ASK_BGI` | `ASK_BGI path="qingxin_liyue.json"` | Optional Bridge | *（可选）* 互斥交接给 BetterGI JS Bridge 执行长程路线 |

### 3.3 并发闭环与人类抢占时序

```mermaid
sequenceDiagram
    participant C as CaptureThread (30-60Hz)
    participant S1 as S1Perception (10-15Hz)
    participant S2 as S2StreamWorker (0.5-2Hz)
    participant S0 as S0Servo (60Hz)
    participant H as HumanOverrideHook

    C->>S1: 推送最新 FramePacket (ts=1.00)
    S1->>S1: YOLO + Depth + RapidOCR 更新 WorldState
    S1->>S0: MotionIntent (epoch=7, APPROACH "清心")
    S0->>S0: 60Hz 平滑鼠标伺服 + 移动 + 精准按 F

    par 异步大脑推理（不阻塞 S0/S1）
        C->>S2: 帧变化触发 3帧滑窗 + WorldState
        S2-->>S0: 返回旧指令 (epoch=7, base_ts=0.40)
    and 人类突然插话或动鼠标
        H->>S0: 检测到物理鼠标移动 (无 dwExtraInfo 魔数)
        H->>S0: epoch_id 递增为 8, 清空 S0 目标队列并松键
        H->>S2: 注入人类接管事件与新语音/文字提示
    end

    Note over S0: 收到 epoch=7 的在途旧指令 -> 校验失败，100% 丢弃
    S2->>S1: 新指令 (epoch=8, NAV bias=left)
    S1->>S0: 刷新 MotionIntent (epoch=8)
```

### 3.4 典型场景端到端数据流（采集 10 朵清心 + 中途卡石 + 人类插话）
1. **任务启动**：用户输入“收集 10 朵清心”。S2 调用只读材料点位库查出庆云顶/绝云间 3 个高密度锚点，输出 `KEY m` → `UI_CLICK "庆云顶锚点"` → `UI_CLICK "传送"`。
2. **落地跑图**：`CaptureThread` 持续推送 `1280×720` 帧；S1 识别到传送加载结束，S2 下发 `NAV bearing=45 sprint=1 ttl=4.0`。S0 以 60Hz 驱动平滑视角转向（由自标定 `yaw_gain` 闭环维持）+ 持续按住 `W`。
3. **遇到岩石与人类纠偏**：`DepthAnything V2 Small` 发现中央扇区深度骤降、左侧更开阔；同时用户在 HUD 文本框打字/语音说“往左边绕”。`HumanOverride` 或 Barge-in 将 `epoch_id` 递增、立刻写入新偏好 `bias=left`，在途旧指令作废，角色无停顿左偏绕过。
4. **视觉锁定与拾取确认**：YOLO/开词汇检测框出白色“清心”，S2 或 S1 切换为 `APPROACH target="清心" action=pickup`；S0 将目标像素伺服到屏幕中心偏下并走近；`RapidOCR` 读到右侧 `F` 交互列表中出现“清心”才精准触发 `F`，并在拾取浮字出现后将 `collected_count` +1（**彻底替代 blind `scan_and_collect_nearby`**）。
5. **周期性记忆压缩**：每 30 秒或完成一个点位，S2 把已访问点位、卡死坐标和当前数量压成 2~3 句摘要写入工作记忆，丢弃旧视觉帧，防止上下文膨胀。

---

## 4. 双轨流式输入与数据飞轮前置设计（本地优先验证 → 云端升级）

为了让项目**在 RTX 4070 Ti (12GB) 上零成本先跑稳第一阶段，同时未来按需无缝升级云端**，系统采用 **“Track A 准流式 + 数据飞轮前置”** 路线（**数据飞轮与 Track B 真流式完全解耦**）：

| 特性 | Track A：REST 准流式（Phase 1 默认） | Track B：原生全双工真流式（M9-Cloud 可选） |
| :--- | :--- | :--- |
| **对接接口** | **本地 `ollama` (`qwen3-vl:4b`，Phase 1 第一验证后端，纯文本 `CompactDSL` 无 Tool Schema)**；跑稳后切火山方舟 `Doubao-Seed-Lite`（关 thinking） | `Gemini Multimodal Live API` / `OpenAI Realtime API` / `火山引擎 veRTC 实时多模态` |
| **传输协议** | 异步 HTTP 长连接（非阻塞后台 Worker） | WebSocket / WebRTC 持久全双工通道（视频流 + Opus 音频流） |
| **输入形态** | 本地模式：`640×360` 单帧 + 结构化 `WorldState` 摘要（剥离 `<think>`）；云端模式：**变化门控 + 2 帧滚动缩略图 (`320×180`) + 1 帧当前高清图 (`960×540`) + `WorldState` 摘要** | 连续 1~5 FPS 帧增量推流，服务端维持有状态 **Paged KV-Cache** |
| **硬件适配性** | **完美适配单卡 4070 Ti (12GB)**；云端模式 0 显存占用 | **不适配单卡 4070 Ti 本地部署**（多帧 KV-Cache + ViT 会挤爆显存，且小尺寸 2B/4B 模型无原生全双工能力），仅作云端可选扩展 |
| **过期与打断** | 本地 `epoch_id` + `base_frame_ts` 校验，100% 丢弃已过期在途 HTTP 响应 | 原生支持 Barge-in 与 `<noop>` 主动触发 |
| **典型端到端延迟** | 本地 4B 纯文本 `0.5 ~ 2.0 s` / 云端 `Doubao-Seed-Lite` `0.6 ~ 1.4 s` | `0.25 ~ 0.6 s` |

### 4.1 前置 S1 数据飞轮（跳过真流式，直接提升本地 S1）
- **M5 前置埋点**：`EventFlywheelRecorder` 平时仅在内存环形缓冲保留最近 5 秒画面与动作，仅在 `HUMAN_OVERRIDE`（人类接管救场，核心 DAgger 样本）、`STUCK_OR_FALL`（卡死/掉崖/复苏弹窗）、`PICKUP_MISS`（靠近未检出或未拾取）、`LOW_CONF_DET`（灰区置信度） 4 类事件触发时异步落盘切片。
- **M6 飞轮第 1 阶**：难例切片经伪标注后在 4070 Ti 上离线微调 `YOLO11n`（5~10 分钟），导出 FP16 提升特产/掉落物/怪物识别。
- **M7 飞轮第 2 阶**：用 `STUCK_OR_FALL` 与 `HUMAN_OVERRIDE` 切片校准 `DepthAnything V2 Small` 的 **左/中/右/脚底悬崖 4 扇区**阈值与 `RapidOCR` 原神词典。
- **M8-Local 飞轮第 3 阶**：累积 30~60 分钟人类接管切片后，关掉游戏离线微调 `10M~30M` Goal-Conditioned ACT 策略头（在线推理仅占 `~0.5~1.0 GB` / `<15ms`）。

---

## 5. RTX 4070 Ti (12GB) 资源、延迟与费用预算

### 5.1 显存与算力分配表

| 组件 | 运行设备 | 预计显存 | 目标频率 | 备注 |
| :--- | :--- | :--- | :--- | :--- |
| 《原神》`1280×720` 中低画质 | GPU | ~2.8 ~ 3.2 GB | 30~60 Hz | 本地开 4B VLM 时建议锁 30fps |
| Windows DWM 桌面 | GPU | ~0.8 GB | - | 系统常态 |
| `YOLO11n` / 轻量检测（FP16） | GPU | ~0.4 GB | 15 Hz | 掉落物、特产、宝箱、怪物 |
| `Depth Anything V2 Small`（FP16） | GPU | ~0.4 ~ 0.5 GB | 10~15 Hz | 25M 参数，左/中/右/脚底悬崖 4 扇区深度 |
| `RapidOCR`（ONNX） | CPU | 0 GB | 5 Hz 按需 | 专读右侧 `F` 交互项、拾取弹窗、背包数 |
| *（M8-Local 在线推理）* `ACT Policy Head` | GPU | ~0.5 ~ 1.0 GB | 10~15 Hz | 复用轻量特征，推理 `<15ms`（离线微调关游戏执行） |
| **Phase 1 主验证：本地 `Ollama (qwen3-vl:4b Q4)`** | **GPU** | **~3.8 ~ 4.2 GB** | **0.5~1 Hz** | **`num_ctx: 2048` + `640×360` 单帧纯文本 DSL（无 Tool Schema）** |
| **本地全栈共存合计（含 4B VLM）** | | **~8.2 ~ 9.1 GB / 12 GB** | | **留有 ~3 GB 缓冲，显存看门狗 `<1.5 GB` 自动降频** |
| **毕业模式：云端 `Doubao-Seed-Lite`（关思考）** | **云端** | **0 GB** | **0.5~2 Hz** | 仅剩 `~4.4 ~ 5.5 GB / 12 GB`，`>6 GB` 余量 |

### 5.2 端到端成本估算（对比 v2.0）
- **Phase 1 验证期（本地 `ollama` `qwen3-vl:4b`）**：**¥0.00 / 小时**（纯电费）。
- **Track A 毕业期（火山方舟 `Doubao-Seed-Lite` 关思考）**：由于静止帧跳过、历史帧压缩为 `320×180`、输出从 ~120 tokens JSON 压至 ~10 tokens 单行 DSL，单次输出费用降低约 **85%**，单小时高频大世界采集预计 **¥0.3 ~ ¥0.6**（显著低于 v2.0 高频重试）。
- **Track B 真流式（Live API）**：按音视频时长计费，具体视平台实时定价与 1~2 FPS 帧率控制而定。

---

## 6. 核心验收指标（KPIs）

| 指标 | v2.0 现状 | v3.0 目标 | 验证方式 |
| :--- | :--- | :--- | :--- |
| 人类物理抢占响应延迟 | 无物理抢占（仅 `F12`） | **`< 30 ms`** | `HumanOverrideHook` 单测 + 实机挪鼠抓包日志 |
| 过期在途指令拦截率 | 0%（同步阻塞） | **`100%`** | 模拟慢响应 + `epoch_id` 变更断言丢弃计数 |
| `F` 交互拾取准确率 | 盲按 `F`（无确认） | **≥ 90%（OCR 确认目标名）** | 采集实测日志中 `pickup_confirmed` 与背包增量比对 |
| 3D 水平转向误差 | 固定 `8.5` 系数（漂移大） | **单步 `< 5°`（闭环标定）** | `calibrate-mouse` 实机自动标定报告 |
| 卡死自主脱困率 | 仅单步 `space` 或换锚点 | **≥ 80% 地形障碍 5s 内绕开** | 山地/树林障碍测试集统计 |
| 单小时云端成本（Track A） | ~¥0.8~¥2.0（易卡死空烧） | **`≤ ¥0.6 / 小时`** | `trace.jsonl` 与 `CostTracker` 账单 |
