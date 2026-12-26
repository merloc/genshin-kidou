# 提瓦特专精化与 BetterGI 经验复用演进方案（v3.1+ 可开发规格书）

> **文档定位**：在 `ARCHITECTURE_V3.md` 与 `V3_LIVE_VERIFICATION_REPORT.md` 实机验证基础上，沉淀可落地的完整工程规格——**“大脑常识 vs. 脊髓反射边界 + 3D 滑翔机动原语 + 提瓦特专精 S2 蒸馏 + 类 SuperMimic 轻量物理世界模型/BPTT 策略 + BetterGI 经验资产四维复用”**。  
> **适用仓库**：`genshin-kidou`（基线 `fba2cf4`）  
> **硬件约束**：单卡 `RTX 4070 Ti (12GB)` + Windows `1280×720` 16:9 窗口化《原神》  
> **安全红线**：严格坚持纯视觉截屏 + Win32 硬件扫描码键鼠模拟（非侵入式，绝不读内存、绝不注入 DLL），保留全局 `F12` 急停与 `dwExtraInfo` 人类物理抢占。

---

## 1. 背景与核心洞察：从“通用大模型硬顶”转向“提瓦特专精双引擎”

### 1.1 来自 `V3_LIVE_VERIFICATION_REPORT.md` 的实机证据
在 `bdaba27` 剥离 616 行 `V3SkillExecutor` 业务状态机、启用完整神经 S1（`DepthV2` + `YOLO-World` + `VLM Grounding` + CPU `RapidOCR`）后，两轮纯 VLM 实机对比给出了清晰的工程信号：

- **本地 `ollama:qwen3-vl:4b`（关思考）**：热推理仅 **`0.47~1.03s`**、显存 `7439 / 12282 MiB`、费用 **`¥0.0000`**，在 S1 UI Grounding 下能精准命中按钮；但在纯 VLM 自由 S2 模式下，`40` 步出现 **`NAV ×0`、`COMBAT ×0`**，反复幻觉输出 `UI_CLICK "冒险之证讨伐标签"` ×15 与空按 `KEY f` ×11。
- **云端 `volcengine:doubao-seed-2-1-lite-260915`（关思考）**：零幻觉产出 `NAV ×29`、`STEER ×6`、`COMBAT ×4`，单轮费用 **`¥0.1922`**（均延迟 `~1.7s`），释放本地 GPU 后 `s1_fps` 从 **`5.4 Hz`** 升至 **`8.7 Hz`**。

**核心判断**：`qwen3-vl:4b` 失败**不是因为玩原神需要极高智商或 4B 容量不够**，而是通用 4B 把绝大多数参数容量分配给了非提瓦特知识，导致零样本下极易被 Prompt 字面示例带偏；与此同时，即便是云端强 VLM（乃至 OpenAI Skydive 本身），在 **3D 瞬时坠崖保命** 与 **主动跨崖滑翔** 上同样存在固有短板。

### 1.2 黄金边界：大脑常识 vs. 脊髓反射

| 场景类型 | 典型示例 | 时间尺度 | 最优归属层级 | 设计理由 |
| :--- | :--- | :--- | :--- | :--- |
| **慢速、强语义、靠常识恢复** | 角色阵亡选复活食物或传七天神像、关闭未知弹窗、决定去哪刷材料、宏观绕路 | 秒级（`1~30s`） | **S2 大脑**（配合 S1 UI Grounding） | 异常与 UI 组合无穷无尽，硬编码状态机（如 `src/nav/statue_revive.py`）维护成本高，交给提瓦特专精 S2 泛化最划算 |
| **瞬时、保命级物理反射** | 临崖急刹（`DepthV2 bottom_cliff`）、意外坠落自动按 `Space` 开风之翼、低体力取消滑翔/防摔 | 毫秒级（`<150ms`） | **本地 S1 / S0 硬反射** | 连 Skydive 在云端 200~500ms 延迟下也常来不及开翼摔死；必须由零延迟本地反射兜底 |
| **立体局部运动控制** | 跨峡谷滑翔、贴着石头平滑绕行、爬矮坡借高度、贴怪追击 | 亚秒级（`10~15Hz`） | **S1 神经运动策略（Engine B）+ S0 `GLIDE` 原语** | 2D 规则难以穷举复杂 3D 地形；用 SuperMimic 思路拟合共享物理动力学后离线 BPTT 优化最稳 |

### 1.3 双引擎飞轮总体架构

```mermaid
flowchart LR
    subgraph Online["在线运行时 (1280x720 原神 + 4070 Ti)"]
        S2["S2 提瓦特专精大脑 (0.5-2Hz)"]
        S1["S1 感知 + 运动策略 (10-15Hz)"]
        S0["S0 60Hz 伺服 + GLIDE 与防摔反射"]
        Fly["Flywheel 录制器 (event_recorder.py)"]
        S2 -->|"CompactDSL (含 GLIDE)"| S1
        S1 -->|"MotionIntent"| S0
        S0 -.->|"人类抢占 / 跌落 / 卡死 / 成功切片"| Fly
        S2 -.->|"教师轨迹 (截图 + 状态 -> DSL)"| Fly
    end

    subgraph BGI["BetterGI 经验资产与数据工厂"]
        BGIRoutes["社区路线 JSON 与战斗宏"]
        BGIObs["只读旁路观测器 (bgi_observer.py)"]
        BGIRoutes -->|"离线导入"| S2
        BGIObs -->|"10Hz 物理转移 + 地形 DSL 标注"| Fly
    end

    subgraph Offline["离线提瓦特专精训练 (关游戏独享 4070 Ti)"]
        EngA["引擎 A: S2 QLoRA 蒸馏 (qwen3-vl:4b)"]
        EngB["引擎 B: 类 SuperMimic 动力学世界模型 + BPTT Policy"]
    end

    Fly -->|"筛选高质量样本 + 人工纠偏"| EngA
    Fly -->|"低维状态转移 (s_t, a_t, s_t+1)"| EngB
    EngA -->|"导出 GGUF 至 Ollama (¥0 / ~0.5s)"| S2
    EngB -->|"导出轻量 NumPy 权重 (<1ms / <50MB)"| S1
```

---

## 2. 3D 立体机动升级与 M7 收尾工程规格

### 2.1 S1 补充 3D 高程与低体力信号
在 `src/nav/minimap.py` 与 `src/nav/screen_state.py` 中新增纯视觉低开销提取，并写入 `WorldState`：
- `marker_elev: str = "unknown"`：`"above" | "level" | "below" | "unknown"`。在 `detect_monster_badge_marker` / `detect_yellow_tracking_marker` 命中的圆标正上方 `[y-r-8, y-r-1]` 与正下方 `[y+r+1, y+r+8]` 检测白色高程小三角 `▲ / ▼`（HSV `S<=75, V>=200` 且具备局部亮度对比）。
- `stamina_low: bool = False`：复用体力条区域 `[0.40h:0.62h, 0.54w:0.60w]` 检测红色闪烁警告像素（`(H<=12 or H>=170) & S>=165 & V>=150`）。
- **滑翔先验提示**：《原神》风之翼滑翔比约 `2.5~3.0`。
  - `marker_elev == "below"` 且未见低体力、前方低谷开阔 → 推荐 `GLIDE bearing=<deg> ttl=<sec>` 直飞；
  - `marker_elev == "level"` 且隔窄谷/河流 → 允许 `GLIDE` 跨越；
  - `marker_elev == "above"` → 禁止盲目跳崖，走地表绕坡或攀爬。

### 2.2 S0/S1 新增自带保命反射的 `GLIDE` 复合原语
在 `src/s2/protocol.py` 的 `CompactDSL` 中新增：
```text
GLIDE bearing=<0-360> ttl=<sec>
```
**S1 `VisualServo` 确定性闭环状态机**：
1. **航向对齐**：若 `abs(shortest_angle_diff(heading, bearing)) > 12°`，先小步前移（`move_y=0.25`）并快速转向，不提前跳崖；
2. **起跳冲崖**：对准后（或无航向时）**仅在本原语生效期间临时解除 `bottom_cliff` 悬崖刹车**，按住 `W` 冲刺并点按 `Space` 起跳，记录 `_glide_launch_ts`；
3. **自动开翼与重试**：离地 `0.25~1.10s` 内若 `not state.gliding`，每隔 `0.25s` 自动点按 `Space` 展开风之翼（最多重试 `3` 次）；
4. **空中稳向**：滑翔期间持续按住 `W` 并按小地图航向比例纠偏；
5. **安全着陆**：检测到 `stamina_low` 时立即点按 `X` 取消滑翔防体力耗尽；若离地飞行 `>= 0.8s` 且 `bottom_cliff >= 0.78`（贴近地面），自动左键触发下落攻击安全着陆。

**被动防摔脊髓反射**（非 `GLIDE`、非 `COMBAT`、非 `UI_CLICK` 状态下）：
当 `depth_sectors[3] < 0.12`（脚底悬空）且 `depth_sectors[1] > 0.65`（前方开阔）且 `not state.gliding` 连续 `>= 2` 拍（冷却 `0.6s`），立即发射 `MotionIntent(source="safety", move_y=0.4, tap_keys=("space",))` 并触发 `STUCK_OR_FALL` 切片。

### 2.3 M7 收尾前置修复规格
1. **异步化 CPU `RapidOCR(use_cls=False)`**：在 `src/s1/ocr.py` 新增单槽最新帧 `AsyncOCRWorker` 守护线程，消除同步 OCR `377~767ms` 阻塞，保留 `async_ocr: bool = False` 兼容单步确定性单元测试；`config.yaml` 默认启用 `s1.async_ocr: true`。
2. **修复 `ASK_BGI` 无桥接死锁隐患（安全契约）**：
   - `src/s2/quasi_stream.py` 的 `_dispatch_command` 中，仅在 `self.on_bgi_request is not None and path` 且入队回调返回 `True` 时，才调用 `self.bus.set_bgi_locked(True, ...)`；否则记录 `ignored_bgi_disabled` 不锁总线。
   - `src/brain/prompts.py` 新增 `build_stream_s2_system_prompt(bgi_enabled: bool)`，当 `bgi_bridge.enabled=false` 时从 System Prompt 中彻底移除 `ASK_BGI` 指令行，并隐藏知识库中的 `| BGI路线:` 提示。
3. **过滤右侧队伍头像误检**：在 `src/s1/detector.py` 的 `filter_hud_and_self_boxes` 中过滤右侧队伍栏人物头像（`cx > 890 and 220 <= cy <= 560`）。
4. **S2 触发节流**：`config.yaml` 中 `s2.min_interval_sec` 调至 `2.0`，减少 `NAV` 途中冗余推理。

---

## 3. 引擎 A：S2 大脑提瓦特专精化（教师蒸馏 + `qwen3-vl:4b` QLoRA）

### 3.1 目标与原理
- **教师模型（Teacher）**：已实机验证零幻觉的云端 `volcengine:doubao-seed-2-1-lite-260915`（关思考）+ **BetterGI 地形路点自动标注** + **人类接管/Barge-in 纠偏**。
- **学生模型（Student）**：本地 `qwen3-vl:4b`（优先基座 `qwen3-vl:4b-instruct`，`~3.6 GB` 显存，非思考直出更稳定）。
- **数据落盘契约**：`EventFlywheelRecorder.record_s2_decision()` 向 `logs/flywheel/s2_decisions.jsonl` 追加记录：
  - `ts_mono`、`frame_path`（可选 JPEG）、`state_summary`、`dsl_raw`、`dsl_op`、`source`（`s2_teacher | bgi_sidecar | HUMAN_OVERRIDE`）、`interact_items`、`enemy_hp_present`、`det_labels`、`post_outcome_2s`。

### 3.2 质量筛选与导出配方（`scripts/export_s2_sft.py`）
| 样本类型 | 筛选规则 | 权重 |
| :--- | :--- | :--- |
| **`NAV` / `GLIDE` / `STEER`** | 排除 `post_outcome_2s == "fail"` 与空/未知 `op` | `1×` |
| **`COMBAT`** | 要求 `enemy_hp_present == True` 或存在敌方框，或来自 `bgi_sidecar`/`HUMAN_OVERRIDE` | `1×` |
| **`KEY f` / `LOOT`** | 仅保留 `F_items` 非空，或 `pickup_confirmed` 非空 | `1×` |
| **`UI_CLICK` / `KEY esc` / `WAIT`** | 排除 `screen_state == "loading"` | `1×` |
| **`HUMAN_OVERRIDE`** | 人工物理接管或 Barge-in 纠偏样本 | **`3×` 过采样** |

> 导出为 Qwen-VL 标准多模态对话 JSONL（`messages: [system, user(image + state_summary), assistant(dsl_raw)]`），在单卡 4070 Ti (12GB) 上关游戏运行 QLoRA（`NF4 4-bit`, `r=16, alpha=32, batch_size=1, grad_accum=8, lr=1e-4, 640×360`），合并权重导出 GGUF（`Q4_K_M`）至 Ollama `qwen3-vl-teyvat:4b`。

---

## 4. 引擎 B：S1 类 SuperMimic 提瓦特局部物理世界模型 + BPTT Policy

### 4.1 状态空间 $s_t \in \mathbb{R}^{28}$ 精确定义（纯视觉，零内存读取）
定义于 `src/world_model/features.py`（`STATE_DIM = 28`）：

| 索引区间 | 维度 | 字段含义 | 归一化范围 |
| :--- | :--- | :--- | :--- |
| `[0:6]` | `6` | 小地图目标极坐标：`marker_dist`, `sin(angle_err)`, `cos(angle_err)`, `elev_onehot(above, level, below)` | `[-1, 1]` |
| `[6:12]` | `6` | 地形与悬崖：`depth_L`, `depth_C`, `depth_R`, `bottom_cliff`, `center_depth_vel`, `stuck_score` | `[-1, 1]` |
| `[12:20]` | `8` | 自身运动与状态：`heading_sin`, `heading_cos`, `minimap_disp_norm`, `prev_yaw_rate_norm`, `gliding`, `climbing`, `stamina_ok`, `party_alive_ratio` | `[-1, 1]` |
| `[20:28]` | `8` | 目标框与环境标志：`has_det`, `det_cx_err`, `det_cy_err`, `det_area_norm`, `enemy_hp_present`, `f_item_present`, `revive_modal`, `bias_hint` | `[-1, 1]` |

### 4.2 连续松弛动作空间 $a_t \in \mathbb{R}^{6}$ 精确定义
定义于 `src/world_model/features.py`（`ACTION_DIM = 6`）：

| 索引 | 字段 | 范围 | 在线执行映射 |
| :--- | :--- | :--- | :--- |
| `0` | `move_x` | `[-1, 1]` | 左右横移（死区过滤后映射 `A/D`） |
| `1` | `move_y` | `[-1, 1]` | 前后移动（死区过滤后映射 `W/S`） |
| `2` | `yaw_rate_norm` | `[-1, 1]` | 乘以 `max_yaw_dps`（默认 `180°/s`） |
| `3` | `p_sprint` | `[0, 1]` | `> 0.5` 时置 `sprint=True` |
| `4` | `p_jump` | `[0, 1]` | `> 0.6` 时置 `jump=True` |
| `5` | `p_glide` | `[0, 1]` | `> 0.6` 时追加 `tap_keys=("space",)` |

### 4.3 5 模型 Ensemble 动力学与短时域 BPTT
```mermaid
flowchart TD
    D["实机与 BetterGI 转移数据集 (s_t, a_t, s_t+1) 约 2-5 万条 (10Hz)"] --> WM["训练 5 个残差 MLP Ensemble 世界模型 (f_theta_k)"]
    WM --> Roll["在冻结 Ensemble 内展开短时域想象 (H = 12-15 步, 1.2-1.5s)"]
    Pol["局部运动策略 pi_phi(s_t) -> a_t"] --> Roll
    Roll --> Loss["可微损失: 目标逼近 + 安全避障 + 高差滑翔奖励 - 动作平滑 - 不确定性惩罚"]
    Loss -->|"BPTT 解析梯度直接反传"| Pol
    Pol -.->|"在线推理 (NumPy <1ms): 方差超阈值自动回退 VisualServo"| OOD["WM_OOD 飞轮切片回灌"]
    OOD -.-> D
```

1. **残差 Ensemble 预测**：`s_hat_{t+1}^{(k)} = s_t + f_theta_k(s_t, a_t)`，单子网络 `3` 层 MLP（`hidden=256`, `SiLU`, `LayerNorm`），支持多步 rollout 一致性损失。
2. **不确定性惩罚**：`J(phi)` 包含 `-lambda_unc * Var_k[s_hat_{h+1}^{(k)}]`，防止策略利用模型误差漏洞（Model Exploitation）。
3. **无 PyTorch 在线推理（`src/s1/wm_policy.py`）**：离线训练完成后由 `src/world_model/train_bptt.py` 导出纯 NumPy `.npz` 权重包；线上仅用 NumPy 前向计算（`< 1ms`，`< 50 MB` 显存，不与游戏/Ollama 争抢 CUDA）。当 Ensemble 方差超过 `max_uncertainty` 时自动返回 `None`，`VisualServo` 无缝回退至启发式 `NAV` 并触发 `WM_OOD` 飞轮记录。

---

## 5. BetterGI 经验资产四维复用方案

BetterGI 社区沉淀的数千条地图追踪 JSON、战斗宏脚本与实机跑图轨迹，是解决本方案冷启动数据与提瓦特先验知识的 **¥0 加速器**。系统通过以下四个维度完成工程化复用：

```mermaid
flowchart LR
    subgraph Assets["BetterGI 社区资产"]
        PathJSON["pathing/**/*.json 路线库"]
        CombatTxt["战斗策略脚本 (.txt)"]
        BGIRun["BetterGI 实机跑图"]
    end

    subgraph Adapters["genshin-kidou 复用层"]
        Parser["src/bridge/bgi_assets.py"]
        Bridge["src/bridge/bgi_http_server.py (/progress)"]
        Observer["src/s0/bgi_observer.py (只读旁路)"]
    end

    subgraph Targets["方案消费端"]
        KB["MaterialKnowledgeBase (先验 + 路线匹配)"]
        Prof["src/combat/profiles/*.yaml"]
        EngA["引擎 A: s2_decisions.jsonl (DSL 标注)"]
        EngB["引擎 B: wm_transitions.jsonl (10Hz 转移)"]
        Hybrid["运行时混合分工 (ASK_BGI 互斥委托)"]
    end

    PathJSON --> Parser
    CombatTxt --> Parser
    Parser --> KB
    Parser --> Prof
    BGIRun --> Bridge
    BGIRun --> Observer
    Bridge -->|"/progress 路点遥测"| Observer
    Observer --> EngA
    Observer --> EngB
    KB --> Hybrid
```

### 5.1 维度一：引擎 B 的 ¥0 全自动物理数据工厂（`bgi_observer.py`）
- 启动 `kidou bgi-observe` 后，`genshin-kidou` 以**只读旁路模式**运行（零注入、零拦截，仅通过 Win32 `GetAsyncKeyState` + 光标位移增量读取 BetterGI 真实发出的操作 `a_t`）。
- 实机模式默认同步启用 `DepthV2`（4 扇区悬崖/障碍深度）、`AsyncOCRWorker`（异步 `RapidOCR` 识别 `F_items`）、`enemy_hp` 检测与小地图 `stuck_score`，可通过 `--no-depth` / `--no-ocr` 按需关闭，并支持 `--bridge-url http://127.0.0.1:18765` 可选轮询 `/status` 进度。
- 以 `10Hz` 同步采集 `WorldState` 编码后的 `s_t`、`a_t`、`s_{t+1}` 写入 `logs/flywheel/wm_transitions.jsonl`。
- 自动跳过 `in_loading` 与非 `overworld` 帧（防止传送/大地图跳变污染动力学模型）；在 `kidou agent` 委托 BetterGI 跑路线期间（`bus.bgi_locked=True`），`S1PerceptionThread` 也会自动调用 `BgiSidecarObserver` 顺手录制，解锁时自动调用 `reset_sequence()` 断开分段。
- **收益**：挂机跑 BetterGI 的蒙德平地/璃月高山/稻妻峡谷/须弥攀爬路线，零 API 成本即可收集海量含滑翔 `fly`、攀爬 `climb`、冲刺 `dash` 的真实物理转移。

### 5.2 维度二：引擎 A 的地形决策自动标注（`/progress` + 键鼠反推 `bgi_inferred`）
- **有 `/progress` 遥测时**：`bgi_waypoint_to_dsl_label()` 将 BetterGI 桥接脚本上报的当前路点状态（`wp_index`、`wp_type`、`move_mode`、`action`）与实测视觉 `WorldState` 对齐为标准单行 `CompactDSL`（`source="bgi_sidecar"`）。
- **无 `/progress` 遥测时（免改 BetterGI 直接跑）**：`infer_dsl_from_observation()` 自动根据视觉状态 + 实测键鼠动作反推 `CompactDSL`（`source="bgi_inferred"`，按 `sft_min_interval_sec=1.5s` 节流，指令类型切换时立即落盘）：
  - `enemy_hp_present` 且按下左键/`E`/`Q` → `COMBAT profile=default mode=engage ttl=8.0`；
  - `interact_items` 非空且按下 `F` → `KEY f`；
  - `gliding=True` 或临崖起跳按 `Space` → `GLIDE bearing=<deg> ttl=4.0`；
  - `move_y > 0.2` → `NAV bearing=<deg> sprint=<0|1> ttl=3.0`；
  - `abs(yaw_rate_dps) >= 35°/s` → `STEER dx=<deg> dy=0 dur=0.5`。
- **收益**：无需改动 BetterGI 脚本，挂机跑任务即可零成本同时喂饱引擎 A（`bgi_inferred` / `bgi_sidecar`）与引擎 B（10Hz 转移）。

### 5.2.1 大窗口高画质采集 → 小窗口低画质推理的 Downsampling 与域对齐
BetterGI / 人工游玩常处于 `1920×1080` / `2560×1440` 高画质大窗口，而在线 `qwen3-vl:4b` 推理为 `1280×720` 低画质下采样至 `640×360`（JPEG 75）。系统在 4 个环节统一消除域偏移：
1. **采集环缓存上限**：`EventFlywheelRecorder.record_frame()` 对超过 `1280×720` 的输入帧先用 `cv2.INTER_AREA` 压到 `1280×720` 再入内存。
2. **S2 落盘规范下采样**：`EventFlywheelRecorder.record_s2_decision()` 自动经 `downsample_for_s2()` 压至 `flywheel.s2_frame_size`（默认 `640×360`，JPEG 质量 `75`），并记录 `source_frame_size` / `saved_frame_size`；可选 `simulate_low_graphics: true`（或 `--simulate-low-graphics`）仿真低渲染倍率与轻度对比/饱和度退化。
3. **跨分辨率/DPI 偏航角对齐**：`BgiSidecarObserver` 在光标位移为 0 时自动回退到**小地图航向差分**估算 `yaw_rate_dps`，避免大窗口高 DPI 下的转向比例偏差，并在每条样本记录 `source_window_size`。
4. **导出离线增强**：`scripts/export_s2_sft.py --low-graphics-aug` 对源宽 `>= 1600px` 的高质量样本额外生成 `640×360` 低画质仿真副本。

### 5.3 维度三：离线地理知识库与战斗宏导入（`bgi_assets.py`）
- **路线解析与地形标签**：递归扫描 BetterGI `pathing/**/*.json`，自动提取 `teleport_count`、`target_count`、`recommended_anchor` 与地形标签（`高差滑翔`、`需攀爬`、`涉水`、`含战斗`、`下落防摔`），注入 `MaterialKnowledgeBase`（同时保留对旧版 `{material, teleport_hint}` JSON 的兼容）。
- **最佳路线检索**：`MaterialKnowledgeBase.find_best_bgi_route(goal_text)` 按匹配度与 `target_count` 优先挑选最成熟的 BetterGI 路线，供 `ASK_BGI` 委托。
- **战斗策略转译**：`convert_bgi_combat_script()` 将 BetterGI 配队宏（如 `纳西妲 e(hold),q; 久岐忍 e,wait(0.2); 那维莱特 charge(3.0),dash`）解析并导出为 Kidou 标准 `CombatProfile` YAML（`src/combat/profiles/*.yaml`），经 `load_combat_profile` 严格校验。

### 5.4 维度四：运行时混合分工与锁安全保障
- **成熟固定路线**：当 `bgi_bridge.enabled=true` 且知识库命中高评分路线时，S2 可下发 `ASK_BGI path="<rel_path>"`，由 `BgiBridgeServer` 队列调度 BetterGI 执行，期间 `bus.bgi_locked=True` 互斥挂起 S0 控制。
- **开放任务与异常兜底**：无现成路线、自由追怪、未知弹窗、角色阵亡/复活及卡死脱困仍由 `genshin-kidou` S2+S1/S0 接管。
- **异常不死锁**：`src/bridge/bgi_bridge.js` 使用 `try { await pathingScript.runFile(...) } catch { ... } finally { POST /complete }`，确保 BetterGI 脚本报错时必定释放 `bus.bgi_locked`。

---

## 6. 模块落地清单与 CLI 命令速查

| 阶段 | 核心目标 | 涉及新增 / 修改文件 | 状态 / 用法 |
| :--- | :--- | :--- | :--- |
| **P1：3D 立体机动与 M7 收尾** | `▲/▼` 高程、低体力检测、`GLIDE` 闭环原语、被动防摔、异步 OCR、`ASK_BGI` 锁守卫、右侧头像过滤 | `src/nav/minimap.py`, `src/nav/screen_state.py`, `src/runtime/types.py`, `src/s2/protocol.py`, `src/brain/prompts.py`, `src/s2/quasi_stream.py`, `src/s1/ocr.py`, `src/s1/perception.py`, `src/s1/detector.py`, `src/s1/visual_servo.py`, `src/config.py`, `config.yaml` | 本轮已实现（待 Windows 实机回归） |
| **BetterGI 复用层** | 路线/战斗宏离线解析、`/progress` 遥测、异常释放锁、只读旁路采集器 | `src/bridge/bgi_assets.py`, `src/bridge/bgi_http_server.py`, `src/bridge/bgi_bridge.js`, `src/s2/knowledge.py`, `src/s0/bgi_observer.py` | 本轮已实现 |
| **P2：引擎 A 数据管道** | S2 决策日志落盘、`post_outcome_2s` 质量过滤、`HUMAN_OVERRIDE` 3× 权重导出 QLoRA JSONL | `src/s0/event_recorder.py`, `scripts/export_s2_sft.py` | 导出管道已实现；4070 Ti QLoRA 训练待攒数据后运行 |
| **P3：引擎 B 世界模型骨架** | 28 维状态 / 6 维动作编码、转移数据集过滤、5 模型残差 Ensemble + 短时域 BPTT 训练脚本、纯 NumPy `<1ms` 策略与 OOD 回退 | `src/world_model/{features,dataset,dynamics,train_bptt}.py`, `src/s1/wm_policy.py` | 架构与训练/推理代码已实现；待攒转移数据后离线训练 |

### 新增 CLI 命令
```bash
# 1. 离线扫描并查看 BetterGI 路线库（材质、锚点、地形标签、采集点数量）
kidou bgi-import-routes --src path/to/bettergi/pathing

# 2. 将 BetterGI 战斗宏脚本转译为 Kidou CombatProfile YAML
kidou bgi-import-combat --src macro.txt --name my_team --out-dir src/combat/profiles

# 3. 启动只读旁路观测器（默认带 DepthV2 + 异步 OCR + 键鼠反推 DSL；大窗口高画质采集可加 --simulate-low-graphics）
kidou bgi-observe --duration 600 --dry-run
kidou bgi-observe --duration 600 --simulate-low-graphics --bridge-url http://127.0.0.1:18765

# 4. 筛选高质量 S2 决策样本，导出 Qwen3-VL QLoRA 训练集（可选低画质增强）
python scripts/export_s2_sft.py --input logs/flywheel/s2_decisions.jsonl --output logs/s2_sft.jsonl --low-graphics-aug

# 5. 在 4070 Ti（关游戏）离线训练类 SuperMimic 世界模型与 BPTT 策略并导出 NumPy 权重
python -m src.world_model.train_bptt --data logs/flywheel/wm_transitions.jsonl --out assets/models/wm_policy.npz
```

---

## 7. 量化验收指标与风控清单

| 指标 | 当前基线（`V3_LIVE_VERIFICATION_REPORT.md`） | 目标（P1~P3 完成后） |
| :--- | :--- | :--- |
| **`s1_fps` 实时感知帧率** | `5.4 ~ 8.7 Hz`（受同步 OCR 拖慢） | **`≥ 12 ~ 15 Hz`**（异步 `RapidOCR(use_cls=False)`） |
| **低差峡谷/短途跨崖绕路率** | 几乎 100% 绕地或急刹 | **`≤ 20%`**（`GLIDE` + `▲/▼` 高程落地后） |
| **意外坠崖阵亡率** | 无被动开翼反射 | **中/高崖 `≥ 95%` 自动开翼保命** |
| **本地 `4B` S2 大脑有效 `NAV/COMBAT` 率** | `0 / 40`（零样本全幻觉） | **`≥ 90%`** 对齐教师与 BetterGI 地形标注（`¥0 / 小时`） |
| **引擎 B 在线推理耗时与显存** | N/A | **`< 1 ms` / `< 50 MB`（纯 NumPy）** |
| **单卡 4070 Ti 在线总显存** | `~7.4 GB / 12 GB`（含本地 4B） | **`≤ 8.2 GB / 12 GB`**（留有 `≥ 3.8 GB` 安全余量） |

### 关键风控清单
1. **严格隔离训练与在线游戏**：引擎 A/B 训练均在关闭《原神》后执行，严禁与游戏并发抢占 12GB 显存。
2. **Ensemble 不确定性兜底**：线上若 `wm_policy.py` 检测到当前状态超出训练分布（Ensemble 方差超阈值），**自动无感降级回 `visual_servo.py` 启发式控制**，并触发 `WM_OOD` 切片入库。
3. **防止错误样本污染**：`export_s2_sft.py` 过滤 `F_items=[]` 时的误按 `KEY f`、无敌人的空 `COMBAT` 及加载帧；`load_transitions_jsonl` 过滤传送/大地图造成的巨幅状态跳变。
4. **安全回退开关**：`config.yaml` 中保留 `s1.policy_mode: "heuristic" | "wm_bptt"`、`s1.async_ocr` 与 `bgi_bridge.enabled` 开关，任意模块异常时秒级回退。
