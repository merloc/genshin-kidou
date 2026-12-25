# Genshin Kidou v3.0 实机验证报告：问题诊断与解决方案

> **验证日期**：2026-12-26  
> **对应提交**：`bdaba27`（剥离 S2 业务状态机 + 启用完整神经 S1）、`f784a97`（模型缓存迁至 `E:\ai_cache\` NVMe + 输出实时 DepthV2 扇区）  
> **硬件环境**：`RTX 4070 Ti (12282 MiB)` + Windows 11 + 1280×720 窗口化《原神》+ `E:` NVMe (`Fanxiang S790 1TB`) + `F:` HDD (`WDC WD43PURZ-74BWPY0 4TB`)  
> **关联文档**：[ARCHITECTURE_V3.md](./ARCHITECTURE_V3.md) ｜ [MIGRATION_PLAN_V3.md](./MIGRATION_PLAN_V3.md)

---

## 1. 本轮改造与实机验证概览

本轮完成了架构纠偏与 S1 神经感知补全：

1. **剥离 S2 业务状态机，回归纯 VLM 范式（`bdaba27`）**
   - 删除 `src/s2/skills.py`（616 行 `V3SkillExecutor`）与 `tests/test_v3_skills.py`。
   - 从 `src/s2/quasi_stream.py` 移除 `fast_policy`、`on_skill`、`extra_state_provider`；从 `src/s2/protocol.py` 移除 `TRACK`/`TELEPORT`/`REVIVE`（保留 `LOOT` 纯视觉伺服原语）；恢复 `src/brain/prompts.py` 通用 `STREAM_S2_DSL_PROMPT`。
   - **完整保留 4 项底层控制/感知修复**：校准后的 `minimap_roi: [0.025, 0.004, 0.150, 0.226]`、`detect_camera_cone_heading()` + FOV 冲淡近距标检测、战斗原地点击 + 连击脉冲、`NAV` 先转向再冲刺 + 敌血条 X 轴锁敌 + 半透明血条防误判阵亡。
2. **补全 S1 神经感知四大件**
   - **Depth Anything V2 Small (FP16 CUDA)**：`src/s1/depth.py` 改用 `AutoImageProcessor` + `AutoModelForDepthEstimation`，修正视差→通行度符号反转并加入第三人称角色剪影掩码。
   - **YOLO-World (FP16 CUDA)**：`src/s1/detector.py` 接入 `yolov8s-worldv2.pt`（+ `openai-clip 1.0.1`），新增 HUD/小地图/自身角色过滤与 `set_dynamic_classes()`；`src/s1/visual_servo.py` 支持无红血条时锁敌检测框。
   - **VLM Semantic Grounding**：`src/s1/grounding.py` 新增 `parse_grounding_xy()`、`build_vlm_grounder()`（支持 `volcengine_ui_tars` / `ollama` / `opencode` 及云端异常熔断回退本地 Ollama）与 `last_source` 追踪。
   - **RapidOCR (CPU)**：`src/s1/ocr.py` 维持 0 GB 显存节流读取右侧 `[F]` 交互列表与左侧拾取浮字。
3. **模型缓存迁移至 NVMe（`f784a97`）**
   - 全部模型权重迁至 `E:\ai_cache\`，删除 `F:\codex cli\genshin\.cache` pip `.whl` 残留。
4. **单元测试与安全验收**
   - 携带真实 `torch 2.6.0+cu124`、`transformers 5.27.1`、`ultralytics 8.4.257` 运行 `pytest -q` → **`75 passed`**。
   - 每轮实机结束自动检测大世界并发送 `ESC` 暂停保护，两轮结束后全队均为 **`4/4` 存活**。

---

## 2. 两轮纯 VLM + 完整神经 S1 实机对比

> 测试条件：无 `fast_policy` 状态机，目标均为 `刷取1个深渊法师营地的材料(地脉的旧枝/枯叶/新芽)`，上限 `90s / 40 步`。第 1 轮从七天神像南侧（背对深渊法师）出发；第 2 轮从第 1 轮终点北侧岩石旁出发（小地图南缘均可见深渊法师圆标）。

| 指标 | 第 1 轮：本地 `ollama:qwen3-vl:4b` + 神经 S1 | 第 2 轮：云端 `volcengine:doubao-seed-2-1-lite` + 神经 S1 |
| :--- | :--- | :--- |
| **运行日志目录** | `logs/agent_20261226_001357` | `logs/agent_20261226_001510` |
| **总耗时 / 步数** | `58.59s` / `40` 步 | `89.03s` / `40` 步 |
| **单步推理延迟** | 首步 `8.96s`，后续热推理 **`0.47~1.03s`** | `1.15~3.27s`（均约 **`1.7s`**） |
| **S1 实时帧率 (`s1_fps`)** | **`5.4 Hz`**（与 Ollama 共享 GPU） | **`8.7 Hz`**（S2 不占本地 GPU） |
| **运行期显存占用 / 余量** | `7439 / 12282 MiB`（剩 **`4558 MiB`**） | `7414 / 12282 MiB`（剩 **`4583 MiB`**） |
| **单轮成本** | **`¥0.0000`** | `¥0.1922`（约 `¥0.0048/步`） |
| **40 步指令分布** | `UI_CLICK "冒险之证讨伐标签"` ×15（幻觉）、`APPROACH→STEER` ×14、`KEY f` ×11（空按）、**`NAV` ×0、`COMBAT` ×0** | **`NAV` ×29、`STEER` ×6、`COMBAT` ×4、`APPROACH→STEER` ×1**，`UI_CLICK` ×0、`KEY f` ×0 |
| **截图视觉行为核验** | 原地打转并误点屏幕，从南向偏转至北侧岩石旁停滞 | 首步识别左侧岩石并 `NAV bearing=10 bias=right`，随后迅速掉头至 `184°~191°` 跨越草地与河流抵达营地上方山坡 |
| **DepthV2 实时读数** | `C=0.46~0.78, cliff=0.76~0.88`（稳定无误判） | `C=0.40~0.86, cliff=0.57~0.90`（稳定无误判） |
| **YOLO-World 检测 (`dets`)** | 全程 `0` | 全程 `0` |
| **Flywheel 切片 / 拾取 / 血量** | `14` / `0` / `4/4` 存活 | `21` / `0` / `4/4` 存活（`11559/18899`） |

**核心结论**：
- `qwen3-vl:4b`（关思考）在 `485ms` 内能精准胜任 **S1 低频 UI Grounding**（实测无静态锚点下命中 `追踪按钮 -> (757, 779)`、`传送按钮 -> (900, 929)`），但**无法胜任纯 VLM 自由驱动的 S2 大脑**。
- `volcengine:doubao-seed-2-1-lite-260915`（关思考）能稳定胜任 **S2 语义大脑**：零幻觉、正确理解 3D 地形与小地图方位角、释放本地 GPU 令 `s1_fps` 提升至 `8.7 Hz`。

---

## 3. 硬件、存储与本地模型容量评估

### 3.1 磁盘介质与缓存布局
| 盘符 | 物理盘型号 | 介质 | 迁移后剩余空间 | 用途建议 |
| :--- | :--- | :--- | :--- | :--- |
| `C:` | `INTEL SSDPEKKW512G8` | SSD | `12.65 GB` | 系统盘（偏紧，严禁落 AI 缓存） |
| `E:` | `Fanxiang S790 1TB` | **NVMe SSD** | `483.69 GB` | **模型与推理缓存 `E:\ai_cache\`（`456.9 MB`）** |
| `F:` | `WDC WD43PURZ-74BWPY0` | HDD（4TB 紫盘） | `1855.74 GB` | 已删除 `.cache` 释放约 **`2.8 GB`**；冷启动 `YOLO-World` 从 `85.0s` 降至 **`1.7s`** |

### 3.2 RTX 4070 Ti (12GB) 本地模型选型结论
- **`qwen3-vl:4b`（当前）**：驻留约 `3.6 GB` 显存，与原神 + S1 全套共存总占 `~7.4~7.8 GB`，留有 **`4.1~4.5 GB`** 安全余量。
- **`qwen3-vl:4b-instruct`（可选小升级）**：同样 `~3.6 GB` 显存，针对非思考直出模式对齐，无需 empty-think prefill 技巧，指令遵循更稳，但仍受限于 4B 参数上限。
- **`qwen3-vl:8b`（不建议与神经 S1 同跑）**：`Q4_K_M` 权重约 `6.2 GB`，加上 ViT 与 KV Cache 需 `7.0~8.0 GB`；叠加原神 + DWM（`3.0~3.5 GB`）和神经 S1（`1.1~1.2 GB`）后总需 **`11.1~12.7 GB / 12.0 GB`**，极易触发层卸载（延迟暴跌至 `4~10s`）或触发 `VramWatchdog` 禁用 YOLO、甚至导致原神 OOM。

---

## 4. 本轮暴露的问题、根因与解决方案

| 优先级 | 问题现象 | 根因分析 | 解决方案 |
| :--- | :--- | :--- | :--- |
| **P0** | 本地 `qwen3-vl:4b` 纯 VLM 模式下 40 步 0 次 `NAV`/`COMBAT`，反复幻觉输出 `UI_CLICK "冒险之证讨伐标签"` 和空按 `KEY f` | 4B 零思考模型注意力过度依赖提示词里的字面示例，缺乏跨字段联合判断（如 `screen=overworld` 与 `F=[]` 约束） | 1. 切换云端 **`volcengine:doubao-seed-2-1-lite`** 作为默认 S2 大脑，本地 `ollama` 退居 S1 Grounding / 离线调试后端。<br>2. 精简 `STREAM_S2_DSL_PROMPT`，移除容易诱发复读的硬编码中文按钮示例，改为仅在 `screen!=overworld` 时允许 `UI_CLICK`。 |
| **P0** | 两轮实机 `YOLO-World` 全程 `dets=0`，大脑看不到近处怪物与掉落物 | 零样本 `yolov8s-worldv2.pt` 对 `"enemy"/"monster"/"abyss mage"` 得分接近 0；离线探测 `conf=0.05` 时对原神角色与水深渊法师均以 **`"person"`** 命中（如 `after.jpg` 中水深渊法师 `[429,177,558,338]` 置信度 `0.338`），但 `config.yaml` 未包含 `"person"` | 1. **短期**：在 `config.yaml` 的 `detector_classes` 临时加入 `"person"`（并下调 `detector_conf` 至 `0.28`），同时在 `src/s1/detector.py` 新增右侧队伍头像栏过滤（`cx > 890 and 220 <= cy <= 560`）。<br>2. **中期（根本解法）**：使用已积累的 **`35` 条真实 Flywheel 切片**（`14 + 21`），经伪标注/人工微调后导出 YOLO 数据集，在 4070 Ti 上微调专属 `yolo11n.pt`（覆盖深渊法师、宝箱、掉落光柱、清心等类别）。 |
| **P1** | 云端 S2 在 `NAV` 正常跑图时每 `~1.7s` 重复下发相同 `NAV`，且在营地百米外提前下发 4 次 `COMBAT` | 1. `s2.min_interval_sec=0.8` 偏小，`NAV` TTL 未过期时仍频繁唤醒重推理，浪费约 50% 步数与费用。<br>2. S2 缺少明确的 `marker_dist` 接战提示规则。 | 1. 将 `s2.min_interval_sec` 提升至 `2.0~2.5s`（保留 `enemy_hp` / `screen_state` / 新检测框等突发事件立即唤醒），或在 `Subgoal` 为活跃 `NAV` 且无障碍/新目标时提示 S2 输出 `NOOP`。<br>2. 在 `WorldState` 摘要里明确标注 `marker_dist` 距离语义，提示仅在 `enemy_hp=True` 或 `dets` 含敌方/极近距时发 `COMBAT`。 |
| **P1** | `PickupOCR`（CPU `RapidOCR`）单次耗时 `377~767ms`，周期性拖慢 S1 循环（`s1_fps` 被压到 `5.4~8.7 Hz`） | OCR 与 DepthV2 / YOLO-World 同步串行跑在 `S1PerceptionThread` 同一主循环内，且未关闭不必要的文字方向分类器 | 将 `PickupOCR` 拆为独立低优先级异步线程（共享最新帧引用与结果原子槽），并初始化 `RapidOCR(use_cls=False)`，彻底消除 S1 抖动，目标将 `s1_fps` 提升至 **`12~15 Hz`**。 |
| **P1** | `doubao-1-5-ui-tars-250328` 返回 `HTTP 404`；`opencode (deepseek-v4.1-flash)` 返回 `HTTP 403 error code: 1010` | 火山方舟账号未开通该 UI-TARS 接入点；OpenCode 网关风控拒绝当前请求 | 已在 `src/s1/grounding.py` 落地 `_wrap_with_fallback()`（首个 HTTP 异常即熔断云端并自动回退本地 Ollama `qwen3-vl:4b`），`config.yaml` 默认 `grounding_backend: "ollama"`。 |
| **P2** | 迁移缓存后出现 `Depth` 静默回退 `cv_heuristic` 且 `YOLO-World` 触发 `ViT-B-32.pt` 重下载 | 1. `robocopy` 中断导致 HF `snapshots/.../model.safetensors` 为 0 字节，而 `blobs/` 实体完整。<br>2. PowerShell 5.1 `Set-Content -Encoding UTF8` 写入 UTF-8 BOM 导致 Ultralytics 忽略配置，且 Windows 默认读取 `AppData\Roaming\Ultralytics\settings.json`。 | 1. 已从 `blobs/` 完整恢复 `model.safetensors` 并用 Python 写入无 BOM 的 `E:\ai_cache\ultralytics\Ultralytics\settings.json`。<br>2. 在 `src/s1/detector.py` 显式同步 `YOLO_CONFIG_DIR`/`XDG_CACHE_HOME`/`TORCH_HOME` 与 `ultralytics.utils.SETTINGS`；**后续可给 `_ensure_model()` 补充加载失败日志告警**，避免静默回退掩盖配置问题。 |
| **P2** | `DepthV2` 旧版逻辑将角色披风误判为近障、悬崖符号反转 | 原始视差 `higher=closer` 被直接当可通行度，且未掩码第三人称角色列 | **已修复**（`bdaba27`）：在 `disparity_to_sectors()` 使用 `p2~p98` 归一化、排除中心角色剪影列、取脚底两侧 `flanks` 视差作为 `bottom_cliff`（实测空地 `C=0.89`, 左石 `L=0.53`, 右壁 `R=0.54`, 地面 `cliff=0.72~0.88`）。 |
| **P2** | 剥离状态机后，纯 VLM 在 `world_map` / `handbook` 等多步 UI 操作上仍需更清晰的原子原语边界 | 全靠单步 VLM 连续点击多级菜单延迟高且易受小图干扰，但把整个流程硬编码进 `fast_policy` 又会架空大脑 | 坚持 **“S2 决定何时调用，工具保持无状态”** 原则：仅当 S2 显式下发单次宏动作时才执行，**绝不引入私藏 `teleported_for_track`/`camps_cleared` 流程状态的 `fast_policy` 路由**。 |

---

## 5. 下一阶段优先实施清单

1. **云端 S2 降本提效 + `YOLO-World` 过渡可用性**：
   - 将 `active_backend` / `s2.primary_verify_backend` 调整为 `volcengine`，`grounding_backend` 保持 `ollama`；
   - `s2.min_interval_sec` 调至 `2.0s` + 优化 `STREAM_S2_DSL_PROMPT` 的 `NOOP`/`COMBAT` 触发边界；
   - `detector_classes` 加入 `"person"` 并过滤右侧队员头像栏，重跑一轮纯 VLM 深渊法师实机验收。
2. **异步化 CPU `RapidOCR`（`use_cls=False`）+ 模型加载失败告警日志**：
   - 消除 S1 循环内的 `0.4~0.7s` OCR 阻塞，将实机 `s1_fps` 推高至 `12~15 Hz`。
3. **启动 Flywheel 第 1 阶 `yolo11n.pt` 微调**：
   - 用 `logs/flywheel/` 已落盘的 `35+` 条真实切片（配合后续采集）导出 Ultralytics 数据集并训练专用检测权重，彻底替代零样本 `"person"` 过渡方案。
