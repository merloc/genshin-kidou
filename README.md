# genshin-kidou

> 原神 AI 代打 / 刷材料助手（类 Skydive 体验版 · 三层“大脑 + 中脑 + 小脑”架构）

本项目是一个面向个人体验与实用“刷材料”场景的纯视觉、非侵入式《原神》AI 助手（不读内存、不注入 DLL），核心覆盖：
1. **清理体力**：自动刷秘境（天赋书 / 武器素材 / 圣遗物）、地脉花 / 世界 Boss；
2. **大世界刷材料**：利用冒险之证讨伐追踪刷怪物材料（如丘丘人面具），结合路线录制回放 + VLM 视觉精定位摘取区域特产（如清心）；
3. **顺路彩蛋**：战后顺手开解锁宝箱、跑图顺路检测小地图神瞳白星。

支持通过统一 OpenAI 兼容接口一键切换 **火山方舟**、**OpenCode** 与 **本地 RTX 4070 Ti（Ollama `qwen3-vl:4b`）**。

## 文档
- 完整架构设计、4070 Ti 本地显存评估、API 成本精算与分阶段路线图见：[DESIGN_PLAN.md](./DESIGN_PLAN.md)

## 快速开始（Milestone 1 底座自检）

```powershell
# 1. 复制环境变量模板并填入你的火山方舟或 OpenCode API Key（.env 已被 .gitignore 忽略）
Copy-Item .env.example .env

# 2. 检查环境、权限、原神窗口与后端配置
.\.venv\Scripts\python.exe -m src.main check-env

# 3. 测试截屏（未开原神可加 --fullscreen；输出 0~1000 网格校准图与小地图裁切至 logs/）
.\.venv\Scripts\python.exe -m src.main test-capture --fullscreen

# 4. 测试硬件扫描码键鼠驱动与 F12 急停（先演练 --dry-run，实机操作原神请用管理员 PowerShell）
.\.venv\Scripts\python.exe -m src.main test-input --dry-run

# 5. 测试大模型视觉理解、Tool Calling 与费用估算（--backend 可切 volcengine / opencode / ollama）
.\.venv\Scripts\python.exe -m src.main test-brain --backend volcengine --fullscreen

# 6. 查看本地战斗小脑配队配置（可在 src/combat/profiles/ 自定义你的 4 人队）
.\.venv\Scripts\python.exe -m src.main list-profiles

# 7. 单独演练本地战斗小脑（零 Token；去掉 --dry-run 前请用管理员 PowerShell）
.\.venv\Scripts\python.exe -m src.main test-combat --profile nahida_hyperbloom --duration 6 --dry-run

# 8. 启动 P0-1 自动刷秘境材料闭环（支持 --runs / --resin / --profile / --max-cost）
.\.venv\Scripts\python.exe -m src.main domain-farm --runs 4 --resin condensed_first --profile default --max-cost 1.0

# 9. 测试左上角小地图视觉感知（玩家朝向、黄色讨伐追踪标、神瞳白星）
.\.venv\Scripts\python.exe -m src.main test-minimap --fullscreen

# 10. 启动 P0-2a 大世界讨伐追踪刷怪物材料（含自动战斗、捡掉落、顺手开箱）
.\.venv\Scripts\python.exe -m src.main world-hunt --monster 丘丘人 --camps 5 --profile default --max-cost 1.0

# 11. 录制与回放 P0-2b 大世界特产路线（默认零 Token；加 --with-vlm 启用 AI 护航）
.\.venv\Scripts\python.exe -m src.main list-routes
.\.venv\Scripts\python.exe -m src.main record-route --name qingxin_1 --material 清心 --teleport-hint "庆云顶锚点"
.\.venv\Scripts\python.exe -m src.main run-route --route qingxin_sample --dry-run --fullscreen

# 12. 置顶透明 HUD 悬浮窗演示（任意任务命令也可追加 --hud 开启类 Skydive 思考悬浮窗）
.\.venv\Scripts\python.exe -m src.main test-hud --duration 3.0
.\.venv\Scripts\python.exe -m src.main test-hud --headless --duration 0.4 --no-beep

# 13. 多后端同画面基准对比 & 4070 Ti 本地 Ollama 就绪诊断（输出 report.json / report.md 至 logs/）
.\.venv\Scripts\python.exe -m src.main benchmark-backends --synthetic
.\.venv\Scripts\python.exe -m src.main benchmark-backends --backends volcengine,opencode,ollama --fullscreen --rounds 2
```

## 状态
- [x] **v0.1**：完成技术方案 v2.0 与仓库初始化
- [x] **Milestone 1**：`dxcam` 截屏 + 管理员 `SendInput` 硬件扫描码驱动 + `F12` 急停 + 统一 VLM 接入层与 CLI 自检
- [x] **Milestone 2**：P0-1 秘境自动刷材料闭环（本地战斗小脑 + 3 套配队 + 跳过加载帧 + 预算熔断 + 费用账单）
- [x] **Milestone 3**：P0-2 大世界讨伐追踪 + 特产路线录制与 AI 护航回放（小地图中脑导航 + 神瞳白星顺路提醒 + 战后顺手开箱）
- [x] **Milestone 4**：本地 4070 Ti 显存/Ollama 就绪诊断与多后端对比基准工具 + 置顶透明点击穿透 HUD 悬浮窗（`--hud` / `test-hud` / `benchmark-backends`）
