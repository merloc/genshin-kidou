"""CLI entrypoint for genshin-kidou (Milestone 1 diagnostics & future tasks)."""

from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
from pathlib import Path

import cv2
try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
except ImportError:  # pragma: no cover - optional in minimal test envs
    class Console:  # type: ignore[no-redef]
        def print(self, *args: object, **kwargs: object) -> None:
            print(*args)

    def Panel(content: object, title: str = "", **_kwargs: object) -> str:  # type: ignore[no-redef]
        return f"[{title}]\n{content}" if title else str(content)

    class Table:  # type: ignore[no-redef]
        def __init__(self, title: str = "", **_kwargs: object) -> None:
            self.title = title
            self.rows: list[tuple[object, ...]] = []

        def add_column(self, *_args: object, **_kwargs: object) -> None:
            return None

        def add_row(self, *args: object, **_kwargs: object) -> None:
            self.rows.append(args)

        def __str__(self) -> str:
            return "\n".join(" | ".join(str(c) for c in r) for r in self.rows)

from src.brain import (
    MILESTONE1_TOOLS,
    VLMBrainClient,
    build_synthetic_benchmark_frame,
    probe_nvidia_gpu,
    probe_ollama,
    run_backend_benchmark,
)
from src.brain.prompts import MILESTONE1_DIAGNOSTIC_PROMPT
from src.capture.screen import (
    ScreenCapturer,
    WindowRect,
    crop_minimap,
    draw_coord_grid,
    find_game_window,
    focus_game_window,
    get_primary_monitor_rect,
)
from src.combat import CombatRunner, list_combat_profiles
from src.config import AppConfig, DomainFarmConfig, WorldHuntConfig, load_config
from src.control import (
    ActionPrimitives,
    EmergencyStopTriggered,
    SafetyGuard,
    WinInputDriver,
    is_admin,
)
from src.nav import (
    RouteRecorder,
    RouteReplayer,
    TrackingNavigator,
    annotate_minimap,
    detect_oculus_star,
    detect_player_heading,
    detect_yellow_tracking_marker,
    list_routes,
    load_route,
)
from src.tasks import DomainFarmTask, MaterialRouteTask, WorldHuntTask
from src.ui import HudEventBridge, HudOverlay

console = Console()


def cmd_check_env(cfg: AppConfig) -> int:
    table = Table(title="genshin-kidou 环境与配置自检 (Milestone 1)")
    table.add_column("检查项", style="cyan")
    table.add_column("状态", style="bold")
    table.add_column("说明")

    admin_ok = is_admin()
    table.add_row(
        "Windows 管理员权限",
        "[green]OK[/green]" if admin_ok else "[yellow]未提权[/yellow]",
        "可向原神发送按键" if admin_ok else "实操原神前请用“管理员身份”启动终端",
    )

    capturer = ScreenCapturer(cfg.game)
    dxcam_ok = capturer._camera is not None
    table.add_row(
        "DXGI 截屏 (dxcam)",
        "[green]可用[/green]" if dxcam_ok else "[yellow]降级 MSS[/yellow]",
        "高速硬件抓帧" if dxcam_ok else "将自动使用 MSS 截屏兜底",
    )

    win = capturer.find_window()
    table.add_row(
        "原神游戏窗口",
        "[green]已找到[/green]" if win else "[yellow]未运行[/yellow]",
        f"{win.title} ({win.width}x{win.height} @ {win.left},{win.top})"
        if win
        else f"未检测到标题包含 {cfg.game.window_titles} 的可见窗口",
    )

    for name, b in cfg.backends.items():
        has_key = bool(b.resolve_api_key())
        marker = " [当前激活]" if name == cfg.active_backend else ""
        table.add_row(
            f"后端: {name}{marker}",
            "[green]Key 就绪[/green]" if has_key else "[red]缺少 Key[/red]",
            f"model={b.resolve_model()} | env={b.api_key_env} | url={b.base_url}",
        )

    gpu = probe_nvidia_gpu()
    if gpu is not None:
        gpu_ok, gpu_msg = gpu.assess_qwen3_vl_4b()
        table.add_row(
            "显卡与显存 (4070 Ti 本地评估)",
            "[green]显存充足[/green]" if gpu_ok else "[yellow]需腾显存[/yellow]",
            f"{gpu.name} ({gpu.free_mib}/{gpu.total_mib} MiB 空闲) — {gpu_msg}",
        )
    else:
        table.add_row(
            "显卡与显存 (4070 Ti 本地评估)",
            "[yellow]未检测到[/yellow]",
            "未能通过 nvidia-smi 查询 GPU 显存",
        )

    ollama_cfg = cfg.backends.get("ollama")
    if ollama_cfg is not None:
        ol = probe_ollama(ollama_cfg.base_url, ollama_cfg.resolve_model())
        ol_status = (
            "[green]已就绪[/green]"
            if ol.target_model_ready
            else ("[yellow]缺模型[/yellow]" if ol.service_running else "[yellow]未安装/未启动[/yellow]")
        )
        table.add_row("本地 Ollama 服务", ol_status, ol.install_hint)

    console.print(table)
    return 0


def cmd_test_capture(cfg: AppConfig, fullscreen: bool) -> int:
    capturer = ScreenCapturer(cfg.game)
    frame = capturer.capture_game(fallback_fullscreen=fullscreen)

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = cfg.logs_path / f"capture_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_path = out_dir / "target_1280x720.jpg"
    grid_path = out_dir / "grid_0_1000.jpg"
    minimap_path = out_dir / "minimap.jpg"

    grid_img = draw_coord_grid(frame.target_bgr, minimap_roi=cfg.game.minimap_roi, step=100)
    minimap_img = crop_minimap(frame.target_bgr, cfg.game.minimap_roi)

    cv2.imwrite(str(raw_path), frame.target_bgr)
    cv2.imwrite(str(grid_path), grid_img)
    cv2.imwrite(str(minimap_path), minimap_img)

    console.print(
        f"[green]截屏成功[/green] (backend={frame.backend_used}, "
        f"window={frame.window_rect.title} {frame.window_rect.width}x{frame.window_rect.height})"
    )
    console.print(f"  原图(缩放): {raw_path}")
    console.print(f"  网格校准图: {grid_path}")
    console.print(f"  小地图裁切: {minimap_path} ({minimap_img.shape[1]}x{minimap_img.shape[0]})")
    return 0


def cmd_test_input(cfg: AppConfig, dry_run: bool, skip_admin_check: bool) -> int:
    if not dry_run and not skip_admin_check and not is_admin():
        console.print(
            "[red]错误：当前终端没有管理员权限，向原神发按键会被系统拦截。[/red]\n"
            "请以管理员身份运行 PowerShell，或追加 `--dry-run` 做安全演练。"
        )
        return 1

    safety = SafetyGuard(stop_key=cfg.control.emergency_stop_key)
    driver = WinInputDriver(safety=safety, dry_run=dry_run)
    capturer = ScreenCapturer(cfg.game)
    primitives = ActionPrimitives(
        driver=driver,
        control_config=cfg.control,
        window_rect_provider=lambda: capturer.find_window() or get_primary_monitor_rect(),
    )

    safety.start_hotkey_listener()
    if not dry_run and focus_game_window(cfg.game.window_titles):
        safety.sleep(0.25)
    stop_label = cfg.control.emergency_stop_key.upper()
    mode_label = "DRY-RUN 安全演练" if dry_run else "实机键鼠输出"
    console.print(f"[bold cyan]开始键鼠驱动测试 ({mode_label})[/bold cyan] —— 随时按 [{stop_label}] 急停！")

    try:
        for sec in (3, 2, 1):
            console.print(f"  {sec} 秒后开始，请切换到原神窗口...")
            safety.sleep(1.0 if not dry_run else 0.1)

        steps = [
            ("向前走 0.6 秒", lambda: primitives.move_forward(0.6, sprint=False, spam_f=False)),
            ("视角右转 45°", lambda: primitives.turn_camera(45.0, 0.0)),
            ("视角左转 45° 复位", lambda: primitives.turn_camera(-45.0, 0.0)),
            ("按 M 打开地图", lambda: primitives.press_key("m", count=1)),
            ("等待 1.0 秒", lambda: primitives.wait_and_observe(1.0 if not dry_run else 0.1)),
            ("按 M 关闭地图", lambda: primitives.press_key("m", count=1)),
        ]
        for label, fn in steps:
            res = fn()
            console.print(f"  [green]✔[/green] {label}: {res}")
        console.print("[bold green]键鼠驱动测试完成！[/bold green]")
        return 0
    except EmergencyStopTriggered as exc:
        console.print(f"[bold yellow]已触发急停，所有按键已安全释放：{exc}[/bold yellow]")
        return 0
    finally:
        driver.release_all()
        safety.stop_hotkey_listener()


def cmd_test_brain(
    cfg: AppConfig,
    backend_name: str | None,
    fullscreen: bool,
    image_path: str | None,
    prompt: str | None,
) -> int:
    backend = cfg.get_backend(backend_name)
    console.print(
        f"[cyan]正在测试 VLM 后端[/cyan]: {backend.name} | model={backend.resolve_model()} | url={backend.base_url}"
    )

    if image_path:
        p = Path(image_path)
        frame_bgr = cv2.imread(str(p))
        if frame_bgr is None:
            raise FileNotFoundError(f"无法读取图片: {p}")
    else:
        capturer = ScreenCapturer(cfg.game)
        frame_bgr = capturer.capture_game(fallback_fullscreen=fullscreen).target_bgr

    client = VLMBrainClient(backend)
    decision = client.decide_from_frame(
        frame_bgr=frame_bgr,
        user_instruction=prompt or MILESTONE1_DIAGNOSTIC_PROMPT,
        tools=MILESTONE1_TOOLS,
        jpeg_quality=cfg.game.jpeg_quality,
        vlm_size=(cfg.game.vlm_width, cfg.game.vlm_height),
    )

    console.print("[bold green]VLM 响应成功！[/bold green]")
    console.print(f"  图片大小: {decision.image_bytes / 1024:.1f} KB")
    console.print(
        f"  耗时与成本: {decision.latency_sec:.2f}s | "
        f"in={decision.prompt_tokens:,} out={decision.completion_tokens:,} | "
        f"预估费用=¥{decision.estimated_cost_cny:.4f}"
    )
    if decision.used_json_fallback:
        console.print("  [yellow]提示：该接口触发了 JSON 回退解析模式[/yellow]")
    console.print(f"  模型文字回复:\n    {decision.content or '(无文本，仅返回工具调用)'}")
    if decision.tool_calls:
        for tc in decision.tool_calls:
            console.print(f"  [cyan]Tool Call[/cyan]: {tc.name}({tc.arguments})")
    else:
        console.print("  [yellow]未解析到 Tool Call（纯文本响应）[/yellow]")
    return 0


def cmd_list_profiles(cfg: AppConfig) -> int:
    profiles = list_combat_profiles(cfg.combat_profiles_path)
    table = Table(title=f"本地战斗小脑配队列表 ({cfg.combat_profiles_path})")
    table.add_column("名称", style="cyan")
    table.add_column("配队槽位")
    table.add_column("步骤数", justify="right")
    table.add_column("说明")

    for p in profiles:
        slots_str = " | ".join(f"{k}:{v}" for k, v in p.slots.items())
        table.add_row(p.name, slots_str or "-", str(len(p.rotation)), p.description)
    console.print(table)
    return 0


def cmd_test_combat(
    cfg: AppConfig,
    profile_name: str | None,
    duration_sec: float,
    dry_run: bool,
    skip_admin_check: bool,
) -> int:
    if not dry_run and not skip_admin_check and not is_admin():
        console.print(
            "[red]错误：当前终端没有管理员权限，向原神发按键会被系统拦截。[/red]\n"
            "请以管理员身份运行 PowerShell，或追加 `--dry-run` 做安全演练。"
        )
        return 1

    target_profile = profile_name or cfg.combat.default_profile
    safety = SafetyGuard(stop_key=cfg.control.emergency_stop_key)
    driver = WinInputDriver(safety=safety, dry_run=dry_run)
    capturer = ScreenCapturer(cfg.game)
    primitives = ActionPrimitives(
        driver=driver,
        control_config=cfg.control,
        window_rect_provider=lambda: capturer.find_window() or get_primary_monitor_rect(),
    )
    runner = CombatRunner(
        driver=driver,
        primitives=primitives,
        profiles_dir=cfg.combat_profiles_path,
    )

    safety.start_hotkey_listener()
    if not dry_run and focus_game_window(cfg.game.window_titles):
        safety.sleep(0.25)
    stop_label = cfg.control.emergency_stop_key.upper()
    mode_label = "DRY-RUN 安全演练" if dry_run else "实机键鼠输出"
    console.print(
        f"[bold cyan]战斗小脑测试 ({mode_label})[/bold cyan] | "
        f"profile={target_profile} | duration={duration_sec:.1f}s —— 随时按 [{stop_label}] 急停！"
    )

    try:
        for sec in (3, 2, 1):
            console.print(f"  {sec} 秒后开始...")
            safety.sleep(1.0 if not dry_run else 0.05)

        res = runner.run_loop(target_profile, duration_sec=duration_sec)
        console.print(
            f"[bold green]战斗小脑运行完成[/bold green]: "
            f"profile={res.profile_name} | elapsed={res.elapsed_sec:.2f}s | "
            f"cycles={res.cycles_completed} | steps={res.steps_executed}"
        )
        return 0
    except EmergencyStopTriggered as exc:
        console.print(f"[bold yellow]已触发急停，所有按键已安全释放：{exc}[/bold yellow]")
        return 0
    finally:
        driver.release_all()
        safety.stop_hotkey_listener()


def cmd_domain_farm(
    cfg: AppConfig,
    runs: int | None,
    profile_name: str | None,
    resin: str | None,
    backend_name: str | None,
    max_cost: float | None,
    dry_run: bool,
    fullscreen: bool,
    skip_admin_check: bool,
    enable_hud: bool = False,
) -> int:
    if not dry_run and not skip_admin_check and not is_admin():
        console.print(
            "[red]错误：当前终端没有管理员权限，向原神发按键会被系统拦截。[/red]\n"
            "请以管理员身份运行 PowerShell，或追加 `--dry-run` 做安全演练。"
        )
        return 1

    backend = cfg.get_backend(backend_name)
    farm_cfg = DomainFarmConfig(
        target_runs=runs if runs is not None else cfg.domain_farm.target_runs,
        resin_preference=resin or cfg.domain_farm.resin_preference,
        max_steps_per_run=cfg.domain_farm.max_steps_per_run,
        max_total_steps=cfg.domain_farm.max_total_steps,
        max_cost_cny=max_cost if max_cost is not None else cfg.domain_farm.max_cost_cny,
        save_debug_frames=cfg.domain_farm.save_debug_frames,
    )
    target_profile = profile_name or cfg.combat.default_profile

    brain_client = VLMBrainClient(backend)
    safety = SafetyGuard(stop_key=cfg.control.emergency_stop_key)
    driver = WinInputDriver(safety=safety, dry_run=dry_run)
    capturer = ScreenCapturer(cfg.game)
    rect_provider = lambda: capturer.find_window() or get_primary_monitor_rect()
    primitives = ActionPrimitives(
        driver=driver,
        control_config=cfg.control,
        window_rect_provider=rect_provider,
    )
    combat_runner = CombatRunner(
        driver=driver,
        primitives=primitives,
        profiles_dir=cfg.combat_profiles_path,
    )
    hud: HudOverlay | None = None
    if enable_hud or cfg.hud.enabled_by_default:
        hud = HudOverlay(
            hud_config=cfg.hud,
            task_title="秘境刷材料",
            backend_label=f"{backend.name}:{backend.resolve_model()}",
            stop_key=cfg.control.emergency_stop_key,
            window_rect_provider=rect_provider,
        )
    bridge = HudEventBridge(hud=hud, console_cb=lambda msg: console.print(f"  {msg}"))
    task = DomainFarmTask(
        app_config=cfg,
        farm_config=farm_cfg,
        capturer=capturer,
        primitives=primitives,
        combat_runner=combat_runner,
        brain_client=brain_client,
        combat_profile=target_profile,
        fallback_fullscreen=fullscreen,
        on_event=bridge.handle_event,
    )

    safety.start_hotkey_listener()
    stop_label = cfg.control.emergency_stop_key.upper()
    mode_label = "DRY-RUN" if dry_run else "LIVE"
    console.print(
        f"[bold cyan]启动秘境刷材料 ({mode_label})[/bold cyan] | "
        f"backend={backend.name} ({backend.resolve_model()}) | "
        f"runs={farm_cfg.target_runs} | resin={farm_cfg.resin_preference} | "
        f"profile={target_profile} | budget=¥{farm_cfg.max_cost_cny:.2f} | "
        f"急停=[{stop_label}]"
    )

    if hud is not None:
        hud.start()
        hud.update(mode_badge="RUNNING", progress=f"0/{farm_cfg.target_runs}")
    if not dry_run and focus_game_window(cfg.game.window_titles):
        safety.sleep(0.25)
    try:
        report = task.run()
    finally:
        if hud is not None:
            hud.update(mode_badge="STOPPED")
            hud.stop()
        driver.release_all()
        safety.stop_hotkey_listener()

    summary = Table(title="秘境刷材料运行报告与费用账单")
    summary.add_column("指标", style="cyan")
    summary.add_column("数值", style="bold")
    summary.add_row("完成轮数", f"{report.runs_completed} / {report.target_runs}")
    summary.add_row("总决策步数 / 跳过加载帧", f"{report.total_steps} / {report.skipped_loading_frames}")
    summary.add_row("本地战斗小脑调用", f"{report.combat_runs} 次 (共 {report.combat_total_sec:.1f}s，零 Token)")
    summary.add_row("VLM 调用与 Token", f"{report.vlm_calls} 次 | in={report.prompt_tokens:,} out={report.completion_tokens:,}")
    summary.add_row("平均延迟 / 预估费用", f"{report.avg_latency_sec:.2f}s | ¥{report.total_cost_cny:.4f}")
    summary.add_row("结束原因", report.stop_reason)
    summary.add_row("日志目录", str(report.log_dir))
    console.print(summary)
    return 0
def cmd_test_minimap(cfg: AppConfig, fullscreen: bool, image_path: str | None) -> int:
    if image_path:
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"无法读取图片: {image_path}")
        img = cv2.resize(img, (cfg.game.target_width, cfg.game.target_height))
    else:
        capturer = ScreenCapturer(cfg.game)
        img = capturer.capture_game(fallback_fullscreen=fullscreen).target_bgr

    mm = crop_minimap(img, cfg.game.minimap_roi)
    heading = detect_player_heading(mm)
    marker = detect_yellow_tracking_marker(mm)
    oculus = detect_oculus_star(mm)
    annotated = annotate_minimap(mm, heading, marker, oculus)

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = cfg.logs_path / f"minimap_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "minimap_annotated.jpg"
    cv2.imwrite(str(out_file), annotated)

    table = Table(title="小地图视觉感知测试 (Milestone 3)")
    table.add_column("指标", style="cyan")
    table.add_column("结果", style="bold")
    table.add_row("玩家箭头朝向角", f"{heading:.1f}°" if heading is not None else "未检测到")
    table.add_row(
        "黄色讨伐追踪标",
        f"方位 {marker.angle_deg:.1f}° | 距离比 {marker.norm_dist:.2f} | 面积 {marker.area:.0f}"
        if marker is not None
        else "未检测到",
    )
    table.add_row(
        "疑似神瞳白星",
        f"方位 {oculus.angle_deg:.1f}° | 距离比 {oculus.norm_dist:.2f}"
        if oculus is not None
        else "未检测到",
    )
    table.add_row("标注输出图", str(out_file))
    console.print(table)
    return 0


def cmd_world_hunt(
    cfg: AppConfig,
    monster: str | None,
    camps: int | None,
    profile_name: str | None,
    backend_name: str | None,
    max_cost: float | None,
    dry_run: bool,
    fullscreen: bool,
    skip_admin_check: bool,
    enable_hud: bool = False,
) -> int:
    if not dry_run and not skip_admin_check and not is_admin():
        console.print(
            "[red]错误：当前终端没有管理员权限，向原神发按键会被系统拦截。[/red]\n"
            "请以管理员身份运行 PowerShell，或追加 `--dry-run` 做安全演练。"
        )
        return 1

    backend = cfg.get_backend(backend_name)
    hunt_cfg = WorldHuntConfig(
        target_monster=monster or cfg.world_hunt.target_monster,
        target_camps=camps if camps is not None else cfg.world_hunt.target_camps,
        max_steps_per_camp=cfg.world_hunt.max_steps_per_camp,
        max_total_steps=cfg.world_hunt.max_total_steps,
        max_cost_cny=max_cost if max_cost is not None else cfg.world_hunt.max_cost_cny,
        save_debug_frames=cfg.world_hunt.save_debug_frames,
    )
    target_profile = profile_name or cfg.combat.default_profile

    brain_client = VLMBrainClient(backend)
    safety = SafetyGuard(stop_key=cfg.control.emergency_stop_key)
    driver = WinInputDriver(safety=safety, dry_run=dry_run)
    capturer = ScreenCapturer(cfg.game)
    rect_provider = lambda: capturer.find_window() or get_primary_monitor_rect()
    primitives = ActionPrimitives(
        driver=driver,
        control_config=cfg.control,
        window_rect_provider=rect_provider,
    )
    combat_runner = CombatRunner(
        driver=driver, primitives=primitives, profiles_dir=cfg.combat_profiles_path
    )
    hud: HudOverlay | None = None
    if enable_hud or cfg.hud.enabled_by_default:
        hud = HudOverlay(
            hud_config=cfg.hud,
            task_title=f"讨伐:{hunt_cfg.target_monster}",
            backend_label=f"{backend.name}:{backend.resolve_model()}",
            stop_key=cfg.control.emergency_stop_key,
            window_rect_provider=rect_provider,
        )
    nav_bridge = HudEventBridge(hud=hud, console_cb=lambda msg: console.print(f"    [dim]{msg}[/dim]"))
    task_bridge = HudEventBridge(hud=hud, console_cb=lambda msg: console.print(f"  {msg}"))
    navigator = TrackingNavigator(
        capturer=capturer,
        primitives=primitives,
        game_config=cfg.game,
        nav_config=cfg.navigation,
        fallback_fullscreen=fullscreen,
        on_event=nav_bridge.handle_event,
    )
    task = WorldHuntTask(
        app_config=cfg,
        hunt_config=hunt_cfg,
        capturer=capturer,
        primitives=primitives,
        combat_runner=combat_runner,
        navigator=navigator,
        brain_client=brain_client,
        combat_profile=target_profile,
        fallback_fullscreen=fullscreen,
        on_event=task_bridge.handle_event,
    )

    safety.start_hotkey_listener()
    stop_label = cfg.control.emergency_stop_key.upper()
    mode_label = "DRY-RUN" if dry_run else "LIVE"
    console.print(
        f"[bold cyan]启动大世界讨伐刷材料 ({mode_label})[/bold cyan] | "
        f"monster={hunt_cfg.target_monster} | camps={hunt_cfg.target_camps} | "
        f"backend={backend.name} | budget=¥{hunt_cfg.max_cost_cny:.2f} | 急停=[{stop_label}]"
    )
    if hud is not None:
        hud.start()
        hud.update(mode_badge="NAV", progress=f"0/{hunt_cfg.target_camps}")
    if not dry_run and focus_game_window(cfg.game.window_titles):
        safety.sleep(0.25)
    try:
        report = task.run()
    finally:
        if hud is not None:
            hud.update(mode_badge="STOPPED")
            hud.stop()
        driver.release_all()
        safety.stop_hotkey_listener()

    summary = Table(title="大世界讨伐运行报告与费用账单")
    summary.add_column("指标", style="cyan")
    summary.add_column("数值", style="bold")
    summary.add_row("目标怪物 / 完成营地", f"{report.target_monster} | {report.camps_cleared} / {report.target_camps}")
    summary.add_row("顺路开箱 / 神瞳提醒", f"{report.chests_opened} / {report.oculus_alerts}")
    summary.add_row("中脑导航 / 本地战斗", f"{report.nav_runs} 次 / {report.combat_runs} 次 ({report.combat_total_sec:.1f}s)")
    summary.add_row("VLM 调用与 Token", f"{report.vlm_calls} 次 | in={report.prompt_tokens:,} out={report.completion_tokens:,}")
    summary.add_row("平均延迟 / 预估费用", f"{report.avg_latency_sec:.2f}s | ¥{report.total_cost_cny:.4f}")
    summary.add_row("结束原因", report.stop_reason)
    summary.add_row("日志目录", str(report.log_dir))
    console.print(summary)
    return 0
def cmd_list_routes(cfg: AppConfig) -> int:
    routes = list_routes(cfg.routes_path)
    table = Table(title=f"大世界特产采集路线列表 ({cfg.routes_path})")
    table.add_column("路线名", style="cyan")
    table.add_column("材料")
    table.add_column("航点数", justify="right")
    table.add_column("传送锚点提示")
    for r in routes:
        table.add_row(r.name, r.material or "-", str(len(r.waypoints)), r.teleport_hint or "-")
    console.print(table)
    return 0


def cmd_record_route(
    cfg: AppConfig,
    name: str,
    material: str,
    teleport_hint: str,
    description: str,
    fullscreen: bool,
) -> int:
    capturer = ScreenCapturer(cfg.game)
    recorder = RouteRecorder(
        game_config=cfg.game,
        capturer=capturer,
        stop_key="f10",
        cancel_key=cfg.control.emergency_stop_key,
        fallback_fullscreen=fullscreen,
    )
    console.print(
        f"[bold cyan]开始录制路线[/bold cyan] '{name}' (材料={material}) —— "
        f"请切回原神跑一遍，按 [green]F10[/green] 保存，按 [yellow]{cfg.control.emergency_stop_key.upper()}[/yellow] 取消。"
    )
    route, saved_path = recorder.record(
        name=name,
        material=material,
        teleport_hint=teleport_hint,
        description=description,
        routes_dir=cfg.routes_path,
    )
    if saved_path is None:
        console.print("[yellow]已取消录制，未保存路线文件。[/yellow]")
        return 0
    console.print(f"[bold green]录制保存成功！[/bold green] {saved_path} (共 {len(route.waypoints)} 个航点)")
    return 0


def cmd_run_route(
    cfg: AppConfig,
    route_name: str,
    profile_name: str | None,
    backend_name: str | None,
    with_vlm: bool,
    auto_teleport: bool,
    max_cost: float,
    dry_run: bool,
    fullscreen: bool,
    skip_admin_check: bool,
    enable_hud: bool = False,
) -> int:
    if not dry_run and not skip_admin_check and not is_admin():
        console.print(
            "[red]错误：当前终端没有管理员权限，向原神发按键会被系统拦截。[/red]\n"
            "请以管理员身份运行 PowerShell，或追加 `--dry-run` 做安全演练。"
        )
        return 1

    route = load_route(route_name, cfg.routes_path)
    selected_backend = cfg.get_backend(backend_name) if with_vlm else None
    brain_client = VLMBrainClient(selected_backend) if selected_backend is not None else None
    safety = SafetyGuard(stop_key=cfg.control.emergency_stop_key)
    driver = WinInputDriver(safety=safety, dry_run=dry_run)
    capturer = ScreenCapturer(cfg.game)
    rect_provider = lambda: capturer.find_window() or get_primary_monitor_rect()
    primitives = ActionPrimitives(
        driver=driver,
        control_config=cfg.control,
        window_rect_provider=rect_provider,
    )
    combat_runner = CombatRunner(
        driver=driver, primitives=primitives, profiles_dir=cfg.combat_profiles_path
    )
    hud: HudOverlay | None = None
    if enable_hud or cfg.hud.enabled_by_default:
        backend_label = (
            f"{selected_backend.name}:{selected_backend.resolve_model()}"
            if selected_backend is not None
            else "离线零Token"
        )
        hud = HudOverlay(
            hud_config=cfg.hud,
            task_title=f"路线:{route.material or route.name}",
            backend_label=backend_label,
            stop_key=cfg.control.emergency_stop_key,
            window_rect_provider=rect_provider,
        )
    nav_bridge = HudEventBridge(hud=hud, console_cb=lambda msg: console.print(f"    [dim]{msg}[/dim]"))
    task_bridge = HudEventBridge(hud=hud, console_cb=lambda msg: console.print(f"  {msg}"))
    replayer = RouteReplayer(
        capturer=capturer,
        primitives=primitives,
        game_config=cfg.game,
        nav_config=cfg.navigation,
        fallback_fullscreen=fullscreen,
        on_event=nav_bridge.handle_event,
    )
    task = MaterialRouteTask(
        app_config=cfg,
        route=route,
        capturer=capturer,
        primitives=primitives,
        combat_runner=combat_runner,
        replayer=replayer,
        brain_client=brain_client,
        combat_profile=profile_name or cfg.combat.default_profile,
        auto_teleport=auto_teleport,
        max_cost_cny=max_cost,
        on_event=task_bridge.handle_event,
    )

    safety.start_hotkey_listener()
    mode_label = "DRY-RUN" if dry_run else "LIVE"
    escort_label = "VLM 护航" if with_vlm else "纯本地零 Token"
    console.print(
        f"[bold cyan]回放特产路线 ({mode_label} | {escort_label})[/bold cyan] | "
        f"route={route.name} ({route.material}, {len(route.waypoints)} 航点) | "
        f"急停=[{cfg.control.emergency_stop_key.upper()}]"
    )
    if hud is not None:
        hud.start()
        hud.update(mode_badge="NAV", progress=f"0/{len(route.waypoints)}")
    if not dry_run and focus_game_window(cfg.game.window_titles):
        safety.sleep(0.25)
    try:
        report = task.run()
    finally:
        if hud is not None:
            hud.update(mode_badge="STOPPED")
            hud.stop()
        driver.release_all()
        safety.stop_hotkey_listener()

    summary = Table(title="特产路线回放报告")
    summary.add_column("指标", style="cyan")
    summary.add_column("数值", style="bold")
    summary.add_row("路线 / 材料", f"{report.route_name} ({report.material})")
    summary.add_row("完成航点", f"{report.waypoints_completed} / {report.total_waypoints}")
    summary.add_row("中途战斗 / 脱困 / 神瞳提醒", f"{report.combats_triggered} / {report.unstuck_calls} / {report.oculus_alerts}")
    summary.add_row("VLM 调用 / 预估费用", f"{report.vlm_calls} 次 / ¥{report.total_cost_cny:.4f}")
    summary.add_row("结束原因", report.stop_reason)
    summary.add_row("日志目录", str(report.log_dir))
    console.print(summary)
    return 0


def cmd_test_hud(
    cfg: AppConfig,
    duration_sec: float,
    headless: bool,
    fullscreen: bool,
    no_beep: bool,
) -> int:
    capturer = ScreenCapturer(cfg.game)
    rect_provider = lambda: (
        get_primary_monitor_rect() if fullscreen else (capturer.find_window() or get_primary_monitor_rect())
    )
    hud_cfg = cfg.hud
    if no_beep:
        from dataclasses import replace

        hud_cfg = replace(hud_cfg, oculus_beep=False)

    safety = SafetyGuard(stop_key=cfg.control.emergency_stop_key)
    safety.start_hotkey_listener()
    step_sleep = max(0.05, float(duration_sec) / 4.0)

    hud = HudOverlay(
        hud_config=hud_cfg,
        task_title="HUD 演示模式",
        backend_label=f"{cfg.active_backend} (demo)",
        stop_key=cfg.control.emergency_stop_key,
        window_rect_provider=rect_provider,
        headless=headless,
    )
    bridge = HudEventBridge(hud=hud, console_cb=lambda msg: console.print(f"  {msg}"))
    mode_label = "HEADLESS" if headless else "GUI 置顶透明悬浮窗"
    console.print(f"[bold cyan]启动 HUD 测试 ({mode_label})[/bold cyan] | 时长={duration_sec:.1f}s")

    try:
        with hud:
            demo_events = [
                "[航点 1/3] 追踪黄色讨伐标前进中（零 Token 中脑）",
                "触发自动战斗: nahida_hyperbloom (12.0s)",
                "[R1 S2] click_ui(640, 420) -> 准备点击继续挑战 (0.72s, ¥0.0018)",
                "✨ 顺路发现疑似神瞳白星！(方位 45°, 距离比 0.62)",
            ]
            for ev in demo_events:
                safety.check_or_raise()
                bridge.handle_event(ev)
                safety.sleep(step_sleep)
            hud.update(mode_badge="STOPPED", last_action="HUD 演示完成")
            snap = hud.snapshot()
            console.print(
                f"[green]HUD 测试完成[/green] | badge={snap.mode_badge} | "
                f"progress={snap.progress} | vlm_calls={snap.vlm_calls} | "
                f"cost=¥{snap.cost_cny:.4f} | alert={'有' if snap.alert_text else '无'}"
            )
            return 0
    except EmergencyStopTriggered as exc:
        console.print(f"[bold yellow]已触发急停：{exc}[/bold yellow]")
        return 0
    finally:
        safety.stop_hotkey_listener()


def cmd_benchmark_backends(
    cfg: AppConfig,
    backends_csv: str,
    image_path: str | None,
    fullscreen: bool,
    synthetic: bool,
    rounds: int,
    prompt: str | None,
) -> int:
    backend_names = [x.strip() for x in backends_csv.split(",") if x.strip()]
    if image_path:
        p = Path(image_path)
        frame_bgr = cv2.imread(str(p))
        if frame_bgr is None:
            raise FileNotFoundError(f"无法读取图片: {p}")
        image_source = str(p)
    elif synthetic:
        frame_bgr = build_synthetic_benchmark_frame(cfg.game.target_width, cfg.game.target_height)
        image_source = f"synthetic:{cfg.game.target_width}x{cfg.game.target_height}"
    else:
        capturer = ScreenCapturer(cfg.game)
        frame = capturer.capture_game(fallback_fullscreen=fullscreen)
        frame_bgr = frame.target_bgr
        image_source = f"capture:{frame.backend_used}"

    console.print(
        f"[bold cyan]开始多后端 VLM 基准对比[/bold cyan] | "
        f"backends={backend_names} | rounds={rounds} | source={image_source}"
    )
    report = run_backend_benchmark(
        cfg=cfg,
        frame_bgr=frame_bgr,
        backend_names=backend_names,
        rounds=rounds,
        prompt=prompt,
        image_source=image_source,
    )

    table = Table(title="多后端性能与成本对比 (Milestone 4)")
    table.add_column("后端", style="cyan")
    table.add_column("模型")
    table.add_column("状态", style="bold")
    table.add_column("平均延迟", justify="right")
    table.add_column("Tool 有效率", justify="right")
    table.add_column("首工具")
    table.add_column("100次费用", justify="right")
    table.add_column("1h估算(300次)", justify="right")
    table.add_column("备注")

    for r in report.rows:
        st = (
            "[green]OK[/green]"
            if r.status == "ok"
            else ("[yellow]SKIP[/yellow]" if r.status == "skipped" else "[red]ERR[/red]")
        )
        table.add_row(
            r.backend_name,
            r.model,
            st,
            f"{r.avg_latency_sec:.2f}s" if r.status == "ok" else "-",
            f"{r.tool_valid_rate * 100:.0f}%" if r.status == "ok" else "-",
            r.first_tool or "-",
            f"¥{r.est_cost_100_calls_cny:.3f}" if r.status == "ok" else "-",
            f"¥{r.est_cost_per_hour_cny:.2f}" if r.status == "ok" else "-",
            r.note,
        )
    console.print(table)

    gpu_line = "GPU: 未检测到 nvidia-smi"
    if report.gpu is not None:
        ok, msg = report.gpu.assess_qwen3_vl_4b()
        gpu_line = (
            f"GPU: {report.gpu.name} ({report.gpu.free_mib}/{report.gpu.total_mib} MiB 空闲) | "
            f"{'可行' if ok else '注意'} — {msg}"
        )
    ol = report.ollama
    ollama_line = (
        f"Ollama: CLI={'有' if ol.cli_installed else '无'} | "
        f"服务={'运行中' if ol.service_running else '未启动'} | "
        f"模型 {ol.target_model}={'就绪' if ol.target_model_ready else '未就绪'}\n"
        f"建议: {ol.install_hint}\n"
        f"报告已保存: {report.report_dir}"
    )
    console.print(Panel(f"{gpu_line}\n{ollama_line}", title="RTX 4070 Ti 本地部署就绪诊断"))
    return 0


def cmd_calibrate_mouse(
    cfg: AppConfig,
    dry_run: bool,
    skip_admin_check: bool,
    save: bool,
) -> int:
    from src.runtime.calibration import MouseCalibrator, save_yaw_gain_to_local_config
    import numpy as np

    if not dry_run and not skip_admin_check and not is_admin():
        console.print("[bold red]错误：实机标定需要管理员权限，或使用 --dry-run。[/bold red]")
        return 1

    safety = SafetyGuard(stop_key=cfg.control.emergency_stop_key)
    driver = WinInputDriver(safety=safety, dry_run=dry_run)
    safety.start_hotkey_listener()
    try:
        if dry_run:
            heading = {"deg": 0.0}

            def _cap_mm():
                return np.zeros((160, 160, 3), dtype=np.uint8)

            def _move(dx: int, _dy: int) -> None:
                heading["deg"] = (heading["deg"] + dx / cfg.s0.yaw_gain_px_per_deg) % 360.0

            cal = MouseCalibrator(
                capture_minimap=_cap_mm,
                move_mouse_rel=_move,
                sleep_fn=lambda _s: None,
                heading_detector=lambda _img: heading["deg"],
            )
        else:
            focus_game_window(cfg.game.window_titles)
            time.sleep(0.4)
            capturer = ScreenCapturer(cfg.game, prefer_dxcam=False)
            cal = MouseCalibrator(
                capture_minimap=lambda: crop_minimap(
                    capturer.capture_game(fallback_fullscreen=False).target_bgr,
                    cfg.game.minimap_roi,
                ),
                move_mouse_rel=lambda dx, dy: driver.move_mouse_rel(dx, dy, steps=12, step_delay=0.012),
            )
        result = cal.run()
        saved_msg = ""
        if save and not dry_run:
            path = save_yaw_gain_to_local_config(cfg.project_root, result.yaw_gain_px_per_deg)
            saved_msg = f"\n已写入: {path}"
        console.print(
            Panel(
                f"yaw_gain_px_per_deg = [bold green]{result.yaw_gain_px_per_deg:.4f}[/bold green]\n"
                f"median_abs_err = {result.median_abs_err_deg:.2f}° (samples={len(result.samples)})"
                f"{saved_msg}",
                title="S0 鼠标灵敏度闭环标定结果",
            )
        )
        return 0
    finally:
        driver.release_all()
        safety.stop_hotkey_listener()


def cmd_agent(
    cfg: AppConfig,
    goal: str,
    backend_name: str | None,
    profile_name: str | None,
    max_cost: float,
    max_steps: int,
    max_duration_sec: float,
    dry_run: bool,
    fullscreen: bool,
    skip_admin_check: bool,
    enable_hud: bool,
    enable_barge_in: bool,
) -> int:
    import numpy as np
    from src.bridge.bgi_http_server import BgiBridgeServer
    from src.runtime.bus import RuntimeBus
    from src.runtime.engine import AgentRuntime
    from src.s0.capture_thread import CaptureThread, make_synthetic_captured_frame
    from src.s0.combat_stepper import CombatStepper
    from src.s0.event_recorder import EventFlywheelRecorder
    from src.s0.preemption import HumanOverrideHook
    from src.s0.servo import ServoController
    from src.s1.depth import DepthObstacleEstimator
    from src.s1.detector import TargetDetector
    from src.s1.grounding import UIGrounder, build_vlm_grounder
    from src.s1.ocr import PickupOCR
    from src.s1.perception import S1PerceptionThread
    from src.s1.visual_servo import VisualServo
    from src.s1.vram_guard import VramWatchdog
    from src.s2.knowledge import MaterialKnowledgeBase
    from src.s2.quasi_stream import QuasiStreamBrain

    if not dry_run and not skip_admin_check and not is_admin():
        console.print("[bold red]错误：v3.0 agent 实机运行需要管理员权限，或使用 --dry-run。[/bold red]")
        return 1

    target_backend_name = (backend_name or cfg.s2.primary_verify_backend or cfg.active_backend).strip()
    backend_cfg = cfg.get_backend(target_backend_name)
    bus = RuntimeBus()
    safety = SafetyGuard(stop_key=cfg.control.emergency_stop_key)
    driver = WinInputDriver(safety=safety, dry_run=dry_run)
    recorder = EventFlywheelRecorder(cfg.flywheel, project_root=cfg.project_root)

    hud: HudOverlay | None = None
    if enable_hud:
        hud = HudOverlay(
            hud_config=cfg.hud,
            task_title=f"v3 Agent · {goal[:16]}",
            backend_label=f"{backend_cfg.name}:{backend_cfg.model}",
            stop_key=cfg.control.emergency_stop_key,
            enable_barge_in=enable_barge_in,
            on_user_message=lambda msg: bus.post_user_message(msg),
        )
        hud.start()

    bridge: BgiBridgeServer | None = None
    if cfg.bgi_bridge.enabled:
        bridge = BgiBridgeServer(
            host=cfg.bgi_bridge.host,
            port=cfg.bgi_bridge.port,
            on_lock_change=lambda locked, note: bus.set_bgi_locked(locked, note),
        )
        bridge.start()

    frame_provider = None
    agent_log_dir: Path | None = None
    if dry_run:
        synth = np.full((cfg.game.target_height, cfg.game.target_width, 3), 100, dtype=np.uint8)
        frame_provider = lambda: make_synthetic_captured_frame(synth, title="DryRun")  # noqa: E731
    else:
        import datetime as _dt
        agent_log_dir = cfg.logs_path / f"agent_{_dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        agent_log_dir.mkdir(parents=True, exist_ok=True)
        focus_game_window(cfg.game.window_titles)
        time.sleep(0.4)

    cap_thread = CaptureThread(
        bus=bus,
        game_config=cfg.game,
        fps=cfg.runtime.capture_fps,
        fallback_fullscreen=fullscreen,
        frame_provider=frame_provider,
        on_frame=recorder.record_frame,
    )
    hook = HumanOverrideHook(
        bus=bus,
        safety=safety,
        mouse_preempt_px=cfg.s0.mouse_preempt_px,
        cooldown_sec=cfg.s0.override_cooldown_sec,
        enabled=cfg.s0.human_override_enabled and not dry_run,
        on_override=lambda trig, meta: recorder.trigger(trig, meta),
    )
    servo = ServoController(
        bus=bus,
        driver=driver,
        s0_config=cfg.s0,
        hz=cfg.runtime.servo_hz,
        preemption_hook=hook,
        on_action=recorder.record_intent,
    )
    stepper = CombatStepper(
        profiles_dir=cfg.combat_profiles_path,
        profile_name=profile_name or cfg.combat.default_profile,
    )
    ocr = PickupOCR(enabled=cfg.s1.enable_ocr)
    depth = DepthObstacleEstimator(
        enabled=(cfg.s1.enable_depth and not dry_run),
        model_id=cfg.s1.depth_model_id,
    )
    det_weights_cfg = Path(cfg.s1.detector_weights)
    det_weights_path = det_weights_cfg if det_weights_cfg.is_absolute() else (cfg.project_root / det_weights_cfg)
    detector = TargetDetector(
        enabled=(cfg.s1.enable_detector and not dry_run),
        weights_path=det_weights_path,
        classes=cfg.s1.detector_classes,
        conf_threshold=cfg.s1.detector_conf,
        low_conf_min=cfg.flywheel.low_conf_min,
    )
    if dry_run:
        vlm_ground_fn, vlm_ground_src = (None, "dry_run")
    else:
        vlm_ground_fn, vlm_ground_src = build_vlm_grounder(cfg)
    grounder = UIGrounder(
        templates_dir=cfg.project_root / "assets" / "templates" / "monsters",
        vlm_ground_fn=vlm_ground_fn,
        vlm_source_name=vlm_ground_src,
    )
    vram_guard = VramWatchdog(min_free_gb=cfg.s1.vram_min_free_gb)
    vram_init = vram_guard.check(force=True)
    vram_str = f"{vram_init.free_gb:.2f}GB free" if vram_init.free_gb is not None else "n/a"
    wm_policy = None
    if cfg.s1.policy_mode == "wm_bptt" and cfg.s1.wm_policy_weights:
        wp_cfg = Path(cfg.s1.wm_policy_weights)
        wp_path = wp_cfg if wp_cfg.is_absolute() else (cfg.project_root / wp_cfg)
        if wp_path.exists():
            from src.s1.wm_policy import WorldModelPolicy

            wm_policy = WorldModelPolicy.from_checkpoint(wp_path)
    console.print(
        f"[dim]S1 感知: OCR={cfg.s1.enable_ocr}(async={cfg.s1.async_ocr}) | Depth={'ON' if depth.enabled else 'OFF'}({cfg.s1.depth_model_id}) | "
        f"Detector={'ON' if detector.enabled else 'OFF'}({cfg.s1.detector_weights}) | "
        f"Grounding={vlm_ground_src} | Policy={'wm_bptt' if wm_policy is not None else 'heuristic'} | VRAM={vram_str}[/dim]"
    )
    bgi_observer = None
    bgi_progress_fn = None
    if bridge is not None:
        from src.s0.bgi_observer import BgiSidecarObserver

        bgi_observer = BgiSidecarObserver(
            recorder=recorder,
            yaw_gain_px_per_deg=cfg.s0.yaw_gain_px_per_deg,
            save_sft_frames=not dry_run,
        )
        bgi_progress_fn = bridge.get_active_progress
    s1 = S1PerceptionThread(
        bus=bus,
        game_config=cfg.game,
        servo_logic=VisualServo(combat_stepper=stepper, ocr=ocr, grounder=grounder, wm_policy=wm_policy),
        ocr=ocr,
        depth=depth,
        detector=detector,
        vram_guard=vram_guard,
        flywheel_recorder=recorder,
        hz=cfg.runtime.s1_hz,
        async_ocr=(cfg.s1.async_ocr and not dry_run),
        bgi_observer=bgi_observer,
        bgi_progress_fn=bgi_progress_fn,
    )

    milestone_snaps = {"combat": False, "pickup": 0}

    def _on_s2_cmd(cmd: Any) -> None:
        ws_now = bus.get_world_state()
        heading_s = f"{ws_now.heading_deg:.0f}°" if ws_now and ws_now.heading_deg is not None else "-"
        items_s = list(ws_now.interact_items) if ws_now else []
        scr_s = ws_now.screen_state if ws_now else "-"
        dets_s = len(ws_now.detections) if ws_now else 0
        if ws_now and ws_now.depth_sectors is not None:
            depth_s = f"(C={ws_now.depth_sectors[1]:.2f} cliff={ws_now.depth_sectors[3]:.2f})"
        else:
            depth_s = "n/a"
        console.print(
            f"[cyan][S2 E{cmd.epoch_id}][/cyan] op=[bold]{cmd.op}[/bold] raw={cmd.raw!r} "
            f"| lat={s2.last_latency_sec:.2f}s | scr={scr_s} heading={heading_s} depth={depth_s} dets={dets_s} F={items_s} | cost=¥{s2.cost_tracker.total_cost_cny:.4f}"
        )
        if cmd.op == "COMBAT":
            if agent_log_dir is not None and not milestone_snaps["combat"]:
                pkt_c = bus.get_latest_frame()
                if pkt_c is not None:
                    cv2.imwrite(str(agent_log_dir / "combat_start.jpg"), pkt_c.bgr)
                    milestone_snaps["combat"] = True
        if not dry_run and recorder.config.enabled:
            from src.s2.quasi_stream import format_world_state_summary

            pkt_s2 = bus.get_latest_frame()
            recorder.record_s2_decision(
                frame_bgr=pkt_s2.bgr if pkt_s2 is not None else None,
                state_summary=format_world_state_summary(ws_now),
                dsl_raw=cmd.raw,
                dsl_op=cmd.op,
                world_state=ws_now,
                source=f"s2:{backend_cfg.name}",
                save_frame=True,
            )
        if hud is not None:
            hud.update(mode_badge="VLM", last_action=f"{cmd.op}: {cmd.raw[:60]}")

    brain_client = None if dry_run else VLMBrainClient(backend_cfg)
    infer_fn = (lambda _imgs, _p: ("NOOP", 0, 0, 0.01)) if dry_run else None
    kb = MaterialKnowledgeBase(cfg.routes_path)
    if cfg.bgi_bridge.routes_dir:
        bgi_rdir = Path(cfg.bgi_bridge.routes_dir)
        bgi_rdir_abs = bgi_rdir if bgi_rdir.is_absolute() else (cfg.project_root / bgi_rdir)
        if bgi_rdir_abs.exists():
            kb.load_json_dir(bgi_rdir_abs)
    s2 = QuasiStreamBrain(
        bus=bus,
        s2_config=cfg.s2,
        goal_text=goal,
        backend_config=backend_cfg,
        brain_client=brain_client,
        knowledge=kb,
        max_cost_cny=max_cost,
        max_steps=max_steps,
        infer_fn=infer_fn,
        on_command=_on_s2_cmd,
        on_bgi_request=(lambda path: bool(bridge.enqueue(path))) if bridge is not None else None,
    )

    runtime = AgentRuntime(
        bus=bus,
        capture_thread=cap_thread,
        servo_controller=servo,
        preemption_hook=hook,
        flywheel_recorder=recorder,
        s1_thread=s1,
        s2_stream=s2,
        hud=hud,
    )
    safety.start_hotkey_listener()
    try:
        if agent_log_dir is not None:
            try:
                pre_cap = ScreenCapturer(cfg.game, prefer_dxcam=False).capture_game(
                    fallback_fullscreen=fullscreen
                )
                cv2.imwrite(str(agent_log_dir / "before.jpg"), pre_cap.target_bgr)
            except Exception:
                pass
        mid_saved = {"done": False}
        t_live_start = time.monotonic()

        def _stop_and_mid() -> bool:
            if agent_log_dir is not None and not mid_saved["done"] and (time.monotonic() - t_live_start) >= (max_duration_sec * 0.5):
                pkt_m = bus.get_latest_frame()
                if pkt_m is not None:
                    cv2.imwrite(str(agent_log_dir / "mid.jpg"), pkt_m.bgr)
                    mid_saved["done"] = True
            if agent_log_dir is not None and bus.pickup_count > milestone_snaps["pickup"]:
                milestone_snaps["pickup"] = bus.pickup_count
                pkt_p = bus.get_latest_frame()
                if pkt_p is not None:
                    cv2.imwrite(str(agent_log_dir / f"pickup_{bus.pickup_count:02d}.jpg"), pkt_p.bgr)
            return safety.stop_event.is_set()

        summary = runtime.run_until_done(
            max_duration_sec=max_duration_sec,
            stop_check=_stop_and_mid,
        )
        if agent_log_dir is not None:
            pkt_a = bus.get_latest_frame()
            if pkt_a is not None:
                cv2.imwrite(str(agent_log_dir / "after.jpg"), pkt_a.bgr)
        log_line = f"\nlogs={agent_log_dir}" if agent_log_dir is not None else ""
        console.print(
            Panel(
                f"backend={backend_cfg.name}:{backend_cfg.model} | reason={summary.stop_reason}\n"
                f"elapsed={summary.elapsed_sec:.2f}s | epoch={summary.final_epoch} | "
                f"dropped_stale={summary.dropped_stale_count} | preempts={summary.preempt_count}\n"
                f"pickups={summary.pickup_count} | flywheel_clips={summary.flywheel_clips_saved} | "
                f"s1_fps={bus.s1_fps:.1f} | cost=¥{s2.cost_tracker.total_cost_cny:.4f}{log_line}",
                title="v3.0 Agent 运行摘要",
            )
        )
        return 0
    finally:
        driver.release_all()
        safety.stop_hotkey_listener()
        if bridge is not None:
            bridge.stop()
        if hud is not None:
            hud.stop()


def cmd_bgi_bridge(cfg: AppConfig, host: str | None, port: int | None) -> int:
    from src.bridge.bgi_http_server import BgiBridgeServer

    server = BgiBridgeServer(
        host=host or cfg.bgi_bridge.host,
        port=port or cfg.bgi_bridge.port,
    )
    server.start()
    console.print(
        f"[bold green]BetterGI Bridge 已启动[/bold green]: http://{server.host}:{server.port} (Ctrl+C 停止)"
    )
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
    return 0


def cmd_bgi_import_routes(cfg: AppConfig, src_dir: str) -> int:
    from src.bridge.bgi_assets import scan_bgi_routes_dir

    target = Path(src_dir)
    if not target.exists():
        console.print(f"[bold red]目录不存在: {target}[/bold red]")
        return 1
    summaries = scan_bgi_routes_dir(target)
    table = Table(title=f"BetterGI 路线库扫描 ({len(summaries)} 条)")
    table.add_column("材料")
    table.add_column("路线名称")
    table.add_column("点位数")
    table.add_column("推荐锚点")
    table.add_column("地形标签")
    for s in summaries[:40]:
        table.add_row(
            s.material,
            s.name,
            str(s.target_count or s.waypoint_count),
            s.recommended_anchor or "-",
            ",".join(s.terrain_tags) or "-",
        )
    console.print(table)
    return 0


def cmd_bgi_import_combat(
    cfg: AppConfig,
    src_file: str,
    profile_name: str,
    out_dir: str | None,
) -> int:
    from src.bridge.bgi_assets import convert_bgi_combat_script, export_combat_profile_yaml

    src_path = Path(src_file)
    if not src_path.is_file():
        console.print(f"[bold red]文件不存在: {src_path}[/bold red]")
        return 1
    text = src_path.read_text(encoding="utf-8")
    profile = convert_bgi_combat_script(text, profile_name=profile_name)
    target_dir = Path(out_dir) if out_dir else cfg.combat_profiles_path
    out_path = export_combat_profile_yaml(profile, target_dir / f"{profile.name}.yaml")
    console.print(
        Panel(
            f"profile={profile.name} | slots={profile.slots} | steps={len(profile.rotation)}\n已导出: {out_path}",
            title="BetterGI 战斗宏导入完成",
        )
    )
    return 0


def cmd_bgi_observe(
    cfg: AppConfig,
    duration_sec: float,
    dry_run: bool,
    fullscreen: bool,
    enable_depth: bool = True,
    enable_ocr: bool = True,
    bridge_url: str = "",
    simulate_low_graphics: bool = False,
    s2_size: str = "",
) -> int:
    import json as _json
    import urllib.request as _urllib_req
    import numpy as np
    from dataclasses import replace as _replace
    from src.nav.minimap import (
        detect_player_heading,
        detect_yellow_tracking_marker,
        minimap_displacement_score,
    )
    from src.nav.screen_state import classify_hunt_screen, is_gliding_or_climbing, is_stamina_low
    from src.runtime.types import FramePacket, WorldState
    from src.s0.bgi_observer import BgiSidecarObserver, InputSnapshot
    from src.s0.capture_thread import make_synthetic_captured_frame
    from src.s0.event_recorder import EventFlywheelRecorder
    from src.s1.depth import DepthObstacleEstimator
    from src.s1.ocr import AsyncOCRWorker, PickupOCR
    from src.tasks.domain_detectors import find_enemy_hp_center_x_norm

    fw_cfg = cfg.flywheel
    if simulate_low_graphics:
        fw_cfg = _replace(fw_cfg, simulate_low_graphics=True)
    if s2_size.strip() and "x" in s2_size.lower():
        try:
            sw, sh = [int(p.strip()) for p in s2_size.lower().split("x", 1)]
            if sw > 0 and sh > 0:
                fw_cfg = _replace(fw_cfg, s2_frame_size=(sw, sh))
        except ValueError:
            pass

    recorder = EventFlywheelRecorder(fw_cfg, project_root=cfg.project_root)
    probe = (lambda: InputSnapshot(move_y=1.0, sprint=True)) if dry_run else None
    observer = BgiSidecarObserver(
        recorder=recorder,
        input_probe_fn=probe,
        yaw_gain_px_per_deg=cfg.s0.yaw_gain_px_per_deg,
        save_sft_frames=not dry_run,
    )
    capturer = None if dry_run else ScreenCapturer(cfg.game, prefer_dxcam=False)
    depth = DepthObstacleEstimator(
        enabled=(not dry_run and cfg.s1.enable_depth and enable_depth),
        model_id=cfg.s1.depth_model_id,
    )
    ocr_enabled = (not dry_run and cfg.s1.enable_ocr and enable_ocr)
    ocr_worker = AsyncOCRWorker(PickupOCR(enabled=ocr_enabled)) if ocr_enabled else None
    if ocr_worker is not None:
        ocr_worker.start()

    status_url = f"{bridge_url.strip().rstrip('/')}/status" if bridge_url.strip() else ""
    prev_mm: np.ndarray | None = None
    logged_win_info = False
    deadline = time.monotonic() + max(0.2, float(duration_sec))
    tick = 0
    try:
        while time.monotonic() < deadline:
            t0 = time.monotonic()
            tick += 1
            if dry_run:
                bgr = np.full((cfg.game.target_height, cfg.game.target_width, 3), 100, dtype=np.uint8)
                cap = make_synthetic_captured_frame(bgr, title="BgiObserveDryRun")
                ws = WorldState(ts_mono=t0, epoch_id=1, screen_state="overworld", heading_deg=0.0, marker_norm_dist=0.5)
                prog = None
            else:
                assert capturer is not None
                cap = capturer.capture_game(fallback_fullscreen=fullscreen)
                if not logged_win_info:
                    logged_win_info = True
                    ww, wh = cap.window_rect.width, cap.window_rect.height
                    console.print(
                        f"[dim]bgi-observe 源窗口: {ww}x{wh} -> 感知 {cfg.game.target_width}x{cfg.game.target_height} "
                        f"-> S2存盘 {fw_cfg.s2_frame_size[0]}x{fw_cfg.s2_frame_size[1]} "
                        f"(low_gfx_sim={fw_cfg.simulate_low_graphics})[/dim]"
                    )
                    if wh > 0 and abs((ww / wh) - (16.0 / 9.0)) > 0.03:
                        console.print(
                            f"[yellow]警告：当前窗口比例 ({ww}x{wh}) 非标准 16:9，UI/小地图归一化坐标可能出现偏移！[/yellow]"
                        )
                bgr = cap.target_bgr
                mm = crop_minimap(bgr, cfg.game.minimap_roi)
                scr = classify_hunt_screen(bgr)
                in_ow = (scr == "overworld")
                marker = detect_yellow_tracking_marker(mm) if in_ow else None
                stuck_score = 0.0
                if prev_mm is not None and in_ow:
                    disp = minimap_displacement_score(prev_mm, mm)
                    stuck_score = max(0.0, min(1.0, 1.0 - (disp / 4.0)))
                prev_mm = mm if in_ow else None

                enemy_x = find_enemy_hp_center_x_norm(bgr) if in_ow else None
                sectors = depth.estimate_sectors(bgr) if (in_ow and depth.enabled) else None
                interact_items: tuple[str, ...] = ()
                pickup_toasts: tuple[str, ...] = ()
                if ocr_worker is not None and in_ow:
                    if tick % 5 == 1:
                        ocr_worker.submit(bgr, ts_mono=t0)
                    interact_items, pickup_toasts, _ = ocr_worker.latest()

                ws = WorldState(
                    ts_mono=t0,
                    epoch_id=1,
                    screen_state=scr,
                    in_loading=(scr == "loading"),
                    heading_deg=detect_player_heading(mm) if in_ow else None,
                    depth_sectors=sectors,
                    interact_items=interact_items,
                    pickup_toasts=pickup_toasts,
                    enemy_hp_present=(enemy_x is not None),
                    enemy_hp_x_norm=enemy_x,
                    stuck_score=round(stuck_score, 3),
                    marker_angle_deg=marker.angle_deg if marker is not None else None,
                    marker_norm_dist=marker.norm_dist if marker is not None else None,
                    marker_elev=marker.elevation if marker is not None else "unknown",
                    gliding=is_gliding_or_climbing(bgr) if in_ow else False,
                    stamina_low=is_stamina_low(bgr) if in_ow else False,
                )
                prog = None
                if status_url:
                    try:
                        with _urllib_req.urlopen(status_url, timeout=0.1) as resp:
                            st_data = _json.loads(resp.read().decode("utf-8"))
                        if isinstance(st_data.get("progress"), dict):
                            prog = st_data["progress"]
                    except Exception:
                        prog = None

            pkt = FramePacket(frame_id=tick, ts_mono=t0, bgr=bgr, window_rect=cap.window_rect)
            observer.step_once(pkt, ws, bgi_progress=prog, now_mono=t0)
            rem = 0.1 - (time.monotonic() - t0)
            if rem > 0:
                time.sleep(0.01 if dry_run else rem)
    except KeyboardInterrupt:
        pass
    finally:
        if ocr_worker is not None:
            ocr_worker.stop()
    console.print(
        Panel(
            f"transitions={observer.transitions_recorded} | sft_samples={observer.sft_recorded}\n"
            f"depth={'ON' if depth.enabled else 'OFF'} | ocr={'ON' if ocr_enabled else 'OFF'}\n"
            f"output_dir={recorder.output_dir}",
            title="BetterGI 只读旁路采集完成",
        )
    )
    return 0


def cmd_flywheel_export(
    cfg: AppConfig,
    clips_dir: str | None,
    out_dir: str,
    classes_csv: str,
) -> int:
    from src.s1.flywheel_tools import export_yolo_dataset, summarize_clips

    cdir = Path(clips_dir) if clips_dir else (cfg.project_root / cfg.flywheel.output_dir)
    odir = Path(out_dir)
    classes = [x.strip() for x in classes_csv.split(",") if x.strip()]
    summ = summarize_clips(cdir)
    yaml_path = export_yolo_dataset(cdir, odir, class_names=classes or None)
    console.print(
        Panel(
            f"clips={summ['total_clips']} frames={summ['total_frames']} by_trigger={summ['by_trigger']}\n"
            f"YOLO data.yaml: {yaml_path}",
            title="S1 数据飞轮导出完成",
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kidou", description="genshin-kidou CLI")
    parser.add_argument("--config", default=None, help="config.yaml 路径（默认当前目录）")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check-env", help="检查管理员权限、截屏能力、原神窗口与各后端配置")

    p_cap = sub.add_parser("test-capture", help="截屏测试并输出 0~1000 网格校准图与小地图裁切")
    p_cap.add_argument("--fullscreen", action="store_true", help="未启动原神时回退截取主屏幕")

    p_inp = sub.add_parser("test-input", help="硬件扫描码键鼠驱动与 F12 急停测试")
    p_inp.add_argument("--dry-run", action="store_true", help="仅打印演练日志，不发送真实键鼠事件")
    p_inp.add_argument("--skip-admin-check", action="store_true", help="跳过管理员权限拦截（调试用）")

    p_brain = sub.add_parser("test-brain", help="测试 VLM 视觉模型连通性、Tool Calling 与费用估算")
    p_brain.add_argument("--backend", default=None, help="指定后端: volcengine | opencode | ollama")
    p_brain.add_argument("--fullscreen", action="store_true", help="未启动原神时回退截取主屏幕")
    p_brain.add_argument("--image", default=None, help="直接指定本地图片文件代替实时截屏")
    p_brain.add_argument("--prompt", default=None, help="自定义测试指令")

    sub.add_parser("list-profiles", help="列出所有本地战斗小脑配队配置")

    p_combat = sub.add_parser("test-combat", help="单独测试本地战斗小脑连招循环")
    p_combat.add_argument("--profile", default=None, help="配队配置名（默认读取 config.yaml）")
    p_combat.add_argument("--duration", type=float, default=6.0, help="持续秒数（默认 6.0）")
    p_combat.add_argument("--dry-run", action="store_true", help="仅演练不发送真实键鼠")
    p_combat.add_argument("--skip-admin-check", action="store_true", help="跳过管理员权限拦截")

    p_farm = sub.add_parser("domain-farm", help="P0-1 自动刷秘境材料闭环（含实时费用账单与预算熔断）")
    p_farm.add_argument("--runs", type=int, default=None, help="目标刷本轮数")
    p_farm.add_argument("--profile", default=None, help="本地战斗小脑配队名")
    p_farm.add_argument(
        "--resin",
        choices=["condensed_first", "original_only", "condensed_only"],
        default=None,
        help="树脂使用策略",
    )
    p_farm.add_argument("--backend", default=None, help="VLM 后端: volcengine | opencode | ollama")
    p_farm.add_argument("--max-cost", type=float, default=None, help="预算熔断上限（人民币）")
    p_farm.add_argument("--dry-run", action="store_true", help="仅演练不发送真实键鼠")
    p_farm.add_argument("--fullscreen", action="store_true", help="未启动原神时回退截取主屏幕")
    p_farm.add_argument("--skip-admin-check", action="store_true", help="跳过管理员权限拦截")
    p_farm.add_argument("--hud", action="store_true", help="启用置顶透明 HUD 悬浮窗")

    p_mm = sub.add_parser("test-minimap", help="测试左上角小地图朝向、黄色追踪标与神瞳白星检测")
    p_mm.add_argument("--fullscreen", action="store_true", help="未启动原神时回退截取主屏幕")
    p_mm.add_argument("--image", default=None, help="直接指定本地图片文件代替实时截屏")

    p_hunt = sub.add_parser("world-hunt", help="P0-2a 冒险之证讨伐追踪刷怪物材料（含顺路开箱）")
    p_hunt.add_argument("--monster", default=None, help="目标怪物名称（默认读取 config.yaml）")
    p_hunt.add_argument("--camps", type=int, default=None, help="目标清理营地数")
    p_hunt.add_argument("--profile", default=None, help="本地战斗小脑配队名")
    p_hunt.add_argument("--backend", default=None, help="VLM 后端: volcengine | opencode | ollama")
    p_hunt.add_argument("--max-cost", type=float, default=None, help="预算熔断上限（人民币）")
    p_hunt.add_argument("--dry-run", action="store_true", help="仅演练不发送真实键鼠")
    p_hunt.add_argument("--fullscreen", action="store_true", help="未启动原神时回退截取主屏幕")
    p_hunt.add_argument("--skip-admin-check", action="store_true", help="跳过管理员权限拦截")
    p_hunt.add_argument("--hud", action="store_true", help="启用置顶透明 HUD 悬浮窗")

    sub.add_parser("list-routes", help="列出 routes/ 下所有特产采集路线")

    p_rec = sub.add_parser("record-route", help="录制一条大世界特产采集路线（F10 结束保存，F12 取消）")
    p_rec.add_argument("--name", required=True, help="路线文件名（不含 .json）")
    p_rec.add_argument("--material", default="清心", help="目标材料名")
    p_rec.add_argument("--teleport-hint", default="", help="起点传送锚点提示")
    p_rec.add_argument("--description", default="", help="路线说明")
    p_rec.add_argument("--fullscreen", action="store_true", help="未启动原神时回退截取主屏幕")

    p_run_r = sub.add_parser("run-route", help="P0-2b 回放大世界特产采集路线（默认零 Token，可加 --with-vlm 护航）")
    p_run_r.add_argument("--route", required=True, help="路线名称或 JSON 路径")
    p_run_r.add_argument("--profile", default=None, help="中途遇怪使用的战斗配队名")
    p_run_r.add_argument("--backend", default=None, help="VLM 后端: volcengine | opencode | ollama")
    p_run_r.add_argument("--with-vlm", action="store_true", help="启用 VLM 卡墙脱困与采集点视觉定位")
    p_run_r.add_argument("--auto-teleport", action="store_true", help="回放前先由 VLM 打开地图传送至起点锚点（需 --with-vlm）")
    p_run_r.add_argument("--max-cost", type=float, default=1.0, help="VLM 护航预算熔断上限（人民币）")
    p_run_r.add_argument("--dry-run", action="store_true", help="仅演练不发送真实键鼠")
    p_run_r.add_argument("--fullscreen", action="store_true", help="未启动原神时回退截取主屏幕")
    p_run_r.add_argument("--skip-admin-check", action="store_true", help="跳过管理员权限拦截")
    p_run_r.add_argument("--hud", action="store_true", help="启用置顶透明 HUD 悬浮窗")

    p_hud = sub.add_parser("test-hud", help="演示并验证置顶透明 HUD 悬浮窗与神瞳/点击准星提示")
    p_hud.add_argument("--duration", type=float, default=3.0, help="演示持续秒数（默认 3.0）")
    p_hud.add_argument("--headless", action="store_true", help="无界面模式运行（用于自动化冒烟测试）")
    p_hud.add_argument("--fullscreen", action="store_true", help="按主屏幕尺寸定位悬浮窗")
    p_hud.add_argument("--no-beep", action="store_true", help="关闭神瞳提示音")

    p_bench = sub.add_parser("benchmark-backends", help="同画面对比火山方舟 / OpenCode / 本地 Ollama 延迟、成本与 4070 Ti 就绪状态")
    p_bench.add_argument("--backends", default="volcengine,opencode,ollama", help="逗号分隔的后端列表")
    p_bench.add_argument("--image", default=None, help="指定本地测试图片")
    p_bench.add_argument("--fullscreen", action="store_true", help="未启动原神时回退截取主屏幕")
    p_bench.add_argument("--synthetic", action="store_true", help="使用内置合成原神 UI 画面测试（无需开游戏）")
    p_bench.add_argument("--rounds", type=int, default=1, help="每个后端重复请求次数（默认 1）")
    p_bench.add_argument("--prompt", default=None, help="自定义测试指令")

    p_cal = sub.add_parser("calibrate-mouse", help="v3.0 S0 鼠标水平转向灵敏度闭环标定")
    p_cal.add_argument("--dry-run", action="store_true", help="仅模拟标定流程")
    p_cal.add_argument("--skip-admin-check", action="store_true", help="跳过管理员权限拦截")
    p_cal.add_argument("--no-save", action="store_true", help="不写入 config.local.yaml")

    p_agent = sub.add_parser("agent", help="启动 v3.0 异步 S2(准流式)+S1+S0 闭环（默认优先验证本地 ollama）")
    p_agent.add_argument("--goal", required=True, help="自然语言任务目标（如: 收集 10 朵清心）")
    p_agent.add_argument("--backend", default=None, help="S2 后端（默认读取 config.yaml s2.primary_verify_backend=ollama）")
    p_agent.add_argument("--profile", default=None, help="本地战斗配队名")
    p_agent.add_argument("--max-cost", type=float, default=2.0, help="预算上限（人民币）")
    p_agent.add_argument("--max-steps", type=int, default=80, help="最大 S2 决策步数")
    p_agent.add_argument("--max-duration", type=float, default=300.0, help="最长运行秒数")
    p_agent.add_argument("--dry-run", action="store_true", help="离线演练不发键鼠不调网络")
    p_agent.add_argument("--fullscreen", action="store_true", help="未启动原神时回退截取主屏幕")
    p_agent.add_argument("--skip-admin-check", action="store_true", help="跳过管理员权限拦截")
    p_agent.add_argument("--hud", action="store_true", help="启用 v3 置顶透明 HUD")
    p_agent.add_argument("--barge-in", action="store_true", help="在 HUD 上启用实时插话输入框")

    p_bgi = sub.add_parser("bgi-bridge", help="启动可选 BetterGI 本地 HTTP 互斥任务队列服务")
    p_bgi.add_argument("--host", default=None, help="监听地址（默认 127.0.0.1）")
    p_bgi.add_argument("--port", type=int, default=None, help="监听端口（默认 18765）")

    p_bgi_r = sub.add_parser("bgi-import-routes", help="离线扫描 BetterGI 地图追踪 JSON 路线库")
    p_bgi_r.add_argument("--src", required=True, help="BetterGI pathing 目录路径")

    p_bgi_c = sub.add_parser("bgi-import-combat", help="将 BetterGI 战斗策略脚本导入为 CombatProfile YAML")
    p_bgi_c.add_argument("--src", required=True, help="BetterGI 战斗宏脚本文件路径")
    p_bgi_c.add_argument("--name", required=True, help="导出的配队 profile 名称")
    p_bgi_c.add_argument("--out-dir", default=None, help="输出目录（默认 src/combat/profiles）")

    p_bgi_o = sub.add_parser("bgi-observe", help="只读旁路观测 BetterGI 跑图并采集 10Hz 转移与 SFT 样本")
    p_bgi_o.add_argument("--duration", type=float, default=60.0, help="采集时长（秒）")
    p_bgi_o.add_argument("--dry-run", action="store_true", help="离线演练模式")
    p_bgi_o.add_argument("--fullscreen", action="store_true", help="未找到窗口时回退全屏")
    p_bgi_o.add_argument("--no-depth", action="store_true", help="关闭 Depth Anything V2 深度估计")
    p_bgi_o.add_argument("--no-ocr", action="store_true", help="关闭异步 RapidOCR 交互/拾取识别")
    p_bgi_o.add_argument("--bridge-url", default="", help="可选 BetterGI Bridge 地址（如 http://127.0.0.1:18765）用于轮询 /status 路点进度")
    p_bgi_o.add_argument("--simulate-low-graphics", action="store_true", help="大窗口高画质采集时启用低画质退化仿真")
    p_bgi_o.add_argument("--s2-size", default="", help="覆盖 S2 存盘下采样尺寸（如 640x360）")

    p_fw = sub.add_parser("flywheel-export", help="汇总飞轮难例切片并导出 Ultralytics YOLO 数据集")
    p_fw.add_argument("--clips-dir", default=None, help="切片目录（默认 logs/flywheel）")
    p_fw.add_argument("--out-dir", default="logs/yolo_dataset", help="导出目录")
    p_fw.add_argument("--classes", default="", help="逗号分隔的类别名")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "check-env":
        return cmd_check_env(cfg)
    if args.command == "test-capture":
        return cmd_test_capture(cfg, fullscreen=args.fullscreen)
    if args.command == "test-input":
        return cmd_test_input(cfg, dry_run=args.dry_run, skip_admin_check=args.skip_admin_check)
    if args.command == "test-brain":
        return cmd_test_brain(
            cfg,
            backend_name=args.backend,
            fullscreen=args.fullscreen,
            image_path=args.image,
            prompt=args.prompt,
        )
    if args.command == "list-profiles":
        return cmd_list_profiles(cfg)
    if args.command == "test-combat":
        return cmd_test_combat(
            cfg,
            profile_name=args.profile,
            duration_sec=args.duration,
            dry_run=args.dry_run,
            skip_admin_check=args.skip_admin_check,
        )
    if args.command == "domain-farm":
        return cmd_domain_farm(
            cfg,
            runs=args.runs,
            profile_name=args.profile,
            resin=args.resin,
            backend_name=args.backend,
            max_cost=args.max_cost,
            dry_run=args.dry_run,
            fullscreen=args.fullscreen,
            skip_admin_check=args.skip_admin_check,
            enable_hud=args.hud,
        )
    if args.command == "test-minimap":
        return cmd_test_minimap(cfg, fullscreen=args.fullscreen, image_path=args.image)
    if args.command == "world-hunt":
        return cmd_world_hunt(
            cfg,
            monster=args.monster,
            camps=args.camps,
            profile_name=args.profile,
            backend_name=args.backend,
            max_cost=args.max_cost,
            dry_run=args.dry_run,
            fullscreen=args.fullscreen,
            skip_admin_check=args.skip_admin_check,
            enable_hud=args.hud,
        )
    if args.command == "list-routes":
        return cmd_list_routes(cfg)
    if args.command == "record-route":
        return cmd_record_route(
            cfg,
            name=args.name,
            material=args.material,
            teleport_hint=args.teleport_hint,
            description=args.description,
            fullscreen=args.fullscreen,
        )
    if args.command == "run-route":
        return cmd_run_route(
            cfg,
            route_name=args.route,
            profile_name=args.profile,
            backend_name=args.backend,
            with_vlm=args.with_vlm,
            auto_teleport=args.auto_teleport,
            max_cost=args.max_cost,
            dry_run=args.dry_run,
            fullscreen=args.fullscreen,
            skip_admin_check=args.skip_admin_check,
            enable_hud=args.hud,
        )
    if args.command == "test-hud":
        return cmd_test_hud(
            cfg,
            duration_sec=args.duration,
            headless=args.headless,
            fullscreen=args.fullscreen,
            no_beep=args.no_beep,
        )
    if args.command == "benchmark-backends":
        return cmd_benchmark_backends(
            cfg,
            backends_csv=args.backends,
            image_path=args.image,
            fullscreen=args.fullscreen,
            synthetic=args.synthetic,
            rounds=args.rounds,
            prompt=args.prompt,
        )
    if args.command == "calibrate-mouse":
        return cmd_calibrate_mouse(
            cfg,
            dry_run=args.dry_run,
            skip_admin_check=args.skip_admin_check,
            save=not args.no_save,
        )
    if args.command == "agent":
        return cmd_agent(
            cfg,
            goal=args.goal,
            backend_name=args.backend,
            profile_name=args.profile,
            max_cost=args.max_cost,
            max_steps=args.max_steps,
            max_duration_sec=args.max_duration,
            dry_run=args.dry_run,
            fullscreen=args.fullscreen,
            skip_admin_check=args.skip_admin_check,
            enable_hud=args.hud,
            enable_barge_in=args.barge_in,
        )
    if args.command == "bgi-bridge":
        return cmd_bgi_bridge(cfg, host=args.host, port=args.port)
    if args.command == "bgi-import-routes":
        return cmd_bgi_import_routes(cfg, src_dir=args.src)
    if args.command == "bgi-import-combat":
        return cmd_bgi_import_combat(
            cfg,
            src_file=args.src,
            profile_name=args.name,
            out_dir=args.out_dir,
        )
    if args.command == "bgi-observe":
        return cmd_bgi_observe(
            cfg,
            duration_sec=args.duration,
            dry_run=args.dry_run,
            fullscreen=args.fullscreen,
            enable_depth=not args.no_depth,
            enable_ocr=not args.no_ocr,
            bridge_url=args.bridge_url,
            simulate_low_graphics=args.simulate_low_graphics,
            s2_size=args.s2_size,
        )
    if args.command == "flywheel-export":
        return cmd_flywheel_export(
            cfg,
            clips_dir=args.clips_dir,
            out_dir=args.out_dir,
            classes_csv=args.classes,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
