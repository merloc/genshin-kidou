"""CLI entrypoint for genshin-kidou (Milestone 1 diagnostics & future tasks)."""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import cv2
from rich.console import Console
from rich.table import Table

from src.brain import MILESTONE1_TOOLS, VLMBrainClient
from src.brain.prompts import MILESTONE1_DIAGNOSTIC_PROMPT
from src.capture.screen import (
    ScreenCapturer,
    crop_minimap,
    draw_coord_grid,
    get_primary_monitor_rect,
)
from src.combat import CombatRunner, list_combat_profiles
from src.config import AppConfig, DomainFarmConfig, load_config
from src.control import (
    ActionPrimitives,
    EmergencyStopTriggered,
    SafetyGuard,
    WinInputDriver,
    is_admin,
)
from src.tasks import DomainFarmTask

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
    primitives = ActionPrimitives(
        driver=driver,
        control_config=cfg.control,
        window_rect_provider=lambda: capturer.find_window() or get_primary_monitor_rect(),
    )
    combat_runner = CombatRunner(
        driver=driver,
        primitives=primitives,
        profiles_dir=cfg.combat_profiles_path,
    )
    task = DomainFarmTask(
        app_config=cfg,
        farm_config=farm_cfg,
        capturer=capturer,
        primitives=primitives,
        combat_runner=combat_runner,
        brain_client=brain_client,
        combat_profile=target_profile,
        fallback_fullscreen=fullscreen,
        on_event=lambda msg: console.print(f"  {msg}"),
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

    try:
        report = task.run()
    finally:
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
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
