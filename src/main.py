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
from src.config import AppConfig, load_config
from src.control import (
    ActionPrimitives,
    EmergencyStopTriggered,
    SafetyGuard,
    WinInputDriver,
    is_admin,
)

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
    return 0


if __name__ == "__main__":
    sys.exit(main())
