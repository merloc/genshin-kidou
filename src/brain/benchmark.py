"""RTX 4070 Ti local Ollama readiness checks and multi-backend VLM benchmark tool."""

from __future__ import annotations

import datetime as dt
import json
import shutil
import subprocess
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from src.brain.client import VLMBrainClient, resize_for_vlm
from src.brain.prompts import MILESTONE1_DIAGNOSTIC_PROMPT
from src.brain.tools import MILESTONE1_TOOLS
from src.config import AppConfig, BackendConfig


@dataclass(frozen=True)
class GpuStatus:
    name: str
    total_mib: int
    used_mib: int
    free_mib: int

    def assess_qwen3_vl_4b(self) -> tuple[bool, str]:
        """Assess whether GPU VRAM can comfortably host qwen3-vl:4b alongside Genshin 720p."""
        total_gb = self.total_mib / 1024.0
        free_gb = self.free_mib / 1024.0
        if self.total_mib >= 10000 and self.free_mib >= 5200:
            return (
                True,
                f"显存充足（空闲 {free_gb:.1f}/{total_gb:.1f} GB），可与原神 1280x720 低/中画质共存运行 qwen3-vl:4b",
            )
        if self.total_mib >= 10000:
            return (
                False,
                f"总显存足够（{total_gb:.1f} GB），但当前空闲仅 {free_gb:.1f} GB（建议 ≥5.2 GB，请关闭多余占显存程序）",
            )
        return (
            False,
            f"总显存仅 {total_gb:.1f} GB，低于推荐值（≥10 GB），建议优先使用火山方舟云端 API",
        )


@dataclass(frozen=True)
class OllamaStatus:
    cli_installed: bool
    service_running: bool
    available_models: list[str]
    target_model: str
    target_model_ready: bool
    install_hint: str


@dataclass(frozen=True)
class BackendBenchmarkRow:
    backend_name: str
    model: str
    status: str  # ok | skipped | error
    rounds: int
    avg_latency_sec: float
    tool_valid_rate: float
    first_tool: str
    avg_prompt_tokens: int
    avg_completion_tokens: int
    cost_per_call_cny: float
    est_cost_100_calls_cny: float
    est_cost_per_hour_cny: float
    used_json_fallback: bool
    content_preview: str
    note: str


@dataclass(frozen=True)
class BenchmarkReport:
    created_at: str
    image_source: str
    gpu: GpuStatus | None
    ollama: OllamaStatus
    rows: list[BackendBenchmarkRow]
    report_dir: Path


def parse_nvidia_smi_csv(stdout: str) -> GpuStatus | None:
    """Parse one line from `nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv,noheader,nounits`."""
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            name = parts[0]
            total_mib = int(float(parts[1]))
            used_mib = int(float(parts[2]))
            free_mib = int(float(parts[3]))
            return GpuStatus(name=name, total_mib=total_mib, used_mib=used_mib, free_mib=free_mib)
        except ValueError:
            continue
    return None


def probe_nvidia_gpu(timeout_sec: float = 5.0) -> GpuStatus | None:
    """Query the primary NVIDIA GPU via `nvidia-smi`; returns None if unavailable."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            return None
        return parse_nvidia_smi_csv(proc.stdout)
    except Exception:
        return None


def _ollama_api_root(base_url: str) -> str:
    root = base_url.strip().rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3].rstrip("/")
    return root


def probe_ollama(base_url: str, target_model: str, timeout_sec: float = 2.0) -> OllamaStatus:
    """Check whether Ollama CLI is installed, service is running, and target_model is pulled."""
    cli_installed = shutil.which("ollama") is not None
    api_root = _ollama_api_root(base_url)
    tags_url = f"{api_root}/api/tags"
    available_models: list[str] = []
    service_running = False

    try:
        with urllib.request.urlopen(tags_url, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw)
            service_running = True
            for item in data.get("models", []) or []:
                name = str(item.get("name", "")).strip()
                if name:
                    available_models.append(name)
    except Exception:
        service_running = False

    target_lower = target_model.strip().lower()
    ready = any(
        m.lower() == target_lower
        or m.lower().startswith(target_lower + ":")
        or (target_lower and target_lower in m.lower())
        for m in available_models
    )

    if ready:
        hint = "Ollama 本地服务与目标模型均已就绪"
    elif not cli_installed and not service_running:
        hint = f"未检测到 ollama。可执行: winget install Ollama.Ollama，然后 ollama pull {target_model}"
    elif not service_running:
        hint = f"Ollama 服务未启动 ({api_root})。请先运行 `ollama serve`（或打开 Ollama 桌面端），并确保已拉取 {target_model}"
    else:
        hint = f"Ollama 运行中但缺少目标模型。请执行: ollama pull {target_model}"

    return OllamaStatus(
        cli_installed=cli_installed,
        service_running=service_running,
        available_models=available_models,
        target_model=target_model,
        target_model_ready=ready,
        install_hint=hint,
    )


def build_synthetic_benchmark_frame(width: int = 1280, height: int = 720) -> np.ndarray:
    """Create a deterministic synthetic Genshin-like UI frame for offline benchmarking."""
    img = np.full((height, width, 3), (38, 42, 52), dtype=np.uint8)
    # Horizon gradient for open-world feel
    for y in range(height // 2):
        ratio = y / max(1, height // 2)
        b = int(120 - 60 * ratio)
        g = int(105 - 50 * ratio)
        r = int(85 - 38 * ratio)
        img[y, :] = (b, g, r)

    # Top-left minimap circle
    mm_cx, mm_cy, mm_r = int(width * 0.09), int(height * 0.135), int(height * 0.10)
    cv2.circle(img, (mm_cx, mm_cy), mm_r, (70, 95, 78), -1)
    cv2.circle(img, (mm_cx, mm_cy), mm_r, (220, 210, 185), 3)
    # Cyan player arrow
    pts = np.array(
        [[mm_cx, mm_cy - 14], [mm_cx - 9, mm_cy + 10], [mm_cx, mm_cy + 4], [mm_cx + 9, mm_cy + 10]],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [pts], (255, 225, 90))
    # Yellow tracking dot
    cv2.circle(img, (mm_cx + 38, mm_cy - 22), 7, (40, 215, 255), -1)

    # Center modal dialog + "Retry / Start" button
    box_x1, box_y1 = int(width * 0.30), int(height * 0.30)
    box_x2, box_y2 = int(width * 0.70), int(height * 0.68)
    cv2.rectangle(img, (box_x1, box_y1), (box_x2, box_y2), (242, 238, 228), -1)
    cv2.rectangle(img, (box_x1, box_y1), (box_x2, box_y2), (185, 165, 120), 4)
    cv2.putText(
        img,
        "Challenge Complete",
        (box_x1 + 95, box_y1 + 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (60, 56, 48),
        2,
        cv2.LINE_AA,
    )

    btn_x1, btn_y1 = int(width * 0.38), int(height * 0.50)
    btn_x2, btn_y2 = int(width * 0.62), int(height * 0.61)
    cv2.rectangle(img, (btn_x1, btn_y1), (btn_x2, btn_y2), (72, 118, 200), -1)
    cv2.rectangle(img, (btn_x1, btn_y1), (btn_x2, btn_y2), (235, 230, 215), 2)
    cv2.putText(
        img,
        "Retry / Start",
        (btn_x1 + 48, btn_y1 + 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return img


def _render_markdown_report(report: BenchmarkReport) -> str:
    lines = [
        "# genshin-kidou 后端对比基准报告",
        "",
        f"- **生成时间**：{report.created_at}",
        f"- **测试画面来源**：`{report.image_source}`",
        "",
        "## 1. RTX 4070 Ti 本地部署就绪状态",
    ]
    if report.gpu is not None:
        ok, assessment = report.gpu.assess_qwen3_vl_4b()
        lines.append(
            f"- **GPU**：{report.gpu.name}（总显存 {report.gpu.total_mib} MiB / 已用 {report.gpu.used_mib} MiB / 空闲 {report.gpu.free_mib} MiB）"
        )
        lines.append(f"- **qwen3-vl:4b 评估**：{'✅ 可行' if ok else '⚠️ 需要注意'} — {assessment}")
    else:
        lines.append("- **GPU**：未能通过 `nvidia-smi` 读取")

    ol = report.ollama
    lines.append(
        f"- **Ollama 状态**：CLI={'已安装' if ol.cli_installed else '未安装'} | "
        f"服务={'运行中' if ol.service_running else '未启动'} | "
        f"目标模型 `{ol.target_model}`={'已就绪' if ol.target_model_ready else '未就绪'}"
    )
    lines.append(f"- **提示**：{ol.install_hint}")
    lines.extend(
        [
            "",
            "## 2. 各后端性能与成本对比（每小时按 300 次调用估算）",
            "",
            "| 后端 | 模型 | 状态 | 平均延迟 | Tool 有效率 | 首工具 | in/out tokens | 单次费用 | 100次费用 | 1小时估算 | 备注 |",
            "| :--- | :--- | :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: | :--- |",
        ]
    )
    for r in report.rows:
        tok = f"{r.avg_prompt_tokens}/{r.avg_completion_tokens}" if r.status == "ok" else "-"
        lat = f"{r.avg_latency_sec:.2f}s" if r.status == "ok" else "-"
        rate = f"{r.tool_valid_rate * 100:.0f}%" if r.status == "ok" else "-"
        c1 = f"¥{r.cost_per_call_cny:.4f}" if r.status == "ok" else "-"
        c100 = f"¥{r.est_cost_100_calls_cny:.3f}" if r.status == "ok" else "-"
        chr_est = f"¥{r.est_cost_per_hour_cny:.2f}" if r.status == "ok" else "-"
        lines.append(
            f"| {r.backend_name} | `{r.model}` | {r.status} | {lat} | {rate} | `{r.first_tool or '-'}` | "
            f"{tok} | {c1} | {c100} | {chr_est} | {r.note} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_backend_benchmark(
    cfg: AppConfig,
    frame_bgr: np.ndarray,
    backend_names: list[str] | None = None,
    rounds: int = 1,
    prompt: str | None = None,
    image_source: str = "live",
    client_factory: Callable[[BackendConfig], Any] | None = None,
    ollama_probe: OllamaStatus | None = None,
    gpu_status: GpuStatus | None = None,
    output_dir: Path | None = None,
) -> BenchmarkReport:
    """Benchmark any subset of configured VLM backends on the same frame without crashing on skips/errors."""
    target_names = backend_names or ["volcengine", "opencode", "ollama"]
    rounds = max(1, int(rounds))
    instruction = prompt or MILESTONE1_DIAGNOSTIC_PROMPT
    gpu = gpu_status if gpu_status is not None else probe_nvidia_gpu()

    ollama_cfg = cfg.backends.get("ollama")
    if ollama_probe is not None:
        ollama_status = ollama_probe
    elif ollama_cfg is not None:
        ollama_status = probe_ollama(ollama_cfg.base_url, ollama_cfg.resolve_model())
    else:
        ollama_status = OllamaStatus(
            cli_installed=False,
            service_running=False,
            available_models=[],
            target_model="qwen3-vl:4b",
            target_model_ready=False,
            install_hint="config.yaml 未配置 ollama 后端",
        )

    factory = client_factory or (lambda b: VLMBrainClient(b))
    rows: list[BackendBenchmarkRow] = []

    for name in target_names:
        if name not in cfg.backends:
            rows.append(
                BackendBenchmarkRow(
                    backend_name=name,
                    model="-",
                    status="skipped",
                    rounds=0,
                    avg_latency_sec=0.0,
                    tool_valid_rate=0.0,
                    first_tool="",
                    avg_prompt_tokens=0,
                    avg_completion_tokens=0,
                    cost_per_call_cny=0.0,
                    est_cost_100_calls_cny=0.0,
                    est_cost_per_hour_cny=0.0,
                    used_json_fallback=False,
                    content_preview="",
                    note="config.yaml 中未定义该后端",
                )
            )
            continue

        bcfg = cfg.backends[name]
        model_id = bcfg.resolve_model()

        if name == "ollama" and not ollama_status.target_model_ready and client_factory is None:
            rows.append(
                BackendBenchmarkRow(
                    backend_name=name,
                    model=model_id,
                    status="skipped",
                    rounds=0,
                    avg_latency_sec=0.0,
                    tool_valid_rate=0.0,
                    first_tool="",
                    avg_prompt_tokens=0,
                    avg_completion_tokens=0,
                    cost_per_call_cny=0.0,
                    est_cost_100_calls_cny=0.0,
                    est_cost_per_hour_cny=0.0,
                    used_json_fallback=False,
                    content_preview="",
                    note=ollama_status.install_hint,
                )
            )
            continue

        if not bcfg.resolve_api_key():
            rows.append(
                BackendBenchmarkRow(
                    backend_name=name,
                    model=model_id,
                    status="skipped",
                    rounds=0,
                    avg_latency_sec=0.0,
                    tool_valid_rate=0.0,
                    first_tool="",
                    avg_prompt_tokens=0,
                    avg_completion_tokens=0,
                    cost_per_call_cny=0.0,
                    est_cost_100_calls_cny=0.0,
                    est_cost_per_hour_cny=0.0,
                    used_json_fallback=False,
                    content_preview="",
                    note=f"缺少环境变量 {bcfg.api_key_env}（请在 .env 中填入 Key）",
                )
            )
            continue

        try:
            client = factory(bcfg)
            latencies: list[float] = []
            p_tokens: list[int] = []
            c_tokens: list[int] = []
            costs: list[float] = []
            valid_tools = 0
            first_tool = ""
            used_fallback = False
            content_preview = ""

            vlm_frame = resize_for_vlm(frame_bgr, (cfg.game.vlm_width, cfg.game.vlm_height))
            for _ in range(rounds):
                decision = client.decide_from_frame(
                    frame_bgr=vlm_frame,
                    user_instruction=instruction,
                    tools=MILESTONE1_TOOLS,
                    jpeg_quality=cfg.game.jpeg_quality,
                )
                latencies.append(float(decision.latency_sec))
                p_tokens.append(int(decision.prompt_tokens))
                c_tokens.append(int(decision.completion_tokens))
                costs.append(float(decision.estimated_cost_cny))
                if decision.used_json_fallback:
                    used_fallback = True
                if decision.tool_calls:
                    valid_tools += 1
                    if not first_tool:
                        first_tool = decision.tool_calls[0].name
                if not content_preview and decision.content:
                    content_preview = decision.content[:60].replace("\n", " ")

            avg_cost = sum(costs) / len(costs)
            rows.append(
                BackendBenchmarkRow(
                    backend_name=name,
                    model=model_id,
                    status="ok",
                    rounds=rounds,
                    avg_latency_sec=sum(latencies) / len(latencies),
                    tool_valid_rate=valid_tools / rounds,
                    first_tool=first_tool,
                    avg_prompt_tokens=int(round(sum(p_tokens) / len(p_tokens))),
                    avg_completion_tokens=int(round(sum(c_tokens) / len(c_tokens))),
                    cost_per_call_cny=avg_cost,
                    est_cost_100_calls_cny=avg_cost * 100.0,
                    est_cost_per_hour_cny=avg_cost * 300.0,
                    used_json_fallback=used_fallback,
                    content_preview=content_preview,
                    note="JSON回退解析" if used_fallback else "原生Tool Call",
                )
            )
        except Exception as exc:
            rows.append(
                BackendBenchmarkRow(
                    backend_name=name,
                    model=model_id,
                    status="error",
                    rounds=0,
                    avg_latency_sec=0.0,
                    tool_valid_rate=0.0,
                    first_tool="",
                    avg_prompt_tokens=0,
                    avg_completion_tokens=0,
                    cost_per_call_cny=0.0,
                    est_cost_100_calls_cny=0.0,
                    est_cost_per_hour_cny=0.0,
                    used_json_fallback=False,
                    content_preview="",
                    note=f"调用异常: {str(exc)[:80]}",
                )
            )

    created_at = dt.datetime.now().isoformat(timespec="seconds")
    if output_dir is None:
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        report_dir = cfg.logs_path / f"benchmark_{ts}"
    else:
        report_dir = Path(output_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    report = BenchmarkReport(
        created_at=created_at,
        image_source=image_source,
        gpu=gpu,
        ollama=ollama_status,
        rows=rows,
        report_dir=report_dir,
    )

    json_payload = {
        "created_at": report.created_at,
        "image_source": report.image_source,
        "gpu": asdict(report.gpu) if report.gpu is not None else None,
        "ollama": asdict(report.ollama),
        "rows": [asdict(r) for r in report.rows],
    }
    (report_dir / "report.json").write_text(
        json.dumps(json_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (report_dir / "report.md").write_text(_render_markdown_report(report), encoding="utf-8")
    return report
