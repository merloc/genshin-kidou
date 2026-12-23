"""Unified OpenAI-compatible VLM brain client, tool schemas, prompts, and cost tracker."""

from src.brain.benchmark import (
    BackendBenchmarkRow,
    BenchmarkReport,
    GpuStatus,
    OllamaStatus,
    build_synthetic_benchmark_frame,
    parse_nvidia_smi_csv,
    probe_nvidia_gpu,
    probe_ollama,
    run_backend_benchmark,
)
from src.brain.client import BrainDecision, VLMBrainClient
from src.brain.cost import CostTracker, UsageRecord
from src.brain.tools import (
    DOMAIN_FARM_TOOLS,
    MATERIAL_ROUTE_TOOLS,
    MILESTONE1_TOOLS,
    WORLD_HUNT_TOOLS,
    ParsedToolCall,
    parse_tool_calls_from_message,
)

__all__ = [
    "BackendBenchmarkRow",
    "BenchmarkReport",
    "BrainDecision",
    "CostTracker",
    "DOMAIN_FARM_TOOLS",
    "GpuStatus",
    "MATERIAL_ROUTE_TOOLS",
    "MILESTONE1_TOOLS",
    "OllamaStatus",
    "ParsedToolCall",
    "UsageRecord",
    "VLMBrainClient",
    "WORLD_HUNT_TOOLS",
    "build_synthetic_benchmark_frame",
    "parse_nvidia_smi_csv",
    "parse_tool_calls_from_message",
    "probe_nvidia_gpu",
    "probe_ollama",
    "run_backend_benchmark",
]
