"""Unified OpenAI-compatible VLM client supporting Volcengine Ark, OpenCode, and local Ollama."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - optional in minimal test envs
    OpenAI = None  # type: ignore[assignment]

from src.brain.cost import CostTracker
from src.brain.prompts import BASE_AGENT_SYSTEM_PROMPT, JSON_FALLBACK_SUFFIX
from src.brain.tools import MILESTONE1_TOOLS, ParsedToolCall, parse_tool_calls_from_message
from src.capture.screen import encode_jpeg_base64
from src.config import BackendConfig


@dataclass
class BrainDecision:
    backend_name: str
    model: str
    content: str
    tool_calls: list[ParsedToolCall]
    prompt_tokens: int
    completion_tokens: int
    latency_sec: float
    estimated_cost_cny: float
    image_bytes: int
    used_json_fallback: bool = False


def resize_for_vlm(frame_bgr: np.ndarray, vlm_size: tuple[int, int] | None) -> np.ndarray:
    """Resize BGR frame to target (width, height) for faster, cheaper VLM calls."""
    if vlm_size is None:
        return frame_bgr
    tw, th = int(vlm_size[0]), int(vlm_size[1])
    if tw > 0 and th > 0 and (frame_bgr.shape[1] != tw or frame_bgr.shape[0] != th):
        return cv2.resize(frame_bgr, (tw, th), interpolation=cv2.INTER_AREA)
    return frame_bgr


class VLMBrainClient:
    """One client interface seamlessly switching between Volcengine, OpenCode, and Ollama."""

    def __init__(self, backend: BackendConfig, cost_tracker: CostTracker | None = None) -> None:
        self.backend = backend
        self.model = backend.resolve_model()
        api_key = backend.resolve_api_key()
        if not api_key:
            raise ValueError(
                f"后端 '{backend.name}' 缺少 API Key！请在项目根目录创建 .env 并设置 "
                f"{backend.api_key_env}=你的Key（可参考 .env.example）。"
            )
        if OpenAI is None:
            raise RuntimeError("openai package is required to instantiate VLMBrainClient")
        self.client = OpenAI(
            api_key=api_key,
            base_url=backend.base_url,
            timeout=backend.timeout_sec,
        )
        self.cost_tracker = cost_tracker or CostTracker(
            price_per_1m_input_cny=backend.price_per_1m_input_cny,
            price_per_1m_output_cny=backend.price_per_1m_output_cny,
        )

    def decide_from_frame(
        self,
        frame_bgr: np.ndarray,
        user_instruction: str,
        system_prompt: str = BASE_AGENT_SYSTEM_PROMPT,
        tools: list[dict[str, Any]] | None = MILESTONE1_TOOLS,
        jpeg_quality: int = 78,
        vlm_size: tuple[int, int] | None = None,
    ) -> BrainDecision:
        send_frame = frame_bgr
        if vlm_size is not None:
            tw, th = int(vlm_size[0]), int(vlm_size[1])
            if tw > 0 and th > 0 and (frame_bgr.shape[1] != tw or frame_bgr.shape[0] != th):
                send_frame = cv2.resize(frame_bgr, (tw, th), interpolation=cv2.INTER_AREA)

        b64_img, img_bytes = encode_jpeg_base64(send_frame, quality=jpeg_quality)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_instruction},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                    },
                ],
            },
        ]

        t0 = time.perf_counter()
        used_fallback = False
        extra_body: dict[str, Any] | None = None
        if self.backend.thinking:
            extra_body = {"thinking": {"type": self.backend.thinking}}

        def _create(call_kwargs: dict[str, Any]) -> Any:
            nonlocal extra_body
            if extra_body is not None:
                call_kwargs = {**call_kwargs, "extra_body": extra_body}
            try:
                return self.client.chat.completions.create(**call_kwargs)
            except Exception as inner_exc:
                msg_low = str(inner_exc).lower()
                if extra_body is not None and any(k in msg_low for k in ("thinking", "extra_body")):
                    extra_body = None
                    clean_kwargs = {k: v for k, v in call_kwargs.items() if k != "extra_body"}
                    return self.client.chat.completions.create(**clean_kwargs)
                raise

        try:
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "max_tokens": self.backend.max_tokens,
                "temperature": self.backend.temperature,
            }
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"
            resp = _create(kwargs)
        except Exception as exc:
            # Graceful fallback for endpoints/models that reject the `tools` parameter
            if tools and any(k in str(exc).lower() for k in ("tool", "function", "unsupported")):
                used_fallback = True
                fallback_messages = [
                    {"role": "system", "content": system_prompt + "\n" + JSON_FALLBACK_SUFFIX},
                    messages[1],
                ]
                resp = _create(
                    {
                        "model": self.model,
                        "messages": fallback_messages,
                        "max_tokens": self.backend.max_tokens,
                        "temperature": self.backend.temperature,
                    }
                )
            else:
                raise

        latency = time.perf_counter() - t0
        msg = resp.choices[0].message
        content = (msg.content or "").strip() if isinstance(msg.content, str) else ""
        parsed_calls = parse_tool_calls_from_message(msg)

        usage = getattr(resp, "usage", None)
        p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        rec = self.cost_tracker.record(p_tok, c_tok, latency)

        return BrainDecision(
            backend_name=self.backend.name,
            model=self.model,
            content=content,
            tool_calls=parsed_calls,
            prompt_tokens=rec.prompt_tokens,
            completion_tokens=rec.completion_tokens,
            latency_sec=rec.latency_sec,
            estimated_cost_cny=rec.cost_cny,
            image_bytes=img_bytes,
            used_json_fallback=used_fallback,
        )

    def read_text_from_crop(
        self,
        crop_bgr: np.ndarray,
        prompt: str = "直接输出图片中的中文名称，不要解释。",
        jpeg_quality: int = 85,
    ) -> tuple[str, float]:
        """Fast plain-text OCR on a small cropped UI region (no tool calling)."""
        b64_img, _ = encode_jpeg_base64(crop_bgr, quality=jpeg_quality)
        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                    },
                ],
            }
        ]
        call_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": 512,
            "temperature": 0.0,
        }
        if self.backend.thinking:
            call_kwargs["extra_body"] = {"thinking": {"type": self.backend.thinking}}

        t0 = time.perf_counter()
        try:
            resp = self.client.chat.completions.create(**call_kwargs)
        except Exception as exc:
            msg_low = str(exc).lower()
            if "extra_body" in call_kwargs and any(k in msg_low for k in ("thinking", "extra_body")):
                clean = {k: v for k, v in call_kwargs.items() if k != "extra_body"}
                resp = self.client.chat.completions.create(**clean)
            else:
                raise
        latency = time.perf_counter() - t0
        msg = resp.choices[0].message
        text = (msg.content or "").strip() if isinstance(msg.content, str) else ""
        usage = getattr(resp, "usage", None)
        p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        rec = self.cost_tracker.record(p_tok, c_tok, latency)
        return text, rec.latency_sec
