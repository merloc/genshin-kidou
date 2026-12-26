"""Localhost HTTP task queue server bridging genshin-kidou and BetterGI JS scripts."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable


class BgiBridgeServer:
    """Thread-safe local HTTP queue allowing optional mutually-exclusive BetterGI delegation."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 18765,
        on_lock_change: Callable[[bool, str], None] | None = None,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.on_lock_change = on_lock_change
        self._lock = threading.Lock()
        self._queue: deque[dict[str, Any]] = deque()
        self._active_task: dict[str, Any] | None = None
        self._history: list[dict[str, Any]] = []
        self._next_id = 1
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def is_locked(self) -> bool:
        with self._lock:
            return self._active_task is not None

    def enqueue(self, path: str, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            task = {
                "id": self._next_id,
                "path": path,
                "meta": dict(meta or {}),
                "enqueued_at": time.time(),
            }
            self._next_id += 1
            self._queue.append(task)
            return task

    def poll(self) -> dict[str, Any] | None:
        with self._lock:
            if self._active_task is not None or not self._queue:
                return None
            task = self._queue.popleft()
            task["started_at"] = time.time()
            self._active_task = task
        if self.on_lock_change is not None:
            self.on_lock_change(True, f"bgi_task#{task['id']}:{task['path']}")
        return task

    def complete(self, task_id: int, ok: bool = True, note: str = "") -> dict[str, Any]:
        with self._lock:
            active = self._active_task
            if active is None or int(active["id"]) != int(task_id):
                return {"ok": False, "error": "task_not_active"}
            active["finished_at"] = time.time()
            active["success"] = bool(ok)
            active["note"] = note
            self._history.append(active)
            self._active_task = None
        if self.on_lock_change is not None:
            self.on_lock_change(False, f"bgi_done#{task_id}:{note}")
        return {"ok": True, "task_id": task_id}

    def update_progress(
        self,
        task_id: int,
        wp_index: int = 0,
        wp_type: str = "",
        move_mode: str = "",
        action: str = "",
        note: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            active = self._active_task
            if active is None or int(active["id"]) != int(task_id):
                return {"ok": False, "error": "task_not_active"}
            progress = {
                "task_id": int(task_id),
                "wp_index": int(wp_index),
                "wp_type": str(wp_type),
                "move_mode": str(move_mode),
                "action": str(action),
                "note": str(note),
                "updated_at": time.time(),
            }
            active["progress"] = progress
            return {"ok": True, "progress": progress}

    def get_active_progress(self) -> dict[str, Any] | None:
        with self._lock:
            if self._active_task is None:
                return None
            prog = self._active_task.get("progress")
            return dict(prog) if isinstance(prog, dict) else None

    def status(self) -> dict[str, Any]:
        with self._lock:
            active = self._active_task
            return {
                "locked": active is not None,
                "active": active,
                "progress": dict(active["progress"]) if (active and isinstance(active.get("progress"), dict)) else None,
                "pending": len(self._queue),
                "completed": len(self._history),
            }

    def start(self) -> None:
        if self._httpd is not None:
            return
        bridge = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, code: int, payload: Any) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0:
                    return {}
                raw = self.rfile.read(length).decode("utf-8", errors="replace")
                obj = json.loads(raw) if raw else {}
                return obj if isinstance(obj, dict) else {}

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    self._send_json(200, {"ok": True})
                elif self.path == "/status":
                    self._send_json(200, bridge.status())
                elif self.path == "/poll":
                    self._send_json(200, {"task": bridge.poll()})
                else:
                    self._send_json(404, {"error": "not_found"})

            def do_POST(self) -> None:  # noqa: N802
                body = self._read_json()
                if self.path == "/enqueue":
                    task = bridge.enqueue(str(body.get("path", "")), body.get("meta"))
                    self._send_json(200, {"ok": True, "task": task})
                elif self.path == "/progress":
                    res = bridge.update_progress(
                        int(body.get("id", -1)),
                        wp_index=int(body.get("wp_index", 0) or 0),
                        wp_type=str(body.get("wp_type", "")),
                        move_mode=str(body.get("move_mode", "")),
                        action=str(body.get("action", "")),
                        note=str(body.get("note", "")),
                    )
                    self._send_json(200 if res.get("ok") else 409, res)
                elif self.path == "/complete":
                    res = bridge.complete(
                        int(body.get("id", -1)),
                        ok=bool(body.get("ok", True)),
                        note=str(body.get("note", "")),
                    )
                    self._send_json(200 if res.get("ok") else 409, res)
                else:
                    self._send_json(404, {"error": "not_found"})

        self._httpd = ThreadingHTTPServer((self.host, self.port), _Handler)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, name="kidou-bgi-bridge", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
