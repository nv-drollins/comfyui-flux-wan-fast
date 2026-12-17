#!/usr/bin/env python3
"""
Standalone Web Studio UI & Reverse Proxy for ComfyUI Fast FLUX.1-dev -> Wan 2.1 I2V.
Zero external Python dependencies (uses Python 3.12 stdlib only).
Serves the Studio UI on port 8080 (configurable via STUDIO_PORT) and proxies
ComfyUI HTTP + WebSocket requests to http://127.0.0.1:8188 (configurable via COMFY_HOST).
"""

from __future__ import annotations

import glob
import http.server
import json
import os
import select
import socket
import socketserver
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
WORKFLOW_API_DIR = ROOT_DIR / "assets" / "workflow_api"
UI_DIR = Path(__file__).resolve().parent
UI_HTML_PATH = UI_DIR / "index.html"
FAVICON_PATH = UI_DIR / "favicon.ico"
LOGO_PATH = UI_DIR / "nvidia-logo.png"

COMFY_HOST = os.environ.get("COMFY_HOST", "127.0.0.1")
COMFY_PORT = int(os.environ.get("COMFY_PORT", "8188"))
STUDIO_PORT = int(os.environ.get("STUDIO_PORT", "8080"))


def get_system_telemetry() -> dict:
    """Read live host RAM, GPU name, and GPU utilization."""
    mem_total_gib = 0.0
    mem_used_gib = 0.0
    mem_avail_gib = 0.0
    try:
        meminfo = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            parts = line.split(":")
            if len(parts) == 2:
                k = parts[0].strip()
                v = int(parts[1].strip().split()[0])  # kB
                meminfo[k] = v
        total_kb = meminfo.get("MemTotal", 0)
        avail_kb = meminfo.get("MemAvailable", 0)
        used_kb = max(0, total_kb - avail_kb)
        mem_total_gib = round(total_kb / (1024 * 1024), 1)
        mem_used_gib = round(used_kb / (1024 * 1024), 1)
        mem_avail_gib = round(avail_kb / (1024 * 1024), 1)
    except Exception:
        pass

    gpu_name = "NVIDIA GPU"
    gpu_util = 0
    gpu_temp = 0
    vram_used_mib = None
    vram_total_mib = None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,temperature.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            timeout=2,
            text=True,
        ).strip()
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) >= 3:
            gpu_name = parts[0]
            gpu_util = int(parts[1]) if parts[1].isdigit() else 0
            gpu_temp = int(parts[2]) if parts[2].isdigit() else 0
        if len(parts) >= 5 and parts[3].isdigit() and parts[4].isdigit():
            vram_used_mib = int(parts[3])
            vram_total_mib = int(parts[4])
    except Exception:
        pass

    return {
        "hostname": socket.gethostname(),
        "arch": os.uname().machine,
        "gpu_name": gpu_name,
        "gpu_util": gpu_util,
        "gpu_temp": gpu_temp,
        "vram_used_mib": vram_used_mib,
        "vram_total_mib": vram_total_mib,
        "mem_used_gib": mem_used_gib,
        "mem_total_gib": mem_total_gib,
        "mem_avail_gib": mem_avail_gib,
    }


def list_templates() -> list[dict]:
    """Return available API workflow templates with metadata."""
    templates = []
    for p in sorted(WORKFLOW_API_DIR.glob("*.api.json")):
        try:
            data = json.loads(p.read_text())
        except Exception:
            continue
        stem = p.name.replace(".api.json", "")
        width = data.get("208", {}).get("inputs", {}).get("width") or data.get("111", {}).get("inputs", {}).get("width", 832)
        height = data.get("208", {}).get("inputs", {}).get("height") or data.get("111", {}).get("inputs", {}).get("height", 480)
        frames = data.get("208", {}).get("inputs", {}).get("length", 81)
        wan_steps = data.get("210", {}).get("inputs", {}).get("steps", 4)
        flux_steps = data.get("110", {}).get("inputs", {}).get("steps", 20)
        image_prompt = data.get("104", {}).get("inputs", {}).get("text", "")
        video_prompt = data.get("205", {}).get("inputs", {}).get("text", "")

        label = stem
        if "480p" in stem:
            label = f"Fast FLUX.1 → Wan 2.1 I2V — 480p ({width}×{height}, {frames} frames, {wan_steps}-step LightX2V)"
        elif "720p" in stem:
            label = f"Fast FLUX.1 → Wan 2.1 I2V — 720p HD ({width}×{height}, {frames} frames, {wan_steps}-step LightX2V)"

        templates.append(
            {
                "id": p.name,
                "name": label,
                "width": width,
                "height": height,
                "frames": frames,
                "flux_steps": flux_steps,
                "wan_steps": wan_steps,
                "default_image_prompt": image_prompt,
                "default_video_prompt": video_prompt,
                "graph": data,
            }
        )
    return templates


class StudioHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:
        # Keep logs quiet for polling endpoints
        if self.path.startswith("/api/telemetry") or self.path.startswith("/comfy/queue"):
            return
        super().log_message(format, *args)

    def _send_json(self, status: int, payload: dict | list) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _handle_websocket_proxy(self, target_path: str) -> None:
        """Tunnel WebSocket upgrade between browser and local ComfyUI :8188."""
        try:
            upstream = socket.create_connection((COMFY_HOST, COMFY_PORT), timeout=10)
        except Exception as e:
            self.send_error(502, f"Cannot connect to ComfyUI WebSocket: {e}")
            return

        req_lines = [f"GET {target_path} HTTP/1.1"]
        for k, v in self.headers.items():
            kl = k.lower()
            if kl == "host":
                req_lines.append(f"Host: {COMFY_HOST}:{COMFY_PORT}")
            elif kl == "origin":
                req_lines.append(f"Origin: http://{COMFY_HOST}:{COMFY_PORT}")
            elif kl == "referer":
                req_lines.append(f"Referer: http://{COMFY_HOST}:{COMFY_PORT}/")
            else:
                req_lines.append(f"{k}: {v}")
        raw_handshake = ("\r\n".join(req_lines) + "\r\n\r\n").encode("utf-8")
        upstream.sendall(raw_handshake)

        client_sock = self.connection
        sockets = [client_sock, upstream]
        try:
            while True:
                readable, _, exceptional = select.select(sockets, [], sockets, 60.0)
                if exceptional:
                    break
                if not readable:
                    continue
                for s in readable:
                    data = s.recv(65536)
                    if not data:
                        return
                    if s is client_sock:
                        upstream.sendall(data)
                    else:
                        client_sock.sendall(data)
        except Exception:
            pass
        finally:
            try:
                upstream.close()
            except Exception:
                pass

    def _proxy_comfy_http(self, method: str) -> None:
        target_path = self.path[len("/comfy") :] or "/"
        if self.headers.get("Upgrade", "").lower() == "websocket":
            self._handle_websocket_proxy(target_path)
            return

        url = f"http://{COMFY_HOST}:{COMFY_PORT}{target_path}"
        content_len = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_len) if content_len > 0 else None

        headers = {}
        for k, v in self.headers.items():
            if k.lower() not in ("host", "origin", "referer", "connection", "transfer-encoding", "accept-encoding"):
                headers[k] = v
        headers["Host"] = f"{COMFY_HOST}:{COMFY_PORT}"
        headers["Origin"] = f"http://{COMFY_HOST}:{COMFY_PORT}"
        headers["Referer"] = f"http://{COMFY_HOST}:{COMFY_PORT}/"

        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                resp_body = resp.read()
                self.send_response(resp.status)
                for k, v in resp.getheaders():
                    if k.lower() not in ("transfer-encoding", "connection", "content-encoding", "content-length"):
                        self.send_header(k, v)
                self.send_header("Content-Length", str(len(resp_body)))
                self.end_headers()
                self.wfile.write(resp_body)
        except urllib.error.HTTPError as e:
            err_body = e.read()
            self.send_response(e.code)
            for k, v in e.headers.items():
                if k.lower() not in ("transfer-encoding", "connection", "content-encoding", "content-length"):
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(err_body)))
            self.end_headers()
            self.wfile.write(err_body)
        except Exception as e:
            self._send_json(502, {"error": f"ComfyUI backend unreachable on {COMFY_HOST}:{COMFY_PORT}: {e}"})

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            html = UI_HTML_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(html)
            return

        if self.path.startswith("/favicon.ico"):
            ico = FAVICON_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/x-icon")
            self.send_header("Content-Length", str(len(ico)))
            self.send_header("Cache-Control", "public, max-age=86400")
            self.end_headers()
            self.wfile.write(ico)
            return

        if self.path.startswith("/nvidia-logo.png"):
            png = LOGO_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(png)))
            self.send_header("Cache-Control", "public, max-age=86400")
            self.end_headers()
            self.wfile.write(png)
            return

        if self.path == "/api/templates":
            self._send_json(200, {"templates": list_templates()})
            return

        if self.path == "/api/telemetry":
            self._send_json(200, get_system_telemetry())
            return

        if self.path.startswith("/comfy/"):
            self._proxy_comfy_http("GET")
            return

        self.send_error(404, "Not Found")

    def do_POST(self) -> None:
        if self.path.startswith("/comfy/"):
            self._proxy_comfy_http("POST")
            return
        self.send_error(404, "Not Found")


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == "__main__":
    print(f"==> Starting ComfyUI Video Studio UI on http://0.0.0.0:{STUDIO_PORT} (proxying to ComfyUI {COMFY_HOST}:{COMFY_PORT})", flush=True)
    with ThreadedHTTPServer(("0.0.0.0", STUDIO_PORT), StudioHandler) as server:
        server.serve_forever()
