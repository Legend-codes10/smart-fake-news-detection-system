"""Single-command launcher to start both FastAPI backend and Streamlit frontend."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import requests

from app.config import DEFAULT_API_HOST, DEFAULT_API_PORT, DEFAULT_STREAMLIT_PORT


def wait_for_backend(url: str, timeout: float = 25.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            resp = requests.get(f"{url}/health", timeout=2)
            if resp.status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(0.5)
    return False


def main() -> int:
    root_dir = Path(__file__).resolve().parent
    api_url = f"http://{DEFAULT_API_HOST}:{DEFAULT_API_PORT}"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(root_dir)
    env["API_BASE_URL"] = api_url

    backend_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "app.backend.main:app",
        "--host",
        DEFAULT_API_HOST,
        "--port",
        str(DEFAULT_API_PORT),
    ]
    frontend_cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(root_dir / "app" / "frontend" / "app.py"),
        "--server.port",
        str(DEFAULT_STREAMLIT_PORT),
        "--server.headless",
        "true",
    ]

    print(f"Starting FastAPI backend at {api_url} ...")
    backend_proc = subprocess.Popen(backend_cmd, cwd=str(root_dir), env=env)

    try:
        if not wait_for_backend(api_url):
            print("Backend failed to become healthy within timeout.", file=sys.stderr)
            backend_proc.terminate()
            return 1

        print(f"Backend ready! Starting Streamlit UI at http://localhost:{DEFAULT_STREAMLIT_PORT} ...")
        frontend_proc = subprocess.Popen(frontend_cmd, cwd=str(root_dir), env=env)

        while True:
            if backend_proc.poll() is not None:
                print("Backend process exited unexpectedly.")
                frontend_proc.terminate()
                return backend_proc.returncode or 1
            if frontend_proc.poll() is not None:
                print("Streamlit process exited.")
                backend_proc.terminate()
                return frontend_proc.returncode or 0
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nShutting down services...")
        return 0
    finally:
        for proc in (locals().get("frontend_proc"), backend_proc):
            if proc is not None and proc.poll() is None:
                if os.name == "nt":
                    proc.terminate()
                else:
                    proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
