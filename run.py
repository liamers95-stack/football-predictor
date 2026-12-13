"""
Launch the API and the dashboard together:

    python run.py

Opens the dashboard at http://localhost:8501 (API docs at http://127.0.0.1:8000/docs).
Ctrl+C stops both. Ports can be changed with API_PORT / UI_PORT environment variables.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def wait_for(url: str, timeout: float = 120.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return True
        except OSError:
            time.sleep(0.5)
    return False


def main() -> int:
    api_port = int(os.getenv("API_PORT", "8000"))
    ui_port = int(os.getenv("UI_PORT", "8501"))
    env = os.environ.copy()
    env["API_URL"] = f"http://127.0.0.1:{api_port}"
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")

    print(f"Starting API on http://127.0.0.1:{api_port} (fitting all leagues, a few seconds)...")
    api = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.app:app", "--host", "127.0.0.1",
                            "--port", str(api_port)], cwd=ROOT, env=env)
    ui = None
    try:
        if not wait_for(f"http://127.0.0.1:{api_port}/health"):
            print("The API did not start: see the messages above.")
            return 1
        print(f"Dashboard: http://localhost:{ui_port}    API docs: http://127.0.0.1:{api_port}/docs    (Ctrl+C to stop)")
        ui = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "ui" / "dashboard.py"),
                               "--server.port", str(ui_port)], cwd=ROOT, env=env)
        ui.wait()
    except KeyboardInterrupt:
        pass
    finally:
        for proc in (ui, api):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
