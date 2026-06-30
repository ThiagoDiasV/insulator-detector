"""Desktop entry point for the packaged Windows app (PyInstaller one-folder).

Runs the Gradio inspection GUI headless on a local port and shows it in a CHROMELESS app
window via Edge/Chrome '--app' mode — no address bar, no tabs, looks like a native app.
This deliberately avoids pywebview/.NET (pythonnet), which crashed on downloaded copies
because Windows Mark-of-the-Web blocks loading the managed assembly. Native DLLs are not
subject to that block, so this runs straight from a downloaded zip. Falls back to the
default browser if neither Edge nor Chrome is present.

Frozen layout (one-folder):
    InsulatorInspection/
        InsulatorInspection.exe      <- double-click this
        _internal/models/...         <- bundled weights (read-only)
        runs/                        <- created next to the exe; writable state lives here
        app.log                      <- runtime log (for support)
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def _app_root() -> Path:
    """Folder holding the .exe (frozen) or the repo root (dev)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _bundle_dir() -> Path:
    """Folder with bundled read-only data (models): _MEIPASS when frozen, repo root in dev."""
    return Path(getattr(sys, "_MEIPASS", _app_root()))


def _free_port(preferred: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]


def _configure_env() -> None:
    """Point the app at the bundled models (read-only) and a writable runs/ next to the exe.
    Done BEFORE importing the app, since its module-level constants read these env vars."""
    root = _app_root()
    models = _bundle_dir() / "models"
    runs = root / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MODELS_DIR", str(models))
    os.environ.setdefault("RUNS_DIR", str(runs))
    os.environ.setdefault("DETECTOR_WEIGHTS", str(models / "detector.pt"))
    os.environ.setdefault("ANALYSIS_CLASSES", "glass insulator, polymer insulator")


def _pick_device() -> str:
    """cuda:0 when a usable NVIDIA GPU is present, else cpu — so the build never hard-crashes on
    a machine with an old/absent driver; it just runs slower."""
    try:
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _start_server(port: int):
    """Import + launch the Gradio app non-blocking (heavy torch import happens here)."""
    os.environ.setdefault("GUI_DEVICE", _pick_device())  # auto: GPU if available, else CPU
    from src.gui.app import build_ui
    demo = build_ui()
    demo.queue()
    demo.launch(server_name="127.0.0.1", server_port=port, inbrowser=False,
                show_error=True, prevent_thread_lock=True,
                allowed_paths=[os.environ["RUNS_DIR"]])
    return demo


def _wait_until_up(url: str, timeout: float = 180.0) -> bool:
    import urllib.request
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # ignore any system proxy
    end = time.time() + timeout
    while time.time() < end:
        try:
            with direct.open(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def _open_app_window(url: str):
    """Open the UI in a chromeless Edge/Chrome app window. A dedicated user-data-dir makes the
    browser launch its OWN instance, so this process's lifetime tracks the window (closing it exits
    the app). Returns the Popen, or None if no Chromium browser was found."""
    import glob
    base = Path(tempfile.gettempdir())
    # A FRESH profile each launch: a leftover profile from a previous (failed) run keeps a stale
    # singleton lock that makes the launched browser hand off and exit immediately -> our app would
    # then return from proc.wait() and kill its own server. Clearing old profiles avoids that.
    for old in glob.glob(str(base / "InsulatorInspection_ui*")):
        shutil.rmtree(old, ignore_errors=True)
    profile = tempfile.mkdtemp(prefix="InsulatorInspection_ui_", dir=str(base))
    candidates = [
        os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"),
        os.path.expandvars(r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"),
        os.path.expandvars(r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
        shutil.which("msedge"),
        shutil.which("chrome"),
    ]
    for exe in candidates:
        if exe and os.path.exists(exe):
            try:
                return subprocess.Popen([exe, f"--app={url}", f"--user-data-dir={profile}",
                                         "--no-first-run", "--no-default-browser-check",
                                         "--no-proxy-server"])  # connect DIRECT to 127.0.0.1, ignore corp proxy
            except Exception:
                continue
    return None


def _redirect_logs_when_frozen() -> None:
    """Windowed (no-console) builds have no stdout/stderr — send them to app.log next to the exe
    so a failure on the engineer's machine leaves a readable trace to send back."""
    if getattr(sys, "frozen", False):
        try:
            f = open(_app_root() / "app.log", "w", encoding="utf-8", buffering=1)
            sys.stdout = f
            sys.stderr = f
        except Exception:
            pass


def _selftest(port: int) -> bool:
    """Raw-socket connect to the local server from THIS process — no browser, no proxy. Logged to
    app.log so a failure is unambiguous: self-reachable YES + browser fails => a proxy/security tool
    intercepts localhost; self-reachable NO => the listener itself is blocked (antivirus/endpoint)."""
    import socket as _sock
    try:
        with _sock.create_connection(("127.0.0.1", port), 3):
            print(f"[diag] server self-reachable on 127.0.0.1:{port}: YES")
            return True
    except Exception as exc:
        print(f"[diag] server self-reachable on 127.0.0.1:{port}: NO ({exc})")
        return False


def main() -> None:
    _redirect_logs_when_frozen()
    _configure_env()
    port = _free_port(int(os.environ.get("GUI_PORT", "7860")))
    os.environ["GUI_PORT"] = str(port)
    url = f"http://127.0.0.1:{port}"
    print(f"[diag] starting UI server at {url}")

    _start_server(port)
    print(f"[diag] http ready (direct, proxy-bypassed): {_wait_until_up(url)}")
    _selftest(port)

    proc = _open_app_window(url)
    print(f"[diag] window: {'edge/chrome --app' if proc else 'no chromium -> default browser'}")
    if proc is not None:
        t0 = time.time()
        proc.wait()                       # normally blocks until the user closes the window
        dt = time.time() - t0
        print(f"[diag] launcher window process ended after {dt:.0f}s")
        if dt >= 5:
            os._exit(0)                   # genuine close by the user -> shut the app down
        # Exited immediately (browser handoff / policy): do NOT kill the app — keep the server
        # alive and fall back to the default browser so the user still gets the UI.
        print("[diag] launcher exited early; keeping server alive, opening default browser")

    import webbrowser
    webbrowser.open(url)
    while True:
        time.sleep(1)


if __name__ == "__main__":
    main()
