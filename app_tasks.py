"""
app_tasks.py - background jobs for the desktop app: training, comparing and pip installs.

None of this needs Tkinter. The Train and Compare tabs check their forms with the
parse_* functions, then run a script in a child process (ProcessJob) so the window
stays responsive. The app reads the job's output on a timer and shows it in a log box.
"""

from __future__ import annotations

import math
import os
import queue
import subprocess
import sys
import threading
from importlib.util import find_spec
from pathlib import Path

import app_store

TRAIN_SCRIPT = app_store.APP_DIR / "train_fer2013.py"
COMPARE_SCRIPT = app_store.APP_DIR / "compare_models.py"
TRAIN_REQUIREMENTS = app_store.APP_DIR / "requirements-train.txt"

ARCHS = ("cnn", "resnet")

# What each script needs beyond requirements.txt.
TRAIN_PACKAGES = {"torch": "PyTorch", "onnx": "onnx", "PIL": "Pillow"}
COMPARE_PACKAGES = {"PIL": "Pillow"}


# ---------------------------------------------------------------- packages

def missing_packages(kind: str = "train") -> list[str]:
    """Names of packages that are not installed for the current Python ('train' or 'compare')."""
    wanted = TRAIN_PACKAGES if kind == "train" else COMPARE_PACKAGES
    return [label for module, label in wanted.items() if find_spec(module) is None]


def pip_command() -> list[str]:
    """The command that installs requirements-train.txt (PyTorch, Pillow, onnx) into this Python."""
    return [sys.executable, "-m", "pip", "install", "-r", str(TRAIN_REQUIREMENTS)]


# ---------------------------------------------------------------- building commands

def train_args(*, data, out, epochs=40, batch=128, lr=0.001, arch="cnn", workers=2,
               seed=42, early_stop=0, resume="", history="") -> list[str]:
    """Arguments for train_fer2013.py, in the form the script expects."""
    args = ["--data", str(data), "--epochs", str(int(epochs)), "--batch", str(int(batch)),
            "--lr", f"{float(lr):g}", "--arch", arch, "--workers", str(int(workers)),
            "--seed", str(int(seed)), "--out", str(out)]
    if int(early_stop) > 0:
        args += ["--early-stop", str(int(early_stop))]
    if str(resume).strip():
        args += ["--resume", str(resume).strip()]
    if str(history).strip():
        args += ["--history", str(history).strip()]
    return args


def compare_args(*, data, model, limit=0, out="") -> list[str]:
    """Arguments for compare_models.py."""
    args = ["--data", str(data), "--model", str(model), "--limit", str(int(limit))]
    if str(out).strip():
        args += ["--out", str(out).strip()]
    return args


def train_command(args) -> list[str]:
    return [sys.executable, "-u", str(TRAIN_SCRIPT), *args]


def compare_command(args) -> list[str]:
    return [sys.executable, "-u", str(COMPARE_SCRIPT), *args]


# ---------------------------------------------------------------- checking the forms

def _whole(text, label: str, lo: int, hi: int) -> tuple[int | None, str | None]:
    try:
        n = int(str(text).strip())
    except (TypeError, ValueError):
        return None, f"{label} must be a whole number."
    if not lo <= n <= hi:
        return None, f"{label} must be between {lo} and {hi}."
    return n, None


def _data_path(text) -> tuple[Path | None, str | None]:
    raw = str(text).strip()
    if not raw:
        return None, "Pick the FER-2013 data folder or CSV file first."
    data = app_store.resolve_user_path(raw)
    if not data.exists():
        return None, f"Can't find the data at {data}. Pick the FER-2013 folder or the CSV file."
    return data, None


def parse_train_form(values: dict) -> tuple[list[str] | None, str | None]:
    """Check the Train tab's fields. Returns (arguments for train_fer2013.py, error message)."""
    data, err = _data_path(values.get("data", ""))
    if err:
        return None, err

    arch = str(values.get("arch", "cnn")).strip()
    if arch not in ARCHS:
        return None, "Model type must be cnn or resnet."

    epochs, err = _whole(values.get("epochs", ""), "Epochs", 1, 1000)
    if err:
        return None, err
    batch, err = _whole(values.get("batch", ""), "Batch size", 1, 16384)
    if err:
        return None, err
    workers, err = _whole(values.get("workers", ""), "Workers", 0, 64)
    if err:
        return None, err
    seed, err = _whole(values.get("seed", ""), "Seed", 0, 2_147_483_647)
    if err:
        return None, err
    early, err = _whole(values.get("early_stop", ""), "Early stop", 0, 1000)
    if err:
        return None, err

    try:
        lr = float(str(values.get("lr", "")).strip())
    except (TypeError, ValueError):
        return None, "Learning rate must be a number, like 0.001."
    if not math.isfinite(lr) or not 0.0 < lr <= 1.0:
        return None, "Learning rate must be above 0 and at most 1."

    out_raw = str(values.get("out", "")).strip()
    if not out_raw:
        return None, "Give a name for the model file (.onnx)."
    out = app_store.resolve_user_path(out_raw)
    if out.suffix.lower() != ".onnx":
        return None, "The model file name must end with .onnx."

    resume = ""
    resume_raw = str(values.get("resume", "")).strip()
    if resume_raw:
        resume_path = app_store.resolve_user_path(resume_raw)
        if not resume_path.is_file():
            return None, f"Can't find the checkpoint {resume_path}. Browse to a .pt file or clear the box."
        resume = str(resume_path)

    history = ""
    history_raw = str(values.get("history", "")).strip()
    if history_raw:
        history = str(app_store.resolve_user_path(history_raw))

    args = train_args(data=data, out=out, epochs=epochs, batch=batch, lr=lr, arch=arch,
                      workers=workers, seed=seed, early_stop=early, resume=resume, history=history)
    return args, None


def parse_compare_form(values: dict) -> tuple[list[str] | None, str | None]:
    """Check the Compare tab's fields. Returns (arguments for compare_models.py, error message)."""
    data, err = _data_path(values.get("data", ""))
    if err:
        return None, err

    model_raw = str(values.get("model", "")).strip()
    if not model_raw:
        return None, "Pick your trained model file (.onnx)."
    model = app_store.resolve_user_path(model_raw)
    if not model.is_file():
        return None, f"Can't find the model file {model}. Train a model first or browse to a .onnx file."
    meta = model.with_suffix(".json")
    if not meta.is_file():
        return None, f"Can't find {meta.name} beside the model. The label list must sit next to the .onnx file."

    limit, err = _whole(values.get("limit", "0"), "Limit", 0, 10_000_000)
    if err:
        return None, err

    out = ""
    out_raw = str(values.get("out", "")).strip()
    if out_raw:
        out_path = app_store.resolve_user_path(out_raw)
        if out_path.suffix.lower() != ".md":
            return None, "The table file name must end with .md."
        out = str(out_path)

    args = compare_args(data=data, model=model, limit=limit, out=out)
    return args, None


# ---------------------------------------------------------------- background work

class ProcessJob:
    """Runs one command in the background and queues its output lines and exit code.

    poll() gives back [("line", text), ...] and finally ("done", exit_code).
    """

    def __init__(self, command, cwd=None):
        self.command = [str(c) for c in command]
        self.cwd = str(cwd or app_store.APP_DIR)
        self._q: queue.Queue = queue.Queue()
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> bool:
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        kwargs = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self._proc = subprocess.Popen(
                self.command, cwd=self.cwd, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1, env=env, **kwargs)
        except OSError as exc:
            self._q.put(("line", f"Could not start the job: {exc}"))
            self._q.put(("done", 127))
            return False
        self._thread = threading.Thread(target=self._read, name="app-job", daemon=True)
        self._thread.start()
        return True

    def _read(self):
        proc = self._proc
        try:
            if proc is not None and proc.stdout is not None:
                for raw in proc.stdout:
                    self._q.put(("line", raw.rstrip("\r\n")))
        finally:
            try:
                if proc is not None and proc.stdout is not None:
                    proc.stdout.close()
            except OSError:
                pass
            code = proc.wait() if proc is not None else 127
            self._q.put(("done", code))

    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def poll(self) -> list:
        items = []
        while True:
            try:
                items.append(self._q.get_nowait())
            except queue.Empty:
                return items

    def stop(self, wait: float = 3.0) -> None:
        """Ask the child process to stop; kill it if it does not stop quickly."""
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.terminate()
        except OSError:
            return
        try:
            proc.wait(timeout=wait)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except OSError:
                pass


class BackgroundCall:
    """Runs one short Python function in a thread and keeps its result for a timer poll.

    poll() returns None while it is busy, else ("ok", result) or ("error", exception).
    """

    def __init__(self):
        self._q: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None

    def start(self, fn) -> None:
        def run():
            try:
                self._q.put(("ok", fn()))
            except BaseException as exc:  # show the reason in the window instead of losing it
                self._q.put(("error", exc))
        self._thread = threading.Thread(target=run, name="app-call", daemon=True)
        self._thread.start()

    def poll(self):
        try:
            return self._q.get_nowait()
        except queue.Empty:
            return None
