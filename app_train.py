"""
app_train.py - the Train and Compare tabs of the desktop app.

Both tabs run an existing script in a child process, so the window stays responsive:
    Train    -> train_fer2013.py   (needs requirements-train.txt: PyTorch, Pillow, onnx)
    Compare  -> compare_models.py  (needs the FER-2013 test faces and Pillow)
A "Install training packages" button runs pip for you when PyTorch is missing.
"""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

import app_store
import app_tasks
import app_theme as theme

WARN_BG = "#2e2618"

ARCH_LABELS = {"cnn": "CNN - small and fast", "resnet": "ResNet - stronger, slower"}
ARCH_BY_LABEL = {v: k for k, v in ARCH_LABELS.items()}

DATA_TYPES = [("FER-2013 data", "*.csv"), ("All files", "*.*")]


class JobTab(ttk.Frame):
    """Shared plumbing for a tab with a log box and one background command."""

    def __init__(self, parent, app):
        super().__init__(parent, padding=(16, 12, 16, 14))
        self.app = app
        self.job: app_tasks.ProcessJob | None = None
        self.job_kind = ""
        self._stop_requested = False
        self._poll_id = None

    # -- the job ---------------------------------------------------------

    def _start_job(self, kind: str, command) -> None:
        self.job_kind = kind
        self._stop_requested = False
        job = app_tasks.ProcessJob(command, cwd=app_store.APP_DIR)
        self.job = job
        self._set_busy(True)
        job.start()
        self._poll_job()

    def _stop_job(self) -> None:
        if self.job is None:
            return
        self._stop_requested = True
        self._set_status("Stopping...", theme.WARN)
        self.job.stop()

    def _poll_job(self) -> None:
        job = self.job
        if job is None:
            return
        for event in job.poll():
            if event[0] == "line":
                self._append_log(event[1])
            elif event[0] == "done":
                self._finish_job(int(event[1]))
                return
        self._poll_id = self.after(80, self._poll_job)

    def _finish_job(self, code: int) -> None:
        kind, stopped = self.job_kind, self._stop_requested
        self.job = None
        self._stop_requested = False
        self._set_busy(False)
        if stopped:
            self._append_log("[Stopped]")
            self._set_status("Stopped.", theme.MUTED)
        self._on_job_done(kind, code, stopped)

    def _on_job_done(self, kind: str, code: int, stopped: bool) -> None:
        pass

    def _set_busy(self, busy: bool) -> None:
        pass

    def _append_log(self, text: str) -> None:
        pass

    def _set_status(self, text: str, color: str = theme.MUTED) -> None:
        pass

    def is_busy(self) -> bool:
        return self.job is not None

    def shutdown(self) -> None:
        if self.job is not None:
            self.job.stop(wait=2.0)
            self.job = None


class TrainTab(JobTab):
    """Train a model on FER-2013, watch the log, then use the model in the app."""

    def __init__(self, parent, app):
        super().__init__(parent, app)
        self._use_ready = False
        self._last_out = ""
        self._last_history = ""
        self._build()
        self._refresh_warnings()

    # ------------------------------------------------ layout

    def _build(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(4, weight=1)

        header = ttk.Frame(self)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        header.columnconfigure(0, weight=1)
        theme.label(header, "Train your own model", font="AppHeading").grid(row=0, column=0, sticky="w")
        self.state_label = theme.label(header, "Idle", fg=theme.MUTED, font="AppBodyBold")
        self.state_label.grid(row=0, column=1, sticky="e")

        # Warning about missing packages (shown only when something is missing)
        self.warn_holder = ttk.Frame(self)
        self.warn_holder.grid(row=1, column=0, sticky="ew")
        self.warn_card = tk.Frame(self.warn_holder, bg=WARN_BG, highlightbackground=theme.WARN,
                                  highlightthickness=1)
        wrow = tk.Frame(self.warn_card, bg=WARN_BG)
        wrow.pack(fill="x", padx=14, pady=10)
        wrow.columnconfigure(0, weight=1)
        self.warn_label = theme.label(wrow, "", bg=WARN_BG, fg=theme.WARN, font="AppSmall", wrap=680)
        self.warn_label.grid(row=0, column=0, sticky="w")
        self.install_btn = ttk.Button(wrow, text="Install training packages", command=self._install)
        self.install_btn.grid(row=0, column=1, sticky="e", padx=(12, 0))

        form = theme.card(self)
        form.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        body = tk.Frame(form, bg=theme.PANEL)
        body.pack(fill="x", padx=16, pady=12)
        body.columnconfigure(0, weight=1)

        # Data
        theme.label(body, "FER-2013 data: the folder with train/ and test/, or the fer2013.csv file",
                    bg=theme.PANEL, fg=theme.MUTED, font="AppSmall").grid(row=0, column=0, sticky="w", pady=(0, 3))
        r = tk.Frame(body, bg=theme.PANEL)
        r.grid(row=1, column=0, sticky="ew")
        r.columnconfigure(0, weight=1)
        ttk.Entry(r, textvariable=self.app.data_var).grid(row=0, column=0, sticky="ew")
        ttk.Button(r, text="Folder...", command=self._browse_data_folder).grid(row=0, column=1, padx=(8, 0))
        ttk.Button(r, text="CSV file...", command=self._browse_data_file).grid(row=0, column=2, padx=(8, 0))

        # Numbers, in a 4 x 2 grid
        self.arch_var = tk.StringVar(value=ARCH_LABELS["cnn"])
        self.epochs_var = tk.StringVar(value="40")
        self.batch_var = tk.StringVar(value="128")
        self.lr_var = tk.StringVar(value="0.001")
        self.workers_var = tk.StringVar(value="2")
        self.seed_var = tk.StringVar(value="42")
        self.early_var = tk.StringVar(value="0")
        self.history_var = tk.StringVar(value=str(self.app.saves_dir / "training_history.csv"))

        params = tk.Frame(body, bg=theme.PANEL)
        params.grid(row=2, column=0, sticky="ew", pady=(12, 0))
        for i in range(4):
            params.columnconfigure(i, weight=1, uniform="train-param")

        def cell(col: int, row: int, text: str, make) -> None:
            box = tk.Frame(params, bg=theme.PANEL)
            box.grid(row=row, column=col, sticky="ew", padx=(0 if col == 0 else 10, 0),
                     pady=(0 if row == 0 else 10, 0))
            theme.label(box, text, bg=theme.PANEL, fg=theme.MUTED, font="AppSmall").pack(
                anchor="w", pady=(0, 2))
            make(box).pack(fill="x")

        cell(0, 0, "Model type", lambda p: ttk.Combobox(
            p, textvariable=self.arch_var, values=tuple(ARCH_LABELS.values()), state="readonly"))
        cell(1, 0, "Epochs", lambda p: ttk.Entry(p, textvariable=self.epochs_var))
        cell(2, 0, "Batch size", lambda p: ttk.Entry(p, textvariable=self.batch_var))
        cell(3, 0, "Learning rate", lambda p: ttk.Entry(p, textvariable=self.lr_var))
        cell(0, 1, "Workers", lambda p: ttk.Entry(p, textvariable=self.workers_var))
        cell(1, 1, "Seed", lambda p: ttk.Entry(p, textvariable=self.seed_var))
        cell(2, 1, "Early stop (0 = off)", lambda p: ttk.Entry(p, textvariable=self.early_var))
        cell(3, 1, "History CSV", lambda p: ttk.Entry(p, textvariable=self.history_var))

        # Output and resume, side by side
        two = tk.Frame(body, bg=theme.PANEL)
        two.grid(row=3, column=0, sticky="ew", pady=(12, 0))
        two.columnconfigure(0, weight=1, uniform="train-two")
        two.columnconfigure(1, weight=1, uniform="train-two")

        self.out_var = tk.StringVar(value=str(self.app.saves_dir / "my_emotion_model.onnx"))
        left = tk.Frame(two, bg=theme.PANEL)
        left.grid(row=0, column=0, sticky="ew", padx=(0, 10))
        theme.label(left, "Save the model as (.onnx)", bg=theme.PANEL, fg=theme.MUTED,
                    font="AppSmall").pack(anchor="w", pady=(0, 3))
        r = tk.Frame(left, bg=theme.PANEL)
        r.pack(fill="x")
        r.columnconfigure(0, weight=1)
        ttk.Entry(r, textvariable=self.out_var).grid(row=0, column=0, sticky="ew")
        ttk.Button(r, text="Browse...", command=self._browse_out).grid(row=0, column=1, padx=(8, 0))

        self.resume_var = tk.StringVar(value="")
        right = tk.Frame(two, bg=theme.PANEL)
        right.grid(row=0, column=1, sticky="ew")
        theme.label(right, "Resume from a checkpoint (optional .pt)", bg=theme.PANEL, fg=theme.MUTED,
                    font="AppSmall").pack(anchor="w", pady=(0, 3))
        r = tk.Frame(right, bg=theme.PANEL)
        r.pack(fill="x")
        r.columnconfigure(0, weight=1)
        ttk.Entry(r, textvariable=self.resume_var).grid(row=0, column=0, sticky="ew")
        ttk.Button(r, text="Browse...", command=self._browse_resume).grid(row=0, column=1, padx=(8, 0))
        ttk.Button(r, text="Clear", command=lambda: self.resume_var.set("")).grid(row=0, column=2, padx=(8, 0))

        buttons = tk.Frame(body, bg=theme.PANEL)
        buttons.grid(row=4, column=0, sticky="ew", pady=(14, 0))
        self.start_btn = ttk.Button(buttons, text="Start training", style="Accent.TButton",
                                    command=self._on_start)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(buttons, text="Stop", command=self._stop_job, state="disabled")
        self.stop_btn.pack(side="left", padx=(8, 0))
        self.use_btn = ttk.Button(buttons, text="Use this model", command=self._use_model, state="disabled")
        self.use_btn.pack(side="left", padx=(8, 0))
        theme.label(buttons, "A GPU is about 20 times faster. A quick check: 2 epochs.", bg=theme.PANEL,
                    fg=theme.MUTED, font="AppSmall").pack(side="right")

        self.status_label = theme.label(self, "", fg=theme.MUTED, font="AppSmall", wrap=900)
        self.status_label.grid(row=3, column=0, sticky="ew", pady=(0, 8))

        log_card = theme.card(self)
        log_card.grid(row=4, column=0, sticky="nsew")
        log_card.columnconfigure(0, weight=1)
        log_card.rowconfigure(0, weight=1)
        self.log = theme.text_box(log_card, height=5, width=60, mono=True, wrap="word")
        self.log.configure(highlightthickness=0, bg=theme.PANEL)
        theme.set_text(self.log, "Training output appears here.")
        self.log.grid(row=0, column=0, sticky="nsew", padx=(10, 0), pady=10)
        bar = ttk.Scrollbar(log_card, orient="vertical", command=self.log.yview)
        bar.grid(row=0, column=1, sticky="ns", padx=(0, 4), pady=10)
        self.log.configure(yscrollcommand=bar.set)

    # ------------------------------------------------ dialogs

    def _browse_data_folder(self) -> None:
        path = filedialog.askdirectory(parent=self.winfo_toplevel(), title="Pick the FER-2013 folder",
                                       mustexist=True)
        if path:
            self.app.data_var.set(path)

    def _browse_data_file(self) -> None:
        path = filedialog.askopenfilename(parent=self.winfo_toplevel(), title="Pick fer2013.csv",
                                          filetypes=DATA_TYPES)
        if path:
            self.app.data_var.set(path)

    def _browse_resume(self) -> None:
        path = filedialog.askopenfilename(parent=self.winfo_toplevel(), title="Pick a checkpoint",
                                          filetypes=[("Checkpoint", "*.pt"), ("All files", "*.*")])
        if path:
            self.resume_var.set(path)

    def _browse_out(self) -> None:
        path = filedialog.asksaveasfilename(parent=self.winfo_toplevel(), title="Save the model as",
                                            initialdir=str(self.app.saves_dir),
                                            initialfile="my_emotion_model.onnx",
                                            defaultextension=".onnx",
                                            filetypes=[("ONNX model", "*.onnx")])
        if path:
            if Path(path).suffix.lower() != ".onnx":
                path += ".onnx"
            self.out_var.set(path)

    # ------------------------------------------------ form

    def _values(self) -> dict:
        return {
            "data": self.app.data_var.get(), "arch": ARCH_BY_LABEL.get(self.arch_var.get(), "cnn"),
            "epochs": self.epochs_var.get(), "batch": self.batch_var.get(), "lr": self.lr_var.get(),
            "workers": self.workers_var.get(), "seed": self.seed_var.get(),
            "early_stop": self.early_var.get(), "history": self.history_var.get(),
            "resume": self.resume_var.get(), "out": self.out_var.get(),
        }

    def _refresh_warnings(self) -> None:
        missing = app_tasks.missing_packages("train")
        if missing:
            self.warn_label.configure(
                text=f"Training needs extra packages: {', '.join(missing)}. Press 'Install training "
                     "packages' to download them. PyTorch is large (about 200 MB or more) and may take a few minutes.")
            if not self.warn_card.winfo_manager():
                self.warn_card.pack(fill="x", pady=(0, 10))
        else:
            if self.warn_card.winfo_manager():
                self.warn_card.pack_forget()

    def _install(self) -> None:
        if self.job is not None:
            return
        theme.set_text(self.log, "")
        self._append_log("Installing the packages training needs (PyTorch is large; this can take a few minutes)...\n")
        self._set_status("Installing training packages...", theme.WARN)
        self._start_job("install", app_tasks.pip_command())

    def _on_start(self) -> None:
        if self.job is not None:
            return
        values = self._values()
        args, err = app_tasks.parse_train_form(values)
        if err:
            self._set_status(err, theme.DANGER)
            return
        missing = app_tasks.missing_packages("train")
        if missing:
            self._set_status("Training needs extra packages: " + ", ".join(missing) +
                             ". Press 'Install training packages' first.", theme.DANGER)
            return
        self._last_out = str(app_store.resolve_user_path(values["out"]))
        self._last_history = str(app_store.resolve_user_path(values["history"])) if values["history"].strip() else ""
        self._use_ready = False
        theme.set_text(self.log, "")
        self._append_log("Starting training. You can keep using the other tabs while it runs.\n\n")
        self._set_status("Training... Read the log below for each epoch.", theme.WARN)
        self._start_job("train", app_tasks.train_command(args))

    def _use_model(self) -> None:
        if not self._last_out:
            return
        self.app.update_settings(model=self._last_out)
        self.app.settings_tab.refresh()
        self._set_status(f"The app now uses {Path(self._last_out).name}. Stop and start the camera to load it.",
                         theme.OK)

    # ------------------------------------------------ job state

    def _set_busy(self, busy: bool) -> None:
        self.start_btn.configure(state="disabled" if busy else "normal")
        self.stop_btn.configure(state="normal" if busy else "disabled")
        self.install_btn.configure(state="disabled" if busy else "normal")
        self.use_btn.configure(state="normal" if (not busy and self._use_ready) else "disabled")
        self.state_label.configure(text="Working..." if busy else "Idle", fg=theme.WARN if busy else theme.MUTED)

    def _append_log(self, text: str) -> None:
        theme.add_text(self.log, text + "\n")

    def _set_status(self, text: str, color: str = theme.MUTED) -> None:
        self.status_label.configure(text=text, fg=color)

    def _on_job_done(self, kind: str, code: int, stopped: bool) -> None:
        if kind == "install":
            missing = app_tasks.missing_packages("train")
            self._refresh_warnings()
            if stopped:
                return
            if code == 0 and not missing:
                self._append_log("[Packages installed]")
                self._set_status("Training packages are installed. Press 'Start training' when you are ready.", theme.OK)
            elif code == 0:
                self._set_status("The install finished, but these packages are still missing: " +
                                 ", ".join(missing) + ".", theme.DANGER)
            else:
                self._set_status(f"The package install failed (exit code {code}). Read the log above.", theme.DANGER)
            return
        if kind == "train":
            self._refresh_warnings()
            if stopped:
                return
            if code == 0:
                self._use_ready = True
                self._append_log("[Training finished]")
                self._set_status(f"Training finished. Press 'Use this model' to use {Path(self._last_out).name} "
                                 "in the app.", theme.OK)
                self.app.compare_tab.set_model(self._last_out)
            else:
                self._append_log(f"[Failed: exit code {code}]")
                self._set_status(f"Training stopped with an error (exit code {code}). Read the log above.",
                                 theme.DANGER)
            self._set_busy(False)


class CompareTab(JobTab):
    """Score your trained model and FER+ on the same FER-2013 test faces."""

    def __init__(self, parent, app):
        super().__init__(parent, app)
        self._last_out = ""
        self._build()
        self._refresh_warnings()

    def set_model(self, path: str) -> None:
        self.model_var.set(str(path))

    # ------------------------------------------------ layout

    def _build(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(5, weight=1)

        header = ttk.Frame(self)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        header.columnconfigure(0, weight=1)
        theme.label(header, "Compare with FER+", font="AppHeading").grid(row=0, column=0, sticky="w")
        self.state_label = theme.label(header, "Idle", fg=theme.MUTED, font="AppBodyBold")
        self.state_label.grid(row=0, column=1, sticky="e")
        theme.label(self,
                    "Scores your trained model and the pretrained FER+ model on the same FER-2013 test faces: "
                    "accuracy, macro F1 and how often each emotion is recognised.",
                    fg=theme.MUTED, font="AppSmall", wrap=900).grid(row=1, column=0, sticky="ew", pady=(0, 10))

        self.warn_holder = ttk.Frame(self)
        self.warn_holder.grid(row=2, column=0, sticky="ew")
        self.warn_card = tk.Frame(self.warn_holder, bg=WARN_BG, highlightbackground=theme.WARN,
                                  highlightthickness=1)
        wrow = tk.Frame(self.warn_card, bg=WARN_BG)
        wrow.pack(fill="x", padx=14, pady=10)
        wrow.columnconfigure(0, weight=1)
        self.warn_label = theme.label(wrow, "", bg=WARN_BG, fg=theme.WARN, font="AppSmall", wrap=680)
        self.warn_label.grid(row=0, column=0, sticky="w")
        self.install_btn = ttk.Button(wrow, text="Install training packages", command=self._install)
        self.install_btn.grid(row=0, column=1, sticky="e", padx=(12, 0))

        form = theme.card(self)
        form.grid(row=3, column=0, sticky="ew", pady=(0, 8))
        body = tk.Frame(form, bg=theme.PANEL)
        body.pack(fill="x", padx=16, pady=12)
        body.columnconfigure(0, weight=1)

        theme.label(body, "FER-2013 data: the folder with train/ and test/, or the fer2013.csv file",
                    bg=theme.PANEL, fg=theme.MUTED, font="AppSmall").grid(row=0, column=0, sticky="w", pady=(0, 3))
        r = tk.Frame(body, bg=theme.PANEL)
        r.grid(row=1, column=0, sticky="ew")
        r.columnconfigure(0, weight=1)
        ttk.Entry(r, textvariable=self.app.data_var).grid(row=0, column=0, sticky="ew")
        ttk.Button(r, text="Folder...", command=self._browse_data_folder).grid(row=0, column=1, padx=(8, 0))
        ttk.Button(r, text="CSV file...", command=self._browse_data_file).grid(row=0, column=2, padx=(8, 0))

        theme.label(body, "Your model (.onnx, with its .json label file in the same folder)",
                    bg=theme.PANEL, fg=theme.MUTED, font="AppSmall").grid(row=2, column=0, sticky="w", pady=(10, 3))
        self.model_var = tk.StringVar(value=str(self.app.saves_dir / "my_emotion_model.onnx"))
        r = tk.Frame(body, bg=theme.PANEL)
        r.grid(row=3, column=0, sticky="ew")
        r.columnconfigure(0, weight=1)
        ttk.Entry(r, textvariable=self.model_var).grid(row=0, column=0, sticky="ew")
        ttk.Button(r, text="Browse...", command=self._browse_model).grid(row=0, column=1, padx=(8, 0))

        self.limit_var = tk.StringVar(value="0")
        self.out_var = tk.StringVar(value=str(self.app.saves_dir / "comparison.md"))
        two = tk.Frame(body, bg=theme.PANEL)
        two.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        two.columnconfigure(0, weight=1, uniform="cmp")
        two.columnconfigure(1, weight=2, uniform="cmp")
        left = tk.Frame(two, bg=theme.PANEL)
        left.grid(row=0, column=0, sticky="ew", padx=(0, 10))
        theme.label(left, "Limit: 0 = all test faces", bg=theme.PANEL, fg=theme.MUTED,
                    font="AppSmall").pack(anchor="w", pady=(0, 3))
        r = tk.Frame(left, bg=theme.PANEL)
        r.pack(fill="x")
        r.columnconfigure(0, weight=1)
        ttk.Entry(r, textvariable=self.limit_var).grid(row=0, column=0, sticky="ew")
        right = tk.Frame(two, bg=theme.PANEL)
        right.grid(row=0, column=1, sticky="ew")
        theme.label(right, "Save the table as (.md)", bg=theme.PANEL, fg=theme.MUTED,
                    font="AppSmall").pack(anchor="w", pady=(0, 3))
        r = tk.Frame(right, bg=theme.PANEL)
        r.pack(fill="x")
        r.columnconfigure(0, weight=1)
        ttk.Entry(r, textvariable=self.out_var).grid(row=0, column=0, sticky="ew")
        ttk.Button(r, text="Browse...", command=self._browse_out).grid(row=0, column=1, padx=(8, 0))

        buttons = tk.Frame(body, bg=theme.PANEL)
        buttons.grid(row=5, column=0, sticky="ew", pady=(14, 0))
        self.start_btn = ttk.Button(buttons, text="Compare", style="Accent.TButton", command=self._on_start)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(buttons, text="Stop", command=self._stop_job, state="disabled")
        self.stop_btn.pack(side="left", padx=(8, 0))
        self.report_btn = ttk.Button(buttons, text="Open comparison", command=self._open_report, state="disabled")
        self.report_btn.pack(side="left", padx=(8, 0))
        theme.label(buttons, "500 faces is a quick check. The full test set gives numbers you can trust.",
                    bg=theme.PANEL, fg=theme.MUTED, font="AppSmall").pack(side="right")

        self.status_label = theme.label(self, "", fg=theme.MUTED, font="AppSmall", wrap=900)
        self.status_label.grid(row=4, column=0, sticky="ew", pady=(0, 8))

        log_card = theme.card(self)
        log_card.grid(row=5, column=0, sticky="nsew")
        log_card.columnconfigure(0, weight=1)
        log_card.rowconfigure(0, weight=1)
        self.log = theme.text_box(log_card, height=5, width=60, mono=True, wrap="word")
        self.log.configure(highlightthickness=0, bg=theme.PANEL)
        theme.set_text(self.log, "The comparison table appears here.")
        self.log.grid(row=0, column=0, sticky="nsew", padx=(10, 0), pady=10)
        bar = ttk.Scrollbar(log_card, orient="vertical", command=self.log.yview)
        bar.grid(row=0, column=1, sticky="ns", padx=(0, 4), pady=10)
        self.log.configure(yscrollcommand=bar.set)

    # ------------------------------------------------ dialogs

    def _browse_data_folder(self) -> None:
        path = filedialog.askdirectory(parent=self.winfo_toplevel(), title="Pick the FER-2013 folder",
                                       mustexist=True)
        if path:
            self.app.data_var.set(path)

    def _browse_data_file(self) -> None:
        path = filedialog.askopenfilename(parent=self.winfo_toplevel(), title="Pick fer2013.csv",
                                          filetypes=DATA_TYPES)
        if path:
            self.app.data_var.set(path)

    def _browse_model(self) -> None:
        path = filedialog.askopenfilename(parent=self.winfo_toplevel(), title="Pick your trained model",
                                          filetypes=[("ONNX model", "*.onnx"), ("All files", "*.*")])
        if path:
            self.model_var.set(path)

    def _browse_out(self) -> None:
        path = filedialog.asksaveasfilename(parent=self.winfo_toplevel(), title="Save the table as",
                                            initialdir=str(self.app.saves_dir), initialfile="comparison.md",
                                            defaultextension=".md", filetypes=[("Markdown", "*.md")])
        if path:
            if Path(path).suffix.lower() != ".md":
                path += ".md"
            self.out_var.set(path)

    def _open_report(self) -> None:
        if self._last_out and not self.app.open_path(self._last_out):
            self._set_status(f"Could not open {self._last_out}.", theme.DANGER)

    # ------------------------------------------------ form

    def _refresh_warnings(self) -> None:
        missing = app_tasks.missing_packages("compare")
        if missing:
            self.warn_label.configure(
                text=f"Comparing needs: {', '.join(missing)}. Press 'Install training packages' to download it.")
            if not self.warn_card.winfo_manager():
                self.warn_card.pack(fill="x", pady=(0, 10))
        else:
            if self.warn_card.winfo_manager():
                self.warn_card.pack_forget()

    def _install(self) -> None:
        if self.job is not None:
            return
        theme.set_text(self.log, "")
        self._append_log("Installing the packages comparing needs...\n")
        self._set_status("Installing packages...", theme.WARN)
        self._start_job("install", app_tasks.pip_command())

    def _on_start(self) -> None:
        if self.job is not None:
            return
        values = {"data": self.app.data_var.get(), "model": self.model_var.get(),
                  "limit": self.limit_var.get(), "out": self.out_var.get()}
        args, err = app_tasks.parse_compare_form(values)
        if err:
            self._set_status(err, theme.DANGER)
            return
        missing = app_tasks.missing_packages("compare")
        if missing:
            self._set_status("Comparing needs: " + ", ".join(missing) +
                             ". Press 'Install training packages' first.", theme.DANGER)
            return
        out_raw = values["out"].strip()
        self._last_out = str(app_store.resolve_user_path(out_raw)) if out_raw else ""
        self.report_btn.configure(state="disabled")
        theme.set_text(self.log, "")
        self._append_log("Comparing your model with FER+. The first run downloads FER+ (about 34 MB) if needed.\n\n")
        self._set_status("Comparing... The table appears in the log below.", theme.WARN)
        self._start_job("compare", app_tasks.compare_command(args))

    # ------------------------------------------------ job state

    def _set_busy(self, busy: bool) -> None:
        self.start_btn.configure(state="disabled" if busy else "normal")
        self.stop_btn.configure(state="normal" if busy else "disabled")
        self.install_btn.configure(state="disabled" if busy else "normal")
        self.state_label.configure(text="Working..." if busy else "Idle", fg=theme.WARN if busy else theme.MUTED)

    def _append_log(self, text: str) -> None:
        theme.add_text(self.log, text + "\n")

    def _set_status(self, text: str, color: str = theme.MUTED) -> None:
        self.status_label.configure(text=text, fg=color)

    def _on_job_done(self, kind: str, code: int, stopped: bool) -> None:
        if kind == "install":
            self._refresh_warnings()
            if stopped:
                return
            if code == 0 and not app_tasks.missing_packages("compare"):
                self._append_log("[Packages installed]")
                self._set_status("Packages are installed. Press 'Compare' when you are ready.", theme.OK)
            else:
                self._set_status(f"The package install failed (exit code {code}). Read the log above.", theme.DANGER)
            return
        if kind == "compare" and not stopped:
            if code == 0:
                if self._last_out and Path(self._last_out).is_file():
                    self.report_btn.configure(state="normal")
                    self._append_log(f"[Saved {self._last_out}]")
                    self._set_status(f"Comparison finished. Saved to {self._last_out}.", theme.OK)
                else:
                    self._set_status("Comparison finished. Read the table in the log above.", theme.OK)
            else:
                self._append_log(f"[Failed: exit code {code}]")
                self._set_status(f"The comparison stopped with an error (exit code {code}). Read the log above.",
                                 theme.DANGER)
