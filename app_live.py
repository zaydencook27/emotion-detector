"""
app_live.py - the Live tab of the desktop app: the camera picture, view toggles and game.

The heavy work (loading the model, reading frames, recording, the game) happens in
LiveSession in app_session.py. This file only builds the page and drives the worker
from the window: Start / Stop, Screenshot, Start recording, the view checkboxes, the
Smoothing slider and the game button.
"""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import app_store
import app_theme as theme
from app_session import LiveSession
from game import load_best


# ---------------------------------------------------------------- the Live tab

class LiveTab(ttk.Frame):
    """The camera page: big picture on the left, view toggles and the game on the right."""

    PLACEHOLDER = ("No camera running.\n\nPress 'Start camera' to begin.\n"
                   "The first start downloads the FER+ model (about 34 MB).")

    def __init__(self, parent, app):
        super().__init__(parent, padding=(16, 12, 16, 14))
        self.app = app
        self.session: LiveSession | None = None
        self._tick_id = None
        self._last_seq = -1
        self._had_error = False
        self._had_result = False
        self._syncing = False
        self._smooth_save_id = None
        self._last_report = ""
        self._build()
        self.sync_from_settings()
        self._refresh_best()

    # ------------------------------------------------ layout

    def _build(self) -> None:
        self.columnconfigure(0, weight=1)
        self.columnconfigure(1, weight=0)
        self.rowconfigure(1, weight=1)

        header = ttk.Frame(self)
        header.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        header.columnconfigure(0, weight=1)
        theme.label(header, "Live camera", font="AppHeading").grid(row=0, column=0, sticky="w")
        self.state_label = theme.label(header, "Stopped", fg=theme.MUTED, font="AppBodyBold")
        self.state_label.grid(row=0, column=1, sticky="e")

        left = ttk.Frame(self)
        left.grid(row=1, column=0, sticky="nsew", padx=(0, 14))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)
        self.view = theme.ImageCanvas(left, placeholder=self.PLACEHOLDER)
        self.view.grid(row=0, column=0, sticky="nsew")

        actions = ttk.Frame(left)
        actions.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        self.start_btn = ttk.Button(actions, text="Start camera", style="Accent.TButton",
                                    command=self.toggle_camera)
        self.start_btn.pack(side="left")
        self.shot_btn = ttk.Button(actions, text="Screenshot", command=self.screenshot)
        self.shot_btn.pack(side="left", padx=(8, 0))
        self.rec_btn = ttk.Button(actions, text="Start recording", command=self.toggle_record)
        self.rec_btn.pack(side="left", padx=(8, 0))
        self.report_btn = ttk.Button(actions, text="Open report", command=self.open_report)
        self.report_btn.pack(side="left", padx=(8, 0))
        self.hud_label = theme.label(left, "", fg=theme.MUTED, font="AppSmall")

        self.hud_label.grid(row=2, column=0, sticky="ew", pady=(8, 0))

        side = theme.card(self)
        side.grid(row=1, column=1, sticky="nsew")
        body = tk.Frame(side, bg=theme.PANEL)
        body.pack(fill="both", expand=True, padx=16, pady=14)

        def section(text: str) -> None:
            theme.label(body, text, bg=theme.PANEL, fg=theme.MUTED, font="AppSmallBold").pack(
                fill="x", pady=(0, 4))

        def gap(px: int = 12) -> None:
            tk.Frame(body, bg=theme.PANEL, height=px).pack(fill="x")

        section("VIEW")
        self.emoji_var = tk.BooleanVar(value=False)
        self.bars_var = tk.BooleanVar(value=True)
        self.timeline_var = tk.BooleanVar(value=True)
        self.mirror_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(body, text="Cartoon emoji on each face", variable=self.emoji_var,
                        style="Card.TCheckbutton",
                        command=lambda: self.toggle_option("emoji", self.emoji_var.get())).pack(anchor="w")
        ttk.Checkbutton(body, text="Bar charts for each face", variable=self.bars_var,
                        style="Card.TCheckbutton",
                        command=lambda: self.toggle_option("bars", self.bars_var.get())).pack(anchor="w")
        ttk.Checkbutton(body, text="Mood timeline while recording", variable=self.timeline_var,
                        style="Card.TCheckbutton",
                        command=lambda: self.toggle_option("timeline", self.timeline_var.get())).pack(anchor="w")
        ttk.Checkbutton(body, text="Mirror the camera picture", variable=self.mirror_var,
                        style="Card.TCheckbutton",
                        command=lambda: self.toggle_option("mirror", self.mirror_var.get())).pack(anchor="w")

        gap(10)
        row = tk.Frame(body, bg=theme.PANEL)
        row.pack(fill="x")
        theme.label(row, "Smoothing", bg=theme.PANEL).pack(side="left")
        self.smooth_val = theme.label(row, "0.70", bg=theme.PANEL, font="AppBodyBold")
        self.smooth_val.pack(side="right")
        self.smooth_var = tk.DoubleVar(value=0.7)
        self.smooth = ttk.Scale(body, from_=0.0, to=0.95, variable=self.smooth_var,
                                command=self._on_smooth)
        self.smooth.pack(fill="x", pady=(5, 0))
        self.smooth.bind("<ButtonRelease-1>", self._save_smoothing)
        self.smooth.bind("<KeyRelease>", self._save_smoothing)
        theme.label(body, "0 = jumpy labels, 0.95 = very steady", bg=theme.PANEL, fg=theme.MUTED,
                    font="AppTiny").pack(anchor="w", pady=(2, 0))

        gap(12)
        tk.Frame(body, bg=theme.BORDER, height=1).pack(fill="x")
        gap(12)
        section("HOLD-THAT-FACE GAME")
        self.best_label = theme.label(body, "Best score: 0", bg=theme.PANEL, font="AppBodyBold")
        self.best_label.pack(anchor="w")
        self.game_info = theme.label(body, "Make the face shown at the top and hold it for 1 second.",
                                     bg=theme.PANEL, fg=theme.MUTED, font="AppSmall", wrap=250)
        self.game_info.pack(anchor="w", pady=(4, 6))
        self.game_btn = ttk.Button(body, text="Start game", command=self.toggle_game)
        self.game_btn.pack(anchor="w")

        gap(12)
        tk.Frame(body, bg=theme.BORDER, height=1).pack(fill="x")
        gap(12)
        theme.label(body, "Camera, face detector and model are in Settings.", bg=theme.PANEL,
                    fg=theme.MUTED, font="AppSmall", wrap=250).pack(anchor="w")
        ttk.Button(body, text="Open settings", style="Link.TButton",
                   command=lambda: self.app.show_tab("settings")).pack(anchor="w", pady=(2, 0))

        gap(10)
        self.notice_label = theme.label(body, "", bg=theme.PANEL, fg=theme.MUTED, font="AppSmall",
                                        wrap=252)
        self.notice_label.pack(anchor="w", fill="x")

        self._set_session_buttons(False)

    # ------------------------------------------------ settings sync

    def sync_from_settings(self) -> None:
        """Copy the settings into the checkboxes and slider (and into the running camera)."""
        s = self.app.settings
        self._syncing = True
        try:
            self.emoji_var.set(bool(s["emoji"]))
            self.bars_var.set(bool(s["bars"]))
            self.timeline_var.set(bool(s["timeline"]))
            self.mirror_var.set(bool(s["mirror"]))
            self.smooth_var.set(float(s["smoothing"]))
            self.smooth_val.configure(text=f"{float(s['smoothing']):.2f}")
        finally:
            self._syncing = False
        if self.session is not None:
            for key, value in (("emoji", s["emoji"]), ("bars", s["bars"]),
                               ("timeline", s["timeline"]), ("mirror", s["mirror"])):
                self.session.send("option", key=key, value=bool(value))
            self.session.send("smoothing", value=float(s["smoothing"]))

    def toggle_option(self, key: str, value: bool) -> None:
        self.app.set_setting(key, bool(value))

    def _smooth_value(self) -> float:
        try:
            v = float(self.smooth_var.get())
        except (tk.TclError, ValueError):
            v = 0.7
        return round(max(0.0, min(0.95, v)) * 20) / 20

    def _on_smooth(self, _value=None) -> None:
        if self._syncing:
            return
        v = self._smooth_value()
        self.smooth_val.configure(text=f"{v:.2f}")
        if self.session is not None:
            self.session.send("smoothing", value=v)
        # Save shortly after the last change: dragging the slider does not write the settings
        # file on every step, but a click or an arrow key is still saved.
        if self._smooth_save_id is not None:
            try:
                self.after_cancel(self._smooth_save_id)
            except tk.TclError:
                pass
        self._smooth_save_id = self.after(250, self._save_smoothing)

    def _save_smoothing(self, _event=None) -> None:
        if self._smooth_save_id is not None:
            try:
                self.after_cancel(self._smooth_save_id)
            except tk.TclError:
                pass
            self._smooth_save_id = None
        if self._syncing:
            return
        v = self._smooth_value()
        if abs(float(self.app.settings["smoothing"]) - v) > 1e-9:
            self.app.set_setting("smoothing", v)

    # ------------------------------------------------ camera control

    def toggle_camera(self) -> None:
        if self.session is not None:
            self.stop_camera()
        else:
            self.start_camera()

    def start_camera(self, then_log: bool = False, then_game: bool = False) -> None:
        if self.session is not None:
            snap = self.session.snapshot()
            if then_log and not snap.get("recording"):
                self.session.send("log_start")
            if then_game and not snap.get("game_active"):
                self.session.send("game_toggle")
            return
        self._had_error = False
        self._had_result = False
        self._last_seq = -1
        self.notice("", theme.MUTED)
        self.hud_label.configure(text="")
        self.state_label.configure(text="Starting...", fg=theme.WARN)
        self.view.clear("Starting...\n\nLoading the model and opening the camera.")
        source = ("camera", int(self.app.settings.get("camera", 0)))
        self.session = LiveSession(source, self.app.settings, self.app.saves_dir)
        self.session.start()
        if then_log:
            self.session.send("log_start")
        if then_game:
            self.session.send("game_toggle")
        self.start_btn.configure(text="Stop camera", style="TButton")
        self._set_session_buttons(True)
        self._schedule_tick()

    def stop_camera(self) -> None:
        session = self.session
        if session is None:
            return
        session.stop(wait=2.0)
        self._drain_events()
        if self.session is not None:  # the worker was still busy loading the model
            self._end_session("stopped")

    def stop_recording(self) -> None:
        if self.session is not None and self.session.snapshot().get("recording"):
            self.session.send("log_stop")

    def toggle_record(self) -> None:
        if self.session is None:
            return
        if self.session.snapshot().get("recording"):
            self.session.send("log_stop")
        else:
            self.session.send("log_start")

    def toggle_game(self) -> None:
        if self.session is not None:
            self.session.send("game_toggle")

    def screenshot(self) -> None:
        if self.session is not None:
            self.session.send("screenshot")

    def open_report(self) -> None:
        if self._last_report:
            self.app.open_path(self._last_report)

    def shutdown(self) -> None:
        if self.session is not None:
            self.session.stop(wait=1.0)
            self.session = None

    # ------------------------------------------------ UI state

    def _set_session_buttons(self, running: bool) -> None:
        state = "normal" if running else "disabled"
        self.shot_btn.configure(state=state)
        self.rec_btn.configure(state=state)
        self.game_btn.configure(state=state)
        self.report_btn.configure(state="normal" if self._last_report else "disabled")
        if not running:
            self.rec_btn.configure(text="Start recording")
            self.game_btn.configure(text="Start game")
            self.game_info.configure(text="Make the face shown at the top and hold it for 1 second.")

    def notice(self, text: str, color: str = theme.MUTED) -> None:
        self.notice_label.configure(text=text, fg=color)

    def _refresh_best(self) -> None:
        best = load_best(self.app.saves_dir / app_store.SCORES_FILE)
        if self.session is not None:
            best = max(best, int(self.session.snapshot().get("best", 0)))
        self.best_label.configure(text=f"Best score: {best}")

    def _schedule_tick(self) -> None:
        if self._tick_id is None:
            self._tick_id = self.after(33, self._tick)

    def _tick(self) -> None:
        self._tick_id = None
        session = self.session
        if session is None:
            return
        self._drain_events()
        if self.session is not session:
            return
        seq, frame = session.latest()
        if frame is not None and seq != self._last_seq:
            self._last_seq = seq
            self.view.set_frame(frame)
        snap = session.snapshot()
        hud = snap.get("hud") or ""
        if hud:
            self.hud_label.configure(text=("Recording  |  " if hud and snap.get("recording") else "") + hud)
        if snap.get("game_active"):
            self.game_btn.configure(text="Stop game")
            self.best_label.configure(text=f"Best score: {snap.get('best', 0)}")
            self.game_info.configure(
                text=f"Target: {snap.get('target', '')}  |  Score: {snap.get('score', 0)}  |  "
                     f"Streak: {snap.get('streak', 0)}")
        self._schedule_tick()

    def _drain_events(self) -> None:
        session = self.session
        if session is None:
            return
        for ev in session.events():
            kind = ev[0]
            if kind == "status":
                self.notice(ev[1], theme.MUTED)
                self.hud_label.configure(text=ev[1])
            elif kind == "started":
                self.state_label.configure(text="Running", fg=theme.OK)
                self.notice("Camera is running. The first frame can take a moment.", theme.MUTED)
            elif kind == "error":
                self._had_error = True
                self.state_label.configure(text="Error", fg=theme.DANGER)
                self.notice(ev[1], theme.DANGER)
                self.hud_label.configure(text="")
                messagebox.showerror("Live camera", ev[1], parent=self.winfo_toplevel())
            elif kind == "ended":
                self._end_session(ev[1])
                return
            elif kind == "recording":
                if ev[1]:
                    self.rec_btn.configure(text="Stop and save")
                    self.state_label.configure(text="Recording", fg=theme.DANGER)
                    self.notice(f"Recording to saves/{Path(ev[2]).name}. "
                                "Press 'Stop and save' to write it.", theme.MUTED)
                else:
                    self.rec_btn.configure(text="Start recording")
                    if not self._had_error:
                        self.state_label.configure(text="Running", fg=theme.OK)
            elif kind == "log_saved":
                self._had_result = True
                self._last_report = ev[2]
                self.report_btn.configure(state="normal")
                self.notice(f"Saved the mood log and report to saves/ "
                            f"({Path(ev[1]).name} and {Path(ev[2]).name}).", theme.OK)
                self.app.on_log_saved()
            elif kind == "log_empty":
                self._had_result = True
                self.notice("Nothing was recorded, so no mood log was written.", theme.MUTED)
            elif kind == "log_error":
                self._had_result = True
                self.notice(ev[1], theme.DANGER)
                messagebox.showerror("Mood log", ev[1], parent=self.winfo_toplevel())
            elif kind == "game":
                self.game_btn.configure(text="Stop game")
                self.best_label.configure(text=f"Best score: {ev[3]}")
                self.notice(f"Game started: make a {ev[2]} face and hold it for 1 second.", theme.MUTED)
            elif kind == "game_stopped":
                score, best, bested = ev[1], ev[2], ev[3]
                self._had_result = True
                self.game_btn.configure(text="Start game")
                self.best_label.configure(text=f"Best score: {best}")
                self.game_info.configure(text="Make the face shown at the top and hold it for 1 second.")
                text = f"Game over. Score {score}. Best {best}." + (" New best!" if bested else "")
                self.notice(text, theme.OK if bested else theme.MUTED)
                self.app.on_game_changed()
            elif kind == "screenshot":
                path, ok = ev[1], ev[2]
                self._had_result = True
                if ok:
                    self.notice(f"Saved screenshot: saves/{Path(path).name}", theme.OK)
                elif not path:
                    self.notice("The picture is not ready yet. Press Screenshot again in a moment.",
                                theme.WARN)
                else:
                    self.notice(f"Could not save the screenshot to {path}.", theme.DANGER)
                    messagebox.showerror("Screenshot", f"Could not save the screenshot to\n{path}",
                                         parent=self.winfo_toplevel())

    def _end_session(self, reason: str) -> None:
        self.session = None
        self.start_btn.configure(text="Start camera", style="Accent.TButton")
        self._set_session_buttons(False)
        if self._tick_id is not None:
            try:
                self.after_cancel(self._tick_id)
            except tk.TclError:
                pass
            self._tick_id = None
        if not self._had_error:
            self.state_label.configure(text="Stopped", fg=theme.MUTED)
            self.hud_label.configure(text="")
            self.view.clear("Camera stopped.\n\nPress 'Start camera' to begin again.")
            if reason == "stopped" and not self._had_result:
                self.notice("", theme.MUTED)
        self._refresh_best()
