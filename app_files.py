"""
app_files.py - the Files tab: run the detector on a photo or a video from your computer.

A photo is processed in a background thread, drawn with boxes / labels / emoji / bars,
saved into saves/, and its faces are listed on the right.

A video plays in the same worker as the live camera (LiveSession): same overlays, the
30-second mood timeline, a "Save a mood log" option, Play / Pause / Stop and screenshots.
"""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2

import app_store
import app_tasks
import app_theme as theme
from app_session import LiveSession, engine_key, error_text, load_detector, load_model
from emotion_cam import process
from emotion_model import EMOTIONS
from face_tracker import FaceTracker
from mood_log import seconds_text

PHOTO_TYPES = [("Photos", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"), ("All files", "*.*")]
VIDEO_TYPES = [("Videos", "*.mp4 *.avi *.mov *.mkv *.webm *.m4v *.wmv"), ("All files", "*.*")]

PHOTO_PLACEHOLDER = ("Open a photo or a video to begin.\n\n"
                     "Photos get boxes, labels, emoji and bar charts.\n"
                     "Videos play with the same overlays and can save a mood log.")
VIDEO_PLACEHOLDER = ("Open a video to begin.\n\n"
                     "The video plays at its own speed. Use 'Save a mood log' in the options\n"
                     "to keep a CSV and an HTML report of what the faces do.")


class FilesTab(ttk.Frame):
    """The Files page: photos and videos from your computer."""

    def __init__(self, parent, app):
        super().__init__(parent, padding=(16, 12, 16, 14))
        self.app = app
        self.mode: str | None = None       # "photo", "video" or None
        self.photo_path: str | None = None
        self.video_path: str | None = None
        # the video player
        self.session: LiveSession | None = None
        self._tick_id = None
        self._last_seq = -1
        self._had_error = False
        self._last_report = ""
        self._saved_this_run = False
        self._syncing = False
        self._photo_options = None         # (emoji, bars) of the last photo job that was started
        # the photo job (one at a time; the newest request wins)
        self._photo_job: app_tasks.BackgroundCall | None = None
        self._photo_poll_id = None
        self._photo_request = 0
        self._rerun = False
        self._engine = None                # (detector, model) cache, used only by the photo thread
        self._engine_key = None
        self._build()
        self._show_mode()

    # ------------------------------------------------ layout

    def _build(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        header = ttk.Frame(self)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        header.columnconfigure(0, weight=1)
        theme.label(header, "Photos and videos", font="AppHeading").grid(row=0, column=0, sticky="w")
        self.state_label = theme.label(header, "Nothing open", fg=theme.MUTED, font="AppBodyBold")
        self.state_label.grid(row=0, column=1, sticky="e")

        toolbar = ttk.Frame(self)
        toolbar.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        ttk.Button(toolbar, text="Open photo...", command=self.choose_photo).pack(side="left")
        ttk.Button(toolbar, text="Open video...", command=self.choose_video).pack(side="left", padx=(8, 0))
        self.file_label = theme.label(toolbar, "No file open", fg=theme.MUTED, font="AppSmall")
        self.file_label.pack(side="left", padx=(12, 0))

        left = ttk.Frame(self)
        left.grid(row=2, column=0, sticky="nsew", padx=(0, 14))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)
        self.view = theme.ImageCanvas(left, placeholder=PHOTO_PLACEHOLDER)
        self.view.grid(row=0, column=0, sticky="nsew")

        # Action bar under the picture: different buttons for photos and videos.
        self.photo_bar = ttk.Frame(left)
        ttk.Button(self.photo_bar, text="Run again", command=self.run_photo).pack(side="left")
        ttk.Button(self.photo_bar, text="Open saves folder",
                   command=lambda: self._open(self.app.saves_dir, "saves folder")).pack(side="left", padx=(8, 0))

        self.video_bar = ttk.Frame(left)
        self.play_btn = ttk.Button(self.video_bar, text="Play video", style="Accent.TButton",
                                   command=self.play_video)
        self.play_btn.pack(side="left")
        self.pause_btn = ttk.Button(self.video_bar, text="Pause", command=self.pause_video)
        self.pause_btn.pack(side="left", padx=(8, 0))
        self.stop_btn = ttk.Button(self.video_bar, text="Stop", command=self.stop_video)
        self.stop_btn.pack(side="left", padx=(8, 0))
        self.shot_btn = ttk.Button(self.video_bar, text="Screenshot", command=self.screenshot)
        self.shot_btn.pack(side="left", padx=(8, 0))
        self.report_btn = ttk.Button(self.video_bar, text="Open report", command=self.open_report)
        self.report_btn.pack(side="left", padx=(8, 0))

        self.notice_label = theme.label(left, "", fg=theme.MUTED, font="AppSmall", wrap=640)
        self.notice_label.grid(row=2, column=0, sticky="ew", pady=(8, 0))

        # Right card: options and details for the open file.
        side = theme.card(self)
        side.grid(row=2, column=1, sticky="nsew")
        body = tk.Frame(side, bg=theme.PANEL)
        body.pack(fill="both", expand=True, padx=16, pady=14)

        theme.label(body, "OPTIONS", bg=theme.PANEL, fg=theme.MUTED,
                    font="AppSmallBold").pack(fill="x", pady=(0, 4))
        s = self.app.settings
        self.emoji_var = tk.BooleanVar(value=bool(s["emoji"]))
        self.bars_var = tk.BooleanVar(value=bool(s["bars"]))
        self.timeline_var = tk.BooleanVar(value=bool(s["timeline"]))
        self.log_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(body, text="Cartoon emoji on each face", variable=self.emoji_var,
                        style="Card.TCheckbutton",
                        command=lambda: self._on_view_change("emoji")).pack(anchor="w")
        ttk.Checkbutton(body, text="Bar charts for each face", variable=self.bars_var,
                        style="Card.TCheckbutton",
                        command=lambda: self._on_view_change("bars")).pack(anchor="w")
        ttk.Checkbutton(body, text="Mood timeline while recording", variable=self.timeline_var,
                        style="Card.TCheckbutton",
                        command=lambda: self._on_view_change("timeline")).pack(anchor="w")
        self.empty_hint = theme.label(body, "Open a photo or a video to see its faces and details here.",
                                      bg=theme.PANEL, fg=theme.MUTED, font="AppSmall", wrap=280)
        self.empty_hint.pack(anchor="w", fill="x", pady=(14, 0))

        tk.Frame(body, bg=theme.BORDER, height=1).pack(fill="x", pady=12)

        # Photo details
        self.photo_info = tk.Frame(body, bg=theme.PANEL)
        theme.label(self.photo_info, "FACES IN THIS PHOTO", bg=theme.PANEL, fg=theme.MUTED,
                    font="AppSmallBold").pack(fill="x", pady=(0, 6))
        self.faces_text = theme.text_box(self.photo_info, height=7, width=32)
        theme.set_text(self.faces_text, "Open a photo to see its faces.")
        self.faces_text.pack(fill="both", expand=True)
        theme.label(self.photo_info, "The result image is saved in the saves/ folder. "
                                     "Use 'Run again' after changing the options.",
                    bg=theme.PANEL, fg=theme.MUTED, font="AppTiny", wrap=280).pack(anchor="w", pady=(8, 0))

        # Video details
        self.video_info = tk.Frame(body, bg=theme.PANEL)
        theme.label(self.video_info, "VIDEO", bg=theme.PANEL, fg=theme.MUTED,
                    font="AppSmallBold").pack(fill="x", pady=(0, 6))
        self.video_status = theme.label(self.video_info, "No video open.", bg=theme.PANEL,
                                        font="AppBodyBold", wrap=280)
        self.video_status.pack(anchor="w", fill="x")
        theme.label(self.video_info,
                    "The video plays at its own speed. Turn on the mood log to record what the "
                    "faces do; the CSV and HTML report are saved to saves/ when the video ends "
                    "or you press Stop.",
                    bg=theme.PANEL, fg=theme.MUTED, font="AppSmall", wrap=280).pack(anchor="w", pady=(6, 8))
        ttk.Checkbutton(self.video_info, text="Save a mood log for this video", variable=self.log_var,
                        style="Card.TCheckbutton").pack(anchor="w")
        theme.label(self.video_info, "Faces are sampled 4 times a second. The timeline strip "
                                     "shows the last 30 seconds of the largest face.",
                    bg=theme.PANEL, fg=theme.MUTED, font="AppTiny", wrap=280).pack(anchor="w", pady=(6, 0))

    # ------------------------------------------------ shared helpers

    def notice(self, text: str, color: str = theme.MUTED) -> None:
        self.notice_label.configure(text=text, fg=color)

    def _open(self, path, what: str) -> None:
        if not self.app.open_path(path):
            messagebox.showwarning("Open file", f"Could not open the {what}:\n{path}",
                                   parent=self.winfo_toplevel())

    def _show_mode(self) -> None:
        """Show the action bar and details that fit the current file type."""
        for bar in (self.photo_bar, self.video_bar):
            bar.grid_forget()
        for info in (self.photo_info, self.video_info):
            info.pack_forget()
        if self.mode is None:
            self.empty_hint.pack(anchor="w", fill="x", pady=(14, 0))
        else:
            self.empty_hint.pack_forget()
        if self.mode == "photo":
            self.photo_bar.grid(row=1, column=0, sticky="ew", pady=(10, 0))
            self.photo_info.pack(fill="both", expand=True)
            self.report_btn.configure(state="disabled")
            self.shot_btn.configure(state="normal")
        elif self.mode == "video":
            self.video_bar.grid(row=1, column=0, sticky="ew", pady=(10, 0))
            self.video_info.pack(fill="x")
        else:
            self.state_label.configure(text="Nothing open", fg=theme.MUTED)

    # ------------------------------------------------ photos

    def choose_photo(self) -> None:
        path = filedialog.askopenfilename(parent=self.winfo_toplevel(), title="Open a photo",
                                          filetypes=PHOTO_TYPES)
        if path:
            self.load_photo(path)

    def load_photo(self, path) -> None:
        path = str(path)
        self._stop_video()
        self._photo_request += 1
        self._rerun = False
        self.mode = "photo"
        self.photo_path = path
        self.video_path = None
        self._last_report = ""
        self._photo_options = None
        self.file_label.configure(text=path)
        self._show_mode()
        self.state_label.configure(text="Photo", fg=theme.MUTED)
        frame = app_store.read_image(path)
        if frame is None:
            self.view.clear("Could not read this photo.\n\nTry a JPG, PNG or BMP file.")
            theme.set_text(self.faces_text, "")
            self.notice(f"Could not read the photo {Path(path).name}. Try a JPG, PNG or BMP file.",
                        theme.DANGER)
            return
        self.view.set_frame(frame)
        theme.set_text(self.faces_text, "Looking for faces...")
        self.run_photo()

    def run_photo(self) -> None:
        """Start (or re-start) work on the open photo in a background thread."""
        if self.mode != "photo" or not self.photo_path:
            return
        if self._photo_job is not None:
            self._rerun = True   # a newer request wins when the current one finishes
            return
        self._photo_request += 1
        request = self._photo_request
        path = self.photo_path
        settings = dict(self.app.settings)
        emoji, bars = bool(self.emoji_var.get()), bool(self.bars_var.get())
        self._photo_options = (emoji, bars)
        self.notice(f"Working on {Path(path).name}...", theme.MUTED)
        job = app_tasks.BackgroundCall()
        self._photo_job = job
        job.start(lambda: self._process_photo(path, request, settings, bars, emoji))
        self._poll_photo()

    def _process_photo(self, path: str, request: int, settings: dict, bars: bool, emoji: bool) -> dict:
        """Runs in the photo thread. The engine cache is only touched from this thread."""
        frame = app_store.read_image(path)
        if frame is None:
            raise ValueError("Could not read this photo. Try a JPG, PNG or BMP file.")
        key = engine_key(settings)
        if self._engine is None or self._engine_key != key:
            self._engine = None
            model = load_model(settings)
            detector = load_detector(settings)
            self._engine = (detector, model)
            self._engine_key = key
        detector, model = self._engine
        tracker = FaceTracker(smoothing=0.0)  # one picture: nothing to smooth
        tracks = process(frame, detector, model, tracker, bool(bars), bool(emoji))
        faces = []
        for t in tracks:
            ranked = sorted(((e, float(p)) for e, p in zip(EMOTIONS, t.probs)), key=lambda kv: -kv[1])
            faces.append([(e, p) for e, p in ranked[:3]])
        out = app_store.new_photo_result_path(path, self.app.saves_dir)
        saved = app_store.write_image(out, frame)
        return {"path": path, "request": request, "frame": frame, "faces": faces,
                "out": str(out) if saved else "", "model": getattr(model, "name", "")}

    def _poll_photo(self) -> None:
        job = self._photo_job
        if job is None:
            return
        result = job.poll()
        if result is None:
            self._photo_poll_id = self.after(60, self._poll_photo)
            return
        self._photo_job = None
        if self._rerun:
            self._rerun = False
            self.run_photo()
            return
        if result[0] == "error":
            if self.mode == "photo":
                self.notice(f"Could not process the photo: {error_text(result[1])}", theme.DANGER)
                theme.set_text(self.faces_text, "The photo could not be processed.")
            return
        data = result[1]
        if self.mode != "photo" or data["request"] != self._photo_request:
            return  # the user opened something else in the meantime
        self.view.set_frame(data["frame"])
        faces = data["faces"]
        if faces:
            lines = []
            for i, top in enumerate(faces, 1):
                emo, prob = top[0]
                rest = ", ".join(f"{e} {p * 100:.0f}%" for e, p in top[1:])
                lines.append(f"Face {i}: {emo} {prob * 100:.0f}%   (then {rest})")
            theme.set_text(self.faces_text, "\n".join(lines))
            count = f"{len(faces)} face{'s' if len(faces) != 1 else ''} found"
        else:
            theme.set_text(self.faces_text, "No faces found. Try a clearer photo, more light, or a "
                                            "lower 'Smallest face' value in Settings.")
            count = "No faces found"
        if data["out"]:
            self.notice(f"{count}. Saved to saves/{Path(data['out']).name}",
                        theme.OK if faces else theme.MUTED)
        else:
            self.notice(f"{count}, but the result image could not be saved to saves/.", theme.WARN)

    def sync_from_settings(self) -> list[str]:
        """Copy the saved view options into the checkboxes. Returns the options that changed.

        A running video gets the changed options at once.
        """
        s = self.app.settings
        changed = []
        self._syncing = True
        try:
            for key, var in (("emoji", self.emoji_var), ("bars", self.bars_var),
                             ("timeline", self.timeline_var)):
                value = bool(s[key])
                if bool(var.get()) != value:
                    var.set(value)
                    changed.append(key)
        finally:
            self._syncing = False
        session = self.session
        if session is not None:
            for key in changed:
                session.send("option", key=key, value=bool(s[key]))
        return changed

    def on_shown(self) -> None:
        """Called when the Files tab is opened: catch up with options changed in other tabs."""
        self.sync_from_settings()
        if self.mode == "photo" and self.photo_path and self._photo_options is not None:
            current = (bool(self.emoji_var.get()), bool(self.bars_var.get()))
            if current != self._photo_options:
                self.run_photo()   # draw the open photo again with the new options

    def _on_view_change(self, key: str) -> None:
        var = {"emoji": self.emoji_var, "bars": self.bars_var, "timeline": self.timeline_var}[key]
        value = bool(var.get())
        if not self._syncing:
            self.app.set_setting(key, value)   # saved settings feed both the Live and Files tabs
        if self.session is not None:
            self.session.send("option", key=key, value=value)
        if key in ("emoji", "bars") and self.mode == "photo" and self.photo_path:
            self.run_photo()

    # ------------------------------------------------ videos

    def choose_video(self) -> None:
        path = filedialog.askopenfilename(parent=self.winfo_toplevel(), title="Open a video",
                                          filetypes=VIDEO_TYPES)
        if path:
            self.load_video(path)

    def load_video(self, path) -> None:
        path = str(path)
        self._stop_video()
        self._photo_request += 1   # make a running photo job's result stale
        self._rerun = False
        self.mode = "video"
        self.video_path = path
        self.photo_path = None
        self._last_report = ""
        self._photo_options = None
        self.file_label.configure(text=path)
        self._show_mode()
        self._preview_first_frame(path)

    def _preview_first_frame(self, path: str) -> None:
        cap = cv2.VideoCapture(path)
        ok, frame, info = False, None, ""
        try:
            if cap.isOpened():
                ok, frame = cap.read()
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
                if ok and frame is not None:
                    h, w = frame.shape[:2]
                    bits = [f"{w} x {h}"]
                    if fps > 0 and count > 0:
                        bits.append(seconds_text(count / fps))
                    info = "  |  ".join(bits)
        finally:
            cap.release()
        self.play_btn.configure(text="Play video", style="Accent.TButton")
        self.pause_btn.configure(text="Pause", state="disabled")
        self.stop_btn.configure(state="disabled")
        self.report_btn.configure(state="disabled")
        if ok and frame is not None:
            self.view.set_frame(frame)
            self.shot_btn.configure(state="normal")
            self.video_status.configure(text=f"{Path(path).name}" + (f"\n{info}" if info else ""))
            self.state_label.configure(text="Video ready", fg=theme.MUTED)
            self.notice("Press 'Play video' to start.", theme.MUTED)
        else:
            self.view.clear(VIDEO_PLACEHOLDER)
            self.shot_btn.configure(state="disabled")
            self.play_btn.configure(state="disabled")
            self.video_status.configure(text=f"{Path(path).name}\nCould not read this file.")
            self.state_label.configure(text="Video", fg=theme.MUTED)
            self.notice(f"Could not read the video {Path(path).name}. Try MP4, AVI or MOV.", theme.DANGER)

    def play_video(self) -> None:
        if self.session is not None or self.mode != "video" or not self.video_path:
            return
        self._had_error = False
        self._last_seq = -1
        self._saved_this_run = False
        self._last_report = ""
        self.report_btn.configure(state="disabled")
        settings = dict(self.app.settings)
        settings.update({"emoji": bool(self.emoji_var.get()), "bars": bool(self.bars_var.get()),
                         "timeline": bool(self.timeline_var.get()), "mirror": False})
        self.session = LiveSession(("video", self.video_path), settings, self.app.saves_dir)
        self.session.start()
        if self.log_var.get():
            self.session.send("log_start")
        self.state_label.configure(text="Starting...", fg=theme.WARN)
        self.notice("Opening the video...", theme.MUTED)
        self.play_btn.configure(state="disabled")
        self.pause_btn.configure(text="Pause", state="normal")
        self.stop_btn.configure(state="normal")
        self.shot_btn.configure(state="normal")
        self._schedule_tick()

    def pause_video(self) -> None:
        session = self.session
        if session is None:
            return
        if session.snapshot().get("paused"):
            session.send("resume")
            self.pause_btn.configure(text="Pause")
        else:
            session.send("pause")
            self.pause_btn.configure(text="Resume")

    def stop_video(self) -> None:
        """The Stop button: end the video but keep the last picture on screen."""
        self._stop_video()

    def _stop_video(self) -> None:
        session = self.session
        if session is None:
            return
        session.stop(wait=2.0)
        self._drain_events()
        if self.session is not None:  # the worker was still busy loading the model
            self._end_video("stopped")

    def screenshot(self) -> None:
        if self.session is not None:
            self.session.send("screenshot")
            return
        frame = self.view.current_frame()
        if frame is None:
            return
        path = app_store.new_screenshot_path(self.app.saves_dir)
        ok = app_store.write_image(path, frame)
        if ok:
            self.notice(f"Saved screenshot: saves/{path.name}", theme.OK)
        else:
            self.notice("Could not save the screenshot to the saves folder.", theme.DANGER)

    def open_report(self) -> None:
        if self._last_report:
            self._open(self._last_report, "report")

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
        self._schedule_tick()

    def _drain_events(self) -> None:
        session = self.session
        if session is None:
            return
        for ev in session.events():
            kind = ev[0]
            if kind == "status":
                self.notice(ev[1], theme.MUTED)
            elif kind == "started":
                self.state_label.configure(text="Playing", fg=theme.OK)
                self.notice("Playing. Press 'Pause' to freeze the picture or 'Stop' to end.", theme.MUTED)
            elif kind == "error":
                self._had_error = True
                self.state_label.configure(text="Error", fg=theme.DANGER)
                self.notice(ev[1], theme.DANGER)
                messagebox.showerror("Video", ev[1], parent=self.winfo_toplevel())
            elif kind == "ended":
                self._end_video(ev[1])
                return
            elif kind == "recording":
                if ev[1]:
                    self.notice(f"Recording a mood log to saves/{Path(ev[2]).name}.", theme.MUTED)
            elif kind == "log_saved":
                self._saved_this_run = True
                self._last_report = ev[2]
                self.report_btn.configure(state="normal")
                self.notice(f"Saved the mood log and report to saves/ "
                            f"({Path(ev[1]).name} and {Path(ev[2]).name}).", theme.OK)
                self.app.on_log_saved()
            elif kind == "log_empty":
                self.notice("Nothing was recorded, so no mood log was written.", theme.MUTED)
            elif kind == "log_error":
                self.notice(ev[1], theme.DANGER)
                messagebox.showerror("Mood log", ev[1], parent=self.winfo_toplevel())
            elif kind == "screenshot":
                path, ok = ev[1], ev[2]
                if ok:
                    self.notice(f"Saved screenshot: saves/{Path(path).name}", theme.OK)
                elif not path:
                    self.notice("The picture is not ready yet. Press Screenshot again in a moment.",
                                theme.WARN)
                else:
                    self.notice(f"Could not save the screenshot to {path}.", theme.DANGER)
            elif kind == "paused":
                self.pause_btn.configure(text="Resume" if ev[1] else "Pause")
                if not self._had_error:
                    if ev[1]:
                        self.state_label.configure(text="Paused", fg=theme.WARN)
                    else:
                        self.state_label.configure(text="Playing", fg=theme.OK)

    def _end_video(self, reason: str) -> None:
        self.session = None
        if self._tick_id is not None:
            try:
                self.after_cancel(self._tick_id)
            except tk.TclError:
                pass
            self._tick_id = None
        self.pause_btn.configure(text="Pause", state="disabled")
        self.stop_btn.configure(state="disabled")
        self.shot_btn.configure(state="normal" if self.view.current_frame() is not None else "disabled")
        if self.mode == "video" and self.video_path:
            self.play_btn.configure(text="Play again", style="Accent.TButton", state="normal")
        if not self._had_error:
            if reason == "video_ended":
                self.state_label.configure(text="Finished", fg=theme.MUTED)
                if not self._saved_this_run:
                    self.notice("Video finished. Press 'Play again' to watch it again.", theme.MUTED)
            else:
                self.state_label.configure(text="Stopped", fg=theme.MUTED)
                if not self._saved_this_run:
                    self.notice("Video stopped. Press 'Play again' to watch it again.", theme.MUTED)

    def shutdown(self) -> None:
        session = self.session
        self.session = None
        if session is not None:
            session.stop(wait=1.0)
