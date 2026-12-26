"""
app.py - the Emotion Detector desktop app (Tkinter).

Run it:
    python app.py

or double-click "Emotion Detector.bat" on Windows (it sets up .venv on first use).

The window has tabs across the top:
    Home       pick a camera, a photo or a video, then start
    Live       the webcam view with emoji, bars, timeline, screenshots, mood log and game
    Files      run the detector on a photo or a video file from your computer
    Mood log   saved sessions, their details, and the HTML reports
    Game       hold-that-face: best score, rules, Play now
    Train      train your own model on FER-2013 and watch the log
    Compare    score your model against the pretrained FER+ model
    Settings   camera number, face detector, smallest face, custom model, saves folder

Everything the app makes goes into ONE folder: saves/ inside the project.
The keyboard app (emotion_cam.py) still works on its own and is not changed.
"""

from __future__ import annotations

import sys
import traceback
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import app_store
import app_theme as theme
from app_files import FilesTab
from app_game import GameTab
from app_live import LiveTab
from app_mood import MoodTab
from app_settings import SettingsTab
from app_train import CompareTab, TrainTab
from game import load_best

__version__ = "1.0.0"
TAB_ORDER = ("home", "live", "files", "mood", "game", "train", "compare", "settings")


class HomeTab(ttk.Frame):
    """The first page: pick a camera, a photo or a video, then press Start."""

    def __init__(self, parent, app):
        super().__init__(parent, padding=(28, 22, 28, 18))
        self.app = app
        self._build()
        self.refresh()

    def _build(self) -> None:
        self.columnconfigure(0, weight=1)
        inner = ttk.Frame(self)
        inner.grid(row=0, column=0, sticky="nsew")
        inner.columnconfigure(0, weight=1)

        theme.label(inner, "Emotion Detector", font="AppTitle").grid(row=0, column=0, sticky="w")
        theme.label(inner,
                    "See faces and emotions in real time. Record your moods. Play a game. Train your own model.",
                    fg=theme.MUTED, font="AppSubtitle", wrap=900).grid(row=1, column=0, sticky="w", pady=(2, 18))

        cards = ttk.Frame(inner)
        cards.grid(row=2, column=0, sticky="ew")
        for i in range(3):
            cards.columnconfigure(i, weight=1, uniform="home-card")

        # Card 1: live camera
        c1 = theme.card(cards)
        c1.grid(row=0, column=0, sticky="nsew", padx=(0, 7))
        b1 = tk.Frame(c1, bg=theme.PANEL)
        b1.pack(fill="both", expand=True, padx=20, pady=18)
        theme.label(b1, "Live camera", bg=theme.PANEL, font="AppCardTitle").pack(anchor="w")
        self.camera_desc = theme.label(b1, "", bg=theme.PANEL, fg=theme.MUTED, font="AppSmall", wrap=262)
        self.camera_desc.pack(anchor="w", fill="x", pady=(6, 12))
        row = tk.Frame(b1, bg=theme.PANEL)
        row.pack(anchor="w")
        ttk.Button(row, text="Start camera", style="Accent.TButton", command=self._start_camera).pack(side="left")
        ttk.Button(row, text="Change", style="Link.TButton", command=lambda: self.app.show_tab("settings")).pack(
            side="left", padx=(6, 0))
        theme.label(b1, "Turn on emoji, bars, the timeline, the mood log or the game on the Live tab.",
                    bg=theme.PANEL, fg=theme.MUTED, font="AppTiny", wrap=262).pack(anchor="w", pady=(10, 0))

        # Card 2: photos and videos
        c2 = theme.card(cards)
        c2.grid(row=0, column=1, sticky="nsew", padx=7)
        b2 = tk.Frame(c2, bg=theme.PANEL)
        b2.pack(fill="both", expand=True, padx=20, pady=18)
        theme.label(b2, "Photos and videos", bg=theme.PANEL, font="AppCardTitle").pack(anchor="w")
        theme.label(b2,
                    "Open a photo or a video from your computer. The app draws boxes, labels, emoji and "
                    "bar charts, and saves the result in saves/. Videos can save a mood log too.",
                    bg=theme.PANEL, fg=theme.MUTED, font="AppSmall", wrap=262).pack(anchor="w", fill="x", pady=(6, 12))
        row = tk.Frame(b2, bg=theme.PANEL)
        row.pack(anchor="w")
        ttk.Button(row, text="Open photo...", style="Accent.TButton", command=self._open_photo).pack(side="left")
        ttk.Button(row, text="Open video...", command=self._open_video).pack(side="left", padx=(8, 0))

        # Card 3: saved sessions
        c3 = theme.card(cards)
        c3.grid(row=0, column=2, sticky="nsew", padx=(7, 0))
        b3 = tk.Frame(c3, bg=theme.PANEL)
        b3.pack(fill="both", expand=True, padx=20, pady=18)
        theme.label(b3, "Mood reports", bg=theme.PANEL, font="AppCardTitle").pack(anchor="w")
        self.sessions_count = theme.label(b3, "", bg=theme.PANEL, fg=theme.TEXT, font="AppBody", wrap=262)
        self.sessions_count.pack(anchor="w", fill="x", pady=(6, 2))
        theme.label(b3, "Read your saved sessions here, and open the HTML report in your browser.",
                    bg=theme.PANEL, fg=theme.MUTED, font="AppSmall", wrap=262).pack(anchor="w", fill="x", pady=(0, 12))
        row = tk.Frame(b3, bg=theme.PANEL)
        row.pack(anchor="w")
        ttk.Button(row, text="View mood log", style="Accent.TButton",
                   command=lambda: self.app.show_tab("mood")).pack(side="left")
        ttk.Button(b3, text="Open saves folder", style="Link.TButton",
                   command=self._open_saves).pack(anchor="w", pady=(8, 0))

        # How it works
        how = theme.card(inner)
        how.grid(row=3, column=0, sticky="ew", pady=(16, 0))
        hb = tk.Frame(how, bg=theme.PANEL)
        hb.pack(fill="x", padx=20, pady=16)
        for i in range(3):
            hb.columnconfigure(i, weight=1, uniform="home-how")
        steps = [
            ("1", "Start with one click", "Press 'Start camera' above. Your face gets a box, a label, a bar "
                                          "chart, and a cartoon emoji if you turn it on."),
            ("2", "Try things", "Record a mood log, play hold-that-face, or open a photo or video. The view "
                                "toggles and the game are on the Live tab."),
            ("3", "Keep it or train it", "Everything you save lands in saves/. Train your own model in the "
                                         "Train tab and compare it with FER+."),
        ]
        for i, (num, title, desc) in enumerate(steps):
            col = tk.Frame(hb, bg=theme.PANEL)
            col.grid(row=0, column=i, sticky="nw", padx=(0 if i == 0 else 18, 0))
            theme.label(col, num, bg=theme.PANEL, fg=theme.ACCENT, font="AppCardTitle").pack(anchor="w")
            theme.label(col, title, bg=theme.PANEL, font="AppBodyBold").pack(anchor="w", pady=(0, 3))
            theme.label(col, desc, bg=theme.PANEL, fg=theme.MUTED, font="AppSmall", wrap=250).pack(anchor="w")

        # Footer: saves folder + first-run note
        foot = ttk.Frame(inner)
        foot.grid(row=4, column=0, sticky="ew", pady=(14, 0))
        foot.columnconfigure(0, weight=1)
        self.saves_desc = theme.label(foot, "", fg=theme.MUTED, font="AppSmall", wrap=700)
        self.saves_desc.grid(row=0, column=0, sticky="w")
        theme.label(inner,
                    "First start downloads the FER+ emotion model (about 34 MB) and the YuNet face detector "
                    "(about 230 KB) into models/. After that the app works offline.",
                    fg=theme.MUTED, font="AppTiny", wrap=900).grid(row=5, column=0, sticky="w", pady=(6, 0))

    def refresh(self) -> None:
        s = self.app.settings
        det = "YuNet" if s["detector"] == "yunet" else "Haar"
        mirror = "on" if s["mirror"] else "off"
        model = "your own model" if str(s.get("model", "")).strip() else "the pretrained FER+ model"
        self.camera_desc.configure(
            text=f"Camera {s['camera']}  |  {det} face detector  |  mirror {mirror}  |  {model}.")
        n = len(app_store.list_sessions(self.app.saves_dir))
        best = load_best(self.app.saves_dir / app_store.SCORES_FILE)
        self.sessions_count.configure(
            text=f"{n} saved session{'s' if n != 1 else ''}\nGame best score: {best}")
        self.saves_desc.configure(text=f"Everything the app saves goes in: {self.app.saves_dir}")

    def _start_camera(self) -> None:
        self.app.show_tab("live")
        self.app.live_tab.start_camera()

    def _open_photo(self) -> None:
        self.app.show_tab("files")
        self.app.files_tab.choose_photo()

    def _open_video(self) -> None:
        self.app.show_tab("files")
        self.app.files_tab.choose_video()

    def _open_saves(self) -> None:
        if not self.app.open_path(self.app.saves_dir):
            messagebox.showwarning("Saves folder", f"Could not open:\n{self.app.saves_dir}",
                                   parent=self.winfo_toplevel())


class EmotionApp:
    """The main window. Builds the tabs and connects them to the shared settings and folder."""

    def __init__(self, root: tk.Tk, saves_dir=None):
        self.root = root
        self.saves_dir = Path(saves_dir) if saves_dir else app_store.default_saves_dir()
        self.saves_dir.mkdir(parents=True, exist_ok=True)
        self.settings = app_store.load_settings(self.saves_dir)

        root.title("Emotion Detector")
        theme.setup_theme(root)
        self._icon = theme.make_icon(root)

        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w, h = min(1240, sw - 40), min(850, sh - 90)
        x, y = max(0, (sw - w) // 2), max(0, (sh - h) // 2 - 10)
        root.geometry(f"{w}x{h}+{x}+{y}")
        root.minsize(1000, 640)

        # The FER-2013 path is shared by the Train and Compare tabs.
        self.data_var = tk.StringVar(value=str(app_store.APP_DIR / "fer2013"))

        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=(4, 10))

        self.home_tab = HomeTab(self.notebook, self)
        self.live_tab = LiveTab(self.notebook, self)
        self.files_tab = FilesTab(self.notebook, self)
        self.mood_tab = MoodTab(self.notebook, self)
        self.game_tab = GameTab(self.notebook, self)
        self.train_tab = TrainTab(self.notebook, self)
        self.compare_tab = CompareTab(self.notebook, self)
        self.settings_tab = SettingsTab(self.notebook, self)

        self._tabs = {
            "home": ("Home", self.home_tab), "live": ("Live", self.live_tab),
            "files": ("Files", self.files_tab), "mood": ("Mood log", self.mood_tab),
            "game": ("Game", self.game_tab), "train": ("Train", self.train_tab),
            "compare": ("Compare", self.compare_tab), "settings": ("Settings", self.settings_tab),
        }
        self._key_by_widget = {}
        for key in TAB_ORDER:
            title, frame = self._tabs[key]
            self.notebook.add(frame, text=f"  {title}  ")
            self._key_by_widget[str(frame)] = key
        self.notebook.select(self.home_tab)
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.report_callback_exception = self._report_error
        theme.dark_titlebar(root)

    # ------------------------------------------------ tabs

    def show_tab(self, key: str) -> None:
        title, frame = self._tabs[key]
        self.notebook.select(frame)

    def _on_tab_changed(self, _event=None) -> None:
        try:
            widget = self.root.nametowidget(self.notebook.select())
        except (tk.TclError, KeyError):
            return
        key = self._key_by_widget.get(str(widget))
        if key == "home":
            self.home_tab.refresh()
        elif key == "mood":
            self.mood_tab.refresh()
        elif key == "files":
            self.files_tab.on_shown()
        elif key == "game":
            self.game_tab.update_view()
        elif key == "settings":
            self.settings_tab.refresh()

    # ------------------------------------------------ settings

    def set_setting(self, key: str, value) -> None:
        self.update_settings(**{key: value})

    def update_settings(self, **changes) -> None:
        """Change settings, save them to saves/settings.json, and update the tabs."""
        for key, value in changes.items():
            if key in app_store.DEFAULTS:
                self.settings[key] = value
        self.settings = app_store.clean_settings(self.settings)
        app_store.save_settings(self.settings, self.saves_dir)
        self.live_tab.sync_from_settings()
        self.files_tab.sync_from_settings()
        self.home_tab.refresh()

    # ------------------------------------------------ actions shared by several tabs

    def open_path(self, path) -> bool:
        return app_store.open_path(path)

    def start_live_log(self) -> None:
        """Start the camera (if needed) and a mood log, and show the Live tab."""
        self.show_tab("live")
        self.live_tab.start_camera(then_log=True)

    def play_game(self) -> None:
        """Start the camera (if needed) and the game, and show the Live tab."""
        self.show_tab("live")
        self.live_tab.start_camera(then_game=True)

    def on_log_saved(self) -> None:
        self.mood_tab.on_log_saved()
        self.home_tab.refresh()

    def on_game_changed(self) -> None:
        self.game_tab.refresh()
        self.home_tab.refresh()

    # ------------------------------------------------ closing and errors

    def on_close(self) -> None:
        busy = [name for name, tab in (("Training", self.train_tab), ("The comparison", self.compare_tab))
                if tab.is_busy()]
        if busy and not messagebox.askyesno("Quit", f"{busy[0]} is still running. Stop it and quit?",
                                            parent=self.root):
            return
        try:
            self.live_tab.shutdown()
            self.files_tab.shutdown()
            self.train_tab.shutdown()
            self.compare_tab.shutdown()
        finally:
            app_store.save_settings(self.settings, self.saves_dir)
            self.root.destroy()

    def _report_error(self, exc_type, exc, tb) -> None:
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        app_store.write_error_log(text, self.saves_dir)
        try:
            messagebox.showerror("Emotion Detector",
                                 f"Something went wrong:\n{exc}\n\nThe details were saved to saves/error.log.",
                                 parent=self.root)
        except Exception:
            pass


def run_app() -> int:
    root = tk.Tk()
    EmotionApp(root)
    root.mainloop()
    return 0


def main(argv=None) -> int:
    try:
        return run_app()
    except Exception as exc:  # show startup problems even when launched with pythonw (no console)
        traceback.print_exc()
        app_store.write_error_log(traceback.format_exc())
        try:
            probe = tk.Tk()
            probe.withdraw()
            messagebox.showerror("Emotion Detector",
                                 f"Emotion Detector could not start:\n{exc}\n\nThe details were saved to saves/error.log.")
            probe.destroy()
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    sys.exit(main())
