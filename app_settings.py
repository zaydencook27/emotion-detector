"""
app_settings.py - the Settings tab: camera number, face detector, smallest face and custom model.

The quick view choices (emoji, bar charts, timeline, mirror, smoothing) are on the
Live tab and are saved automatically. The choices here are used when the camera or a
video starts, so stop and start the Live view after changing them.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, ttk

import app_store
import app_theme as theme
from emotion_model import EmotionModel

DETECTOR_LABELS = {
    "yunet": "YuNet - better with tilted heads (recommended)",
    "haar": "Haar - built into OpenCV, no download",
}
DETECTOR_BY_LABEL = {v: k for k, v in DETECTOR_LABELS.items()}


class SettingsTab(ttk.Frame):
    """The Settings page."""

    def __init__(self, parent, app):
        super().__init__(parent, padding=(16, 12, 16, 14))
        self.app = app
        self._build()
        self.refresh()

    # ------------------------------------------------ layout

    def _build(self) -> None:
        self.columnconfigure(0, weight=1)

        header = ttk.Frame(self)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        theme.label(header, "Settings", font="AppHeading").pack(side="left")

        form = theme.card(self)
        form.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        body = tk.Frame(form, bg=theme.PANEL)
        body.pack(fill="x", padx=16, pady=14)
        body.columnconfigure(1, weight=1)

        # Camera number
        theme.label(body, "Camera number", bg=theme.PANEL).grid(row=0, column=0, sticky="w", pady=(0, 4))
        self.camera_var = tk.StringVar(value="0")
        theme.spinbox(body, self.camera_var, 0, 9, width=6).grid(row=0, column=1, sticky="w", padx=(16, 0), pady=(0, 4))
        theme.label(body, "0 is the built-in webcam. Try 1 for a second camera.",
                    bg=theme.PANEL, fg=theme.MUTED, font="AppTiny").grid(row=1, column=1, sticky="w", padx=(16, 0), pady=(0, 10))

        # Detector
        theme.label(body, "Face detector", bg=theme.PANEL).grid(row=2, column=0, sticky="w", pady=4)
        self.detector_var = tk.StringVar(value=DETECTOR_LABELS["yunet"])
        ttk.Combobox(body, textvariable=self.detector_var, values=tuple(DETECTOR_LABELS.values()),
                     state="readonly", width=44).grid(row=2, column=1, sticky="w", padx=(16, 0), pady=4)
        theme.label(body, "YuNet finds tilted faces and faces in dim light better. Haar needs no download.",
                    bg=theme.PANEL, fg=theme.MUTED, font="AppTiny").grid(row=3, column=1, sticky="w", padx=(16, 0), pady=(0, 10))

        # Smallest face
        theme.label(body, "Smallest face (pixels)", bg=theme.PANEL).grid(row=4, column=0, sticky="w", pady=4)
        self.min_face_var = tk.StringVar(value="60")
        theme.spinbox(body, self.min_face_var, 20, 1000, increment=10, width=6).grid(
            row=4, column=1, sticky="w", padx=(16, 0), pady=4)
        theme.label(body, "Smaller faces are ignored. Lower this to find faces far from the camera.",
                    bg=theme.PANEL, fg=theme.MUTED, font="AppTiny").grid(row=5, column=1, sticky="w", padx=(16, 0), pady=(0, 10))

        # Custom model
        theme.label(body, "Custom model (.onnx)", bg=theme.PANEL).grid(row=6, column=0, sticky="w", pady=4)
        r = tk.Frame(body, bg=theme.PANEL)
        r.grid(row=6, column=1, sticky="ew", padx=(16, 0), pady=4)
        r.columnconfigure(0, weight=1)
        self.model_var = tk.StringVar(value="")
        ttk.Entry(r, textvariable=self.model_var).grid(row=0, column=0, sticky="ew")
        ttk.Button(r, text="Browse...", command=self._browse_model).grid(row=0, column=1, padx=(8, 0))
        ttk.Button(r, text="Use pretrained FER+", command=self._clear_model).grid(row=0, column=2, padx=(8, 0))
        theme.label(body, "Empty means the pretrained FER+ model. A custom model needs its .json label file "
                          "in the same folder (train_fer2013.py writes it).",
                    bg=theme.PANEL, fg=theme.MUTED, font="AppTiny", wrap=680).grid(row=7, column=1, sticky="w", padx=(16, 0), pady=(0, 12))

        buttons = tk.Frame(body, bg=theme.PANEL)
        buttons.grid(row=8, column=0, columnspan=2, sticky="ew")
        ttk.Button(buttons, text="Save settings", style="Accent.TButton", command=self._save).pack(side="left")
        ttk.Button(buttons, text="Reset to defaults", command=self._reset).pack(side="left", padx=(8, 0))
        self.status_label = theme.label(buttons, "", bg=theme.PANEL, fg=theme.MUTED, font="AppSmall", wrap=520)
        self.status_label.pack(side="left", padx=(12, 0))

        # Saves folder card
        saves = theme.card(self)
        saves.grid(row=2, column=0, sticky="ew", pady=(0, 12))
        sbody = tk.Frame(saves, bg=theme.PANEL)
        sbody.pack(fill="x", padx=16, pady=14)
        sbody.columnconfigure(0, weight=1)
        theme.label(sbody, "SAVES FOLDER", bg=theme.PANEL, fg=theme.MUTED,
                    font="AppSmallBold").grid(row=0, column=0, sticky="w")
        self.saves_label = theme.label(sbody, "", bg=theme.PANEL, font="AppMono", wrap=820)
        self.saves_label.grid(row=1, column=0, sticky="w", pady=(4, 6))
        theme.label(sbody,
                    "Screenshots, mood logs and HTML reports, photo results, the game best score, your "
                    "settings, trained models and comparison tables all go in this one folder.",
                    bg=theme.PANEL, fg=theme.MUTED, font="AppSmall", wrap=760).grid(row=2, column=0, sticky="w")
        ttk.Button(sbody, text="Open saves folder", command=self._open_folder).grid(row=0, column=1, rowspan=3, sticky="ne")

        # About
        theme.label(self,
                    "Emotion Detector - desktop app. The first start downloads the FER+ emotion model "
                    "(about 34 MB) and the YuNet face detector (about 230 KB) into models/. After that "
                    "it works offline. The old keyboard window (emotion_cam.py) still works too.",
                    fg=theme.MUTED, font="AppTiny", wrap=900).grid(row=3, column=0, sticky="w")

    # ------------------------------------------------ actions

    def refresh(self) -> None:
        """Show the saved settings in the form."""
        s = self.app.settings
        self.camera_var.set(str(s["camera"]))
        self.detector_var.set(DETECTOR_LABELS.get(s["detector"], DETECTOR_LABELS["yunet"]))
        self.min_face_var.set(str(s["min_face"]))
        self.model_var.set(str(s["model"]))
        self.saves_label.configure(text=str(self.app.saves_dir))

    def _browse_model(self) -> None:
        path = filedialog.askopenfilename(parent=self.winfo_toplevel(), title="Pick your trained model",
                                          filetypes=[("ONNX model", "*.onnx"), ("All files", "*.*")])
        if path:
            self.model_var.set(path)

    def _clear_model(self) -> None:
        self.model_var.set("")
        self.status_label.configure(text="Pretrained FER+ selected. Press 'Save settings' to keep it.",
                                    fg=theme.MUTED)

    def _say(self, text: str, color: str = theme.MUTED) -> None:
        self.status_label.configure(text=text, fg=color)

    def _save(self) -> None:
        try:
            camera = int(self.camera_var.get().strip())
        except ValueError:
            self._say("Camera number must be a whole number from 0 to 9.", theme.DANGER)
            return
        if not 0 <= camera <= 9:
            self._say("Camera number must be a whole number from 0 to 9.", theme.DANGER)
            return
        try:
            min_face = int(self.min_face_var.get().strip())
        except ValueError:
            self._say("Smallest face must be a whole number from 20 to 1000.", theme.DANGER)
            return
        if not 20 <= min_face <= 1000:
            self._say("Smallest face must be a whole number from 20 to 1000.", theme.DANGER)
            return
        detector = DETECTOR_BY_LABEL.get(self.detector_var.get(), "yunet")
        model = self.model_var.get().strip()
        if model:
            path = app_store.resolve_user_path(model)
            try:
                EmotionModel.custom(path)   # checks the file, its .json labels and its input shape
            except (OSError, ValueError) as exc:
                self._say(f"That model cannot be used: {exc}", theme.DANGER)
                return
            model = str(path)

        before = dict(self.app.settings)
        self.app.update_settings(camera=camera, detector=detector, min_face=min_face, model=model)
        engine_changed = any(before[k] != self.app.settings[k] for k in ("camera", "detector", "min_face", "model"))
        if engine_changed and self.app.live_tab.session is not None:
            self._say("Saved. Stop and start the camera to use the new camera, detector, face size or model.", theme.OK)
        else:
            self._say("Saved.", theme.OK)

    def _reset(self) -> None:
        self.app.update_settings(**dict(app_store.DEFAULTS))
        self.refresh()
        if self.app.live_tab.session is not None:
            self._say("Defaults restored and saved. Stop and start the camera to use them.", theme.OK)
        else:
            self._say("Defaults restored and saved.", theme.OK)

    def _open_folder(self) -> None:
        if not self.app.open_path(self.app.saves_dir):
            self._say(f"Could not open {self.app.saves_dir}.", theme.DANGER)
