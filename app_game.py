"""
app_game.py - the Game tab: best score, rules and a button that starts the game on the camera.

The game itself runs inside the Live tab's camera session (it draws its panel at the
top of the picture). This page shows your best score and lets you start or stop the
game in one click.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import app_store
import app_theme as theme
from game import load_best

RULES = [
    "The app names an emotion, for example 'Make a happy face!'",
    "Make that face and hold it for 1 second. The hold bar fills while your top emotion matches the target.",
    "Faster matches score more: 100 points minus 5 for each whole second used, never less than 10.",
    "A round lasts 15 seconds. If the time runs out, you lose the round and your streak resets.",
    "The largest face in view plays. The round timer waits while no face is visible.",
    "Your best score is saved to saves/game_scores.json every time you beat it.",
]


class GameTab(ttk.Frame):
    """The Hold-that-face page."""

    def __init__(self, parent, app):
        super().__init__(parent, padding=(16, 12, 16, 14))
        self.app = app
        self._poll_id = None
        self._build()
        self.update_view()
        self._poll()

    # ------------------------------------------------ layout

    def _build(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        header = ttk.Frame(self)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        theme.label(header, "Hold-that-face game", font="AppHeading").pack(side="left")

        main = ttk.Frame(self)
        main.grid(row=1, column=0, sticky="new")
        main.columnconfigure(0, weight=1, uniform="game")
        main.columnconfigure(1, weight=1, uniform="game")

        # Best score card
        best_card = theme.card(main)
        best_card.grid(row=0, column=0, sticky="nsew", padx=(0, 7))
        body = tk.Frame(best_card, bg=theme.PANEL)
        body.pack(fill="both", expand=True, padx=20, pady=18)
        theme.label(body, "BEST SCORE", bg=theme.PANEL, fg=theme.MUTED,
                    font="AppSmallBold").pack(anchor="w")
        self.best_label = theme.label(body, "0", bg=theme.PANEL, fg=theme.ACCENT, font="AppBig")
        self.best_label.pack(anchor="w", pady=(2, 0))
        theme.label(body, "Saved in saves/game_scores.json", bg=theme.PANEL, fg=theme.MUTED,
                    font="AppSmall").pack(anchor="w")
        self.status_label = theme.label(body, "No game is running.", bg=theme.PANEL, fg=theme.MUTED,
                                        font="AppBody", wrap=380)
        self.status_label.pack(anchor="w", fill="x", pady=(18, 12))
        row = tk.Frame(body, bg=theme.PANEL)
        row.pack(anchor="w")
        self.play_btn = ttk.Button(row, text="Play now", style="Accent.TButton", command=self._on_play)
        self.play_btn.pack(side="left")
        ttk.Button(row, text="Go to the live view", style="Link.TButton",
                   command=lambda: self.app.show_tab("live")).pack(side="left", padx=(12, 0))

        # Rules card
        rules_card = theme.card(main)
        rules_card.grid(row=0, column=1, sticky="nsew", padx=(7, 0))
        rbody = tk.Frame(rules_card, bg=theme.PANEL)
        rbody.pack(fill="both", expand=True, padx=20, pady=18)
        theme.label(rbody, "How to play", bg=theme.PANEL, font="AppCardTitle").pack(anchor="w")
        for rule in RULES:
            theme.label(rbody, "-  " + rule, bg=theme.PANEL, fg=theme.TEXT, font="AppBody",
                        wrap=420).pack(anchor="w", fill="x", pady=(8, 0))
        theme.label(rbody,
                    "Tip: keep your face in view, use even light, and move the Smoothing slider on the "
                    "Live tab if the labels flicker. A big, obvious face works best.",
                    bg=theme.PANEL, fg=theme.MUTED, font="AppSmall", wrap=420).pack(anchor="w", fill="x", pady=(14, 0))

    # ------------------------------------------------ state

    def _on_play(self) -> None:
        live = self.app.live_tab
        session = live.session
        if session is not None and session.snapshot().get("game_active"):
            live.toggle_game()      # stop the running game
        else:
            self.app.play_game()    # go to the Live tab and start the camera + game

    def update_view(self) -> None:
        live = self.app.live_tab
        session = live.session
        best = load_best(self.app.saves_dir / app_store.SCORES_FILE)
        if session is not None:
            snap = session.snapshot()
            best = max(best, int(snap.get("best", 0)))
            if snap.get("game_active"):
                self.best_label.configure(text=str(best))
                self.status_label.configure(
                    text=f"Game on the Live tab: make a {snap.get('target', '')} face and hold it.\n"
                         f"Score {snap.get('score', 0)}  |  Streak {snap.get('streak', 0)}",
                    fg=theme.TEXT)
                self.play_btn.configure(text="Stop game", style="TButton")
                return
        self.best_label.configure(text=str(best))
        self.status_label.configure(text="No game is running. Press 'Play now' to start the camera "
                                         "and play.", fg=theme.MUTED)
        self.play_btn.configure(text="Play now", style="Accent.TButton")

    def refresh(self) -> None:
        """Called when the app hears that the game stopped (a new best may be saved)."""
        self.update_view()

    def _poll(self) -> None:
        try:
            if not self.winfo_exists():
                return
            self.update_view()
            self._poll_id = self.after(300, self._poll)
        except tk.TclError:
            pass
