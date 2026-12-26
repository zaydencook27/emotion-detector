"""
app_mood.py - the Mood log tab: start a recording and read the saved sessions.

The list on the left is built from the mood_*.csv files in saves/. Selecting one
shows the same numbers as its HTML report: dominant emotion, faces, recorded time,
time in each emotion, and a line per face. "Open report" shows the HTML report in
your browser.
"""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import app_store
import app_theme as theme
from mood_log import seconds_text


class MoodTab(ttk.Frame):
    """The Mood log page: record button, saved sessions, session details."""

    def __init__(self, parent, app):
        super().__init__(parent, padding=(16, 12, 16, 14))
        self.app = app
        self.sessions: list[app_store.SessionInfo] = []
        self.by_name: dict[str, app_store.SessionInfo] = {}
        self.selected: app_store.SessionInfo | None = None
        self._poll_id = None
        self._build()
        self.refresh()
        self._poll()

    # ------------------------------------------------ layout

    def _build(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        header = ttk.Frame(self)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        header.columnconfigure(0, weight=1)
        theme.label(header, "Mood log", font="AppHeading").grid(row=0, column=0, sticky="w")
        self.state_label = theme.label(header, "No recording is running.", fg=theme.MUTED,
                                       font="AppBodyBold")
        self.state_label.grid(row=0, column=1, sticky="e")

        # Record card
        record = theme.card(self)
        record.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        inner = tk.Frame(record, bg=theme.PANEL)
        inner.pack(fill="x", padx=16, pady=12)
        inner.columnconfigure(0, weight=1)
        theme.label(inner, "Record a new session", bg=theme.PANEL,
                    font="AppCardTitle").grid(row=0, column=0, sticky="w")
        theme.label(inner,
                    "Record from the camera. Each face is sampled 4 times a second. When you stop, "
                    "the app saves a CSV file and an HTML report in saves/.",
                    bg=theme.PANEL, fg=theme.MUTED, font="AppSmall", wrap=560).grid(
            row=1, column=0, sticky="w", pady=(4, 0))
        self.record_info = theme.label(inner, "Nothing is recording now.", bg=theme.PANEL,
                                       fg=theme.MUTED, font="AppSmall", wrap=560)
        self.record_info.grid(row=2, column=0, sticky="w", pady=(4, 0))
        buttons = tk.Frame(inner, bg=theme.PANEL)
        buttons.grid(row=0, column=1, rowspan=3, sticky="e", padx=(16, 0))
        self.start_btn = ttk.Button(buttons, text="Start a recording", style="Accent.TButton",
                                    command=self._start)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(buttons, text="Stop and save", command=self._stop, state="disabled")
        self.stop_btn.pack(side="left", padx=(8, 0))

        # Sessions list + details
        main = ttk.Frame(self)
        main.grid(row=2, column=0, sticky="nsew")
        main.columnconfigure(0, weight=1)
        main.rowconfigure(0, weight=1)

        left = theme.card(main)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)
        theme.label(left, "Saved sessions", bg=theme.PANEL,
                    font="AppCardTitle").grid(row=0, column=0, sticky="w", padx=16, pady=(14, 8))

        table = tk.Frame(left, bg=theme.PANEL)
        table.grid(row=1, column=0, sticky="nsew", padx=16, pady=(0, 12))
        table.columnconfigure(0, weight=1)
        table.rowconfigure(0, weight=1)
        cols = ("when", "faces", "main", "length", "samples")
        self.tree = ttk.Treeview(table, columns=cols, show="headings", selectmode="browse", height=12)
        for col, text, width, anchor in (("when", "Date", 160, "w"), ("faces", "Faces", 64, "center"),
                                         ("main", "Emotion", 92, "center"),
                                         ("length", "Length", 90, "center"),
                                         ("samples", "Samples", 84, "center")):
            self.tree.heading(col, text=text, anchor=anchor)
            self.tree.column(col, width=width, minwidth=45, anchor=anchor, stretch=(col == "when"))
        self.tree.grid(row=0, column=0, sticky="nsew")
        bar = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
        bar.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=bar.set)
        self.tree.bind("<<TreeviewSelect>>", lambda e: self._show_selected())
        self.empty_label = theme.label(left,
                                       "No saved sessions yet. Press 'Start a recording' above, or "
                                       "'Start recording' on the Live tab while the camera runs.",
                                       bg=theme.PANEL, fg=theme.MUTED, font="AppSmall", wrap=460)

        # Details card
        detail = theme.card(main)
        detail.grid(row=0, column=1, sticky="nsew")
        body = tk.Frame(detail, bg=theme.PANEL)
        body.pack(fill="both", expand=True, padx=16, pady=14)
        theme.label(body, "Session details", bg=theme.PANEL, font="AppCardTitle").pack(anchor="w")
        self.d_title = theme.label(body, "No session selected", bg=theme.PANEL, fg=theme.MUTED,
                                   font="AppSmall", wrap=300)
        self.d_title.pack(anchor="w", fill="x", pady=(2, 8))
        self.d_stats = theme.label(body, "Saved sessions appear here after you record from the camera.",
                                   bg=theme.PANEL, fg=theme.TEXT, font="AppBody", wrap=300)
        self.d_stats.pack(anchor="w", fill="x")
        self.bars = theme.EmotionBars(body, width=300)
        self.bars.pack(fill="x", pady=(10, 8))
        self.d_faces_title = theme.label(body, "", bg=theme.PANEL, fg=theme.MUTED,
                                         font="AppSmallBold")
        self.d_faces_title.pack(anchor="w")

        # The buttons are packed before the face list so they always stay visible,
        # even in a short window; the face list takes whatever space is left.
        actions = tk.Frame(body, bg=theme.PANEL)
        actions.pack(side="bottom", fill="x")
        actions.columnconfigure(0, weight=1)
        actions.columnconfigure(1, weight=1)
        self.open_report_btn = ttk.Button(actions, text="Open report", style="Accent.TButton",
                                          command=self._open_report, state="disabled")
        self.open_report_btn.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.open_csv_btn = ttk.Button(actions, text="Open CSV", command=self._open_csv, state="disabled")
        self.open_csv_btn.grid(row=0, column=1, sticky="ew", padx=(4, 0))
        self.open_folder_btn = ttk.Button(actions, text="Open saves folder", command=self._open_folder)
        self.open_folder_btn.grid(row=1, column=0, sticky="ew", padx=(0, 4), pady=(8, 0))
        self.refresh_btn = ttk.Button(actions, text="Refresh", command=self.refresh)
        self.refresh_btn.grid(row=1, column=1, sticky="ew", padx=(4, 0), pady=(8, 0))

        self.d_faces = theme.text_box(body, height=3, width=32)
        theme.set_text(self.d_faces, "")
        self.d_faces.pack(fill="both", expand=True, pady=(4, 8))

    # ------------------------------------------------ recording status

    def _start(self) -> None:
        self.app.start_live_log()

    def _stop(self) -> None:
        self.app.live_tab.stop_recording()

    def _poll(self) -> None:
        try:
            if not self.winfo_exists():
                return
            live = self.app.live_tab
            session = live.session
            snap = session.snapshot() if session is not None else None
            if snap and snap.get("recording"):
                name = Path(snap.get("log_path") or "").name
                self.state_label.configure(text="Recording", fg=theme.DANGER)
                self.record_info.configure(text=f"Recording to saves/{name}. Press 'Stop and save' "
                                                 "when you are done.")
                self.start_btn.configure(state="disabled", text="Recording...")
                self.stop_btn.configure(state="normal")
            else:
                self.state_label.configure(text="No recording is running.", fg=theme.MUTED)
                self.record_info.configure(text="Nothing is recording now.")
                self.start_btn.configure(state="normal", text="Start a recording")
                self.stop_btn.configure(state="disabled")
            self._poll_id = self.after(400, self._poll)
        except tk.TclError:
            pass

    # ------------------------------------------------ sessions

    def refresh(self, select: str | None = None, newest: bool = False) -> None:
        """Reload the saved sessions from saves/ and keep (or choose) the selected row."""
        if self.tree.selection():
            keep = self.tree.selection()[0]
        else:
            keep = None
        self.sessions = app_store.list_sessions(self.app.saves_dir)
        self.by_name = {s.name: s for s in self.sessions}
        self.tree.delete(*self.tree.get_children())
        for s in self.sessions:
            self.tree.insert("", "end", iid=s.name, values=(
                s.when, len(s.faces), (s.dominant or "-").capitalize(),
                seconds_text(s.duration), s.samples))
        if not self.sessions:
            self.empty_label.grid(row=2, column=0, sticky="w", padx=16, pady=(0, 14))
            self._show_details(None)
            return
        self.empty_label.grid_remove()
        if newest:
            target = self.sessions[0].name
        elif select and select in self.by_name:
            target = select
        elif keep and keep in self.by_name:
            target = keep
        else:
            target = self.sessions[0].name
        self.tree.selection_set(target)
        self.tree.focus(target)
        self.tree.see(target)
        self._show_selected()

    def on_log_saved(self) -> None:
        self.refresh(newest=True)

    def _show_selected(self) -> None:
        sel = self.tree.selection()
        self._show_details(self.by_name.get(sel[0]) if sel else None)

    def _show_details(self, s: app_store.SessionInfo | None) -> None:
        self.selected = s
        if s is None:
            self.d_title.configure(text="No session selected")
            self.d_stats.configure(text="Saved sessions appear here after you record from the camera.")
            self.bars.set_shares(None)
            self.d_faces_title.configure(text="")
            theme.set_text(self.d_faces, "")
            self.d_faces.pack_forget()
            self.open_report_btn.configure(state="disabled")
            self.open_csv_btn.configure(state="disabled")
            return
        if not self.d_faces.winfo_manager():
            self.d_faces.pack(fill="both", expand=True, pady=(4, 8))
        self.d_title.configure(text=f"{s.name}  |  {s.when}")
        dom = f"{s.dominant} ({s.shares.get(s.dominant, 0.0) * 100:.0f}%)" if s.dominant else "-"
        self.d_stats.configure(text=f"Dominant emotion: {dom}\nFaces seen: {len(s.faces)}   |   "
                                    f"Recorded: {seconds_text(s.duration)}   |   Samples: {s.samples}")
        self.bars.set_shares(s.shares)
        self.d_faces_title.configure(text="FACES")
        lines = [f"Face {f.track_id}: {f.dominant} {f.share * 100:.0f}% of the time - seen "
                 f"{seconds_text(f.duration)} - {f.samples} sample{'s' if f.samples != 1 else ''}"
                 for f in s.faces]
        theme.set_text(self.d_faces, "\n".join(lines))
        self.open_report_btn.configure(state="normal" if s.html_ready else "disabled")
        self.open_csv_btn.configure(state="normal")

    def _open(self, path, what: str) -> None:
        if not self.app.open_path(path):
            messagebox.showwarning("Mood log", f"Could not open the {what}:\n{path}",
                                   parent=self.winfo_toplevel())

    def _open_report(self) -> None:
        if self.selected is not None and self.selected.html_ready:
            self._open(self.selected.html_path, "report")

    def _open_csv(self) -> None:
        if self.selected is not None:
            self._open(self.selected.csv_path, "CSV file")

    def _open_folder(self) -> None:
        self._open(self.app.saves_dir, "saves folder")
