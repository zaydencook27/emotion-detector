"""
app_theme.py - the dark look, the fonts and the small shared widgets of the desktop app.

Everything visual that more than one tab uses lives here: the colour palette, the
ttk styles, the picture canvas (shows OpenCV frames), the emotion bar chart and the
little smiley window icon.
"""

from __future__ import annotations

import sys
import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk

import cv2
from PIL import Image, ImageDraw, ImageTk

from emoji_draw import color_hex
from emotion_model import EMOTIONS

# ---------------------------------------------------------------- palette

BG = "#14151c"         # window and tab background
BG_DEEP = "#0c0d12"    # behind pictures (letterbox)
PANEL = "#1d1f2a"      # cards
PANEL_2 = "#282b3b"    # secondary buttons, table headings
FIELD = "#101118"      # text boxes, tables, logs
BORDER = "#323647"
TEXT = "#eef0f7"
MUTED = "#a2a7ba"
ACCENT = "#ffd166"     # happy gold
ACCENT_HOVER = "#ffe08f"
ACCENT_TEXT = "#1b1b1b"
DANGER = "#ff6b6b"
OK = "#6fdc8c"
WARN = "#ffb454"
SELECT = "#3b4258"
ROW_ALT = "#171922"

FAMILY = "Segoe UI"
MONO_FAMILY = "Consolas"

# tkinter deletes a named font when its Font object is garbage collected, so the
# objects returned by tkfont.Font(name=...) must be kept alive here.
_FONT_REFS: list = []


def pick_font(root) -> str:
    """Use Segoe UI on Windows; pick the closest nice font on other systems."""
    available = set(tkfont.families(root))
    for name in ("Segoe UI", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans", "Liberation Sans"):
        if name in available:
            return name
    return str(tkfont.nametofont("TkDefaultFont").actual("family"))


def pick_mono(root) -> str:
    available = set(tkfont.families(root))
    for name in ("Cascadia Mono", "Consolas", "Menlo", "DejaVu Sans Mono", "Liberation Mono", "Courier New"):
        if name in available:
            return name
    return str(tkfont.nametofont("TkFixedFont").actual("family"))


# ---------------------------------------------------------------- setup

def setup_theme(root, family: str | None = None, mono: str | None = None) -> None:
    """Make the fonts and ttk styles for the dark theme. Call once, right after creating root."""
    global FAMILY, MONO_FAMILY
    FAMILY = family or pick_font(root)
    MONO_FAMILY = mono or pick_mono(root)

    root.configure(bg=BG)
    root.option_add("*Font", "AppBody")

    # Named fonts (tk widgets take them by name, e.g. font="AppHeading").
    fonts = {
        "AppBody": (FAMILY, 10),
        "AppBodyBold": (FAMILY, 10, "bold"),
        "AppSmall": (FAMILY, 9),
        "AppSmallBold": (FAMILY, 9, "bold"),
        "AppTiny": (FAMILY, 8),
        "AppSubtitle": (FAMILY, 11),
        "AppCardTitle": (FAMILY, 12, "bold"),
        "AppHeading": (FAMILY, 15, "bold"),
        "AppTitle": (FAMILY, 27, "bold"),
        "AppBig": (FAMILY, 44, "bold"),
        "AppMono": (MONO_FAMILY, 9),
    }
    _FONT_REFS.clear()
    for name, spec in fonts.items():
        weight = spec[2] if len(spec) > 2 else "normal"
        try:
            existing = tkfont.nametofont(name)  # the app may be built twice in tests
            existing.configure(family=spec[0], size=spec[1], weight=weight)
            _FONT_REFS.append(existing)
        except tk.TclError:
            _FONT_REFS.append(tkfont.Font(root=root, name=name, family=spec[0], size=spec[1],
                                          weight=weight))

    style = ttk.Style(root)
    style.theme_use("clam")

    # Frames and labels
    style.configure("TFrame", background=BG)
    style.configure("Card.TFrame", background=PANEL)

    # Buttons
    style.configure("TButton", background=PANEL_2, foreground=TEXT, bordercolor=BORDER,
                    lightcolor=PANEL_2, darkcolor=PANEL_2, focuscolor=PANEL_2,
                    font="AppBody", padding=(13, 7), relief="flat", borderwidth=1)
    style.map("TButton",
              background=[("disabled", "#1a1c25"), ("pressed", BORDER), ("active", SELECT)],
              foreground=[("disabled", "#6b7086"), ("active", TEXT)],
              lightcolor=[("pressed", BORDER), ("active", SELECT)],
              darkcolor=[("pressed", BORDER), ("active", SELECT)],
              bordercolor=[("active", "#4a5068")])
    style.configure("Accent.TButton", background=ACCENT, foreground=ACCENT_TEXT, bordercolor=ACCENT,
                    lightcolor=ACCENT, darkcolor=ACCENT, focuscolor=ACCENT,
                    font="AppBodyBold", padding=(16, 8))
    style.map("Accent.TButton",
              background=[("disabled", "#5a523a"), ("pressed", "#d9b055"), ("active", ACCENT_HOVER)],
              foreground=[("disabled", "#9a9075"), ("active", ACCENT_TEXT)],
              lightcolor=[("pressed", "#d9b055"), ("active", ACCENT_HOVER)],
              darkcolor=[("pressed", "#d9b055"), ("active", ACCENT_HOVER)],
              bordercolor=[("active", ACCENT_HOVER)])
    style.configure("Link.TButton", background=PANEL, foreground=ACCENT, bordercolor=PANEL,
                    lightcolor=PANEL, darkcolor=PANEL, focuscolor=PANEL,
                    font="AppBody", padding=(2, 3), relief="flat", borderwidth=0)
    style.map("Link.TButton",
              background=[("active", PANEL), ("pressed", PANEL)],
              foreground=[("active", ACCENT_HOVER), ("disabled", "#6b7086")],
              lightcolor=[("active", PANEL)], darkcolor=[("active", PANEL)], bordercolor=[("active", PANEL)])

    # Checkbuttons (on the window background and on a card)
    for name, bg in (("TCheckbutton", BG), ("Card.TCheckbutton", PANEL)):
        style.configure(name, background=bg, foreground=TEXT, font="AppBody",
                        indicatorbackground=FIELD, indicatorforeground=ACCENT,
                        upperbordercolor=BORDER, lowerbordercolor=BORDER,
                        focuscolor=bg, indicatorsize=15, indicatormargin=(0, 0, 8, 0))
        style.map(name,
                  background=[("active", bg)],
                  foreground=[("disabled", "#6b7086"), ("active", TEXT)],
                  indicatorbackground=[("disabled", "#15161d"), ("selected", "#2a2d3d"), ("!selected", FIELD)],
                  indicatorforeground=[("disabled", "#5a5d6c"), ("selected", ACCENT)],
                  upperbordercolor=[("selected", ACCENT), ("!selected", BORDER)],
                  lowerbordercolor=[("selected", ACCENT), ("!selected", BORDER)],
                  focuscolor=[("selected", bg)])

    # Entries, combo boxes, spin boxes
    for name in ("TEntry", "TCombobox", "TSpinbox"):
        style.configure(name, fieldbackground=FIELD, foreground=TEXT, background=PANEL_2,
                        insertcolor=TEXT, bordercolor=BORDER, lightcolor=FIELD, darkcolor=FIELD,
                        arrowcolor=TEXT, padding=6, relief="flat", borderwidth=1)
        style.map(name,
                  fieldbackground=[("disabled", "#15161d"), ("readonly", FIELD)],
                  foreground=[("disabled", "#6b7086"), ("readonly", TEXT)],
                  arrowcolor=[("disabled", "#6b7086"), ("active", ACCENT)],
                  bordercolor=[("focus", ACCENT), ("active", "#4a5068")],
                  lightcolor=[("focus", ACCENT)], darkcolor=[("focus", ACCENT)],
                  selectbackground=[("readonly", SELECT)], selectforeground=[("readonly", TEXT)])
    style.map("TCombobox", fieldbackground=[("readonly", FIELD)])

    # Slider
    style.configure("Horizontal.TScale", background=ACCENT, troughcolor=FIELD, bordercolor=FIELD,
                    lightcolor=ACCENT, darkcolor=ACCENT, focuscolor=ACCENT, gripcount=0, sliderlength=18)

    # Tabs
    style.configure("TNotebook", background=BG, borderwidth=0, tabmargins=(6, 8, 6, 0))
    style.configure("TNotebook.Tab", background=BG, foreground=MUTED, font="AppBody",
                    padding=(15, 9), borderwidth=0, focuscolor=BG, lightcolor=BG, darkcolor=BG)
    style.map("TNotebook.Tab",
              background=[("selected", PANEL), ("active", "#1b1d27")],
              foreground=[("selected", ACCENT), ("active", TEXT)],
              lightcolor=[("selected", PANEL)], darkcolor=[("selected", PANEL)],
              focuscolor=[("selected", PANEL)])

    # Tables
    style.configure("Treeview", background=FIELD, fieldbackground=FIELD, foreground=TEXT,
                    bordercolor=FIELD, borderwidth=0, rowheight=30, font="AppBody",
                    relief="flat", lightcolor=FIELD, darkcolor=FIELD)
    style.map("Treeview", background=[("selected", SELECT)], foreground=[("selected", TEXT)])
    style.configure("Treeview.Heading", background=PANEL_2, foreground=MUTED, font="AppSmallBold",
                    relief="flat", padding=(8, 6), borderwidth=0, lightcolor=PANEL_2, darkcolor=PANEL_2)
    style.map("Treeview.Heading", background=[("active", PANEL_2)], foreground=[("active", TEXT)])

    # Scrollbars
    style.configure("TScrollbar", background=BORDER, troughcolor=FIELD, bordercolor=FIELD,
                    arrowcolor=MUTED, lightcolor=BORDER, darkcolor=BORDER, relief="flat")
    style.map("TScrollbar", background=[("active", SELECT)], arrowcolor=[("active", TEXT)])

    # Separators
    style.configure("TSeparator", background=BORDER)

    # Dropdown lists of combo boxes
    root.option_add("*TCombobox*Listbox.background", FIELD)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", SELECT)
    root.option_add("*TCombobox*Listbox.selectForeground", TEXT)
    root.option_add("*TCombobox*Listbox.font", "AppBody")


# ---------------------------------------------------------------- small builders

def card(parent, bg: str = PANEL, border: str = BORDER) -> tk.Frame:
    """A dark rounded-looking card (a frame with a thin border)."""
    return tk.Frame(parent, bg=bg, highlightbackground=border, highlightthickness=1, bd=0)


def label(parent, text: str, *, bg: str = BG, fg: str = TEXT, font: str = "AppBody",
          wrap: int = 0, justify: str = "left", **kw) -> tk.Label:
    return tk.Label(parent, text=text, bg=bg, fg=fg, font=font, wraplength=wrap,
                    justify=justify, anchor="w", **kw)


def text_box(parent, *, height=8, width=20, mono=False, wrap="word") -> tk.Text:
    """A read-only-looking dark text area (the caller switches state to change it)."""
    t = tk.Text(parent, height=height, width=width, wrap=wrap, bd=0, relief="flat",
                bg=FIELD, fg=TEXT, insertbackground=TEXT, selectbackground=SELECT,
                selectforeground=TEXT, highlightthickness=1, highlightbackground=BORDER,
                highlightcolor=BORDER, padx=8, pady=6, font="AppMono" if mono else "AppSmall")
    return t


def spinbox(parent, variable, from_: float, to: float, increment: float = 1, width: int = 6):
    """A small number box (ttk.Spinbox when Tk has it, else the classic one)."""
    try:
        return ttk.Spinbox(parent, from_=from_, to=to, increment=increment, textvariable=variable, width=width)
    except AttributeError:
        return tk.Spinbox(parent, from_=from_, to=to, increment=increment, textvariable=variable, width=width,
                          bg=FIELD, fg=TEXT, buttonbackground=PANEL_2, insertbackground=TEXT,
                          relief="flat", highlightthickness=1, highlightbackground=BORDER)


def set_text(widget: tk.Text, text: str) -> None:
    widget.configure(state="normal")
    widget.delete("1.0", "end")
    widget.insert("1.0", text)
    widget.configure(state="disabled")


def add_text(widget: tk.Text, text: str) -> None:
    widget.configure(state="normal")
    widget.insert("end", text)
    widget.see("end")
    widget.configure(state="disabled")


def make_icon(root):
    """Draw the window icon (a golden smiley) and return the PhotoImage (keep a reference!)."""
    size = 64
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse((2, 2, 61, 61), fill=(255, 209, 102, 255), outline=(27, 27, 27, 255), width=4)
    d.ellipse((18, 21, 27, 32), fill=(27, 27, 27, 255))
    d.ellipse((37, 21, 46, 32), fill=(27, 27, 27, 255))
    d.arc((16, 24, 48, 53), start=15, end=165, fill=(27, 27, 27, 255), width=4)
    photo = ImageTk.PhotoImage(img)
    try:
        root.iconphoto(True, photo)
    except tk.TclError:
        pass
    return photo


def dark_titlebar(root) -> None:
    """Ask Windows to draw a dark title bar to match the app. Does nothing elsewhere."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        root.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
        value = ctypes.c_int(1)
        for attribute in (20, 19):  # DWMWA_USE_IMMERSIVE_DARK_MODE (new and old number)
            if ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attribute, ctypes.byref(value),
                                                          ctypes.sizeof(value)) == 0:
                break
    except Exception:
        pass


# ---------------------------------------------------------------- shared widgets

class ImageCanvas(tk.Canvas):
    """Shows an OpenCV (BGR) frame as large as possible inside the canvas, with no cropping."""

    def __init__(self, master, placeholder: str = "", **kw):
        kw.setdefault("height", 460)
        super().__init__(master, bg=BG_DEEP, highlightthickness=1, highlightbackground=BORDER,
                         highlightcolor=BORDER, bd=0, **kw)
        self._frame = None
        self._photo = None
        self._placeholder = placeholder
        self._redraw_id = None
        self.bind("<Configure>", self._on_configure)

    def set_frame(self, frame_bgr) -> None:
        self._frame = frame_bgr
        self._redraw()

    def current_frame(self):
        """The frame on screen right now (BGR), or None."""
        return self._frame

    def clear(self, placeholder: str | None = None) -> None:
        self._frame = None
        self._photo = None
        if placeholder is not None:
            self._placeholder = placeholder
        self._redraw()

    def _on_configure(self, _event=None) -> None:
        # Resizing can fire many events in a row; one redraw per idle moment is enough.
        if self._redraw_id is not None:
            try:
                self.after_cancel(self._redraw_id)
            except tk.TclError:
                pass
        self._redraw_id = self.after(30, self._redraw_now)

    def _redraw_now(self) -> None:
        self._redraw_id = None
        self._redraw()

    def _redraw(self) -> None:
        try:
            w, h = self.winfo_width(), self.winfo_height()
        except tk.TclError:
            return
        self.delete("all")
        self._photo = None
        if w < 8 or h < 8:
            return  # not on screen yet; <Configure> will call us again
        frame = self._frame
        if frame is not None:
            try:
                fh, fw = frame.shape[:2]
                scale = min((w - 2) / fw, (h - 2) / fh)
                tw, th = max(1, int(fw * scale)), max(1, int(fh * scale))
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if (tw, th) != (fw, fh):
                    image = image.resize((tw, th), Image.Resampling.BILINEAR)
                self._photo = ImageTk.PhotoImage(image)
                self.create_image(w // 2, h // 2, image=self._photo, anchor="center")
            except (tk.TclError, ValueError):
                pass
        elif self._placeholder:
            self.create_text(w // 2, h // 2, text=self._placeholder, fill=MUTED,
                             font="AppSubtitle", width=max(120, w - 60), justify="center")


class EmotionBars(tk.Canvas):
    """Seven horizontal bars: how much time went to each emotion (0-1 shares)."""

    ROW = 24

    def __init__(self, master, **kw):
        kw.setdefault("height", self.ROW * len(EMOTIONS) + 2)
        super().__init__(master, bg=PANEL, highlightthickness=0, bd=0, **kw)
        self._shares: dict[str, float] | None = None
        self._redraw_id = None
        self.bind("<Configure>", self._on_configure)

    def set_shares(self, shares) -> None:
        self._shares = None if shares is None else dict(shares)
        self._redraw()

    def _on_configure(self, _event=None) -> None:
        if self._redraw_id is not None:
            try:
                self.after_cancel(self._redraw_id)
            except tk.TclError:
                pass
        self._redraw_id = self.after(20, self._redraw_now)

    def _redraw_now(self) -> None:
        self._redraw_id = None
        self._redraw()

    def _redraw(self) -> None:
        try:
            w = self.winfo_width()
        except tk.TclError:
            return
        self.delete("all")
        w = max(w, 260)
        if self._shares is None:
            self.create_text(w // 2, self.ROW * len(EMOTIONS) // 2, text="No session selected.",
                             fill=MUTED, font="AppSmall")
            return
        label_w, pct_w, gap = 78, 46, 8
        x0 = label_w + gap
        x1 = w - pct_w - gap
        for i, emo in enumerate(EMOTIONS):
            mid = i * self.ROW + self.ROW // 2 + 1
            share = max(0.0, min(1.0, float(self._shares.get(emo, 0.0) or 0.0)))
            col = color_hex(emo)
            self.create_oval(1, mid - 4, 9, mid + 4, fill=col, outline=col)
            self.create_text(15, mid, text=emo, anchor="w", fill=TEXT, font="AppBody")
            self.create_rectangle(x0, mid - 5, x1, mid + 5, fill="#2c3040", outline="")
            fill_w = (x1 - x0) * share
            if fill_w > 0:
                self.create_rectangle(x0, mid - 5, x0 + fill_w, mid + 5, fill=col, outline="")
            self.create_text(w - 1, mid, text=f"{share * 100:.0f}%", anchor="e", fill=MUTED,
                             font="AppSmall")
