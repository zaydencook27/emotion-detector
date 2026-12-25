"""
mood_log.py - records how each face's emotion changes over time and writes a report.

While the app runs, MoodLog keeps one sample per visible face every 0.25 seconds.
At the end of the session it writes two files beside each other:

    <name>.csv    one row per sample: time, face, emotion, confidence, all 7 probabilities
    <name>.html   a self-contained report with an emotion timeline and per-face summaries

It also draws the small live timeline strip in the app window. No extra packages
are needed: the report is plain HTML with an inline SVG chart.
"""

from __future__ import annotations

import csv
import html
import math
import time
from dataclasses import dataclass
from pathlib import Path
from string import Template

import cv2
import numpy as np

from emoji_draw import COLORS, color_hex
from emotion_model import EMOTIONS

SAMPLE_INTERVAL = 0.25  # seconds between samples for each face


@dataclass
class Sample:
    t: float                  # seconds since logging started
    track_id: int
    emotion: str              # top emotion at this moment
    confidence: float         # its probability, 0-1
    probs: tuple[float, ...]  # probabilities for all 7 EMOTIONS, in order


@dataclass
class FaceSummary:
    track_id: int
    samples: int
    first_t: float
    last_t: float
    duration: float           # time covered, in seconds
    dominant: str
    shares: dict[str, float]  # share of samples where each emotion was on top
    mean_confidence: float

    @property
    def label(self) -> str:
        return f"Face {self.track_id}"


@dataclass
class SessionSummary:
    duration: float
    total_samples: int
    faces: list[FaceSummary]
    shares: dict[str, float]
    dominant: str | None


def _shares(emotions) -> dict[str, float]:
    emotions = list(emotions)
    n = len(emotions)
    return {e: (sum(1 for x in emotions if x == e) / n if n else 0.0) for e in EMOTIONS}


def _dominant(shares: dict[str, float]) -> str | None:
    if not shares or max(shares.values(), default=0.0) <= 0.0:
        return None
    return max(EMOTIONS, key=lambda e: shares[e])  # ties go to the earlier emotion


def default_log_path(directory: str | Path = "logs", now: float | None = None) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(now))
    return Path(directory) / f"mood_{stamp}.csv"


def resolve_log_path(value) -> Path:
    """--log takes a .csv file, another file path, or a folder (a timestamped name is made inside it)."""
    p = Path(value)
    if p.is_dir():
        return p / f"mood_{time.strftime('%Y%m%d-%H%M%S')}.csv"
    if p.suffix:  # a file name: the content is CSV even if the extension says otherwise
        return p
    return p / f"mood_{time.strftime('%Y%m%d-%H%M%S')}.csv"  # a folder that does not exist yet


class MoodLog:
    """One session of mood samples, a CSV writer and an HTML report builder."""

    def __init__(self, csv_path, sample_interval: float = SAMPLE_INTERVAL):
        self.csv_path = Path(csv_path)
        self.sample_interval = float(sample_interval)
        self.samples: list[Sample] = []
        self._origin: float | None = None  # clock time of the first sample
        self._last_t: float | None = None  # session time of the last sample

    @property
    def html_path(self) -> Path:
        return self.csv_path.with_suffix(".html")

    def reset(self):
        """Throw away all samples, so the next sample starts again at time 0."""
        self.samples.clear()
        self._origin = None
        self._last_t = None

    def elapsed(self, now: float | None = None) -> float | None:
        """Session time for a clock time (seconds since the first sample), or None."""
        if self._origin is None:
            return None
        return (time.time() if now is None else float(now)) - self._origin

    def log(self, tracks, now: float | None = None) -> int:
        """Record the current tracks if a sample interval has passed. Returns rows added."""
        now = time.time() if now is None else float(now)
        if self._origin is None:
            self._origin = now
        t = now - self._origin
        if self._last_t is not None and t - self._last_t < self.sample_interval - 1e-9:
            return 0
        added = 0
        for tr in tracks:
            probs = np.asarray(tr.probs, dtype=float)
            if probs.size != len(EMOTIONS):
                continue
            best = int(np.argmax(probs))
            self.samples.append(Sample(round(t, 3), int(tr.id), EMOTIONS[best],
                                       float(probs[best]), tuple(float(p) for p in probs)))
            added += 1
        if added:
            self._last_t = t
        return added

    def summary(self) -> SessionSummary:
        empty_shares = {e: 0.0 for e in EMOTIONS}
        if not self.samples:
            return SessionSummary(0.0, 0, [], empty_shares, None)
        by_face: dict[int, list[Sample]] = {}
        for s in self.samples:
            by_face.setdefault(s.track_id, []).append(s)
        faces = []
        for tid in sorted(by_face):
            rows = by_face[tid]
            shares = _shares(s.emotion for s in rows)
            faces.append(FaceSummary(
                track_id=tid,
                samples=len(rows),
                first_t=rows[0].t,
                last_t=rows[-1].t,
                duration=len(rows) * self.sample_interval,  # time this face was actually sampled
                dominant=_dominant(shares),
                shares=shares,
                mean_confidence=float(np.mean([s.confidence for s in rows])),
            ))
        shares = _shares(s.emotion for s in self.samples)
        return SessionSummary(
            # time covered by the log: one interval for every moment at least one face was sampled
            duration=len({s.t for s in self.samples}) * self.sample_interval,
            total_samples=len(self.samples),
            faces=faces,
            shares=shares,
            dominant=_dominant(shares),
        )

    def save(self):
        """Write the CSV and the HTML report. Returns (csv_path, html_path) or None."""
        if not self.samples:
            return None
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_csv()
        summary = self.summary()
        report = build_report_html(summary, self.samples, self.sample_interval,
                                   title=self.csv_path.stem, stamp=time.strftime("%d %b %Y, %H:%M"))
        self.html_path.write_text(report, encoding="utf-8")
        return self.csv_path, self.html_path

    def _write_csv(self):
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["time_s", "track_id", "emotion", "confidence", *EMOTIONS])
            for s in self.samples:
                w.writerow([f"{s.t:.2f}", s.track_id, s.emotion, f"{s.confidence:.3f}",
                            *(f"{p:.4f}" for p in s.probs)])


# ---------------------------------------------------------------- report

def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def seconds_text(seconds: float) -> str:
    """A short human duration: '45 s', '2 min 05 s', '1 h 02 min'."""
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.0f} s" if seconds >= 9.5 else f"{seconds:.1f} s"
    minutes = int(seconds // 60)
    if minutes < 60:
        return f"{minutes} min {int(seconds % 60):02d} s"
    return f"{minutes // 60} h {minutes % 60:02d} min"


def _share_rows(shares: dict[str, float]) -> str:
    rows = []
    for emo in sorted(EMOTIONS, key=lambda e: (-shares.get(e, 0.0), EMOTIONS.index(e))):
        pct = shares.get(emo, 0.0) * 100.0
        hex_color = color_hex(emo)
        rows.append(
            f'<div class="row"><span class="dot" style="background:{hex_color}"></span>'
            f'<span class="name">{emo}</span>'
            f'<span class="track"><span class="fill" style="width:{pct:.1f}%;background:{hex_color}"></span></span>'
            f'<span class="pct">{pct:.0f}%</span></div>'
        )
    return "\n".join(rows)


def _nice_step(duration: float) -> float:
    steps = [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1200, 1800, 3600]
    for step in steps:
        if duration / step <= 7:
            return step
    return steps[-1]


def _fmt_tick(seconds: float, step: float) -> str:
    if step < 1:
        return f"{seconds:.2f}".rstrip("0").rstrip(".") + "s"
    if seconds < 60:
        return f"{seconds:.0f}s"
    whole = int(seconds)
    if whole < 3600:
        return f"{whole // 60}:{whole % 60:02d}"
    return f"{whole // 3600}:{whole % 3600 // 60:02d}:{whole % 60:02d}"


def build_timeline_svg(summary: SessionSummary, samples, interval: float, width: int = 760) -> str:
    """An inline SVG chart: one lane per face, coloured blocks for the top emotion over time."""
    if not summary.faces:
        return ""
    left, right, top, lane_h, bar_h, axis_h = 62, 14, 10, 24, 13, 24
    plot_w = width - left - right
    height = top + lane_h * len(summary.faces) + axis_h
    t0 = min(s.t for s in samples)
    # The x axis covers the whole recording, including gaps when no face was in view.
    span = max(max(s.t for s in samples) - t0 + interval, interval)
    buckets = max(1, min(600, int(math.ceil(span / max(interval, span / 600.0) - 1e-9))))
    col_w = plot_w / buckets

    by_face: dict[int, list[Sample]] = {}
    for s in samples:
        by_face.setdefault(s.track_id, []).append(s)

    out = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Emotion timeline">']
    for i, face in enumerate(summary.faces):
        y = top + i * lane_h
        by = y + (lane_h - bar_h) / 2
        out.append(f'<text x="{left - 8}" y="{y + lane_h / 2 + 4:.1f}" text-anchor="end" '
                   f'font-size="12" fill="#4c4957">{html.escape(face.label)}</text>')
        out.append(f'<rect x="{left}" y="{by:.1f}" width="{plot_w}" height="{bar_h}" rx="3" fill="#efedf4"/>')
        counts: dict[int, dict[str, int]] = {}
        for s in by_face.get(face.track_id, []):
            b = min(buckets - 1, max(0, int((s.t - t0) / span * buckets)))
            slot = counts.setdefault(b, {})
            slot[s.emotion] = slot.get(s.emotion, 0) + 1
        for b in sorted(counts):
            emo = max(counts[b], key=lambda e: (counts[b][e], -EMOTIONS.index(e)))
            x = left + b * col_w
            out.append(f'<rect x="{x:.1f}" y="{by:.1f}" width="{col_w + 0.35:.2f}" height="{bar_h}" '
                       f'rx="2" fill="{color_hex(emo)}"/>')
    axis_y = top + lane_h * len(summary.faces) + 4
    out.append(f'<line x1="{left}" y1="{axis_y}" x2="{left + plot_w}" y2="{axis_y}" stroke="#dcd9e3" stroke-width="1"/>')
    step = _nice_step(span)
    t = 0.0
    while t <= span + 1e-9:
        x = left + t / span * plot_w
        out.append(f'<line x1="{x:.1f}" y1="{axis_y}" x2="{x:.1f}" y2="{axis_y + 4}" stroke="#b9b5c4" stroke-width="1"/>')
        out.append(f'<text x="{x:.1f}" y="{axis_y + 17}" text-anchor="middle" font-size="11" '
                   f'fill="#77727f">{_fmt_tick(t, step)}</text>')
        t += step
    out.append("</svg>")
    return "\n".join(out)


_REPORT = Template("""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>$title</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; padding: 32px 20px 48px; font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
         background: #f4f2ec; color: #24232b; }
  main { max-width: 860px; margin: 0 auto; }
  h1 { font-size: 28px; margin: 0 0 4px; }
  h2 { font-size: 19px; margin: 30px 0 10px; }
  .sub { color: #6b6876; margin: 0 0 18px; font-size: 14px; }
  .cards { display: flex; flex-wrap: wrap; gap: 12px; margin: 18px 0 6px; }
  .card { flex: 1 1 150px; background: #fff; border-radius: 12px; padding: 14px 16px; box-shadow: 0 1px 3px rgba(0,0,0,.08); }
  .card .k { font-size: 12px; letter-spacing: .06em; text-transform: uppercase; color: #77727f; }
  .card .v { font-size: 22px; font-weight: 650; margin-top: 4px; display: flex; align-items: center; gap: 8px; text-transform: capitalize; }
  .panel { background: #fff; border-radius: 12px; padding: 16px; box-shadow: 0 1px 3px rgba(0,0,0,.08); }
  .dot { width: 11px; height: 11px; border-radius: 50%; display: inline-block; flex: none; }
  .row { display: flex; align-items: center; gap: 10px; padding: 4px 0; font-size: 14px; }
  .row .name { width: 76px; text-transform: capitalize; }
  .row .track { flex: 1; height: 12px; background: #eceaf1; border-radius: 6px; overflow: hidden; }
  .row .fill { display: block; height: 100%; border-radius: 6px; }
  .row .pct { width: 42px; text-align: right; font-variant-numeric: tabular-nums; color: #4c4957; }
  .legend { display: flex; flex-wrap: wrap; gap: 6px 16px; margin-top: 12px; font-size: 13px; color: #4c4957; }
  .legend span { display: inline-flex; align-items: center; gap: 6px; text-transform: capitalize; }
  svg { width: 100%; height: auto; display: block; }
  svg text { font-family: inherit; }
  .faces { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px; }
  .face h3 { margin: 0 0 4px; font-size: 16px; }
  .face .meta { color: #6b6876; font-size: 13px; margin: 0 0 8px; }
  footer { margin-top: 32px; color: #8a8694; font-size: 12.5px; }
</style>
</head>
<body>
<main>
  <h1>Emotion session report</h1>
  <p class="sub">$subtitle</p>
  <div class="cards">
    <div class="card"><div class="k">Dominant emotion</div><div class="v">$dominant_card</div></div>
    <div class="card"><div class="k">Faces seen</div><div class="v">$faces_count</div></div>
    <div class="card"><div class="k">Recorded time</div><div class="v">$duration</div></div>
    <div class="card"><div class="k">Samples</div><div class="v">$samples_count</div></div>
  </div>
  <h2>Timeline</h2>
  <div class="panel">
    $timeline_svg
    <div class="legend">$legend</div>
  </div>
  <h2>Time in each emotion</h2>
  <div class="panel">
    $overall_bars
  </div>
  <h2>Each face</h2>
  <div class="faces">
    $face_cards
  </div>
  <footer>Made with emotion-detector &middot; $stamp</footer>
</main>
</body>
</html>
""")


def build_report_html(summary: SessionSummary, samples, interval: float = SAMPLE_INTERVAL,
                      title: str = "mood", stamp: str = "") -> str:
    """Build the self-contained HTML report as one string."""
    legend = "".join(
        f'<span><span class="dot" style="background:{color_hex(e)}"></span>{e}</span>' for e in EMOTIONS
    )
    if summary.dominant:
        dominant_card = (f'<span class="dot" style="background:{color_hex(summary.dominant)}"></span>'
                         f'{summary.dominant}')
        subtitle = (f"{html.escape(title)} &middot; most of the time the face looked "
                    f"<strong>{summary.dominant}</strong> ({_pct(summary.shares[summary.dominant])} of samples)")
    else:
        dominant_card = "&mdash;"
        subtitle = html.escape(title)
    face_cards = []
    for face in summary.faces:
        face_cards.append(
            f'<div class="panel face"><h3>{html.escape(face.label)}</h3>'
            f'<p class="meta">Seen for {seconds_text(face.duration)} &middot; {face.samples} '
            f'sample{"" if face.samples == 1 else "s"} &middot; '
            f'mean confidence {_pct(face.mean_confidence)}</p>{_share_rows(face.shares)}</div>'
        )
    html_text = _REPORT.substitute(
        title=html.escape(title),
        subtitle=subtitle,
        dominant_card=dominant_card,
        faces_count=str(len(summary.faces)),
        duration=seconds_text(summary.duration),
        samples_count=str(summary.total_samples),
        timeline_svg=build_timeline_svg(summary, samples, interval),
        legend=legend,
        overall_bars=_share_rows(summary.shares),
        face_cards="\n".join(face_cards) if face_cards else '<div class="panel">No faces.</div>',
        stamp=html.escape(stamp),
    )
    return html_text


# ---------------------------------------------------------------- live strip

def draw_timeline(img, samples, now: float | None, track_id: int | None = None,
                  window: float = 30.0, interval: float = SAMPLE_INTERVAL,
                  x: int = 10, y: int | None = None, width: int | None = None,
                  height: int = 35):
    """Draw the last `window` seconds for one face as a colour strip at the bottom of img.

    `now` is session time (seconds since logging started), like Sample.t.
    Returns the panel rectangle (x0, y0, x1, y1), or None if nothing was drawn.
    """
    if not samples or now is None or img.ndim != 3:
        return None
    H, W = img.shape[:2]
    if H < 90 or W < 140:
        return None
    if track_id is None:
        track_id = samples[-1].track_id
    rows = [s for s in samples if s.track_id == track_id]
    if not rows:
        return None
    if width is None:
        width = W - 2 * x
    width = max(40, min(int(width), W))
    x = max(0, min(int(x), W - width))
    height = int(height)
    if y is None:
        y = H - 30 - height
    y = max(0, min(int(y), H - height))
    px0, py0, px1, py1 = x, y, x + width, y + height

    img[py0:py1, px0:px1] = (img[py0:py1, px0:px1] * 0.35).astype(img.dtype)
    cv2.putText(img, f"Face {track_id} - last {window:g} s", (px0 + 8, py0 + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (225, 225, 225), 1, cv2.LINE_AA)

    sx0, sw = px0 + 8, width - 16
    sy0, sh = py0 + 20, max(4, height - 25)
    cv2.rectangle(img, (sx0, sy0), (sx0 + sw - 1, sy0 + sh - 1), (45, 45, 45), -1)
    t_start, t_end = now - window, now
    scale = sw / window
    for i, s in enumerate(rows):
        next_t = rows[i + 1].t if i + 1 < len(rows) else min(t_end, s.t + interval)
        a, b = max(s.t, t_start), min(next_t, t_end)
        if b <= a or s.t > t_end:
            continue
        xa = sx0 + int(round((a - t_start) * scale))
        xb = sx0 + int(round((b - t_start) * scale))
        xa, xb = max(sx0, min(sx0 + sw, xa)), max(sx0, min(sx0 + sw, xb))
        if xb > xa:
            cv2.rectangle(img, (xa, sy0), (xb - 1, sy0 + sh - 1), COLORS.get(s.emotion, (200, 200, 200)), -1)
    cv2.rectangle(img, (sx0 - 1, sy0 - 1), (sx0 + sw, sy0 + sh), (110, 110, 110), 1, cv2.LINE_AA)
    return px0, py0, px1, py1
