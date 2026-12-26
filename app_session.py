"""
app_session.py - the live worker behind the Live tab and the Files video player.

LiveSession does all the work in one background thread: it loads the model and
face detector, reads frames, finds faces, draws labels / emoji / bars / timeline /
game panel, records the mood log, plays the game and saves screenshots. The window
asks it for the newest picture on a timer, so the buttons and sliders stay responsive.

There is no Tkinter in this file, so the worker is easy to test on its own.
The separate command-line app (emotion_cam.py) is unchanged and uses the same engine.
"""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path

import cv2

import app_store
from emotion_cam import fit_text_scale, make_detector, process
from emotion_model import EmotionModel
from face_tracker import FaceTracker
from game import HoldThatFaceGame, draw_game, load_best, pick_player
from mood_log import MoodLog, draw_timeline


# ---------------------------------------------------------------- engine helpers

# Only one model or detector is loaded at a time. The first run downloads the model files into
# models/, and two threads (the camera and a photo, or the camera started twice quickly) writing
# the same file at once could leave a damaged file behind.
_ENGINE_LOCK = threading.Lock()


def load_model(settings: dict) -> EmotionModel:
    """The pretrained FER+ model, or the custom .onnx chosen in Settings."""
    path = str(settings.get("model", "") or "").strip()
    with _ENGINE_LOCK:
        return EmotionModel.custom(app_store.resolve_user_path(path)) if path else EmotionModel.pretrained()


def load_detector(settings: dict):
    with _ENGINE_LOCK:
        return make_detector(str(settings.get("detector", "yunet")), int(settings.get("min_face", 60)))


def engine_key(settings: dict) -> tuple:
    """Changes when the detector or model must be loaded again."""
    return (str(settings.get("detector", "yunet")), int(settings.get("min_face", 60)),
            str(settings.get("model", "") or "").strip())


def error_text(exc: BaseException) -> str:
    text = str(exc).strip()
    return text if text else exc.__class__.__name__


# ---------------------------------------------------------------- the worker

class LiveSession:
    """One run of the detector on a camera or a video file (loads in a background thread).

    source: ("camera", 0) or ("video", "C:/videos/clip.mp4")
    settings: a snapshot of the app settings (smoothing, emoji, bars, timeline, mirror,
              detector, min_face, model)
    Commands (send): "stop", "option" (key, value), "smoothing" (value),
              "log_start", "log_stop", "game_toggle", "screenshot", "pause", "resume".
    Events (events): ("status", text), ("started",), ("error", text), ("ended", reason),
              ("recording", True, csv) / ("recording", False), ("log_saved", csv, html),
              ("log_empty",), ("log_error", text), ("game", True, target, best),
              ("game_stopped", score, best, beat_best), ("screenshot", path, ok),
              ("paused", True/False).
    """

    def __init__(self, source, settings: dict, saves_dir, *, capture_factory=None,
                 detector_factory=None, model_loader=None):
        self.source = (source[0], source[1])
        self.settings = dict(settings)
        self.saves_dir = Path(saves_dir)
        self._capture_factory = capture_factory or (lambda src: cv2.VideoCapture(src))
        self._detector_factory = detector_factory or (lambda kind, min_face: make_detector(kind, min_face))
        self._model_loader = model_loader or load_model

        self._cmds: queue.Queue = queue.Queue()
        self._events: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._frame = None
        self._seq = 0
        self._thread: threading.Thread | None = None
        self._state = {
            "status": "Starting...", "recording": False, "log_path": "",
            "game_active": False, "score": 0, "streak": 0, "target": "",
            "best": load_best(self.saves_dir / app_store.SCORES_FILE),
            "paused": False, "finished": False, "hud": "", "faces": 0,
        }
        self._failed = False

        # These are only touched by the worker thread.
        self._tracker = None
        self._log = None
        self._recording = False
        self._game = None
        self._show_bars = bool(self.settings.get("bars", True))
        self._show_emoji = bool(self.settings.get("emoji", False))
        self._show_timeline = bool(self.settings.get("timeline", True))
        self._mirror = bool(self.settings.get("mirror", True))
        self._is_camera = self.source[0] == "camera"
        self._paused = False
        self._pause_started = 0.0
        self._paused_total = 0.0

    # ------------------------------------------------ public API (any thread)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="live-session", daemon=True)
        self._thread.start()

    def stop(self, wait: float = 2.0) -> None:
        """Ask the worker to stop (it saves an active mood log and the game score) and wait a little."""
        self._cmds.put(("stop", {}))
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=wait)

    def send(self, kind: str, **data) -> None:
        """Queue a command for the worker thread."""
        self._cmds.put((kind, data))

    def events(self) -> list:
        """Everything that happened since the last call (in order)."""
        items = []
        while True:
            try:
                items.append(self._events.get_nowait())
            except queue.Empty:
                return items

    def latest(self) -> tuple[int, object]:
        """(sequence number, newest annotated frame). The frame is replaced, never changed in place."""
        with self._lock:
            return self._seq, self._frame

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self._state)

    def is_alive(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive()

    # ------------------------------------------------ worker side

    def _emit(self, kind: str, *args) -> None:
        self._events.put((kind, *args))

    def _publish(self, **kw) -> None:
        with self._lock:
            self._state.update(kw)

    def _publish_frame(self, frame, hud: str, faces: int) -> None:
        with self._lock:
            self._frame = frame
            self._seq += 1
            self._state["hud"] = hud
            self._state["faces"] = faces

    def _fail(self, message: str) -> None:
        self._failed = True
        self._publish(status=message)
        self._emit("error", message)

    def _run(self) -> None:
        kind, target = self.source
        is_camera = kind == "camera"
        cap = None
        reason = "stopped"
        try:
            if str(self.settings.get("model", "") or "").strip():
                self._emit("status", "Loading your emotion model...")
            else:
                self._emit("status", "Loading the emotion model (the first run downloads about 34 MB)...")
            try:
                model = self._model_loader(self.settings)
            except BaseException as exc:
                self._fail(error_text(exc))
                return
            self._emit("status", "Loading the face detector...")
            try:
                detector = self._detector_factory(str(self.settings.get("detector", "yunet")),
                                                  int(self.settings.get("min_face", 60)))
            except BaseException as exc:
                self._fail(error_text(exc))
                return

            what = "the camera" if is_camera else "the video"
            self._emit("status", f"Opening {what}...")
            caption = int(target) if is_camera else str(target)
            try:
                cap = self._capture_factory(caption)
                if is_camera:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            except Exception as exc:
                self._fail(f"Could not open {what}: {error_text(exc)}")
                return
            if not cap.isOpened():
                if is_camera:
                    self._fail(f"Could not open camera {target}. Close other apps that use the camera, "
                               "or pick another camera number in Settings.")
                else:
                    self._fail(f"Could not open the video file {Path(str(target)).name}. "
                               "Check that it still exists and that the format is supported.")
                return

            frame_dt = None
            if not is_camera:
                try:
                    fps_in = float(cap.get(cv2.CAP_PROP_FPS))
                except Exception:
                    fps_in = 0.0
                if not (5.0 <= fps_in <= 120.0):
                    fps_in = 25.0
                frame_dt = 1.0 / fps_in

            self._tracker = FaceTracker(smoothing=float(self.settings.get("smoothing", 0.7)))
            self._publish(hud=f"{getattr(model, 'name', 'Model')} | faces: 0")
            self._emit("started")

            fps, last = 0.0, time.time()
            while True:
                if self._apply_commands():
                    reason = "stopped"
                    break
                if self._paused:
                    time.sleep(0.02)
                    continue

                frame_started = time.time()
                try:
                    ok, frame = cap.read()
                except Exception:
                    ok, frame = False, None
                if not ok or frame is None:
                    if is_camera:
                        self._fail(f"Camera {target} stopped sending frames. "
                                   "Check that it is still connected and not in use by another app.")
                        reason = "camera_lost"
                    else:
                        reason = "video_ended"
                    break

                if is_camera and self._mirror:
                    frame = cv2.flip(frame, 1)  # feels like a mirror: your left stays on the left

                tracks = process(frame, detector, model, self._tracker, self._show_bars, self._show_emoji)
                now_real = time.time()
                now = now_real - self._paused_total  # session clock, without time spent paused

                if self._recording and self._log is not None:
                    self._log.log(tracks, now)
                if self._game is not None and self._game.active:
                    self._game.update(tracks, now_real)
                    self._refresh_game_snapshot()  # score, streak, target and best for the window

                focus = pick_player(tracks)
                if self._show_timeline and self._log is not None and self._log.samples:
                    draw_timeline(frame, self._log.samples, self._log.elapsed(now),
                                  track_id=focus.id if focus else None)
                if self._game is not None and self._game.active:
                    draw_game(frame, self._game, tracks)

                fps = 0.9 * fps + 0.1 * (1.0 / max(now_real - last, 1e-6))
                last = now_real
                hud = (f"{getattr(model, 'name', 'Model')} | faces: {len(tracks)} | "
                       f"{fps:4.1f} fps | smoothing {self._tracker.smoothing:.2f}")
                if self._recording:
                    hud += " | REC"
                scale = fit_text_scale(hud, frame.shape[1] - 20)
                cv2.putText(frame, hud, (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                            scale, (255, 255, 255), 1, cv2.LINE_AA)
                self._publish_frame(frame, hud, len(tracks))

                if frame_dt is not None:  # play a video at its own speed
                    delay = frame_dt - (time.time() - frame_started)
                    if delay > 0:
                        time.sleep(min(delay, 0.25))
        except BaseException as exc:  # keep the app alive and tell the window what happened
            self._fail(f"Something went wrong: {error_text(exc)}")
            reason = "error"
        finally:
            try:
                if self._recording:
                    self._log_stop()
                if self._game is not None and self._game.active:
                    self._game_stop(time.time())
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
                self._publish(finished=True, recording=False, game_active=False)
                self._emit("ended", "error" if self._failed else reason)

    # ------------------------------------------------ commands

    def _apply_commands(self) -> bool:
        """Handle every queued command. Returns True when the worker should stop."""
        while True:
            try:
                kind, data = self._cmds.get_nowait()
            except queue.Empty:
                return False
            if kind == "stop":
                return True
            if kind == "option":
                key, value = data.get("key"), data.get("value")
                if key == "emoji":
                    self._show_emoji = bool(value)
                elif key == "bars":
                    self._show_bars = bool(value)
                elif key == "timeline":
                    self._show_timeline = bool(value)
                elif key == "mirror" and self._is_camera:
                    self._mirror = bool(value)
            elif kind == "smoothing":
                if self._tracker is not None:
                    self._tracker.smoothing = max(0.0, min(0.95, float(data.get("value", 0.7))))
            elif kind == "log_start":
                self._log_start()
            elif kind == "log_stop":
                self._log_stop()
            elif kind == "game_toggle":
                self._game_toggle()
            elif kind == "screenshot":
                self._screenshot()
            elif kind == "pause":
                if not self._paused:
                    self._paused = True
                    self._pause_started = time.time()
                    self._publish(paused=True)
                    self._emit("paused", True)
            elif kind == "resume":
                if self._paused:
                    self._paused_total += time.time() - self._pause_started
                    self._paused = False
                    self._publish(paused=False)
                    self._emit("paused", False)

    def _log_start(self) -> None:
        if self._recording:
            return
        path = app_store.new_mood_log_path(self.saves_dir)
        self._log = MoodLog(path)
        self._recording = True
        self._publish(recording=True, log_path=str(path))
        self._emit("recording", True, str(path))

    def _log_stop(self) -> None:
        if not self._recording:
            return
        self._recording = False
        log, self._log = self._log, None
        self._publish(recording=False, log_path="")
        self._emit("recording", False)
        if log is None or not log.samples:
            self._emit("log_empty")
            return
        try:
            saved = log.save()
        except OSError as exc:
            self._emit("log_error", f"Could not write the mood log: {exc}")
            return
        if saved:
            self._emit("log_saved", str(saved[0]), str(saved[1]))
        else:
            self._emit("log_empty")

    def _game_toggle(self) -> None:
        now = time.time()
        if self._game is None:
            self._game = HoldThatFaceGame(self.saves_dir / app_store.SCORES_FILE)
        if self._game.active:
            self._game_stop(now)
        else:
            self._game.start(now)
            self._publish(game_active=True, score=0, streak=0, target=self._game.target or "",
                          best=self._game.best)
            self._emit("game", True, self._game.target or "", self._game.best)

    def _game_stop(self, now: float) -> None:
        game = self._game
        if game is None:
            return
        bested = game.stop(now)
        self._publish(game_active=False, score=game.score, streak=game.streak,
                      target="", best=game.best)
        self._emit("game_stopped", game.score, game.best, bested)

    def _screenshot(self) -> None:
        _, frame = self.latest()
        if frame is None:  # still loading: the window says "not ready yet" instead of saving nothing
            self._emit("screenshot", "", False)
            return
        path = app_store.new_screenshot_path(self.saves_dir)
        ok = app_store.write_image(path, frame)
        self._emit("screenshot", str(path), bool(ok))

    # The snapshot's game numbers are refreshed by the window from time to time; these
    # keep them right for anyone who only reads snapshot().
    def _refresh_game_snapshot(self) -> None:
        game = self._game
        if game is not None and game.active:
            self._publish(score=game.score, streak=game.streak, target=game.target or "",
                          best=game.best, game_active=True)
