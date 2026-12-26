"""Window-level tests for the desktop app. They need Tkinter, a display and Pillow,
so they are skipped on machines without them (the other app tests still run)."""

import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

try:
    import tkinter as tk
    _probe = tk.Tk()
    _probe.withdraw()
    _probe.destroy()
    HAVE_TK = True
except Exception:
    HAVE_TK = False

READY = False
if HAVE_TK:
    try:
        import app
        import app_files
        import app_live
        import app_session
        import app_settings
        import app_store
        import app_theme as theme
        from emotion_model import EMOTIONS
        from face_tracker import Track
        from mood_log import MoodLog
        READY = True
    except Exception:
        READY = False

W, H = 320, 240
BOX = (90, 60, 90, 100)


class FakeModel:
    def __init__(self, emotion="happy", top=0.93):
        self.name = "Fake model"
        self.emotion = emotion
        self.top = top

    def predict(self, face_gray):
        probs = np.full(len(EMOTIONS), (1.0 - self.top) / (len(EMOTIONS) - 1))
        probs[EMOTIONS.index(self.emotion)] = self.top
        return probs


class FakeDetector:
    def __init__(self, boxes):
        self.boxes = boxes

    def detect(self, frame_bgr, gray):
        return list(self.boxes)


class FakeCapture:
    def __init__(self, frames, fps=25.0, opened=True, loop=True):
        self.frames = list(frames)
        self.fps = fps
        self.opened = opened
        self.loop = loop
        self.i = 0
        self.released = False
        self.source = None

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        return True

    def get(self, prop):
        return self.fps if prop == cv2.CAP_PROP_FPS else 0.0

    def read(self):
        if not self.opened or not self.frames:
            return False, None
        if self.i >= len(self.frames):
            if not self.loop:
                return False, None
            self.i = 0
        frame = self.frames[self.i]
        self.i += 1
        return True, frame.copy()

    def release(self):
        self.released = True


@unittest.skipUnless(READY, "needs Tkinter, a display and Pillow")
class WindowTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.saves = self.dir / "saves"
        self.root = tk.Tk()
        self.root.withdraw()
        self.addCleanup(self._destroy_root)
        self.app = app.EmotionApp(self.root, saves_dir=self.saves)
        self.root.update()

    def _destroy_root(self):
        # Cancel pending timers first: Tcl keeps `after` timers per thread, so a timer left over
        # from this test would fire (as "invalid command name") in the next test's window.
        try:
            for aid in self.root.tk.call("after", "info"):
                try:
                    self.root.after_cancel(aid)
                except Exception:
                    pass
        except Exception:
            pass
        for tab in (self.app.live_tab, self.app.files_tab, self.app.train_tab, self.app.compare_tab):
            try:
                tab.shutdown()
            except Exception:
                pass
        try:
            self.root.destroy()
        except Exception:
            pass

    def pump(self, predicate, timeout=8.0):
        """Run the Tk event loop until predicate() is true or time runs out."""
        deadline = time.time() + timeout
        while True:
            self.root.update()
            if predicate():
                return True
            if time.time() >= deadline:
                return False
            time.sleep(0.02)

    def fake_session_factory(self, frames, boxes=(BOX,), emotion="happy", fps=25.0, loop=True):
        captured = []

        def factory(source, settings, saves_dir):
            def capture_factory(src):
                cap = FakeCapture(frames, fps=fps, loop=loop)
                cap.source = src
                captured.append(cap)
                return cap
            return app_session.LiveSession(source, settings, saves_dir, capture_factory=capture_factory,
                                           detector_factory=lambda kind, min_face: FakeDetector(list(boxes)),
                                           model_loader=lambda st: FakeModel(emotion))
        return factory, captured

    def make_session(self, name, emotion="happy", calls=4):
        probs = np.full(len(EMOTIONS), 0.02)
        probs[EMOTIONS.index(emotion)] = 0.88
        log = MoodLog(self.saves / name)
        for i in range(calls):
            log.log([Track(1, np.array([10, 10, 20, 20], float), probs)], 3000.0 + i * 0.3)
        return log.save()


class WindowTests(WindowTestCase):
    def test_all_tabs_exist_in_order_and_home_comes_first(self):
        notebook = self.app.notebook
        tabs = notebook.tabs()
        texts = [notebook.tab(t, "text").strip() for t in tabs]
        self.assertEqual(texts, ["Home", "Live", "Files", "Mood log", "Game", "Train", "Compare", "Settings"])
        self.assertEqual(notebook.select(), str(self.app.home_tab))
        self.assertEqual(notebook.index("current"), 0)
        self.assertIn("Camera 0", self.app.home_tab.camera_desc.cget("text"))
        self.assertIn("0 saved sessions", self.app.home_tab.sessions_count.cget("text"))
        self.assertIn("Game best score: 0", self.app.home_tab.sessions_count.cget("text"))
        self.assertEqual(self.app.saves_dir, self.saves)

    def test_settings_update_spreads_to_all_tabs_and_to_the_file(self):
        a = self.app
        a.update_settings(emoji=True, smoothing=0.55, camera=2, detector="haar", min_face=80,
                          mirror=False, bars=False)
        self.root.update()
        self.assertTrue(a.live_tab.emoji_var.get())
        self.assertFalse(a.live_tab.mirror_var.get())
        self.assertFalse(a.live_tab.bars_var.get())
        self.assertAlmostEqual(a.live_tab.smooth_var.get(), 0.55, places=2)
        self.assertEqual(a.live_tab.smooth_val.cget("text"), "0.55")
        desc = a.home_tab.camera_desc.cget("text")
        self.assertIn("Camera 2", desc)
        self.assertIn("Haar", desc)
        self.assertIn("mirror off", desc)
        self.assertIn("pretrained FER+", desc)
        saved = app_store.load_settings(self.saves)
        self.assertTrue(saved["emoji"])
        self.assertEqual((saved["camera"], saved["detector"], saved["min_face"]), (2, "haar", 80))
        self.assertEqual(saved["smoothing"], 0.55)
        self.assertFalse(saved["bars"])
        # the Files tab shows the same view options as the Live tab
        ft = a.files_tab
        self.assertTrue(ft.emoji_var.get())
        self.assertFalse(ft.bars_var.get())
        self.assertTrue(ft.timeline_var.get())

        # quick toggles on the Live tab save too, and reach the Files tab
        a.set_setting("bars", True)
        self.root.update()
        self.assertTrue(app_store.load_settings(self.saves)["bars"])
        self.assertTrue(a.live_tab.bars_var.get())
        self.assertTrue(ft.bars_var.get())

        # a change made on the Files tab is saved and shows up on the Live tab
        ft.emoji_var.set(False)
        ft._on_view_change("emoji")
        self.root.update()
        self.assertFalse(a.settings["emoji"])
        self.assertFalse(a.live_tab.emoji_var.get())
        self.assertFalse(app_store.load_settings(self.saves)["emoji"])
        ft.emoji_var.set(True)
        ft._on_view_change("emoji")
        self.root.update()
        self.assertTrue(app_store.load_settings(self.saves)["emoji"])
        self.assertTrue(a.live_tab.emoji_var.get())

        # the Smoothing slider saves without a mouse click (keyboard or programmatic change)
        a.show_tab("live")
        self.root.update()
        lt = a.live_tab
        lt.smooth_var.set(0.45)
        lt._on_smooth()
        self.assertEqual(lt.smooth_val.cget("text"), "0.45")
        self.assertTrue(self.pump(lambda: a.settings["smoothing"] == 0.45, 2.0),
                        str(a.settings["smoothing"]))
        self.assertEqual(lt.smooth_val.cget("text"), "0.45")
        self.assertEqual(app_store.load_settings(self.saves)["smoothing"], 0.45)

    def test_settings_tab_validates_saves_and_resets(self):
        a = self.app
        a.show_tab("settings")
        self.root.update()
        st = a.settings_tab
        self.assertEqual((st.camera_var.get(), st.min_face_var.get()), ("0", "60"))
        self.assertEqual(st.detector_var.get(), app_settings.DETECTOR_LABELS["yunet"])
        self.assertEqual(st.model_var.get(), "")
        self.assertIn(str(self.saves), st.saves_label.cget("text"))

        st.camera_var.set("3")
        st.min_face_var.set("100")
        st.detector_var.set(app_settings.DETECTOR_LABELS["haar"])
        st.model_var.set("")
        st._save()
        self.root.update()
        self.assertEqual(st.status_label.cget("text"), "Saved.")
        self.assertEqual((a.settings["camera"], a.settings["min_face"], a.settings["detector"]), (3, 100, "haar"))
        self.assertEqual(app_store.load_settings(self.saves)["camera"], 3)
        self.assertIn("Camera 3", a.home_tab.camera_desc.cget("text"))

        st.camera_var.set("42")
        st._save()
        self.assertIn("Camera number must be a whole number from 0 to 9", st.status_label.cget("text"))
        self.assertEqual(a.settings["camera"], 3)
        st.camera_var.set("3")
        st.min_face_var.set("5")
        st._save()
        self.assertIn("Smallest face must be a whole number from 20 to 1000", st.status_label.cget("text"))
        self.assertEqual(a.settings["min_face"], 100)

        missing = self.dir / "missing.onnx"
        st.min_face_var.set("100")
        st.model_var.set(str(missing))
        st._save()
        self.assertIn("That model cannot be used", st.status_label.cget("text"))
        self.assertEqual(a.settings["model"], "")

        st._reset()
        self.root.update()
        self.assertEqual(a.settings, app_store.DEFAULTS)
        self.assertEqual((st.camera_var.get(), st.min_face_var.get()), ("0", "60"))
        self.assertEqual(st.model_var.get(), "")
        self.assertEqual(app_store.load_settings(self.saves), app_store.DEFAULTS)
        self.assertFalse(a.live_tab.emoji_var.get())
        self.assertTrue(a.live_tab.mirror_var.get())

    def test_close_saves_settings_and_closes_the_window(self):
        self.app.set_setting("emoji", True)
        self.app.on_close()
        self.assertTrue(app_store.load_settings(self.saves)["emoji"])
        with self.assertRaises(tk.TclError):
            self.root.winfo_exists()

    def test_mood_tab_lists_sessions_and_home_counts_them(self):
        csv_path, html_path = self.make_session("mood_20260102-090000.csv")
        self.assertTrue(csv_path.is_file())
        self.assertTrue(html_path.is_file())
        broken = self.saves / "mood_20990101-000000.csv"
        broken.write_text("garbage,not a log\n1,2\n", encoding="utf-8")

        a = self.app
        a.show_tab("mood")
        self.root.update()
        mt = a.mood_tab
        rows = mt.tree.get_children()
        self.assertEqual(rows, ("mood_20260102-090000",))
        row = rows[0]
        self.assertEqual(mt.tree.set(row, "when"), "02 Jan 2026, 09:00")
        self.assertEqual(mt.tree.set(row, "faces"), "1")
        self.assertEqual(mt.tree.set(row, "main"), "Happy")
        self.assertEqual(mt.tree.set(row, "length"), "1.0 s")
        self.assertEqual(mt.tree.set(row, "samples"), "4")
        self.assertEqual(mt.tree.selection(), (row,))
        self.assertIsNotNone(mt.selected)
        stats = mt.d_stats.cget("text")
        self.assertIn("Dominant emotion: happy (100%)", stats)
        self.assertIn("Faces seen: 1", stats)
        self.assertIn("Recorded: 1.0 s", stats)
        self.assertIn("Samples: 4", stats)
        self.assertIn("Face 1: happy 100% of the time - seen 1.0 s - 4 samples", mt.d_faces.get("1.0", "end"))
        self.assertEqual(str(mt.open_report_btn.cget("state")), "normal")
        self.assertEqual(str(mt.open_csv_btn.cget("state")), "normal")
        self.assertEqual(mt.empty_label.winfo_manager(), "")
        self.assertEqual(mt.state_label.cget("text"), "No recording is running.")

        a.show_tab("home")
        self.root.update()
        self.assertIn("1 saved session\n", a.home_tab.sessions_count.cget("text"))
        self.assertIn("Game best score: 0", a.home_tab.sessions_count.cget("text"))

        # a new recording shows up at once and becomes the selected row
        self.make_session("mood_20260601-120000.csv", emotion="sad")
        mt.on_log_saved()
        self.root.update()
        rows = mt.tree.get_children()
        self.assertEqual(rows, ("mood_20260601-120000", "mood_20260102-090000"))
        self.assertEqual(mt.tree.selection(), ("mood_20260601-120000",))
        self.assertIn("Dominant emotion: sad (100%)", mt.d_stats.cget("text"))
        self.assertIn("01 Jun 2026", mt.d_title.cget("text"))

        # deleting every session brings the empty hint back
        for p in list(self.saves.glob("mood_2026*.csv")) + list(self.saves.glob("mood_2099*.csv")):
            p.unlink()
        mt.refresh()
        self.root.update()
        self.assertEqual(mt.tree.get_children(), ())
        self.assertIsNone(mt.selected)
        self.assertNotEqual(mt.empty_label.winfo_manager(), "")
        self.assertEqual(str(mt.open_report_btn.cget("state")), "disabled")
        self.assertEqual(mt.bars._shares, None)

    def test_home_start_buttons_switch_tabs(self):
        a = self.app
        a.show_tab("home")
        self.root.update()
        a.show_tab("mood")
        self.root.update()
        self.assertEqual(a.mood_tab.state_label.cget("text"), "No recording is running.")
        self.assertEqual(str(a.mood_tab.stop_btn.cget("state")), "disabled")
        a.show_tab("live")
        self.root.update()
        self.assertEqual(a.live_tab.state_label.cget("text"), "Stopped")
        self.assertEqual(a.live_tab.start_btn.cget("text"), "Start camera")
        self.assertEqual(str(a.live_tab.shot_btn.cget("state")), "disabled")


class FilesAndLiveTests(WindowTestCase):
    def test_files_photo_runs_in_the_background_and_saves_the_result(self):
        photo = self.dir / "my photo.png"
        arr = np.full((200, 260, 3), 90, np.uint8)
        self.assertTrue(app_store.write_image(photo, arr))
        original_model, original_detector = app_files.load_model, app_files.load_detector
        app_files.load_model = lambda settings: FakeModel("happy")
        app_files.load_detector = lambda settings: FakeDetector([(80, 40, 90, 110)])
        self.addCleanup(lambda: (setattr(app_files, "load_model", original_model),
                                 setattr(app_files, "load_detector", original_detector)))

        a = self.app
        a.show_tab("files")
        self.root.update()
        ft = a.files_tab
        ft.load_photo(str(photo))
        self.root.update()
        self.assertEqual(ft.state_label.cget("text"), "Photo")
        self.assertEqual(ft.photo_bar.winfo_manager(), "grid")     # photo buttons shown
        self.assertEqual(ft.video_bar.winfo_manager(), "")         # video buttons hidden
        # load_photo starts the background job by itself
        self.assertTrue(self.pump(lambda: "Saved to saves/" in ft.notice_label.cget("text")),
                        ft.notice_label.cget("text"))
        self.assertRegex(ft.notice_label.cget("text"),
                         r"^1 face found\. Saved to saves/photo_my_photo_\d{8}_\d{6}\.png$")
        text = ft.faces_text.get("1.0", "end")
        self.assertIn("Face 1: happy 93%", text)
        self.assertIn("(then ", text)
        self.assertIsNotNone(ft.view.current_frame())
        self.assertEqual(ft.view.current_frame().shape, (200, 260, 3))
        outs = sorted(self.saves.glob("photo_my_photo_*.png"))
        self.assertEqual(len(outs), 1)
        self.assertEqual(app_store.read_image(outs[0]).shape, (200, 260, 3))

        # changing a view checkbox processes the photo again and saves a second picture
        ft.emoji_var.set(True)
        ft._on_view_change("emoji")
        self.assertTrue(self.pump(lambda: len(list(self.saves.glob("photo_my_photo_*.png"))) == 2),
                        ft.notice_label.cget("text"))
        self.assertEqual(ft.faces_text.get("1.0", "end").count("Face 1:"), 1)
        self.assertTrue(a.settings["emoji"])
        self.assertTrue(a.live_tab.emoji_var.get())

        # an option changed in another tab reaches the Files tab, and the open photo is drawn
        # again with it as soon as the Files tab is opened
        a.show_tab("home")
        a.update_settings(bars=False)
        self.root.update()
        self.assertFalse(ft.bars_var.get())
        self.assertFalse(a.live_tab.bars_var.get())
        a.show_tab("files")
        self.assertTrue(self.pump(lambda: len(list(self.saves.glob("photo_my_photo_*.png"))) == 3),
                        f"{len(list(self.saves.glob('photo_my_photo_*.png')))} / {ft.notice_label.cget('text')}")
        self.assertEqual(ft.faces_text.get("1.0", "end").count("Face 1:"), 1)

        # an unreadable picture is explained, not crashed on
        broken = self.dir / "broken.png"
        broken.write_bytes(b"this is not an image")
        ft.load_photo(str(broken))
        self.root.update()
        self.assertIn("Could not read the photo broken.png", ft.notice_label.cget("text"))
        self.assertIsNone(ft.view.current_frame())

        # a picture without faces gets a hint and still saves the picture.
        # (Changing a setting makes the photo worker load the detector again instead of reusing
        # the cached one, so the empty detector below is picked up.)
        blank = self.dir / "blank.jpg"
        self.assertTrue(app_store.write_image(blank, arr))
        app_files.load_detector = lambda settings: FakeDetector([])
        a.update_settings(min_face=70)
        ft.load_photo(str(blank))
        self.assertTrue(self.pump(lambda: "No faces found" in ft.faces_text.get("1.0", "end")),
                        ft.faces_text.get("1.0", "end"))
        self.assertIn("No faces found. Saved to saves/photo_blank_", ft.notice_label.cget("text"))
        self.assertEqual(len(list(self.saves.glob("photo_blank_*.png"))), 1)

    def test_files_video_plays_saves_a_log_and_finishes(self):
        clip = self.dir / "clip.avi"
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 20, (W, H))
        if not writer.isOpened():
            self.skipTest("this OpenCV build cannot write MJPG video")
        frame = np.full((H, W, 3), 70, np.uint8)
        for _ in range(8):
            writer.write(frame)
        writer.release()
        factory, caps = self.fake_session_factory([frame] * 8, fps=20.0, loop=False)
        original = app_files.LiveSession
        app_files.LiveSession = factory
        self.addCleanup(lambda: setattr(app_files, "LiveSession", original))

        a = self.app
        a.show_tab("files")
        self.root.update()
        ft = a.files_tab
        ft.load_video(str(clip))
        self.root.update()
        self.assertEqual(ft.state_label.cget("text"), "Video ready")
        self.assertEqual(ft.play_btn.cget("text"), "Play video")
        self.assertEqual(str(ft.play_btn.cget("state")), "normal")
        self.assertEqual(ft.video_status.cget("text").splitlines()[0], "clip.avi")
        self.assertIn("320 x 240", ft.video_status.cget("text"))
        self.assertIsNotNone(ft.view.current_frame())
        ft.log_var.set(True)       # record a mood log for this pass

        ft.play_video()
        self.root.update()
        self.assertEqual(str(ft.play_btn.cget("state")), "disabled")
        self.assertTrue(self.pump(lambda: ft.state_label.cget("text") == "Finished" and
                                  ft.play_btn.cget("text") == "Play again", 12),
                        f"{ft.state_label.cget('text')} / {ft.notice_label.cget('text')}")
        self.assertIn("Saved the mood log and report to saves/", ft.notice_label.cget("text"))
        self.assertEqual(str(ft.report_btn.cget("state")), "normal")
        self.assertEqual(str(ft.notice_label.cget("fg")), theme.OK)
        csvs = list(self.saves.glob("mood_*.csv"))
        self.assertEqual(len(csvs), 1)
        self.assertTrue(csvs[0].with_suffix(".html").is_file())
        info = app_store.read_session(csvs[0])
        self.assertIsNotNone(info)
        self.assertEqual(len(info.faces), 1)
        self.assertNotIn("REC", ft.video_status.cget("text").splitlines()[0])
        self.assertTrue(caps and caps[0].released)
        self.assertEqual(a.mood_tab.tree.get_children(), (info.name,))

        # the log stays on disk if the user records a second pass without the log box checked
        ft.log_var.set(False)
        ft.play_video()
        self.assertTrue(self.pump(lambda: ft.state_label.cget("text") == "Playing", 5))
        self.assertTrue(self.pump(lambda: ft.state_label.cget("text") == "Finished" and
                                  ft.play_btn.cget("text") == "Play again", 12),
                        f"{ft.state_label.cget('text')} / {ft.notice_label.cget('text')}")
        self.assertIn("Video finished. Press 'Play again'", ft.notice_label.cget("text"))
        self.assertEqual(len(list(self.saves.glob("mood_*.csv"))), 1)

    def test_live_tab_runs_records_games_screenshots_and_stops(self):
        frame = np.full((H, W, 3), 80, np.uint8)
        factory, caps = self.fake_session_factory([frame])
        original = app_live.LiveSession
        app_live.LiveSession = factory
        self.addCleanup(lambda: setattr(app_live, "LiveSession", original))

        a = self.app
        a.show_tab("live")
        self.root.update()
        lt = a.live_tab
        lt.start_camera(then_log=True, then_game=True)
        self.root.update()
        self.assertEqual(lt.start_btn.cget("text"), "Stop camera")
        self.assertTrue(self.pump(lambda: lt.state_label.cget("text") == "Recording", 8),
                        f"{lt.state_label.cget('text')} / {lt.notice_label.cget('text')}")
        self.assertEqual(lt.start_btn.cget("text"), "Stop camera")
        self.assertEqual(lt.rec_btn.cget("text"), "Stop and save")
        self.assertTrue(self.pump(lambda: lt.game_btn.cget("text") == "Stop game", 5))
        self.assertEqual(str(lt.shot_btn.cget("state")), "normal")
        self.assertEqual(str(lt.report_btn.cget("state")), "disabled")
        self.assertTrue(self.pump(lambda: lt.view.current_frame() is not None, 5))
        self.assertTrue(self.pump(lambda: lt.hud_label.cget("text").startswith("Recording  |  Fake model"), 5),
                        lt.hud_label.cget("text"))
        self.assertIn("faces: 1", lt.hud_label.cget("text"))

        lt.screenshot()
        self.assertTrue(self.pump(lambda: "Saved screenshot: saves/emotion_" in lt.notice_label.cget("text"), 5),
                        lt.notice_label.cget("text"))
        shots = list(self.saves.glob("emotion_*.png"))
        self.assertEqual(len(shots), 1)
        self.assertEqual(app_store.read_image(shots[0]).shape, (H, W, 3))

        # the Game tab follows the running game
        a.show_tab("game")
        self.root.update()
        self.assertIn("Game on the Live tab", a.game_tab.status_label.cget("text"))
        self.assertEqual(a.game_tab.play_btn.cget("text"), "Stop game")

        # stop the camera: log is saved, the game ends, buttons reset
        a.show_tab("live")
        self.root.update()
        time.sleep(0.35)
        lt.stop_camera()
        self.root.update()
        self.assertEqual(lt.state_label.cget("text"), "Stopped")
        self.assertEqual(lt.start_btn.cget("text"), "Start camera")
        self.assertEqual(lt.rec_btn.cget("text"), "Start recording")
        self.assertEqual(lt.game_btn.cget("text"), "Start game")
        self.assertEqual(str(lt.shot_btn.cget("state")), "disabled")
        self.assertEqual(str(lt.report_btn.cget("state")), "normal")
        self.assertEqual(lt.hud_label.cget("text"), "")
        self.assertIsNone(lt.view.current_frame())
        self.assertIn("Game over. Score", lt.notice_label.cget("text"))
        self.assertTrue(self.pump(lambda: a.game_tab.play_btn.cget("text") == "Play now", 3))
        self.assertIn("No game is running", a.game_tab.status_label.cget("text"))
        csvs = list(self.saves.glob("mood_*.csv"))
        self.assertEqual(len(csvs), 1)
        self.assertTrue(csvs[0].with_suffix(".html").is_file())
        rows = a.mood_tab.tree.get_children()
        self.assertEqual(len(rows), 1)
        a.show_tab("home")
        self.root.update()
        self.assertIn("1 saved session\n", a.home_tab.sessions_count.cget("text"))
        self.assertTrue(caps and caps[0].released)

        # starting again after a stop works and the previous report stays reachable
        lt.start_camera()
        self.assertTrue(self.pump(lambda: lt.state_label.cget("text") == "Running", 8),
                        f"{lt.state_label.cget('text')} / {lt.notice_label.cget('text')}")
        self.assertEqual(len(caps), 2)
        lt.stop_camera()
        self.root.update()
        self.assertEqual(lt.state_label.cget("text"), "Stopped")
        self.assertEqual(lt.notice_label.cget("text"), "")   # no new log, so no stale "Saved" note


class JobFormTests(WindowTestCase):
    def test_train_and_compare_forms_show_errors_and_never_start_bad_jobs(self):
        a = self.app
        a.show_tab("train")
        self.root.update()
        tt = a.train_tab
        self.assertEqual(tt.state_label.cget("text"), "Idle")
        a.data_var.set(str(self.dir / "no-such-data"))
        tt._on_start()
        self.root.update()
        self.assertIn("Can't find the data", tt.status_label.cget("text"))
        self.assertFalse(tt.is_busy())
        self.assertEqual(str(tt.start_btn.cget("state")), "normal")

        data = self.dir / "fer2013"
        (data / "train").mkdir(parents=True)
        (data / "test").mkdir()
        a.data_var.set(str(data))
        tt.epochs_var.set("0")
        tt._on_start()
        self.assertIn("Epochs must be between 1 and 1000", tt.status_label.cget("text"))
        tt.epochs_var.set("2")
        tt.lr_var.set("abc")
        tt._on_start()
        self.assertIn("Learning rate must be a number", tt.status_label.cget("text"))
        tt.lr_var.set("0.001")
        tt.out_var.set(str(self.dir / "model.bin"))
        tt._on_start()
        self.assertIn("must end with .onnx", tt.status_label.cget("text"))
        self.assertFalse(tt.is_busy())
        self.assertIsNone(tt.job)

        a.show_tab("compare")
        self.root.update()
        ct = a.compare_tab
        ct.model_var.set(str(self.dir / "missing.onnx"))
        ct._on_start()
        self.root.update()
        self.assertIn("Can't find the model file", ct.status_label.cget("text"))
        self.assertFalse(ct.is_busy())
        model = self.dir / "m.onnx"
        model.write_bytes(b"x")
        ct.model_var.set(str(model))
        ct._on_start()
        self.assertIn("m.json", ct.status_label.cget("text"))
        self.assertFalse(ct.is_busy())
        model.with_suffix(".json").write_text("{}", encoding="utf-8")
        ct.limit_var.set("-5")
        ct._on_start()
        self.assertIn("Limit must be between", ct.status_label.cget("text"))
        self.assertFalse(ct.is_busy())
        self.assertIsNone(ct.job)

    def test_train_log_streams_a_child_process_and_resets_the_buttons(self):
        tt = self.app.train_tab
        code = "print('hello from the job', flush=True); import sys; sys.exit(0)"
        tt._start_job("probe", [sys.executable, "-u", "-c", code])
        self.root.update()
        self.assertTrue(tt.is_busy())
        self.assertEqual(str(tt.start_btn.cget("state")), "disabled")
        self.assertEqual(str(tt.stop_btn.cget("state")), "normal")
        self.assertEqual(tt.state_label.cget("text"), "Working...")
        self.assertTrue(self.pump(lambda: not tt.is_busy(), 12), tt.log.get("1.0", "end"))
        self.assertIn("hello from the job", tt.log.get("1.0", "end"))
        self.assertEqual(str(tt.start_btn.cget("state")), "normal")
        self.assertEqual(str(tt.stop_btn.cget("state")), "disabled")
        self.assertEqual(tt.state_label.cget("text"), "Idle")
        self.assertIsNone(tt.job)

    def test_compare_log_streams_a_child_process_and_resets_the_buttons(self):
        ct = self.app.compare_tab
        code = "print('compare probe ran', flush=True)"
        ct._start_job("probe", [sys.executable, "-u", "-c", code])
        self.root.update()
        self.assertTrue(ct.is_busy())
        self.assertTrue(self.pump(lambda: not ct.is_busy(), 12), ct.log.get("1.0", "end"))
        self.assertIn("compare probe ran", ct.log.get("1.0", "end"))
        self.assertEqual(ct.state_label.cget("text"), "Idle")
        self.assertEqual(str(ct.start_btn.cget("state")), "normal")
        self.assertEqual(str(ct.stop_btn.cget("state")), "disabled")


if __name__ == "__main__":
    unittest.main()
