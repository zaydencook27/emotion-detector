import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app_store
import app_tasks


class PackageTests(unittest.TestCase):
    def test_missing_packages_for_training_and_comparing(self):
        none_found = lambda name: None
        with mock.patch.object(app_tasks, "find_spec", side_effect=none_found):
            self.assertEqual(app_tasks.missing_packages("train"), ["PyTorch", "onnx", "Pillow"])
            self.assertEqual(app_tasks.missing_packages("compare"), ["Pillow"])
        all_found = lambda name: object()
        with mock.patch.object(app_tasks, "find_spec", side_effect=all_found):
            self.assertEqual(app_tasks.missing_packages("train"), [])
            self.assertEqual(app_tasks.missing_packages("compare"), [])
        only_torch_missing = lambda name: None if name == "torch" else object()
        with mock.patch.object(app_tasks, "find_spec", side_effect=only_torch_missing):
            self.assertEqual(app_tasks.missing_packages("train"), ["PyTorch"])
            self.assertEqual(app_tasks.missing_packages("compare"), [])

    def test_commands_use_this_python_and_the_right_script(self):
        args = ["--data", "d"]
        self.assertEqual(app_tasks.train_command(args), [sys.executable, "-u", str(app_tasks.TRAIN_SCRIPT), "--data", "d"])
        self.assertEqual(app_tasks.compare_command(args), [sys.executable, "-u", str(app_tasks.COMPARE_SCRIPT), "--data", "d"])
        pip = app_tasks.pip_command()
        self.assertEqual(pip[:4], [sys.executable, "-m", "pip", "install"])
        self.assertIn("-r", pip)
        self.assertEqual(pip[-1], str(app_tasks.TRAIN_REQUIREMENTS))


class ArgTests(unittest.TestCase):
    def test_train_args_defaults_and_optional_flags(self):
        args = app_tasks.train_args(data="D", out="M.onnx")
        self.assertEqual(args, ["--data", "D", "--epochs", "40", "--batch", "128", "--lr", "0.001",
                                "--arch", "cnn", "--workers", "2", "--seed", "42", "--out", "M.onnx"])
        args = app_tasks.train_args(data="D", out="M.onnx", epochs=3, batch=8, lr=0.01, arch="resnet",
                                    workers=0, seed=7, early_stop=2, resume="C.pt", history="H.csv")
        self.assertEqual(args, ["--data", "D", "--epochs", "3", "--batch", "8", "--lr", "0.01",
                                "--arch", "resnet", "--workers", "0", "--seed", "7", "--out", "M.onnx",
                                "--early-stop", "2", "--resume", "C.pt", "--history", "H.csv"])
        self.assertNotIn("--early-stop", app_tasks.train_args(data="D", out="M.onnx", early_stop=0))
        self.assertNotIn("--resume", app_tasks.train_args(data="D", out="M.onnx", resume="  "))
        self.assertNotIn("--history", app_tasks.train_args(data="D", out="M.onnx", history=""))

    def test_compare_args(self):
        self.assertEqual(app_tasks.compare_args(data="D", model="M.onnx"),
                         ["--data", "D", "--model", "M.onnx", "--limit", "0"])
        self.assertEqual(app_tasks.compare_args(data="D", model="M.onnx", limit=500, out="C.md"),
                         ["--data", "D", "--model", "M.onnx", "--limit", "500", "--out", "C.md"])
        self.assertEqual(app_tasks.compare_args(data="D", model="M.onnx", out="  "),
                         ["--data", "D", "--model", "M.onnx", "--limit", "0"])


class FormTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.data = self.dir / "fer2013"
        (self.data / "train").mkdir(parents=True)
        (self.data / "test").mkdir()
        self.out = self.dir / "my_model.onnx"

    def train_form(self, **changes):
        form = {"data": str(self.data), "out": str(self.out), "arch": "cnn", "epochs": "5",
                "batch": "16", "lr": "0.01", "workers": "0", "seed": "42", "early_stop": "0",
                "resume": "", "history": ""}
        form.update(changes)
        return form

    def compare_form(self, **changes):
        model = self.dir / "m.onnx"
        model.write_bytes(b"x")
        model.with_suffix(".json").write_text("{}", encoding="utf-8")
        form = {"data": str(self.data), "model": str(model), "limit": "0", "out": ""}
        form.update(changes)
        return form

    def test_valid_train_form(self):
        args, err = app_tasks.parse_train_form(self.train_form(arch="resnet", epochs="5", early_stop="2"))
        self.assertIsNone(err)
        self.assertEqual(args, ["--data", str(self.data), "--epochs", "5", "--batch", "16", "--lr", "0.01",
                                "--arch", "resnet", "--workers", "0", "--seed", "42", "--out", str(self.out),
                                "--early-stop", "2"])

    def test_train_form_accepts_a_csv_file_resume_and_history(self):
        csv = self.dir / "fer2013.csv"
        csv.write_text("emotion,pixels,Usage\n", encoding="utf-8")
        resume = self.dir / "run.pt"
        resume.write_bytes(b"x")
        history = self.dir / "history.csv"
        args, err = app_tasks.parse_train_form(self.train_form(
            data=str(csv), resume=str(resume), history=str(history), early_stop="0"))
        self.assertIsNone(err)
        self.assertIn("--data", args)
        self.assertEqual(args[args.index("--data") + 1], str(csv))
        self.assertEqual(args[args.index("--resume") + 1], str(resume))
        self.assertEqual(args[args.index("--history") + 1], str(history))
        self.assertNotIn("--early-stop", args)

    def test_train_form_resolves_relative_paths_against_the_project(self):
        # "fer2013" exists in the project folder in a real install; here just check the resolution rule
        args, err = app_tasks.parse_train_form(self.train_form(out="my_model.onnx"))
        self.assertIsNone(err)
        self.assertEqual(args[args.index("--out") + 1], str(app_store.APP_DIR / "my_model.onnx"))

    def test_train_form_errors(self):
        cases = [
            ({"data": ""}, "Pick the FER-2013 data"),
            ({"data": str(self.dir / "nope")}, "Can't find the data"),
            ({"arch": "transformer"}, "cnn or resnet"),
            ({"epochs": "x"}, "Epochs must be a whole number"),
            ({"epochs": "0"}, "Epochs must be between 1 and 1000"),
            ({"epochs": "1001"}, "Epochs must be between 1 and 1000"),
            ({"batch": "0"}, "Batch size must be between 1 and 16384"),
            ({"workers": "-1"}, "Workers must be between 0 and 64"),
            ({"seed": "-2"}, "Seed must be between"),
            ({"seed": "abc"}, "Seed must be a whole number"),
            ({"early_stop": "-1"}, "Early stop must be between 0 and 1000"),
            ({"lr": "abc"}, "Learning rate must be a number"),
            ({"lr": "0"}, "Learning rate must be above 0 and at most 1"),
            ({"lr": "1.5"}, "Learning rate must be above 0 and at most 1"),
            ({"out": ""}, "Give a name for the model file"),
            ({"out": "model.bin"}, "must end with .onnx"),
            ({"resume": str(self.dir / "missing.pt")}, "Can't find the checkpoint"),
        ]
        for change, needle in cases:
            args, err = app_tasks.parse_train_form(self.train_form(**change))
            self.assertIsNone(args, change)
            self.assertIsNotNone(err, change)
            self.assertIn(needle, err, change)

    def test_valid_compare_form(self):
        form = self.compare_form()
        args, err = app_tasks.parse_compare_form(form)
        self.assertIsNone(err)
        self.assertEqual(args, ["--data", str(self.data), "--model", form["model"], "--limit", "0"])
        out = self.dir / "comparison.md"
        args, err = app_tasks.parse_compare_form(self.compare_form(limit="500", out=str(out)))
        self.assertIsNone(err)
        self.assertEqual(args, ["--data", str(self.data), "--model", form["model"], "--limit", "500",
                                "--out", str(out)])

    def test_compare_form_errors(self):
        model = self.dir / "m.onnx"
        no_meta = self.dir / "bare.onnx"
        no_meta.write_bytes(b"x")
        cases = [
            ({"data": ""}, "Pick the FER-2013 data"),
            ({"data": str(self.dir / "nope")}, "Can't find the data"),
            ({"model": ""}, "Pick your trained model file"),
            ({"model": str(self.dir / "nope.onnx")}, "Can't find the model file"),
            ({"model": str(no_meta)}, "bare.json"),
            ({"limit": "-1"}, "Limit must be between"),
            ({"limit": "ten"}, "Limit must be a whole number"),
            ({"out": "table.txt"}, "must end with .md"),
        ]
        for change, needle in cases:
            args, err = app_tasks.parse_compare_form(self.compare_form(**change))
            self.assertIsNone(args, change)
            self.assertIsNotNone(err, change)
            self.assertIn(needle, err, change)
        self.assertTrue(model.is_file())


class ProcessJobTests(unittest.TestCase):
    def drain(self, job, timeout=20.0):
        items = []
        deadline = time.time() + timeout
        while time.time() < deadline:
            items.extend(job.poll())
            if any(i[0] == "done" for i in items):
                return items
            time.sleep(0.02)
        raise AssertionError(f"job did not finish; got {items}")

    def test_output_lines_and_exit_code(self):
        job = app_tasks.ProcessJob([sys.executable, "-u", "-c",
                                    "print('hello'); print('world'); import sys; sys.exit(3)"])
        self.assertTrue(job.start())
        items = self.drain(job)
        self.assertEqual([i[1] for i in items if i[0] == "line"], ["hello", "world"])
        self.assertEqual(items[-1], ("done", 3))
        self.assertFalse(job.running())

    def test_a_command_that_cannot_start_is_reported_as_a_job_result(self):
        job = app_tasks.ProcessJob(["definitely-not-a-real-program-xyz"])
        self.assertFalse(job.start())
        items = job.poll()
        self.assertEqual(items[0][0], "line")
        self.assertIn("Could not start the job", items[0][1])
        self.assertEqual(items[-1], ("done", 127))

    def test_stop_ends_a_long_job_quickly(self):
        job = app_tasks.ProcessJob([sys.executable, "-u", "-c",
                                    "import time; print('started', flush=True); time.sleep(60)"])
        self.assertTrue(job.start())
        deadline, seen = time.time() + 15, False
        while time.time() < deadline and not seen:
            seen = any(i == ("line", "started") for i in job.poll())
            time.sleep(0.02)
        self.assertTrue(seen)
        t0 = time.time()
        job.stop()
        items = self.drain(job, timeout=12)
        self.assertLess(time.time() - t0, 10)
        self.assertEqual(items[-1][0], "done")
        self.assertNotEqual(items[-1][1], 0)

    def test_job_runs_in_the_project_folder(self):
        job = app_tasks.ProcessJob([sys.executable, "-u", "-c", "import os; print(os.getcwd())"])
        self.assertTrue(job.start())
        lines = [i[1] for i in self.drain(job) if i[0] == "line"]
        self.assertEqual(Path(lines[0]).resolve(), app_store.APP_DIR.resolve())


class BackgroundCallTests(unittest.TestCase):
    def wait(self, call, timeout=10.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            result = call.poll()
            if result is not None:
                return result
            time.sleep(0.01)
        raise AssertionError("background call did not finish")

    def test_result_is_returned(self):
        call = app_tasks.BackgroundCall()
        call.start(lambda: {"answer": 42})
        self.assertEqual(self.wait(call), ("ok", {"answer": 42}))

    def test_errors_are_returned_not_raised(self):
        def boom():
            raise ValueError("nope")
        call = app_tasks.BackgroundCall()
        call.start(boom)
        status, exc = self.wait(call)
        self.assertEqual(status, "error")
        self.assertIsInstance(exc, ValueError)
        self.assertEqual(str(exc), "nope")


if __name__ == "__main__":
    unittest.main()
