import csv
import inspect
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import fer2013_data as fd

try:
    import torch
    import onnxruntime as ort
    from PIL import Image
    import train_fer2013 as tr
    HAVE_TRAINING = True
except ImportError:  # pip install -r requirements-train.txt to run these tests
    HAVE_TRAINING = False


def write_png_dataset(root: Path, train_per_class=2, test_per_class=1):
    rng = np.random.default_rng(0)
    for split, per in (("train", train_per_class), ("test", test_per_class)):
        for cls in fd.CLASS_DIRS:
            folder = root / split / cls
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(per):
                pixels = rng.integers(0, 256, (48, 48), dtype=np.uint8)
                Image.fromarray(pixels, "L").save(folder / f"{i}.png")


def write_csv_dataset(path: Path, n_train=4, n_test=2):
    rows = []
    for usage, n in (("Training", n_train), ("PublicTest", n_test)):
        for i in range(n):
            rows.append({"emotion": i % 7, "pixels": " ".join(["10"] * 48 * 48), "Usage": usage})
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["emotion", "pixels", "Usage"])
        w.writeheader()
        w.writerows(rows)


@unittest.skipUnless(HAVE_TRAINING, "training extras (torch, onnxruntime, pillow) are not installed")
class DataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_folder_loader(self):
        data = self.dir / "fer2013"
        write_png_dataset(data, 2, 1)
        x, y = fd.load_split(data, "train")
        self.assertEqual(x.shape, (14, 48, 48))
        self.assertEqual(x.dtype, np.uint8)
        self.assertEqual(sorted(set(y.tolist())), list(range(7)))
        xt, yt = fd.load_split(data, "test")
        self.assertEqual(xt.shape, (7, 48, 48))
        self.assertEqual(yt.tolist(), list(range(7)))

    def test_csv_loader(self):
        csv_path = self.dir / "fer2013.csv"
        write_csv_dataset(csv_path, 4, 2)
        x, y = fd.load_split(csv_path, "train")
        self.assertEqual(x.shape, (4, 48, 48))
        self.assertEqual(x.dtype, np.uint8)
        self.assertEqual(y.tolist(), [0, 1, 2, 3])
        xt, yt = fd.load_split(csv_path, "test")
        self.assertEqual(xt.shape, (2, 48, 48))
        self.assertEqual(int(xt[0, 0, 0]), 10)
        self.assertEqual(yt.tolist(), [0, 1])

    def test_missing_path_and_empty_folder(self):
        with self.assertRaises(SystemExit):
            fd.load_split(self.dir / "missing", "train")
        (self.dir / "empty" / "train").mkdir(parents=True)
        with self.assertRaises(SystemExit):
            fd.load_split(self.dir / "empty", "train")

    def test_bad_split_name(self):
        with self.assertRaises(ValueError):
            fd.load_csv(self.dir / "x.csv", "valid")


@unittest.skipUnless(HAVE_TRAINING, "training extras (torch, onnxruntime, pillow) are not installed")
class ExportCompatTests(unittest.TestCase):
    """The ONNX export call must work on PyTorch 2.2/2.3, which lack the dynamo argument."""

    def test_old_torch_export_has_no_dynamo(self):
        def old_export(model, args, f, export_params=True, input_names=None, output_names=None):
            pass

        kw = tr.export_kwargs(old_export)
        self.assertEqual(kw, {"input_names": ["face"], "output_names": ["logits"]})

    def test_new_torch_export_gets_dynamo_false(self):
        def new_export(model, args, f, input_names=None, output_names=None, dynamo=False):
            pass

        kw = tr.export_kwargs(new_export)
        self.assertIs(kw["dynamo"], False)
        self.assertEqual(kw["input_names"], ["face"])

    def test_real_torch_export_matches_its_signature(self):
        kw = tr.export_kwargs(torch.onnx.export)
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            self.assertIs(kw["dynamo"], False)
        else:
            self.assertNotIn("dynamo", kw)

    def test_torch_version_is_in_the_supported_range(self):
        major = int(torch.__version__.split(".")[0])
        self.assertGreaterEqual(major, 2)


@unittest.skipUnless(HAVE_TRAINING, "training extras (torch, onnxruntime, pillow) are not installed")
class ModelTests(unittest.TestCase):
    def test_both_models_forward(self):
        torch.manual_seed(0)
        for arch in ("cnn", "resnet"):
            model = tr.make_model(arch, 7)
            model.eval()
            with torch.no_grad():
                out = model(torch.rand(2, 1, 48, 48) * 255)
            self.assertEqual(tuple(out.shape), (2, 7), arch)
            self.assertTrue(torch.isfinite(out).all(), arch)
        resnet = tr.make_model("resnet")
        self.assertTrue(any(isinstance(m, tr.ResidualBlock) for m in resnet.modules()))

    def test_unknown_arch(self):
        with self.assertRaises(ValueError):
            tr.make_model("transformer")

    def test_resnet_exports_to_onnx(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "resnet.onnx"
            meta_path = tr.export_onnx(tr.make_model("resnet"), out, "resnet")
            self.assertTrue(out.is_file())
            self.assertEqual(json.loads(meta_path.read_text())["arch"], "resnet")
            sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
            inp = sess.get_inputs()[0]
            self.assertEqual([int(v) for v in inp.shape], [1, 1, 48, 48])
            y = sess.run(None, {inp.name: np.zeros((1, 1, 48, 48), np.float32)})[0]
            self.assertEqual(y.shape, (1, 7))
            self.assertTrue(np.isfinite(y).all())

    def test_checkpoint_roundtrip_and_old_format(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "sub" / "m.pt"
            state = tr._clone_state(tr.make_model("resnet"))
            tr.save_checkpoint(p, state, "resnet", 4, 0.66)
            ckpt = tr.load_checkpoint(p)
            self.assertEqual(ckpt["arch"], "resnet")
            self.assertEqual(ckpt["epoch"], 4)
            self.assertAlmostEqual(ckpt["best"], 0.66)
            self.assertEqual(set(ckpt["model"]), set(state))
            old = Path(d) / "old.pt"
            torch.save(tr._clone_state(tr.make_model("cnn")), old)
            ckpt = tr.load_checkpoint(old)
            self.assertEqual(ckpt["arch"], "cnn")
            self.assertEqual(ckpt["epoch"], 0)
            with self.assertRaises(SystemExit):
                tr.load_checkpoint(Path(d) / "missing.pt")


@unittest.skipUnless(HAVE_TRAINING, "training extras (torch, onnxruntime, pillow) are not installed")
class TrainEndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls._tmp.name)
        cls.data = cls.dir / "fer2013"
        write_png_dataset(cls.data, 2, 1)
        cls.out = cls.dir / "models" / "tiny.onnx"
        cls.hist = cls.dir / "history.csv"
        cls.result = tr.main(["--data", str(cls.data), "--epochs", "1", "--batch", "7", "--workers", "0",
                              "--out", str(cls.out), "--seed", "7", "--history", str(cls.hist)])

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_training_writes_model_metadata_and_checkpoint(self):
        self.assertTrue(self.out.is_file())
        self.assertTrue(self.out.with_suffix(".json").is_file())
        self.assertTrue(self.out.with_suffix(".pt").is_file())
        meta = json.loads(self.out.with_suffix(".json").read_text())
        self.assertEqual(meta["labels"], fd.LABELS)
        self.assertEqual(meta["input_size"], 48)
        self.assertEqual(meta["arch"], "cnn")
        self.assertGreaterEqual(self.result["best"], 0.0)
        self.assertLessEqual(self.result["best"], 1.0)

    def test_history_csv(self):
        with open(self.hist, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows[0], ["epoch", "loss", "test_acc", "seconds"])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1][0], "1")

    def test_exported_model_runs_in_the_app_model_class(self):
        from emotion_model import EmotionModel
        sess = ort.InferenceSession(str(self.out), providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        self.assertEqual([int(v) for v in inp.shape], [1, 1, 48, 48])
        y = sess.run(None, {inp.name: np.zeros((1, 1, 48, 48), np.float32)})[0]
        self.assertEqual(y.shape, (1, 7))
        self.assertTrue(np.isfinite(y).all())
        model = EmotionModel.custom(self.out)
        probs = model.predict(np.random.default_rng(0).integers(0, 256, (64, 64), dtype=np.uint8))
        self.assertEqual(len(probs), 7)
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=6)

    def test_resume_and_early_stop(self):
        out2 = self.dir / "models" / "tiny_resumed.onnx"
        tr.main(["--data", str(self.data), "--resume", str(self.out.with_suffix(".pt")),
                 "--epochs", "2", "--batch", "7", "--workers", "0", "--out", str(out2),
                 "--early-stop", "1", "--seed", "8"])
        self.assertTrue(out2.is_file())
        self.assertTrue(out2.with_suffix(".json").is_file())
        self.assertTrue(out2.with_suffix(".pt").is_file())
        meta = json.loads(out2.with_suffix(".json").read_text())
        self.assertEqual(meta["arch"], "cnn")

    def test_bad_arguments_are_refused(self):
        with self.assertRaises(SystemExit):
            tr.main(["--data", str(self.data), "--epochs", "0"])
        with self.assertRaises(SystemExit):
            tr.main(["--data", str(self.data), "--batch", "0"])
        with self.assertRaises(SystemExit):
            tr.main(["--data", str(self.data), "--resume", str(self.dir / "nope.pt")])


if __name__ == "__main__":
    unittest.main()
