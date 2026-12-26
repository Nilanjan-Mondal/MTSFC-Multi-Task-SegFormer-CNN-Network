
"""Read-only adapter for the original RoadCare research model."""

import csv
import hashlib
import importlib.util
import io
import math
import os
import sys
import tempfile
import threading

from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "original_model"

CHECKPOINT_DIR = MODEL_DIR / "checkpoints"

MODELS = {
    "combined": (
        "best_seg_model.pth",
        "best_model.pth",
    )
}

CSV_NAMES = {
    "summary": "combined_total_metrics.csv",
    "history": "history.csv",
    "samples": "combined_per_sample_metrics.csv",
    "depth": "depth_gt_vs_pred_global_summary.csv",
    "comparison": "depth_gt_vs_pred_comparison.csv",
}

SOURCE_HASHES = {
    "roadcare_v3_core.py":
        "d40815e01c5c3fdecc69eca74e984c549b495ecec9b816c1cbedfefa1c9582ba",

    "evaluate_roadcare_v3_depth_percentage_clean.py":
        "17ee52d6e5cbfc5b78c0cdc14ce3bd052587ce4829f94ebca15df1cbdd8d179a",
}

SOURCE_LOCK = threading.RLock()

IMAGE_EXTS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tif", ".tiff",
}


def default_archive():
    """
    Compatibility function for the existing API.

    Returns the standalone model directory,
    rather than a ZIP archive.
    """
    return str(MODEL_DIR)


def load_original(path, name, digest):
    """Import and verify an unmodified original research module."""

    path = Path(path).resolve()

    if not path.is_file():
        raise FileNotFoundError(
            f"Original research file not found: {path}"
        )

    actual_digest = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    if actual_digest != digest:
        raise ValueError(
            f"{path.name} differs from the verified original source."
        )

    with SOURCE_LOCK:

        if name in sys.modules:

            existing = sys.modules[name]

            if getattr(
                existing,
                "_roadcare_archive_sha256",
                None
            ) != digest:

                raise RuntimeError(
                    "A different research module is already loaded. "
                    "Restart the server."
                )

            return existing

        spec = importlib.util.spec_from_file_location(
            name,
            path
        )

        if not spec or not spec.loader:
            raise RuntimeError(
                f"Cannot import original module {name}"
            )

        module = importlib.util.module_from_spec(spec)

        sys.modules[name] = module

        try:
            spec.loader.exec_module(module)

        except Exception:
            sys.modules.pop(name, None)
            raise

        module._roadcare_archive_sha256 = digest

        return module


def csv_rows(text):

    def value(s):

        if not s:
            return None

        try:
            n = float(s)

            return n if math.isfinite(n) else None

        except ValueError:
            return s

    return [
        {
            k: value(v) if k != "sample_key" else v
            for k, v in row.items()
        }
        for row in csv.DictReader(io.StringIO(text))
    ]


class Project:

    def __init__(self, path=None):

        self.path = Path(
            path or MODEL_DIR
        ).expanduser().resolve(strict=True)

        if not self.path.is_dir():

            raise ValueError(
                "Choose the original_model directory."
            )

        self.identity = (str(self.path),)

        self._tmp = tempfile.TemporaryDirectory(
            prefix="roadcare-standalone-"
        )

        self.workdir = Path(self._tmp.name)

        self.models = {}

        self.tables = {}

        self.counts = {
            "images": 0,
            "depths": 0,
            "labels": 0,
        }

        self.duplicates = {
            "images": 0,
            "depths": 0,
            "labels": 0,
        }

        self.loaded_models = None

        self.job = {"status": "idle"}

        self.fresh_tables = None

        self.data_dir = None

        self.dataset_available = False

        self.samples = {}

        self.test_map = []

        self.test_index = {}

        try:

            # Locate the actual original trained checkpoints.

            for filename in MODELS["combined"]:

                checkpoint = (
                    self.path
                    / "checkpoints"
                    / filename
                )

                if not checkpoint.is_file():

                    raise FileNotFoundError(
                        f"Original checkpoint not found: {checkpoint}"
                    )

                self.models[filename] = checkpoint

            os.environ.setdefault(
                "MPLBACKEND",
                "Agg"
            )

            # Import the original research architecture.

            self.core = load_original(
                self.path / "roadcare_v3_core.py",
                "roadcare_v3_core",
                SOURCE_HASHES["roadcare_v3_core.py"],
            )

            # Import the original research evaluator.

            evaluator_name = (
                "evaluate_roadcare_v3_depth_percentage_clean"
            )

            self.evaluator = load_original(
                self.path / f"{evaluator_name}.py",
                evaluator_name,
                SOURCE_HASHES[f"{evaluator_name}.py"],
            )

            # Optional original dataset.

            self._load_optional_dataset()

            # Optional historical research results.

            self._load_optional_tables()

        except Exception:

            self._tmp.cleanup()

            raise

    def _load_optional_dataset(self):

        candidates = (
            ROOT / "Dataset",
            self.path / "Dataset",
        )

        for candidate in candidates:

            if all(
                (candidate / folder).is_dir()
                for folder in self.counts
            ):

                self.data_dir = candidate

                break

        # Dataset is not required for uploaded-image inference.

        if self.data_dir is None:
            return

        for folder in self.counts:

            paths = []

            for p in (self.data_dir / folder).iterdir():

                if not p.is_file():
                    continue

                ext = p.suffix.lower()

                allowed = (
                    (folder == "images" and ext in IMAGE_EXTS)
                    or
                    (folder == "depths" and ext == ".npy")
                    or
                    (folder == "labels" and ext == ".txt")
                )

                if allowed:
                    paths.append(p)

            self.counts[folder] = len(paths)

            self.duplicates[folder] = (
                len(paths)
                - len({
                    self.core.key_from_filename(p)
                    for p in paths
                })
            )

        # Use the original research dataset matching function.

        file_map = self.core.build_file_map(
            self.core.resolve_data_dir(self.data_dir)
        )

        if not file_map:
            return

        # Use the original dataset splitting function.

        train, validation, test = self.core.split_file_map(
            file_map,
            train_split=0.70,
            val_split=0.15,
            seed=42,
        )

        self.test_map = test

        self.test_index = {
            s["key"]: i
            for i, s in enumerate(test)
        }

        self.samples = {
            s["key"]: {**s, "split": split}

            for split, group in (
                ("train", train),
                ("validation", validation),
                ("test", test),
            )

            for s in group
        }

        self.samples = dict(
            sorted(self.samples.items())
        )

        self.dataset_available = bool(self.samples)

    def _load_optional_tables(self):

        directories = (
            ROOT / "results",
            self.path / "results",
        )

        for directory in directories:

            if not directory.is_dir():
                continue

            for key, filename in CSV_NAMES.items():

                matches = sorted(
                    directory.rglob(filename)
                )

                if matches and key not in self.tables:

                    self.tables[key] = matches[0]

    def metadata(self):

        return {
            "archive": str(self.path),

            "model_directory": str(self.path),

            "standalone": True,

            "dataset_available": self.dataset_available,

            "counts": self.counts,

            "matched": len(self.samples),

            "duplicates": self.duplicates,

            "splits": dict(
                Counter(
                    s["split"]
                    for s in self.samples.values()
                )
            ),

            "checkpoints": list(
                MODELS["combined"]
            ),

            "source_hashes": SOURCE_HASHES,

            "duplicate_order": (
                "Original matcher over local dataset files"
                if self.dataset_available
                else "No dataset attached"
            ),
        }

    def table(self, key):

        path = self.tables.get(key)

        if not path:
            return []

        return csv_rows(
            path.read_text(
                encoding="utf-8-sig"
            )
        )

    def metrics(self):

        if self.fresh_tables is None:

            return {
                key: self.table(key)
                for key in CSV_NAMES
            }

        return {
            **self.fresh_tables,
            "history": self.table("history"),
        }
