"""Transport adapter only: all model and evaluation calls go to the original code."""
import argparse
import base64
import io
import math
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .project import MODELS, CSV_NAMES, csv_rows

LOCK = threading.RLock()


def b64array(array, dtype="<f4"):
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode("ascii")


def image_uri(rgb):
    buf = io.BytesIO()
    # RGB reconstructed by the original evaluator; conversion is for display only.
    Image.fromarray(np.rint(rgb * 255).astype(np.uint8)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def json_row(row):
    return {
        k: None if isinstance(v, (float, np.floating)) and not math.isfinite(v)
        else v.item() if isinstance(v, np.generic) else v
        for k, v in row.items()
    }


def original_models(project):
    import torch
    if project.loaded_models is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        seg, size, embed = project.evaluator.load_model(project.models["best_seg_model.pth"], device)
        depth, size2, _ = project.evaluator.load_model(
            project.models["best_model.pth"], device,
            img_size_override=size, depth_embed_override=embed,
        )
        if size2 != size:
            raise ValueError("Original checkpoint resolutions differ.")
        # Metadata only. The original load_model() above owns all state loading.
        epochs = [torch.load(project.models[name], map_location="cpu", weights_only=True).get("epoch")
                  for name in MODELS["combined"]]
        project.loaded_models = (seg, depth, size, device, epochs)
    return project.loaded_models


def predict_item(project, item, has_gt, sample_index=0):
    began = time.perf_counter()
    with LOCK:
        seg, depth, size, device, epochs = original_models(project)
        dataset = project.core.PotholeRGBDDataset([item], size, train=False)
        start = time.perf_counter()
        # Unmodified original preprocessing, forward passes, argmax, and denormalization.
        rgb, seg_gt, prob, mask, gt, pred, valid, key = project.evaluator.predict_combined(
            seg, depth, dataset, 0, device,
        )
        ms = (time.perf_counter() - start) * 1000
        ev = project.evaluator
        display = ev.get_pred_depth_display_region(mask, pred)
        data = {
            "size": size, "image": image_uri(rgb),
            "probability": b64array(prob), "mask": b64array(mask, "u1"),
            "depth": b64array(pred), "display_region": b64array(display, "u1"),
            "masked_depth": b64array(np.where(display, pred, np.nan)),
            "device": str(device), "inference_ms": round(ms, 1),
            "total_ms": round((time.perf_counter() - began) * 1000, 1),
            "mode": "combined", "checkpoints": list(MODELS["combined"]),
            "epochs": epochs, "parameters": ev.count_params(seg)[0],
            "source": "original_evaluator",
        }
        if has_gt:
            row = ev.compute_per_sample_metrics(sample_index, key, seg_gt, mask, prob, gt, pred, valid)
            comparison = ev.compute_depth_comparison_row(sample_index, key, seg_gt, mask, gt, pred, valid)
            region = ev.get_depth_comparison_region(seg_gt, gt, pred, valid)
            ape = np.full_like(gt, np.nan, dtype=np.float32)
            # Original percentage-error helper, using the same float32 values as
            # the original visualization. Only transport/packing is added here.
            _, ape[region] = ev.compute_percentage_errors(gt[region], pred[region])
            data["ground_truth"] = {
                "mask": b64array(seg_gt, "u1"), "depth": b64array(gt),
                "valid": b64array(valid, "u1"), "region": b64array(region, "u1"),
                "absolute_percentage_error": b64array(ape),
            }
            data["evaluation"] = {"metrics": json_row(row), "comparison": json_row(comparison)}
        else:
            data["ground_truth"] = None
            data["evaluation"] = None
        # Original evaluator reports the mean and median inside the predicted
        # pothole. For RGB-only uploads, apply precisely that same expression
        # on its original display region, without inventing ground truth.
        values = pred[display].astype(np.float64)
        data["prediction_summary"] = {
            "count": int(display.sum()),
            "mean": float(np.mean(values)) if values.size else None,
            "median": float(np.median(values)) if values.size else None,
        }
        return data


def predict_upload(project, image_bytes, depth_bytes, label_bytes, filename):
    if (depth_bytes is None) != (label_bytes is None):
        raise ValueError("Supply both the original .npy depth and YOLO label, or neither.")
    with Image.open(io.BytesIO(image_bytes)) as check:
        if check.width * check.height > 35_000_000:
            raise ValueError("Image exceeds the 35-megapixel limit.")
    with tempfile.TemporaryDirectory(prefix="roadcare-upload-") as td:
        root = Path(td)
        image = root / "image"
        image.write_bytes(image_bytes)
        d = root / "depth.npy"
        label = root / "label.txt"
        has_gt = depth_bytes is not None
        if has_gt:
            arr = np.load(io.BytesIO(depth_bytes), allow_pickle=False)
            if not isinstance(arr, np.ndarray) or arr.ndim != 2 or arr.size > 35_000_000:
                raise ValueError("Ground-truth depth must be a 2D NumPy array.")
            d.write_bytes(depth_bytes)
            label.write_bytes(label_bytes)
        else:
            # The original Dataset requires all three paths. Zero millimetres
            # is invalid under the original rules; this empty pairing is never
            # returned or used for evaluation, nor passed into model.forward().
            np.save(d, np.zeros((1, 1), dtype=np.uint16))
            label.write_text("", encoding="utf-8")
        item = {"key": Path(filename or "upload").stem, "img": str(image), "depth": str(d), "label": str(label)}
        return predict_item(project, item, has_gt)



def evaluate_all(project):
    """
    Run the original evaluator end-to-end.
    Only optional PNG generation is disabled.
    """

    import torch

    if not project.dataset_available or not project.test_map:

        raise ValueError(
            "The original test dataset is not installed. "
            "Dataset evaluation requires RGB images, "
            "depth arrays and segmentation labels."
        )

    with LOCK:

        if not torch.cuda.is_available():

            torch.set_num_threads(
                min(4, torch.get_num_threads())
            )

        out = project.workdir / "fresh_evaluation"

        args = argparse.Namespace(

            data_dir=str(project.data_dir),

            seg_checkpoint=str(
                project.models["best_seg_model.pth"]
            ),

            depth_checkpoint=str(
                project.models["best_model.pth"]
            ),

            out_dir=str(out),

            img_size=None,

            depth_embed_dim=None,

            train_split=0.70,

            val_split=0.15,

            seed=42,

            curve_bins=1000,

            save_samples=0,

            error_percent_vmax=100.0,

            num_workers=0,

            cpu=False,
        )

        project.evaluator.evaluate(args)

        result = {}

        for key, filename in CSV_NAMES.items():

            if key == "history":
                continue

            path = next(out.rglob(filename))

            result[key] = csv_rows(
                path.read_text(
                    encoding="utf-8-sig"
                )
            )

        return result

