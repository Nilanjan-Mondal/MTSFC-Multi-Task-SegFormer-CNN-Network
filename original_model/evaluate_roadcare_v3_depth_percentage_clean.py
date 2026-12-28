# """
# RoadCare V3 clean combined evaluation with GT-vs-Pred depth comparison table.

# What this script adds over the previous combined evaluation:

# 1. Keeps the same paper-ready logic:
#    - Segmentation outputs from best_seg_model.pth
#    - Depth outputs from best_model.pth

# 2. Generates clean per-sample images with no title/image overlap.

# 3. Creates a separate output directory by default:
#    Temp/eval_v3_depth_comparison_clean

# 4. Creates a new depth comparison table:
#    depth_gt_vs_pred_comparison.csv
#    depth_gt_vs_pred_comparison.xlsx

# The comparison table compares GT depth and predicted depth inside the GT pothole region only.
# """

# import argparse
# import csv
# import os
# from pathlib import Path

# os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# import numpy as np
# from tqdm import tqdm

# import torch
# import matplotlib.pyplot as plt

# from roadcare_v3_core import *


# def auc_trapezoid(y, x):
#     if hasattr(np, "trapezoid"):
#         return np.trapezoid(y, x)
#     return np.trapz(y, x)


# def safe_div(a, b):
#     return float(a / (b + 1e-12))


# def write_csv(path, rows):
#     if not rows:
#         return

#     with open(path, "w", newline="", encoding="utf-8") as f:
#         writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
#         writer.writeheader()
#         writer.writerows(rows)


# def count_params(model):
#     total = sum(p.numel() for p in model.parameters())
#     trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
#     return int(total), int(trainable)


# def load_model(checkpoint_path, device, img_size_override=None, depth_embed_override=None):
#     ckpt = torch.load(Path(checkpoint_path).resolve(), map_location=device)
#     ckpt_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}

#     img_size = img_size_override or int(ckpt_args.get("img_size", 352))
#     depth_embed_dim = depth_embed_override or int(ckpt_args.get("depth_embed_dim", 48))

#     model = RoadCareV3BaselineModel(img_size, depth_embed_dim).to(device)

#     if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
#         state = ckpt["model_state_dict"]
#     else:
#         state = ckpt

#     model.load_state_dict(state, strict=True)
#     model.eval()

#     return model, img_size, depth_embed_dim


# def update_score_hist(pos_hist, neg_hist, labels, scores, score_min, score_max):
#     labels = labels.reshape(-1).astype(np.uint8)
#     scores = np.clip(scores.reshape(-1).astype(np.float32), score_min, score_max)

#     edges = np.linspace(score_min, score_max, len(pos_hist) + 1)

#     pos_scores = scores[labels == 1]
#     neg_scores = scores[labels == 0]

#     if pos_scores.size:
#         h, _ = np.histogram(pos_scores, bins=edges)
#         pos_hist += h.astype(np.int64)

#     if neg_scores.size:
#         h, _ = np.histogram(neg_scores, bins=edges)
#         neg_hist += h.astype(np.int64)


# def compute_roc_auc_from_hist(pos_hist, neg_hist):
#     total_pos = float(pos_hist.sum())
#     total_neg = float(neg_hist.sum())

#     if total_pos < 1 or total_neg < 1:
#         return float("nan")

#     tp = np.cumsum(pos_hist[::-1]).astype(np.float64)
#     fp = np.cumsum(neg_hist[::-1]).astype(np.float64)

#     fn = total_pos - tp
#     tn = total_neg - fp

#     tpr = tp / (tp + fn + 1e-12)
#     fpr = fp / (fp + tn + 1e-12)

#     roc_fpr = np.concatenate([[0.0], fpr, [1.0]])
#     roc_tpr = np.concatenate([[0.0], tpr, [1.0]])

#     return float(auc_trapezoid(roc_tpr, roc_fpr))


# def binary_metrics_from_counts(tp, tn, fp, fn):
#     accuracy = safe_div(tp + tn, tp + tn + fp + fn)
#     precision = safe_div(tp, tp + fp)
#     recall = safe_div(tp, tp + fn)
#     sensitivity = recall
#     f1 = safe_div(2 * tp, 2 * tp + fp + fn)
#     dice = f1
#     iou = safe_div(tp, tp + fp + fn)

#     return {
#         "accuracy": accuracy,
#         "precision": precision,
#         "recall": recall,
#         "sensitivity": sensitivity,
#         "f1_score": f1,
#         "dice_score": dice,
#         "iou_score": iou,
#     }


# @torch.no_grad()
# def predict_combined(seg_model, depth_model, dataset, idx, device):
#     img_t, mask_t, depth_t, valid_t, key = dataset[idx]
#     x = img_t.unsqueeze(0).to(device)

#     seg_logits, _ = seg_model(x)
#     _, depth_pred = depth_model(x)

#     seg_prob = torch.softmax(seg_logits, dim=1)[0, 1].cpu().numpy()
#     seg_pred = torch.argmax(seg_logits, dim=1)[0].cpu().numpy().astype(np.uint8)

#     seg_gt = mask_t.numpy().astype(np.uint8)
#     valid = valid_t.numpy().astype(bool)

#     gt_depth_cm = normalized_to_cm(depth_t).numpy()
#     pred_depth_cm = normalized_to_cm(depth_pred.squeeze(0).cpu()).numpy()

#     img = img_t.permute(1, 2, 0).numpy()
#     img = (img * np.array(STD) + np.array(MEAN)).clip(0, 1)

#     return img, seg_gt, seg_prob, seg_pred, gt_depth_cm, pred_depth_cm, valid, key


# def get_depth_region(seg_gt, gt_depth_cm, pred_depth_cm, valid):
#     """
#     Depth evaluation region:
#     - inside GT pothole
#     - valid GT depth
#     - finite GT and predicted depth
#     - within DEPTH_MIN_CM to DEPTH_MAX_CM
#     """
#     region = (
#         (seg_gt == 1)
#         & valid
#         & np.isfinite(gt_depth_cm)
#         & np.isfinite(pred_depth_cm)
#         & (gt_depth_cm >= DEPTH_MIN_CM)
#         & (gt_depth_cm <= DEPTH_MAX_CM)
#     )

#     return region


# def compute_per_sample_metrics(
#     sample_index,
#     key,
#     seg_gt,
#     seg_pred,
#     seg_prob,
#     gt_depth_cm,
#     pred_depth_cm,
#     valid,
# ):
#     seg_tp = int(np.logical_and(seg_pred == 1, seg_gt == 1).sum())
#     seg_tn = int(np.logical_and(seg_pred == 0, seg_gt == 0).sum())
#     seg_fp = int(np.logical_and(seg_pred == 1, seg_gt == 0).sum())
#     seg_fn = int(np.logical_and(seg_pred == 0, seg_gt == 1).sum())

#     seg_metrics = binary_metrics_from_counts(seg_tp, seg_tn, seg_fp, seg_fn)

#     seg_pos_hist = np.zeros(1000, dtype=np.int64)
#     seg_neg_hist = np.zeros(1000, dtype=np.int64)
#     update_score_hist(seg_pos_hist, seg_neg_hist, seg_gt, seg_prob, 0.0, 1.0)
#     seg_auc = compute_roc_auc_from_hist(seg_pos_hist, seg_neg_hist)

#     region = get_depth_region(seg_gt, gt_depth_cm, pred_depth_cm, valid)

#     row = {
#         "sample_index": sample_index,
#         "sample_key": key,

#         "seg_accuracy": seg_metrics["accuracy"],
#         "seg_precision": seg_metrics["precision"],
#         "seg_recall": seg_metrics["recall"],
#         "seg_sensitivity": seg_metrics["sensitivity"],
#         "seg_f1_score": seg_metrics["f1_score"],
#         "seg_dice_score": seg_metrics["dice_score"],
#         "seg_iou_score": seg_metrics["iou_score"],
#         "seg_roc_auc": seg_auc,

#         "valid_pothole_depth_pixels": int(region.sum()),

#         "seg_TP": seg_tp,
#         "seg_TN": seg_tn,
#         "seg_FP": seg_fp,
#         "seg_FN": seg_fn,
#     }

#     if np.any(region):
#         gt_vals = gt_depth_cm[region]
#         pred_vals = pred_depth_cm[region]
#         abs_err = np.abs(pred_vals - gt_vals)

#         row.update(
#             {
#                 "depth_mae_cm": float(np.mean(abs_err)),
#                 "depth_rmse_cm": float(np.sqrt(np.mean(abs_err ** 2))),
#                 "mean_depth_absolute_error_cm": float(abs(np.mean(pred_vals) - np.mean(gt_vals))),
#                 "depth_accuracy_within_5cm": float(np.mean(abs_err <= 5)),
#                 "depth_accuracy_within_10cm": float(np.mean(abs_err <= 10)),
#                 "depth_accuracy_within_20cm": float(np.mean(abs_err <= 20)),
#             }
#         )
#     else:
#         row.update(
#             {
#                 "depth_mae_cm": float("nan"),
#                 "depth_rmse_cm": float("nan"),
#                 "mean_depth_absolute_error_cm": float("nan"),
#                 "depth_accuracy_within_5cm": float("nan"),
#                 "depth_accuracy_within_10cm": float("nan"),
#                 "depth_accuracy_within_20cm": float("nan"),
#             }
#         )

#     return row


# def compute_depth_comparison_row(
#     sample_index,
#     key,
#     seg_gt,
#     gt_depth_cm,
#     pred_depth_cm,
#     valid,
# ):
#     """
#     Creates a paper-friendly GT-vs-Pred depth comparison row for one sample.
#     This is the main new CSV table requested.
#     """
#     region = get_depth_region(seg_gt, gt_depth_cm, pred_depth_cm, valid)

#     row = {
#         "sample_index": sample_index,
#         "sample_key": key,
#         "valid_gt_pothole_depth_pixels": int(region.sum()),
#     }

#     stat_columns = [
#         "gt_depth_mean_cm",
#         "pred_depth_mean_cm",
#         "mean_difference_pred_minus_gt_cm",
#         "gt_depth_median_cm",
#         "pred_depth_median_cm",
#         "median_difference_pred_minus_gt_cm",
#         "gt_depth_std_cm",
#         "pred_depth_std_cm",
#         "gt_depth_min_cm",
#         "pred_depth_min_cm",
#         "gt_depth_max_cm",
#         "pred_depth_max_cm",
#         "mae_cm",
#         "rmse_cm",
#         "median_absolute_error_cm",
#         "p90_absolute_error_cm",
#         "p95_absolute_error_cm",
#         "max_absolute_error_cm",
#         "mape_percent",
#         "pearson_correlation",
#         "r2_score",
#         "under_prediction_pixel_percent",
#         "over_prediction_pixel_percent",
#         "exact_equal_pixel_percent",
#         "within_5cm_percent",
#         "within_10cm_percent",
#         "within_20cm_percent",
#     ]

#     if not np.any(region):
#         for c in stat_columns:
#             row[c] = float("nan")
#         return row

#     gt_vals = gt_depth_cm[region].astype(np.float64)
#     pred_vals = pred_depth_cm[region].astype(np.float64)

#     signed_err = pred_vals - gt_vals
#     abs_err = np.abs(signed_err)

#     gt_mean = float(np.mean(gt_vals))
#     pred_mean = float(np.mean(pred_vals))

#     gt_median = float(np.median(gt_vals))
#     pred_median = float(np.median(pred_vals))

#     gt_std = float(np.std(gt_vals))
#     pred_std = float(np.std(pred_vals))

#     mae = float(np.mean(abs_err))
#     rmse = float(np.sqrt(np.mean(signed_err ** 2)))

#     if gt_vals.size > 1 and gt_std > 1e-12 and pred_std > 1e-12:
#         pearson = float(np.corrcoef(gt_vals, pred_vals)[0, 1])
#     else:
#         pearson = float("nan")

#     sse = float(np.sum((pred_vals - gt_vals) ** 2))
#     sst = float(np.sum((gt_vals - gt_mean) ** 2))
#     r2 = float(1.0 - (sse / (sst + 1e-12))) if sst > 1e-12 else float("nan")

#     row.update(
#         {
#             "gt_depth_mean_cm": gt_mean,
#             "pred_depth_mean_cm": pred_mean,
#             "mean_difference_pred_minus_gt_cm": float(pred_mean - gt_mean),

#             "gt_depth_median_cm": gt_median,
#             "pred_depth_median_cm": pred_median,
#             "median_difference_pred_minus_gt_cm": float(pred_median - gt_median),

#             "gt_depth_std_cm": gt_std,
#             "pred_depth_std_cm": pred_std,

#             "gt_depth_min_cm": float(np.min(gt_vals)),
#             "pred_depth_min_cm": float(np.min(pred_vals)),
#             "gt_depth_max_cm": float(np.max(gt_vals)),
#             "pred_depth_max_cm": float(np.max(pred_vals)),

#             "mae_cm": mae,
#             "rmse_cm": rmse,
#             "median_absolute_error_cm": float(np.median(abs_err)),
#             "p90_absolute_error_cm": float(np.percentile(abs_err, 90)),
#             "p95_absolute_error_cm": float(np.percentile(abs_err, 95)),
#             "max_absolute_error_cm": float(np.max(abs_err)),

#             "mape_percent": float(np.mean(abs_err / np.maximum(np.abs(gt_vals), 1e-6)) * 100.0),
#             "pearson_correlation": pearson,
#             "r2_score": r2,

#             "under_prediction_pixel_percent": float(np.mean(signed_err < 0) * 100.0),
#             "over_prediction_pixel_percent": float(np.mean(signed_err > 0) * 100.0),
#             "exact_equal_pixel_percent": float(np.mean(signed_err == 0) * 100.0),

#             "within_5cm_percent": float(np.mean(abs_err <= 5.0) * 100.0),
#             "within_10cm_percent": float(np.mean(abs_err <= 10.0) * 100.0),
#             "within_20cm_percent": float(np.mean(abs_err <= 20.0) * 100.0),
#         }
#     )

#     return row


# def update_global_depth_stats(global_stats, seg_gt, gt_depth_cm, pred_depth_cm, valid):
#     region = get_depth_region(seg_gt, gt_depth_cm, pred_depth_cm, valid)

#     if not np.any(region):
#         return

#     gt_vals = gt_depth_cm[region].astype(np.float64)
#     pred_vals = pred_depth_cm[region].astype(np.float64)

#     signed_err = pred_vals - gt_vals
#     abs_err = np.abs(signed_err)

#     global_stats["count"] += int(gt_vals.size)

#     global_stats["sum_gt"] += float(np.sum(gt_vals))
#     global_stats["sum_pred"] += float(np.sum(pred_vals))
#     global_stats["sum_signed_error"] += float(np.sum(signed_err))
#     global_stats["sum_absolute_error"] += float(np.sum(abs_err))
#     global_stats["sum_squared_error"] += float(np.sum(signed_err ** 2))

#     global_stats["within_5cm"] += int(np.sum(abs_err <= 5.0))
#     global_stats["within_10cm"] += int(np.sum(abs_err <= 10.0))
#     global_stats["within_20cm"] += int(np.sum(abs_err <= 20.0))

#     global_stats["under_prediction"] += int(np.sum(signed_err < 0))
#     global_stats["over_prediction"] += int(np.sum(signed_err > 0))
#     global_stats["exact_equal"] += int(np.sum(signed_err == 0))


# def summarize_global_depth_comparison(global_stats):
#     n = global_stats["count"]

#     if n < 1:
#         return {
#             "total_valid_gt_pothole_depth_pixels": 0,
#             "global_gt_depth_mean_cm": float("nan"),
#             "global_pred_depth_mean_cm": float("nan"),
#             "global_mean_difference_pred_minus_gt_cm": float("nan"),
#             "global_mae_cm": float("nan"),
#             "global_rmse_cm": float("nan"),
#             "global_within_5cm_percent": float("nan"),
#             "global_within_10cm_percent": float("nan"),
#             "global_within_20cm_percent": float("nan"),
#             "global_under_prediction_pixel_percent": float("nan"),
#             "global_over_prediction_pixel_percent": float("nan"),
#             "global_exact_equal_pixel_percent": float("nan"),
#         }

#     gt_mean = global_stats["sum_gt"] / n
#     pred_mean = global_stats["sum_pred"] / n

#     return {
#         "total_valid_gt_pothole_depth_pixels": n,
#         "global_gt_depth_mean_cm": float(gt_mean),
#         "global_pred_depth_mean_cm": float(pred_mean),
#         "global_mean_difference_pred_minus_gt_cm": float(pred_mean - gt_mean),
#         "global_mae_cm": float(global_stats["sum_absolute_error"] / n),
#         "global_rmse_cm": float(np.sqrt(global_stats["sum_squared_error"] / n)),

#         "global_within_5cm_percent": float(global_stats["within_5cm"] / n * 100.0),
#         "global_within_10cm_percent": float(global_stats["within_10cm"] / n * 100.0),
#         "global_within_20cm_percent": float(global_stats["within_20cm"] / n * 100.0),

#         "global_under_prediction_pixel_percent": float(global_stats["under_prediction"] / n * 100.0),
#         "global_over_prediction_pixel_percent": float(global_stats["over_prediction"] / n * 100.0),
#         "global_exact_equal_pixel_percent": float(global_stats["exact_equal"] / n * 100.0),
#     }


# def save_sample_visualization(
#     path,
#     img,
#     seg_gt,
#     seg_prob,
#     seg_pred,
#     gt_depth_cm,
#     pred_depth_cm,
#     valid,
#     row,
#     comparison_row,
# ):
#     region = get_depth_region(seg_gt, gt_depth_cm, pred_depth_cm, valid)

#     gt_show = np.where(region, gt_depth_cm, np.nan)
#     pred_show = np.where(region, pred_depth_cm, np.nan)
#     err_show = np.where(region, np.abs(pred_depth_cm - gt_depth_cm), np.nan)

#     mae_txt = "N/A" if not np.isfinite(row["depth_mae_cm"]) else f"{row['depth_mae_cm']:.2f} cm"

#     fig = plt.figure(figsize=(24, 12))

#     gs = fig.add_gridspec(
#         2,
#         4,
#         left=0.035,
#         right=0.985,
#         bottom=0.075,
#         top=0.875,
#         wspace=0.28,
#         hspace=0.52,
#     )

#     axs = np.empty((2, 4), dtype=object)
#     for r in range(2):
#         for c in range(4):
#             axs[r, c] = fig.add_subplot(gs[r, c])

#     title_font = 12

#     axs[0, 0].imshow(img)
#     axs[0, 0].set_title("RGB", fontsize=title_font, pad=12)

#     axs[0, 1].imshow(seg_gt, cmap="gray", vmin=0, vmax=1)
#     axs[0, 1].set_title("GT mask", fontsize=title_font, pad=12)

#     im = axs[0, 2].imshow(seg_prob, cmap="viridis", vmin=0, vmax=1)
#     axs[0, 2].set_title(
#         "Pred pothole probability\nfrom best_seg_model",
#         fontsize=title_font,
#         pad=12,
#     )
#     fig.colorbar(im, ax=axs[0, 2], fraction=0.046, pad=0.04)

#     axs[0, 3].imshow(seg_pred, cmap="gray", vmin=0, vmax=1)
#     axs[0, 3].set_title(
#         "Pred mask\nfrom best_seg_model",
#         fontsize=title_font,
#         pad=12,
#     )

#     im = axs[1, 0].imshow(
#         gt_show,
#         cmap="magma",
#         vmin=DEPTH_MIN_CM,
#         vmax=DEPTH_MAX_CM,
#     )
#     axs[1, 0].set_title(
#         "GT depth inside GT pothole",
#         fontsize=title_font,
#         pad=12,
#     )
#     fig.colorbar(im, ax=axs[1, 0], fraction=0.046, pad=0.04)

#     im = axs[1, 1].imshow(
#         pred_show,
#         cmap="magma",
#         vmin=DEPTH_MIN_CM,
#         vmax=DEPTH_MAX_CM,
#     )
#     axs[1, 1].set_title(
#         "Pred depth inside GT pothole\nfrom best_model",
#         fontsize=title_font,
#         pad=12,
#     )
#     fig.colorbar(im, ax=axs[1, 1], fraction=0.046, pad=0.04)

#     im = axs[1, 2].imshow(
#         err_show,
#         cmap="inferno",
#         vmin=0,
#         vmax=60,
#     )
#     axs[1, 2].set_title(
#         f"Absolute depth error\nMAE = {mae_txt}",
#         fontsize=title_font,
#         pad=12,
#     )
#     fig.colorbar(im, ax=axs[1, 2], fraction=0.046, pad=0.04)

#     bars = ["Seg Acc", "Seg F1", "Seg IoU", "≤5cm", "≤10cm", "≤20cm"]
#     vals = [
#         row["seg_accuracy"],
#         row["seg_f1_score"],
#         row["seg_iou_score"],
#         0 if not np.isfinite(row["depth_accuracy_within_5cm"]) else row["depth_accuracy_within_5cm"],
#         0 if not np.isfinite(row["depth_accuracy_within_10cm"]) else row["depth_accuracy_within_10cm"],
#         0 if not np.isfinite(row["depth_accuracy_within_20cm"]) else row["depth_accuracy_within_20cm"],
#     ]

#     axs[1, 3].bar(bars, vals)
#     axs[1, 3].set_ylim(0, 1)
#     axs[1, 3].set_title("Per-sample scores", fontsize=title_font, pad=12)
#     axs[1, 3].tick_params(axis="x", rotation=30)

#     gt_mean = comparison_row.get("gt_depth_mean_cm", float("nan"))
#     pred_mean = comparison_row.get("pred_depth_mean_cm", float("nan"))
#     bias = comparison_row.get("mean_difference_pred_minus_gt_cm", float("nan"))

#     if np.isfinite(gt_mean) and np.isfinite(pred_mean) and np.isfinite(bias):
#         text = (
#             f"GT mean: {gt_mean:.2f} cm\n"
#             f"Pred mean: {pred_mean:.2f} cm\n"
#             f"Pred-GT bias: {bias:.2f} cm"
#         )
#         axs[1, 3].text(
#             0.02,
#             0.94,
#             text,
#             transform=axs[1, 3].transAxes,
#             va="top",
#             ha="left",
#             fontsize=10,
#             bbox=dict(boxstyle="round", facecolor="white", alpha=0.75),
#         )

#     for ax in axs.ravel():
#         if ax is not axs[1, 3]:
#             ax.axis("off")

#     fig.suptitle(
#         f"Sample {row['sample_key']} | "
#         f"Seg IoU = {row['seg_iou_score']:.3f}, "
#         f"Seg Dice = {row['seg_dice_score']:.3f}, "
#         f"Depth MAE = {mae_txt}",
#         fontsize=15,
#         y=0.965,
#     )

#     fig.savefig(path, dpi=170)
#     plt.close(fig)


# def summarize(rows, seg_auc_global, seg_checkpoint, depth_checkpoint, seg_model):
#     valid_depth_rows = [r for r in rows if np.isfinite(r["depth_mae_cm"])]

#     seg_tp = sum(r["seg_TP"] for r in rows)
#     seg_tn = sum(r["seg_TN"] for r in rows)
#     seg_fp = sum(r["seg_FP"] for r in rows)
#     seg_fn = sum(r["seg_FN"] for r in rows)

#     seg_metrics = binary_metrics_from_counts(seg_tp, seg_tn, seg_fp, seg_fn)

#     total_params, trainable_params = count_params(seg_model)

#     return {
#         "seg_accuracy": seg_metrics["accuracy"],
#         "seg_precision": seg_metrics["precision"],
#         "seg_recall": seg_metrics["recall"],
#         "seg_sensitivity": seg_metrics["sensitivity"],
#         "seg_f1_score": seg_metrics["f1_score"],
#         "seg_dice_score": seg_metrics["dice_score"],
#         "seg_iou_score": seg_metrics["iou_score"],
#         "seg_roc_auc": seg_auc_global,

#         "depth_mae_cm": safe_mean([r["depth_mae_cm"] for r in valid_depth_rows]),
#         "depth_rmse_cm": safe_mean([r["depth_rmse_cm"] for r in valid_depth_rows]),
#         "mean_depth_absolute_error_cm": safe_mean([r["mean_depth_absolute_error_cm"] for r in valid_depth_rows]),
#         "depth_accuracy_within_5cm": safe_mean([r["depth_accuracy_within_5cm"] for r in valid_depth_rows]),
#         "depth_accuracy_within_10cm": safe_mean([r["depth_accuracy_within_10cm"] for r in valid_depth_rows]),
#         "depth_accuracy_within_20cm": safe_mean([r["depth_accuracy_within_20cm"] for r in valid_depth_rows]),

#         "total_test_samples": len(rows),
#         "valid_depth_samples": len(valid_depth_rows),
#         "total_params": total_params,
#         "trainable_params": trainable_params,
#         "seg_checkpoint_used": str(Path(seg_checkpoint).resolve()),
#         "depth_checkpoint_used": str(Path(depth_checkpoint).resolve()),
#     }


# @torch.no_grad()
# def evaluate(args):
#     seed_everything(args.seed)

#     device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

#     print("Device:", device)
#     if device.type == "cuda":
#         print("GPU:", torch.cuda.get_device_name(0))

#     data_dir = resolve_data_dir(args.data_dir)

#     file_map = build_file_map(data_dir)

#     _, _, test_map = split_file_map(
#         file_map,
#         train_split=args.train_split,
#         val_split=args.val_split,
#         seed=args.seed,
#     )

#     print("Test samples:", len(test_map))

#     print("\nLoading segmentation checkpoint:")
#     print(args.seg_checkpoint)

#     seg_model, img_size, depth_embed_dim = load_model(
#         args.seg_checkpoint,
#         device,
#         img_size_override=args.img_size,
#         depth_embed_override=args.depth_embed_dim,
#     )

#     print("\nLoading depth checkpoint:")
#     print(args.depth_checkpoint)

#     depth_model, img_size_2, depth_embed_dim_2 = load_model(
#         args.depth_checkpoint,
#         device,
#         img_size_override=img_size,
#         depth_embed_override=depth_embed_dim,
#     )

#     if img_size != img_size_2:
#         raise ValueError("Segmentation checkpoint and depth checkpoint must use the same image size.")

#     print("\nImage size:", img_size)
#     print("Depth embed dim:", depth_embed_dim)

#     dataset = PotholeRGBDDataset(test_map, img_size, train=False)

#     out_dir = Path(args.out_dir).resolve()
#     out_dir.mkdir(parents=True, exist_ok=True)

#     sample_dir = out_dir / "per_sample_outputs_clean"
#     sample_dir.mkdir(parents=True, exist_ok=True)

#     table_dir = out_dir / "depth_comparison_tables"
#     table_dir.mkdir(parents=True, exist_ok=True)

#     rows = []
#     comparison_rows = []

#     seg_pos_hist = np.zeros(args.curve_bins, dtype=np.int64)
#     seg_neg_hist = np.zeros(args.curve_bins, dtype=np.int64)

#     global_depth_stats = {
#         "count": 0,
#         "sum_gt": 0.0,
#         "sum_pred": 0.0,
#         "sum_signed_error": 0.0,
#         "sum_absolute_error": 0.0,
#         "sum_squared_error": 0.0,
#         "within_5cm": 0,
#         "within_10cm": 0,
#         "within_20cm": 0,
#         "under_prediction": 0,
#         "over_prediction": 0,
#         "exact_equal": 0,
#     }

#     for i in tqdm(range(len(dataset)), desc="Evaluating combined architecture"):
#         img, seg_gt, seg_prob, seg_pred, gt_depth_cm, pred_depth_cm, valid, key = predict_combined(
#             seg_model,
#             depth_model,
#             dataset,
#             i,
#             device,
#         )

#         row = compute_per_sample_metrics(
#             i,
#             key,
#             seg_gt,
#             seg_pred,
#             seg_prob,
#             gt_depth_cm,
#             pred_depth_cm,
#             valid,
#         )

#         comparison_row = compute_depth_comparison_row(
#             i,
#             key,
#             seg_gt,
#             gt_depth_cm,
#             pred_depth_cm,
#             valid,
#         )

#         rows.append(row)
#         comparison_rows.append(comparison_row)

#         update_score_hist(seg_pos_hist, seg_neg_hist, seg_gt, seg_prob, 0.0, 1.0)

#         update_global_depth_stats(
#             global_depth_stats,
#             seg_gt,
#             gt_depth_cm,
#             pred_depth_cm,
#             valid,
#         )

#         if i < args.save_samples:
#             save_sample_visualization(
#                 sample_dir / f"sample_{i:03d}_{key}.png",
#                 img,
#                 seg_gt,
#                 seg_prob,
#                 seg_pred,
#                 gt_depth_cm,
#                 pred_depth_cm,
#                 valid,
#                 row,
#                 comparison_row,
#             )

#     seg_auc_global = compute_roc_auc_from_hist(seg_pos_hist, seg_neg_hist)

#     total = summarize(
#         rows=rows,
#         seg_auc_global=seg_auc_global,
#         seg_checkpoint=args.seg_checkpoint,
#         depth_checkpoint=args.depth_checkpoint,
#         seg_model=seg_model,
#     )

#     global_depth_comparison = summarize_global_depth_comparison(global_depth_stats)

#     write_csv(out_dir / "combined_total_metrics.csv", [total])
#     write_csv(out_dir / "combined_per_sample_metrics.csv", rows)

#     write_csv(table_dir / "depth_gt_vs_pred_comparison.csv", comparison_rows)
#     write_csv(table_dir / "depth_gt_vs_pred_global_summary.csv", [global_depth_comparison])

#     try:
#         import pandas as pd

#         pd.DataFrame([total]).round(4).to_excel(
#             out_dir / "combined_total_metrics.xlsx",
#             index=False,
#         )

#         pd.DataFrame(rows).round(4).to_excel(
#             out_dir / "combined_per_sample_metrics.xlsx",
#             index=False,
#         )

#         pd.DataFrame(comparison_rows).round(4).to_excel(
#             table_dir / "depth_gt_vs_pred_comparison.xlsx",
#             index=False,
#         )

#         pd.DataFrame([global_depth_comparison]).round(4).to_excel(
#             table_dir / "depth_gt_vs_pred_global_summary.xlsx",
#             index=False,
#         )

#     except Exception as e:
#         print("Excel output skipped:", e)

#     print("\nEvaluation completed.")
#     print("Main output folder:", out_dir)
#     print("Clean per-sample images:", sample_dir)
#     print("Depth comparison tables:", table_dir)
#     print("Total metrics CSV:", out_dir / "combined_total_metrics.csv")
#     print("Per-sample metrics CSV:", out_dir / "combined_per_sample_metrics.csv")
#     print("GT-vs-Pred depth comparison CSV:", table_dir / "depth_gt_vs_pred_comparison.csv")
#     print("GT-vs-Pred global summary CSV:", table_dir / "depth_gt_vs_pred_global_summary.csv")


# def parse_args():
#     parser = argparse.ArgumentParser()

#     parser.add_argument("--data-dir", required=True)
#     parser.add_argument("--seg-checkpoint", required=True)
#     parser.add_argument("--depth-checkpoint", required=True)

#     parser.add_argument(
#         "--out-dir",
#         default="Temp/eval_v3_depth_comparison_clean",
#         help="Separate output directory for the clean evaluation.",
#     )

#     parser.add_argument("--img-size", type=int, default=None)
#     parser.add_argument("--depth-embed-dim", type=int, default=None)

#     parser.add_argument("--train-split", type=float, default=0.70)
#     parser.add_argument("--val-split", type=float, default=0.15)
#     parser.add_argument("--seed", type=int, default=42)

#     parser.add_argument("--curve-bins", type=int, default=1000)

#     parser.add_argument(
#         "--save-samples",
#         type=int,
#         default=999999,
#         help="Number of clean per-sample visualization images to save.",
#     )

#     parser.add_argument("--num-workers", type=int, default=0)
#     parser.add_argument("--cpu", action="store_true")

#     return parser.parse_args()


# if __name__ == "__main__":
#     evaluate(parse_args())




"""
RoadCare V3 clean combined evaluation with percentage MAE/RMSE.

Main changes:
1. All MAE and RMSE values are now reported in percentage, not cm.
2. GT depth and predicted depth maps still show depth in cm.
3. The absolute error map is now absolute percentage error.
4. Per-sample image title now shows Depth MAE and RMSE in %.
5. Output is written to a separate clean directory.

Recommended filename:
evaluate_roadcare_v3_depth_percentage_clean.py
"""

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
from tqdm import tqdm

import torch
import matplotlib.pyplot as plt

from roadcare_v3_core import *


EPS = 1e-6


def auc_trapezoid(y, x):
    if hasattr(np, "trapezoid"):
        return np.trapezoid(y, x)
    return np.trapz(y, x)


def safe_div(a, b):
    return float(a / (b + 1e-12))


def write_csv(path, rows):
    if not rows:
        return

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def load_model(checkpoint_path, device, img_size_override=None, depth_embed_override=None):
    ckpt = torch.load(Path(checkpoint_path).resolve(), map_location=device)
    ckpt_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}

    img_size = img_size_override or int(ckpt_args.get("img_size", 352))
    depth_embed_dim = depth_embed_override or int(ckpt_args.get("depth_embed_dim", 48))

    model = RoadCareV3BaselineModel(img_size, depth_embed_dim).to(device)

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    else:
        state = ckpt

    model.load_state_dict(state, strict=True)
    model.eval()

    return model, img_size, depth_embed_dim


def update_score_hist(pos_hist, neg_hist, labels, scores, score_min, score_max):
    labels = labels.reshape(-1).astype(np.uint8)
    scores = np.clip(scores.reshape(-1).astype(np.float32), score_min, score_max)

    edges = np.linspace(score_min, score_max, len(pos_hist) + 1)

    pos_scores = scores[labels == 1]
    neg_scores = scores[labels == 0]

    if pos_scores.size:
        h, _ = np.histogram(pos_scores, bins=edges)
        pos_hist += h.astype(np.int64)

    if neg_scores.size:
        h, _ = np.histogram(neg_scores, bins=edges)
        neg_hist += h.astype(np.int64)


def compute_roc_auc_from_hist(pos_hist, neg_hist):
    total_pos = float(pos_hist.sum())
    total_neg = float(neg_hist.sum())

    if total_pos < 1 or total_neg < 1:
        return float("nan")

    tp = np.cumsum(pos_hist[::-1]).astype(np.float64)
    fp = np.cumsum(neg_hist[::-1]).astype(np.float64)

    fn = total_pos - tp
    tn = total_neg - fp

    tpr = tp / (tp + fn + 1e-12)
    fpr = fp / (fp + tn + 1e-12)

    roc_fpr = np.concatenate([[0.0], fpr, [1.0]])
    roc_tpr = np.concatenate([[0.0], tpr, [1.0]])

    return float(auc_trapezoid(roc_tpr, roc_fpr))


def binary_metrics_from_counts(tp, tn, fp, fn):
    accuracy = safe_div(tp + tn, tp + tn + fp + fn)
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    sensitivity = recall
    f1 = safe_div(2 * tp, 2 * tp + fp + fn)
    dice = f1
    iou = safe_div(tp, tp + fp + fn)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "sensitivity": sensitivity,
        "f1_score": f1,
        "dice_score": dice,
        "iou_score": iou,
    }


@torch.no_grad()
def predict_combined(seg_model, depth_model, dataset, idx, device):
    img_t, mask_t, depth_t, valid_t, key = dataset[idx]
    x = img_t.unsqueeze(0).to(device)

    seg_logits, _ = seg_model(x)
    _, depth_pred = depth_model(x)

    seg_prob = torch.softmax(seg_logits, dim=1)[0, 1].cpu().numpy()
    seg_pred = torch.argmax(seg_logits, dim=1)[0].cpu().numpy().astype(np.uint8)

    seg_gt = mask_t.numpy().astype(np.uint8)
    valid = valid_t.numpy().astype(bool)

    gt_depth_cm = normalized_to_cm(depth_t).numpy()
    pred_depth_cm = normalized_to_cm(depth_pred.squeeze(0).cpu()).numpy()

    img = img_t.permute(1, 2, 0).numpy()
    img = (img * np.array(STD) + np.array(MEAN)).clip(0, 1)

    return img, seg_gt, seg_prob, seg_pred, gt_depth_cm, pred_depth_cm, valid, key


def get_depth_comparison_region(seg_gt, gt_depth_cm, pred_depth_cm, valid):
    """
    Region used for GT-vs-Pred depth comparison:
    - inside GT pothole
    - valid GT depth
    - finite GT and predicted depth
    - GT depth within DEPTH_MIN_CM to DEPTH_MAX_CM
    """
    region = (
        (seg_gt == 1)
        & valid
        & np.isfinite(gt_depth_cm)
        & np.isfinite(pred_depth_cm)
        & (gt_depth_cm >= DEPTH_MIN_CM)
        & (gt_depth_cm <= DEPTH_MAX_CM)
    )

    return region


def get_pred_depth_display_region(seg_pred, pred_depth_cm):
    """
    Region used only for displaying the predicted depth map.
    This shows predicted depth inside the predicted pothole region.
    """
    region = (
        (seg_pred == 1)
        & np.isfinite(pred_depth_cm)
        & (pred_depth_cm >= DEPTH_MIN_CM)
        & (pred_depth_cm <= DEPTH_MAX_CM)
    )

    return region


def compute_percentage_errors(gt_vals_cm, pred_vals_cm):
    signed_error_percent = ((pred_vals_cm - gt_vals_cm) / np.maximum(np.abs(gt_vals_cm), EPS)) * 100.0
    absolute_error_percent = np.abs(signed_error_percent)

    return signed_error_percent, absolute_error_percent


def compute_per_sample_metrics(
    sample_index,
    key,
    seg_gt,
    seg_pred,
    seg_prob,
    gt_depth_cm,
    pred_depth_cm,
    valid,
):
    seg_tp = int(np.logical_and(seg_pred == 1, seg_gt == 1).sum())
    seg_tn = int(np.logical_and(seg_pred == 0, seg_gt == 0).sum())
    seg_fp = int(np.logical_and(seg_pred == 1, seg_gt == 0).sum())
    seg_fn = int(np.logical_and(seg_pred == 0, seg_gt == 1).sum())

    seg_metrics = binary_metrics_from_counts(seg_tp, seg_tn, seg_fp, seg_fn)

    seg_pos_hist = np.zeros(1000, dtype=np.int64)
    seg_neg_hist = np.zeros(1000, dtype=np.int64)
    update_score_hist(seg_pos_hist, seg_neg_hist, seg_gt, seg_prob, 0.0, 1.0)
    seg_auc = compute_roc_auc_from_hist(seg_pos_hist, seg_neg_hist)

    region = get_depth_comparison_region(seg_gt, gt_depth_cm, pred_depth_cm, valid)

    row = {
        "sample_index": sample_index,
        "sample_key": key,

        "seg_accuracy": seg_metrics["accuracy"],
        "seg_precision": seg_metrics["precision"],
        "seg_recall": seg_metrics["recall"],
        "seg_sensitivity": seg_metrics["sensitivity"],
        "seg_f1_score": seg_metrics["f1_score"],
        "seg_dice_score": seg_metrics["dice_score"],
        "seg_iou_score": seg_metrics["iou_score"],
        "seg_roc_auc": seg_auc,

        "valid_pothole_depth_pixels": int(region.sum()),

        "seg_TP": seg_tp,
        "seg_TN": seg_tn,
        "seg_FP": seg_fp,
        "seg_FN": seg_fn,
    }

    if np.any(region):
        gt_vals_cm = gt_depth_cm[region].astype(np.float64)
        pred_vals_cm = pred_depth_cm[region].astype(np.float64)

        abs_err_cm = np.abs(pred_vals_cm - gt_vals_cm)

        signed_err_percent, abs_err_percent = compute_percentage_errors(gt_vals_cm, pred_vals_cm)

        gt_mean_cm = float(np.mean(gt_vals_cm))
        pred_mean_cm = float(np.mean(pred_vals_cm))

        mean_depth_absolute_error_percent = (
            abs(pred_mean_cm - gt_mean_cm) / max(abs(gt_mean_cm), EPS)
        ) * 100.0

        row.update(
            {
                "depth_mae_percent": float(np.mean(abs_err_percent)),
                "depth_rmse_percent": float(np.sqrt(np.mean(signed_err_percent ** 2))),
                "mean_depth_absolute_error_percent": float(mean_depth_absolute_error_percent),

                "depth_accuracy_within_5cm_percent": float(np.mean(abs_err_cm <= 5.0) * 100.0),
                "depth_accuracy_within_10cm_percent": float(np.mean(abs_err_cm <= 10.0) * 100.0),
                "depth_accuracy_within_20cm_percent": float(np.mean(abs_err_cm <= 20.0) * 100.0),
            }
        )
    else:
        row.update(
            {
                "depth_mae_percent": float("nan"),
                "depth_rmse_percent": float("nan"),
                "mean_depth_absolute_error_percent": float("nan"),

                "depth_accuracy_within_5cm_percent": float("nan"),
                "depth_accuracy_within_10cm_percent": float("nan"),
                "depth_accuracy_within_20cm_percent": float("nan"),
            }
        )

    return row


def compute_depth_comparison_row(
    sample_index,
    key,
    seg_gt,
    seg_pred,
    gt_depth_cm,
    pred_depth_cm,
    valid,
):
    comparison_region = get_depth_comparison_region(seg_gt, gt_depth_cm, pred_depth_cm, valid)
    pred_display_region = get_pred_depth_display_region(seg_pred, pred_depth_cm)

    row = {
        "sample_index": sample_index,
        "sample_key": key,
        "valid_gt_pothole_depth_pixels": int(comparison_region.sum()),
        "predicted_pothole_depth_pixels": int(pred_display_region.sum()),
    }

    stat_columns = [
        "gt_depth_mean_cm",
        "pred_depth_mean_cm",
        "mean_difference_pred_minus_gt_cm",
        "mean_difference_pred_minus_gt_percent",

        "gt_depth_median_cm",
        "pred_depth_median_cm",
        "median_difference_pred_minus_gt_cm",
        "median_difference_pred_minus_gt_percent",

        "gt_depth_std_cm",
        "pred_depth_std_cm",

        "gt_depth_min_cm",
        "pred_depth_min_cm",
        "gt_depth_max_cm",
        "pred_depth_max_cm",

        "pred_depth_mean_inside_predicted_pothole_cm",
        "pred_depth_median_inside_predicted_pothole_cm",

        "mae_percent",
        "rmse_percent",
        "median_absolute_percentage_error",
        "p90_absolute_percentage_error",
        "p95_absolute_percentage_error",
        "max_absolute_percentage_error",

        "pearson_correlation",
        "r2_score",

        "under_prediction_pixel_percent",
        "over_prediction_pixel_percent",
        "exact_equal_pixel_percent",

        "within_5cm_percent",
        "within_10cm_percent",
        "within_20cm_percent",
    ]

    if not np.any(comparison_region):
        for c in stat_columns:
            row[c] = float("nan")
        return row

    gt_vals_cm = gt_depth_cm[comparison_region].astype(np.float64)
    pred_vals_cm = pred_depth_cm[comparison_region].astype(np.float64)

    signed_err_cm = pred_vals_cm - gt_vals_cm
    abs_err_cm = np.abs(signed_err_cm)

    signed_err_percent, abs_err_percent = compute_percentage_errors(gt_vals_cm, pred_vals_cm)

    gt_mean_cm = float(np.mean(gt_vals_cm))
    pred_mean_cm = float(np.mean(pred_vals_cm))

    gt_median_cm = float(np.median(gt_vals_cm))
    pred_median_cm = float(np.median(pred_vals_cm))

    gt_std_cm = float(np.std(gt_vals_cm))
    pred_std_cm = float(np.std(pred_vals_cm))

    mean_diff_cm = pred_mean_cm - gt_mean_cm
    median_diff_cm = pred_median_cm - gt_median_cm

    mean_diff_percent = (mean_diff_cm / max(abs(gt_mean_cm), EPS)) * 100.0
    median_diff_percent = (median_diff_cm / max(abs(gt_median_cm), EPS)) * 100.0

    if gt_vals_cm.size > 1 and gt_std_cm > EPS and pred_std_cm > EPS:
        pearson = float(np.corrcoef(gt_vals_cm, pred_vals_cm)[0, 1])
    else:
        pearson = float("nan")

    sse = float(np.sum((pred_vals_cm - gt_vals_cm) ** 2))
    sst = float(np.sum((gt_vals_cm - gt_mean_cm) ** 2))
    r2 = float(1.0 - (sse / (sst + EPS))) if sst > EPS else float("nan")

    if np.any(pred_display_region):
        pred_inside_pred_pothole = pred_depth_cm[pred_display_region].astype(np.float64)
        pred_depth_mean_inside_predicted_pothole_cm = float(np.mean(pred_inside_pred_pothole))
        pred_depth_median_inside_predicted_pothole_cm = float(np.median(pred_inside_pred_pothole))
    else:
        pred_depth_mean_inside_predicted_pothole_cm = float("nan")
        pred_depth_median_inside_predicted_pothole_cm = float("nan")

    row.update(
        {
            "gt_depth_mean_cm": gt_mean_cm,
            "pred_depth_mean_cm": pred_mean_cm,
            "mean_difference_pred_minus_gt_cm": float(mean_diff_cm),
            "mean_difference_pred_minus_gt_percent": float(mean_diff_percent),

            "gt_depth_median_cm": gt_median_cm,
            "pred_depth_median_cm": pred_median_cm,
            "median_difference_pred_minus_gt_cm": float(median_diff_cm),
            "median_difference_pred_minus_gt_percent": float(median_diff_percent),

            "gt_depth_std_cm": gt_std_cm,
            "pred_depth_std_cm": pred_std_cm,

            "gt_depth_min_cm": float(np.min(gt_vals_cm)),
            "pred_depth_min_cm": float(np.min(pred_vals_cm)),
            "gt_depth_max_cm": float(np.max(gt_vals_cm)),
            "pred_depth_max_cm": float(np.max(pred_vals_cm)),

            "pred_depth_mean_inside_predicted_pothole_cm": pred_depth_mean_inside_predicted_pothole_cm,
            "pred_depth_median_inside_predicted_pothole_cm": pred_depth_median_inside_predicted_pothole_cm,

            "mae_percent": float(np.mean(abs_err_percent)),
            "rmse_percent": float(np.sqrt(np.mean(signed_err_percent ** 2))),
            "median_absolute_percentage_error": float(np.median(abs_err_percent)),
            "p90_absolute_percentage_error": float(np.percentile(abs_err_percent, 90)),
            "p95_absolute_percentage_error": float(np.percentile(abs_err_percent, 95)),
            "max_absolute_percentage_error": float(np.max(abs_err_percent)),

            "pearson_correlation": pearson,
            "r2_score": r2,

            "under_prediction_pixel_percent": float(np.mean(signed_err_cm < 0) * 100.0),
            "over_prediction_pixel_percent": float(np.mean(signed_err_cm > 0) * 100.0),
            "exact_equal_pixel_percent": float(np.mean(signed_err_cm == 0) * 100.0),

            "within_5cm_percent": float(np.mean(abs_err_cm <= 5.0) * 100.0),
            "within_10cm_percent": float(np.mean(abs_err_cm <= 10.0) * 100.0),
            "within_20cm_percent": float(np.mean(abs_err_cm <= 20.0) * 100.0),
        }
    )

    return row


def update_global_depth_stats(global_stats, seg_gt, gt_depth_cm, pred_depth_cm, valid):
    region = get_depth_comparison_region(seg_gt, gt_depth_cm, pred_depth_cm, valid)

    if not np.any(region):
        return

    gt_vals_cm = gt_depth_cm[region].astype(np.float64)
    pred_vals_cm = pred_depth_cm[region].astype(np.float64)

    signed_err_cm = pred_vals_cm - gt_vals_cm
    abs_err_cm = np.abs(signed_err_cm)

    signed_err_percent, abs_err_percent = compute_percentage_errors(gt_vals_cm, pred_vals_cm)

    global_stats["count"] += int(gt_vals_cm.size)

    global_stats["sum_gt_cm"] += float(np.sum(gt_vals_cm))
    global_stats["sum_pred_cm"] += float(np.sum(pred_vals_cm))
    global_stats["sum_signed_error_cm"] += float(np.sum(signed_err_cm))

    global_stats["sum_absolute_percentage_error"] += float(np.sum(abs_err_percent))
    global_stats["sum_squared_percentage_error"] += float(np.sum(signed_err_percent ** 2))

    global_stats["within_5cm"] += int(np.sum(abs_err_cm <= 5.0))
    global_stats["within_10cm"] += int(np.sum(abs_err_cm <= 10.0))
    global_stats["within_20cm"] += int(np.sum(abs_err_cm <= 20.0))

    global_stats["under_prediction"] += int(np.sum(signed_err_cm < 0))
    global_stats["over_prediction"] += int(np.sum(signed_err_cm > 0))
    global_stats["exact_equal"] += int(np.sum(signed_err_cm == 0))


def summarize_global_depth_comparison(global_stats):
    n = global_stats["count"]

    if n < 1:
        return {
            "total_valid_gt_pothole_depth_pixels": 0,
            "global_gt_depth_mean_cm": float("nan"),
            "global_pred_depth_mean_cm": float("nan"),
            "global_mean_difference_pred_minus_gt_cm": float("nan"),
            "global_mean_difference_pred_minus_gt_percent": float("nan"),

            "global_mae_percent": float("nan"),
            "global_rmse_percent": float("nan"),

            "global_within_5cm_percent": float("nan"),
            "global_within_10cm_percent": float("nan"),
            "global_within_20cm_percent": float("nan"),

            "global_under_prediction_pixel_percent": float("nan"),
            "global_over_prediction_pixel_percent": float("nan"),
            "global_exact_equal_pixel_percent": float("nan"),
        }

    gt_mean_cm = global_stats["sum_gt_cm"] / n
    pred_mean_cm = global_stats["sum_pred_cm"] / n
    mean_diff_cm = pred_mean_cm - gt_mean_cm

    return {
        "total_valid_gt_pothole_depth_pixels": n,
        "global_gt_depth_mean_cm": float(gt_mean_cm),
        "global_pred_depth_mean_cm": float(pred_mean_cm),
        "global_mean_difference_pred_minus_gt_cm": float(mean_diff_cm),
        "global_mean_difference_pred_minus_gt_percent": float(
            (mean_diff_cm / max(abs(gt_mean_cm), EPS)) * 100.0
        ),

        "global_mae_percent": float(global_stats["sum_absolute_percentage_error"] / n),
        "global_rmse_percent": float(np.sqrt(global_stats["sum_squared_percentage_error"] / n)),

        "global_within_5cm_percent": float(global_stats["within_5cm"] / n * 100.0),
        "global_within_10cm_percent": float(global_stats["within_10cm"] / n * 100.0),
        "global_within_20cm_percent": float(global_stats["within_20cm"] / n * 100.0),

        "global_under_prediction_pixel_percent": float(global_stats["under_prediction"] / n * 100.0),
        "global_over_prediction_pixel_percent": float(global_stats["over_prediction"] / n * 100.0),
        "global_exact_equal_pixel_percent": float(global_stats["exact_equal"] / n * 100.0),
    }


def save_sample_visualization(
    path,
    img,
    seg_gt,
    seg_prob,
    seg_pred,
    gt_depth_cm,
    pred_depth_cm,
    valid,
    row,
    comparison_row,
    error_percent_vmax,
):
    comparison_region = get_depth_comparison_region(seg_gt, gt_depth_cm, pred_depth_cm, valid)
    pred_display_region = get_pred_depth_display_region(seg_pred, pred_depth_cm)

    gt_show = np.where(comparison_region, gt_depth_cm, np.nan)
    pred_show = np.where(pred_display_region, pred_depth_cm, np.nan)

    signed_err_percent_map = np.full_like(gt_depth_cm, np.nan, dtype=np.float32)

    signed_err_percent_map[comparison_region] = (
        (pred_depth_cm[comparison_region] - gt_depth_cm[comparison_region])
        / np.maximum(np.abs(gt_depth_cm[comparison_region]), EPS)
        * 100.0
    )

    abs_percent_error_show = np.abs(signed_err_percent_map)

    mae_txt = "N/A" if not np.isfinite(row["depth_mae_percent"]) else f"{row['depth_mae_percent']:.2f}%"
    rmse_txt = "N/A" if not np.isfinite(row["depth_rmse_percent"]) else f"{row['depth_rmse_percent']:.2f}%"

    fig = plt.figure(figsize=(24, 12))

    gs = fig.add_gridspec(
        2,
        4,
        left=0.035,
        right=0.985,
        bottom=0.075,
        top=0.875,
        wspace=0.30,
        hspace=0.55,
    )

    axs = np.empty((2, 4), dtype=object)
    for r in range(2):
        for c in range(4):
            axs[r, c] = fig.add_subplot(gs[r, c])

    title_font = 12

    axs[0, 0].imshow(img)
    axs[0, 0].set_title("RGB", fontsize=title_font, pad=12)

    axs[0, 1].imshow(seg_gt, cmap="gray", vmin=0, vmax=1)
    axs[0, 1].set_title("GT mask", fontsize=title_font, pad=12)

    im = axs[0, 2].imshow(seg_prob, cmap="viridis", vmin=0, vmax=1)
    axs[0, 2].set_title(
        "Pred pothole probability\nfrom best_seg_model",
        fontsize=title_font,
        pad=12,
    )
    cbar = fig.colorbar(im, ax=axs[0, 2], fraction=0.046, pad=0.04)
    cbar.set_label("Probability")

    axs[0, 3].imshow(seg_pred, cmap="gray", vmin=0, vmax=1)
    axs[0, 3].set_title(
        "Pred mask\nfrom best_seg_model",
        fontsize=title_font,
        pad=12,
    )

    im = axs[1, 0].imshow(
        gt_show,
        cmap="magma",
        vmin=DEPTH_MIN_CM,
        vmax=DEPTH_MAX_CM,
    )
    axs[1, 0].set_title(
        "GT depth inside GT pothole\nDepth unit: cm",
        fontsize=title_font,
        pad=12,
    )
    cbar = fig.colorbar(im, ax=axs[1, 0], fraction=0.046, pad=0.04)
    cbar.set_label("Depth (cm)")

    im = axs[1, 1].imshow(
        pred_show,
        cmap="magma",
        vmin=DEPTH_MIN_CM,
        vmax=DEPTH_MAX_CM,
    )
    axs[1, 1].set_title(
        "Pred depth inside predicted pothole\nDepth unit: cm",
        fontsize=title_font,
        pad=12,
    )
    cbar = fig.colorbar(im, ax=axs[1, 1], fraction=0.046, pad=0.04)
    cbar.set_label("Depth (cm)")

    im = axs[1, 2].imshow(
        abs_percent_error_show,
        cmap="inferno",
        vmin=0,
        vmax=error_percent_vmax,
    )
    axs[1, 2].set_title(
        f"Absolute percentage error\nMAE = {mae_txt}",
        fontsize=title_font,
        pad=12,
    )
    cbar = fig.colorbar(im, ax=axs[1, 2], fraction=0.046, pad=0.04)
    cbar.set_label("Absolute error (%)")

    bars = ["Seg Acc", "Seg F1", "Seg IoU", "≤5cm", "≤10cm", "≤20cm"]
    vals = [
        row["seg_accuracy"],
        row["seg_f1_score"],
        row["seg_iou_score"],
        0 if not np.isfinite(row["depth_accuracy_within_5cm_percent"]) else row["depth_accuracy_within_5cm_percent"] / 100.0,
        0 if not np.isfinite(row["depth_accuracy_within_10cm_percent"]) else row["depth_accuracy_within_10cm_percent"] / 100.0,
        0 if not np.isfinite(row["depth_accuracy_within_20cm_percent"]) else row["depth_accuracy_within_20cm_percent"] / 100.0,
    ]

    axs[1, 3].bar(bars, vals)
    axs[1, 3].set_ylim(0, 1)
    axs[1, 3].set_title("Per-sample scores", fontsize=title_font, pad=12)
    axs[1, 3].tick_params(axis="x", rotation=30)

    gt_mean = comparison_row.get("gt_depth_mean_cm", float("nan"))
    pred_mean = comparison_row.get("pred_depth_mean_cm", float("nan"))
    bias_percent = comparison_row.get("mean_difference_pred_minus_gt_percent", float("nan"))

    if np.isfinite(gt_mean) and np.isfinite(pred_mean) and np.isfinite(bias_percent):
        text = (
            f"GT mean: {gt_mean:.2f} cm\n"
            f"Pred mean: {pred_mean:.2f} cm\n"
            f"Bias: {bias_percent:.2f}%\n"
            f"MAE: {mae_txt}\n"
            f"RMSE: {rmse_txt}"
        )

        axs[1, 3].text(
            0.02,
            0.94,
            text,
            transform=axs[1, 3].transAxes,
            va="top",
            ha="left",
            fontsize=10,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.78),
        )

    for ax in axs.ravel():
        if ax is not axs[1, 3]:
            ax.axis("off")

    fig.suptitle(
        f"Sample {row['sample_key']} | "
        f"Seg IoU = {row['seg_iou_score']:.3f}, "
        f"Seg Dice = {row['seg_dice_score']:.3f}, "
        f"Depth MAE = {mae_txt}, "
        f"Depth RMSE = {rmse_txt}",
        fontsize=15,
        y=0.965,
    )

    fig.savefig(path, dpi=170)
    plt.close(fig)


def summarize(rows, seg_auc_global, seg_checkpoint, depth_checkpoint, seg_model):
    valid_depth_rows = [r for r in rows if np.isfinite(r["depth_mae_percent"])]

    seg_tp = sum(r["seg_TP"] for r in rows)
    seg_tn = sum(r["seg_TN"] for r in rows)
    seg_fp = sum(r["seg_FP"] for r in rows)
    seg_fn = sum(r["seg_FN"] for r in rows)

    seg_metrics = binary_metrics_from_counts(seg_tp, seg_tn, seg_fp, seg_fn)

    total_params, trainable_params = count_params(seg_model)

    return {
        "seg_accuracy": seg_metrics["accuracy"],
        "seg_precision": seg_metrics["precision"],
        "seg_recall": seg_metrics["recall"],
        "seg_sensitivity": seg_metrics["sensitivity"],
        "seg_f1_score": seg_metrics["f1_score"],
        "seg_dice_score": seg_metrics["dice_score"],
        "seg_iou_score": seg_metrics["iou_score"],
        "seg_roc_auc": seg_auc_global,

        "depth_mae_percent": safe_mean([r["depth_mae_percent"] for r in valid_depth_rows]),
        "depth_rmse_percent": safe_mean([r["depth_rmse_percent"] for r in valid_depth_rows]),
        "mean_depth_absolute_error_percent": safe_mean(
            [r["mean_depth_absolute_error_percent"] for r in valid_depth_rows]
        ),

        "depth_accuracy_within_5cm_percent": safe_mean(
            [r["depth_accuracy_within_5cm_percent"] for r in valid_depth_rows]
        ),
        "depth_accuracy_within_10cm_percent": safe_mean(
            [r["depth_accuracy_within_10cm_percent"] for r in valid_depth_rows]
        ),
        "depth_accuracy_within_20cm_percent": safe_mean(
            [r["depth_accuracy_within_20cm_percent"] for r in valid_depth_rows]
        ),

        "total_test_samples": len(rows),
        "valid_depth_samples": len(valid_depth_rows),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "seg_checkpoint_used": str(Path(seg_checkpoint).resolve()),
        "depth_checkpoint_used": str(Path(depth_checkpoint).resolve()),
    }


@torch.no_grad()
def evaluate(args):
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    data_dir = resolve_data_dir(args.data_dir)

    file_map = build_file_map(data_dir)

    _, _, test_map = split_file_map(
        file_map,
        train_split=args.train_split,
        val_split=args.val_split,
        seed=args.seed,
    )

    print("Test samples:", len(test_map))

    print("\nLoading segmentation checkpoint:")
    print(args.seg_checkpoint)

    seg_model, img_size, depth_embed_dim = load_model(
        args.seg_checkpoint,
        device,
        img_size_override=args.img_size,
        depth_embed_override=args.depth_embed_dim,
    )

    print("\nLoading depth checkpoint:")
    print(args.depth_checkpoint)

    depth_model, img_size_2, depth_embed_dim_2 = load_model(
        args.depth_checkpoint,
        device,
        img_size_override=img_size,
        depth_embed_override=depth_embed_dim,
    )

    if img_size != img_size_2:
        raise ValueError("Segmentation checkpoint and depth checkpoint must use the same image size.")

    print("\nImage size:", img_size)
    print("Depth embed dim:", depth_embed_dim)

    dataset = PotholeRGBDDataset(test_map, img_size, train=False)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sample_dir = out_dir / "per_sample_outputs_percentage_clean"
    sample_dir.mkdir(parents=True, exist_ok=True)

    table_dir = out_dir / "depth_comparison_tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    comparison_rows = []

    seg_pos_hist = np.zeros(args.curve_bins, dtype=np.int64)
    seg_neg_hist = np.zeros(args.curve_bins, dtype=np.int64)

    global_depth_stats = {
        "count": 0,
        "sum_gt_cm": 0.0,
        "sum_pred_cm": 0.0,
        "sum_signed_error_cm": 0.0,

        "sum_absolute_percentage_error": 0.0,
        "sum_squared_percentage_error": 0.0,

        "within_5cm": 0,
        "within_10cm": 0,
        "within_20cm": 0,

        "under_prediction": 0,
        "over_prediction": 0,
        "exact_equal": 0,
    }

    for i in tqdm(range(len(dataset)), desc="Evaluating combined architecture"):
        img, seg_gt, seg_prob, seg_pred, gt_depth_cm, pred_depth_cm, valid, key = predict_combined(
            seg_model,
            depth_model,
            dataset,
            i,
            device,
        )

        row = compute_per_sample_metrics(
            i,
            key,
            seg_gt,
            seg_pred,
            seg_prob,
            gt_depth_cm,
            pred_depth_cm,
            valid,
        )

        comparison_row = compute_depth_comparison_row(
            i,
            key,
            seg_gt,
            seg_pred,
            gt_depth_cm,
            pred_depth_cm,
            valid,
        )

        rows.append(row)
        comparison_rows.append(comparison_row)

        update_score_hist(seg_pos_hist, seg_neg_hist, seg_gt, seg_prob, 0.0, 1.0)

        update_global_depth_stats(
            global_depth_stats,
            seg_gt,
            gt_depth_cm,
            pred_depth_cm,
            valid,
        )

        if i < args.save_samples:
            save_sample_visualization(
                sample_dir / f"sample_{i:03d}_{key}.png",
                img,
                seg_gt,
                seg_prob,
                seg_pred,
                gt_depth_cm,
                pred_depth_cm,
                valid,
                row,
                comparison_row,
                args.error_percent_vmax,
            )

    seg_auc_global = compute_roc_auc_from_hist(seg_pos_hist, seg_neg_hist)

    total = summarize(
        rows=rows,
        seg_auc_global=seg_auc_global,
        seg_checkpoint=args.seg_checkpoint,
        depth_checkpoint=args.depth_checkpoint,
        seg_model=seg_model,
    )

    global_depth_comparison = summarize_global_depth_comparison(global_depth_stats)

    write_csv(out_dir / "combined_total_metrics.csv", [total])
    write_csv(out_dir / "combined_per_sample_metrics.csv", rows)

    write_csv(table_dir / "depth_gt_vs_pred_comparison.csv", comparison_rows)
    write_csv(table_dir / "depth_gt_vs_pred_global_summary.csv", [global_depth_comparison])

    try:
        import pandas as pd

        pd.DataFrame([total]).round(4).to_excel(
            out_dir / "combined_total_metrics.xlsx",
            index=False,
        )

        pd.DataFrame(rows).round(4).to_excel(
            out_dir / "combined_per_sample_metrics.xlsx",
            index=False,
        )

        pd.DataFrame(comparison_rows).round(4).to_excel(
            table_dir / "depth_gt_vs_pred_comparison.xlsx",
            index=False,
        )

        pd.DataFrame([global_depth_comparison]).round(4).to_excel(
            table_dir / "depth_gt_vs_pred_global_summary.xlsx",
            index=False,
        )

    except Exception as e:
        print("Excel output skipped:", e)

    print("\nEvaluation completed.")
    print("Main output folder:", out_dir)
    print("Clean per-sample images:", sample_dir)
    print("Depth comparison tables:", table_dir)
    print("Total metrics CSV:", out_dir / "combined_total_metrics.csv")
    print("Per-sample metrics CSV:", out_dir / "combined_per_sample_metrics.csv")
    print("GT-vs-Pred depth comparison CSV:", table_dir / "depth_gt_vs_pred_comparison.csv")
    print("GT-vs-Pred global summary CSV:", table_dir / "depth_gt_vs_pred_global_summary.csv")


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--seg-checkpoint", required=True)
    parser.add_argument("--depth-checkpoint", required=True)

    parser.add_argument(
        "--out-dir",
        default="Temp/eval_v3_depth_percentage_clean",
        help="Separate output directory for the percentage-based clean evaluation.",
    )

    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--depth-embed-dim", type=int, default=None)

    parser.add_argument("--train-split", type=float, default=0.70)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--curve-bins", type=int, default=1000)

    parser.add_argument(
        "--save-samples",
        type=int,
        default=999999,
        help="Number of clean per-sample visualization images to save.",
    )

    parser.add_argument(
        "--error-percent-vmax",
        type=float,
        default=100.0,
        help="Maximum colorbar value for absolute percentage error map.",
    )

    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")

    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())