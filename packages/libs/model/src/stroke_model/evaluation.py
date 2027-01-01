"""Metrics for participant/scan-level stroke model evaluation."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch


def regression_metrics(
    targets: np.ndarray, predictions: np.ndarray
) -> dict[str, float | int | None]:
    targets = np.asarray(targets, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    error = predictions - targets
    variance = float(np.var(targets))
    r2 = (
        None
        if variance <= 1e-12
        else 1.0 - float(np.sum(error**2)) / float(np.sum((targets - targets.mean()) ** 2))
    )
    return {
        "count": int(len(targets)),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "r2": r2,
        "target_mean": float(targets.mean()),
        "target_std": float(targets.std()),
    }


def binary_auroc(targets: np.ndarray, scores: np.ndarray) -> float | None:
    targets = np.asarray(targets, dtype=int)
    scores = np.asarray(scores, dtype=np.float64)
    positives = scores[targets == 1]
    negatives = scores[targets == 0]
    if len(positives) == 0 or len(negatives) == 0:
        return None
    comparisons = (positives[:, None] > negatives[None, :]).sum() + 0.5 * (
        positives[:, None] == negatives[None, :]
    ).sum()
    return float(comparisons / (len(positives) * len(negatives)))


def classification_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    label_names: list[str],
) -> dict[str, Any]:
    targets = np.asarray(targets, dtype=int)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = probabilities.argmax(axis=1)
    classes = list(range(len(label_names)))
    correct = predictions == targets
    recalls = []
    f1s = []
    confusion = np.zeros((len(classes), len(classes)), dtype=int)
    for target, prediction in zip(targets, predictions, strict=True):
        confusion[target, prediction] += 1
    for cls in classes:
        tp = int(confusion[cls, cls])
        fn = int(confusion[cls, :].sum() - tp)
        fp = int(confusion[:, cls].sum() - tp)
        recall = tp / (tp + fn) if tp + fn else 0.0
        precision = tp / (tp + fp) if tp + fp else 0.0
        recalls.append(recall)
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    metrics: dict[str, Any] = {
        "count": int(len(targets)),
        "accuracy": float(correct.mean()),
        "balanced_accuracy": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "confusion_matrix": confusion.tolist(),
        "label_names": label_names,
    }
    if len(classes) == 2:
        metrics["auroc"] = binary_auroc(targets, probabilities[:, 1])
    return metrics


def aggregate_regression(
    records: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    grouped: dict[int, dict[str, Any]] = defaultdict(
        lambda: {"predictions": [], "target": None, "participant_id": ""}
    )
    for record in records:
        key = int(record["scan_index"])
        grouped[key]["predictions"].append(float(record["prediction"]))
        grouped[key]["target"] = float(record["target"])
        grouped[key]["participant_id"] = str(record["participant_id"])
    rows = []
    targets = []
    predictions = []
    for scan_index, item in sorted(grouped.items()):
        target = float(item["target"])
        prediction = float(np.mean(item["predictions"]))
        targets.append(target)
        predictions.append(prediction)
        rows.append(
            {
                "scan_index": scan_index,
                "participant_id": item["participant_id"],
                "target": target,
                "prediction": prediction,
                "window_count": len(item["predictions"]),
            }
        )
    return np.asarray(targets), np.asarray(predictions), rows


def aggregate_classification(
    records: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    grouped: dict[int, dict[str, Any]] = defaultdict(
        lambda: {"probabilities": [], "target": None, "participant_id": ""}
    )
    for record in records:
        key = int(record["scan_index"])
        grouped[key]["probabilities"].append(np.asarray(record["probabilities"], dtype=np.float64))
        grouped[key]["target"] = int(record["target"])
        grouped[key]["participant_id"] = str(record["participant_id"])
    rows = []
    targets = []
    probabilities = []
    for scan_index, item in sorted(grouped.items()):
        target = int(item["target"])
        probability = np.mean(np.stack(item["probabilities"]), axis=0)
        targets.append(target)
        probabilities.append(probability)
        rows.append(
            {
                "scan_index": scan_index,
                "participant_id": item["participant_id"],
                "target": target,
                "prediction": int(probability.argmax()),
                "probability": probability.tolist(),
                "window_count": len(item["probabilities"]),
            }
        )
    return np.asarray(targets), np.stack(probabilities), rows


def masked_patch_r2(
    model,
    x: torch.Tensor,
    *,
    modality: str,
    valid_channels=None,
    channel_positions=None,
    mask_ratio: float | None = None,
) -> float | None:
    """Coefficient of determination for masked-patch reconstruction, in raw signal units.

    BrainLM reports held-out R2 as the canonical pretraining-quality metric. Predictions are
    made in per-patch normalized space, so they are unnormalized with the target patch
    statistics before comparison. Returns None when no valid masked patch exists.
    """
    model.eval()
    with torch.no_grad():
        output = model(
            x,
            modality=modality,
            valid_channels=valid_channels,
            channel_positions=channel_positions,
            mask_ratio=mask_ratio,
        )
    prediction = output["prediction"].float()
    target = output["target"].float()
    mask = output["mask"]
    if mask is None:
        return None
    mean = target.mean(dim=-1, keepdim=True)
    std = torch.sqrt(target.var(dim=-1, unbiased=False, keepdim=True) + 1e-6)
    raw_prediction = prediction * std + mean
    selected = mask.bool()
    if valid_channels is not None:
        selected &= model.channel_validity_token_mask(
            valid_channels, output["grid"], modality=modality
        )
    nonzero = target.abs().amax(dim=-1) > 0
    selected &= nonzero
    if not selected.any():
        return None
    error = (raw_prediction - target).pow(2)
    deviation = target - target.mean()
    sse = error[selected].sum()
    sst = deviation.pow(2)[selected].sum()
    if float(sst) <= 1e-12:
        return None
    return float(1.0 - sse / sst)
