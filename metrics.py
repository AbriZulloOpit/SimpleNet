"""Anomaly metrics."""
import cv2
import numpy as np
from sklearn import metrics


def compute_imagewise_retrieval_metrics(
    anomaly_prediction_weights, anomaly_ground_truth_labels
):
    """
    Computes retrieval statistics (AUROC, FPR, TPR).

    Args:
        anomaly_prediction_weights: [np.array or list] [N] Assignment weights
                                    per image. Higher indicates higher
                                    probability of being an anomaly.
        anomaly_ground_truth_labels: [np.array or list] [N] Binary labels - 1
                                    if image is an anomaly, 0 if not.
    """
    fpr, tpr, thresholds = metrics.roc_curve(
        anomaly_ground_truth_labels, anomaly_prediction_weights
    )
    auroc = metrics.roc_auc_score(
        anomaly_ground_truth_labels, anomaly_prediction_weights
    )
    
    precision, recall, _ = metrics.precision_recall_curve(
        anomaly_ground_truth_labels, anomaly_prediction_weights
    )
    auc_pr = metrics.auc(recall, precision)
    
    return {"auroc": auroc, "fpr": fpr, "tpr": tpr, "threshold": thresholds}


def compute_pixelwise_retrieval_metrics(anomaly_segmentations, ground_truth_masks):
    """
    Computes pixel-wise statistics (AUROC, FPR, TPR) for anomaly segmentations
    and ground truth segmentation masks.

    Args:
        anomaly_segmentations: [list of np.arrays or np.array] [NxHxW] Contains
                                generated segmentation masks.
        ground_truth_masks: [list of np.arrays or np.array] [NxHxW] Contains
                            predefined ground truth segmentation masks
    """
    if isinstance(anomaly_segmentations, list):
        anomaly_segmentations = np.stack(anomaly_segmentations)
    if isinstance(ground_truth_masks, list):
        ground_truth_masks = np.stack(ground_truth_masks)

    flat_anomaly_segmentations = anomaly_segmentations.ravel()
    flat_ground_truth_masks = ground_truth_masks.ravel()

    fpr, tpr, thresholds = metrics.roc_curve(
        flat_ground_truth_masks.astype(int), flat_anomaly_segmentations
    )
    auroc = metrics.roc_auc_score(
        flat_ground_truth_masks.astype(int), flat_anomaly_segmentations
    )

    precision, recall, thresholds = metrics.precision_recall_curve(
        flat_ground_truth_masks.astype(int), flat_anomaly_segmentations
    )
    F1_scores = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0,
    )

    threshold_index = min(np.argmax(F1_scores), len(thresholds) - 1)
    optimal_threshold = thresholds[threshold_index]
    predictions = (flat_anomaly_segmentations >= optimal_threshold).astype(int)
    fpr_optim = np.mean(predictions > flat_ground_truth_masks)
    fnr_optim = np.mean(predictions < flat_ground_truth_masks)

    return {
        "auroc": auroc,
        "fpr": fpr,
        "tpr": tpr,
        "optimal_threshold": optimal_threshold,
        "optimal_fpr": fpr_optim,
        "optimal_fnr": fnr_optim,
    }


def compute_anomaly_pixelwise_retrieval_metrics(
    anomaly_segmentations, ground_truth_masks, anomaly_labels
):
    """Compute pixel AUROC using anomalous pixels and normal pixels from anomalous images."""
    segmentations = np.asarray(anomaly_segmentations)
    masks = np.asarray(ground_truth_masks)
    labels = np.asarray(anomaly_labels).reshape(-1)

    if segmentations.ndim == 4:
        segmentations = segmentations.squeeze(1)
    if masks.ndim == 4:
        masks = masks.squeeze(1)

    if segmentations.shape != masks.shape:
        raise ValueError(
            f"Anomaly maps and masks must have the same shape: "
            f"{segmentations.shape} != {masks.shape}"
        )
    if len(labels) != len(segmentations):
        raise ValueError(
            f"Anomaly labels and images must have the same length: "
            f"{len(labels)} != {len(segmentations)}"
        )

    anomaly_indices = np.flatnonzero(labels == 1)
    if len(anomaly_indices) == 0:
        return -1.0

    positive_scores = segmentations[anomaly_indices][masks[anomaly_indices] > 0]
    negative_scores = segmentations[anomaly_indices][masks[anomaly_indices] == 0]

    if len(positive_scores) == 0 or len(negative_scores) == 0:
        return -1.0

    pixel_scores = np.concatenate([positive_scores, negative_scores])
    pixel_labels = np.concatenate([
        np.ones(len(positive_scores), dtype=int),
        np.zeros(len(negative_scores), dtype=int),
    ])
    return float(metrics.roc_auc_score(pixel_labels, pixel_scores))


from skimage import measure
import pandas as pd


def compute_pro(masks, amaps, num_th=200):

    rows = []
    binary_amaps = np.zeros_like(amaps, dtype=bool)

    min_th = amaps.min()
    max_th = amaps.max()
    if np.isclose(min_th, max_th):
        return 0.0
    if num_th <= 0:
        raise ValueError("num_th must be greater than zero")
    delta = (max_th - min_th) / num_th

    k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    for th in np.arange(min_th, max_th, delta):
        binary_amaps[amaps <= th] = 0
        binary_amaps[amaps > th] = 1

        pros = []
        for binary_amap, mask in zip(binary_amaps, masks):
            binary_amap = cv2.dilate(binary_amap.astype(np.uint8), k)
            for region in measure.regionprops(measure.label(mask)):
                axes0_ids = region.coords[:, 0]
                axes1_ids = region.coords[:, 1]
                tp_pixels = binary_amap[axes0_ids, axes1_ids].sum()
                pros.append(tp_pixels / region.area)

        if not pros:
            continue

        inverse_masks = 1 - masks
        background_pixels = inverse_masks.sum()
        if background_pixels == 0:
            continue
        fp_pixels = np.logical_and(inverse_masks, binary_amaps).sum()
        fpr = fp_pixels / background_pixels

        rows.append({"pro": np.mean(pros), "fpr": fpr, "threshold": th})

    # Normalize FPR from 0 ~ 1 to 0 ~ 0.3
    df = pd.DataFrame(rows, columns=["pro", "fpr", "threshold"])
    df = df[df["fpr"] < 0.3]
    if df.empty or np.isclose(df["fpr"].max(), 0):
        return 0.0
    df["fpr"] = df["fpr"] / df["fpr"].max()

    pro_auc = metrics.auc(df["fpr"], df["pro"])
    return pro_auc