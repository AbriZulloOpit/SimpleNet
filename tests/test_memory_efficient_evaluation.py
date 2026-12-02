from pathlib import Path
import sys
import types
import unittest

import numpy as np
from sklearn import metrics as sk_metrics
import torch


SIMPLE_NET_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMPLE_NET_ROOT))

import metrics
import simplenet


def synthetic_evaluation_data(seed=0, images=12, size=32):
    rng = np.random.default_rng(seed)
    # Coarse quantisation produces many tied scores, like real smoothed maps.
    segmentations = np.round(rng.random((images, size, size)), 2).astype(np.float32)
    masks = np.zeros((images, 1, size, size), dtype=np.uint8)
    labels = [0] * images
    for index in (2, 5, 9):
        masks[index, 0, 4:9, 6:12] = 1
        segmentations[index, 4:9, 6:12] += 0.5
        labels[index] = 1
    scores = [float(image.max()) for image in segmentations]
    return scores, segmentations, labels, masks


class MemoryEfficientEvaluationTests(unittest.TestCase):
    def test_pixelwise_auroc_matches_sklearn_with_ties(self):
        _, segmentations, _, masks = synthetic_evaluation_data()

        expected = sk_metrics.roc_auc_score(
            masks.reshape(-1).astype(int), segmentations.reshape(-1)
        )

        self.assertAlmostEqual(
            metrics.compute_pixelwise_auroc(segmentations, masks), expected, places=12
        )

    def test_pixelwise_auroc_requires_both_classes(self):
        segmentations = np.random.default_rng(0).random((2, 8, 8)).astype(np.float32)

        with self.assertRaises(ValueError):
            metrics.compute_pixelwise_auroc(segmentations, np.zeros((2, 1, 8, 8)))

    def test_evaluate_matches_reference_metrics(self):
        scores, segmentations, labels, masks = synthetic_evaluation_data()

        actual = simplenet.SimpleNet._evaluate(
            None, None, scores, segmentations, labels, masks
        )

        reference_scores = np.array(scores)
        reference_scores = (reference_scores - reference_scores.min()) / np.maximum(
            reference_scores.max() - reference_scores.min(), 1e-12
        )
        minimum = segmentations.reshape(len(segmentations), -1).min(axis=-1)
        maximum = segmentations.reshape(len(segmentations), -1).max(axis=-1)
        reference_maps = (segmentations - minimum[:, None, None]) / np.maximum(
            maximum - minimum, 1e-2
        )[:, None, None]
        reference_masks = [mask.astype(float).tolist() for mask in masks]
        expected = (
            metrics.compute_imagewise_retrieval_metrics(
                np.array(scores), labels
            )["auroc"],
            metrics.compute_pixelwise_retrieval_metrics(
                reference_maps, reference_masks
            )["auroc"],
            metrics.compute_anomaly_pixelwise_retrieval_metrics(
                reference_maps, reference_masks, labels
            ),
            metrics.compute_pro(
                np.squeeze(np.array(reference_masks)), reference_maps
            ),
        )

        # Image-wise normalisation in _evaluate is the same min/max logic.
        self.assertAlmostEqual(actual[0], expected[0], places=12)
        for actual_value, expected_value in zip(actual[1:], expected[1:]):
            self.assertAlmostEqual(actual_value, expected_value, places=6)

    def test_predict_dataloader_stores_compact_arrays(self):
        images, size = 5, 16
        rng = np.random.default_rng(1)
        samples = [
            {
                "image": torch.zeros(3, size, size),
                "mask": torch.from_numpy(
                    (rng.random((1, size, size)) > 0.9).astype(np.float32)
                ),
                "is_anomaly": index % 2,
            }
            for index in range(images)
        ]
        dataloader = torch.utils.data.DataLoader(samples, batch_size=2)

        def predict(batch):
            return (
                [float(index) for index in range(len(batch))],
                [np.full((size, size), 0.5, dtype=np.float32) for _ in batch],
            )

        stub = types.SimpleNamespace(
            forward_modules=types.SimpleNamespace(eval=lambda: None),
            _predict=predict,
        )

        scores, segmentations, labels, masks_gt = (
            simplenet.SimpleNet._predict_dataloader(stub, dataloader, "")
        )

        self.assertEqual(len(scores), images)
        self.assertEqual(segmentations.shape, (images, size, size))
        self.assertEqual(segmentations.dtype, np.float32)
        self.assertEqual(labels, [0, 1, 0, 1, 0])
        self.assertEqual(masks_gt.shape, (images, 1, size, size))
        self.assertEqual(masks_gt.dtype, np.uint8)
        self.assertEqual(
            int(masks_gt.sum()),
            int(sum(sample["mask"].sum().item() for sample in samples)),
        )


if __name__ == "__main__":
    unittest.main()
