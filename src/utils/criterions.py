import torch
import torch.nn.functional as F
import logging
import sys


def _extract_segmentation_predictions(predictions: torch.Tensor) -> torch.Tensor:
    if isinstance(predictions, dict):
        return predictions['segmentation']
    return predictions


def _sum_loss_across_predictions(
        criterion: torch.nn.Module,
        predictions: torch.Tensor,
        target: torch.Tensor,
        inversely_weighted: bool = False
):
    predictions = _extract_segmentation_predictions(predictions)
    if isinstance(predictions, list):
        losses = []
        for index, prediction in enumerate(reversed(predictions)):
            loss = criterion(prediction, target)
            if inversely_weighted:
                loss = loss / (index + 1)
            losses.append(loss)
        return torch.sum(torch.stack(losses))
    return criterion(predictions, target)


def _normalize_classification_target(label: torch.Tensor, predicted_class: torch.Tensor) -> torch.Tensor:
    reference = predicted_class[-1] if isinstance(predicted_class, list) else predicted_class

    if reference.ndim > 1 and reference.shape[1] > 1:
        if label.ndim > 1:
            if label.shape[1] == 1:
                return label.view(-1).to(torch.int64)
            return torch.argmax(label, dim=1).to(torch.int64)
        return label.view(-1).to(torch.int64)

    if label.ndim == reference.ndim - 1:
        label = label.unsqueeze(1)
    return label.to(reference.dtype)


class FocalLoss(torch.nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean', weight=None):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.weight = weight

    def forward(self, inputs, targets):
        ce_loss = torch.nn.functional.cross_entropy(inputs, targets, reduction='none', weight=self.weight)
        pt = torch.exp(-ce_loss)
        focal_loss = (self.alpha * (1 - pt) ** self.gamma * ce_loss)

        if self.reduction == 'mean':
            return torch.mean(focal_loss)
        elif self.reduction == 'sum':
            return torch.sum(focal_loss)
        else:
            return focal_loss


def feature_consistency_loss(source_features: torch.Tensor, target_features: torch.Tensor) -> torch.Tensor:
    if source_features is None or target_features is None:
        raise ValueError('Feature consistency loss requires non-empty feature tensors.')

    if source_features.ndim > 2:
        source_features = torch.flatten(F.adaptive_avg_pool2d(source_features, 1), 1)
    if target_features.ndim > 2:
        target_features = torch.flatten(F.adaptive_avg_pool2d(target_features, 1), 1)

    source_features = F.normalize(source_features, dim=1)
    target_features = F.normalize(target_features, dim=1)
    cosine_distance = 1.0 - torch.sum(source_features * target_features, dim=1)

    return cosine_distance.mean()


def apply_criterion_binary_segmentation(
        criterion: torch.nn.Module,
        ground_truth: torch.Tensor,
        segmentation: torch.Tensor,
        inversely_weighted: bool = False
):
    loss = _sum_loss_across_predictions(criterion, segmentation, ground_truth, inversely_weighted)

    if not torch.isnan(loss):
        return loss
    else:
        logging.info("NaN in model loss!!")
        sys.exit(1)


def apply_criterion_multitask_segmentation_classification(
        criterion_seg: torch.nn.Module,
        ground_truth: torch.Tensor,
        segmentation: torch.Tensor,
        criterion_class: torch.nn.Module,
        label: torch.Tensor,
        predicted_class: torch.Tensor,
        inversely_weighted=False
):
    normalized_label = _normalize_classification_target(label, predicted_class)
    segmentation_loss = _sum_loss_across_predictions(criterion_seg, segmentation, ground_truth, inversely_weighted)
    classification_loss = _sum_loss_across_predictions(criterion_class, predicted_class, normalized_label)

    if not torch.isnan(segmentation_loss) and not torch.isnan(classification_loss):
        return segmentation_loss, classification_loss
    else:
        logging.info("NaN in model loss!!")
        sys.exit(1)


def apply_criterion_classification(
        criterion_class: torch.nn.Module,
        label: torch.Tensor,
        predicted_class: torch.Tensor,
        inversely_weighted=False
):
    normalized_label = _normalize_classification_target(label, predicted_class)
    classification_loss = _sum_loss_across_predictions(
        criterion_class,
        predicted_class,
        normalized_label,
        inversely_weighted,
    )

    if not torch.isnan(classification_loss):
        return classification_loss
    else:
        logging.info("NaN in model loss!!")
        sys.exit(1)
