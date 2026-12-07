import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    roc_auc_score,
    roc_curve,
)
from torch.nn import functional as F


def sample_negative_edges(mask, num_neg):
    eligible = (~mask).nonzero(as_tuple=False)
    perm = torch.randperm(eligible.size(0), device=mask.device)
    return eligible[perm[:num_neg]].T


def _classification_metrics(y_true, y_score, threshold):
    y_pred = (y_score >= threshold).astype(int)
    return (
        roc_auc_score(y_true, y_score),
        average_precision_score(y_true, y_score),
        accuracy_score(y_true, y_pred),
        f1_score(y_true, y_pred),
        precision_score(y_true, y_pred),
        matthews_corrcoef(y_true, y_pred),
        brier_score_loss(y_true, y_score),
        threshold,
    )


def compute_metrics(y_true, y_score, method="f1"):
    if method == "f1":
        precision, recall, thresholds = precision_recall_curve(y_true, y_score)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        threshold = thresholds[np.argmax(f1[:-1])]
    elif method == "roc":
        fpr, tpr, thresholds = roc_curve(y_true, y_score)
        threshold = thresholds[np.argmax(tpr - fpr)]
    else:
        threshold = 0.5
    return _classification_metrics(y_true, y_score, threshold)


def compute_metrics1(y_true, y_score):
    return _classification_metrics(y_true, y_score, threshold=0.5)


def compute_contrastive_loss_with_topk(
    embeddings, drug_emb, num_lnc=1322, num_mir=605, top_k=512, temperature=0.5,
):
    normalized = F.normalize(embeddings, dim=-1)
    similarity = normalized @ normalized.T / temperature

    labels = torch.zeros(embeddings.size(0), dtype=torch.long, device=embeddings.device)
    labels[num_lnc:] = 1
    positive = labels[:, None] == labels[None, :]
    positive.fill_diagonal_(False)

    if drug_emb is not None:
        lnc = F.normalize(embeddings[:num_lnc], dim=-1)
        mirna = F.normalize(embeddings[num_lnc:], dim=-1)
        drug = F.normalize(drug_emb, dim=-1)
        mirna_drug = mirna @ drug.T
        lnc_drug = lnc @ drug.T
        cross_similarity = mirna_drug @ lnc_drug.T
        indices = torch.topk(cross_similarity.reshape(-1), top_k).indices
        mirna_ids = indices // cross_similarity.size(1) + num_lnc
        lnc_ids = indices % cross_similarity.size(1)
        positive[mirna_ids, lnc_ids] = True
        positive[lnc_ids, mirna_ids] = True

    log_denom = torch.logsumexp(similarity, dim=1)
    masked_similarity = similarity + (~positive).float() * -1e9
    log_numer = torch.logsumexp(masked_similarity, dim=1)
    valid = positive.any(dim=1)
    return -(log_numer[valid] - log_denom[valid]).mean()


def kl_attention_gaussian(attn, gaussian, eps=1e-10):
    attn = attn.clamp(min=eps)
    gaussian = gaussian.clamp(min=eps)
    attn = attn / attn.sum(dim=-1, keepdim=True)
    gaussian = gaussian / gaussian.sum(dim=-1, keepdim=True)
    return F.kl_div(torch.log(attn), gaussian, reduction="batchmean")


def gaussian_interaction_profile_kernel(Y: torch.Tensor, axis: int = 0):
    profiles = (Y.T if axis == 1 else Y).float()
    norm_sq = torch.sum(profiles ** 2, dim=1)
    gamma = 1.0 / torch.mean(norm_sq)
    dist_sq = (
        norm_sq.unsqueeze(1)
        + norm_sq.unsqueeze(0)
        - 2 * torch.matmul(profiles, profiles.T)
    )
    return torch.exp(-gamma * dist_sq)
