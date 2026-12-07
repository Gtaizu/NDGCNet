import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold
from torch import nn, optim

from CNN_self import RNA_Drug_Predictor_Matrix
from Method import (
    compute_contrastive_loss_with_topk,
    compute_metrics,
    compute_metrics1,
    gaussian_interaction_profile_kernel,
    kl_attention_gaussian,
    sample_negative_edges,
)


def _positive_pair_folds(edges, kfold):
    pairs = edges.T.cpu().numpy()
    _, first_indices, pair_ids = np.unique(
        pairs, axis=0, return_index=True, return_inverse=True
    )
    pair_ids = pair_ids.reshape(-1)
    groups = first_indices.argsort()
    for _, validation_indices in kfold.split(groups):
        held_out = np.isin(pair_ids, groups[validation_indices])
        yield np.flatnonzero(~held_out), np.flatnonzero(held_out)


def _labeled_edges(positive_edges, negative_edges):
    edges = torch.cat((positive_edges, negative_edges), dim=1)
    labels = torch.cat((
        torch.ones(positive_edges.size(1), device=edges.device),
        torch.zeros(negative_edges.size(1), device=edges.device),
    ))
    return edges, labels


def _fit_model(
    model, features, positive_edges, negative_edges, num_epochs, batch_size, lr,
    checkpoint_path=None,
):
    rna_expression, _, drug_features = features
    adjacency = torch.zeros(
        (rna_expression.size(0), drug_features.size(0)), device=positive_edges.device
    )
    adjacency[positive_edges[0], positive_edges[1]] = 1.0
    rna_kernel = gaussian_interaction_profile_kernel(adjacency, axis=0)
    drug_kernel = gaussian_interaction_profile_kernel(adjacency, axis=1)

    edges, labels = _labeled_edges(positive_edges, negative_edges)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.BCELoss()

    for epoch in range(num_epochs):
        model.train()
        order = torch.randperm(edges.size(1))
        batches = order.split(batch_size)
        totals = np.zeros(4)

        for batch in batches:
            logits, rna_seq, rna_expr, drug, rna_attention, drug_attention = model(
                *features, edge_index=edges[:, batch]
            )
            prediction_loss = criterion(torch.sigmoid(logits), labels[batch])
            contrastive_loss = 0.1 * (
                compute_contrastive_loss_with_topk(rna_seq, drug)
                + compute_contrastive_loss_with_topk(rna_expr, drug)
            )
            graph_loss = (
                kl_attention_gaussian(rna_attention[0], rna_kernel)
                + kl_attention_gaussian(rna_attention[1], rna_kernel)
                + kl_attention_gaussian(drug_attention, drug_kernel)
            )
            loss = prediction_loss + contrastive_loss + graph_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            totals += (
                loss.item(), prediction_loss.item(), contrastive_loss.item(), graph_loss.item()
            )

        if (epoch + 1) % 20 == 0:
            loss_avg, prediction_avg, contrastive_avg, graph_avg = totals / len(batches)
            print(
                f"Epoch {epoch + 1}/{num_epochs} | Total {loss_avg:.4f} | "
                f"Prediction {prediction_avg:.4f} | Contrastive {contrastive_avg:.4f} | "
                f"Graph {graph_avg:.4f}"
            )

        if checkpoint_path is not None:
            torch.save(model.state_dict(), checkpoint_path)


def _report_metrics(label, metrics):
    names = ("AUC", "AUPR", "ACC", "F1", "Precision", "MCC", "Brier", "Threshold")
    values = ", ".join(f"{name}={value:.4f}" for name, value in zip(names, metrics))
    print(f"{label} | {values}")


def _evaluate(model, features, edges, labels, title, prediction_path=None):
    model.eval()
    with torch.no_grad():
        logits, *_ = model(*features, edge_index=edges)
        scores = torch.sigmoid(logits).cpu().numpy()
    actual = labels.cpu().numpy()
    metrics = compute_metrics(actual, scores)
    _report_metrics(f"{title} (best F1)", metrics)
    _report_metrics(f"{title} (fixed threshold)", compute_metrics1(actual, scores))

    if prediction_path is not None:
        rna_ids, drug_ids = edges.cpu().numpy()
        predictions = pd.DataFrame({
            "ncRNA_id": rna_ids,
            "drug_id": drug_ids,
            "score": scores,
            "label": actual,
        })
        predictions.to_csv(prediction_path, index=False)

    return metrics[:-1]


def train_evaluate(
    data_path,
    num_epochs=100,
    batch_size=512,
    lr=1e-3,
    neg_ratio=1,
    n_splits=5,
    cnn_channels=64,
    kernel_sizes=(3, 5, 7),
    hidden_dim=128,
    conv_layers=1,
    channels=32,
    device=None,
    use_attention=True,
    use_kfold=True,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = torch.load(data_path, map_location="cpu", weights_only=False)
    rna = data["ncRNA"]
    independent_edges = data["lncRNA", "LncDrug", "drug"]
    test_edges = independent_edges.edge_label_index.to(device)
    test_labels = independent_edges.edge_label.to(device).float()
    positive_edges = data["ncRNA", "ncDrug", "drug"].edge_index.to(device)
    features = tuple(
        value.detach().to(device) for value in (rna.x, rna.x1, data["drug"].x)
    )

    model_options = dict(
        hidden_dim=hidden_dim,
        cnn_channels=cnn_channels,
        kernel_sizes=kernel_sizes,
        conv_layers=conv_layers,
        channels=channels,
        use_attention=use_attention,
    )
    known_positive_mask = torch.zeros(
        (features[0].size(0), features[2].size(0)), dtype=torch.bool, device=device
    )
    known_positive_mask[positive_edges[0], positive_edges[1]] = True
    negative_edges = sample_negative_edges(known_positive_mask, positive_edges.size(1) * neg_ratio)
    print(f"Training on {device} | Data {data_path} | Negative samples {negative_edges.size(1)}")

    if not use_kfold:
        model = RNA_Drug_Predictor_Matrix(**model_options).to(device)
        _fit_model(
            model, features, positive_edges, negative_edges, num_epochs, batch_size, lr,
            checkpoint_path="NDGCNet_drug.pth",
        )
        lnc = data["lncRNA"]
        test_features = (lnc.x.detach().to(device), lnc.x1.detach().to(device), features[2])
        metrics = _evaluate(
            model, test_features, test_edges, test_labels, "Independent test", "lncRNA-miRNA5.csv"
        )
        return metrics[:2]

    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    positive_folds = _positive_pair_folds(positive_edges, kfold)
    negative_folds = kfold.split(np.arange(negative_edges.size(1)))
    fold_results = []
    best_val_auc = -1
    best_model_state = None

    for fold, (positive_split, negative_split) in enumerate(zip(positive_folds, negative_folds), 1):
        train_pos, val_pos = positive_split
        train_neg, val_neg = negative_split
        print(
            f"Fold {fold}/{n_splits} | Train {len(train_pos)} positive, {len(train_neg)} negative | "
            f"Validation {len(val_pos)} positive, {len(val_neg)} negative"
        )

        model = RNA_Drug_Predictor_Matrix(**model_options).to(device)
        _fit_model(
            model, features, positive_edges[:, train_pos], negative_edges[:, train_neg],
            num_epochs, batch_size, lr,
        )
        val_edges, val_labels = _labeled_edges(positive_edges[:, val_pos], negative_edges[:, val_neg])
        metrics = _evaluate(model, features, val_edges, val_labels, f"Fold {fold} validation")
        fold_results.append(metrics)

        if metrics[0] > best_val_auc:
            best_val_auc = metrics[0]
            best_model_state = model.state_dict()

        _evaluate(
            model, features, test_edges, test_labels,
            f"Fold {fold} independent test", f"test_predictions_{fold}.csv",
        )

    mean_results = np.mean(fold_results, axis=0)
    _report_metrics(f"{n_splits}-fold average", mean_results)

    best_model = RNA_Drug_Predictor_Matrix(**model_options).to(device)
    best_model.load_state_dict(best_model_state)
    test_results = _evaluate(
        best_model, features, test_edges, test_labels, "Independent test", "test_predictions.csv"
    )
    return mean_results, test_results
