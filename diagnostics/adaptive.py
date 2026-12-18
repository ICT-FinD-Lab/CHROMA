"""Single-release evaluations on disjoint validation and test node pairs."""
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
import torch.nn.functional as F

from GraphAttacker import GraphAttacker
from model import center_by_group
from .selection import sample_balanced_validation_pairs


SEED = 260821


def correlation(x, pairs):
    """Use signed row correlations, including negative scores."""
    h = F.normalize(x - x.mean(dim=1, keepdim=True), dim=1)
    return torch.cat([(h[i] * h[j]).sum(dim=1).cpu()
                      for i, j in pairs.to(x.device).split(65_536, dim=1)])


def oriented_auc(valid_labels, valid_scores, test_labels, test_scores):
    """Choose the sign from validation pairs and keep it fixed on test pairs."""
    val_auc = float(roc_auc_score(valid_labels, valid_scores))
    sign = 1 if val_auc >= 0.5 else -1
    return dict(validation_auc=val_auc, orientation=sign,
                test_auc=float(roc_auc_score(test_labels, sign * test_scores)))


def pair_mlp(x, valid_nodes, valid_pairs, valid_labels, test_pairs):
    stats = x[valid_nodes.to(x.device)]
    z = (x - stats.mean(0)) / stats.std(0, unbiased=False).clamp_min(1e-6)

    def features(pairs):
        i, j = pairs.to(x.device)
        return torch.cat(((z[i] - z[j]).abs(), z[i] * z[j]), dim=1)

    torch.manual_seed(SEED)
    order = torch.Generator().manual_seed(SEED)
    model = nn.Sequential(nn.Linear(2 * x.size(1), 64), nn.ReLU(),
                          nn.Dropout(0.1), nn.Linear(64, 1)).to(x.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    labels = valid_labels.float().to(x.device)
    for _ in range(12):
        for batch in torch.randperm(valid_pairs.size(1), generator=order).split(2048):
            logits = model(features(valid_pairs[:, batch])).flatten()
            loss = F.binary_cross_entropy_with_logits(logits, labels[batch.to(x.device)])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    @torch.no_grad()
    def predict(pairs):
        return torch.cat([model(features(chunk)).flatten().cpu()
                          for chunk in pairs.split(65_536, dim=1)])

    model.eval()
    return predict(valid_pairs), predict(test_pairs)


def evaluate(embeddings, edge_index, split, group=None):
    """Score a fixed benchmark release. Group centering assumes known group IDs."""
    x = embeddings.detach().float()
    valid, test = (split[key].detach().cpu().long().flatten() for key in ('valid', 'test'))
    if torch.isin(valid, test).any():
        raise ValueError('Validation and test nodes overlap')
    fit_pairs, fit_y = sample_balanced_validation_pairs(edge_index, valid, len(x), 50_000, SEED)
    test_pairs, test_y = sample_balanced_validation_pairs(edge_index, test, len(x), 100_000, SEED + 1)

    def score(h):
        return oriented_auc(fit_y, correlation(h, fit_pairs), test_y, correlation(h, test_pairs))

    scores = dict(correlation=score(x), whitened_correlation=score(GraphAttacker.whiten_embeddings(x)))
    if group is not None:
        scores['known_groups'] = score(center_by_group(x, group))
    fit_pred, test_pred = pair_mlp(x, valid, fit_pairs, fit_y, test_pairs)
    scores['pair_mlp'] = oriented_auc(fit_y, fit_pred, test_y, test_pred)
    return dict(validation_pair_count=len(fit_y), test_pair_count=len(test_y), attacks=scores)
