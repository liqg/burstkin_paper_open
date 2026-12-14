#!/usr/bin/env python3
"""Local Poisson and Gaussian-log1p arms for the S6 real-data ablation.

The NB2D and BP3R arms call the public ``burstkin`` path.  The two simpler
objectives are not part of the package and are implemented here:

- ``PoissonPredictor`` / ``PoissonNLLLoss``: the mean-only model from the S1
  simulation (31-feature extractor, 31 -> 32 -> 32 -> 32 softplus trunk, one
  ``log mu_norm`` head, Poisson NLL with the same log-probability floor and
  the same L2 / Jacobian penalties).
- ``GaussianLog1pPredictor`` / ``GaussianLog1pMSELoss``: the same trunk and a
  one-dimensional head predicting ``E[log1p(count)]``.  The training loss is
  the mean squared error in log1p space plus the same L2 / Jacobian
  penalties, regularising the single direct axis ``m = E[log1p(Y)]``.

``train_local`` is a line-for-line adapted copy of ``burstkin.train.train``
(0.2.0): stratified gene sampling, ``cutoff_sampling`` cell sampling, the same
number of steps, Adam settings, cosine schedule, gradient clipping and
``train_cells`` restriction.  The package itself is not modified.

All code is English only.
"""
from __future__ import annotations

import gc
import math
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from burstkin.features import get_feature_extractor
from burstkin.train import create_stratified_groups
from burstkin.utils import cutoff_sampling

_LOG_PARAM_MIN = -9.0
_LOG_PARAM_MAX = 7.0
_LOG_PROB_MIN = math.log(1e-8)

# The Gaussian head targets log1p(counts).  Counts up to exp(14) are
# representable; the upper clamp is only a numerical guard.
_GAUSS_MIN = -9.0
_GAUSS_MAX = 14.0


def _make_softplus_trunk(input_dim: int, hidden_dim: int) -> nn.Sequential:
    """Shared feature trunk copied from ``burstkin.models._make_softplus_trunk``."""
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.Softplus(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.Softplus(),
        nn.Linear(hidden_dim, hidden_dim),
    )


class PoissonPredictor(nn.Module):
    """Mean-only predictor: one output, ``log mu_norm``."""

    n_params = 1
    has_zero_inflation = False
    param_names = ("mu",)
    input_dim = 31

    def __init__(self, input_dim: int = 31, hidden_dim: int = 32):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.trunk = _make_softplus_trunk(self.input_dim, self.hidden_dim)
        for layer in self.trunk:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.constant_(layer.bias, 0.01)
        self.head = nn.Linear(self.hidden_dim, 1)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
        # exp(2.5) ~ 12 counts per gene at the target depth.
        nn.init.constant_(self.head.bias, 2.5)

    def forward(self, x):
        raw = self.head(self.trunk(x)).squeeze(1)
        return torch.clamp(raw, min=_LOG_PARAM_MIN, max=_LOG_PARAM_MAX)


class GaussianLog1pPredictor(nn.Module):
    """Gaussian log1p-MSE predictor: one output, ``E[log1p(count)]``."""

    n_params = 1
    has_zero_inflation = False
    param_names = ("log1p_mean",)
    input_dim = 31

    def __init__(self, input_dim: int = 31, hidden_dim: int = 32):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.trunk = _make_softplus_trunk(self.input_dim, self.hidden_dim)
        for layer in self.trunk:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.constant_(layer.bias, 0.01)
        self.head = nn.Linear(self.hidden_dim, 1)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
        # Typical log1p(count) is O(1) on these data.
        nn.init.constant_(self.head.bias, 1.0)

    def forward(self, x):
        raw = self.head(self.trunk(x)).squeeze(1)
        return torch.clamp(raw, min=_GAUSS_MIN, max=_GAUSS_MAX)


class PoissonNLLLoss(nn.Module):
    """Poisson NLL plus the NB2D-style L2 and Jacobian penalties."""

    def __init__(self, l2_lambda=1e-4, smooth_lambda=1e-4, target_sum=1e4,
                 eps=1e-8):
        super().__init__()
        self.l2_lambda = float(l2_lambda)
        self.smooth_lambda = float(smooth_lambda)
        self.target_sum = float(target_sum)
        self.eps = float(eps)

    def forward(self, model, x_input, x_obs, library_size):
        x_input.requires_grad_(True)
        log_mu_norm = model(x_input)
        mu = torch.exp(log_mu_norm) * (library_size / self.target_sum)
        mu = torch.clamp(mu, min=self.eps, max=1e9)
        log_prob = (x_obs * torch.log(mu) - mu
                    - torch.lgamma(x_obs + 1.0))
        log_prob = torch.clamp(log_prob, min=_LOG_PROB_MIN, max=0.0)
        nll_loss = -log_prob.mean()

        grads = torch.autograd.grad(
            outputs=log_mu_norm.sum(), inputs=x_input,
            create_graph=True, retain_graph=True)[0]
        j_loss = (grads ** 2).sum(dim=1).mean()
        l2_loss = self.l2_lambda * (log_mu_norm ** 2).mean()
        smooth_loss = self.smooth_lambda * j_loss
        total_loss = nll_loss + l2_loss + smooth_loss
        return total_loss, {
            "total": total_loss,
            "nll": nll_loss,
            "l2": l2_loss,
            "smooth": smooth_loss,
        }


class GaussianLog1pMSELoss(nn.Module):
    """Gaussian log1p-MSE plus the same L2 and Jacobian penalties.

    The variance is assumed constant in log1p space; it is not learned by the
    loss and is estimated from training residuals after fitting.  The returned
    component named ``nll`` is the MSE (kept under the shared component name so
    the training loop can log every arm identically).

    ``normalized=False`` targets ``log1p(raw count)``.
    ``normalized=True`` targets ``log1p(count / library_size * target_sum)``,
    the same depth-normalised scale as the 31-feature extractor; the model then predicts
    the mean normalised log1p expression and the count-scale moments are
    recovered by multiplying by the depth scale.
    """

    def __init__(self, l2_lambda=1e-4, smooth_lambda=1e-4, target_sum=1e4,
                 normalized: bool = False):
        super().__init__()
        self.l2_lambda = float(l2_lambda)
        self.smooth_lambda = float(smooth_lambda)
        self.target_sum = float(target_sum)
        self.normalized = bool(normalized)

    def forward(self, model, x_input, x_obs, library_size):
        x_input.requires_grad_(True)
        m = model(x_input)
        if self.normalized:
            scale = library_size / self.target_sum
            target = torch.log1p(x_obs / torch.clamp(scale, min=1e-12))
        else:
            target = torch.log1p(x_obs)
        mse = ((m - target) ** 2).mean()

        grads = torch.autograd.grad(
            outputs=m.sum(), inputs=x_input,
            create_graph=True, retain_graph=True)[0]
        j_loss = (grads ** 2).sum(dim=1).mean()
        l2_loss = self.l2_lambda * (m ** 2).mean()
        smooth_loss = self.smooth_lambda * j_loss
        total_loss = mse + l2_loss + smooth_loss
        return total_loss, {
            "total": total_loss,
            "nll": mse,
            "l2": l2_loss,
            "smooth": smooth_loss,
        }


def train_local(adata, predictor: nn.Module,
                loss_fn: Callable,
                lr: float = 3e-3,
                max_epochs: int = 600,
                n_genes: int = 200,
                n_cells: int = 200,
                gpu_batch_size: int = 4096,
                min_nonzero_rate: float = 0.01,
                min_pcnt: float = 0.02,
                device: str = "cuda",
                train_cells=None,
                print_loss: bool = False) -> Tuple[nn.Module, list]:
    """Train a local arm with the production loop.

    Parameters mirror :func:`burstkin.train.train`.  ``target_sum`` is fixed
    to ``median(adata.obs['library_size'])`` exactly as in the package.
    """
    target_sum_required = float(np.median(adata.obs["library_size"]))
    adata.uns["burstkin_target_sum"] = target_sum_required
    loss_fn.target_sum = target_sum_required

    target_batch_size = n_genes * n_cells
    predictor = predictor.to(device)
    optimizer = torch.optim.Adam(predictor.parameters(), lr=lr,
                                 weight_decay=1e-4)

    all_genes_idx = np.where(adata.var["expr_cell_pcnt"] > min_pcnt)[0]
    n_gene_groups = n_genes
    max_steps_per_super_epoch = math.ceil(len(all_genes_idx) / n_gene_groups)

    if train_cells is None:
        train_cell_indices = None
        n_train_cells = adata.n_obs
    else:
        train_cell_indices = np.asarray(train_cells, dtype=np.int64)
        n_train_cells = train_cell_indices.size

    print(f"--- local training: steps={max_epochs}, "
          f"steps/super-epoch={max_steps_per_super_epoch}, "
          f"train_cells={n_train_cells}/{adata.n_obs}, "
          f"target_sum={target_sum_required:.3f} ---", flush=True)

    extractor = get_feature_extractor("v3")(adata)

    history = []
    super_epoch = 0
    current_epoch = 0
    while current_epoch < max_epochs:
        gene_groups = create_stratified_groups(
            all_genes_idx,
            adata.var["expr_cell_pcnt"].iloc[all_genes_idx].values,
            n_gene_groups,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max_steps_per_super_epoch, eta_min=1e-3)
        if print_loss:
            print(f"--- super-epoch {super_epoch + 1} ---", flush=True)

        for step in range(max_steps_per_super_epoch):
            if current_epoch >= max_epochs:
                break
            predictor.train()
            current_genes = np.array(
                [group[step % len(group)] for group in gene_groups], dtype=int)

            features_full = np.zeros((target_batch_size, predictor.input_dim),
                                     dtype=np.float32)
            x_obs_full = np.zeros(target_batch_size, dtype=np.float32)
            library_full = np.zeros(target_batch_size, dtype=np.float32)
            n_success = 0

            for g in current_genes:
                if train_cell_indices is None:
                    sampling_values = adata.layers["neighbor_means"][:, g].flatten()
                    cell_indices = cutoff_sampling(sampling_values, 10, n_cells)
                else:
                    sampling_values = np.asarray(
                        adata.layers["neighbor_means"][train_cell_indices, g]
                    ).flatten()
                    positions = cutoff_sampling(sampling_values, 10, n_cells)
                    cell_indices = train_cell_indices[positions]

                nonzero = np.sum(
                    adata.layers["counts"][cell_indices, g].toarray().flatten() > 0
                ) / n_cells
                if nonzero < min_nonzero_rate:
                    continue

                feats = np.asarray(extractor.extract(
                    cell_indices, np.full_like(cell_indices, g)), dtype=np.float32)
                i, j = n_success * n_cells, (n_success + 1) * n_cells
                features_full[i:j] = feats
                x_obs_full[i:j] = adata.layers["counts"][
                    cell_indices, g].toarray().flatten().astype(np.float32)
                library_full[i:j] = adata.obs["library_size"].iloc[
                    cell_indices].values.astype(np.float32)
                n_success += 1

            actual_batch = n_success * n_cells
            if actual_batch == 0:
                current_epoch += 1
                scheduler.step()
                continue

            features_full = features_full[:actual_batch]
            x_obs_full = x_obs_full[:actual_batch]
            library_full = library_full[:actual_batch]
            shuffle = np.random.permutation(actual_batch)
            features_full = features_full[shuffle]
            x_obs_full = x_obs_full[shuffle]
            library_full = library_full[shuffle]

            optimizer.zero_grad(set_to_none=True)
            n_chunks = math.ceil(actual_batch / gpu_batch_size)
            step_losses: Dict[str, float] = {}
            for start in range(0, actual_batch, gpu_batch_size):
                end = min(start + gpu_batch_size, actual_batch)
                features = torch.from_numpy(
                    features_full[start:end]).float().to(device)
                x_obs = torch.from_numpy(x_obs_full[start:end]).float().to(device)
                library = torch.from_numpy(
                    library_full[start:end]).float().to(device)
                loss, comps = loss_fn(predictor, features, x_obs, library)
                for key, value in comps.items():
                    step_losses[key] = step_losses.get(
                        key, 0.0) + float(value.detach().cpu())
                (loss / n_chunks).backward()

            torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            if n_chunks:
                avg = {k: v / n_chunks for k, v in step_losses.items()}
                history.append({"epoch": current_epoch + 1,
                                "step": step + 1, **avg})
                if print_loss and current_epoch % 100 == 0:
                    print(f"epoch {current_epoch + 1:03d} loss "
                          f"{avg['total']:.4f} nll {avg['nll']:.4f}", flush=True)
            if device == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
            scheduler.step()
            current_epoch += 1
        super_epoch += 1

    predictor.eval()
    print(f"--- local training complete after {current_epoch} steps ---",
          flush=True)
    return predictor, history


@torch.no_grad()
def estimate_gaussian_sigma2(adata, predictor: nn.Module,
                             train_cells: np.ndarray,
                             n_genes: int = 2000,
                             n_cells: int = 200,
                             device: str = "cuda",
                             seed: int = 0,
                             normalized: bool = False) -> float:
    """Estimate the constant log1p variance from training residuals.

    A random sample of ``n_genes`` training genes x ``n_cells`` training cells
    is used.  The returned value is the mean squared residual
    ``(log1p(y) - m_hat)^2``, i.e. the Gaussian log1p-MSE estimate of the
    observation variance.  It is used only to map the log1p prediction to
    count-scale moments; it is not used during training.
    """
    rng = np.random.default_rng(seed + 4242)
    train_cells = np.asarray(train_cells, dtype=np.int64)
    genes = rng.choice(adata.n_vars, size=min(n_genes, adata.n_vars),
                       replace=False)
    extractor = get_feature_extractor("v3")(adata)
    predictor = predictor.to(device).eval()
    ss, n_obs = 0.0, 0
    with torch.no_grad():
        for g in genes:
            cells = rng.choice(train_cells, size=min(n_cells, train_cells.size),
                               replace=False)
            feats = extractor.extract(
                cells, np.full_like(cells, g)).float().to(device)
            m = predictor(feats).cpu().numpy().astype(np.float64)
            y = adata.layers["counts"][cells, g].toarray().ravel()
            if normalized:
                target = np.log1p(
                    y * float(adata.uns["burstkin_target_sum"])
                    / np.asarray(adata.obs["library_size"])[cells])
            else:
                target = np.log1p(y)
            resid = target - m
            ss += float(np.sum(resid ** 2))
            n_obs += resid.size
    sigma2 = ss / max(n_obs, 1)
    print(f"[gaussian] sigma2(log1p) from {n_obs} training observations: "
          f"{sigma2:.4f}", flush=True)
    return float(sigma2)
