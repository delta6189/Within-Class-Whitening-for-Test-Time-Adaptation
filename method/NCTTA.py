"""NCTTA — Neural Collapse in Test-Time Adaptation (Chen et al., CVPR 2026) as a method of the pipeline.

Port of the official code https://github.com/Cevaaa/NCTTA (commit b4d4424, ttab/model_adaptation/nctta.py):
`compute_nc_loss` and `NCTTA.compute_loss_function` are verbatim; `configure_model`, `collect_params`, the feature hook and the
adaptation step reproduce `_initialize_model`, `_initialize_trainable_parameters`, `_feature_hook` and `one_adapt_step` of the
official class, with the TTAB framework objects (meta_conf, Batch, model selection, timer) removed.

    loss_i = (entropy_i + scale * NC_i) * (reweight_ent / exp(entropy_i - margin_ent) + nu / (1 + eta * ||h_i - w_yhat_i||))
    averaged over the samples with entropy_i < thre_ent           (official: no guard for an empty selection; here: no update then)
    NC_i   = InfoNCE between the normalised feature and the classifier weights, positives = the top-k predicted classes weighted
             by the hybrid target (1 - mix) * softmax(-standardised distance) + mix * predicted probability
    update = affine parameters of EVERY BatchNorm / LayerNorm / GroupNorm layer, model.train(), SGD(lr 1e-3, momentum 0.9, nesterov)
             = main.py --nctta_update official --nctta_nesterov 1 --nctta_lr 0.001; the pipeline default (as Tent / DeYO / ReCAP) is
             deyo.collect_params (blocks 9-11 / final norm / layer4 frozen), SGD momentum 0.9 without Nesterov, batch-size lr rule
    prediction = the logits of the forward pass before the update; online, one step per batch, no reset.

Official defaults (ttab/configs/algorithms.py, parameters.py): thre_ent = margin_ent = 0.4 ln C, reweight_ent 1, nu 5, eta 1, scale 5,
top_k 10, mix_prob_weight 0.3, lr 1e-3, batch 64. The paper's ViT-B/16 is timm `vit_base_patch16_224.augreg2_in21k_ft_in1k`
(--vit_timm_tag); with that checkpoint this file reproduces the official code (gate in docs/campaign_log.md, 2026-10-09).

The feature is the output of `fc_norm` (ViT) / `global_pool` (timm ResNet), L2-normalised, as in the official hook — i.e. the head
input BEFORE any head pre-hook (WCW): with --plugin_wcw 1 the head reads the whitened feature while the NC loss aligns the raw one.
"""
from typing import Literal, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
# MixTTA plug-in (official implementation, method/mixtta.py; integrated as in method/deyo.py). Active only with --plugin_mixtta 1:
#   LoRA-FC layers injected in the ctor, optimizer rebuilt over the MixTTA parameter set, spectral projection on the samples
#   that pass the entropy filter before optimizer.step(). With the flag off nothing of it is executed.
from method.mixtta import get_mixtta_model_optim, get_mixtta_layer_names, spectral_projection
from method.mixtta import set_record_feature, clear_feature_record, filter_feature_record


@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    """Entropy of softmax distribution from logits (ttab.model_adaptation.utils.softmax_entropy)."""
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


def compute_nc_loss(
    weight: torch.Tensor,               # (K, D)
    features: torch.Tensor,             # (B, D)
    y_hat: torch.Tensor,                # (B, K) predicted scores (probs or logits)
    top_k: int = 3,
    type: Literal["infonce", "cosine_l2", "margin_triplet", "hinge_cos"] = "infonce",
    metric: Literal["cos", "euclid"] = "cos",
    tau_align: float = 0.07,            # temperature for InfoNCE alignment
    margin: float = 0.2,                # margin for triplet/hinge
    mix_prob_weight: float = 0.0,       # mix ratio to blend q_dist with q_prob
    y_hat_is_logits: bool = False,      # set True if y_hat are logits (will softmax)
    reduce: Literal["mean", "sum", "none"] = "mean",
    safe_eps: float = 1e-8,
) -> Tuple[torch.Tensor, dict]:
    assert weight.dim() == 2 and features.dim() == 2 and y_hat.dim() == 2
    B, D = features.shape
    K, Dw = weight.shape
    assert Dw == D and y_hat.shape == (B, K)
    device = features.device
    dtype = features.dtype

    # Normalize to unit sphere (geometry-friendly)
    w_hat = F.normalize(weight, p=2, dim=1)
    h_hat = F.normalize(features, p=2, dim=1)
    # Ensure y_hat is probability distribution
    if y_hat_is_logits:
        probs = F.softmax(y_hat, dim=1)
    else:
        probs = (y_hat + safe_eps).clamp_min(safe_eps)
        probs = probs / probs.sum(dim=1, keepdim=True)
    # Cosine similarities and distances
    sims = h_hat @ w_hat.t()
    if metric == "cos":
        dists = 1.0 - sims.clamp(-1.0, 1.0)
    elif metric == "euclid":
        dists = (2.0 - 2.0 * sims.clamp(-1.0, 1.0)).clamp_min(0.0).sqrt()
    else:
        raise ValueError(f"Unknown metric: {metric}")
    # Select top-k classes based on predicted probabilities
    topk_prob, topk_idx = torch.topk(probs, k=min(top_k, K), dim=1, largest=True)
    # Gather corresponding distances and similarities
    topk_dists = torch.gather(dists, dim=1, index=topk_idx)
    topk_sims  = torch.gather(sims,  dim=1, index=topk_idx)
    # Distance-based soft target q_dist
    d_mean = topk_dists.mean(dim=1, keepdim=True)
    d_std  = topk_dists.std(dim=1, keepdim=True, unbiased=False) + safe_eps
    norm_d = (topk_dists - d_mean) / d_std
    logits_q_dist = -norm_d
    q_dist = F.softmax(logits_q_dist, dim=1)
    # Probability-based soft target q_prob
    logits_q_prob = torch.log(topk_prob + safe_eps)
    q_prob = F.softmax(logits_q_prob, dim=1)
    # Blend two soft targets
    alpha = float(mix_prob_weight)
    if alpha <= 0:
        q = q_dist
    elif alpha >= 1:
        q = q_prob
    else:
        q = (1 - alpha) * q_dist + alpha * q_prob
        q = q + safe_eps
        q = q / q.sum(dim=1, keepdim=True)
    # Primary margin diagnostics
    sims_sorted, _ = sims.sort(dim=1, descending=True)
    primary_margin = sims_sorted[:, 0] - sims_sorted[:, 1].clamp_max(1e9)
    # nc Loss types
    if type == "infonce":
        exp_logits = torch.exp(sims / max(tau_align, safe_eps))
        exp_probs_topk = torch.gather(exp_logits, dim=1, index=topk_idx)
        loss_per = -torch.log(
            (q * exp_probs_topk).sum(dim=1) /
            torch.sum(exp_logits, dim=1)
        )
    elif type == "cosine_l2":
        w_soft = torch.einsum("bk,bkd->bd", q, w_hat[topk_idx])
        w_soft = F.normalize(w_soft, dim=1)
        diff = (h_hat - w_soft)
        loss_per = (diff * diff).sum(dim=1)
    elif type == "margin_triplet":
        w_pos = torch.einsum("bk,bkd->bd", q, w_hat[topk_idx])
        w_pos = F.normalize(w_pos, dim=1)
        sim_pos = (h_hat * w_pos).sum(dim=1, keepdim=True)
        mask_all = torch.ones_like(sims, dtype=torch.bool)
        mask_topk = torch.zeros_like(mask_all)
        mask_topk.scatter_(dim=1, index=topk_idx, src=torch.ones_like(topk_idx, dtype=torch.bool))
        mask_neg = mask_all & (~mask_topk)
        sims_neg = sims.masked_fill(~mask_neg, -1e9)
        sim_neg_hard, _ = sims_neg.max(dim=1, keepdim=True)
        loss_per = F.relu(margin - (sim_pos - sim_neg_hard)).squeeze(1)
    elif type == "hinge_cos":
        s_pos = (q * topk_sims).sum(dim=1, keepdim=True)
        mask_all = torch.ones_like(sims, dtype=torch.bool)
        mask_topk = torch.zeros_like(mask_all)
        mask_topk.scatter_(dim=1, index=topk_idx, src=torch.ones_like(topk_idx, dtype=torch.bool))
        mask_neg = mask_all & (~mask_topk)
        sims_neg = sims.masked_fill(~mask_neg, -1e9)
        s_neg, _ = sims_neg.max(dim=1, keepdim=True)
        loss_per = F.relu(margin - (s_pos - s_neg)).squeeze(1)
    else:
        raise ValueError(f"Unknown type: {type}")

    if reduce == "mean":
        loss = loss_per.mean()
    elif reduce == "sum":
        loss = loss_per.sum()
    elif reduce == "none":
        loss = loss_per
    else:
        raise ValueError(f"Unknown reduce: {reduce}")

    aux = {
        "q": q.detach(),
        "topk_idx": topk_idx.detach(),
        "topk_dists": topk_dists.detach(),
        "topk_sims": topk_sims.detach(),
        "sims": sims.detach(),
        "dists": dists.detach(),
        "primary_margin": primary_margin.detach(),
    }

    return loss, aux


def configure_model(model: nn.Module):
    """official NCTTA._initialize_model: every BatchNorm / LayerNorm / GroupNorm layer trainable (--nctta_update official).
    The pipeline default (--nctta_update pipeline) uses deyo.configure_model / collect_params like the other methods."""
    model.train()
    model.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.requires_grad_(True)
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None
        if isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
            m.requires_grad_(True)
    return model


def collect_params(model: nn.Module):
    """official NCTTA._initialize_trainable_parameters: affine (weight, bias) of every norm layer (--nctta_update official)."""
    adapt_params, adapt_param_names = [], []
    for name_module, module in model.named_modules():
        if isinstance(module, (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
            for name_parameter, parameter in module.named_parameters():
                if name_parameter in ["weight", "bias"]:
                    adapt_params.append(parameter)
                    adapt_param_names.append(f"{name_module}.{name_parameter}")
    assert len(adapt_params) > 0
    return adapt_params, adapt_param_names


class NCTTA(nn.Module):
    """Official NCTTA adaptation step on a model of the pipeline (forward = adapt on the batch, return its pre-update logits)."""

    def __init__(self, args, model: nn.Module, optimizer: torch.optim.Optimizer):
        super().__init__()
        self.args = args
        if getattr(args, 'plugin_mixtta', False):                     # MixTTA: inject LoRA-FC layers, rebuild the optimizer — exactly as in
            self.model, self.optimizer = get_mixtta_model_optim(model, args)   # method/deyo.py (official MixTTA code: SGD lr = args.lr * lr_coeff, momentum 0.9)
            for group in self.optimizer.param_groups:                 # --nctta_nesterov 1 (official NCTTA optimizer): the MixTTA SGD gets Nesterov too
                group['nesterov'] = bool(getattr(args, 'nctta_nesterov', 0))
        else:
            self.model = model
            self.optimizer = optimizer
        self._thre_ent = args.nctta_thre_ent
        self._margin_ent = args.nctta_margin_ent
        self._reweight_ent = args.nctta_reweight_ent
        self._nu = args.nctta_nu
        self._eta = args.nctta_eta
        self._scale = args.nctta_scale
        self._top_k = args.nctta_top_k
        self._mix_prob_weight = args.nctta_mix_prob_weight
        self._get_classifier_weights()
        self._cached_features = None
        self._hook_handle = self._get_feature_layer(self.model).register_forward_hook(self._feature_hook)

    def _get_feature_layer(self, model: nn.Module) -> nn.Module:
        if hasattr(model, "fc_norm"):
            return model.fc_norm
        if hasattr(model, "global_pool"):
            return model.global_pool
        if hasattr(model, "avgpool"):
            return model.avgpool
        raise RuntimeError("Cannot find feature layer automatically. Please specify it manually.")

    def _feature_hook(self, module, input, output):
        batch_size = output.shape[0]
        feat = output.view(batch_size, -1)
        feat = F.normalize(feat, p=2, dim=-1)
        self._cached_features = feat

    def _get_classifier_weights(self):
        for attr in ["classifier", "fc", "head"]:
            module = getattr(self.model, attr, None)
            if module is not None:
                if hasattr(module, "weight"):
                    self.weight = module.weight.detach()
                    return
        raise ValueError("No classifier head found in model.")

    def compute_loss_function(self, y_hat, features):
        """Initialization"""
        batch_size = y_hat.size()[0]  # batch size
        h_normalized = F.normalize(features, p=2, dim=1) # Normalize feature vectors row-wise
        w_normalized = F.normalize(self.weight, p=2, dim=1) # Normalize classifier weights row-wise
        y_hat_indices = torch.argmax(y_hat, dim=1) # predicted class indices [batch_size]

        """Entropy loss"""
        loss_ent = softmax_entropy(y_hat)  # calculate entropy
        
        """NC loss"""
        loss_nc, aux = compute_nc_loss(
            weight=self.weight,
            features=features,
            y_hat=y_hat,                # (B, K)
            top_k=self._top_k,
            type="infonce",             # Alternatives: "cosine_l2"/"margin_triplet"/"hinge_cos"
            metric="cos",
            tau_align=1.0,
            margin=0.2,
            mix_prob_weight=self._mix_prob_weight,  # Blend confidence into q (remaining from geometric distance)
            y_hat_is_logits=True,       # y_hat are logits
            reduce="none"
        )

        """Weight"""
        w_selected = w_normalized[y_hat_indices]
        distance = torch.norm(h_normalized - w_selected, p=2, dim=1) # Compute Euclidean distance
        filter_ids = torch.where(loss_ent < self._thre_ent)
        self._last_filter_ids = filter_ids                            # for the MixTTA projection (official code keeps it local)

        # Entropy-based reweighting coefficient
        coeff_ent = self._reweight_ent * (
            1 / (torch.exp(((loss_ent.clone().detach()) - self._margin_ent)))
        )
        # Distance-based reweighting coefficient
        coeff_exp = self._nu / (1 + self._eta * distance.clone().detach())
        coeff = coeff_ent + coeff_exp

        """Total loss"""
        loss = (loss_ent + self._scale * loss_nc).mul(coeff)
        loss = loss[filter_ids].mean(0)
        return loss

    def forward(self, x):
        """official one_adapt_step (one step per batch, last iterate): the returned logits are those of the pre-update forward."""
        self._cached_features = None
        mixtta = getattr(self.args, 'plugin_mixtta', False)
        if mixtta:
            set_record_feature(self.model, record_feature=True)       # MixTTA: record LoRA-branch features of the forward
        y_hat = self.model(x)
        if self._cached_features is None:
            raise RuntimeError("Feature hook did not capture features.")
        loss = self.compute_loss_function(y_hat, self._cached_features)
        if len(self._last_filter_ids[0]) == 0:                      # no sample passed the entropy filter: the official mean over an
            self.optimizer.zero_grad()                              # empty set is NaN and would make every parameter NaN at the step
            return y_hat.detach()                                   # (batch size 1); skip the update, as SAR / EATA do for an empty batch
        loss.backward()
        if mixtta and self.args.eta > 0 and len(self._last_filter_ids[0]) > 0:   # MixTTA (as in deyo.py): projection on the selected samples
            filter_feature_record(self.model, self._last_filter_ids)
            spectral_projection(self.model, self.optimizer, self.args, get_mixtta_layer_names(self.model))
            clear_feature_record(self.model)
        self.optimizer.step()
        self.optimizer.zero_grad()
        return y_hat.detach()
