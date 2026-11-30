"""
Copyright to DeYO Authors, ICLR 2024 Spotlight (top-5% of the submissions)
built upon on Tent code.
"""

from copy import deepcopy

import torch
import torch.nn as nn
import torch.jit
import torchvision
import math
import numpy as np
from einops import rearrange
# MixTTA plugin (official implementation, MixTTA-rebuttal/deyo.py; 2026-09-29). Active only with --plugin_mixtta 1;
#   with the flag off this file is the untouched DeYO baseline. (method/deyo_mixtta.py = the official file verbatim, reference.)
from method.mixtta import get_mixtta_model_optim, get_mixtta_layer_names, spectral_projection
from method.mixtta import set_record_feature, clear_feature_record, filter_feature_record
# WCW plug-in (method/WCW.py): the PLPD patch-shuffle view is not test-distribution data, so it is excluded from the
#   running statistics (transformed, not accumulated). No-op when the plug-in is not attached (--plugin_wcw 0).
from method import WCW


class DeYO(nn.Module):
    """DeYO online adapts a model by entropy minimization with entropy and PLPD filtering & reweighting during testing.
    Once DeYOed, a model adapts itself by updating on every forward.
    """
    def __init__(self, model, args, optimizer, steps=1, episodic=False, deyo_margin=0.5*math.log(1000), margin_e0=0.4*math.log(1000)):
        super().__init__()
        self.args = args
        if args.plugin_mixtta:                                        # MixTTA: inject LoRA-FC layers, rebuild the optimizer
            self.model, self.optimizer = get_mixtta_model_optim(model, args)
            self.mixtta_layer_names = get_mixtta_layer_names(self.model)
        else:
            self.model = model
            self.optimizer = optimizer
        self.steps = steps
        self.episodic = episodic
        self.deyo_margin = deyo_margin
        self.margin_e0 = margin_e0
        self.model_state, self.optimizer_state = copy_model_and_optimizer(self.model, self.optimizer)

    def forward(self, x, iter_, targets=None):
        if self.episodic:
            self.reset()
        for _ in range(self.steps):
            out = forward_and_adapt_deyo(x, iter_, self.model, self.args, self.optimizer,
                                         self.deyo_margin, self.margin_e0, targets)
        return out

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer,
                                 self.model_state, self.optimizer_state)


@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    """Entropy of softmax distribution from logits."""
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


@torch.enable_grad()
def forward_and_adapt_deyo(x, iter_, model, args, optimizer, deyo_margin, margin, targets=None):
    """Forward and adapt model input data.
    Measure entropy of the model prediction, take gradients, and update params.
    """
    optimizer.zero_grad()
    _mx = args.plugin_mixtta
    if _mx:
        set_record_feature(model, record_feature=True)               # MixTTA: record LoRA-branch features of the main forward

    outputs = model(x)

    entropys = softmax_entropy(outputs)
    if args.filter_ent:
        filter_ids_1 = torch.where((entropys < deyo_margin))
    else:
        filter_ids_1 = torch.where((entropys <= math.log(1000)))

    entropys = entropys[filter_ids_1]
    backward = len(entropys)

    if backward == 0:
        if targets is not None:
            return outputs, 0, 0, 0, 0
        return outputs, 0, 0

    x_prime = x[filter_ids_1].detach()

    if args.aug_type == 'occ':
        first_mean = x_prime.view(x_prime.shape[0], x_prime.shape[1], -1).mean(dim=2)
        final_mean = first_mean.unsqueeze(-1).unsqueeze(-1)
        occlusion_window = final_mean.expand(-1, -1, args.occlusion_size, args.occlusion_size)
        x_prime[:, :, args.row_start:args.row_start+args.occlusion_size,
                args.column_start:args.column_start+args.occlusion_size] = occlusion_window
    elif args.aug_type == 'patch':
        resize_t = torchvision.transforms.Resize(((x.shape[-1]//args.patch_len)*args.patch_len,
                                                   (x.shape[-1]//args.patch_len)*args.patch_len))
        resize_o = torchvision.transforms.Resize((x.shape[-1], x.shape[-1]))
        x_prime = resize_t(x_prime)
        x_prime = rearrange(x_prime, 'b c (ps1 h) (ps2 w) -> b (ps1 ps2) c h w',
                            ps1=args.patch_len, ps2=args.patch_len)
        perm_idx = torch.argsort(torch.rand(x_prime.shape[0], x_prime.shape[1]), dim=-1)
        x_prime = x_prime[torch.arange(x_prime.shape[0]).unsqueeze(-1), perm_idx]
        x_prime = rearrange(x_prime, 'b (ps1 ps2) c h w -> b c (ps1 h) (ps2 w)',
                            ps1=args.patch_len, ps2=args.patch_len)
        x_prime = resize_o(x_prime)
    elif args.aug_type == 'pixel':
        x_prime = rearrange(x_prime, 'b c h w -> b c (h w)')
        x_prime = x_prime[:, :, torch.randperm(x_prime.shape[-1])]
        x_prime = rearrange(x_prime, 'b c (ps1 ps2) -> b c ps1 ps2',
                            ps1=x.shape[-1], ps2=x.shape[-1])

    with torch.no_grad():
        if _mx:
            set_record_feature(model, record_feature=False)          # MixTTA: the PLPD view is not recorded
        with WCW.skip_stats():                                        # WCW: the PLPD view is transformed but not accumulated
            outputs_prime = model(x_prime)

    prob_outputs = outputs[filter_ids_1].softmax(1)
    prob_outputs_prime = outputs_prime.softmax(1)
    cls1 = prob_outputs.argmax(dim=1)

    p_plpd, p_plpd_prime = prob_outputs, prob_outputs_prime

    plpd = (torch.gather(p_plpd, dim=1, index=cls1.reshape(-1, 1))
            - torch.gather(p_plpd_prime, dim=1, index=cls1.reshape(-1, 1))).reshape(-1)

    if args.filter_plpd:
        filter_ids_2 = torch.where(plpd > args.plpd_threshold)
    else:
        filter_ids_2 = torch.where(plpd >= -2.0)

    entropys = entropys[filter_ids_2]
    final_backward = len(entropys)

    if targets is not None:
        corr_pl_1 = (targets[filter_ids_1] == prob_outputs.argmax(dim=1)).sum().item()

    if final_backward == 0:
        del x_prime, plpd
        if targets is not None:
            return outputs, backward, 0, corr_pl_1, 0
        return outputs, backward, 0

    plpd = plpd[filter_ids_2]

    if targets is not None:
        corr_pl_2 = (targets[filter_ids_1][filter_ids_2] ==
                     prob_outputs[filter_ids_2].argmax(dim=1)).sum().item()

    if args.reweight_ent or args.reweight_plpd:
        coeff = (args.reweight_ent * (1 / (torch.exp(entropys.clone().detach() - margin)))
                 + args.reweight_plpd * (1 / (torch.exp(-1. * plpd.clone().detach()))))
        entropys = entropys.mul(coeff)

    loss = entropys.mean(0)

    if final_backward != 0:
        loss.backward()
        if _mx and args.eta > 0:                                      # MixTTA (official deyo.py): project on the selected samples
            filter_feature_record(model, filter_ids_1)
            filter_feature_record(model, filter_ids_2)
            spectral_projection(model, optimizer, args, get_mixtta_layer_names(model))
            clear_feature_record(model)
        optimizer.step()

    del x_prime, plpd

    if targets is not None:
        return outputs, backward, final_backward, corr_pl_1, corr_pl_2
    return outputs, backward, final_backward


def collect_params(model):
    """Collect the affine scale + shift parameters from norm layers."""
    params = []
    names = []
    for nm, m in model.named_modules():
        if 'layer4' in nm:
            continue
        if 'blocks.9' in nm:
            continue
        if 'blocks.10' in nm:
            continue
        if 'blocks.11' in nm:
            continue
        if 'norm.' in nm:
            continue
        if nm in ['norm']:
            continue
        if isinstance(m, (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
            for np_, p in m.named_parameters():
                if np_ in ['weight', 'bias']:
                    params.append(p)
                    names.append(f"{nm}.{np_}")
    return params, names


def copy_model_and_optimizer(model, optimizer):
    return deepcopy(model.state_dict()), deepcopy(optimizer.state_dict())


def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
    model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(optimizer_state)


def configure_model(model):
    """Configure model for use with DeYO."""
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
