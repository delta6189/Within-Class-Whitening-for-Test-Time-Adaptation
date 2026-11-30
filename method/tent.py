# https://github.com/DequanWang/tent/blob/master/tent.py
"""Tent (Wang et al., ICLR 2021): entropy minimization of the norm-layer affine parameters during testing."""

from copy import deepcopy

import torch
import torch.nn as nn
import torch.jit
# MixTTA plug-in (official implementation, MixTTA-rebuttal/tent.py). Active only with --plugin_mixtta 1:
#   the target norm layers are wrapped into LoRA-FC layers and the optimizer is rebuilt over affine+LoRA params;
#   spectral projection of the LoRA gradients runs before optimizer.step(). With the flag off nothing below is executed.
from method.mixtta import get_mixtta_model_optim, get_mixtta_layer_names, spectral_projection
from method.mixtta import set_record_feature


class Tent(nn.Module):
    """Tent: entropy minimization during testing."""
    def __init__(self, args, model, optimizer, steps=1, episodic=False):
        super().__init__()
        self.args = args
        if args.plugin_mixtta:                                        # MixTTA: inject LoRA-FC layers, rebuild the optimizer
            self.model, self.optimizer = get_mixtta_model_optim(model, args)
            self.mixtta_layer_names = get_mixtta_layer_names(self.model)
        else:
            self.model = model
            self.optimizer = optimizer
            self.mixtta_layer_names = None
        self.steps = steps
        assert steps > 0, "tent requires >= 1 step(s) to forward and update"
        self.episodic = episodic
        self.model_state, self.optimizer_state = copy_model_and_optimizer(self.model, self.optimizer)

    def forward(self, x):
        if self.episodic:
            self.reset()
        for _ in range(self.steps):
            outputs = forward_and_adapt(x, self.model, self.optimizer, self.args)
        return outputs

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
def forward_and_adapt(x, model, optimizer, args):
    optimizer.zero_grad()
    if args.plugin_mixtta:
        set_record_feature(model, record_feature=True)               # MixTTA: record LoRA-branch features of this forward
    outputs = model(x)
    loss = softmax_entropy(outputs).mean(0)
    loss.backward()
    if args.plugin_mixtta:                                            # MixTTA (official tent.py): projection on all samples
        spectral_projection(model, optimizer, args, get_mixtta_layer_names(model))
    optimizer.step()
    return outputs


def collect_params(model):
    """Collect the affine scale + shift parameters of the norm layers (LayerNorm / GroupNorm / BatchNorm)."""
    params, names = [], []
    for nm, m in model.named_modules():
        if isinstance(m, (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)):
            for np_, p in m.named_parameters():
                if np_ in ['weight', 'bias']:
                    params.append(p)
                    names.append(f"{nm}.{np_}")
    return params, names


def copy_model_and_optimizer(model, optimizer):
    model_state     = deepcopy(model.state_dict())
    optimizer_state = deepcopy(optimizer.state_dict())
    return model_state, optimizer_state


def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
    model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(optimizer_state)


def configure_model(model):
    """Configure model for Tent: train mode, grads only on the norm affine parameters."""
    model.train()
    model.requires_grad_(False)
    for nm, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            m.requires_grad_(True)
            m.track_running_stats = False
            m.running_mean = None
            m.running_var  = None
        elif isinstance(m, (nn.GroupNorm, nn.LayerNorm)):
            m.requires_grad_(True)
    return model
