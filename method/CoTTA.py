"""CoTTA — Continual Test-Time Domain Adaptation (Wang et al., CVPR 2022, arXiv:2203.13591).

Port of the official ImageNet implementation, https://github.com/qinenergy/cotta (commit c212a20, 2024-06-10):
    imagenet/cotta.py          -> CoTTA, get_tta_transforms, update_ema_variables, softmax_entropy, collect_params,
                                  copy_model_and_optimizer, load_model_and_optimizer, configure_model
    imagenet/my_transforms.py  -> GaussianNoise, Clip, ColorJitterPro
    imagenet/imagenetc.py      -> setup_optimizer, setup_cotta
    imagenet/cfgs/10orders/cotta/cotta0.yaml -> the optimizer settings below
Everything CoTTA needs lives in this file; main.py only calls `setup_cotta`.

Method (paper Sec. 3.2, Algorithm 1), one step per batch:
    1. pseudo-label = prediction of the weight-averaged teacher; if the source (anchor) model is not confident on the
       batch, the teacher prediction averaged over N random augmentations (Eq. 3, 4)
    2. student update with the consistency loss between student and pseudo-label (all parameters trainable)
    3. teacher update: exponential moving average of the student weights (Eq. 2)
    4. stochastic restoration of a small fraction of the student weights to the source weights (Eq. 7, 8)
The online prediction is the pseudo-label of step 1.

Hyper-parameters: declared in main.py get_args(), group "CoTTA", with the official ImageNet values as defaults
(in the official code the last four are literals inside `forward_and_adapt`):
    --cotta_lr_resnet 0.01 (official, ResNet-50) | --cotta_lr_vit 0.002 (0.0025 until 2026-10-05; the paper has no ViT
    classification setting. 0.04 and 0.01 collapse ViT-B/16 within the first corruption: lr screen in main.py get_args())
    --cotta_teacher_momentum 0.999 | --cotta_restore_probability 0.001 | --cotta_augmentation_threshold 0.1 | --cotta_num_augmentations 32
Fixed as in the official setup_optimizer / config: SGD, momentum 0.9, dampening 0, weight decay 0, Nesterov; one step
per batch; non-episodic.

Plug-ins of this repository on top of CoTTA (the method itself is unchanged when they are off):
    WCW / NEO (--plugin_wcw 1): main.py attaches the head pre-hook before the copies are made, so the student and the
        teacher both carry it; its statistics are one shared state (method/WCW.py). They are accumulated once per
        batch, at the teacher forward of the un-augmented batch (the forward that gives the online prediction); the
        student forward and the N augmented teacher forwards are transformed but not accumulated
        (`WCW.skip_stats()`). The anchor is the source model f_theta0 of Eq. 4 and stays without the hook.
    TCA (--plugin_tca 1): main.py captures the head input of the teacher (see classifier_head_of) and applies the post-hoc
        correction with the teacher head at the end of the stream.
    MixTTA (--plugin_mixtta 1): the LoRA-FC modules are attached to the student BEFORE the teacher and the anchor are
        copied, so the three models have the same structure (B = 0 at the start, so every copy is still the source
        function). CoTTA keeps training all of its parameters; the MixTTA parameters (affine_scale, affine_bias,
        matrix_A, matrix_B of the wrapped norm layers) are added to them, are averaged into the teacher and are
        stochastically restored like the others. The LoRA features are recorded at the student forward only, and
        the spectral projection is applied to the gradients (and the momentum buffers) before the student step,
        on all samples of the batch (CoTTA has no sample filter; as in the MixTTA authors' tent.py). The optimizer
        built by `get_mixtta_model_optim` is not used.

Differences from the official files (none changes the algorithm):
    * The official pipeline feeds images in [0, 1] and normalizes inside the model; this repository's loader already
      applies the ImageNet mean/std (dataset/selectedRotateImageFolder.py). The augmentations are defined on [0, 1]
      images (Clip(0, 1), colour jitter, gamma), so `_PixelSpace` maps the batch back to [0, 1], applies the official
      transform and normalizes again.
    * torchvision renamed two RandomAffine arguments: resample -> interpolation, fillcolor -> fill (None -> 0).
    * `print` of every parameter name in collect_params and the unused `check_model` are dropped.
The official ImageNet loss is the symmetric cross-entropy 0.5*CE(teacher, student) + 0.5*CE(student, teacher)
(`softmax_entropy`), not the one-sided Eq. 5 of the paper; the official code is followed.
"""
from copy import deepcopy

import torch
import torch.nn as nn
import torch.jit
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.transforms.functional as F
from torchvision.transforms import ColorJitter, Compose, Lambda, InterpolationMode
from numpy import random

from dataset.selectedRotateImageFolder import normalize as _loader_normalize   # the loader's Normalize (mean/std)
from method import WCW                                                          # plug-in hook: skip_stats(), hook class
from method.mixtta import get_mixtta_model_optim, get_mixtta_layer_names, spectral_projection   # MixTTA plug-in
from method.mixtta import set_record_feature, clear_feature_record, clear_logging_stats

MIXTTA_PARAM_NAMES = ('affine_scale', 'affine_bias', 'matrix_A', 'matrix_B')   # parameters of a MixTTA LoRA-FC module

# ── fixed official ImageNet settings (imagenet/cfgs/10orders/cotta/cotta*.yaml); the tunable ones are in get_args() ──
WD = 0.0                  # OPTIM.WD
STEPS = 1                 # OPTIM.STEPS
EPISODIC = False          # MODEL.EPISODIC


# ─────────────────────────── imagenet/my_transforms.py (verbatim) ───────────────────────────
class GaussianNoise(torch.nn.Module):
    def __init__(self, mean=0., std=1.):
        super().__init__()
        self.std = std
        self.mean = mean

    def forward(self, img):
        noise = torch.randn(img.size()) * self.std + self.mean
        noise = noise.to(img.device)
        return img + noise

    def __repr__(self):
        return self.__class__.__name__ + '(mean={0}, std={1})'.format(self.mean, self.std)


class Clip(torch.nn.Module):
    def __init__(self, min_val=0., max_val=1.):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, img):
        return torch.clip(img, self.min_val, self.max_val)

    def __repr__(self):
        return self.__class__.__name__ + '(min_val={0}, max_val={1})'.format(self.min_val, self.max_val)


class ColorJitterPro(ColorJitter):
    """Randomly change the brightness, contrast, saturation, and gamma correction of an image."""

    def __init__(self, brightness=0, contrast=0, saturation=0, hue=0, gamma=0):
        super().__init__(brightness, contrast, saturation, hue)
        self.gamma = self._check_input(gamma, 'gamma')

    @staticmethod
    @torch.jit.unused
    def get_params(brightness, contrast, saturation, hue, gamma):
        """Get a randomized transform to be applied on image.

        Arguments are same as that of __init__.

        Returns:
            Transform which randomly adjusts brightness, contrast and
            saturation in a random order.
        """
        transforms = []

        if brightness is not None:
            brightness_factor = random.uniform(brightness[0], brightness[1])
            transforms.append(Lambda(lambda img: F.adjust_brightness(img, brightness_factor)))

        if contrast is not None:
            contrast_factor = random.uniform(contrast[0], contrast[1])
            transforms.append(Lambda(lambda img: F.adjust_contrast(img, contrast_factor)))

        if saturation is not None:
            saturation_factor = random.uniform(saturation[0], saturation[1])
            transforms.append(Lambda(lambda img: F.adjust_saturation(img, saturation_factor)))

        if hue is not None:
            hue_factor = random.uniform(hue[0], hue[1])
            transforms.append(Lambda(lambda img: F.adjust_hue(img, hue_factor)))

        if gamma is not None:
            gamma_factor = random.uniform(gamma[0], gamma[1])
            transforms.append(Lambda(lambda img: F.adjust_gamma(img, gamma_factor)))

        random.shuffle(transforms)
        transform = Compose(transforms)

        return transform

    def forward(self, img):
        """
        Args:
            img (PIL Image or Tensor): Input image.

        Returns:
            PIL Image or Tensor: Color jittered image.
        """
        fn_idx = torch.randperm(5)
        for fn_id in fn_idx:
            if fn_id == 0 and self.brightness is not None:
                brightness = self.brightness
                brightness_factor = torch.tensor(1.0).uniform_(brightness[0], brightness[1]).item()
                img = F.adjust_brightness(img, brightness_factor)

            if fn_id == 1 and self.contrast is not None:
                contrast = self.contrast
                contrast_factor = torch.tensor(1.0).uniform_(contrast[0], contrast[1]).item()
                img = F.adjust_contrast(img, contrast_factor)

            if fn_id == 2 and self.saturation is not None:
                saturation = self.saturation
                saturation_factor = torch.tensor(1.0).uniform_(saturation[0], saturation[1]).item()
                img = F.adjust_saturation(img, saturation_factor)

            if fn_id == 3 and self.hue is not None:
                hue = self.hue
                hue_factor = torch.tensor(1.0).uniform_(hue[0], hue[1]).item()
                img = F.adjust_hue(img, hue_factor)

            if fn_id == 4 and self.gamma is not None:
                gamma = self.gamma
                gamma_factor = torch.tensor(1.0).uniform_(gamma[0], gamma[1]).item()
                img = img.clamp(1e-8, 1.0)  # to fix Nan values in gradients, which happens when applying gamma
                                            # after contrast
                img = F.adjust_gamma(img, gamma_factor)

        return img

    def __repr__(self):
        format_string = self.__class__.__name__ + '('
        format_string += 'brightness={0}'.format(self.brightness)
        format_string += ', contrast={0}'.format(self.contrast)
        format_string += ', saturation={0}'.format(self.saturation)
        format_string += ', hue={0})'.format(self.hue)
        format_string += ', gamma={0})'.format(self.gamma)
        return format_string


# ─────────────────────────────── imagenet/cotta.py ───────────────────────────────
def get_tta_transforms(gaussian_std: float=0.005, soft=False, clip_inputs=False):
    img_shape = (224, 224, 3)
    n_pixels = img_shape[0]

    clip_min, clip_max = 0.0, 1.0

    p_hflip = 0.5

    tta_transforms = transforms.Compose([
        Clip(0.0, 1.0),
        ColorJitterPro(
            brightness=[0.8, 1.2] if soft else [0.6, 1.4],
            contrast=[0.85, 1.15] if soft else [0.7, 1.3],
            saturation=[0.75, 1.25] if soft else [0.5, 1.5],
            hue=[-0.03, 0.03] if soft else [-0.06, 0.06],
            gamma=[0.85, 1.15] if soft else [0.7, 1.3]
        ),
        transforms.Pad(padding=int(n_pixels / 2), padding_mode='edge'),
        transforms.RandomAffine(
            degrees=[-8, 8] if soft else [-15, 15],
            translate=(1/16, 1/16),
            scale=(0.95, 1.05) if soft else (0.9, 1.1),
            shear=None,
            interpolation=InterpolationMode.BILINEAR,      # official: resample=PIL.Image.BILINEAR
            fill=0                                         # official: fillcolor=None
        ),
        transforms.GaussianBlur(kernel_size=5, sigma=[0.001, 0.25] if soft else [0.001, 0.5]),
        transforms.CenterCrop(size=n_pixels),
        transforms.RandomHorizontalFlip(p=p_hflip),
        GaussianNoise(0, gaussian_std),
        Clip(clip_min, clip_max)
    ])
    return tta_transforms


class _PixelSpace(nn.Module):
    """Apply a transform defined on [0, 1] images to a batch that the loader has already normalized."""
    def __init__(self, transform, mean, std):
        super().__init__()
        self.transform = transform
        self.register_buffer('mean', torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1))
        self.register_buffer('std', torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1))

    def forward(self, x):
        mean, std = self.mean.to(x.device), self.std.to(x.device)
        return (self.transform(x * std + mean) - mean) / std


def update_ema_variables(ema_model, model, alpha_teacher):#, iteration):
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data[:] = alpha_teacher * ema_param[:].data[:] + (1 - alpha_teacher) * param[:].data[:]
    return ema_model


class CoTTA(nn.Module):
    """CoTTA adapts a model by entropy minimization during testing.

    Once tented, a model adapts itself by updating on every forward.
    """
    def __init__(self, model, optimizer, mt_alpha, rst_prob, aug_threshold, num_aug, steps=1, episodic=False,
                 mixtta_args=None):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        assert steps > 0, "cotta requires >= 1 step(s) to forward and update"
        self.episodic = episodic
        self.mt_alpha = mt_alpha
        self.rst_prob = rst_prob
        self.aug_threshold = aug_threshold
        self.num_aug = num_aug
        self.mixtta_args = mixtta_args            # MixTTA plug-in: the args namespace (eta, ...) when it is on, else None
        self.mixtta_layer_names = get_mixtta_layer_names(self.model) if mixtta_args is not None else None
        self.restore_names = ['weight', 'bias'] + (list(MIXTTA_PARAM_NAMES) if mixtta_args is not None else [])

        self.model_state, self.optimizer_state, self.model_ema, self.model_anchor = \
            copy_model_and_optimizer(self.model, self.optimizer)
        self.transform = _PixelSpace(get_tta_transforms(), _loader_normalize.mean, _loader_normalize.std)
        # WCW / NEO plug-in (deepcopy also copies the head pre-hook): the teacher shares the student's hook object,
        # and the anchor — the source model of Eq. 4 — carries none.
        head_of = lambda m: m.head if hasattr(m, 'head') else m.fc
        plugin_hooks = [hook for hook in head_of(self.model)._forward_pre_hooks.values() if isinstance(hook, WCW.WCW)]
        for hook_id, hook in list(head_of(self.model_ema)._forward_pre_hooks.items()):
            if isinstance(hook, WCW.WCW):
                head_of(self.model_ema)._forward_pre_hooks[hook_id] = plugin_hooks[0]
        for hook_id, hook in list(head_of(self.model_anchor)._forward_pre_hooks.items()):
            if isinstance(hook, WCW.WCW):
                del head_of(self.model_anchor)._forward_pre_hooks[hook_id]

    def forward(self, x):
        if self.episodic:
            self.reset()

        for _ in range(self.steps):
            outputs = self.forward_and_adapt(x, self.model, self.optimizer)

        return outputs

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer,
                                 self.model_state, self.optimizer_state)
        # use this line if you want to reset the teacher model as well. Maybe you also
        # want to del self.model_ema first to save gpu memory.
        self.model_state, self.optimizer_state, self.model_ema, self.model_anchor = \
            copy_model_and_optimizer(self.model, self.optimizer)

    @torch.enable_grad()  # ensure grads in possible no grad context for testing
    def forward_and_adapt(self, x, model, optimizer):
        if self.mixtta_args is not None:
            set_record_feature(self.model, record_feature=True)     # MixTTA: LoRA features of the student forward
        with WCW.skip_stats():                # plug-in statistics: accumulated at the teacher forward below only
            outputs = self.model(x)
        self.model_ema.train()
        # Teacher Prediction
        anchor_prob = torch.nn.functional.softmax(self.model_anchor(x), dim=1).max(1)[0]
        standard_ema = self.model_ema(x)
        # Augmentation-averaged Prediction
        N = self.num_aug
        outputs_emas = []
        to_aug = anchor_prob.mean(0)<self.aug_threshold
        if to_aug:
            for i in range(N):
                with WCW.skip_stats():        # augmented views are not test-stream samples
                    outputs_  = self.model_ema(self.transform(x)).detach()
                outputs_emas.append(outputs_)
        # Threshold choice discussed in supplementary
        if to_aug:
            outputs_ema = torch.stack(outputs_emas).mean(0)
        else:
            outputs_ema = standard_ema
        # Augmentation-averaged Prediction
        # Student update
        loss = (softmax_entropy(outputs, outputs_ema.detach())).mean(0)
        loss.backward()
        if self.mixtta_args is not None:
            if self.mixtta_args.eta > 0:      # MixTTA: spectral projection of the LoRA gradients before the step
                spectral_projection(self.model, optimizer, self.mixtta_args, self.mixtta_layer_names)
            clear_feature_record(self.model)
            clear_logging_stats(self.model)   # diagnostic accumulators of the LoRA modules (no effect on adaptation)
        optimizer.step()
        optimizer.zero_grad()
        # Teacher update
        self.model_ema = update_ema_variables(ema_model = self.model_ema, model = self.model, alpha_teacher=self.mt_alpha)
        # Stochastic restore
        if True:
            for nm, m  in self.model.named_modules():
                for npp, p in m.named_parameters():
                    if npp in self.restore_names and p.requires_grad:
                        mask = (torch.rand(p.shape)<self.rst_prob).float().cuda()
                        with torch.no_grad():
                            p.data = self.model_state[f"{nm}.{npp}"] * mask + p * (1.-mask)
        return outputs_ema


@torch.jit.script
def softmax_entropy(x, x_ema):# -> torch.Tensor:
    """Entropy of softmax distribution from logits."""
    return -0.5*(x_ema.softmax(1) * x.log_softmax(1)).sum(1)-0.5*(x.softmax(1) * x_ema.log_softmax(1)).sum(1)


def collect_params(model, extra_names=()):
    """Collect all trainable parameters.

    Walk the model's modules and collect all parameters.
    Return the parameters and their names.

    Note: other choices of parameterization are possible!
    (extra_names: the MixTTA parameter names when that plug-in is on; empty = the official rule.)
    """
    params = []
    names = []
    for nm, m in model.named_modules():
        if True:#isinstance(m, nn.BatchNorm2d): collect all
            for np, p in m.named_parameters():
                if np in ['weight', 'bias'] + list(extra_names) and p.requires_grad:
                    params.append(p)
                    names.append(f"{nm}.{np}")
    return params, names


def copy_model_and_optimizer(model, optimizer):
    """Copy the model and optimizer states for resetting after adaptation."""
    model_state = deepcopy(model.state_dict())
    model_anchor = deepcopy(model)
    optimizer_state = deepcopy(optimizer.state_dict())
    ema_model = deepcopy(model)
    for param in ema_model.parameters():
        param.detach_()
    return model_state, optimizer_state, ema_model, model_anchor


def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
    """Restore the model and optimizer states from copies."""
    model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(optimizer_state)


def configure_model(model):
    """Configure model for use with tent."""
    # train mode, because tent optimizes the model to minimize entropy
    model.train()
    # disable grad, to (re-)enable only what we update
    model.requires_grad_(False)
    # enable all trainable
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.requires_grad_(True)
            # force use of batch stats in train and eval modes
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None
        else:
            m.requires_grad_(True)
    return model


# ─────────────────────────────── imagenet/imagenetc.py ───────────────────────────────
def setup_optimizer(params, lr):
    """SGD branch of the official setup_optimizer (cfg.OPTIM.METHOD = SGD for ImageNet)."""
    return optim.SGD(params,
               lr=lr,
               momentum=0.9,
               dampening=0,
               weight_decay=WD,
               nesterov=True)


def setup_cotta(args, model, logger=None):
    """Official setup_cotta: configure the model, collect the parameters, build the optimizer and wrap the model.
    The hyper-parameters come from main.py get_args() (group "CoTTA")."""
    lr = args.cotta_lr_vit if args.model == 'vitbase_timm' else args.cotta_lr_resnet
    model = configure_model(model)
    mixtta_on = bool(getattr(args, 'plugin_mixtta', False))
    if mixtta_on:                             # attach the LoRA-FC modules to the student before any copy is made
        model, _unused_optimizer = get_mixtta_model_optim(model, args)
    params, param_names = collect_params(model, MIXTTA_PARAM_NAMES if mixtta_on else ())
    optimizer = setup_optimizer(params, lr)
    cotta_model = CoTTA(model, optimizer,
                           mt_alpha=args.cotta_teacher_momentum,
                           rst_prob=args.cotta_restore_probability,
                           aug_threshold=args.cotta_augmentation_threshold,
                           num_aug=args.cotta_num_augmentations,
                           steps=STEPS,
                           episodic=EPISODIC,
                           mixtta_args=args if mixtta_on else None)
    if logger is not None:
        logger.info(f"CoTTA: {len(param_names)} parameter tensors ({sum(p.numel() for p in params)} elements) | {optimizer.__class__.__name__} "
                    f"lr={lr} momentum=0.9 nesterov wd={WD} | alpha={args.cotta_teacher_momentum} restore_p={args.cotta_restore_probability} "
                    f"p_th={args.cotta_augmentation_threshold} N={args.cotta_num_augmentations}")
    return cotta_model
