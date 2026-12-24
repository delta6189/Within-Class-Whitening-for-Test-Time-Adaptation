"""main.py — one process = one (backbone, scenario, method + plug-ins, seed) run of the paper's experiments.

Built on the Tent / EATA / SAR / DeYO / ReCAP reference code. The adaptation methods live in method/{tent,eata,sar,
deyo,recap}.py; the plug-ins are switched by flags and attached here for every method:
    WCW    --plugin_wcw 1                               (method/WCW.py, forward pre-hook on the classifier head)
    NEO    --plugin_wcw 1 --wcw_transform center_only --wcw_warmup_batches 0 --wcw_refresh_period 1 --wcw_gamma 0
    TCA    --plugin_tca 1                               (method/TCA.py, post-hoc per corruption, official code)
    MixTTA --plugin_mixtta 1                            (method/mixtta.py inside the method files; target layers = the
                                                         released repository's per-backbone defaults unless overridden)
Every baseline / plug-in hyper-parameter is an argparse default equal to the value of its released repository (paper
Table 12); the runner exp_run.sh passes only the method / scenario / WCW flags.
Names: the arguments and variables inherited from the released baseline repositories keep their original names
(--exp_type bs1 | mix_shifts, --e_margin, --plpd_threshold, --if_shuffle, ...: the baseline files read them by these
names); everything added by this repository is spelled out.
Scenarios: --exp_type normal | label_shifts | bs1 | mix_shifts on ImageNet-C (--target_dataset imagenet_c, the default);
--target_dataset imagenet_r | imagenet_sketch | domainnet_<domain> (normal only; a DomainNet-126 target loads the
DomainNet-126 source model of the architecture --model, trained on --domainnet_source); --continual 1 (15 corruptions in
order, nothing reset at a domain boundary). Output: per-corruption accuracy lines "acc1s are [...]" in the log, optional
--results_dir json per corruption (resume unit).
"""
import os
import sys
import time
import argparse
import json
import random
import math

import numpy as np
import torch
import timm
from torchvision.datasets import ImageFolder as _ImageFolder

from dataset.selectedRotateImageFolder import prepare_test_data, te_transforms
from utils.utils import get_logger
from utils.cli_utils import AverageMeter, ProgressMeter, accuracy
from method import tent, eata, sar, deyo, recap, WCW
from method.sam import SAM

CORRUPTIONS = ['gaussian_noise', 'shot_noise', 'impulse_noise', 'defocus_blur', 'glass_blur', 'motion_blur', 'zoom_blur',
               'snow', 'frost', 'fog', 'brightness', 'contrast', 'elastic_transform', 'pixelate', 'jpeg_compression']
METHODS = ['no_adapt', 'tent', 'eata', 'sar', 'deyo', 'recap']


def str2bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    if value.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')


def get_args():
    parser = argparse.ArgumentParser(description='Within-Class Whitening for TTA — experiments')

    # ── data / run ──────────────────────────────────────────────────────────
    group = parser.add_argument_group('data / run')
    group.add_argument('--data', required=True, help='clean ImageNet validation set, EATA Fisher matrix (exp_run.sh: IMAGENET_VAL_DIR)')
    group.add_argument('--data_corruption', required=True, help='ImageNet-C root: <root>/{corruption}/{level}/ (exp_run.sh: IMAGENET_C_DIR)')
    group.add_argument('--imagenet_variants_root', required=True, type=str, help='parent of ImageNet_R / ImageNet_Sketch (exp_run.sh: IMAGENET_VARIANTS_ROOT)')
    group.add_argument('--output', default='./exps', help='log directory of this run')
    group.add_argument('--results_dir', default='', type=str, help='if set, one json per corruption (resume unit: existing json = skip)')
    group.add_argument('--gpu', default=0, type=int, help='GPU id (use with CUDA_VISIBLE_DEVICES)')
    group.add_argument('--workers', default=8, type=int, help='DataLoader workers')
    group.add_argument('--seed', default=2023, type=int, help='seed: DataLoader order and the model/torch RNG')
    group.add_argument('--max_batches', default=0, type=int, help='stop each corruption after this many batches (0 = full stream; smoke tests)')

    # ── scenario ────────────────────────────────────────────────────────────
    group = parser.add_argument_group('scenario')
    group.add_argument('--exp_type', default='normal', type=str, choices=['normal', 'label_shifts', 'bs1', 'mix_shifts'],
                       help='normal = mild (reset per corruption) | label_shifts (online imbalanced order, dataset/*_ir_*.npy) | bs1 (batch size 1) | mix_shifts (one shuffled stream of all corruptions)')
    group.add_argument('--corruption_mode', default='all', type=str, help='all | one corruption name')
    group.add_argument('--level', default=5, type=int, help='ImageNet-C severity')
    group.add_argument('--imbalance_ratio', default=500000, type=float, help='label_shifts: imbalance ratio of the pre-generated sample order')
    group.add_argument('--target_dataset', default='imagenet_c', type=str,
                       choices=['imagenet_c', 'imagenet_r', 'imagenet_sketch',
                                'domainnet_real', 'domainnet_sketch', 'domainnet_clipart', 'domainnet_painting'],
                       help='imagenet_c = the --exp_type scenarios on ImageNet-C | --exp_type normal only: ImageNet-R (accuracy over '
                            'its 200 classes), ImageNet-Sketch, DomainNet-126 target domain (the source model is then the DomainNet-126 '
                            'model of --domainnet_source, 126 classes)')
    group.add_argument('--continual', default=False, type=str2bool, help='continual TTA: adapt through the corruptions in order without any reset (model, optimizer, method state, plug-in statistics)')
    group.add_argument('--test_batch_size', default=64, type=int, help='batch size (bs1 sets 1)')
    group.add_argument('--if_shuffle', default=True, type=str2bool, help='shuffle the stream (label_shifts sets False)')

    # ── backbone / method ───────────────────────────────────────────────────
    group = parser.add_argument_group('backbone / method')
    group.add_argument('--model', default='vitbase_timm', type=str, choices=['vitbase_timm', 'resnet50_gn_timm'],
                       help='architecture: ViT-B/16 | ResNet-50 GN. Checkpoint: the ImageNet model (timm '
                            'vit_base_patch16_224.augreg_in21k_ft_in1k | models/resnet50_gn_a1h2-8fe6c4d0.pth), '
                            'or, for --target_dataset domainnet_<domain>, the DomainNet-126 source model of --domainnet_source')
    group.add_argument('--method', default='deyo', type=str, help='no_adapt | tent | eata | sar | deyo | recap | cotta')
    group.add_argument('--domainnet_source', default='real', type=str, choices=['real', 'sketch', 'clipart', 'painting'],
                       help='--target_dataset domainnet_<domain>: source domain of the DomainNet-126 source model')
    group.add_argument('--domainnet_checkpoint_dir', default='', type=str,
                       help="directory of the DomainNet-126 source checkpoints (ResNet-50 GN / ViT-B/16 source models, seed 2020); "
                            "required with --target_dataset domainnet_<domain> (exp_run.sh: DOMAINNET_CHECKPOINT_DIR)")
    group.add_argument('--domainnet_root', default='', type=str,
                       help='DomainNet-126 image root: <root>/<domain>/<class>/*.jpg; required with --target_dataset domainnet_<domain> '
                            '(exp_run.sh: DOMAINNET_ROOT)')
    group.add_argument('--domainnet_image_list', default='', type=str,
                       help="image list 'relative/path label' replacing the default list of the target domain "
                            "(e.g. the source-domain test split, to verify a source model)")
    group.add_argument('--lr_multiplier', default=1.0, type=float, help='learning-rate multiplier; 0 = frozen backbone (plug-ins alone)')

    # ── EATA (Niu et al., ICML 2022) ───────────────────────────────────────
    group = parser.add_argument_group('EATA')
    group.add_argument('--fisher_size', default=2000, type=int, help='number of clean samples for the Fisher matrix')
    group.add_argument('--fisher_alpha', default=2000., type=float, help='weight of the anti-forgetting regularizer, Eqn. (8)')
    group.add_argument('--e_margin', default=0.40, type=float, help='entropy margin E_0 (x ln C), Eqn. (3)')
    group.add_argument('--d_margin', default=0.05, type=float, help='epsilon of the redundancy filter, Eqn. (5)')

    # ── SAR (Niu et al., ICLR 2023) ────────────────────────────────────────
    group = parser.add_argument_group('SAR')
    group.add_argument('--sar_margin_e0', default=0.4, type=float, help='reliable-sample entropy threshold E_0 (x ln C), Eqn. (2)')

    # ── DeYO (Lee et al., ICLR 2024) ───────────────────────────────────────
    group = parser.add_argument_group('DeYO')
    group.add_argument('--deyo_margin', default=0.5, type=float, help='entropy filter threshold (x ln C)')
    group.add_argument('--deyo_margin_e0', default=0.4, type=float, help='entropy margin Ent_0 of the sample weighting (x ln C), Eqn. (10)')
    group.add_argument('--plpd_threshold', default=0.2, type=float, help='PLPD filter threshold (also used by ReCAP)')
    group.add_argument('--aug_type', default='patch', type=str, choices=['patch', 'pixel', 'occ'], help='object-destructive view for PLPD')
    group.add_argument('--patch_len', default=4, type=int, help='patches per row/column of the patch-shuffle view')
    group.add_argument('--occlusion_size', default=112, type=int)
    group.add_argument('--row_start', default=56, type=int)
    group.add_argument('--column_start', default=56, type=int)
    group.add_argument('--filter_ent', default=1, type=int)
    group.add_argument('--filter_plpd', default=1, type=int)
    group.add_argument('--reweight_ent', default=1, type=int)
    group.add_argument('--reweight_plpd', default=1, type=int)

    # ── ReCAP (ICML 2025) ─────────────────────────────────────────────────
    group = parser.add_argument_group('ReCAP')
    group.add_argument('--recap_source_variance', default='', type=str,
                       help="file with the per-dimension source variance of the classifier input (D,); '' = utils/cov_{model}.npy for the "
                            "ImageNet models, utils/cov_{model}_domainnet126_{source}[_bottleneck256].npy for DomainNet-126 targets")
    group.add_argument('--weight_reg', default=0.5, type=float, help='trade-off lambda between L_RE and L_RI, Eqn. (9)')
    group.add_argument('--weight_tau', default=1.2, type=float, help='region scale tau, Eqn. (4)')

    # ── TCA (You et al., ICML 2025; method/TCA.py, official code) ─────────
    group = parser.add_argument_group('TCA')
    group.add_argument('--plugin_tca', default=0, type=int, help='1 = collect the head inputs/logits of the corruption and apply the post-hoc LinearTCA correction at its end (transductive, as the official script)')
    group.add_argument('--tca_filter_k', default=100, type=int, help='filter_K of the official code')
    group.add_argument('--tca_num_iterations', default=20, type=int, help='W_num_iterations of the official code')
    group.add_argument('--tca_lr', default=1e-3, type=float, help='W_lr of the official code')

    # ── MixTTA (method/mixtta.py, official code, inside the method files) ──
    group = parser.add_argument_group('MixTTA')
    group.add_argument('--plugin_mixtta', default=False, type=str2bool, help='1 = LoRA-FC adapters on the target norm layers + spectral/decoupling projection')
    group.add_argument('--layer_type', default='LoRAFC', type=str, help='FC | LoRAFC')
    group.add_argument('--r', default=4, type=int, help='LoRA rank')
    group.add_argument('--alpha', default=4, type=int, help='LoRA scaling alpha')
    group.add_argument('--eta', default=0.9, type=float, help='spectral projection strength (0-1)')
    group.add_argument('--decouple_proj', default=True, type=str2bool, help='decoupling projection on B')
    group.add_argument('--init_type', default='xavier', type=str, help='A init: xavier | kaiming | orthogonal')
    group.add_argument('--lr_coeff', default=1, type=float, help='coefficient of the base learning rate (mix_shifts)')
    # target layers: default (None) = the released MixTTA run_exp.sh per-backbone lists, resolved in main() —
    #   ViT: tent blocks 0-4 / layer 0 / norms 1 2, MixTTA blocks 0-4 / layer 0 / norm 2;
    #   RN50-GN: tent blocks 0-3 / layers 0-5 / norms 1-4, MixTTA blocks 0-2 / layers 0-5 / norms 1 2 3
    group.add_argument('--tent_target_blocks', type=int, nargs='+', help='blocks whose norm affine params are adapted (default: released per-backbone list)')
    group.add_argument('--tent_target_layers', type=int, nargs='+')
    group.add_argument('--tent_target_norms', type=int, nargs='+')
    group.add_argument('--mixtta_target_blocks', type=int, nargs='+', help='blocks whose norm layers receive LoRA-FC adapters (default: released per-backbone list)')
    group.add_argument('--mixtta_target_layers', type=int, nargs='+')
    group.add_argument('--mixtta_target_norms', type=int, nargs='+')

    # ── CoTTA (Wang et al., CVPR 2022; method/CoTTA.py, official ImageNet settings) ──
    group = parser.add_argument_group('CoTTA')
    group.add_argument('--cotta_lr_resnet', default=0.01, type=float, help='SGD learning rate for ResNet-50 (official ImageNet value; momentum 0.9, Nesterov, no weight decay)')
    group.add_argument('--cotta_lr_vit', default=0.002, type=float, help='SGD learning rate for ViT-B/16 (the CoTTA paper has no ViT setting)')
    group.add_argument('--cotta_teacher_momentum', default=0.999, type=float, help='momentum alpha of the weight-averaged teacher, Eqn. (2)')
    group.add_argument('--cotta_restore_probability', default=0.001, type=float, help='stochastic restoration probability p, Eqn. (7)')
    group.add_argument('--cotta_augmentation_threshold', default=0.1, type=float, help='confidence threshold p_th, Eqn. (4): augmentation-averaged pseudo-labels when the mean source-model confidence of the batch is below it')
    group.add_argument('--cotta_num_augmentations', default=32, type=int, help='number of augmentations N, Eqn. (3)')

    # ── WCW (method/WCW.py) ────────────────────────────────────────────────
    group = parser.add_argument_group('WCW')
    group.add_argument('--plugin_wcw', default=0, type=int, help="1 = attach the WCW hook (z' = gamma T (z - mu), T = (Sigma_within + epsilon I)^{-1/2}), 0 = off")
    group.add_argument('--wcw_warmup_batches', default=24, type=int, help='identity for the first this-many batches (and until N >= wcw_min_samples_per_dim * D)')
    group.add_argument('--wcw_min_samples_per_dim', default=2.0, type=float, help='the transform stays the identity until N >= this * D (2 = the paper, App. C)')
    group.add_argument('--wcw_refresh_period', default=10, type=int, help='refresh the transform every this-many batches')
    group.add_argument('--wcw_shrinkage', default=0.01, type=float, help='regularizer epsilon = shrinkage * mean eigenvalue of Sigma_within (App. C)')
    group.add_argument('--wcw_transform', default='whiten', type=str, choices=['whiten', 'center_only'], help="whiten = WCW | center_only = NEO (T = I, running-mean removal only; use --wcw_warmup_batches 0 --wcw_refresh_period 1)")
    group.add_argument('--wcw_decay', default=1.0, type=float, help='per-batch decay rho of all statistics incl. the counts, N <- rho N + n etc.: 1 = cumulative statistics of Eq. 6-7 (the paper); '
                            '0.99 = WCW-Continual; with --wcw_transform center_only, 0.9 = NEO-Continual')
    group.add_argument('--wcw_gamma', default=1, type=int, help='1 = apply the scale gamma (paper); 0 = none (with --wcw_transform center_only = the official NEO, whose Algorithm 1 has no rescaling)')
    group.add_argument('--wcw_official_neo_continual', default=0, type=int, choices=[0, 1],
                       help='--wcw_transform center_only with --wcw_decay rho < 1 only: 1 = the official NEO-Continual mean, mu <- rho mu + (1 - rho) * batch mean '
                            'from mu = 0 (no bias correction, every batch weighted equally); 0 = the normalised EMA of --wcw_decay (default)')

    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def top1_top5_accuracy(output, target, args):
    """top1/top5 as accuracy() returns ([top1], [top5]); ImageNet-R: accuracy over its 200 classes (args._class_mask)."""
    class_mask = getattr(args, '_class_mask', None)
    if class_mask is not None:
        predictions = output[:, class_mask].argmax(1)
        masked_accuracy = (predictions == target).float().mean().mul_(100.0)
        return [masked_accuracy], [masked_accuracy]
    return accuracy(output, target, topk=(1, 5))


def build_target_dataset_loader(args):
    """ImageNet-R (200-class mask), ImageNet-Sketch (1000 classes), DomainNet-126 target loader."""
    from dataset.imagenet_subsets import IMAGENET_R_MASK
    if args.target_dataset == 'imagenet_r':
        root = f'{args.imagenet_variants_root}/ImageNet_R'; mask = np.where(np.array(IMAGENET_R_MASK))[0]
    elif args.target_dataset == 'imagenet_sketch':
        root = f'{args.imagenet_variants_root}/ImageNet_Sketch'; mask = None
    elif args.target_dataset.startswith('domainnet_'):               # DomainNet-126 (AdaContrast lists, 126 classes, whole domain)
        target_dataset = _DomainNetList(args.target_dataset.split('_', 1)[1], root=args.domainnet_root, list_path=args.domainnet_image_list); mask = None
    else:
        raise NotImplementedError(args.target_dataset)
    if not args.target_dataset.startswith('domainnet_'):
        target_dataset = _ImageFolder(root, transform=te_transforms)
    loader = torch.utils.data.DataLoader(target_dataset, batch_size=args.test_batch_size, shuffle=args.if_shuffle,
                                         num_workers=args.workers, pin_memory=True)
    mask_tensor = torch.as_tensor(mask, dtype=torch.long).cuda() if mask is not None else None
    return target_dataset, loader, mask_tensor


class _DomainNetList(torch.utils.data.Dataset):
    """DomainNet-126 target domain from the image lists dataset/domainnet126/<domain>_list.txt ('path label'; the lists of
    the AdaContrast protocol, whole domain), or from `list_path`. Test transform = the one our source models were trained
    with: Resize(256) + CenterCrop(224)."""
    def __init__(self, domain, root, list_path=''):
        assert root, '--domainnet_root is required for DomainNet-126 (exp_run.sh: DOMAINNET_ROOT)'
        from PIL import Image
        from torchvision import transforms
        repo_root = os.path.dirname(os.path.abspath(__file__))
        list_path = list_path or os.path.join(repo_root, 'dataset', 'domainnet126', f'{domain}_list.txt')
        self.items = [(os.path.join(root, line.split()[0]), int(line.split()[1])) for line in open(list_path) if line.strip()]
        self.loader = lambda path: Image.open(path).convert('RGB')
        self.transform = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                                             transforms.ToTensor(),
                                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]
        return self.transform(self.loader(path)), label


DOMAINNET_BOTTLENECK_DIM = 256                                    # ResNet-50 GN DomainNet-126 source model: linear bottleneck before the classifier


def build_domainnet_source_model(args):
    """DomainNet-126 source model (126 classes) of the architecture --model, trained on the domain --domainnet_source
    (seed 2020): ResNet-50 GN with a linear bottleneck before the classifier, ViT-B/16 with the plain linear head."""
    assert args.domainnet_checkpoint_dir, '--domainnet_checkpoint_dir is required for DomainNet-126 (exp_run.sh: DOMAINNET_CHECKPOINT_DIR)'
    checkpoint_dir = args.domainnet_checkpoint_dir
    if args.model == 'resnet50_gn_timm':
        # linear bottleneck before the classifier (no normalization, no activation; the usual DomainNet-126 source
        # architecture of SHOT / AdaContrast without their BatchNorm):
        #   pooled feature (2048) -> global_pool.1 = Linear(2048, 256) -> fc = Linear(256, 126).
        # `fc` stays the classifier, so the plug-ins act on its input, the 256-dimensional bottleneck output.
        net = timm.create_model('resnet50_gn', pretrained=False, num_classes=126)
        net.global_pool = torch.nn.Sequential(net.global_pool, torch.nn.Linear(net.num_features, DOMAINNET_BOTTLENECK_DIM))
        net.fc = torch.nn.Linear(DOMAINNET_BOTTLENECK_DIM, 126)
        checkpoint_name = f'best_domainnet126_{args.domainnet_source}_2020_resnet50_gn_timm_pretrained_bottleneck{DOMAINNET_BOTTLENECK_DIM}.pth'
    elif args.model == 'vitbase_timm':
        net = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=126)
        checkpoint_name = f'best_domainnet126_{args.domainnet_source}_2020_vitbase_timm_in21k.pth'
    else:
        raise NotImplementedError(f'no DomainNet-126 source model for {args.model}')
    checkpoint = torch.load(os.path.join(checkpoint_dir, checkpoint_name), map_location='cpu')
    net.load_state_dict(checkpoint['state_dict'])
    print(f"[domainnet] {args.model} source={args.domainnet_source} best epoch {checkpoint['epoch']} source-test acc {checkpoint['best_acc']:.2f}")
    return net


def build_model(args, batch_size):
    """Source model and the method learning rate (SAR/DeYO conventions; bs1 doubles it below). --model names the
    architecture; the checkpoint is the ImageNet model, or the DomainNet-126 source model when the target is a
    DomainNet-126 domain. The learning-rate rule depends on the architecture only."""
    domainnet = args.target_dataset.startswith('domainnet_')
    if args.model == 'resnet50_gn_timm':
        if domainnet:
            net = build_domainnet_source_model(args)
        else:
            checkpoint = torch.load('./models/resnet50_gn_a1h2-8fe6c4d0.pth')
            net = timm.create_model('resnet50_gn', pretrained=False)
            net.load_state_dict(checkpoint)
        lr = ((0.00025 / 64) * batch_size * 2 if batch_size < 32 else 0.00025) * float(args.lr_multiplier)
    elif args.model == 'vitbase_timm':
        if domainnet:
            net = build_domainnet_source_model(args)
        else:
            net = timm.create_model('vit_base_patch16_224.augreg_in21k_ft_in1k', pretrained=True)
        lr = (0.001 / 64) * batch_size * float(args.lr_multiplier)
    else:
        raise NotImplementedError(args.model)
    print('Model created successfully!')
    return net.cuda(), lr


def classifier_head_of(adapt_model):
    module = adapt_model.model if hasattr(adapt_model, 'model') else adapt_model
    if hasattr(adapt_model, 'model_ema'):                         # CoTTA: the online prediction comes from the teacher
        module = adapt_model.model_ema
    for attribute_name in ('module', 'model'):
        if hasattr(module, attribute_name):
            module = getattr(module, attribute_name)
    return module.head if hasattr(module, 'head') else module.fc


class HeadInputCapture:
    """Pre-hook on the classifier head capturing the input of the FIRST forward of each batch (the prediction
    forward; the auxiliary PLPD / SAM forwards are ignored). Used by --plugin_tca."""
    def __init__(self, head):
        self.captured = None
        self.handle = head.register_forward_pre_hook(self._capture)

    def _capture(self, module, inputs):
        if self.captured is None:
            features = inputs[0].detach()
            # .contiguous(): the timm ViT head input is a non-contiguous view of the (B,197,768) token tensor
            # .clone(contiguous): a fresh storage. .contiguous() alone returns the SAME view at batch size 1 (a size-1 axis is
            # ignored by the contiguity check), which keeps the whole (1,197,768) token tensor alive per step: ~30 GB per
            # corruption at batch size 1. At batch 64 the view is non-contiguous and was copied anyway.
            self.captured = features.clone(memory_format=torch.contiguous_format)

    def take(self):
        captured, self.captured = self.captured, None
        return captured

    def remove(self):
        self.handle.remove()


def tca_correct(args, head, embedding_batches, logit_batches, target_batches, logger, top1_uncorrected):
    """Post-hoc LinearTCA (official implementation, method/TCA.py) on the whole corruption, as in the official script."""
    from method.TCA import TCA as _TCA
    import types
    embeddings = torch.cat(embedding_batches).float()
    logits = torch.cat(logit_batches).float()
    targets = torch.cat(target_batches)
    num_classes = logits.shape[1]
    class_mask = getattr(args, '_class_mask', None)
    class_counts = torch.bincount(targets, minlength=(len(class_mask) if class_mask is not None else num_classes)).float()
    # the official code normalizes by class 0
    denominator = class_counts[0] if class_counts[0] > 0 else class_counts[class_counts > 0].mean()
    stream_proportions = class_counts / denominator
    if class_mask is not None:                                    # ImageNet-R: stream labels -> model output space
        class_proportions = torch.zeros(num_classes)
        class_proportions[torch.as_tensor(class_mask)] = stream_proportions
    else:
        class_proportions = stream_proportions
    corrected_logits = _TCA(types.SimpleNamespace(classifier=head), filter_K=args.tca_filter_k,
                            W_num_iterations=args.tca_num_iterations, W_lr=args.tca_lr
                            ).calculate(num_classes, embeddings, logits, class_proportions.to(embeddings.device))
    device = class_mask.device if torch.is_tensor(class_mask) else torch.device('cpu')
    top1, top5 = top1_top5_accuracy(corrected_logits.to(device), targets.to(device), args)
    logger.info(f"[TCA] post-hoc on {embeddings.shape[0]} samples (filter_K={args.tca_filter_k}, iters={args.tca_num_iterations}, lr={args.tca_lr}): "
                f"top1 {float(top1[0]):.2f} (uncorrected {top1_uncorrected:.2f})")
    return float(top1[0]), float(top5[0])


def run_stream(val_loader, adapt_model, step, args, logger, eval_mode):
    """One corruption stream. `step(images, target, i)` returns the online logits. eval_mode: the no-gradient
    evaluation loop of no_adapt / Tent / EATA (their wrappers enable gradients themselves); SAR / DeYO / ReCAP
    run their own gradient loop."""
    batch_time = AverageMeter('Time', ':6.3f')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')
    progress = ProgressMeter(len(val_loader), [batch_time, top1, top5], prefix='Test: ')
    if eval_mode:
        adapt_model.eval()
    head = classifier_head_of(adapt_model)
    tca_capture = HeadInputCapture(head) if args.plugin_tca else None
    tca_embeddings, tca_logits, tca_targets = [], [], []

    gradient_context = torch.no_grad() if eval_mode else torch.enable_grad()
    end = time.time()
    with gradient_context:
        for batch_index, (images, target) in enumerate(val_loader):
            if args.max_batches > 0 and batch_index >= args.max_batches:
                break
            images = images.cuda(); target = target.cuda()
            output = step(images, target, batch_index)
            if tca_capture is not None:
                tca_embeddings.append(tca_capture.take()); tca_logits.append(output.detach()); tca_targets.append(target.detach().cpu())
            acc1, acc5 = top1_top5_accuracy(output, target, args)
            top1.update(acc1[0], images.size(0))
            top5.update(acc5[0], images.size(0))
            batch_time.update(time.time() - end)
            end = time.time()
            if batch_index % args.print_freq == 0:
                progress.display(batch_index)

    acc1, acc5 = top1.avg, top5.avg
    if tca_capture is not None:
        tca_capture.remove()
        if tca_embeddings:
            acc1, acc5 = tca_correct(args, head, tca_embeddings, tca_logits, tca_targets, logger, top1.avg)
    return float(acc1), float(acc5)


def build_adapt_model(args, net, lr, logger):
    """Method wrapper (optimizer, state) for one stream; the plug-ins are already attached / are injected here."""
    args.lr = lr
    if args.method == 'no_adapt':
        return net
    if args.method == 'tent':
        net = tent.configure_model(net)
        params, names = tent.collect_params(net)
        optimizer = torch.optim.SGD(params, lr, momentum=0.9)
        return tent.Tent(args, net, optimizer)
    if args.method == 'eata':
        # Fisher matrix from `fisher_size` clean ImageNet-val images with pseudo-labels (official EATA recipe)
        saved_corruption = args.corruption
        args.corruption = 'original'
        fisher_dataset, fisher_loader = prepare_test_data(args)
        fisher_dataset.set_dataset_size(args.fisher_size)
        fisher_dataset.switch_mode(True, False)
        params, names = eata.collect_params(net)
        net = eata.configure_model(net)
        ewc_optimizer = torch.optim.SGD(params, 0.001)
        fishers = {}
        train_loss_fn = torch.nn.CrossEntropyLoss().cuda()
        for iter_, (images, targets) in enumerate(fisher_loader, start=1):
            images = images.cuda(); targets = targets.cuda()
            outputs = net(images)
            _, targets = outputs.max(1)
            loss = train_loss_fn(outputs, targets)
            loss.backward()
            for name, param in net.named_parameters():
                if param.grad is not None:
                    if iter_ > 1:
                        fisher = param.grad.data.clone().detach() ** 2 + fishers[name][0]
                    else:
                        fisher = param.grad.data.clone().detach() ** 2
                    if iter_ == len(fisher_loader):
                        fisher = fisher / iter_
                    fishers.update({name: [fisher, param.data.clone().detach()]})
            ewc_optimizer.zero_grad()
        logger.info("compute fisher matrices finished")
        del ewc_optimizer
        args.corruption = saved_corruption
        optimizer = torch.optim.SGD(params, lr, momentum=0.9)
        return eata.EATA(args, net, optimizer, fishers, args.fisher_alpha, e_margin=args.e_margin, d_margin=args.d_margin)
    if args.method == 'sar':
        net = sar.configure_model(net)
        params, names = sar.collect_params(net)
        logger.info(names)
        optimizer = SAM(params, torch.optim.SGD, lr=lr, momentum=0.9)
        return sar.SAR(args, net, optimizer, margin_e0=args.sar_margin_e0)     # --plugin_mixtta: the ctor injects LoRA and rebuilds SAM
    if args.method == 'deyo':
        net = deyo.configure_model(net)
        params, names = deyo.collect_params(net)
        logger.info(names)
        optimizer = torch.optim.SGD(params, lr, momentum=0.9)
        return deyo.DeYO(net, args, optimizer, deyo_margin=args.deyo_margin, margin_e0=args.deyo_margin_e0)
    if args.method == 'recap':
        net = recap.configure_model(net)
        params, names = recap.collect_params(net)
        logger.info(names)
        optimizer = torch.optim.SGD(params, lr, momentum=0.9)
        return recap.ReCAP(net, args, optimizer, margin=args.recap_margin, margin_L0=args.recap_margin_L0,
                           weight_reg=args.weight_reg, reweight_threshold=args.reweight_threshold,
                           sigmas=args.sigmas, batch_size=args.test_batch_size, weight_tau=args.weight_tau)
    if args.method == 'cotta':                                    # CoTTA (CVPR 2022): everything is in method/CoTTA.py
        from method import CoTTA
        return CoTTA.setup_cotta(args, net, logger)
    raise NotImplementedError(args.method)


if __name__ == '__main__':
    args = get_args()
    domainnet = args.target_dataset.startswith('domainnet_')      # DomainNet-126 target: 126-class source model of --domainnet_source
    args.num_class = 126 if domainnet else 1000
    if domainnet:
        assert args.method in ('no_adapt', 'tent', 'sar', 'deyo', 'recap', 'cotta'), 'DomainNet-126: EATA (ImageNet Fisher) is not wired'
    if args.method == 'cotta':                                    # CoTTA is wired by branches only: register the name here
        METHODS.append('cotta')
    assert args.method in METHODS, args.method

    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    torch.cuda.set_device(0)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cudnn.allow_tf32 = False                       # full float32
    torch.backends.cuda.matmul.allow_tf32 = False
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')   # deterministic cuBLAS workspace
    set_seed(args.seed)

    os.makedirs(args.output, exist_ok=True)
    args.logger_name = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime()) + f"-{args.method}-{args.model}-level{args.level}-seed{args.seed}.txt"
    logger = get_logger(name="project", output_directory=args.output, log_name=args.logger_name, debug=False)

    # ── stream(s) ──────────────────────────────────────────────────────────
    if args.corruption_mode == 'all':
        common_corruptions = list(CORRUPTIONS)
    elif args.corruption_mode in CORRUPTIONS:
        common_corruptions = [args.corruption_mode]
    else:
        raise ValueError(f'--corruption_mode {args.corruption_mode}')

    if args.exp_type == 'mix_shifts':                             # one shuffled stream of all corruptions
        from torch.utils.data import ConcatDataset
        datasets = []
        for corruption_name in common_corruptions:
            args.corruption = corruption_name
            logger.info(args.corruption)
            val_dataset, _ = prepare_test_data(args)
            val_dataset.switch_mode(True, False)
            datasets.append(val_dataset)
        mixed_dataset = ConcatDataset(datasets)
        logger.info(f"length of mixed dataset us {len(mixed_dataset)}")
        val_loader = torch.utils.data.DataLoader(mixed_dataset, batch_size=args.test_batch_size, shuffle=args.if_shuffle,
                                                 num_workers=args.workers, pin_memory=True)
        common_corruptions = ['mix_shifts']

    if args.target_dataset != 'imagenet_c':
        assert args.exp_type == 'normal', "--target_dataset other than imagenet_c is only valid under --exp_type normal"
        common_corruptions = [args.target_dataset]

    # ── method hyper-parameters (margins in units of ln C) ─────────────────
    args.e_margin *= math.log(args.num_class)
    args.sar_margin_e0 *= math.log(args.num_class)
    args.deyo_margin *= math.log(args.num_class)
    args.deyo_margin_e0 *= math.log(args.num_class)
    if args.model == 'resnet50_gn_timm':                          # ReCAP per-backbone settings (official)
        args.recap_margin, args.recap_margin_L0, args.reweight_threshold = 0.8, 0.8, 3.0
    else:
        args.recap_margin, args.recap_margin_L0, args.reweight_threshold = 1.0, 1.0, 1.5
    args.recap_margin *= math.log(args.num_class)
    args.recap_margin_L0 *= math.log(args.num_class)
    # ReCAP source statistics (per-dimension variance of the classifier input on in-distribution data, ReCAP Sec. 4.1):
    # the official file of the ImageNet model, or the file built from the held-out source split of the DomainNet-126
    # source model, unless --recap_source_variance names a file.
    if args.method == 'recap':
        variance_file = args.recap_source_variance
        if not variance_file:
            variance_file = f'utils/cov_{args.model}.npy'
            if domainnet:
                suffix = f'_bottleneck{DOMAINNET_BOTTLENECK_DIM}' if args.model == 'resnet50_gn_timm' else ''
                variance_file = f'utils/cov_{args.model}_domainnet126_{args.domainnet_source}{suffix}.npy'
        assert os.path.exists(variance_file), f'ReCAP source variance file not found: {variance_file}'
        args.sigmas = torch.from_numpy(np.load(variance_file))
        print(f'[recap] source variance {variance_file} ({args.sigmas.numel()} dims)', flush=True)
    else:
        args.sigmas = None

    if args.exp_type == 'bs1':
        args.reweight_threshold = 5.0
        args.test_batch_size = 1
        logger.info("modify batch size to 1, for exp of single sample adaptation")

    # MixTTA target layers: the backbone-dependent defaults of the released MixTTA repository (run_exp.sh / README,
    # "Target-layer selection"), used when the flags are not given. All other MixTTA values are the argparse defaults.
    _mixtta_defaults = {
        'vitbase_timm':     dict(tent_target_blocks=[0, 1, 2, 3, 4], tent_target_layers=[0], tent_target_norms=[1, 2],
                                 mixtta_target_blocks=[0, 1, 2, 3, 4], mixtta_target_layers=[0], mixtta_target_norms=[2]),
        'resnet50_gn_timm': dict(tent_target_blocks=[0, 1, 2, 3], tent_target_layers=[0, 1, 2, 3, 4, 5], tent_target_norms=[1, 2, 3, 4],
                                 mixtta_target_blocks=[0, 1, 2], mixtta_target_layers=[0, 1, 2, 3, 4, 5], mixtta_target_norms=[1, 2, 3]),
    }
    for _name, _value in _mixtta_defaults.get(args.model, {}).items():
        if getattr(args, _name) is None:
            setattr(args, _name, _value)
    if args.exp_type == 'label_shifts':
        args.if_shuffle = False
        logger.info("this exp is for label shifts, no need to shuffle the dataloader, use our pre-defined sample order")

    acc1s, acc5s = [], []
    net, adapt_model = None, None
    args._class_mask = None

    for corruption_name in common_corruptions:
        cell_key = f"{args.model}_{args.method}_{args.exp_type}_{args.seed}_{corruption_name}"
        cell_start_time = time.time()
        if args.results_dir and os.path.exists(os.path.join(args.results_dir, cell_key + '.json')):
            logger.info(f"[resume] skip {cell_key}"); continue
        args.corruption = corruption_name
        batch_size = args.test_batch_size
        args.print_freq = (15 * 50000 if corruption_name == 'mix_shifts' else 50000) // 10 // batch_size

        # data
        if args.target_dataset != 'imagenet_c':
            val_dataset, val_loader, args._class_mask = build_target_dataset_loader(args)
        elif corruption_name != 'mix_shifts':
            val_dataset, val_loader = prepare_test_data(args)
            val_dataset.switch_mode(True, False)
        if args.exp_type == 'label_shifts':                       # pre-generated online imbalanced order
            imbalance_ratio = args.imbalance_ratio
            imbalance_ratio_string = str(int(imbalance_ratio)) if imbalance_ratio == int(imbalance_ratio) else str(imbalance_ratio)
            if args.seed == 2024:
                indices_path = f'./dataset/total_100000_ir_{imbalance_ratio_string}_class_order_shuffle_yes.npy'
            else:
                indices_path = f'./dataset/seed{args.seed}_total_100000_ir_{imbalance_ratio_string}_class_order_shuffle_yes.npy'
            logger.info(f"imbalance ratio is {imbalance_ratio}")
            logger.info(f"label_shifts_indices_path is {indices_path}")
            val_dataset.set_specific_subset(np.load(indices_path).astype(int).tolist())

        # model + method wrapper: fresh per corruption, or carried over under --continual
        reuse_previous_wrapper = bool(args.continual) and adapt_model is not None
        if not reuse_previous_wrapper:
            net, lr = build_model(args, batch_size)
            if args.exp_type == 'bs1' and args.method in ('sar', 'deyo', 'recap'):
                lr = 2 * lr
                logger.info(f"double lr for {args.method} under bs=1")
            set_seed(args.seed)
            wcw_handle = WCW.attach(net, args)                     # WCW / NEO plug-in on the head (--plugin_wcw 0: nothing)
            if wcw_handle is not None:
                logger.info(f"WCW plug-in on {args.method}: transform='{args.wcw_transform}' warmup={args.wcw_warmup_batches} "
                            f"period={args.wcw_refresh_period} shrinkage={args.wcw_shrinkage} decay={args.wcw_decay} gamma={args.wcw_gamma}")
            with WCW.skip_stats():                                # EATA's Fisher pass (clean images) must not enter the plug-in statistics
                adapt_model = build_adapt_model(args, net, lr, logger)
        else:
            set_seed(args.seed)
            logger.info(f"[continual] reuse wrapper/optimizer/hook from previous corruption (no reset) for {corruption_name}")

        # stream
        if args.method == 'no_adapt':
            step = lambda images, target, batch_index: adapt_model(images)
        elif args.method == 'deyo':
            step = lambda images, target, batch_index: adapt_model(images, batch_index)[0]
        else:
            step = lambda images, target, batch_index: adapt_model(images)
        acc1, acc5 = run_stream(val_loader, adapt_model, step, args, logger, eval_mode=args.method in ('no_adapt', 'tent', 'eata'))
        logger.info(f"Result under {args.corruption}. The adaptation accuracy of {args.method} is top1: {acc1:.1f} and top5: {acc5:.1f}")
        acc1s.append(acc1); acc5s.append(acc5)
        logger.info(f"acc1s are {acc1s}")
        logger.info(f"acc5s are {acc5s}")

        if args.results_dir:                                      # per-corruption json = resume unit
            os.makedirs(args.results_dir, exist_ok=True)
            record = {'model': args.model, 'method': args.method, 'scenario': args.exp_type, 'seed': int(args.seed),
                   'corruption': corruption_name, 'online_acc': acc1, 'n': len(val_loader.dataset),
                   'wall_s': round(time.time() - cell_start_time, 2),
                   'imbalance_ratio': (args.imbalance_ratio if args.exp_type == 'label_shifts' else None)}
            with open(os.path.join(args.results_dir, cell_key + '.json'), 'w') as result_file:
                json.dump(record, result_file)
            logger.info(f"[results] {cell_key}.json acc={acc1:.4f} wall={record['wall_s']}s")
