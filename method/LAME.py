"""LAME — Laplacian Adjusted Maximum-likelihood Estimation (Boudiaf et al., CVPR 2022, "Parameter-free Online Test-time
Adaptation") as a plug-in on the prediction.

Port of the official code https://github.com/fiveai/LAME (src/adaptation/lame.py): the affinity matrices
(`kNN_affinity`, `rbf_affinity`, `linear_affinity`), `laplacian_optimization` and `entropy_energy` are verbatim; the
`LAME.run_step` body is reproduced in `LAME.__call__` with the model call removed — main.py hands over the head input
(= `model.backbone.out` of the official code) and the logits of the batch:

    probas = softmax(logits);  unary = -log(probas + 1e-10);  feats = normalize(head input);  kernel = affinity(feats)
    Y = laplacian_optimization(unary, kernel)       # concave-convex iterations, bound_lambda 1, at most 100 steps

Y (the adjusted class probabilities of the batch) replaces the prediction. Within a batch the adjustment is
transductive (every sample's probability depends on the whole batch); across batches nothing is kept, no parameter is
updated, no source data is used. Official defaults (src/config/defaults.py): affinity rbf, knn 5, sigma 1.0 (unused by
rbf, whose bandwidth is the mean k-th neighbour distance), force_symmetry False; the released overall-best config keeps
knn 5. A batch of one sample is returned unchanged (the kNN kernel is empty and the rbf bandwidth is zero there).
"""
import logging
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class AffinityMatrix:

    def __init__(self, **kwargs):
        pass

    def __call__(X, **kwargs):
        raise NotImplementedError

    def symmetrize(self, mat):
        return 1 / 2 * (mat + mat.t())


class kNN_affinity(AffinityMatrix):
    def __init__(self, knn: int, **kwargs):
        self.knn = knn

    def __call__(self, X):
        N = X.size(0)
        dist = torch.norm(X.unsqueeze(0) - X.unsqueeze(1), dim=-1, p=2)  # [N, N]
        n_neighbors = min(self.knn + 1, N)

        knn_index = dist.topk(n_neighbors, -1, largest=False).indices[:, 1:]  # [N, knn]

        W = torch.zeros(N, N, device=X.device)
        W.scatter_(dim=-1, index=knn_index, value=1.0)

        return W


class rbf_affinity(AffinityMatrix):
    def __init__(self, sigma: float, **kwargs):
        self.sigma = sigma
        self.k = kwargs['knn']

    def __call__(self, X):

        N = X.size(0)
        dist = torch.norm(X.unsqueeze(0) - X.unsqueeze(1), dim=-1, p=2)  # [N, N]
        n_neighbors = min(self.k, N)
        kth_dist = dist.topk(k=n_neighbors, dim=-1, largest=False).values[:, -1]  # compute k^th distance for each point, [N, knn + 1]
        sigma = kth_dist.mean()
        rbf = torch.exp(- dist ** 2 / (2 * sigma ** 2))
        # mask = torch.eye(X.size(0)).to(X.device)
        # rbf = rbf * (1 - mask)
        return rbf


class linear_affinity(AffinityMatrix):

    def __call__(self, X: torch.Tensor):
        """
        X: [N, d]
        """
        return torch.matmul(X, X.t())


class LAME:
    """
    Our proposed method based on Laplacian Regularization.   (official docstring; model call removed)
    """
    def __init__(self, affinity='rbf', knn=5, sigma=1.0, force_symmetry=False):
        self.knn = knn
        self.sigma = sigma
        self.affinity = eval(f'{affinity}_affinity')(sigma=self.sigma, knn=self.knn)
        self.force_symmetry = force_symmetry

    @torch.no_grad()
    def __call__(self, feats, logits):
        """feats: head input of the batch [N, d]; logits: [N, K]. Returns the adjusted probabilities Y [N, K]."""
        feats = feats.detach().float()
        logits = logits.detach().float()
        probas = logits.softmax(-1)  # [N, K]   (official: out["probas"])
        if feats.size(0) == 1:
            return probas

        # --- Get unary and terms and kernel ---

        unary = - torch.log(probas + 1e-10)  # [N, K]

        feats = F.normalize(feats, p=2, dim=-1)  # [N, d]
        kernel = self.affinity(feats)  # [N, N]
        if self.force_symmetry:
            kernel = 1/2 * (kernel + kernel.t())

        # --- Perform optim ---
        Y = laplacian_optimization(unary, kernel)
        return Y


def laplacian_optimization(unary, kernel, bound_lambda=1, max_steps=100):

    E_list = []
    oldE = float('inf')
    Y = (-unary).softmax(-1)  # [N, K]
    for i in range(max_steps):
        pairwise = bound_lambda * kernel.matmul(Y)  # [N, K]
        exponent = -unary + pairwise
        Y = exponent.softmax(-1)
        E = entropy_energy(Y, unary, pairwise, bound_lambda).item()
        E_list.append(E)

        if (i > 1 and (abs(E - oldE) <= 1e-8 * abs(oldE))):
            logger.debug(f'Converged in {i} iterations')
            break
        else:
            oldE = E

    return Y


def entropy_energy(Y, unary, pairwise, bound_lambda):
    E = (unary * Y - bound_lambda * pairwise * Y + Y * torch.log(Y.clip(1e-20))).sum()
    return E
