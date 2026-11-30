"""T3A — Test-Time Template Adjuster (Iwasawa & Matsuo, NeurIPS 2021) as a plug-in on the classifier head.

Port of the official class `T3A` in https://github.com/matsuolab/T3A (domainbed/adapt_algorithms.py), with the
featurizer removed: `forward(z)` takes the head input z (penultimate feature) that main.py captures with a pre-hook.
The adjustment itself is unchanged from the official code:

    * support set initialised with the rows of the head weight matrix (one template per class, the head bias is ignored),
    * every test feature is appended with its pseudo-label (argmax) and prediction entropy (online, no labels, no BP),
    * per class the `filter_K` lowest-entropy supports are kept (official hyper-parameter; the official search space is
      {1, 5, 20, 50, 100, -1}),
    * logits = z @ normalize(normalize(supports).T @ one_hot_labels, dim=0)  — a prototype classifier.

Fully online and source-free: the online counterpart of the post-hoc LinearTCA (method/TCA.py), whose official code
builds on this implementation (T3A / TSD code base). Used for prediction only; the adapting baseline (SAR, DeYO, ...)
keeps its own logits and updates.
"""
import torch


@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    """Entropy of softmax distribution from logits."""
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


class T3A:
    """
    Test Time Template Adjustments (T3A) — official code with the featurizer removed.
    """
    def __init__(self, head, num_classes, filter_K):
        self.classifier = head

        warmup_supports = self.classifier.weight.data
        self.warmup_supports = warmup_supports
        with torch.no_grad():
            warmup_prob = self.classifier(self.warmup_supports)
        self.warmup_ent = softmax_entropy(warmup_prob)
        self.warmup_labels = torch.nn.functional.one_hot(warmup_prob.argmax(1), num_classes=num_classes).float()

        self.supports = self.warmup_supports.data
        self.labels = self.warmup_labels.data
        self.ent = self.warmup_ent.data

        self.filter_K = filter_K
        self.num_classes = num_classes
        self.softmax = torch.nn.Softmax(-1)

    @torch.no_grad()
    def forward(self, z, adapt=False):
        z = z.detach().float()
        if adapt:
            # online adaptation
            p = self.classifier(z)
            yhat = torch.nn.functional.one_hot(p.argmax(1), num_classes=self.num_classes).float()
            ent = softmax_entropy(p)

            # prediction
            self.supports = self.supports.to(z.device)
            self.labels = self.labels.to(z.device)
            self.ent = self.ent.to(z.device)
            self.supports = torch.cat([self.supports, z])
            self.labels = torch.cat([self.labels, yhat])
            self.ent = torch.cat([self.ent, ent])

        supports, labels = self.select_supports()
        supports = torch.nn.functional.normalize(supports, dim=1)
        weights = (supports.T @ (labels))
        return z @ torch.nn.functional.normalize(weights, dim=0)

    def select_supports(self):
        # verbatim from the official code (the `filter_K == -1` branch is overwritten by the loop below, as in the original)
        ent_s = self.ent
        y_hat = self.labels.argmax(dim=1).long()
        filter_K = self.filter_K
        if filter_K == -1:
            indices = torch.LongTensor(list(range(len(ent_s))))

        indices = []
        indices1 = torch.LongTensor(list(range(len(ent_s)))).to(ent_s.device)
        for i in range(self.num_classes):
            _, indices2 = torch.sort(ent_s[y_hat == i])
            indices.append(indices1[y_hat == i][indices2][:filter_K])
        indices = torch.cat(indices)

        self.supports = self.supports[indices]
        self.labels = self.labels[indices]
        self.ent = self.ent[indices]

        return self.supports, self.labels

    __call__ = forward

    def reset(self):
        self.supports = self.warmup_supports.data
        self.labels = self.warmup_labels.data
        self.ent = self.warmup_ent.data
