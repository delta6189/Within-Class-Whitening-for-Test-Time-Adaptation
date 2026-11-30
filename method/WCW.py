"""WCW — Within-Class Whitening (method/WCW.py). Notation and equation numbers follow the paper.

A forward pre-hook on the classifier head replaces the head input z (penultimate feature) by

    z' = γ T̂ (z − μ̂),        T̂ = (Σ̂_within + ε I)^{−1/2}                                   (Eq. 9)

    μ̂ = s / N,   Σ̂_within = S/N − (1/N) Σ_{c: N_c>0} s_c s_cᵀ / N_c                          (Eq. 8)
    ε = wcw_shrinkage · mean eigenvalue of Σ̂_within                                          (App. C)
    γ = mean‖z‖ / mean‖T̂ (z − μ̂)‖ over the batch                                            (App. C)

--wcw_transform center_only is NEO: T̂ = I, z' = γ (z − μ̂) (--wcw_gamma 0: z' = z − μ̂).
"""

import contextlib

import torch


_STATES = {}
_SKIP_STATS = {'on': False}


@contextlib.contextmanager
def skip_stats():
    previous = _SKIP_STATS['on']
    _SKIP_STATS['on'] = True
    try:
        yield
    finally:
        _SKIP_STATS['on'] = previous


class WCW:
    """Replaces the head input z by z' = γ T̂ (z − μ̂), T̂ = (Σ̂_within + εI)^{−1/2} (Eq. 9)."""

    def __init__(self, args):
        self.args = args
        self.warmup_batches = int(args.wcw_warmup_batches)
        self.min_samples_per_dim = float(args.wcw_min_samples_per_dim)
        assert self.min_samples_per_dim > 0, self.min_samples_per_dim
        self.refresh_period = max(1, int(args.wcw_refresh_period))
        self.shrinkage = float(args.wcw_shrinkage)
        self.center_only = str(args.wcw_transform) == 'center_only'
        self.decay = float(args.wcw_decay)
        assert 0.0 < self.decay <= 1.0, self.decay
        self.use_gamma = int(args.wcw_gamma)
        self.official_neo_continual = int(args.wcw_official_neo_continual)
        assert not self.official_neo_continual or (self.center_only and self.decay < 1.0), \
            '--wcw_official_neo_continual is defined for --wcw_transform center_only with --wcw_decay < 1'

    def _state(self, D, device):
        key = 'continual' if getattr(self.args, 'continual', False) else str(getattr(self.args, 'corruption', 'default'))
        state = _STATES.get(key)
        if state is None or state['s'].shape[0] != D:
            state = {'N': 0.0,
                     's': torch.zeros(D, device=device, dtype=torch.float64),
                     'S': torch.zeros(D, D, device=device, dtype=torch.float64),
                     'N_c': None,
                     's_c': None,
                     'batches': 0,
                     'refreshed_at': -10 ** 9,
                     'T_hat': None,
                     'mu_hat': None}
            _STATES[key] = state
            print(f"[wcw] new statistics state key={key} D={D}", flush=True)
        return state

    def _accumulate(self, state, z):
        if self.decay < 1.0:
            state['N'] *= self.decay
            state['s'] *= self.decay
            state['S'] *= self.decay
            if state['s_c'] is not None:
                state['N_c'] *= self.decay
                state['s_c'] *= self.decay
        z64 = z.detach().double()
        state['N'] += z64.shape[0]
        state['s'] += z64.sum(0)
        state['S'] += z64.T @ z64
        state['batches'] += 1

    def _accumulate_class(self, state, z, head):
        z64 = z.detach().double()
        with torch.no_grad():
            logits = z.detach() @ head.weight.detach().T
            if getattr(head, 'bias', None) is not None:
                logits = logits + head.bias.detach()
            y_hat = logits.argmax(1)
        if state['s_c'] is None:
            C = head.weight.shape[0]
            state['s_c'] = torch.zeros(C, z64.shape[1], device=z64.device, dtype=torch.float64)
            state['N_c'] = torch.zeros(C, device=z64.device, dtype=torch.float64)
        state['s_c'].index_add_(0, y_hat, z64)
        state['N_c'].index_add_(0, y_hat, torch.ones_like(y_hat, dtype=torch.float64))

    @staticmethod
    def _estimate(state):
        mu_hat = state['s'] / state['N']
        second_moment = state['S'] / state['N']
        if state['s_c'] is None:
            return mu_hat, second_moment - torch.outer(mu_hat, mu_hat)
        nonempty = state['N_c'] > 0
        s_c, N_c = state['s_c'][nonempty], state['N_c'][nonempty]
        class_mean_term = (s_c / N_c.unsqueeze(1)).T @ s_c / state['N']
        return mu_hat, second_moment - class_mean_term

    def _eigh(self, Sigma_hat, state):
        if not torch.isfinite(Sigma_hat).all():
            print(f"[wcw] non-finite statistics at batch {state['batches']}: keeping the previous transform", flush=True)
            state['refreshed_at'] = state['batches']
            return None
        try:
            eigvals, U = torch.linalg.eigh(Sigma_hat)
        except torch._C._LinAlgError:
            try:
                eigvals, U = torch.linalg.eigh(Sigma_hat.cpu())
                assert torch.isfinite(eigvals).all() and torch.isfinite(U).all()
                eigvals, U = eigvals.to(Sigma_hat.device), U.to(Sigma_hat.device)
            except (torch._C._LinAlgError, AssertionError):
                print(f"[wcw] eigh failed at batch {state['batches']}: keeping the previous transform", flush=True)
                state['refreshed_at'] = state['batches']
                return None
        return eigvals.clamp_min(0), U

    def _refresh(self, state):
        if self.center_only:
            mu_hat = state['official_ema'] if self.official_neo_continual else state['s'] / state['N']
            state['T_hat'] = torch.eye(mu_hat.numel(), device=mu_hat.device, dtype=mu_hat.dtype)   # center_only (NEO): T̂ = I, z' = γ (z − μ̂)
            state['mu_hat'] = mu_hat
            state['refreshed_at'] = state['batches']
            return
        mu_hat, Sigma_hat = self._estimate(state)
        decomposition = self._eigh(Sigma_hat, state)
        if decomposition is None:
            return
        eigvals, U = decomposition
        epsilon = self.shrinkage * (eigvals.sum() / eigvals.numel())   # ε = shrinkage · mean eigenvalue of Σ̂_within
        state['T_hat'] = (U * (eigvals + epsilon).pow(-0.5)) @ U.T   # T̂ = (Σ̂_within + εI)^{−1/2}, symmetric (Eq. 9)
        state['mu_hat'] = mu_hat
        state['refreshed_at'] = state['batches']

    def _transform(self, z, T_hat, mu_hat, inputs):
        """Eq. (9): z' = γ T̂ (z − μ̂). γ keeps the mean feature norm of the batch, so the logit scale is unchanged."""
        z_prime = (z - mu_hat) @ T_hat   # row vectors: (z − μ̂) @ T̂ = (T̂ (z − μ̂))ᵀ
        if not self.use_gamma:
            return (z_prime,) + tuple(inputs[1:])   # no rescaling: z' = T̂ (z − μ̂)
        gamma = z.detach().norm(dim=1).mean() / z_prime.detach().norm(dim=1).mean().clamp_min(1e-8)   # γ = mean‖z‖ / mean‖T̂ (z − μ̂)‖ over the batch
        return (gamma * z_prime,) + tuple(inputs[1:])   # z' = γ T̂ (z − μ̂)

    def __call__(self, head, inputs):
        raw = inputs[0]
        z = raw.flatten(1) if raw.dim() > 2 else raw
        D = z.shape[1]
        state = self._state(D, z.device)
        skip = _SKIP_STATS['on']
        with torch.no_grad():
            if not skip:
                if self.official_neo_continual:
                    batch_mean = z.detach().double().mean(0)
                    previous = state.get('official_ema')
                    state['official_ema'] = batch_mean * (1.0 - self.decay) if previous is None else previous * self.decay + batch_mean * (1.0 - self.decay)
                self._accumulate(state, z)
                self._accumulate_class(state, z, head)
            if state['batches'] < self.warmup_batches or (state['N'] < self.min_samples_per_dim * D and not self.center_only):
                return None   # warm-up: identity, z' = z
            if not skip and state['batches'] - state['refreshed_at'] >= self.refresh_period:
                self._refresh(state)
            if state['T_hat'] is None:
                return None   # no T̂ yet: identity, z' = z
        return self._transform(z, state['T_hat'].to(z.dtype), state['mu_hat'].to(z.dtype), inputs)


def attach(model, args):
    if not int(args.plugin_wcw):
        return None
    head = model.head if hasattr(model, 'head') else model.fc
    return head.register_forward_pre_hook(WCW(args))
