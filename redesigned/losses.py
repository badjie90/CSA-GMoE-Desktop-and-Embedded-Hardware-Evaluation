"""Detached competence assignment with epoch-lagged training-only context risks."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


def masked_ce(logits, labels):
    valid = labels >= 0
    if not valid.any(): return logits.sum() * 0
    return F.cross_entropy(logits[valid], labels[valid])

class Competence(nn.Module):
    def __init__(self, sizes, experts, prior=20.):
        super().__init__(); self.sizes = sizes; self.prior = prior
        self.offsets = [sum(sizes[:j]) for j in range(len(sizes))]
        count = sum(sizes)
        for name, shape in [('risk', (count, experts)), ('global_risk', (experts,)),
                            ('sums', (count, experts)), ('counts', (count,)),
                            ('global_sum', (experts,)), ('global_count', ())]:
            self.register_buffer(name, torch.zeros(shape))
        self.risk.fill_(.693147); self.global_risk.fill_(.693147)

    @torch.no_grad()
    def lookup(self, contexts):
        values = self.global_risk.expand(contexts.shape[0], -1).clone() * 0
        count = contexts.new_zeros(contexts.shape[0], dtype=torch.float32)
        for j, offset in enumerate(self.offsets):
            valid = contexts[:, j] >= 0
            values[valid] += self.risk[contexts[valid, j] + offset]; count[valid] += 1
        return torch.where(count[:, None] > 0, values / count[:, None].clamp_min(1), self.global_risk[None])

    @torch.no_grad()
    def accumulate(self, risks, contexts):
        risks = risks.detach().float()
        self.global_sum.add_(risks.sum(0)); self.global_count.add_(risks.shape[0])
        for j, offset in enumerate(self.offsets):
            valid = contexts[:, j] >= 0; index = contexts[valid, j] + offset
            self.sums.index_add_(0, index, risks[valid])
            self.counts.index_add_(0, index, torch.ones_like(index, dtype=torch.float32))

    @torch.no_grad()
    def finish_epoch(self):
        if self.global_count > 0:
            self.global_risk.copy_(self.global_sum / self.global_count)
            self.risk.copy_((self.sums + self.prior * self.global_risk) / (self.counts[:, None] + self.prior))
        self.sums.zero_(); self.counts.zero_(); self.global_sum.zero_(); self.global_count.zero_()

    @torch.no_grad()
    def target(self, risks, contexts, rho=.5, temperature=.25, floor=.1):
        if temperature <= 0 or not 0 <= floor < 1: raise ValueError('Invalid assignment temperature/floor')
        scores = risks.detach().float() + rho * self.lookup(contexts)
        return (1 - floor) * (-scores / temperature).softmax(-1) + floor / scores.shape[1]


def compute_loss(model, out, labels, contexts, pos_weight, table, epoch, config):
    variant = model.variant; E = model.num_experts
    fused = F.binary_cross_entropy_with_logits(out['logits'].float(), labels, pos_weight=pos_weight)
    zero = labels.new_zeros(())
    parts = {'fused': fused, 'dense_expert': zero, 'context': zero, 'balance': zero,
             'diversity': zero, 'specialization': zero, 'router_teacher': zero}
    if variant == 'shared': return fused, parts, None
    target = labels[:, None].expand_as(out['expert_logits'])
    risks = F.binary_cross_entropy_with_logits(out['expert_logits'].float(), target, reduction='none').mean(-1)
    weighted = F.binary_cross_entropy_with_logits(out['expert_logits'].float(), target, pos_weight=pos_weight, reduction='none').mean(-1)
    parts['dense_expert'] = weighted.sum(-1).mean()  # exact reference sum; every expert learns all images
    context = zero
    if variant not in ('conventional', 'no_context', 'no_context_aux'):
        for j, logits in enumerate(out['context_logits']):
            if logits.ndim == 2: context = context + masked_ce(logits.float(), contexts[:, j])
            else:
                context = context + sum(masked_ce(logits[:, e].float(), contexts[:, j]) for e in range(E)) / E
    parts['context'] = context
    parts['balance'] = ((out['routing'].float().mean(0) - 1 / E) ** 2).sum()
    if variant in ('original', 'corrected'):
        features = out['expert_features'].float()
        parts['diversity'] = sum(F.cosine_similarity(features[:, a], features[:, b], dim=-1).mean()
                                 for a in range(E) for b in range(a + 1, E))
    revised = variant in ('revised', 'no_context', 'no_context_routing', 'no_context_aux', 'no_specialization', 'decoupled')
    q = None
    if revised and epoch > config.get('warmup_epochs', 2):
        rho = 0. if variant in ('no_context', 'no_context_routing') else config.get('context_risk_weight', .5)
        q = table.target(risks, contexts, rho, config.get('temperature', .25), config.get('assignment_floor', .1))
        if variant != 'no_specialization': parts['specialization'] = (q * weighted).sum(-1).mean()
        parts['router_teacher'] = -(q * out['gate_logits'].float().log_softmax(-1)).sum(-1).mean()
    # The original stages remain configurable, but the matched primary comparison
    # uses full stage3 objectives from epoch 1 as the verified saved runs did.
    stage = config.get('stage', 'stage3')
    if stage not in ('stage1', 'stage2', 'stage3'): raise ValueError(stage)
    weights = {'fused': 1. if stage == 'stage3' else 0., 'dense_expert': .2 if stage == 'stage1' else 1.,
               'context': config.get('context_loss_weight', 1.), 'balance': .01 if stage == 'stage3' else 0.,
               'diversity': .01 if stage == 'stage3' else 0.,
               'specialization': config.get('specialization_weight', 1.), 'router_teacher': config.get('router_weight', 1.)}
    total = sum(parts[k] * weights[k] for k in parts if weights[k] != 0)
    return total, parts, risks.detach()
