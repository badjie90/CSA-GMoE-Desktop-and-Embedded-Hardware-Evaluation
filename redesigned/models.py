from __future__ import annotations
import torch
from torch import nn

ARCHITECTURE_VERSION = 'csa-clean-v1'
VARIANTS = ('shared', 'conventional', 'original', 'corrected', 'context_moe', 'revised',
            'no_context', 'no_context_routing', 'no_context_aux', 'no_specialization', 'decoupled')

class Expert(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim); self.fc1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU(); self.drop1 = nn.Dropout(.1)
        self.fc2 = nn.Linear(4 * dim, dim); self.drop2 = nn.Dropout(.1)
    def forward(self, x): return x + self.drop2(self.fc2(self.drop1(self.act(self.fc1(self.norm(x))))))

class Head(nn.Module):
    def __init__(self, dim, classes, hidden=512, dropout=.2):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, classes))
    def forward(self, x): return self.net(x)

class TinyBackbone(nn.Module):
    """Smoke fixture only, never a substitute for the production backbone."""
    def __init__(self):
        super().__init__(); self.num_features = 32
        self.net = nn.Sequential(nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.GELU(),
                                 nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GELU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
    def forward(self, x): return self.net(x)

class CSA(nn.Module):
    def __init__(self, config):
        super().__init__(); self.config = dict(config)
        self.variant = config['variant']
        if self.variant not in VARIANTS: raise ValueError(self.variant)
        self.num_experts = 1 if self.variant == 'shared' else config.get('num_experts', 3)
        if self.variant in ('original', 'corrected') and self.num_experts != 3: raise ValueError('Reference has three experts')
        if config.get('backbone') == 'tiny': self.backbone = TinyBackbone()
        else:
            import timm
            self.backbone = timm.create_model(config.get('backbone', 'convnextv2_tiny.fcmae_ft_in1k'),
                pretrained=config.get('pretrained', True), num_classes=0, global_pool='avg', drop_path_rate=.1)
        self.dim = self.backbone.num_features
        if config.get('backbone') != 'tiny' and self.dim != 768: raise ValueError('Expected verified 768-dimensional backbone')
        hidden = 32 if config.get('backbone') == 'tiny' else 512
        self.fused_head = Head(self.dim, 3, hidden)
        if self.variant == 'shared':
            self.experts = nn.ModuleList(); self.object_heads = nn.ModuleList(); self.context_heads = nn.ModuleList()
            self.router = None
        else:
            self.experts = nn.ModuleList([Expert(self.dim) for _ in range(self.num_experts)])
            self.object_heads = nn.ModuleList([Head(self.dim, 3, hidden) for _ in self.experts])
            self.router = Head(self.dim, self.num_experts, 32 if hidden == 32 else 256, .1)
            # Shared across expert branches in the revision: same parameter count
            # as the three reference auxiliary heads, without fixed expert identities.
            self.context_heads = nn.ModuleList([Head(self.dim, n, hidden) for n in config['context_sizes']])
        self.detach_router_input = config.get('detach_router_input', self.variant == 'decoupled')
        self.detach_fused_routing = config.get('detach_fused_routing', self.variant == 'decoupled')

    def from_features(self, h):
        if self.variant == 'shared':
            logits = self.fused_head(h)
            return {'features': h, 'expert_features': h[:, None], 'expert_logits': logits[:, None],
                    'gate_logits': h.new_zeros(h.shape[0], 1), 'routing': h.new_ones(h.shape[0], 1),
                    'logits': logits, 'context_logits': []}
        features = torch.stack([e(h) for e in self.experts], 1)
        logits = torch.stack([head(features[:, e]) for e, head in enumerate(self.object_heads)], 1)
        gate_logits = self.router(h.detach() if self.detach_router_input else h)
        routing = gate_logits.softmax(-1)
        weights = routing.detach() if self.detach_fused_routing else routing
        fused = self.fused_head((weights[:, :, None] * features).sum(1))
        if self.variant in ('original', 'corrected'):
            context = [head(features[:, k]) for k, head in enumerate(self.context_heads)]
        else: context = [head(features) for head in self.context_heads]
        return {'features': h, 'expert_features': features, 'expert_logits': logits,
                'gate_logits': gate_logits, 'routing': routing, 'logits': fused, 'context_logits': context}

    def forward(self, image): return self.from_features(self.backbone(image))

    def inference(self, image):
        """Deployment path omits training-only context heads."""
        h = self.backbone(image)
        if self.variant == 'shared':
            logits = self.fused_head(h)
            return logits.sigmoid(), h.new_ones(h.shape[0], 1), logits[:, None].sigmoid()
        features = torch.stack([expert(h) for expert in self.experts], 1)
        route = self.router(h).softmax(-1)
        expert_probs = torch.stack([head(features[:, e]).sigmoid() for e, head in enumerate(self.object_heads)], 1)
        fused = self.fused_head((route[:, :, None] * features).sum(1)).sigmoid()
        return fused, route, expert_probs
