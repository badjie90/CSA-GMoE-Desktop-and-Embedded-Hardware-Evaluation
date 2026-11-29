"""FP32 ONNX deployment bundle with dynamic batch and checked component composition."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .common import save_json, sha256
from .data import MEAN, STD
from .models import CSA, ARCHITECTURE_VERSION

class EndToEnd(nn.Module):
    def __init__(self, model): super().__init__(); self.model = model
    def forward(self, image): return self.model.inference(image)

class Gate(nn.Module):
    def __init__(self, router): super().__init__(); self.router = router
    def forward(self, features):
        logits = self.router(features); return logits, logits.softmax(-1)

class ExpertComponent(nn.Module):
    def __init__(self, expert, head): super().__init__(); self.expert = expert; self.head = head
    def forward(self, features):
        embedding = self.expert(features); logits = self.head(embedding)
        return embedding, logits, logits.sigmoid()

class Fusion(nn.Module):
    def __init__(self, head): super().__init__(); self.head = head
    def forward(self, expert_features, routing):
        logits = self.head((expert_features * routing[:, :, None]).sum(1))
        return logits, logits.sigmoid()

@torch.no_grad()
def export_bundle(checkpoint, output, opset=17):
    import onnx
    import onnxruntime as ort
    output = Path(output)
    if output.exists(): raise FileExistsError(output)
    if opset < 17: raise ValueError('Validated exporter requires opset >=17')
    checkpoint = Path(checkpoint); saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    cfg = saved['config']['model']; model = CSA({**cfg, 'pretrained': False}); model.load_state_dict(saved['model']); model.eval()
    size = saved['config'].get('image_size', 224); dim = model.dim; E = model.num_experts
    torch.manual_seed(7201)
    x = torch.randn(1, 3, size, size); h = model.backbone(x)
    output.mkdir(parents=True); evidence = {}; sessions = {}
    options = ort.SessionOptions(); options.intra_op_num_threads = 2; options.inter_op_num_threads = 1
    def emit(name, module, example, ins, outs):
        module.eval(); args = example if isinstance(example, tuple) else (example,)
        path = output / (name + '.onnx')
        torch.onnx.export(module, args, str(path), input_names=ins, output_names=outs, opset_version=opset,
            dynamo=False, do_constant_folding=True, dynamic_axes={k: {0: 'batch'} for k in ins + outs})
        onnx.checker.check_model(str(path), full_check=True)
        session = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
        sessions[name] = session; errors = []
        for batch in (1, 2):
            inputs = tuple(torch.randn(batch, *a.shape[1:]) for a in args)
            if name == 'fusion': inputs = (inputs[0], inputs[1].softmax(-1))
            expected = module(*inputs); expected = expected if isinstance(expected, tuple) else (expected,)
            actual = session.run(None, dict(zip(ins, [a.numpy() for a in inputs])))
            for a, b in zip(expected, actual):
                np.testing.assert_allclose(a.numpy(), b, rtol=2e-4, atol=2e-5)
                errors.append(float(np.max(np.abs(a.numpy() - b))))
        evidence[name] = {'file': path.name, 'sha256': sha256(path), 'bytes': path.stat().st_size,
                          'inputs': ins, 'outputs': outs, 'parity_batches': [1, 2], 'max_abs_error': max(errors)}
    emit('backbone', model.backbone, x, ['image'], ['features'])
    if model.variant != 'shared':
        emit('gate', Gate(model.router), h, ['features'], ['gate_logits', 'routing'])
        for i in range(E):
            emit(f'expert_{i}', ExpertComponent(model.experts[i], model.object_heads[i]), h,
                 ['features'], ['embedding', 'object_logits', 'object_probabilities'])
        emit('fusion', Fusion(model.fused_head), (torch.randn(1, E, dim), torch.full((1, E), 1 / E)),
             ['expert_features', 'routing'], ['object_logits', 'probabilities'])
    else:
        emit('classifier', model.fused_head, h, ['features'], ['object_logits'])
    emit('model', EndToEnd(model), x, ['image'], ['probabilities', 'routing', 'expert_probabilities'])
    composition_errors = []
    for batch in (1, 2):
        xx = torch.randn(batch, 3, size, size); expected = model.inference(xx)[0].numpy()
        feature = sessions['backbone'].run(None, {'image': xx.numpy()})[0]
        if model.variant != 'shared':
            route = sessions['gate'].run(None, {'features': feature})[1]
            emb = np.stack([sessions[f'expert_{i}'].run(None, {'features': feature})[0] for i in range(E)], 1)
            actual = sessions['fusion'].run(None, {'expert_features': emb, 'routing': route})[1]
        else:
            logits = sessions['classifier'].run(None, {'features': feature})[0]; actual = 1 / (1 + np.exp(-logits))
        np.testing.assert_allclose(expected, actual, rtol=2e-4, atol=2e-5)
        composition_errors.append(float(np.max(np.abs(expected - actual))))
    probs, route, experts = model.inference(x)
    np.savez_compressed(output / 'parity_example.npz', image=x.numpy(), probabilities=probs.numpy(), routing=route.numpy(), expert_probabilities=experts.numpy())
    manifest = {'architecture_version': ARCHITECTURE_VERSION, 'checkpoint_sha256': sha256(checkpoint),
        'checkpoint_epoch': saved['epoch'], 'variant': model.variant, 'dataset': saved['config']['dataset'],
        'seed': saved['config']['seed'], 'smoke': saved['config'].get('smoke', False),
        'classes': saved['classes'], 'manifest_hashes': saved['manifest_hashes'], 'components': evidence,
        'opset': opset, 'precision': 'FP32', 'dynamic_axis': 'batch only', 'feature_dimension': dim, 'num_experts': E,
        'image_input': {'layout': 'NCHW', 'dtype': 'float32', 'shape': ['batch', 3, size, size],
            'color': 'RGB', 'resize_short_side': 255 if size == 224 else int(size * 1.14), 'center_crop': size,
            'pixel_scale': 'divide uint8 by 255 before normalization', 'mean': MEAN, 'std': STD},
        'component_contract': 'backbone(image)->features; gate(features)->routing; expert_i(features)->embedding,logits,probabilities; fusion(stacked embeddings,routing)->logits,probabilities',
        'threshold': .5, 'aggregation': 'weighted features followed by fused head; do not average expert probabilities',
        'onnxruntime_version': ort.__version__, 'composed_max_abs_error': max(composition_errors),
        'jetson_tensorrt_validated': False, 'deployment_note': 'Build and validate TensorRT on the target Jetson/JetPack; no device performance claim from CPU checks.'}
    save_json(output / 'manifest.json', manifest); save_json(output / 'COMPLETED.json', {'manifest_sha256': sha256(output / 'manifest.json')})
    print(f'ONNX bundle validated: {output}', flush=True)
    return manifest

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--checkpoint', required=True); p.add_argument('--output', required=True); p.add_argument('--opset', type=int, default=17)
    a = p.parse_args(); export_bundle(a.checkpoint, a.output, a.opset)
