# Exported model interface

The full `model.onnx` graph accepts float32 RGB input `image` with shape `[N,3,224,224]`. The batch dimension is dynamic. Spatial dimensions are fixed. Export uses ONNX opset 17.

Preprocessing occurs outside the graph. Resize the short side to 255 pixels with bilinear interpolation, take the centered 224-pixel crop, divide uint8 pixels by 255 and apply ImageNet normalization. Channel means are `[0.485, 0.456, 0.406]`; standard deviations are `[0.229, 0.224, 0.225]`. The server-side input-pack generator implements this exact operation.

| Output | Shape | Meaning |
| --- | --- | --- |
| `probabilities` | `[N,3]` | Fused sigmoid probabilities |
| `routing` | `[N,3]` | Normalized expert weights |
| `expert_probabilities` | `[N,3,3]` | Standalone expert probabilities |

BDD100K class order is car, pedestrian, traffic sign. nuImages class order is car, pedestrian, traffic cone. Use independent thresholds of 0.5. Do not take an object-class softmax or argmax.

The backbone maps images to `[N,768]`. Every `expert_i.onnx` takes the same backbone features and returns an embedding, object logits and object probabilities. The gate also takes backbone features and returns logits and normalized weights. Stack the expert embeddings as `[N,3,768]`. The fusion graph consumes the embeddings and routing weights and applies the trained fused head after weighted feature summation. Averaging expert probabilities is a different model.

All experts execute. The graph does not implement sparse expert skipping. Context annotations and the training competence table are absent from deployment. The shared-classifier control exports a classifier instead of gates and experts.

Every exported bundle includes `manifest.json`, `COMPLETED.json` and a synthetic `parity_example.npz`. Export checks full and composed component outputs against PyTorch at batch sizes one and two. Inspect the manifest for checkpoint identity, class order, hashes and `smoke` status. CPU export checks do not establish target-device fidelity. Follow the main README for the actual CUDA-provider Jetson protocol. TensorRT, FP16 and INT8 are separate experiments and do not reproduce the reported FP32 measurements.
