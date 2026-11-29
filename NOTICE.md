# Code, data and model rights

This folder packages the authors' CSA-GMoE experiment for publication. It does not assign a new software licence. The authors should select and add the appropriate repository licence before inviting reuse. No third-party dataset or pretrained-weight licence is replaced by this packaging.

BDD100K and nuImages images are not included. Obtain them from their providers and follow their terms. The compressed manifests contain experimental image identities, labels and split membership, not pixels. The ConvNeXt-V2 pretrained backbone and the libraries used here remain subject to their respective upstream terms.

The two historical trainer sources in `reference_sources/` support model and loss equivalence tests. They are not the reproduction entry points. Only machine-specific path strings were replaced in those copies. `provenance/source_map.json` records original and distributed hashes. The trained model, loss and evaluation logic remains unchanged.

`jetson/run_onnx.py` is the exact runner returned with the hardware experiment, including its power-parser correction. Its hash is recorded in `provenance/jetson_runner.json`.

Checkpoint hashes identify separately distributed files. Their presence in the index does not mean the binary weights or a public download service are included in this repository.
