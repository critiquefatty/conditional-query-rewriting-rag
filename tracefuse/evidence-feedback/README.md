# TraceFuse evidence-feedback experiments

Source companion to *From Answer Evidence to Retrieval Memory in Multi-Turn Question Answering*.

The runner implements three experiments: likelihood-gated rereading, fixed-pool
retrieval-prior mixing, and dual-channel leave-one-out evidence feedback. The
analysis scripts reproduce retrieval and generation metrics using the saved
predictions from the experimental release.

## Recompute results

Overlay the accompanying reproduction package into this directory, so its
analysis, core, data, and results directories are direct children of
tracefuse/evidence-feedback. Use the original evaluation files from the release
to preserve their frozen checksums. From this directory, run these commands
with Python 3 and NumPy:

    python core/causal_fuse/probes/grade.py
    python analysis/recompute.py

## GPU inference

Use a separate copy of the release to avoid writing over archived predictions.
Extract core/causal_fuse/probes/inputs.zip into its containing directory, then
configure the matching Qwen and BGE checkpoints, corpus, and passage-window
index described in the release. The archived inference scripts use CUDA,
PyTorch, Transformers, NumPy, SciPy, ONNX Runtime, and tokenizers.

From core/causal_fuse/probes, the experiment entry points are:

    python run_probes.py A
    python run_probes.py blind --batch 12
    python run_probes.py loo --batch 5

The probe evaluation distinguishes answer attribution on a fixed evidence set
from the effect of writing the attribution into the next turn's retrieval
state. Answer scores recomputed from saved predictions are reported separately
from newly generated outputs.

## Paper and experiment report

- [Paper PDF](TraceFuse_CVPR_Manuscript.pdf)
- [LaTeX source archive](TraceFuse_CVPR_LaTeX.zip)
- [Leave-one-out writeback results and ablations (Chinese)](experiment-report.zh.html)
- [Leave-one-out retrieval and answer metrics](loo-metrics.tsv)
- [Single-channel retrieval baselines and unmeasured settings](single-channel-metrics.tsv)
- [Fixed-evidence attribution comparison](loo-attribution.tsv)
