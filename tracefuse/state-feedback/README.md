# Attention-Driven Dual-Level State Feedback for Conversational RAG

[Read the paper](cvpr_paper_state_feedback/main.pdf) · [LaTeX source](cvpr_paper_state_feedback/main.tex) · [Screening results](results/screening/screening_report_zh.md) · [Factorial and unseen-split results](results/v2/v2_report_zh.md)

The manuscript covers controlled screening on MultiDoc2Dial `dev64`, a Qwen3 decode-time QK hook for channel-preserving passage belief and grounded sparse/dense state, and frozen confirmation on the disjoint `E` split. The archived results include the scoring summaries, diagnostics, the stage-two decision, and the aggregate attention parity measurements.

## Build the manuscript

Copy `cvpr.sty` and `ieeenat_fullname.bst` from the [CVPR 2027 author kit](https://github.com/cvpr-org/author-kit/tree/a2369342011145be8c85e5ad21a9b61f9fa53473) into `cvpr_paper_state_feedback/`. With pdfLaTeX, BibTeX and latexmk available, run the following from this directory.

~~~bash
cd cvpr_paper_state_feedback
latexmk -pdf -outdir=build main.tex
~~~

The generated LaTeX tables and vector figures are included. To regenerate them from the archived metrics, run `python make_tables.py` and `python make_figures.py` from the manuscript directory. The figure generator uses NumPy and Matplotlib.

## Replay the experiments

Use a Git checkout with the upstream history. The recorded environment used Python 3.10, CUDA-enabled PyTorch 2.5.1 (CUDA 12.1), NumPy 2.1.2, SciPy 1.15.3, Transformers 4.51.3, ONNX Runtime 1.23.2, and tokenizers 0.21.4. The launchers use Bash, `flock`, and `nvidia-smi`. Choose a CUDA GPU with enough VRAM for BF16 inference and pass its device index to the launchers. Set `PYTHON_BIN` if the experimental runtime uses a different interpreter from `python`.

Run these commands from `tracefuse/state-feedback/` after installing the runtime.

~~~bash
python prepare_retriever.py
python bpef_v1/fetch_model.py
huggingface-cli download BAAI/bge-small-en-v1.5 tokenizer.json onnx/model.onnx \
  --revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a --local-dir bge_small
~~~

A full replay requires the frozen experiment inputs below from the original run. The [MultiDoc2Dial archive](https://doc2dial.github.io/multidoc2dial/file/multidoc2dial.zip) should be at `.runtime/multidoc/multidoc2dial.zip` under the repository root. Set `STATE_FEEDBACK_MULTIDOC_ARCHIVE` to use another location.

| Path relative to this directory | Required input |
| --- | --- |
| `independent_probes_v1/` | `panels.json`, `passages.json`, `queries.json`, `vectors.npz` |
| `official_source/` | `passages.json` |
| `md_windows/` | `manifest.json`, `offsets.npy`, `vectors.npy` |
| `gap_replication/` | `turns.json` |
| `track2_research/inputs/dev64/` | `grade.json` |
| `bpef_v1/` | `e_reserved.jsonl` for grading the unseen split |

The [historical manifests](results/v2/) record the original input and output digests. The launch paths are portable in this checkout, so calculate a fresh stage-two decision from a new development run. The published parity summary contains aggregate measurements. The parity test creates the per-example proof used by the replay.

Run the screening arms and grader first. The CPU parity option checks the frozen baseline ranks before the GPU run.

~~~bash
python state_feedback_screen/run_screen.py 0 --check-parity
gpu=0
for arm in 0 1 2 3 4; do
  bash state_feedback_screen/launch_arm.sh "$gpu" "$arm" \
    > "state_feedback_screen/arm$arm.log" 2>&1 || exit
done
python state_feedback_screen/grade_screen.py
~~~

Next run the decode-hook parity test and the development factorial. The grader records which arms are eligible for the frozen confirmation.

~~~bash
bash state_feedback_v2/launch_v2.sh "$gpu" test
for arm in 0 1 2 3 4; do
  bash state_feedback_v2/launch_v2.sh "$gpu" arm dev "$arm" \
    > "state_feedback_v2/dev_arm$arm.log" 2>&1 || exit
done
python state_feedback_v2/grade_v2.py dev
~~~

If `state_feedback_v2/stage2_decision.json` reports `triggered: true`, run the registered confirmation arms and grade the unseen split.

~~~bash
for arm in 0 1 3 4; do
  bash state_feedback_v2/launch_v2.sh "$gpu" arm E "$arm" \
    > "state_feedback_v2/E_arm$arm.log" 2>&1 || exit
done
python state_feedback_v2/grade_v2.py final
~~~
