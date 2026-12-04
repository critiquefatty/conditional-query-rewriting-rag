# TraceFuse

Anonymous manuscript and reproduction companion for conversational passage retrieval. Open `manuscript.pdf` to read the paper. TraceFuse maintains separate BM25 and BGE passage states and retrieves directly from the current question.

## Build the manuscript

The manuscript uses ACM `acmart` in anonymous `sigconf` format. Run `python build.py` with pdfLaTeX, BibTeX and the ACM fonts installed to build `manuscript.pdf` and the standalone `method.pdf`. Both PDFs use the same `method.tex` source, which contains the equations and pseudocode. The build also regenerates the main ranking table using the Python standard library.

The retrieval diagram is a vector PDF. To edit the retrieval diagram, change `draw_method.py` and run `python draw_method.py` with Matplotlib installed. On Overleaf, select `main.tex` for the full manuscript or `method-only.tex` for the section alone, and use pdfLaTeX.

## Reproduce the retrieval experiments

For a portable setup, clone the original project at the exact baseline and apply the code patch. Run the commands from this companion's directory. The existing working copy prepared for the contributor already contains this patch.

```bash
git clone https://github.com/yumety/conditional-query-rewriting-rag.git upstream
git -C upstream checkout --detach c34f8c8e09e0cca502d6af2244d7f8b87b70d7b9
git -C upstream apply ../upstream-bm25.patch
python -m pip install -r upstream/history_bm25/requirements.txt
cd upstream
python -m unittest history_bm25.test_model
python -m history_bm25.evaluate
cd ..
```

The evaluator downloads and verifies MultiDoc2Dial and checks the first relevant rank for every graded official-test turn. Test states use the public dialogue, never the current gold evidence. See the package README for the history regimes. A clean run gives **41.01%, 60.30%, 68.97% and 69.18%** for raw, retrieval feedback, answer feedback and its no-fast-discount ablation.

The research companion adds a separate CPU BGE-small retrieval-feedback replay. Use Python 3.11+ for this part. The tested interpreter was 3.13.9 with NumPy 2.5.5, SciPy 1.18.1, ONNX Runtime 1.32.0 and tokenizers 0.23.3. The BGE encoder reads only a tokenizer and ONNX model; SHA-256 checks protect both inputs. The following uses the Hugging Face CLI to fetch these two public files.

```bash
python -m pip install onnxruntime tokenizers huggingface_hub
hf download BAAI/bge-small-en-v1.5 tokenizer.json onnx/model.onnx --revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a --local-dir bge-small
python replay_hybrid.py --repo upstream --archive upstream/.runtime/multidoc/multidoc2dial.zip --model-dir bge-small
```

The expected full result is **4,335 turns, 65.33% Hit@5, 0 rank differences**. A validated embedding-cache path is also available via `--passage-cache` and `--query-cache`.

## Released conversational retrievers

The MultiDoc2Dial test replay uses the research checkout's structural index and span scorer. The baseline scripts in the companion can be copied to the checkout root. They require CUDA-enabled PyTorch and Transformers. ChatRetriever also requires PEFT and the original Qwen tokenizer dependencies. Each test JSON stores the model revisions or weight digest, the shared turn and passage fingerprints, and the top five passage identifiers for all 4,335 scored turns.

ChatRetriever uses the authors' LoRA adapter on Qwen-7B-Chat. DiSCo pairs the released TopiOCQA Mistral-distilled query encoder with NAVER's SPLADE++ passage encoder. DRAGON-Multiturn uses NVIDIA's released query and context encoders. All three receive preceding user questions and reference answers. TraceFuse uses the same prior reference answers in the answer-feedback run.

## Evidence and scope

| Artifact | Contents |
| --- | --- |
| `main.tex`, `references.bib` | Manuscript and bibliography |
| `turn_ranks.csv.gz` | 4,335 rows from the official test. Each dialogue has a split-local ordinal. Method columns hold first relevant rank 1–5 or 0 for a miss. |
| `tables.py` | Recompute Hit@1, Hit@5 and MRR@5 for the main table |
| `upstream-bm25.patch` | Upstream code, three frozen history profiles, integration docs and parity checks |
| `dense_model.py`, `bge_encoder.py`, `replay_hybrid.py` | BGE-small and BM25 passage-state replay with retrieval feedback |
| `channel-history-ablation.json`, `channel-history-matched.json` | History and channel ablations on the official MultiDoc2Dial test split |

The bundled replay recomputes the lexical runs and TraceFuse with retrieval feedback from public inputs. The table builder also reads archived ranks for the other paper results.

## Target venue

The manuscript targets the SIGIR 2027 full-paper track in Conversational IR. The official call lists abstract submission on January 14 and full-paper submission on January 21, 2027 (AoE). The review format is English, anonymous ACM two-column PDF with a nine-page content limit plus references. CCS concepts and keywords are included. Authors must complete their OpenReview profiles and settle the author list by abstract submission. The conference specifies an anonymous artifact link if code is linked from the submission. The manuscript discloses AI assistance. [Conference instructions](https://sigir2027.org/pages/submit-full.html) · [CCF listing](https://www.ccf.org.cn/Academic_Evaluation/DM_CS/zgjsjxhtjgjxshy/al/2017-03-17/587913.shtml)
