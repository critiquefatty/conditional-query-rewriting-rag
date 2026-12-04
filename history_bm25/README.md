# History-aware BM25 for MultiDoc2Dial

This optional experiment ranks the upstream structural passages with a dialogue-specific passage prior. A fresh search over the current question competes with a search near previous evidence. A new state starts at each dialogue boundary. All profiles run on CPU with zero query rewrites.

## Run

From the repository root, use Python 3.10+ in a virtual environment.

```bash
python -m pip install -r history_bm25/requirements.txt
python -m unittest history_bm25.test_model
python -m history_bm25.evaluate --limit-dialogues 2
python -m history_bm25.evaluate
```

The evaluator calls the upstream downloader and verifies the official archive SHA-256. To reuse a local archive, add `--archive /path/to/multidoc2dial.zip`. Use `--split validation` for the full validation population. The default full test compares four sequences of first relevant ranks (0 for misses) to their frozen SHA-256 digests. A mismatch produces a nonzero exit code.

## Official test

All four conditions use the same 4,110 passages, upstream BM25 tokenizer and annotated-span scorer. The test contains 661 dialogues and 4,335 scored turns. The evaluator processes ungraded user turns before scoring later questions.

| Profile | History available at retrieval time | Hits / 4,335 | Hit@5 | MRR@5 |
| --- | --- | ---: | ---: | ---: |
| raw | Current question | 1,778 | 41.01% | 28.79% |
| retrieved | Previous questions and the system's own rankings | 2,614 | 60.30% | 43.16% |
| answer | Completed reference question–answer exchanges | 2,990 | 68.97% | 50.65% |
| answer-no-discount | Same exchanges, fast switch discount disabled | 2,999 | 69.18% | 50.66% |

The historical conditional-rewrite replay on this split scored 58.29% (2,702 logical rewrite requests). The upstream README reports 57.83% for its original run. The four arms above can be recomputed without a rewrite service. Treat reference-answer feedback as a separate information condition when comparing systems.

## Use in a dialogue loop

Build one shared `ScaleIndex` from upstream's `BM25(passages)`. Passages require domain, document ID, title and text. Keep passages in document order so adjacent positions reflect consecutive sections. Load a profile from the adjacent JSON and create one `BCARScale` per conversation.

```python
import json
from importlib.resources import files
from history_bm25.model import BCARScale, ScaleIndex

profile = json.loads(files("history_bm25").joinpath("profiles.json").read_text(encoding="utf-8"))["retrieved"]
index = ScaleIndex(bm25)
dialogue = BCARScale.from_profile(index, profile)

def search(question):
    result = dialogue.retrieve(question)
    positions = result.rank()
    dialogue.observe_retrieved(result, profile["source"])
    return [index.passages[i]["id"] for i in positions]
```

For answer feedback instantiate the matching profile, rank the question first, then call `observe_text(result, question, answer)` when the answer arrives. The evaluation fixture uses previous human answers. The gold references reach only the scorer. Parameters in `profiles.json` were selected on validation discovery; `test_ranks.json` contains digests from the frozen research runs. The graphs and dense score vectors used by this CPU implementation are intended for passage collections of benchmark size.
