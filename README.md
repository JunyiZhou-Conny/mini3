# TextVQA: Zero-shot, Prompt Engineering, and LoRA Fine-tuning of BLIP-2

**Junyi (Conny) Zhou** · Harvard University · AI in Medicine, Spring 2026 final project

---

## Overview

This project benchmarks the open-source vision-language model
[BLIP-2 with OPT-2.7B](https://huggingface.co/Salesforce/blip2-opt-2.7b) on
the [TextVQA](https://huggingface.co/datasets/lmms-lab/textvqa) dataset and
quantifies how much three light-weight interventions help:

1. **Zero-shot evaluation** with the prompt and decoding hyperparameters
   from the BLIP-2 paper (`Question: {q} Answer:`, beam width 5).
2. **Prompt engineering** — four prompt templates including the
   [InstructBLIP](https://arxiv.org/abs/2305.06500) TextVQA template
   that prepends gold OCR tokens to the prompt.
3. **LoRA fine-tuning** of the OPT language model on the same
   OCR-augmented prompt format, with an ablation over the LoRA rank
   $r \in \{4, 8, 16\}$.

| Setting | TextVQA acc. | Contains-answer | Trainable params | Wall-clock |
|---|---:|---:|---:|---:|
| Zero-shot (Q&A prompt)         | 0.078 | 0.195 | 0   | 82 s   |
| Zero-shot (+ InstructBLIP OCR) | 0.106 | 0.229 | 0   | 110 s  |
| **LoRA r=8 fine-tune (OCR-aware)** | **0.213** | **0.301** | **2.62 M** | **437 s** |

LoRA fine-tuning **nearly triples** the headline accuracy while training
only $\sim$0.07 % of the model's parameters in $\sim$8 minutes on a
single A100. The full discussion lives in `report/main.pdf`.

---

## Repository structure

```
mini3/
├── README.md
├── .gitignore
├── data/
│   ├── 01_data_preparation.ipynb        # download + EDA + question-type split
│   ├── 02_zero_shot_evaluation.ipynb    # BLIP-2 zero-shot on val subset
│   ├── 03_lora_finetuning.ipynb         # LoRA fine-tune (OCR-aware) + eval
│   ├── 04_prompt_engineering.ipynb      # 4-prompt comparison
│   ├── 05_ablation_studies.ipynb        # LoRA rank ablation
│   └── 06_evaluation_and_report_plots.ipynb  # tables + figures for the report
├── src/
│   ├── mini3_utils.py                   # answer normalisation, metrics, plots
│   └── experiments.py                   # zero-shot, LoRA, generation utilities
├── scripts/
│   ├── run_all_experiments.py           # run the full pipeline end-to-end
│   ├── make_plots_and_tables.py         # build figures referenced in the report
│   ├── make_numbers_tex.py              # generate report/numbers.tex from JSONs
│   └── build_notebooks.py               # (re)create the six numbered notebooks
├── outputs/                             # results JSON, prediction dumps, csv tables
├── plots/                               # PNG figures used in the report
├── hf_cache/                            # HuggingFace model + dataset cache
└── report/
    ├── main.tex
    ├── main.pdf
    ├── references.bib
    ├── numbers.tex                      # auto-generated, included by main.tex
    ├── acl2023.sty
    └── acl_natbib.bst
```

---

## Reproducing the results

### Prerequisites

* Python 3.10+, PyTorch 2.x with CUDA, an ~80 GB GPU (we used a single A100).
* `pip install transformers==4.46.3 peft==0.13.2 accelerate==1.1.1
  datasets==3.1.0 sacrebleu rouge_score nltk evaluate sentencepiece`
* About 5 GB of disk for the BLIP-2 weights plus ~3 GB for the cached
  TextVQA parquet shards (configured to live under `hf_cache/`).

### One-shot

```bash
export HF_HOME=$(pwd)/hf_cache
python scripts/run_all_experiments.py
python scripts/make_plots_and_tables.py
python scripts/make_numbers_tex.py
( cd report && pdflatex main && bibtex main && pdflatex main && pdflatex main )
```

The first command runs zero-shot evaluation (with both the BLIP-2 paper
prompt and the InstructBLIP TextVQA prompt), prompt engineering,
LoRA fine-tuning, and the LoRA-rank ablation. Each step caches its
result JSON, so re-running skips finished work unless you pass
`--overwrite`. Total GPU time is about 25 minutes.

### Notebook walk-through

The notebooks in `data/` are thin wrappers around the same pipeline
functions and are designed to be executed in order:

1. `01_data_preparation` — download `lmms-lab/textvqa`, EDA, save subset
   indices used by every downstream notebook.
2. `02_zero_shot_evaluation` — BLIP-2 zero-shot on the 1500-example
   validation subset.
3. `03_lora_finetuning` — LoRA r=8 fine-tune on 6000 train examples
   using the InstructBLIP OCR-augmented prompt; evaluate on the same
   1500 val examples.
4. `04_prompt_engineering` — four prompt templates compared on an 800
   val subset.
5. `05_ablation_studies` — LoRA rank `r ∈ {4, 8, 16}` ablation.
6. `06_evaluation_and_report_plots` — aggregate results into
   the figures and tables referenced in `report/main.tex`.

---

## Key engineering takeaways

Three subtle issues had to be debugged before LoRA actually worked:

1. **Half-precision training.** Loading BLIP-2 in `float16` and using a
   `GradScaler` caused gradient underflow that silently made training
   a no-op. Fix: load the backbone in `bfloat16`, hold the LoRA adapters
   in `float32`, and skip the gradient scaler entirely (bf16 has the
   dynamic range of fp32).

2. **Stop token mismatch.** OPT's tokenizer says the EOS token is id 2,
   but BLIP-2's bundled `generation_config.eos_token_id` is **50118**
   (the newline). Training labels need to end with id 50118 or the
   model will appear to learn at training time but ramble at inference.

3. **Prompt format mismatch between train and eval.** Preliminary
   fine-tunes that trained on `Question: {q} Answer:` and evaluated
   on the OCR-augmented InstructBLIP prompt (or vice versa) collapsed
   to predicting "yes" / "unanswerable" for almost every question.
   Mirroring the InstructBLIP TextVQA template during both training
   and evaluation resolved the collapse and produced the
   $\sim$3$\times$ headline gain.

These pitfalls and several smaller ones are documented in
§5 (``Pitfalls we encountered'') of the report.

---

## Report

The full write-up is in `report/main.tex` / `report/main.pdf`
(ACL 2023 format).
