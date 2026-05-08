"""Generate the six numbered notebooks under `data/`."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.splitlines(keepends=True)}


def make_notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


PRELUDE = """import os, sys, json, warnings
warnings.filterwarnings('ignore')
ROOT = '/n/holylabs/mooney_lab/Lab/junyizhou/mini3'
os.environ.setdefault('HF_HOME', f'{ROOT}/hf_cache')
sys.path.insert(0, f'{ROOT}/src')
import matplotlib.pyplot as plt
from IPython.display import Image, display
"""


# ---- 01 - Data preparation ----------------------------------------------------

NB1 = [
    md("# 01 - Data Preparation\n\n"
        "Download the TextVQA dataset (`lmms-lab/textvqa`) and pin a fixed\n"
        "set of subset indices that every later notebook reuses."),
    code(PRELUDE),
    code("from mini3_utils import load_textvqa_split, cache_subset_indices, categorise_question\n"
         "from experiments import SUBSETS\n\n"
         "splits = {}\n"
         "for split in ['train', 'validation']:\n"
         "    ds = load_textvqa_split(split)\n"
         "    splits[split] = ds\n"
         "    print(f'{split}: {len(ds):>7,} examples')\n"),
    md("Build (or re-load) the seeded subsets used across experiments."),
    code("for name, spec in SUBSETS.items():\n"
         "    n_total = len(splits[spec['split']])\n"
         "    idx = cache_subset_indices(name, n_total, spec['n_take'], spec['seed'])\n"
         "    print(f'{name:25s} split={spec[\"split\"]:<10s} take={len(idx):>5d} of {n_total:>6d}')\n"),
    md("Question-category breakdown using a small keyword classifier."),
    code("from collections import Counter\n"
         "import pandas as pd\n"
         "val = splits['validation']\n"
         "cats = Counter(categorise_question(q) for q in val['question'])\n"
         "df = pd.DataFrame(sorted(cats.items(), key=lambda kv: -kv[1]),\n"
         "                  columns=['category','count'])\n"
         "df['fraction'] = df['count'] / df['count'].sum()\n"
         "df.style.format({'fraction':'{:.1%}'})\n"),
    code("import seaborn as sns\n"
         "import matplotlib.pyplot as plt\n"
         "fig, ax = plt.subplots(figsize=(6,3.5))\n"
         "sns.barplot(data=df, x='category', y='count', ax=ax,\n"
         "            color='#4a90d9')\n"
         "ax.set_title('TextVQA validation questions by category')\n"
         "for i,v in enumerate(df['count']):\n"
         "    ax.text(i, v, str(v), ha='center', va='bottom', fontsize=8)\n"
         "plt.xticks(rotation=20, ha='right')\n"
         "plt.tight_layout()\n"
         "plt.savefig(f'{ROOT}/plots/question_categories.png', dpi=180)\n"
         "plt.show()\n"),
    md("Three random validation examples, including the OCR tokens that\n"
        "the dataset ships with."),
    code("import random\n"
         "random.seed(0)\n"
         "for ex in [val[i] for i in random.sample(range(len(val)), 3)]:\n"
         "    print('Q:', ex['question'])\n"
         "    print('Answers:', ex['answers'][:3], '...')\n"
         "    print('OCR tokens:', ex['ocr_tokens'])\n"
         "    print()\n"),
]


# ---- 02 - Zero-shot evaluation ------------------------------------------------

NB2 = [
    md("# 02 - Zero-shot BLIP-2 OPT-2.7B\n\n"
        "Evaluate the unmodified `Salesforce/blip2-opt-2.7b` checkpoint on the\n"
        "1500-example validation subset. Default prompt is the BLIP-2 paper\n"
        "prompt `Question: {q} Answer:`; decoding is beam-search width 5,\n"
        "max_new_tokens=15."),
    code(PRELUDE),
    code("from experiments import run_zero_shot, DEFAULT_PROMPT, DEFAULT_MODEL_ID, GEN_KW\n"
         "print('model :', DEFAULT_MODEL_ID)\n"
         "print('prompt:', repr(DEFAULT_PROMPT))\n"
         "print('decoding:', GEN_KW)\n"),
    code("# `run_zero_shot` skips inference if outputs/zero_shot_blip2_q_a_results.json exists.\n"
         "metrics = run_zero_shot(save_name='zero_shot_blip2_q_a', batch_size=12)\n"
         "for k in ['n','textvqa_accuracy','exact_match_any','contains_answer',\n"
         "         'bleu1','bleu4','meteor','rougeL','runtime_s']:\n"
         "    print(f'  {k:>17s}: {metrics[k]}')\n"),
    md("Per-category accuracy."),
    code("import pandas as pd\n"
         "rows = [{'category': k, 'n': v['n'], 'acc': v['acc'], 'contains': v['contains']}\n"
         "        for k,v in metrics['by_category'].items()]\n"
         "pd.DataFrame(rows).sort_values('n', ascending=False)\n"),
    md("A few example predictions."),
    code("preds = json.load(open(f'{ROOT}/outputs/zero_shot_blip2_q_a_predictions.json'))\n"
         "for p in preds[:8]:\n"
         "    print('Q :', p['question'])\n"
         "    print('GT:', p['answers'][:3])\n"
         "    print('M :', p['prediction'])\n"
         "    print()\n"),
]


# ---- 03 - LoRA fine-tuning ----------------------------------------------------

NB3 = [
    md("# 03 - LoRA Fine-tuning\n\n"
        "LoRA adapters on the OPT q_proj and v_proj projections (r=8, alpha=16,\n"
        "dropout=0.05). Vision encoder and Q-Former stay frozen. Inputs follow\n"
        "the InstructBLIP TextVQA prompt:\n\n"
        "    OCR tokens: t1, t2, ... Question: {q} Short answer: {a} <STOP>\n\n"
        "where the stop token is BLIP-2's bundled `eos_token_id` (id 50118),\n"
        "which is what `model.generate` actually halts on."),
    code(PRELUDE),
    code("from experiments import lora_finetune\n"
         "metrics = lora_finetune(\n"
         "    save_name='lora_r8_full',\n"
         "    train_subset='finetune_train',\n"
         "    eval_subset='finetune_eval_val',\n"
         "    lora_r=8, lora_alpha=16,\n"
         "    epochs=2, lr=2e-4,\n"
         "    batch_size=4, grad_accum=4,\n"
         "    eval_batch_size=12,\n"
         "    use_ocr_hint=True,\n"
         "    prompt_template='Question: {q} Short answer:',\n"
         ")\n"
         "for k in ['n','textvqa_accuracy','exact_match_any','contains_answer',\n"
         "         'bleu1','bleu4','meteor','rougeL',\n"
         "         'train_runtime_s','eval_runtime_s',\n"
         "         'trainable_params','total_params']:\n"
         "    print(f'  {k:>17s}: {metrics[k]}')\n"),
    md("Training-loss trajectory."),
    code("hist = metrics['train_history']\n"
         "if hist:\n"
         "    import matplotlib.pyplot as plt\n"
         "    plt.figure(figsize=(5,2.8))\n"
         "    plt.plot([h['step'] for h in hist], [h['loss'] for h in hist])\n"
         "    plt.xlabel('step'); plt.ylabel('LM CE loss')\n"
         "    plt.title('LoRA r=8 training loss (every 50 steps)')\n"
         "    plt.tight_layout(); plt.show()\n"),
    md("Side-by-side with the zero-shot baseline."),
    code("zs = json.load(open(f'{ROOT}/outputs/zero_shot_blip2_q_a_results.json'))\n"
         "import pandas as pd\n"
         "rows = []\n"
         "for label, src in [('Zero-shot', zs), ('LoRA r=8', metrics)]:\n"
         "    rows.append({'setting': label,\n"
         "                 'TextVQA acc': src['textvqa_accuracy'],\n"
         "                 'Exact match': src['exact_match_any'],\n"
         "                 'Contains-ans': src['contains_answer'],\n"
         "                 'BLEU-1': src['bleu1'],\n"
         "                 'METEOR': src['meteor'],\n"
         "                 'ROUGE-L': src['rougeL']})\n"
         "pd.DataFrame(rows).set_index('setting').round(4)\n"),
    md("Examples where LoRA flips a wrong zero-shot prediction to a correct one."),
    code("from mini3_utils import normalize_answer\n"
         "zs_preds = {p['question_id']: p for p in json.load(open(f'{ROOT}/outputs/zero_shot_blip2_q_a_predictions.json'))}\n"
         "lo_preds = {p['question_id']: p for p in json.load(open(f'{ROOT}/outputs/lora_r8_full_predictions.json'))}\n"
         "fixes = 0\n"
         "for qid, lp in lo_preds.items():\n"
         "    zp = zs_preds.get(qid)\n"
         "    if zp is None: continue\n"
         "    z_ok = any(normalize_answer(g)==normalize_answer(zp['prediction']) for g in zp['answers'])\n"
         "    l_ok = any(normalize_answer(g)==normalize_answer(lp['prediction']) for g in lp['answers'])\n"
         "    if l_ok and not z_ok and fixes < 6:\n"
         "        print('Q :', lp['question'])\n"
         "        print('GT:', lp['answers'][:2])\n"
         "        print('ZS:', zp['prediction'])\n"
         "        print('LR:', lp['prediction'])\n"
         "        print()\n"
         "        fixes += 1\n"
         "print(f'Showed {fixes} LoRA-fixes-zero-shot examples')\n"),
]


# ---- 04 - Prompt engineering --------------------------------------------------

NB4 = [
    md("# 04 - Prompt Engineering\n\n"
        "Without changing model weights, four prompt templates are run on the\n"
        "same 800-example validation subset:\n\n"
        "1. baseline: `Question: {q} Answer:`\n"
        "2. short_answer: `Question: {q} Short answer:`\n"
        "3. read_text: `Read the text in this image and answer briefly. Question: {q} Answer:`\n"
        "4. ocr_hint: the InstructBLIP TextVQA prompt with the gold OCR\n"
        "   tokens prepended."),
    code(PRELUDE),
    code("import pandas as pd\n"
         "rows = []\n"
         "for name in ['baseline_q_a','short_answer','read_text','ocr_hint']:\n"
         "    res = json.load(open(f'{ROOT}/outputs/prompt_{name}_results.json'))\n"
         "    rows.append({\n"
         "        'prompt': name,\n"
         "        'TextVQA acc': res['textvqa_accuracy'],\n"
         "        'Contains-ans': res['contains_answer'],\n"
         "        'BLEU-1': res['bleu1'],\n"
         "        'ROUGE-L': res['rougeL'],\n"
         "        'METEOR': res['meteor'],\n"
         "        'Runtime (s)': res['runtime_s'],\n"
         "    })\n"
         "df = pd.DataFrame(rows).set_index('prompt')\n"
         "df.round(4)\n"),
    code("import matplotlib.pyplot as plt\n"
         "fig, ax = plt.subplots(figsize=(7,3.5))\n"
         "df[['TextVQA acc','Contains-ans','BLEU-1','ROUGE-L']].plot(kind='bar', ax=ax)\n"
         "ax.set_ylabel('metric')\n"
         "ax.set_title('Prompt engineering (n=800 val)')\n"
         "plt.xticks(rotation=15, ha='right')\n"
         "plt.tight_layout()\n"
         "plt.savefig(f'{ROOT}/plots/prompt_engineering.png', dpi=180)\n"
         "plt.show()\n"),
    md("The InstructBLIP-style `ocr_hint` variant (which both adds OCR tokens\n"
        "and switches the preamble to `Short answer:`) is the clear winner on\n"
        "this subset. Either intervention alone gives only marginal gains."),
]


# ---- 05 - Ablation studies ----------------------------------------------------

NB5 = [
    md("# 05 - LoRA Rank Ablation\n\n"
        "Vary LoRA rank $r \\in \\{4, 8, 16\\}$ with all other knobs held\n"
        "fixed (epochs=2, lr=2e-4, target_modules=q_proj+v_proj). Ablation\n"
        "runs use a smaller training budget (2500 train, 600 val) than the\n"
        "main r=8 run; the r=8 row from notebook 03 is shown only for context."),
    code(PRELUDE),
    code("import pandas as pd\n"
         "rows = []\n"
         "for name in ['lora_r4_ablation','lora_r8_full','lora_r16_ablation']:\n"
         "    res = json.load(open(f'{ROOT}/outputs/{name}_results.json'))\n"
         "    rows.append({\n"
         "        'name': name,\n"
         "        'lora_r': res['lora_r'],\n"
         "        'trainable params (M)': res['trainable_params']/1e6,\n"
         "        'train_n': res['train_examples'],\n"
         "        'TextVQA acc': res['textvqa_accuracy'],\n"
         "        'Exact match': res['exact_match_any'],\n"
         "        'Contains-ans': res['contains_answer'],\n"
         "        'BLEU-1': res['bleu1'],\n"
         "        'ROUGE-L': res['rougeL'],\n"
         "        'train_runtime_s': res['train_runtime_s'],\n"
         "    })\n"
         "df = pd.DataFrame(rows).sort_values('lora_r').set_index('lora_r')\n"
         "df.round(4)\n"),
    code("import matplotlib.pyplot as plt\n"
         "fig, axes = plt.subplots(1,2,figsize=(8,3))\n"
         "axes[0].plot(df.index, df['TextVQA acc'], 'o-', label='TextVQA acc')\n"
         "axes[0].plot(df.index, df['Exact match'], 's--', label='Exact match')\n"
         "axes[0].plot(df.index, df['Contains-ans'], '^-', label='Contains')\n"
         "axes[0].set_xlabel('LoRA rank r'); axes[0].set_xticks(df.index.tolist())\n"
         "axes[0].set_title('Accuracy vs rank')\n"
         "axes[0].legend(fontsize=8)\n"
         "axes[1].plot(df.index, df['BLEU-1'], 'o-', label='BLEU-1')\n"
         "axes[1].plot(df.index, df['ROUGE-L'], 's--', label='ROUGE-L')\n"
         "axes[1].set_xlabel('LoRA rank r'); axes[1].set_xticks(df.index.tolist())\n"
         "axes[1].set_title('Text similarity vs rank')\n"
         "axes[1].legend(fontsize=8)\n"
         "plt.tight_layout()\n"
         "plt.savefig(f'{ROOT}/plots/lora_ablation.png', dpi=180)\n"
         "plt.show()\n"),
]


# ---- 06 - Aggregated plots ----------------------------------------------------

NB6 = [
    md("# 06 - Report Plots\n\n"
        "Run the plotting script and display the figures embedded in\n"
        "`report/main.tex`."),
    code(PRELUDE),
    code("import subprocess, os\n"
         "subprocess.run(['python', f'{ROOT}/scripts/make_plots_and_tables.py'],\n"
         "               check=True, env={**os.environ})\n"),
    md("Main comparison."),
    code("display(Image(f'{ROOT}/plots/main_comparison.png'))\n"),
    md("Per-category accuracy."),
    code("display(Image(f'{ROOT}/plots/per_category.png'))\n"),
    md("Prompt engineering."),
    code("display(Image(f'{ROOT}/plots/prompt_engineering.png'))\n"),
    md("LoRA rank ablation."),
    code("display(Image(f'{ROOT}/plots/lora_ablation.png'))\n"),
    md("LoRA loss curves."),
    code("display(Image(f'{ROOT}/plots/lora_loss_curves.png'))\n"),
    md("Qualitative gallery (LoRA fixes vs zero-shot)."),
    code("display(Image(f'{ROOT}/plots/qualitative_gallery.png'))\n"),
    md("Summary table written by `make_plots_and_tables.py`."),
    code("import pandas as pd\n"
         "pd.read_csv(f'{ROOT}/outputs/main_table.csv').round(4)\n"),
]


def write(name: str, cells: list[dict]) -> None:
    p = DATA / name
    with open(p, "w") as fh:
        json.dump(make_notebook(cells), fh, indent=1)
    print(f"  wrote {p}")


def main() -> None:
    write("01_data_preparation.ipynb",      NB1)
    write("02_zero_shot_evaluation.ipynb",  NB2)
    write("03_lora_finetuning.ipynb",       NB3)
    write("04_prompt_engineering.ipynb",    NB4)
    write("05_ablation_studies.ipynb",      NB5)
    write("06_evaluation_and_report_plots.ipynb", NB6)


if __name__ == "__main__":
    main()
