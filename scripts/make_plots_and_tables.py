"""Build all figures + summary tables from the JSONs in outputs/."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from mini3_utils import OUTPUT_DIR, PLOT_DIR  # noqa: E402

sns.set_theme(style="whitegrid", context="paper")


def _load_results(name: str) -> dict | None:
    p = OUTPUT_DIR / f"{name}_results.json"
    if not p.exists():
        return None
    with open(p) as fh:
        return json.load(fh)


def _maybe(value, key, default=None):
    if value is None:
        return default
    return value.get(key, default)


def main_table_data() -> pd.DataFrame:
    rows = []
    z = _load_results("zero_shot_blip2_q_a")
    if z:
        rows.append({"setting": "Zero-shot (Q&A prompt)", **_summary_row(z)})
    z2 = _load_results("zero_shot_blip2_ocr_hint")
    if z2:
        rows.append({"setting": "Zero-shot (+OCR hint)", **_summary_row(z2)})
    lora = _load_results("lora_r8_full")
    if lora:
        rows.append({"setting": "LoRA r=8 fine-tune", **_summary_row(lora)})
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "main_table.csv", index=False)
    return df


def _summary_row(res: dict) -> dict:
    return {
        "n": res.get("n"),
        "acc": res.get("textvqa_accuracy"),
        "em":  res.get("exact_match_any"),
        "contains": res.get("contains_answer"),
        "bleu1": res.get("bleu1"),
        "bleu4": res.get("bleu4"),
        "meteor": res.get("meteor"),
        "rougeL": res.get("rougeL"),
        "runtime": res.get("runtime_s") or
                    (res.get("train_runtime_s", 0) + res.get("eval_runtime_s", 0)),
    }


def plot_main_comparison(df: pd.DataFrame, out: Path) -> None:
    metrics = ["acc", "contains", "bleu1", "meteor", "rougeL"]
    pretty = {"acc": "TextVQA Acc",
              "contains": "Contains-answer",
              "bleu1": "BLEU-1",
              "meteor": "METEOR",
              "rougeL": "ROUGE-L"}
    fig, axes = plt.subplots(1, len(metrics), figsize=(11, 3.0), sharey=False)
    for ax, m in zip(axes, metrics):
        ax.bar(df["setting"], df[m], color=["#4a90d9", "#88b04b", "#f08e3c"][:len(df)])
        ax.set_title(pretty[m])
        ax.set_ylim(0, max(0.05, df[m].max() * 1.2))
        ax.set_xticklabels(df["setting"], rotation=18, ha="right", fontsize=7)
        for i, v in enumerate(df[m]):
            ax.text(i, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_per_category(out: Path) -> None:
    cells = {}
    for name, label in [("zero_shot_blip2_q_a", "Zero-shot"),
                         ("zero_shot_blip2_ocr_hint", "+OCR hint"),
                         ("lora_r8_full", "LoRA r=8")]:
        res = _load_results(name)
        if not res:
            continue
        for cat, info in res.get("by_category", {}).items():
            cells.setdefault(cat, {})[label] = info["acc"]
    if not cells:
        return
    df = pd.DataFrame(cells).T.fillna(0.0)
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * max(3, len(df)) + 1.5))
    sns.heatmap(df, annot=True, fmt=".3f", cmap="YlGnBu",
                vmin=0, vmax=max(0.6, df.values.max()),
                ax=ax, cbar_kws={"label": "TextVQA accuracy"})
    ax.set_title("Per-category accuracy")
    ax.set_xlabel(""); ax.set_ylabel("Question category")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_prompt_engineering(out: Path) -> dict:
    cells = {}
    for name in ["prompt_baseline_q_a", "prompt_short_answer",
                 "prompt_read_text", "prompt_ocr_hint"]:
        res = _load_results(name)
        if not res:
            continue
        cells[name.replace("prompt_", "")] = {
            "TextVQA acc": res["textvqa_accuracy"],
            "Contains-answer": res["contains_answer"],
            "BLEU-1": res["bleu1"],
            "ROUGE-L": res["rougeL"],
        }
    if not cells:
        return {}
    df = pd.DataFrame(cells).T
    df.to_csv(OUTPUT_DIR / "prompt_engineering.csv")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    df.plot(kind="bar", ax=ax)
    ax.set_ylabel("metric")
    ax.set_title("Prompt-engineering ablation (n=800 val)")
    ax.set_xticklabels(df.index, rotation=15, ha="right")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return cells


def plot_lora_ablation(out: Path) -> dict:
    rows = []
    for name in ["lora_r4_ablation", "lora_r8_full", "lora_r16_ablation"]:
        res = _load_results(name)
        if not res:
            continue
        rows.append({
            "name": name,
            "lora_r": res.get("lora_r"),
            "trainable": res.get("trainable_params", 0),
            "n_train": res.get("train_examples", 0),
            "acc": res["textvqa_accuracy"],
            "em": res["exact_match_any"],
            "contains": res["contains_answer"],
            "bleu1": res["bleu1"],
            "rougeL": res["rougeL"],
            "train_runtime": res.get("train_runtime_s", 0),
        })
    if not rows:
        return {}
    df = pd.DataFrame(rows).sort_values("lora_r")
    df.to_csv(OUTPUT_DIR / "lora_ablation.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.0))
    axes[0].plot(df["lora_r"], df["acc"], "o-", label="TextVQA acc")
    axes[0].plot(df["lora_r"], df["em"], "s--", label="Exact match")
    axes[0].plot(df["lora_r"], df["contains"], "^-", label="Contains answer")
    axes[0].set_xlabel("LoRA rank r")
    axes[0].set_ylabel("metric")
    axes[0].set_title("LoRA rank vs. accuracy")
    axes[0].legend(fontsize=8)
    axes[0].set_xticks(df["lora_r"])
    axes[1].plot(df["lora_r"], df["bleu1"], "o-", label="BLEU-1")
    axes[1].plot(df["lora_r"], df["rougeL"], "s--", label="ROUGE-L")
    axes[1].set_xlabel("LoRA rank r")
    axes[1].set_title("Text-similarity metrics")
    axes[1].legend(fontsize=8)
    axes[1].set_xticks(df["lora_r"])
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return df.to_dict(orient="records")


def plot_loss_curves(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.2))
    found = False
    for label, name, ls in [("r=4", "lora_r4_ablation", "--"),
                              ("r=8", "lora_r8_full",        "-"),
                              ("r=16", "lora_r16_ablation",  ":")]:
        res = _load_results(name)
        if not res:
            continue
        hist = res.get("train_history") or []
        if not hist:
            continue
        steps = [h["step"] for h in hist]
        loss = [h["loss"] for h in hist]
        ax.plot(steps, loss, ls, label=f"LoRA {label}", lw=1.6)
        found = True
    if not found:
        plt.close(fig)
        return
    ax.set_xlabel("step")
    ax.set_ylabel("training loss (LM CE)")
    ax.set_title("LoRA fine-tuning loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_qualitative(out: Path, n_show: int = 9) -> None:
    z_pred_path = OUTPUT_DIR / "zero_shot_blip2_q_a_predictions.json"
    l_pred_path = OUTPUT_DIR / "lora_r8_full_predictions.json"
    if not (z_pred_path.exists() and l_pred_path.exists()):
        return
    with open(z_pred_path) as fh:
        z_preds = {p["question_id"]: p for p in json.load(fh)}
    with open(l_pred_path) as fh:
        l_preds = {p["question_id"]: p for p in json.load(fh)}

    common = sorted(set(z_preds) & set(l_preds))
    # Pick examples where LoRA flips the prediction (correct vs incorrect).
    from mini3_utils import normalize_answer

    def is_correct(pred, golds):
        p = normalize_answer(pred)
        return any(normalize_answer(g) == p for g in golds)

    interesting = []
    for qid in common:
        z, l = z_preds[qid], l_preds[qid]
        z_ok = is_correct(z["prediction"], z["answers"])
        l_ok = is_correct(l["prediction"], l["answers"])
        if l_ok and not z_ok:
            interesting.append((qid, "LoRA fixes"))
        elif not l_ok and z_ok:
            interesting.append((qid, "LoRA breaks"))
    if len(interesting) < n_show:
        leftovers = [(q, "(both wrong)") for q in common if (q, "LoRA fixes") not in
                      [(x[0], x[1]) for x in interesting]]
        interesting += leftovers[: n_show - len(interesting)]

    interesting = interesting[:n_show]
    if not interesting:
        return

    sys.path.insert(0, str(ROOT / "src"))
    from experiments import get_subset
    eval_examples = list(get_subset("finetune_eval_val"))
    by_qid = {int(ex["question_id"]): ex for ex in eval_examples}

    cols = 3
    rows = (n_show + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(11, 3.2 * rows))
    axes = np.atleast_2d(axes)
    for ax, (qid, reason) in zip(axes.flat, interesting):
        if qid not in by_qid:
            ax.axis("off"); continue
        ex = by_qid[qid]
        img = ex["image"].convert("RGB")
        ax.imshow(img)
        ax.axis("off")
        z_pred = z_preds[qid]["prediction"]
        l_pred = l_preds[qid]["prediction"]
        gold = ex["answers"][0]
        ax.set_title(f"Q: {ex['question']}\nGold: {gold} | {reason}\n"
                     f"ZS: {z_pred[:40]} | LoRA: {l_pred[:40]}",
                     fontsize=7)
    for ax in axes.flat[len(interesting):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main() -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    df = main_table_data()
    print("Main table:")
    if not df.empty:
        print(df.to_string(index=False))
        plot_main_comparison(df, PLOT_DIR / "main_comparison.png")
    plot_per_category(PLOT_DIR / "per_category.png")
    plot_prompt_engineering(PLOT_DIR / "prompt_engineering.png")
    plot_lora_ablation(PLOT_DIR / "lora_ablation.png")
    plot_loss_curves(PLOT_DIR / "lora_loss_curves.png")
    plot_qualitative(PLOT_DIR / "qualitative_gallery.png")
    print("\nWrote plots to", PLOT_DIR)


if __name__ == "__main__":
    main()
