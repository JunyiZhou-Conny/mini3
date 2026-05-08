"""TextVQA experiments: zero-shot eval, prompt engineering, LoRA fine-tuning."""
from __future__ import annotations

import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from mini3_utils import (
    DATASET_NAME, DEFAULT_SEED, HF_CACHE, OUTPUT_DIR,
    cache_subset_indices, categorise_question, compute_text_metrics,
    load_textvqa_split, normalize_answer, textvqa_accuracy, write_json,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# bf16 (A100): keeps fp32 range, avoids fp16 gradient underflow in LoRA training.
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32

DEFAULT_MODEL_ID = "Salesforce/blip2-opt-2.7b"
DEFAULT_PROMPT = "Question: {q} Answer:"
# beam=5 follows the BLIP-2 paper. We do not set length_penalty=-1 (which the
# paper uses for VQAv2 single-word answers) because on this checkpoint and on
# TextVQA it collapses to empty completions; we extract a short answer
# post-hoc instead in `evaluate_predictions`.
GEN_KW = dict(max_new_tokens=15, num_beams=5, do_sample=False)

import re as _re

_LEAD_PHRASES = [
    r"the\s+(?:word|letter|letters|name|number|numbers|brand|color|colour|"
    r"answer|year|month|day|date|time|word|words|phrase|text|sign|title)\s+",
    r"the\s+(?:word|letter|letters|name|number|numbers|brand|color|colour|"
    r"answer|year|month|day|date|time|word|words|phrase|text|sign|title)\s+(?:is|are|reads?|says?)\s+",
    r"the\s+",
    r"an?\s+",
    r"it\s+(?:is|reads?|says?)\s+",
    r"this\s+(?:is|reads?|says?)\s+",
]
_LEAD_RE = _re.compile(r"^(?:" + "|".join(_LEAD_PHRASES) + r")",
                        flags=_re.IGNORECASE)
_ANSWER_TAIL_RE = _re.compile(
    r"\b(?:is|are|reads?|says?|written|spelled|spells|spell|written|titled|named|called)\s+(.+?)$",
    flags=_re.IGNORECASE,
)
_QUOTE_CHARS = ' "\'`'


def _clean(s: str) -> str:
    return s.strip().strip(_QUOTE_CHARS).rstrip(".,!?:;").strip(_QUOTE_CHARS)


def extract_short_answer(text: str, max_words: int = 4) -> str:
    """Heuristic extractor: pull a short answer out of a verbose BLIP-2 reply.
    e.g. 'the brand of beer is guinness' -> 'guinness'."""
    if not text:
        return text
    s = _clean(text)
    if not s:
        return s

    def tail_cut(x: str) -> str:
        m = list(_ANSWER_TAIL_RE.finditer(x))
        if m:
            cand = _clean(m[-1].group(1))
            if cand and len(cand.split()) <= max_words:
                return cand
        return x

    cand = tail_cut(s)
    if cand != s and len(cand.split()) <= max_words:
        return cand

    stripped = _LEAD_RE.sub("", s).strip()
    if stripped and stripped != s:
        cand2 = tail_cut(stripped)
        if cand2 and len(cand2.split()) <= max_words:
            return _clean(cand2)
        if len(stripped.split()) <= max_words:
            return _clean(stripped)
        return _clean(" ".join(stripped.split()[-max_words:]))

    if len(s.split()) <= max_words:
        return s
    return " ".join(s.split()[-min(max_words, 2):])

# Reproducible subsets used across every experiment (seeded random shuffle).
SUBSETS = {
    "zero_shot_val": {"split": "validation", "n_take": 1500, "seed": DEFAULT_SEED},
    "finetune_eval_val": {"split": "validation", "n_take": 1500, "seed": DEFAULT_SEED},
    "finetune_train": {"split": "train", "n_take": 6000, "seed": DEFAULT_SEED},
    "prompt_eng_val": {"split": "validation", "n_take": 800, "seed": DEFAULT_SEED + 1},
    "ablation_eval_val": {"split": "validation", "n_take": 600, "seed": DEFAULT_SEED + 2},
    "ablation_train": {"split": "train", "n_take": 2500, "seed": DEFAULT_SEED + 2},
}


def get_subset(name: str):
    spec = SUBSETS[name]
    ds = load_textvqa_split(spec["split"])
    indices = cache_subset_indices(name, len(ds), spec["n_take"], spec["seed"])
    return ds.select(indices)


_MODEL_CACHE: dict = {}


def load_blip2(model_id: str = DEFAULT_MODEL_ID):
    from transformers import Blip2ForConditionalGeneration, Blip2Processor

    if model_id in _MODEL_CACHE:
        return _MODEL_CACHE[model_id]

    print(f"[load_blip2] loading {model_id}", flush=True)
    t0 = time.time()
    processor = Blip2Processor.from_pretrained(model_id, cache_dir=str(HF_CACHE))
    model = Blip2ForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=DTYPE,
        cache_dir=str(HF_CACHE),
    ).to(DEVICE)
    model.eval()
    print(f"[load_blip2] done in {time.time() - t0:.1f}s", flush=True)
    _MODEL_CACHE[model_id] = (model, processor)
    return model, processor


def build_prompt(question: str, ocr_tokens: Sequence[str] | None = None,
                 template: str = DEFAULT_PROMPT,
                 ocr_hint: bool = False, ocr_top_k: int = 16) -> str:
    """Render a prompt; with ocr_hint=True, prepend the InstructBLIP TextVQA
    'OCR tokens: ...' header (Dai et al. 2023, App. E)."""
    q = question.strip()
    base = template.format(q=q)
    if ocr_hint and ocr_tokens:
        ocr_clean = [t for t in ocr_tokens if t and any(ch.isalnum() for ch in t)]
        if ocr_clean:
            ocr_str = ", ".join(ocr_clean[:ocr_top_k])
            return f"OCR tokens: {ocr_str}. {base}"
    return base


@torch.no_grad()
def generate_answers(
    model,
    processor,
    examples,
    *,
    prompt_template: str = DEFAULT_PROMPT,
    ocr_hint: bool = False,
    batch_size: int = 8,
    progress_every: int = 200,
) -> list[str]:
    preds: list[str] = []
    n = len(examples)
    t0 = time.time()
    for start in range(0, n, batch_size):
        batch = examples[start: start + batch_size]
        images = [b["image"].convert("RGB") for b in batch]
        prompts = [
            build_prompt(b["question"], b.get("ocr_tokens"),
                         template=prompt_template, ocr_hint=ocr_hint)
            for b in batch
        ]
        inputs = processor(images=images, text=prompts, return_tensors="pt",
                           padding=True)
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        if "input_ids" in inputs:
            inputs["input_ids"] = inputs["input_ids"].long()
        if "attention_mask" in inputs:
            inputs["attention_mask"] = inputs["attention_mask"].long()
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(DTYPE)
        out = model.generate(**inputs, **GEN_KW)
        decoded = processor.batch_decode(out, skip_special_tokens=True)
        for prompt, dec in zip(prompts, decoded):
            ans = dec.strip()
            if ans.lower().startswith(prompt.lower()):
                ans = ans[len(prompt):].strip()
            # Trim at first newline or repeated marker; keep "." and ","
            # intact so multi-word answers like "go west" survive.
            for sep in ("\n", "Question:", "Long answer:", "Short answer:"):
                idx = ans.find(sep)
                if idx > 0:
                    ans = ans[:idx]
            preds.append(ans.strip(' "\''))
        if (start // batch_size) % max(1, progress_every // batch_size) == 0:
            elapsed = time.time() - t0
            eta = (elapsed / max(1, start + batch_size)) * (n - start - batch_size)
            print(f"  generated {min(start + batch_size, n):>5}/{n}  "
                  f"elapsed={elapsed:6.1f}s  eta={eta:6.1f}s", flush=True)
    return preds


def _contains_answer(prediction: str, gt_answers: Sequence[str]) -> int:
    """1 if any normalised gold answer is a token-level substring of the
    normalised prediction; measures perception independent of phrasing."""
    p = " " + normalize_answer(prediction) + " "
    for g in gt_answers:
        gn = " " + normalize_answer(g) + " "
        if gn.strip() and gn in p:
            return 1
    return 0


def evaluate_predictions(predictions: Sequence[str], examples) -> dict:
    """Score predictions both raw and after the short-answer extractor.
    The extracted variant is the primary TextVQA accuracy reported."""
    n = len(predictions)
    extracted = [extract_short_answer(p) for p in predictions]

    raw_accs, raw_em, raw_cont = [], [], []
    ext_accs, ext_em, ext_cont = [], [], []
    by_cat: dict[str, list[float]] = {}
    by_cat_contains: dict[str, list[float]] = {}
    for pred, pred_ext, ex in zip(predictions, extracted, examples):
        ans_list = list(ex["answers"])
        raw_accs.append(textvqa_accuracy(pred, ans_list))
        raw_em.append(float(any(normalize_answer(pred) == normalize_answer(g)
                                 for g in ans_list)))
        raw_cont.append(_contains_answer(pred, ans_list))

        a_ext = textvqa_accuracy(pred_ext, ans_list)
        ext_accs.append(a_ext)
        ext_em.append(float(any(normalize_answer(pred_ext) == normalize_answer(g)
                                 for g in ans_list)))
        ext_cont.append(_contains_answer(pred_ext, ans_list))

        cat = categorise_question(ex["question"])
        by_cat.setdefault(cat, []).append(a_ext)
        by_cat_contains.setdefault(cat, []).append(ext_cont[-1])

    metrics = compute_text_metrics(extracted,
                                    [list(ex["answers"]) for ex in examples])
    return {
        "n": n,
        "textvqa_accuracy": float(np.mean(ext_accs)),
        "exact_match_any": float(np.mean(ext_em)),
        "contains_answer": float(np.mean(ext_cont)),
        "raw_textvqa_accuracy": float(np.mean(raw_accs)),
        "raw_exact_match_any": float(np.mean(raw_em)),
        "raw_contains_answer": float(np.mean(raw_cont)),
        "by_category": {k: {"n": len(v), "acc": float(np.mean(v)),
                             "contains": float(np.mean(by_cat_contains[k]))}
                        for k, v in by_cat.items()},
        **metrics,
    }


def run_zero_shot(
    *, model_id: str = DEFAULT_MODEL_ID,
    subset_name: str = "zero_shot_val",
    prompt_template: str = DEFAULT_PROMPT,
    ocr_hint: bool = False,
    batch_size: int = 8,
    save_name: str = "zero_shot",
    overwrite: bool = False,
) -> dict:
    out_path = OUTPUT_DIR / f"{save_name}_results.json"
    pred_path = OUTPUT_DIR / f"{save_name}_predictions.json"
    if out_path.exists() and pred_path.exists() and not overwrite:
        with open(out_path) as fh:
            return json.load(fh)
    examples = get_subset(subset_name)
    examples = list(examples)
    model, processor = load_blip2(model_id)
    t0 = time.time()
    preds = generate_answers(model, processor, examples,
                             prompt_template=prompt_template,
                             ocr_hint=ocr_hint, batch_size=batch_size)
    runtime = time.time() - t0
    metrics = evaluate_predictions(preds, examples)
    metrics.update({
        "model_id": model_id, "subset": subset_name,
        "prompt_template": prompt_template, "ocr_hint": ocr_hint,
        "runtime_s": runtime,
    })
    write_json(metrics, out_path)
    write_json([
        {"question_id": int(ex["question_id"]), "image_id": ex["image_id"],
         "question": ex["question"], "answers": list(ex["answers"]),
         "prediction": p}
        for ex, p in zip(examples, preds)
    ], pred_path)
    print(f"[zero_shot] {save_name} acc={metrics['textvqa_accuracy']:.4f} "
          f"em_any={metrics['exact_match_any']:.4f} time={runtime:.1f}s")
    return metrics


class _BlipTextVQADataset(Dataset):
    def __init__(self, examples, processor, prompt_template=DEFAULT_PROMPT,
                 use_ocr_hint: bool = False):
        self.examples = examples
        self.processor = processor
        self.prompt_template = prompt_template
        self.use_ocr_hint = use_ocr_hint

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        ans = Counter(ex["answers"]).most_common(1)[0][0]
        prompt = build_prompt(
            ex["question"],
            ocr_tokens=ex.get("ocr_tokens") if self.use_ocr_hint else None,
            template=self.prompt_template,
            ocr_hint=self.use_ocr_hint,
        )
        return {"image": ex["image"].convert("RGB"),
                "prompt": prompt,
                "answer": ans}


def _collate_train(batch, processor, max_seq_len: int = 64,
                    stop_token_id: int = 50118):
    """Build (input_ids, labels) by concatenating tokenised prompt and answer
    plus a stop token, then right-padding. Labels mask everything except the
    answer span + stop token. stop_token_id=50118 is the token BLIP-2's
    bundled generation_config terminates on (NOT the OPT EOS id 2)."""
    import torch

    tok = processor.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 1

    images = [b["image"] for b in batch]
    prompts = [b["prompt"] for b in batch]
    answers = [" " + b["answer"] for b in batch]

    prompt_ids = tok(prompts, add_special_tokens=True)["input_ids"]
    answer_ids = tok(answers, add_special_tokens=False)["input_ids"]

    seqs, labels_list = [], []
    for p, a in zip(prompt_ids, answer_ids):
        a = list(a) + [stop_token_id]
        ids = list(p) + a
        ids = ids[:max_seq_len]
        labs = [-100] * min(len(p), len(ids)) + a[: max(0, max_seq_len - len(p))]
        labs = labs[:len(ids)]
        seqs.append(ids)
        labels_list.append(labs)

    max_len = max(len(s) for s in seqs)
    input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    attn = torch.zeros((len(seqs), max_len), dtype=torch.long)
    labels = torch.full((len(seqs), max_len), -100, dtype=torch.long)
    for i, (ids, lbl) in enumerate(zip(seqs, labels_list)):
        input_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        attn[i, :len(ids)] = 1
        labels[i, :len(lbl)] = torch.tensor(lbl, dtype=torch.long)

    pixel_values = processor.image_processor(
        images=images, return_tensors="pt"
    )["pixel_values"]
    return {
        "pixel_values": pixel_values,
        "input_ids": input_ids,
        "attention_mask": attn,
        "labels": labels,
    }


def lora_finetune(
    *, model_id: str = DEFAULT_MODEL_ID,
    train_subset: str = "finetune_train",
    eval_subset: str = "finetune_eval_val",
    lora_r: int = 8, lora_alpha: int = 16, lora_dropout: float = 0.05,
    target_modules: Sequence[str] = ("q_proj", "v_proj"),
    epochs: int = 1, lr: float = 2e-4,
    batch_size: int = 4, grad_accum: int = 4,
    save_name: str = "lora_r8",
    eval_batch_size: int = 8,
    overwrite: bool = False,
    n_train_override: int | None = None,
    use_ocr_hint: bool = False,
    prompt_template: str = DEFAULT_PROMPT,
) -> dict:
    """LoRA-finetune the OPT language model inside BLIP-2; eval at the end."""
    from peft import LoraConfig, get_peft_model

    out_path = OUTPUT_DIR / f"{save_name}_results.json"
    if out_path.exists() and not overwrite:
        with open(out_path) as fh:
            return json.load(fh)

    train_examples = list(get_subset(train_subset))
    if n_train_override is not None:
        train_examples = train_examples[:n_train_override]
    eval_examples = list(get_subset(eval_subset))
    print(f"[lora_finetune] train={len(train_examples)} eval={len(eval_examples)}")

    model, processor = load_blip2(model_id)
    for p in model.parameters():
        p.requires_grad = False
    lcfg = LoraConfig(
        r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
        bias="none", target_modules=list(target_modules),
        task_type="CAUSAL_LM",
    )
    model.language_model = get_peft_model(model.language_model, lcfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[lora_finetune] trainable params: {trainable:,} / {total:,} "
          f"({100*trainable/total:.3f}%)")

    train_ds = _BlipTextVQADataset(train_examples, processor,
                                    prompt_template=prompt_template,
                                    use_ocr_hint=use_ocr_hint)
    loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=2,
        collate_fn=lambda b: _collate_train(b, processor),
    )

    # LoRA adapters in fp32 for stability; base model stays in bf16.
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr,
        weight_decay=1e-4,
    )
    total_steps = max(1, (len(loader) * epochs) // grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=total_steps)

    train_history = []
    model.train()
    step = 0
    t_train = time.time()
    for epoch in range(epochs):
        running = 0.0
        for i, batch in enumerate(loader):
            for k in batch:
                batch[k] = batch[k].to(DEVICE)
            batch["pixel_values"] = batch["pixel_values"].to(DTYPE)
            # bf16 has fp32 range, no GradScaler needed.
            with torch.amp.autocast("cuda", enabled=DEVICE == "cuda",
                                     dtype=DTYPE):
                out = model(**batch)
                loss = out.loss / grad_accum
            loss.backward()
            running += float(loss.detach()) * grad_accum
            if (i + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                optim.step()
                optim.zero_grad(set_to_none=True)
                scheduler.step()
                step += 1
            if (i + 1) % 50 == 0:
                avg_loss = running / (i + 1)
                lr_now = scheduler.get_last_lr()[0]
                print(f"  epoch={epoch+1} step={i+1}/{len(loader)} "
                      f"loss={avg_loss:.4f} lr={lr_now:.2e} "
                      f"elapsed={(time.time()-t_train):.1f}s", flush=True)
                train_history.append({"epoch": epoch + 1, "step": i + 1,
                                       "loss": avg_loss, "lr": lr_now})
        print(f"  end of epoch {epoch+1}: avg_loss={running/len(loader):.4f}",
              flush=True)
    train_runtime = time.time() - t_train

    # Eval with the SAME prompt format used in training.
    model.eval()
    t_eval = time.time()
    preds = generate_answers(model, processor, eval_examples,
                             prompt_template=prompt_template,
                             ocr_hint=use_ocr_hint,
                             batch_size=eval_batch_size)
    eval_runtime = time.time() - t_eval
    metrics = evaluate_predictions(preds, eval_examples)
    metrics.update({
        "model_id": model_id,
        "lora_r": lora_r, "lora_alpha": lora_alpha,
        "target_modules": list(target_modules),
        "epochs": epochs, "lr": lr,
        "batch_size": batch_size, "grad_accum": grad_accum,
        "train_examples": len(train_examples),
        "eval_examples": len(eval_examples),
        "train_runtime_s": train_runtime,
        "eval_runtime_s": eval_runtime,
        "trainable_params": trainable,
        "total_params": total,
        "train_history": train_history,
    })
    write_json(metrics, out_path)
    pred_path = OUTPUT_DIR / f"{save_name}_predictions.json"
    write_json([
        {"question_id": int(ex["question_id"]), "image_id": ex["image_id"],
         "question": ex["question"], "answers": list(ex["answers"]),
         "prediction": p}
        for ex, p in zip(eval_examples, preds)
    ], pred_path)

    # Merge LoRA into the base model and drop the cached entry, so the next
    # caller of `load_blip2` gets a clean checkpoint.
    try:
        model.language_model = model.language_model.merge_and_unload()
    except Exception:
        pass
    _MODEL_CACHE.pop(model_id, None)
    print(f"[lora_finetune] {save_name} acc={metrics['textvqa_accuracy']:.4f} "
          f"train={train_runtime:.1f}s eval={eval_runtime:.1f}s")
    return metrics


def reload_model_fresh(model_id: str = DEFAULT_MODEL_ID):
    if model_id in _MODEL_CACHE:
        m, _ = _MODEL_CACHE[model_id]
        del _MODEL_CACHE[model_id]
        del m
        torch.cuda.empty_cache()
