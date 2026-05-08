"""Run every TextVQA experiment end-to-end.

Order:
  1. zero-shot BLIP-2 with `Question: {q} Answer:`
  2. zero-shot BLIP-2 with the InstructBLIP TextVQA prompt (OCR tokens)
  3. prompt-engineering ablation (4 prompt variants, 800 val examples)
  4. LoRA fine-tune r=8 on 6k train, evaluated on 1.5k val
  5. LoRA rank ablation r in {4, 16}

Each step caches its result JSON under outputs/ and is skipped on re-run
unless --overwrite is passed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from experiments import (  # noqa: E402
    DEFAULT_PROMPT, lora_finetune, run_zero_shot, reload_model_fresh,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--skip", nargs="*", default=[],
                   choices=["zero_shot", "ocr_hint", "prompt_eng",
                            "lora", "ablation"])
    args = p.parse_args()

    if "zero_shot" not in args.skip:
        print("\n========== 1. zero-shot, BLIP-2 paper prompt ==========")
        # Default prompt = "Question: {q} Answer:" (BLIP-2 paper, sec 4.2).
        run_zero_shot(save_name="zero_shot_blip2_q_a",
                       overwrite=args.overwrite, batch_size=12)

    if "ocr_hint" not in args.skip:
        print("\n========== 2. zero-shot, InstructBLIP TextVQA prompt ==========")
        # InstructBLIP TextVQA prompt: "OCR tokens: {ocr}. Question: {q} Short answer:"
        run_zero_shot(save_name="zero_shot_blip2_ocr_hint",
                       prompt_template="Question: {q} Short answer:",
                       ocr_hint=True, overwrite=args.overwrite, batch_size=12)

    if "prompt_eng" not in args.skip:
        print("\n========== 3. prompt-engineering ablation ==========")
        prompt_variants = [
            ("baseline_q_a", "Question: {q} Answer:", False),
            ("short_answer", "Question: {q} Short answer:", False),
            ("read_text",   "Read the text in this image and answer briefly. "
                            "Question: {q} Answer:", False),
            ("ocr_hint",    "Question: {q} Short answer:", True),
        ]
        for name, tmpl, ocr in prompt_variants:
            run_zero_shot(save_name=f"prompt_{name}",
                          subset_name="prompt_eng_val",
                          prompt_template=tmpl, ocr_hint=ocr,
                          overwrite=args.overwrite, batch_size=12)

    if "lora" not in args.skip:
        print("\n========== 4. LoRA fine-tune r=8 (full, OCR-aware) ==========")
        reload_model_fresh()
        # Train with the same InstructBLIP OCR-augmented prompt used for eval
        # so the model is supervised on the inference-time format.
        lora_finetune(
            save_name="lora_r8_full",
            train_subset="finetune_train",
            eval_subset="finetune_eval_val",
            lora_r=8, lora_alpha=16,
            epochs=2, lr=2e-4,
            batch_size=4, grad_accum=4,
            eval_batch_size=12,
            use_ocr_hint=True,
            prompt_template="Question: {q} Short answer:",
            overwrite=args.overwrite,
        )

    if "ablation" not in args.skip:
        for r in (4, 16):
            print(f"\n========== 5. LoRA rank ablation r={r} ==========")
            reload_model_fresh()
            lora_finetune(
                save_name=f"lora_r{r}_ablation",
                train_subset="ablation_train",
                eval_subset="ablation_eval_val",
                lora_r=r, lora_alpha=2 * r,
                epochs=2, lr=2e-4,
                batch_size=4, grad_accum=4,
                eval_batch_size=12,
                use_ocr_hint=True,
                prompt_template="Question: {q} Short answer:",
                overwrite=args.overwrite,
            )

    print("\n========== all experiments complete ==========")


if __name__ == "__main__":
    main()
