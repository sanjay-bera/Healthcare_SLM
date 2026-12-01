#!/usr/bin/env python3
"""
Healthcare SLM - Offline command-line demo

Tasks:
  1. Clinical abbreviation resolution (Qwen2.5-0.5B + LoRA adapter)
  2. Discharge instruction simplification (Qwen2.5-7B-Instruct, 4-bit NF4)
     followed by English-to-Bengali translation (NLLB-200-distilled-1.3B)

IMPORTANT:
- Download all model files before going offline.
- This script loads models from local folders only; it will not contact the Hub.
- The original notebook used two CUDA GPUs: GPU 0 for Task 1 + NLLB,
  and GPU 1 for the 7B simplification model.
"""

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import gc
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import PeftModel


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "models"

# Keep these folder names consistent with the download/setup instructions.
TASK1_BASE_DIR = MODEL_DIR / "base_models" / "Qwen2.5-0.5B-Instruct"
TASK1_ADAPTER_DIR = MODEL_DIR / "task1" / "best_lora_adapter"

TASK2_QWEN_DIR = MODEL_DIR / "base_models" / "Qwen2.5-7B-Instruct"
NLLB_DIR = MODEL_DIR / "base_models" / "nllb-200-distilled-1.3B"


def check_environment():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "A CUDA-enabled NVIDIA GPU is required by this demo. "
            "The original project was tested with two Tesla T4 GPUs."
        )
    if torch.cuda.device_count() < 2:
        raise RuntimeError(
            f"This demo expects 2 CUDA GPUs, but found "
            f"{torch.cuda.device_count()}. The notebook placed the "
            "0.5B model and NLLB on GPU 0, and the 7B 4-bit model on GPU 1."
        )

    print("CUDA:", torch.cuda.is_available())
    print("GPU 0:", torch.cuda.get_device_name(0))
    print("GPU 1:", torch.cuda.get_device_name(1))


def require_local_folder(path: Path, description: str):
    if not path.is_dir():
        raise FileNotFoundError(
            f"{description} folder not found:\n  {path}\n\n"
            "Download the model files while online and place them in the "
            "folder shown in the README/setup instructions. This demo "
            "runs in local-files-only mode."
        )


class HealthcareSLMDemo:
    def __init__(self):
        self.task1_tokenizer = None
        self.task1_model = None
        self.qwen_tokenizer = None
        self.qwen_model = None
        self.nllb_tokenizer = None
        self.nllb_model = None

    def load_task1(self):
        if self.task1_model is not None:
            return

        require_local_folder(TASK1_BASE_DIR, "Task 1 Qwen base model")
        require_local_folder(TASK1_ADAPTER_DIR, "Task 1 LoRA adapter")

        print("\nLoading Task 1 model from local files...")
        self.task1_tokenizer = AutoTokenizer.from_pretrained(
            str(TASK1_BASE_DIR),
            local_files_only=True,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            str(TASK1_BASE_DIR),
            torch_dtype=torch.float16,
            device_map={"": 0},
            local_files_only=True,
        )
        self.task1_model = PeftModel.from_pretrained(
            base_model,
            str(TASK1_ADAPTER_DIR),
            is_trainable=False,
            local_files_only=True,
        )
        self.task1_model.eval()
        print("Task 1 model loaded.")

    def predict_abbreviation(self, abbreviation: str, context: str) -> str:
        self.load_task1()

        prompt = f"""You are a medical abbreviation resolution assistant.

Given the abbreviation and its clinical context,
identify the most appropriate full form.

Abbreviation: {abbreviation}

Context: {context}

Full form:"""

        messages = [{"role": "user", "content": prompt}]
        text_input = self.task1_tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.task1_tokenizer(
            text_input,
            return_tensors="pt",
        ).to(self.task1_model.device)

        with torch.inference_mode():
            outputs = self.task1_model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=self.task1_tokenizer.eos_token_id,
            )

        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        return self.task1_tokenizer.decode(
            new_tokens,
            skip_special_tokens=True,
        ).strip()

    def load_task2_qwen(self):
        if self.qwen_model is not None:
            return

        require_local_folder(TASK2_QWEN_DIR, "Task 2 Qwen 7B model")
        print("\nLoading Task 2 Qwen 7B model (4-bit NF4) from local files...")

        self.qwen_tokenizer = AutoTokenizer.from_pretrained(
            str(TASK2_QWEN_DIR),
            local_files_only=True,
        )

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

        self.qwen_model = AutoModelForCausalLM.from_pretrained(
            str(TASK2_QWEN_DIR),
            quantization_config=quant_config,
            device_map={"": 1},
            torch_dtype=torch.float16,
            local_files_only=True,
        )
        self.qwen_model.eval()
        print("Task 2 English simplification model loaded.")

    def simplify_discharge_instructions(self, original_text: str) -> str:
        self.load_task2_qwen()

        # This prompt is taken from the submitted Kaggle notebook.
        prompt = f"""
You are a medical discharge instruction simplification assistant.

Rewrite the following medical discharge instructions
so that a 13-year-old can easily understand them.

IMPORTANT RULES:
1. Use simple and clear English.
2. Preserve all medical facts and instructions.
3. Never remove medication names, doses, or timings.
4. Preserve all dates, durations, and restrictions.
5. Do not add new medical advice.
6. Do not change the meaning.
7. Use short sentences and simple words.
8. Return only the simplified instructions.

Original instructions:
{original_text}

Simplified instructions:
"""

        messages = [{"role": "user", "content": prompt}]
        formatted_prompt = self.qwen_tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.qwen_tokenizer(
            formatted_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        ).to("cuda:1")

        with torch.inference_mode():
            outputs = self.qwen_model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=self.qwen_tokenizer.eos_token_id,
            )

        generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        return self.qwen_tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True,
        ).strip()

    def load_nllb(self):
        if self.nllb_model is not None:
            return

        require_local_folder(NLLB_DIR, "NLLB Bengali translation model")
        print("\nLoading NLLB-200-distilled-1.3B from local files...")

        self.nllb_tokenizer = AutoTokenizer.from_pretrained(
            str(NLLB_DIR),
            src_lang="eng_Latn",
            local_files_only=True,
        )
        self.nllb_model = AutoModelForSeq2SeqLM.from_pretrained(
            str(NLLB_DIR),
            torch_dtype=torch.float16,
            device_map={"": 0},
            local_files_only=True,
        )
        self.nllb_model.eval()
        print("Bengali translation model loaded.")

    def translate_to_bengali(self, text: str) -> str:
        self.load_nllb()

        inputs = self.nllb_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to("cuda:0")

        bengali_token_id = self.nllb_tokenizer.convert_tokens_to_ids("ben_Beng")

        with torch.inference_mode():
            outputs = self.nllb_model.generate(
                **inputs,
                forced_bos_token_id=bengali_token_id,
                max_new_tokens=512,
            )

        return self.nllb_tokenizer.batch_decode(
            outputs,
            skip_special_tokens=True,
        )[0]

    def process_task2(self, original_text: str):
        if not original_text.strip():
            raise ValueError("Please enter discharge instructions.")

        print("\nStep 1/2: Simplifying the instructions in English...")
        english = self.simplify_discharge_instructions(original_text)

        print("Step 2/2: Translating the simplified English into Bengali...")
        bengali = self.translate_to_bengali(english)
        return english, bengali


def main():
    global PROJECT_DIR, MODEL_DIR
    global TASK1_BASE_DIR, TASK1_ADAPTER_DIR, TASK2_QWEN_DIR, NLLB_DIR

    parser = argparse.ArgumentParser(
        description="Offline demo for both Healthcare SLM assignment tasks."
    )
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=PROJECT_DIR,
        help="Project root containing the models/ directory.",
    )
    args = parser.parse_args()

    # Allow running the script from another working directory.
    PROJECT_DIR = args.project_dir.resolve()
    MODEL_DIR = PROJECT_DIR / "models"
    TASK1_BASE_DIR = MODEL_DIR / "base_models" / "Qwen2.5-0.5B-Instruct"
    TASK1_ADAPTER_DIR = MODEL_DIR / "task1" / "best_lora_adapter"
    TASK2_QWEN_DIR = MODEL_DIR / "base_models" / "Qwen2.5-7B-Instruct"
    NLLB_DIR = MODEL_DIR / "base_models" / "nllb-200-distilled-1.3B"

    check_environment()
    demo = HealthcareSLMDemo()

    print("\n" + "=" * 65)
    print("             HEALTHCARE SLM - OFFLINE DEMO")
    print("=" * 65)
    print("1. Clinical abbreviation resolution")
    print("2. Discharge simplification + Bengali translation")
    print("0. Exit")
    print("\nResearch prototype only. Not for diagnosis or treatment.")

    while True:
        choice = input("\nSelect a task (0/1/2): ").strip()

        if choice == "0":
            print("Exiting demo.")
            break

        if choice == "1":
            abbreviation = input("Enter abbreviation (e.g., SOB): ").strip()
            context = input("Enter clinical context: ").strip()
            if not abbreviation or not context:
                print("Both abbreviation and context are required.")
                continue
            try:
                answer = demo.predict_abbreviation(abbreviation, context)
                print("\nModel prediction:")
                print(answer)
            except Exception as exc:
                print(f"\nTask 1 error: {exc}")

        elif choice == "2":
            print("Paste discharge instructions. Enter a line containing END to finish:")
            lines = []
            while True:
                line = input()
                if line.strip() == "END":
                    break
                lines.append(line)
            original = "\n".join(lines).strip()
            if not original:
                print("No instructions entered.")
                continue
            try:
                english, bengali = demo.process_task2(original)
                print("\n" + "=" * 25 + " SIMPLIFIED ENGLISH " + "=" * 25)
                print(english)
                print("\n" + "=" * 27 + " BENGALI TRANSLATION " + "=" * 27)
                print(bengali)
            except Exception as exc:
                print(f"\nTask 2 error: {exc}")

        else:
            print("Invalid choice. Please enter 0, 1, or 2.")

    # Release any loaded models before process exit.
    del demo
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
