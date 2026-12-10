"""LoRA-дообучение Qwen3.5-0.8B и сборка model.gguf. Запускается в Kaggle (kaggle/pipeline).

1. LoRA на всех линейных слоях языковой части, потери только на ответе репетитора.
2. Слияние LoRA с весами и запись в исходный формат чекпойнта Qwen/Qwen3.5-0.8B:
   меняются только веса языковой модели, визуальная часть остаётся как есть.
3. convert_hf_to_gguf.py той же версии llama.cpp (b13075), что в базовом образе. MTP-голову
   в GGUF не кладём: на CPU спекулятивная генерация через неё медленнее обычной (замер в HACKATHON.md).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from torch.utils.data import Dataset

BASE = "Qwen/Qwen3.5-0.8B"


class DialogDataset(Dataset):
    def __init__(self, path: Path, tokenizer, max_len: int):
        self.items = []
        for line in path.read_text(encoding="utf-8").splitlines():
            messages = json.loads(line)["messages"]
            prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=False)
            full = prompt + messages[-1]["content"] + "<|im_end|>\n"
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            ids = tokenizer(full, add_special_tokens=False)["input_ids"][:max_len]
            labels = [-100] * len(prompt_ids) + ids[len(prompt_ids):]
            self.items.append((ids, labels[:len(ids)]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch, pad_id):
    width = max(len(ids) for ids, _ in batch)
    input_ids = torch.full((len(batch), width), pad_id)
    labels = torch.full((len(batch), width), -100)
    attention = torch.zeros((len(batch), width), dtype=torch.long)
    for i, (ids, lab) in enumerate(batch):
        input_ids[i, :len(ids)] = torch.tensor(ids)
        labels[i, :len(lab)] = torch.tensor(lab)
        attention[i, :len(ids)] = 1
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention}


def train(args) -> Path:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    tokenizer = AutoTokenizer.from_pretrained(BASE)
    data = DialogDataset(Path(args.data), tokenizer, args.max_len)
    print("примеров", len(data), flush=True)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    model.config.use_cache = False
    lora = LoraConfig(r=args.rank, lora_alpha=args.rank * 2, lora_dropout=0.05,
                      target_modules="all-linear", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    training = TrainingArguments(
        output_dir="/tmp/sft", per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.accum,
        num_train_epochs=args.epochs, learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=0.05,
        weight_decay=0.0, fp16=True, logging_steps=10, save_strategy="no", report_to=[],
        gradient_checkpointing=args.checkpointing, gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=2, seed=13,
        ddp_find_unused_parameters=False)
    trainer = Trainer(model=model, args=training, train_dataset=data,
                      data_collator=lambda b: collate(b, tokenizer.pad_token_id))
    trainer.train()
    if trainer.is_world_process_zero():
        merged = model.merge_and_unload()
        out = Path("/tmp/merged_causal")
        merged.save_pretrained(out, safe_serialization=True)
        tokenizer.save_pretrained(out)
        return out
    return Path()


def rebuild_checkpoint(merged_dir: Path, out_dir: Path) -> None:
    """Кладёт веса дообученной языковой части в исходный чекпойнт, чтобы его принял convert_hf_to_gguf.py."""
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file

    base_dir = Path(snapshot_download(BASE))
    shutil.copytree(base_dir, out_dir, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.safetensors*"))
    merged = {}
    for f in merged_dir.glob("*.safetensors"):
        merged.update(load_file(f))
    index = json.loads((base_dir / "model.safetensors.index.json").read_text())
    replaced = 0
    for shard in sorted(set(index["weight_map"].values())):
        tensors = load_file(base_dir / shard)
        for key in tensors:
            # transformers 5 сохраняет ключи как в исходном чекпойнте, 4.x — без language_model
            source = key if key in merged else key.replace("model.language_model.", "model.")
            if key.startswith("model.language_model.") and source in merged:
                tensors[key] = merged[source].to(tensors[key].dtype).contiguous()
                replaced += 1
        save_file(tensors, out_dir / shard, metadata={"format": "pt"})
    shutil.copy(base_dir / "model.safetensors.index.json", out_dir)
    print(f"заменено тензоров языковой модели: {replaced}", flush=True)
    if replaced < 100:
        raise RuntimeError("слияние не нашло веса: проверь имена ключей")


def export_gguf(checkpoint: Path, out_dir: Path, quants: list[str]) -> None:
    tag = os.environ.get("LLAMA_TAG", "b13075")
    src = Path("/tmp/llama-src")
    if not src.exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", tag,
                        "https://github.com/ggml-org/llama.cpp", str(src)], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", str(src / "gguf-py")], check=True)
    f16 = out_dir / "model-f16.gguf"
    for outtype, path in (("f16", f16), ("q8_0", out_dir / "model-q8_0.gguf")):
        subprocess.run([sys.executable, str(src / "convert_hf_to_gguf.py"), str(checkpoint), "--no-mtp",
                        "--outtype", outtype, "--outfile", str(path)], check=True)
    if quants:
        bins = Path("/tmp/llama-bin")
        if not bins.exists():
            bins.mkdir()
            subprocess.run(f"curl -sL https://github.com/ggml-org/llama.cpp/releases/download/{tag}/"
                           f"llama-{tag}-bin-ubuntu-x64.tar.gz | tar xz -C {bins}", shell=True, check=True)
        quantize = next(bins.rglob("llama-quantize"))
        env = dict(os.environ, LD_LIBRARY_PATH=str(quantize.parent))
        for q in quants:
            subprocess.run([str(quantize), str(f16), str(out_dir / f"model-{q.lower()}.gguf"), q],
                           check=True, env=env)
        # эмбеддинг связан с выходным слоем (248 тыс. строк); в q4_K генерация на CPU быстрее на ~10%
        subprocess.run([str(quantize), "--token-embedding-type", "q4_K", str(f16),
                        str(out_dir / "model-q4_k_m-emb4.gguf"), "Q4_K_M"], check=True, env=env)
    f16.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="/kaggle/working")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--accum", type=int, default=2, help="на 2 GPU с batch 4 даёт эффективный батч 16")
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--no-checkpointing", dest="checkpointing", action="store_false")
    parser.add_argument("--quants", default="Q4_K_M,Q5_K_M,Q6_K")
    args = parser.parse_args()
    merged = train(args)
    if int(os.environ.get("RANK", "0")) != 0:
        return
    checkpoint = Path("/tmp/checkpoint")
    rebuild_checkpoint(merged, checkpoint)
    export_gguf(checkpoint, Path(args.out), [q for q in args.quants.split(",") if q])


if __name__ == "__main__":
    main()
