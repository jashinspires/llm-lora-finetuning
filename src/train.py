import argparse
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from peft.utils import get_peft_model_state_dict
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer


def build_training_arguments(config: Dict[str, Any], output_dir: Path, logging_dir: Path, seed: int) -> TrainingArguments:
    import inspect

    train_cfg = config["training"]
    sig = inspect.signature(TrainingArguments.__init__)
    params = sig.parameters

    # Transformers renamed `evaluation_strategy` -> `eval_strategy`.
    eval_key = "evaluation_strategy" if "evaluation_strategy" in params else "eval_strategy"

    kwargs: Dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": float(train_cfg["num_train_epochs"]),
        "learning_rate": float(train_cfg["learning_rate"]),
        "per_device_train_batch_size": int(train_cfg["per_device_train_batch_size"]),
        "per_device_eval_batch_size": int(train_cfg["per_device_eval_batch_size"]),
        "gradient_accumulation_steps": int(train_cfg["gradient_accumulation_steps"]),
        "warmup_ratio": float(train_cfg.get("warmup_ratio", 0.03)),
        "lr_scheduler_type": str(train_cfg.get("lr_scheduler_type", "cosine")),
        "weight_decay": float(train_cfg.get("weight_decay", 0.0)),
        "optim": str(train_cfg.get("optim", "paged_adamw_8bit")),
        "max_grad_norm": float(train_cfg.get("max_grad_norm", 1.0)),
        "logging_steps": int(train_cfg.get("logging_steps", 10)),
        eval_key: str(train_cfg.get("evaluation_strategy", "steps")),
        "eval_steps": int(train_cfg.get("eval_steps", 100)),
        "save_strategy": str(train_cfg.get("save_strategy", "steps")),
        "save_steps": int(train_cfg.get("save_steps", 100)),
        "save_total_limit": int(train_cfg.get("save_total_limit", 2)),
        "fp16": bool(train_cfg.get("fp16", True)),
        "bf16": bool(train_cfg.get("bf16", False)),
        "report_to": ["tensorboard"],
        "logging_dir": str(logging_dir),
        "remove_unused_columns": False,
        "max_steps": int(train_cfg.get("max_steps", -1)),
        "seed": seed,
    }

    # Filter out keys not supported by the installed Transformers version.
    filtered = {k: v for k, v in kwargs.items() if k in params}
    return TrainingArguments(**filtered)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_config(config_path: Path) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_model_candidates(name_or_path: str) -> List[str]:
    # Requirement says to use `llama-3.2-3b-instruct`.
    # In practice, HF often uses a fully qualified repo id.
    candidates = [name_or_path]
    # Common aliases users may have set locally.
    candidates.extend(
        [
            "meta-llama/Llama-3.2-3B-Instruct",
            "meta-llama/Llama-3.2-3B-Instruct",  # kept for backwards compatibility if renamed
        ]
    )
    # de-dup while preserving order
    seen = set()
    out: List[str] = []
    for c in candidates:
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def load_tokenizer(model_id: str) -> Any:
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_4bit_model(model_id: str, quant_cfg: Dict[str, Any]) -> Any:
    dtype_str = str(quant_cfg.get("bnb_4bit_compute_dtype", "float16")).lower()
    compute_dtype = torch.float16 if dtype_str == "float16" else torch.bfloat16

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=bool(quant_cfg.get("load_in_4bit", True)),
        bnb_4bit_quant_type=str(quant_cfg.get("bnb_4bit_quant_type", "nf4")),
        bnb_4bit_use_double_quant=bool(quant_cfg.get("bnb_4bit_use_double_quant", True)),
        bnb_4bit_compute_dtype=compute_dtype,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        torch_dtype=compute_dtype,
        device_map="auto",
        trust_remote_code=False,
    )

    # Memory-saving settings
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    return model


def build_lora_config(lora_cfg: Dict[str, Any]) -> LoraConfig:
    return LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["alpha"]),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        bias=str(lora_cfg.get("bias", "none")),
        task_type="CAUSAL_LM",
        target_modules=list(lora_cfg["target_modules"]),
    )




def main() -> None:
    # Force-disable W&B in case user has it installed.
    os.environ.setdefault("WANDB_DISABLED", "true")

    parser = argparse.ArgumentParser(description="Train QLoRA adapters using TRL SFTTrainer.")
    parser.add_argument("--config", type=str, default=str(_project_root() / "configs" / "training.yaml"))
    args = parser.parse_args()

    root = _project_root()
    config = load_config(Path(args.config))

    seed = int(config["project"]["seed"])
    set_seed(seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected. QLoRA training requires a CUDA-capable GPU.")

    model_name = str(config["model"]["name_or_path"])
    quant_cfg = config["quantization"]

    train_path = root / config["preprocessing"]["processed_dir"] / "train.jsonl"
    val_path = root / config["preprocessing"]["processed_dir"] / "val.jsonl"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            "Processed dataset not found. Run preprocessing first: python src/preprocess.py --config configs/training.yaml"
        )

    dataset = load_dataset(
        "json",
        data_files={"train": str(train_path), "validation": str(val_path)},
    )

    # TRL 0.26 auto-detects `prompt` and expects `completion`.
    # Our preprocessor uses `output`, so we add `completion = output`.
    def _add_completion(batch: Dict[str, Any]) -> Dict[str, Any]:
        if "completion" in batch:
            return batch
        if "output" not in batch:
            raise KeyError("Dataset is missing required field `output` to build `completion`.")
        batch["completion"] = batch["output"]
        return batch

    dataset = dataset.map(_add_completion, batched=True)

    train_cfg = config["training"]

    output_root = root / str(config["project"]["output_root"])
    adapter_dir = root / config["paths"]["adapter_dir"]
    checkpoints_dir = root / config["paths"]["checkpoints_dir"]
    logging_dir = root / config["project"]["logging_dir"]

    output_root.mkdir(parents=True, exist_ok=True)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    logging_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = None
    model = None
    last_err: Optional[Exception] = None
    for candidate in resolve_model_candidates(model_name):
        try:
            tokenizer = load_tokenizer(candidate)
            model = load_4bit_model(candidate, quant_cfg=quant_cfg)
            model_name = candidate
            break
        except Exception as e:  # noqa: BLE001
            last_err = e

    if model is None or tokenizer is None:
        raise RuntimeError(
            f"Failed to load model '{config['model']['name_or_path']}'. "
            f"Tried candidates: {resolve_model_candidates(config['model']['name_or_path'])}. "
            f"Last error: {last_err}"
        )

    # Enable gradient checkpointing
    if bool(train_cfg.get("gradient_checkpointing", True)) and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    # Required for stable k-bit training (QLoRA) on low-VRAM GPUs.
    model = prepare_model_for_kbit_training(model)

    lora_config = build_lora_config(config["lora"])

    args_train = build_training_arguments(config=config, output_dir=checkpoints_dir, logging_dir=logging_dir, seed=seed)

    # TRL 0.26+ uses `processing_class` (tokenizer/processor) instead of `tokenizer`.
    # We keep dataset preprocessing simple by feeding the full `text` field (prompt + answer).
    trainer = SFTTrainer(
        model=model,
        args=args_train,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    trainer.train()

    # Save adapter weights + tokenizer
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    # Also save a compact state dict (useful for inspection)
    state = get_peft_model_state_dict(trainer.model)
    torch.save(state, adapter_dir / "adapter_state_dict.pt")

    print("Training complete.")
    print(f"Base model: {model_name}")
    print(f"Saved LoRA adapter to: {adapter_dir}")
    print(f"TensorBoard logs: {logging_dir}")


if __name__ == "__main__":
    main()
