import os, copy, re

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import argparse, torch, math
from transformers import (
    GPT2Tokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from datasets import load_dataset, concatenate_datasets
from trainer_model import LanguageModel, LanguageModelConfig
from muon import MuonAdamW, use_muon, use_weight_decay

torch.backends.cudnn.benchmark = True
# ============ 数据集配置 ============
TRAIN_DATASETS = [
    {
        "repo": "Salesforce/wikitext",
        "name": "wikitext-103-raw-v1",
        "split": "train",
        "field": "text",
        "display": "WikiText-103",
        "max_docs": None,
    },
]

TEST_DATASETS = [
    {
        "repo": "Salesforce/wikitext",
        "name": "wikitext-103-raw-v1",
        "split": "test",
        "field": "text",
        "display": "WikiText-103",
        "max_docs": None,
    },
]


tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


def main(cfg: dict | None = None):
    DEFAULTS = {
        "output_dir": "results_wikitext103",
        "epochs": 1,
        "batch_size": 4,
        "block_size": 1024,
        "gradient_accumulation_steps": 1,
    }
    args = argparse.Namespace(**{**DEFAULTS, **(cfg or {})})
    configs = []

    rope = LanguageModelConfig(
        name="rope",
        seed=42,
        num_layers=12,
        dim_model=192,
        num_heads=3,
        dim_head=64,
        dim_rope=64,
        dim_convpe=0,
        win_convpe=0,
        vocab_size=tokenizer.vocab_size,
        max_seq_len=args.block_size,
    )
    convpe = copy.deepcopy(rope)
    convpe.name = "convpe"
    convpe.dim_rope = 0
    convpe.dim_convpe = 4
    convpe.win_convpe = 128

    # configs.append(rope) 
    configs.append(convpe)
    """
    RoPE Parameters: 14724648
    Convpe w128d4 Parameters: 15521832
    Convpe w128d4 Partial Parameters: 15525696
    Convpe w128d4 Full Parameters: 15531912
    """
    print("========== configs to be trained ==========")
    for config in configs:
        print(config.name)

    for config in configs:
        print(f"========== start training {config.name} seed={config.seed} ==========")
        output_dir = run_train(args, config)
        run_eval(args, get_latest_checkpoint(output_dir))


# ============ 与训练/评测一致的预处理 ============
def build_text_dataset(cfg, block_size):
    ds = load_dataset(cfg["repo"], cfg.get("name"), split=cfg["split"])
    if cfg.get("max_docs") is not None:
        n = min(cfg["max_docs"], len(ds))
        ds = ds.select(range(n))
    field = cfg["field"]

    def tokenize_fn(examples):
        # 不要 attention_mask，避免与补 eos 后的 input_ids 长度不一致
        out = tokenizer(examples[field], return_attention_mask=False)
        eos = tokenizer.eos_token_id
        for ids in out["input_ids"]:
            ids.append(eos)
        return out

    ds = ds.map(
        tokenize_fn,
        batched=True,
        remove_columns=ds.column_names,
        desc=f"Tokenizing {cfg['display']}",
    )

    def group_texts(examples):
        concatenated = {k: sum(examples[k], []) for k in examples.keys()}
        total_length = len(concatenated["input_ids"])
        total_length = (total_length // block_size) * block_size
        return {
            k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
            for k, t in concatenated.items()
        }

    ds = ds.map(group_texts, batched=True, desc=f"Packing {cfg['display']}")
    return ds


def build_train_dataset(block_size):
    parts = []
    for cfg in TRAIN_DATASETS:
        ds = build_text_dataset(cfg, block_size)
        print(f"[train:{cfg['display']}] blocks={len(ds)}")
        if len(ds) > 0:
            parts.append(ds)
    if not parts:
        raise RuntimeError("All training datasets are empty.")
    return concatenate_datasets(parts)


def run_train(args, config):
    model = LanguageModel(config)
    print(model)
    num_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {num_parameters}")
    output_dir = f"{args.output_dir}/{config.name}_{config.seed}"
    print(f"Output dir: {output_dir}")
    train_dataset = build_train_dataset(args.block_size)
    print(f"Total train blocks: {len(train_dataset)}")
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        dataloader_drop_last=True,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_grad_norm=4.0,
        learning_rate=3e-4,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        warmup_steps=0,
        logging_steps=100,
        save_strategy="steps",
        save_steps=5000,
        save_total_limit=1,
        dataloader_num_workers=2,
        accelerator_config={"non_blocking": True},
        bf16=True,
        torch_compile=True,
        seed=config.seed,
        data_seed=config.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
        processing_class=tokenizer,
        optimizers=(MuonAdamW(model.named_parameters()), None),
    )
    for n, p in model.named_parameters():
        print(
            n,
            p.shape,
            f"muon={use_muon(n, p)} decay={use_weight_decay(n, p)}",
            sep="\t",
        )
    checkpoint = get_latest_checkpoint(output_dir)
    trainer.train(resume_from_checkpoint=checkpoint)
    return output_dir


def run_eval(args, checkpoint_path, output_file="eval_results.txt"):
    print(f"Loading model from: {checkpoint_path}")
    model = LanguageModel.from_pretrained(checkpoint_path)
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    eval_args = TrainingArguments(
        output_dir=checkpoint_path,
        per_device_eval_batch_size=args.batch_size,
        dataloader_num_workers=2,
        do_train=False,
        do_eval=True,
        bf16=True,
        torch_compile=True,
    )
    trainer = Trainer(
        model=model,
        args=eval_args,
        data_collator=data_collator,
        processing_class=tokenizer,
    )
    lines = []
    for cfg in TEST_DATASETS:
        ds = build_text_dataset(cfg, args.block_size)
        n_blocks = len(ds)
        print(f"[{cfg['display']}] blocks={n_blocks}")
        if n_blocks == 0:
            print(f"[{cfg['display']}] skipped (empty).")
            continue
        metrics = trainer.evaluate(eval_dataset=ds)
        loss = metrics["eval_loss"]
        ppl = math.exp(loss)
        line = f"[{cfg['display']}] loss={loss:.4f} " f"ppl={ppl:.2f} blocks={n_blocks}"
        print(line)
        lines.append(line)
    print("\n==== Summary ====")
    output_file = os.path.join(checkpoint_path, output_file)
    with open(output_file, "w") as f:
        for line in lines:
            print(line)
            f.write(line + "\n")


def get_checkpoint_dirs(root):
    if not os.path.isdir(root):
        return []
    checkpoints = []
    for name in os.listdir(root):
        path = os.path.join(root, name)
        if os.path.isdir(path) and re.fullmatch(r"checkpoint-\d+", name):
            checkpoints.append(path)
    checkpoints.sort(key=lambda p: int(re.search(r"\d+", os.path.basename(p)).group()))
    return checkpoints


def get_latest_checkpoint(output_dir):
    checkpoints = get_checkpoint_dirs(output_dir)
    if not checkpoints:
        return None
    latest = max(
        checkpoints,
        key=lambda p: int(re.search(r"\d+", os.path.basename(p)).group()),
    )
    model_file = os.path.join(latest, "model.safetensors")
    return latest if os.path.isfile(model_file) else None


if __name__ == "__main__":
    main()
