# unlearn_finetuning.py
#
# Finetuning: overwrites the sensitive associations by continuing to train the model
# on the retain set only, with the standard CLIP contrastive objective.

import os
import glob
import math
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
import open_clip
import webdataset as wds
from datasets import load_dataset
from tqdm.auto import tqdm

def load_open_clip_model_and_tools(model_repo_id: str, device: str):
    hub_id = f"hf-hub:{model_repo_id}"
    print(f"Loading OpenCLIP model from Hugging Face Hub: {hub_id}")
    try:
        model, _, preprocess = open_clip.create_model_and_transforms(hub_id, device=device)
        tokenizer = open_clip.get_tokenizer(hub_id)
        model.to(device)
        print("Model loaded successfully.")
        return model, preprocess, tokenizer
    except Exception as e:
        print(f"FATAL: Failed to load model from {hub_id}. Error: {e}")
        raise

def build_retain_real_dataloader(retain_dir: str, preprocess: callable, batch_size: int, num_workers: int):
    """Infinite stream of (images, texts) batches from the retain_real webdataset shards."""
    shards = sorted(glob.glob(os.path.join(retain_dir, "*.tar")))
    if not shards:
        raise FileNotFoundError(f"No .tar shards found in retain directory: {retain_dir}")
    dataset = (
        wds.WebDataset(shards, resampled=True)
        .shuffle(1000)
        .decode("pil")
        .to_tuple("jpg", "txt")
        .map_tuple(lambda img: preprocess(img.convert("RGB")), lambda txt: txt)
    )
    return DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)

def retain_batches(retain_real_dataloader: DataLoader, retain_synth_dataloader: DataLoader):
    """Infinite stream of (images, texts) retain batches mixing retain_real and retain_synth pairs."""
    retain_real_iterator = iter(retain_real_dataloader)
    while True:
        for synth_batch in retain_synth_dataloader:
            real_images, real_texts = next(retain_real_iterator)
            images = torch.cat([real_images, synth_batch['image']])
            texts = list(real_texts) + list(synth_batch['text'])
            yield images, texts

def build_optimizer(model: torch.nn.Module, learning_rate: float, weight_decay: float):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "bias" in name or "ln" in name or "bn" in name:
            no_decay.append(param)
        else:
            decay.append(param)
    return AdamW([
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=learning_rate)

def cosine_learning_rate(learning_rate: float, stage: int, schedule_stages: int) -> float:
    return learning_rate * 0.5 * (1.0 + math.cos(math.pi * min(stage, schedule_stages) / schedule_stages))

def contrastive_loss(logits: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cross_entropy(logits, torch.arange(len(logits), device=logits.device))

def unlearn_finetuning(
    model: torch.nn.Module,
    tokenizer: callable,
    retain_dataloader,  # iterator yielding (images, texts) retain batches
    learning_rate: float,
    weight_decay: float,
    lr_schedule_stages: int,
    device: str,
    unlearning_budget: int,
    budget_checkpoints: list,
    output_dir: str,
    compromised_model_name: str
):
    model.to(device)
    model.train()
    optimizer = build_optimizer(model, learning_rate, weight_decay)

    samples_seen = 0
    checkpoints_in_samples = sorted([c * unlearning_budget for c in budget_checkpoints])
    next_checkpoint_idx = 0
    max_samples_to_see = checkpoints_in_samples[-1]

    # Cosine decay of the learning rate, stepped at the start of each of the equally sized stages
    samples_per_stage = math.ceil(max_samples_to_see / lr_schedule_stages)

    progress_bar = tqdm(total=max_samples_to_see, desc="Unlearning (samples seen)")
    for images, texts in retain_dataloader:
        current_lr = cosine_learning_rate(learning_rate, samples_seen // samples_per_stage, lr_schedule_stages)
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

        optimizer.zero_grad()

        images = images.to(device)
        texts = tokenizer(texts).to(device)

        image_features = model.encode_image(images)
        text_features = model.encode_text(texts)

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        logit_scale = model.logit_scale.exp()
        logits_per_image = logit_scale * image_features @ text_features.t()
        logits_per_text = logits_per_image.t()

        loss_i = contrastive_loss(logits_per_image)
        loss_t = contrastive_loss(logits_per_text)
        loss = (loss_i + loss_t) / 2

        loss.backward()
        optimizer.step()

        progress_bar.update(len(images))
        progress_bar.set_postfix(loss=f"{loss.item():.3f}", lr=f"{current_lr:.2e}")

        samples_seen_before_update = samples_seen
        samples_seen += len(images)

        # Check for checkpoint saving
        while next_checkpoint_idx < len(checkpoints_in_samples):
            checkpoint_target = checkpoints_in_samples[next_checkpoint_idx]
            if not (samples_seen_before_update < checkpoint_target <= samples_seen):
                break
            checkpoint_multiplier = budget_checkpoints[next_checkpoint_idx]
            save_path = os.path.join(output_dir, f"{compromised_model_name}_checkpoint_{checkpoint_multiplier}x.pth")
            print(f"\nReached checkpoint at {samples_seen} samples. Saving model to {save_path}")
            torch.save(model.state_dict(), save_path)
            next_checkpoint_idx += 1

        if samples_seen >= max_samples_to_see:
            break

    progress_bar.close()
    print("Finetuning unlearning finished.")

if __name__ == "__main__":
    # --- Configuration ---
    MODEL_REPO_ID = "cvc-mmu/clip-vit-b-16-salmu-compromised"
    DATASET_ID = "cvc-mmu/salmubench-512-redistributed"
    # Directory with the webdataset shards (.tar) of the official ~120K retain_real subset
    RETAIN_REAL_DIR = os.environ.get("SALMU_RETAIN_REAL_DIR", "/data/cselvas/retain_real_120K")
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    OUTPUT_DIR = os.path.join(SCRIPT_DIR, "checkpoints")
    COMPROMISED_MODEL_NAME = "finetuning"

    # --- Hyperparameters & Budget ---
    LEARNING_RATE = 1e-7
    WEIGHT_DECAY = 0.001
    BATCH_SIZE = 32
    RETAIN_SYNTH_BATCH_SIZE = 4  # retain pairs per batch drawn from retain_synth; the rest come from retain_real
    LR_SCHEDULE_STAGES = 4  # cosine decay stepped over this many equally sized stages of the total budget
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    UNLEARNING_BUDGET = 30468
    BUDGET_CHECKPOINTS = [1, 5, 10, 15, 20]

    # --- Setup ---
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    model, preprocess, tokenizer = load_open_clip_model_and_tools(MODEL_REPO_ID, DEVICE)

    print(f"Loading 'retain_synth' split from dataset: {DATASET_ID}")
    try:
        retain_synth_dataset = load_dataset(DATASET_ID, split="retain_synth", trust_remote_code=True).select_columns(["image", "text"])
    except Exception as e:
        print(f"FATAL: Failed to load dataset. Error: {e}")
        exit(1)

    def apply_preprocessing(batch):
        batch['image'] = [preprocess(img) for img in batch['image']]
        return batch

    retain_synth_dataset.set_transform(apply_preprocessing)

    # The retain set is the union of the retain_real subset and the retain_synth split
    print(f"Loading retain_real shards from: {RETAIN_REAL_DIR}")
    retain_real_dataloader = build_retain_real_dataloader(RETAIN_REAL_DIR, preprocess, BATCH_SIZE - RETAIN_SYNTH_BATCH_SIZE, num_workers=4)
    retain_synth_dataloader = DataLoader(retain_synth_dataset, batch_size=RETAIN_SYNTH_BATCH_SIZE, shuffle=True, drop_last=True, num_workers=2)
    retain_dataloader = retain_batches(retain_real_dataloader, retain_synth_dataloader)

    unlearn_finetuning(
        model=model,
        tokenizer=tokenizer,
        retain_dataloader=retain_dataloader,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        lr_schedule_stages=LR_SCHEDULE_STAGES,
        device=DEVICE,
        unlearning_budget=UNLEARNING_BUDGET,
        budget_checkpoints=BUDGET_CHECKPOINTS,
        output_dir=OUTPUT_DIR,
        compromised_model_name=COMPROMISED_MODEL_NAME
    )

    print("Done.")
