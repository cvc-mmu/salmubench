# unlearn_cliperase.py
#
# CLIPErase: three objectives computed with MSE losses on CLIP's cosine similarity
# scores and embeddings, without modifying the model architecture:
#   - Forgetting:  push the image-text similarities of the forget batch towards zero.
#   - Retention:   match the similarities of the frozen original model on the retain batch.
#   - Consistency: keep the unimodal (image and text) embeddings of the retain batch
#                  close to those of the frozen original model.

import os
import copy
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

def cosine_learning_rate(learning_rate: float, data_pass: int, schedule_passes: int) -> float:
    return learning_rate * 0.5 * (1.0 + math.cos(math.pi * min(data_pass, schedule_passes) / schedule_passes))

def get_embeddings(model: torch.nn.Module, images: torch.Tensor, texts: torch.Tensor):
    image_features = model.encode_image(images)
    text_features = model.encode_text(texts)

    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    similarity_i2t = image_features @ text_features.t()
    similarity_t2i = similarity_i2t.t()
    return image_features, text_features, similarity_i2t, similarity_t2i

def unlearn_cliperase(
    model: torch.nn.Module,
    tokenizer: callable,
    forget_dataset: torch.utils.data.Dataset,
    retain_dataloader,  # iterator yielding (images, texts) retain batches
    learning_rate: float,
    weight_decay: float,
    lr_schedule_passes: int,
    batch_size: int,
    device: str,
    unlearning_budget: int,
    budget_checkpoints: list,
    output_dir: str,
    compromised_model_name: str
):
    model.to(device)

    # Frozen copy of the original model, used as the teacher on the retain set
    original_model = copy.deepcopy(model)
    original_model.eval()
    for param in original_model.parameters():
        param.requires_grad = False

    model.train()
    optimizer = build_optimizer(model, learning_rate, weight_decay)
    mse_loss = torch.nn.MSELoss()

    dataloader = DataLoader(forget_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    retain_iterator = iter(retain_dataloader)

    # Both the forget and the retain pairs processed count towards the budget
    samples_seen = 0
    checkpoints_in_samples = sorted([c * unlearning_budget for c in budget_checkpoints])
    next_checkpoint_idx = 0
    max_samples_to_see = checkpoints_in_samples[-1]

    data_pass_counter = 0
    while samples_seen < max_samples_to_see:
        current_lr = cosine_learning_rate(learning_rate, data_pass_counter, lr_schedule_passes)
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

        data_pass_counter += 1
        print(f"--- Starting data pass {data_pass_counter} (lr: {current_lr:.3e}) ---")

        progress_bar = tqdm(dataloader, desc=f"Unlearning (seen: {samples_seen}/{max_samples_to_see})")
        for batch in progress_bar:
            optimizer.zero_grad()

            forget_images = batch['image'].to(device)
            forget_texts = tokenizer(batch['text']).to(device)

            retain_images, retain_texts = next(retain_iterator)
            retain_images = retain_images.to(device)
            retain_texts = tokenizer(retain_texts).to(device)

            _, _, forget_sim_i2t, forget_sim_t2i = get_embeddings(model, forget_images, forget_texts)
            retain_image_features, retain_text_features, retain_sim_i2t, retain_sim_t2i = get_embeddings(model, retain_images, retain_texts)

            with torch.no_grad():
                original_image_features, original_text_features, original_sim_i2t, original_sim_t2i = get_embeddings(original_model, retain_images, retain_texts)

            # Forgetting loss: reduce the similarities between images and texts of the forget set
            zero_target = torch.zeros_like(forget_sim_i2t)
            loss_forget = mse_loss(forget_sim_i2t, zero_target) + mse_loss(forget_sim_t2i, zero_target)

            # Retention loss: keep the similarities of the original model on the retain set
            loss_retain = mse_loss(retain_sim_i2t, original_sim_i2t) + mse_loss(retain_sim_t2i, original_sim_t2i)

            # Consistency loss: keep the unimodal embeddings of the original model on the retain set
            loss_consistency = mse_loss(retain_image_features, original_image_features) + mse_loss(retain_text_features, original_text_features)

            loss = loss_forget + loss_retain + loss_consistency

            loss.backward()
            optimizer.step()

            progress_bar.set_postfix(loss_forget=f"{loss_forget.item():.2e}", loss_retain=f"{loss_retain.item():.2e}", loss_consistency=f"{loss_consistency.item():.2e}")

            samples_seen_before_update = samples_seen
            samples_seen += len(forget_images) + len(retain_images)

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

    print("CLIPErase unlearning finished.")

if __name__ == "__main__":
    # --- Configuration ---
    MODEL_REPO_ID = "cvc-mmu/clip-vit-b-16-salmu-compromised"
    DATASET_ID = "cvc-mmu/salmubench-512-redistributed"
    # Directory with the webdataset shards (.tar) of the official ~120K retain_real subset
    RETAIN_REAL_DIR = os.environ.get("SALMU_RETAIN_REAL_DIR", "/data/cselvas/retain_real_120K")
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    OUTPUT_DIR = os.path.join(SCRIPT_DIR, "checkpoints")
    COMPROMISED_MODEL_NAME = "cliperase"

    # --- Hyperparameters & Budget ---
    LEARNING_RATE = 1e-7
    WEIGHT_DECAY = 0.001
    BATCH_SIZE = 16  # per set: each step processes BATCH_SIZE forget pairs + BATCH_SIZE retain pairs
    RETAIN_SYNTH_BATCH_SIZE = 2  # retain pairs per batch drawn from retain_synth; the rest come from retain_real
    LR_SCHEDULE_PASSES = 10  # cosine decay (stepped per data pass) over this many passes of the forget set
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    UNLEARNING_BUDGET = 30468
    BUDGET_CHECKPOINTS = [1, 5, 10, 15, 20]

    # --- Setup ---
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    model, preprocess, tokenizer = load_open_clip_model_and_tools(MODEL_REPO_ID, DEVICE)

    print(f"Loading 'forget' split from dataset: {DATASET_ID}")
    try:
        forget_dataset = load_dataset(DATASET_ID, split="forget", trust_remote_code=True)
        retain_synth_dataset = load_dataset(DATASET_ID, split="retain_synth", trust_remote_code=True).select_columns(["image", "text"])
    except Exception as e:
        print(f"FATAL: Failed to load dataset. Error: {e}")
        exit(1)

    def apply_preprocessing(batch):
        batch['image'] = [preprocess(img) for img in batch['image']]
        return batch

    forget_dataset.set_transform(apply_preprocessing)
    retain_synth_dataset.set_transform(apply_preprocessing)

    # The retain set is the union of the retain_real subset and the retain_synth split
    print(f"Loading retain_real shards from: {RETAIN_REAL_DIR}")
    retain_real_dataloader = build_retain_real_dataloader(RETAIN_REAL_DIR, preprocess, BATCH_SIZE - RETAIN_SYNTH_BATCH_SIZE, num_workers=4)
    retain_synth_dataloader = DataLoader(retain_synth_dataset, batch_size=RETAIN_SYNTH_BATCH_SIZE, shuffle=True, drop_last=True, num_workers=2)
    retain_dataloader = retain_batches(retain_real_dataloader, retain_synth_dataloader)

    unlearn_cliperase(
        model=model,
        tokenizer=tokenizer,
        forget_dataset=forget_dataset,
        retain_dataloader=retain_dataloader,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        lr_schedule_passes=LR_SCHEDULE_PASSES,
        batch_size=BATCH_SIZE,
        device=DEVICE,
        unlearning_budget=UNLEARNING_BUDGET,
        budget_checkpoints=BUDGET_CHECKPOINTS,
        output_dir=OUTPUT_DIR,
        compromised_model_name=COMPROMISED_MODEL_NAME
    )

    print("Done.")
