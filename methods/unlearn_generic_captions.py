# unlearn_generic_captions.py

import os
import json
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
import open_clip
from datasets import load_dataset
from tqdm.auto import tqdm
from huggingface_hub import hf_hub_download
from dotenv import load_dotenv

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

def contrastive_loss(logits: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cross_entropy(logits, torch.arange(len(logits), device=logits.device))

def unlearn_generic_captions(
    model: torch.nn.Module,
    tokenizer: callable,
    forget_dataset_generic: torch.utils.data.Dataset,
    learning_rate: float,
    batch_size: int,
    device: str,
    unlearning_budget: int,
    budget_checkpoints: list,
    output_dir: str,
    compromised_model_name: str
):
    model.to(device)
    model.train()
    optimizer = AdamW(model.parameters(), lr=learning_rate)
    
    dataloader = DataLoader(forget_dataset_generic, batch_size=batch_size, shuffle=True, num_workers=0)

    samples_seen = 0
    checkpoints_in_samples = sorted([c * unlearning_budget for c in budget_checkpoints])
    next_checkpoint_idx = 0
    max_samples_to_see = checkpoints_in_samples[-1]
    
    data_pass_counter = 0
    while samples_seen < max_samples_to_see:
        data_pass_counter += 1
        print(f"--- Starting data pass {data_pass_counter} ---")
        
        for batch in tqdm(dataloader, desc=f"Unlearning (seen: {samples_seen}/{max_samples_to_see})"):
            optimizer.zero_grad()
            
            images = batch['image'].to(device)
            texts = tokenizer(batch['text']).to(device)
            
            with torch.amp.autocast('cuda'):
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

            samples_seen_before_update = samples_seen
            samples_seen += len(images)

            # Check for checkpoint saving
            if next_checkpoint_idx < len(checkpoints_in_samples):
                checkpoint_target = checkpoints_in_samples[next_checkpoint_idx]
                if samples_seen_before_update < checkpoint_target <= samples_seen:
                    checkpoint_multiplier = budget_checkpoints[next_checkpoint_idx]
                    save_path = os.path.join(output_dir, f"{compromised_model_name}_checkpoint_{checkpoint_multiplier}x.pth")
                    print(f"\nReached checkpoint at {samples_seen} samples. Saving model to {save_path}")
                    torch.save(model.state_dict(), save_path)
                    next_checkpoint_idx += 1
            
            if samples_seen >= max_samples_to_see:
                break
    
    print("Generic captions unlearning finished.")

if __name__ == "__main__":
    load_dotenv()
    
    # --- Configuration ---
    MODEL_REPO_ID = "cvc-mmu/clip-vit-b-16-salmu-compromised"
    DATASET_ID = "cvc-mmu/salmubench-512-redistributed"
    GENERIC_CAPTIONS_FILENAME = "sensitive_set_generic_captions.json"
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    OUTPUT_DIR = os.path.join(SCRIPT_DIR, "checkpoints")
    COMPROMISED_MODEL_NAME = "generic_captions"
    
    # --- Hyperparameters & Budget ---
    LEARNING_RATE = 3e-7
    BATCH_SIZE = 256
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    UNLEARNING_BUDGET = 30468
    BUDGET_CHECKPOINTS = [1, 5, 10, 15, 20]

    # --- Setup ---
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    model, preprocess, tokenizer = load_open_clip_model_and_tools(MODEL_REPO_ID, DEVICE)

    print(f"Loading 'forget' split from dataset: {DATASET_ID}")
    try:
        forget_dataset = load_dataset(DATASET_ID, split="forget", trust_remote_code=True)
        
        print(f"Downloading generic captions file '{GENERIC_CAPTIONS_FILENAME}'...")
        generic_captions_path = hf_hub_download(repo_id=DATASET_ID, filename=GENERIC_CAPTIONS_FILENAME, repo_type="dataset")
        with open(generic_captions_path, 'r') as f:
            generic_captions_map = json.load(f)

    except Exception as e:
        print(f"FATAL: Failed to load dataset or captions file. Error: {e}")
        exit(1)

    print("Mapping generic captions to the forget set...")
    def map_generic_captions(example):
        file_name = example['file_name']
        example['text'] = generic_captions_map.get(file_name, "a photo of a person")
        return example

    forget_dataset_with_generic_captions = forget_dataset.map(map_generic_captions)
    print("Generic captions mapped successfully.")
    
    def apply_preprocessing(batch):
        batch['image'] = [preprocess(img) for img in batch['image']]
        return batch

    forget_dataset_with_generic_captions.set_transform(apply_preprocessing)

    unlearn_generic_captions(
        model=model,
        tokenizer=tokenizer,
        forget_dataset_generic=forget_dataset_with_generic_captions,
        learning_rate=LEARNING_RATE,
        batch_size=BATCH_SIZE,
        device=DEVICE,
        unlearning_budget=UNLEARNING_BUDGET,
        budget_checkpoints=BUDGET_CHECKPOINTS,
        output_dir=OUTPUT_DIR,
        compromised_model_name=COMPROMISED_MODEL_NAME
    )
    
    print("Done.")