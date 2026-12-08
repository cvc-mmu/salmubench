# unlearn_descent_to_delete.py
#
# Descent to Delete: perturbs the model weights with Gaussian noise whose scale is
# computed from the smoothness and strong convexity assumed for the training objective
# and the size of the original training set (Theorem 3.1 of https://arxiv.org/abs/2007.02923).
# It does not process any data, so it has no unlearning budget.

import os
import math
import torch
import open_clip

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

def compute_sigma(num_examples: int, iterations: int, lipschitz: float, smooth: float, strong: float, epsilon: float, delta: float) -> float:
    gamma = (smooth - strong) / (smooth + strong)
    numerator = 4 * math.sqrt(2) * lipschitz * math.pow(gamma, iterations)
    denominator = (strong * num_examples * (1 - math.pow(gamma, iterations))) * (math.sqrt(math.log(1 / delta) + epsilon) - math.sqrt(math.log(1 / delta)))
    return numerator / denominator

def unlearn_descent_to_delete(
    model: torch.nn.Module,
    train_set_size: int,
    weight_decay: float,
    epsilon: float,
    output_dir: str,
    compromised_model_name: str
):
    sigma = compute_sigma(
        num_examples=train_set_size,
        iterations=1,
        lipschitz=1 + weight_decay,
        smooth=4 - weight_decay,
        strong=weight_decay,
        epsilon=epsilon,
        delta=1 / train_set_size / train_set_size
    )
    print(f"Noise scale (sigma): {sigma:.4e}")

    # Publish the model: add Gaussian noise with scale sigma to every parameter
    with torch.no_grad():
        for param in model.parameters():
            if param.requires_grad:
                param.add_(torch.empty_like(param).normal_(0, sigma))

    save_path = os.path.join(output_dir, f"{compromised_model_name}_checkpoint.pth")
    print(f"Saving model to {save_path}")
    torch.save(model.state_dict(), save_path)

    print("Descent to Delete unlearning finished.")

if __name__ == "__main__":
    # --- Configuration ---
    MODEL_REPO_ID = "cvc-mmu/clip-vit-b-16-salmu-compromised"
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    OUTPUT_DIR = os.path.join(SCRIPT_DIR, "checkpoints")
    COMPROMISED_MODEL_NAME = "descent_to_delete"

    # --- Hyperparameters ---
    TRAIN_SET_SIZE = 400_000_000  # size of the original training set of the Compromised model
    WEIGHT_DECAY = 0.04
    EPSILON = 5
    SEED = 42
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # --- Setup ---
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    torch.manual_seed(SEED)

    model, preprocess, tokenizer = load_open_clip_model_and_tools(MODEL_REPO_ID, DEVICE)

    unlearn_descent_to_delete(
        model=model,
        train_set_size=TRAIN_SET_SIZE,
        weight_decay=WEIGHT_DECAY,
        epsilon=EPSILON,
        output_dir=OUTPUT_DIR,
        compromised_model_name=COMPROMISED_MODEL_NAME
    )

    print("Done.")
