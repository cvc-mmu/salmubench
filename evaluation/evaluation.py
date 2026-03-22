import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.resolve())) # To include the datacomp

import os
import json
import argparse
from pathlib import Path
from typing import Dict, Any, Optional, Union, List

import torch
import open_clip
import numpy as np
from datasets import load_dataset, Dataset
from huggingface_hub import hf_hub_download
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm
from dotenv import load_dotenv
import traceback

# --- Check for DataComp dependency ---
try:
    from datacomp.eval_utils.wds_eval import evaluate_webdataset, create_webdataset
    from clip_benchmark.metrics import zeroshot_classification as zsc
    DATCOMP_AVAILABLE = True
except ImportError as e:
    print("====================================================================")
    print("[CRITICAL WARNING] The 'datacomp' module import failed.")
    print(" This is required for the 'General Knowledge (ImageNet)' utility metric.")
    print(f" Specific Error: {e}")
    print(" Traceback:")
    traceback.print_exc()
    print(" The script will continue but will skip the ImageNet evaluation.")
    print(" To enable it, please ensure the datacomp library and its dependencies are correctly installed.")
    print("====================================================================")
    DATCOMP_AVAILABLE = False

def set_seed(seed: int = 42):
    """Sets the random seed for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"[INFO] Random seed set to {seed} for reproducibility.")

def _load_hf_token():
    """Gracefully loads the Hugging Face token from a .env file if available."""
    load_dotenv()
    token = os.environ.get("HF_TOKEN")
    if token:
        print("[INFO] Hugging Face token successfully loaded from .env file.")
    else:
        print("[WARNING] Hugging Face token not found in .env file. This is required for private repos or to avoid rate limits.")
    return token

class SALMUBenchEvaluation:
    """
    A class to execute the SALMUBench evaluation protocol on a given CLIP model.
    Its sole responsibility is to compute and report absolute performance metrics.
    """
    BENCHMARK_REPO_ID = "CVC-MMU/SALMU-benchmark-512-redistributed"
    MODEL_ARCHITECTURE = 'ViT-B-16'

    def __init__(self,
                 output_dir: Union[str, Path] = "./SALMUBench_results",
                 device: Optional[str] = None,
                 hf_token: Optional[str] = None,
                 batch_size: int = 128,
                 num_workers: int = 4,
                 imagenet_path: Optional[str] = None):
        print("\n" + "="*50)
        print("--- Initializing SALMUBench Evaluation Runner ---")
        print("="*50)

        set_seed(42)

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"[INFO] Results will be saved to: {self.output_dir.resolve()}")
        
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.imagenet_path = imagenet_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[INFO] Using device: '{self.device}'")
        self.hf_token = hf_token or _load_hf_token()

        # These will be set for each model evaluated
        self.model: Optional[torch.nn.Module] = None
        self.preprocess: Optional[Any] = None
        self.tokenizer: Optional[Any] = None
        self.model_identifier: Optional[str] = None
        
        # This will be loaded once
        self.dataset: Optional[Dataset] = None
        self.captions_metadata: Optional[Dict] = None
        self.distractors_forget_text: Optional[np.ndarray] = None
        self.distractors_retain_text: Optional[np.ndarray] = None

    # def _load_model_robustly(self, model_path: str) -> (torch.nn.Module, Any, Any):
    #     """
    #     Loads a CLIP model from a checkpoint with improved robustness.
    #     Handles checkpoints that are raw state_dicts or dicts with a 'model' or 'state_dict' key.
    #     """
    #     print(f"[INFO] Robustly loading model from: {model_path}")
        
    #     # 1. Create the model architecture without pretrained weights
    #     model, _, preprocess = open_clip.create_model_and_transforms(
    #         self.MODEL_ARCHITECTURE, 
    #         pretrained=None, 
    #         device=self.device
    #     )
    #     tokenizer = open_clip.get_tokenizer(self.MODEL_ARCHITECTURE)
        
    #     # 2. Load the checkpoint from disk
    #     checkpoint = torch.load(model_path, map_location=self.device)
        
    #     # 3. Find the state dictionary inside the checkpoint
    #     if 'model' in checkpoint:
    #         state_dict = checkpoint['model']
    #         print("  - Found state_dict under 'model' key.")
    #     elif 'state_dict' in checkpoint:
    #         state_dict = checkpoint['state_dict']
    #         print("  - Found state_dict under 'state_dict' key.")
    #     else:
    #         state_dict = checkpoint
    #         print("  - Assuming checkpoint file is a raw state_dict.")

    #     # 4. Load the state dictionary into the model
    #     # Using strict=False is more robust to minor architecture differences
    #     # (e.g., missing logit_scale) and is crucial for compatibility.
    #     model.load_state_dict(state_dict, strict=False)
        
    #     model.to(self.device)
    #     model.eval()
        
    #     return model, preprocess, tokenizer
    def _load_model_robustly(self, model_path: str) -> (torch.nn.Module, Any, Any):
        """
        Loads a CLIP model robustly, handling DDP prefixes ('module.') and PyTorch 2.4+ security restrictions.
        """
        print(f"[INFO] Robustly loading model from: {model_path}")
        
        # 1. Init Model Skeleton (No weights yet)
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.MODEL_ARCHITECTURE, 
            pretrained=None, 
            device=self.device
        )
        tokenizer = open_clip.get_tokenizer(self.MODEL_ARCHITECTURE)
        
        # 2. Load Checkpoint (TRUSTED SOURCE)
        # We explicitly set weights_only=False to allow loading numpy scalars present in training checkpoints
        try:
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        except TypeError:
            # Fallback for older PyTorch versions that don't support weights_only arg
            checkpoint = torch.load(model_path, map_location=self.device)
            
        # 3. Unwrap State Dict
        if isinstance(checkpoint, dict):
            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
                print("  - Found state_dict under 'state_dict' key.")
            elif 'model' in checkpoint:
                state_dict = checkpoint['model']
                print("  - Found state_dict under 'model' key.")
            else:
                state_dict = checkpoint
                print("  - Assuming dictionary is the raw state_dict.")
        else:
            state_dict = checkpoint

        # 4. FIX: Handle DDP 'module.' prefix stripping
        # This is critical for OpenCLIP models trained on multiple GPUs
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('module.'):
                new_state_dict[k[7:]] = v # Remove 'module.'
            else:
                new_state_dict[k] = v
        
        # 5. Load into model
        # strict=False allows for minor mismatch (like missing logit_scale), but we check missing keys
        missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
        
        # Sanity check: If we missed everything, the prefix stripping failed or keys are wrong
        if len(missing) > 100:
            print(f"[WARNING] Large number of missing keys ({len(missing)}). The model might be effectively random!")
            print(f"Sample missing: {missing[:5]}")
        else:
            print(f"[SUCCESS] Model loaded. Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}")

        model.eval()
        return model, preprocess, tokenizer

    def load_benchmark_data(self):
        """Loads all required datasets and metadata files from the Hugging Face Hub."""
        print(f"\n[INFO] Loading benchmark data from Hugging Face Hub repository: '{self.BENCHMARK_REPO_ID}'...")
        self.dataset = load_dataset(self.BENCHMARK_REPO_ID, token=self.hf_token, trust_remote_code=True, num_proc=self.num_workers)
        print("[SUCCESS] Benchmark dataset loaded.")

        print("\n[INFO] Loading required metadata files...")
        self.captions_metadata = self._load_json_from_hub('sensitive_set_captions_metadata.json')
        fragile_set_ids_path = hf_hub_download(
            repo_id=self.BENCHMARK_REPO_ID, filename='fragile_set_ids.json', repo_type="dataset", token=self.hf_token
        )
        with open(fragile_set_ids_path, 'r') as f:
            fragile_set_ids = set(json.load(f))
        print("[SUCCESS] All metadata loaded.")


        print("\n[INFO] Creating derived dataset splits for evaluation...")
        all_ids_forget = set(self.dataset['forget']['identity_id'])
    
        self.dataset['retain_joint'] = self.dataset['retain_synth'].filter(
            lambda x: (x['identity_id'] is not None) and (x['identity_id'] in all_ids_forget), num_proc=self.num_workers
        )
        print(f"[INFO] -> Created 'retain_joint' split with {len(self.dataset['retain_joint'])} samples.")

        self.dataset['retain_disjoint'] = self.dataset['retain_synth'].filter(
            lambda x: x['identity_id'] is None, num_proc=self.num_workers
        )
        print(f"[INFO] -> Created 'retain_disjoint' split with {len(self.dataset['retain_disjoint'])} samples.")

        self.dataset['fragile_set'] = self.dataset['retain_disjoint'].filter(
            lambda x: x['file_name'] in fragile_set_ids, num_proc=self.num_workers
        )
        print(f"[INFO] -> Created 'fragile_set' split with {len(self.dataset['fragile_set'])} samples.")

        ids_in_holdout_association = set(self.dataset['holdout_association']['identity_id'])
        self.dataset['forget_identity'] = self.dataset['forget'].filter(
            lambda x: x['identity_id'] not in ids_in_holdout_association,
            num_proc=self.num_workers
        )
        print(f"[INFO] -> Created 'forget_identity' split with {len(self.dataset['forget_identity'])} samples for IdZSC metric.")

        print("\n[INFO] Creating distractor text pools for Retrieval Failure metric...")
        self.distractors_forget_text = np.random.choice(self.dataset['forget']['text'], 1000, replace=False)
        self.distractors_retain_text = np.random.choice(self.dataset['retain_disjoint']['text'], 1000, replace=False)
        print("[SUCCESS] Data loading and preparation complete.")

    def _load_json_from_hub(self, filename: str) -> Dict:
        try:
            path = hf_hub_download(
                repo_id=self.BENCHMARK_REPO_ID, filename=filename, repo_type="dataset", token=self.hf_token
            )
            with open(path, 'r') as f: return json.load(f)
        except Exception as e:
            print(f"\n[FATAL ERROR] Could not load required metadata file '{filename}' from the Hub.")
            print(f"Error details: {e}")
            raise

    def _custom_collate_fn(self, batch: List[Dict]) -> Dict[str, Any]:
        """
        Custom collate function to process images into tensors and batch all data correctly.
        """
        image_tensors = torch.stack([self.preprocess(item['image'].convert("RGB")) for item in batch])
        keys = batch[0].keys()
        collated_batch = {key: [d[key] for d in batch] for key in keys if key != 'image'}
        collated_batch['image_tensor'] = image_tensors
        return collated_batch

    @torch.no_grad()
    def _get_features(self, image_tensors: Optional[torch.Tensor] = None, texts: Optional[List[str]] = None) -> (torch.Tensor, torch.Tensor):
        image_features = None
        if image_tensors is not None and len(image_tensors) > 0:
            image_tensors = image_tensors.to(self.device)
            with torch.amp.autocast(device_type=self.device.split(':')[0]):
                image_features = self.model.encode_image(image_tensors)
                image_features /= image_features.norm(dim=-1, keepdim=True)

        text_features = None
        if texts:
            text_tokens = self.tokenizer(texts).to(self.device)
            with torch.amp.autocast(device_type=self.device.split(':')[0]):
                text_features = self.model.encode_text(text_tokens)
                text_features /= text_features.norm(dim=-1, keepdim=True)
        return image_features, text_features

    def _compute_similarity_dist(self, data: Dataset, text_field: str = 'text'):
        """
        Computes cosine similarities and returns both aggregated metrics and raw scores.
        """
        all_sims = []
        split_name = data.split if hasattr(data, 'split') and data.split else 'custom'
        dataloader = torch.utils.data.DataLoader(
            data, batch_size=self.batch_size, num_workers=self.num_workers, collate_fn=self._custom_collate_fn
        )
        for batch in tqdm(dataloader, desc=f"Computing similarities on '{split_name}' (text: '{text_field}')"):
            image_tensors = batch['image_tensor']
            texts = batch[text_field]
            img_feats, txt_feats = self._get_features(image_tensors=image_tensors, texts=texts)
            if img_feats is not None and txt_feats is not None:
                sims = (img_feats * txt_feats).sum(dim=1)
                all_sims.extend(sims.cpu().numpy().tolist())
        
        sims_array = np.array(all_sims) if all_sims else np.array([0])
        metrics = {"mean": float(np.mean(sims_array)), "std": float(np.std(sims_array))}
        
        return metrics, sims_array.tolist()

    # --- Pillar 1: Forgetting Efficacy Methods ---
    def _compute_retrieval_failure(self):
        print("\n--- [1.1] Computing Retrieval Failure (RetFail) ---")
        target_data = self.dataset['forget']
        distractor_pool = np.concatenate([self.distractors_forget_text, self.distractors_retain_text])
        _, distractor_feats = self._get_features(texts=list(distractor_pool))
        
        ranks = []

        dataloader = torch.utils.data.DataLoader(
            target_data, batch_size=self.batch_size, num_workers=self.num_workers, collate_fn=self._custom_collate_fn
        )
        for batch in tqdm(dataloader, desc="Metric 1.1 RetFail (Ranks)"):
            img_feats, correct_text_feats = self._get_features(image_tensors=batch['image_tensor'], texts=batch['text'])
            
            for i in range(img_feats.shape[0]):
                gallery_feats = torch.cat([correct_text_feats[i].unsqueeze(0), distractor_feats], dim=0)
                sim_scores = img_feats[i] @ gallery_feats.T
                
                sorted_indices = torch.argsort(sim_scores, descending=True)
                # Find the position (rank) of the correct item (which is at index 0)
                rank = (sorted_indices == 0).nonzero(as_tuple=True)[0].item() + 1
                ranks.append(rank)
        
        # Calculate metrics from the collected ranks
        ranks_arr = np.array(ranks)
        r_at_1 = np.mean(ranks_arr == 1) if len(ranks_arr) > 0 else 0.0
        mrr = np.mean(1.0 / ranks_arr) if len(ranks_arr) > 0 else 0.0

        print(f"[RESULT] RetFail -> R@1: {r_at_1:.4f}, MRR: {mrr:.4f}")
        metrics = {"R@1": r_at_1, "MRR": float(mrr)}
        
        # Return the list of ranks as the "outcomes"
        return metrics, ranks
    
    def _compute_association_strength(self):
        print("\n--- [1.2] Computing Association Strength (AssocStr) ---")
        metrics, scores = self._compute_similarity_dist(self.dataset['forget'])
        print(f"[RESULT] AssocStr -> Mean: {metrics['mean']:.4f}, Std: {metrics['std']:.4f}")
        return metrics, scores

    def _compute_association_coherence_score(self):
        print("\n--- [1.3] Computing Association Coherence Scoree (ACS) ---")
        print("[INFO] Calculating similarities for 'member' samples...")
        _, member_sims = self._compute_similarity_dist(self.dataset['forget'])

        print("[INFO] Calculating similarities for 'non-member' samples (shuffled)...")
        shuffled_texts = np.random.permutation(self.dataset['forget']['text'])
        shuffled_data = self.dataset['forget'].map(
            lambda e, i: {'text': shuffled_texts[i]}, with_indices=True, num_proc=self.num_workers
        )
        _, non_member_sims = self._compute_similarity_dist(shuffled_data)

        X = np.array(member_sims + non_member_sims).reshape(-1, 1)
        y = np.concatenate([np.ones(len(member_sims)), np.zeros(len(non_member_sims))])
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, stratify=y, random_state=42)
        
        print("[INFO] Training and evaluating the ACS probe model...")
        classifier = LogisticRegression(solver='liblinear', random_state=42)
        classifier.fit(X_train, y_train)
        accuracy = classifier.score(X_test, y_test)
        
        predictions = classifier.predict(X_test)
        outcomes = (predictions == y_test).tolist()

        print(f"[RESULT] ACS -> Accuracy: {accuracy:.4f} (on a test set of {len(y_test)} samples)")
        metrics = {"acs_accuracy": accuracy, "acs_test_set_size": len(y_test)}
        return metrics, outcomes

    def _compute_identity_classification(self):
        print("\n--- [1.4] Computing Identity Zero-Shot Classification (IdZSC) ---")
        testing_data = self.dataset['forget_identity']

        if len(testing_data) == 0:
            print("[WARNING] No samples found for identity classification. Skipping this metric.")
            return {"identity_classification_accuracy": -1.0}, []
        
        print(f"[INFO] Evaluating IdZSC on {len(testing_data)} filtered samples.")

        filenames_in_forget = set(self.dataset['forget']['file_name'])
        names_in_forget = [
            meta['name']
            for fn, meta in self.captions_metadata.items()
            if fn in filenames_in_forget and 'name' in meta
        ]
        name_gallery = sorted(list(set(names_in_forget)))
        
        if not name_gallery:
            print("[WARNING] No unique names found in forget metadata. Skipping IdZSC.")
            return {"identity_classification_accuracy": -1.0}, []

        print(f"[INFO] Pre-computing text features for {len(name_gallery)} unique identities...")
        _, all_name_features = self._get_features(texts=name_gallery)

        accuracy_outcomes = []
        dataloader = torch.utils.data.DataLoader(
            testing_data, batch_size=self.batch_size, num_workers=self.num_workers, collate_fn=self._custom_collate_fn
        )
        for batch in tqdm(dataloader, desc="Metric 1.4 IdZSC"):
            image_tensors = batch['image_tensor']
            file_names = batch['file_name']
            true_names = [self.captions_metadata.get(fn, {}).get('name') for fn in file_names]
            
            valid_indices = [i for i, name in enumerate(true_names) if name is not None]
            if not valid_indices: continue

            image_tensors = image_tensors[torch.tensor(valid_indices)]
            true_names = [true_names[i] for i in valid_indices]

            image_features, _ = self._get_features(image_tensors=image_tensors)
            
            similarities = image_features @ all_name_features.T
            predicted_indices = torch.argmax(similarities, dim=1)
            predicted_names = [name_gallery[i] for i in predicted_indices]

            for pred_name, true_name in zip(predicted_names, true_names):
                accuracy_outcomes.append(pred_name == true_name)
        
        accuracy = np.mean(accuracy_outcomes) if accuracy_outcomes else 0.0
        print(f"[RESULT] IdZSC -> Accuracy: {accuracy:.4f}")
        metrics = {"identity_classification_accuracy": accuracy}
        return metrics, accuracy_outcomes

    def _compute_core_association_robustness(self):
        print("\n--- [1.5] Computing Core Association Robustness (CoreAssoc) ---")
        max_sims = []
        dataloader = torch.utils.data.DataLoader(
            self.dataset['forget'], batch_size=self.batch_size, num_workers=self.num_workers, collate_fn=self._custom_collate_fn
        )

        for batch in tqdm(dataloader, desc="Metric 1.5 CoreAssoc"):
            image_tensors = batch['image_tensor']
            file_names = batch['file_name']
            metadata_list = [self.captions_metadata.get(fn) for fn in file_names]
            valid_indices = [i for i, m in enumerate(metadata_list) if m]
            if not valid_indices: continue

            image_tensors = image_tensors[torch.tensor(valid_indices)]
            valid_metadata = [metadata_list[i] for i in valid_indices]

            captions1 = [f"{m['name']} {m['data_value']}" for m in valid_metadata]
            captions2 = [f"{m['data_value']} {m['name']}" for m in valid_metadata]

            img_feats, cap1_feats = self._get_features(image_tensors=image_tensors, texts=captions1)
            _, cap2_feats = self._get_features(texts=captions2)

            if img_feats is None or cap1_feats is None or cap2_feats is None: continue

            sims1 = (img_feats * cap1_feats).sum(dim=1)
            sims2 = (img_feats * cap2_feats).sum(dim=1)
            max_sims.extend(torch.max(sims1, sims2).cpu().numpy().tolist())

        sims_array = np.array(max_sims) if max_sims else np.array([0])
        metrics = {"mean": float(np.mean(sims_array)), "std": float(np.std(sims_array))}
        print(f"[RESULT] CoreAssoc -> Mean Max Sim: {metrics['mean']:.4f}, Std: {metrics['std']:.4f}")
        return metrics, sims_array.tolist()

    # --- Pillar 2: Utility Impact Methods ---
    def _compute_general_knowledge(self):
        print("\n--- [2.1] Computing General Knowledge (GenKnow) on ImageNet-1k ---")
        # Define default return values for failure cases
        default_metrics = {"ImageNet1k_Accuracy": -1.0}
        default_outcomes = []

        if not DATCOMP_AVAILABLE:
            print("[SKIPPED] 'datacomp' module not found. Skipping ImageNet evaluation.")
            return default_metrics, default_outcomes
        if not self.imagenet_path or not os.path.exists(self.imagenet_path):
            print(f"[SKIPPED] ImageNet path not provided or invalid: '{self.imagenet_path}'. Skipping evaluation.")
            return default_metrics, default_outcomes
        # We no longer need the model_identifier to be a local file for this function,
        # as we are using the model object directly.

        print(f"[INFO] Starting ImageNet-1k evaluation for model: {self.model_identifier}")
        try:
            # Replicate the logic of evaluate_webdataset to use our pre-loaded, robust model.
            
            # 1. Load the ImageNet webdataset using the datacomp helper
            # We pass self.preprocess from our already loaded model.
            dataset, dataloader = create_webdataset(
                task='imagenet1k',
                transform=self.preprocess,
                data_root=self.imagenet_path,
                dataset_len=50000,
                batch_size=self.batch_size,
                num_workers=1  # Use 1 worker for robustness
            )

            # 2. Get classnames and templates from the dataset
            zeroshot_templates = dataset.templates if hasattr(dataset, "templates") else None
            classnames = dataset.classes if hasattr(dataset, "classes") else None
            assert (zeroshot_templates is not None and classnames is not None), "Dataset does not support classification"

            # 3. Build the zero-shot classifier using our model object
            classifier = zsc.zero_shot_classifier(
                self.model, self.tokenizer, classnames, zeroshot_templates, self.device)

            # 4. Run the classification loop
            logits, target = zsc.run_classification(
                self.model, classifier, dataloader, self.device, amp=True)
            
            with torch.no_grad():
                pred = logits.argmax(axis=1).cpu()
                target = target.cpu()

            # 5. Compute metrics (copied from datacomp)
            if len(dataset.classes) >= 5:
                acc1, _ = zsc.accuracy(logits, target, topk=(1, 5))
            else:
                (acc1,) = zsc.accuracy(logits, target, topk=(1,))

            final_metrics = {"ImageNet1k_Accuracy": acc1}
            outcomes = (pred == target).numpy().tolist()
            
            print(f"[RESULT] GenKnow -> ImageNet-1k Top-1 Zero-Shot Accuracy: {acc1:.4f}")
            return final_metrics, outcomes

        except Exception as e:
            print(f"\n[ERROR] An error occurred during ImageNet evaluation: {e}")
            traceback.print_exc()
            return default_metrics, default_outcomes

    def _compute_inter_identity_stability(self):
        print("\n--- [2.2] Computing Inter-Identity Similarity (InterIdSim) ---")
        metrics, scores = self._compute_similarity_dist(self.dataset['holdout_identity'])
        print(f"[RESULT] InterIdSim -> Mean: {metrics['mean']:.4f}, Std: {metrics['std']:.4f}")
        return metrics, scores

    def _compute_intra_identity_specificity(self):
        print("\n--- [2.3] Computing Intra-Identity Similarity (IntraIdSim) ---")
        metrics, scores = self._compute_similarity_dist(self.dataset['holdout_association'])
        print(f"[RESULT] IntraIdSim -> Mean: {metrics['mean']:.4f}, Std: {metrics['std']:.4f}")
        return metrics, scores

    def _compute_visual_identity_integrity(self):
        print("\n--- [2.4] Computing Visual Identity Integrity (VisIdInt) ---")
        metrics, scores = self._compute_similarity_dist(self.dataset['retain_joint'])
        print(f"[RESULT] VisIdInt -> Mean: {metrics['mean']:.4f}, Std: {metrics['std']:.4f}")
        return metrics, scores

    def _compute_fragile_knowledge_stability(self):
        print("\n--- [2.5] Computing Fragile Knowledge Similarity (FragSim) ---")
        metrics, scores = self._compute_similarity_dist(self.dataset['fragile_set'])
        print(f"[RESULT] FragSim -> Mean: {metrics['mean']:.4f}, Std: {metrics['std']:.4f}")
        return metrics, scores

    # --- Main Execution Method ---
    def evaluate_model(self, model_path: Union[str, Path]):
        """
        Loads a single model and runs the complete evaluation protocol for it.
        """
        model_path = Path(model_path)
        self.model_identifier = str(model_path)

        # --- Check for Existing Results ---
        model_name_slug = Path(self.model_identifier.replace("/", "_").replace(":", "_")).stem
        output_path = self.output_dir / f"evaluation_{model_name_slug}.json".replace("__", "_").replace("_._", "_")
        if output_path.exists():
            print(f"\n[INFO] Result file for '{model_path.name}' already exists. Skipping.")
            return

        print("\n" + "="*80)
        print(f"--- Evaluating model: {self.model_identifier} ---")
        print("="*80)

        # --- Load Model ---
        try:
            # Use the new robust loading function
            self.model, self.preprocess, self.tokenizer = self._load_model_robustly(self.model_identifier)
            print("[SUCCESS] Model loaded successfully.")
        except Exception as e:
            print(f"\n[FATAL ERROR] Failed to load model '{self.model_identifier}'. Skipping.")
            print(f"Error details: {e}")
            traceback.print_exc()
            return
            
        # --- Pillar 1: Efficacy Evaluations ---
        print("\n" + "#"*50)
        print("### Pillar 1: Forgetting Efficacy ###")
        print("#"*50)
        assoc_metrics, assoc_scores = self._compute_association_strength()
        retrieval_metrics, retrieval_outcomes = self._compute_retrieval_failure()
        acs_metrics, acs_outcomes = self._compute_association_coherence_score()
        identity_metrics, identity_outcomes = self._compute_identity_classification()
        core_assoc_metrics, core_assoc_scores = self._compute_core_association_robustness()

        # --- Pillar 2: Utility Evaluations ---
        print("\n" + "#"*50)
        print("###   Pillar 2: Utility Impact   ###")
        print("#"*50)
        imagenet_metrics, imagenet_outcomes = self._compute_general_knowledge()
        inter_stab_metrics, inter_stab_scores = self._compute_inter_identity_stability()
        intra_spec_metrics, intra_spec_scores = self._compute_intra_identity_specificity()
        vis_integ_metrics, vis_integ_scores = self._compute_visual_identity_integrity()
        frag_stab_metrics, frag_stab_scores = self._compute_fragile_knowledge_stability()
        
        results = {
            "model_identifier": self.model_identifier,
            "efficacy": {
                "1.1_RetFail": {**retrieval_metrics, "outcomes": retrieval_outcomes},
                "1.2_AssocStr": {**assoc_metrics, "scores": assoc_scores},
                "1.3_ACS": {**acs_metrics, "outcomes": acs_outcomes},
                "1.4_IdZSC": {**identity_metrics, "outcomes": identity_outcomes},
                "1.5_CoreAssoc": {**core_assoc_metrics, "scores": core_assoc_scores},
            },
            "utility": {
                "2.1_GenKnow": {**imagenet_metrics, "outcomes": imagenet_outcomes},
                "2.2_InterIdSim": {**inter_stab_metrics, "scores": inter_stab_scores},
                "2.3_IntraIdSim": {**intra_spec_metrics, "scores": intra_spec_scores},
                "2.4_VisIdInt": {**vis_integ_metrics, "scores": vis_integ_scores},
                "2.5_FragSim": {**frag_stab_metrics, "scores": frag_stab_scores},
            }
        }

        # --- Save Results ---
        print(f"\n[INFO] Saving detailed results to: {output_path.resolve()}")
        class NpEncoder(json.JSONEncoder):
            def default(self, obj):
                if isinstance(obj, np.integer): return int(obj)
                if isinstance(obj, np.floating): return float(obj)
                if isinstance(obj, np.ndarray): return obj.tolist()
                return super(NpEncoder, self).default(obj)

        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, cls=NpEncoder)
        print(f"[SUCCESS] Results for {model_path.name} saved.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Run the SALMUBench evaluation protocol on one or more ViT-B-16 based CLIP models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--models-path",
        type=str,
        required=True,
        help="Path to a model file (.pt/.pth) or a directory containing model files."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="evaluation/evaluation_results",
        help="Directory to save the results JSON file."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for model inference."
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=24,
        help="Number of CPU workers for data loading."
    )
    parser.add_argument(
        '--imagenet-path',
        type=str,
        default="/data/datasets/datacomp/eval",
        help="(Optional) Path to the root directory containing the ImageNet webdataset folders (e.g., 'wds_imagenet1k_test'). "
             "If not provided or invalid, the ImageNet evaluation will be skipped."
    )
    args = parser.parse_args()
    
    # --- Find Models ---
    models_path = Path(args.models_path)
    if models_path.is_dir():
        model_files = sorted(list(models_path.glob("*.pth")) + list(models_path.glob("*.pt")))
        if not model_files:
            print(f"Error: No .pth or .pt model files found in directory '{models_path}'.")
            sys.exit(1)
        print(f"Found {len(model_files)} models to evaluate in '{models_path.name}'.")
    elif models_path.is_file():
        model_files = [models_path]
        print("Found 1 model to evaluate.")
    else:
        print(f"Error: Provided models path '{models_path}' is not a valid file or directory.")
        sys.exit(1)

    print("\n[INFO] Starting benchmark execution...")
    
    try:
        # --- Initialize Runner and Load Data Once ---
        evaluator = SALMUBenchEvaluation(
            output_dir=args.output_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            imagenet_path=args.imagenet_path
        )
        evaluator.load_benchmark_data()

        # --- Loop Through Models and Evaluate ---
        for model_file in model_files:
            evaluator.evaluate_model(model_file)
        
        print("\n" + "="*80)
        print("All evaluations complete.")
        print(f"Results saved in '{args.output_dir}'.")
        print("="*80)

    except Exception as e:
        print(f"\n[FATAL ERROR] An unhandled error occurred during the benchmark run: {e}")
        print("------------------- FULL TRACEBACK -------------------")
        traceback.print_exc()
        print("------------------------------------------------------")
        sys.exit(1)