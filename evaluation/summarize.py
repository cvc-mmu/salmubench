import json
import re
from pathlib import Path
from typing import List, Dict, Any
import argparse

# --- Configuration: Maps JSON keys to table headers and defines column order ---
METRIC_MAPPING = {
    # Efficacy
    "1.1_RetFail": ("RetFail", "MRR"),
    "1.2_AssocStr": ("AssocStr", "mean"),
    "1.3_ACS": ("ACS", "acs_accuracy"),
    "1.4_IdZSC": ("IdZSC", "identity_classification_accuracy"),
    "1.5_CoreAssoc": ("CoreAssoc", "mean"),
    # Utility
    "2.1_GenKnow": ("GenKnow", "ImageNet1k_Accuracy"),
    "2.2_InterIdSim": ("InterIdSim", "mean"),
    "2.3_IntraIdSim": ("IntraIdSim", "mean"),
    "2.4_VisIdInt": ("VisIdInt", "mean"),
    "2.5_FragSim": ("FragSim", "mean"),
}
EFFICACY_KEYS = ["1.1_RetFail", "1.2_AssocStr", "1.3_ACS", "1.4_IdZSC", "1.5_CoreAssoc"]
UTILITY_KEYS = ["2.1_GenKnow", "2.2_InterIdSim", "2.3_IntraIdSim", "2.4_VisIdInt", "2.5_FragSim"]
ALL_METRIC_KEYS = EFFICACY_KEYS + UTILITY_KEYS

def clean_model_name(path: Path) -> str:
    """Creates a cleaner model name from its filename."""
    # Updated to handle the new "evaluation_" prefix
    name = path.stem.replace("evaluation_", "").replace("unlearned_models_", "").replace("checkpoint_", "")
    if "Clean" in name: return "Clean"
    if "Compromised" in name: return "Compromised"
    return name

def collect_all_results(results_dir: Path) -> List[Dict[str, Any]]:
    """Gathers and processes data from all JSON files in the directory."""
    all_results = []
    json_files = sorted(list(results_dir.glob("*.json")))
    if not json_files: return []

    for result_path in json_files:
        with open(result_path, 'r') as f:
            data = json.load(f)
        model_results = {"Model": clean_model_name(result_path)}
        for key in ALL_METRIC_KEYS:
            abbr, value_key = METRIC_MAPPING[key]
            pillar = "efficacy" if key in EFFICACY_KEYS else "utility"
            try:
                value = data[pillar][key][value_key]
                if abbr == "GenKnow" and value < 0:
                    model_results[abbr] = "N/A"
                else:
                    model_results[abbr] = f"{value:.3f}"
            except (KeyError, TypeError):
                model_results[abbr] = "---"
        all_results.append(model_results)
    return all_results

def sort_results(results: List[Dict[str, Any]], sort_key: str) -> List[Dict[str, Any]]:
    """Sorts the results based on the provided sort_key and adds a target score row."""
    # Separate foundational models from unlearned models
    foundational = [r for r in results if "Compromised" in r['Model'] or "Clean" in r['Model']]
    foundational.sort(key=lambda x: 0 if "Clean" in x['Model'] else 1)
    unlearned_models = [r for r in results if r not in foundational]

    clean_results = next((r for r in foundational if "Clean" in r['Model']), None)
    compromised_results = next((r for r in foundational if "Compromised" in r['Model']), None)

    # --- Main Sorting Logic ---
    if sort_key == 'alphanumeric':
        print("\nSorting by: Alphanumeric Model Name")
        sorted_list = sort_alphanumerically(foundational, unlearned_models)
    
    else: # Handles 'similarity' and single metric sorting
        if not clean_results or not compromised_results:
            print("Warning: Foundational model results not found. Cannot sort by distance. Falling back to alphanumeric.")
            return sort_alphanumerically(foundational, unlearned_models)

        if sort_key == 'similarity':
            print("\nSorting by: Hybrid Distance (Efficacy to Clean, Utility to Compromised)")
            for model in unlearned_models:
                total_dist, metric_count = 0, 0
                # Efficacy distance (compare to Clean/Oracle)
                for key in EFFICACY_KEYS:
                    abbr, _ = METRIC_MAPPING[key]
                    try:
                        total_dist += abs(float(model[abbr]) - float(clean_results[abbr]))
                        metric_count += 1
                    except (ValueError, KeyError): continue
                # Utility distance (compare to Compromised)
                for key in UTILITY_KEYS:
                    abbr, _ = METRIC_MAPPING[key]
                    try:
                        total_dist += abs(float(model[abbr]) - float(compromised_results[abbr]))
                        metric_count += 1
                    except (ValueError, KeyError): continue
                model['distance'] = total_dist / metric_count if metric_count > 0 else float('inf')
        
        else: # Single metric sorting
            print(f"\nSorting by: Distance to Target for metric '{sort_key}'")
            # Find the full key and pillar for the given abbreviation
            metric_key, pillar = next(((k, "efficacy" if k in EFFICACY_KEYS else "utility") for k, (abbr, _) in METRIC_MAPPING.items() if abbr == sort_key), (None, None))
            
            target_model = clean_results if pillar == "efficacy" else compromised_results
            
            for model in unlearned_models:
                try:
                    model['distance'] = abs(float(model[sort_key]) - float(target_model[sort_key]))
                except (ValueError, KeyError):
                    model['distance'] = float('inf') # Put models without the metric at the end

        unlearned_models.sort(key=lambda x: x.get('distance', float('inf')))
        sorted_list = foundational + unlearned_models

    # --- Create and insert the Target Score Row ---
    if clean_results and compromised_results:
        target_row = {"Model": "Target Score"}
        for key in EFFICACY_KEYS:
            abbr, _ = METRIC_MAPPING[key]
            target_row[abbr] = clean_results.get(abbr, "---")
        for key in UTILITY_KEYS:
            abbr, _ = METRIC_MAPPING[key]
            target_row[abbr] = compromised_results.get(abbr, "---")
        
        compromised_index = next((i for i, r in enumerate(sorted_list) if "Compromised" in r['Model']), -1)
        if compromised_index != -1:
            sorted_list.insert(compromised_index + 1, target_row)
            
    return sorted_list

def sort_alphanumerically(foundational, unlearned_models):
    """Helper for natural sorting of model names with budgets."""
    def get_sort_key(model_name):
        # This regex now handles both "xNUMBER" and "NUMBERx" formats for the budget.
        # It looks for a base name, followed by an optional 'x', then digits, and an optional 'x'.
        # Example matches: "model_x10", "model_10x", "method_5x"
        match = re.search(r'(.*?)_?(?:x(\d+)|\d+x)$', model_name.lower())             
        if match:
            # group(1) is the base name, group(2) is the number if it follows 'x'
            # if group(2) is None, it means the format was NUMBERx, so we find the number part.
            base_name = match.group(1)
            budget_str = re.search(r'(\d+)', match.group(0)).group(1)
            return (base_name, int(budget_str))
        return (model_name, 0)
    
    unlearned_models.sort(key=lambda x: get_sort_key(x['Model']))
    return foundational + unlearned_models

def print_results_table(results: List[Dict[str, Any]], model_col_width: int, sort_key: str):
    """Prints the aggregated results in a dynamically formatted table."""
    metric_col_width = 12
    show_distance_col = sort_key != 'alphanumeric'
    dist_col_width = 15 if show_distance_col else 0

    efficacy_headers = [METRIC_MAPPING[k][0] for k in EFFICACY_KEYS]
    utility_headers = [METRIC_MAPPING[k][0] for k in UTILITY_KEYS]
    all_headers = efficacy_headers + utility_headers

    efficacy_span = len(efficacy_headers) * (metric_col_width + 1)
    utility_span = len(utility_headers) * (metric_col_width + 1)
    header_line_length = model_col_width + dist_col_width + efficacy_span + utility_span + 4

    # Dynamic distance header
    if sort_key == 'similarity':
        dist_header = 'Dist.(Efc/Uti)'
    else:
        dist_header = f'Dist({sort_key})'

    print("\n" + "=" * (header_line_length-1))
    pillar_header = f"{'':<{model_col_width}} |"
    if show_distance_col: pillar_header += f"{'':<{dist_col_width}}|"
    pillar_header += f"{'Forgetting Efficacy (↓)':^{efficacy_span-1}}|{'Utility Impact (↑)':^{utility_span-1}}|"
    print(pillar_header)

    sub_header = f"{'Model':<{model_col_width}} |"
    if show_distance_col: sub_header += f" {dist_header:<{dist_col_width-1}}|"
    for h in all_headers: sub_header += f" {h:<{metric_col_width-1}}|"
    print(sub_header)
    print("-" * (header_line_length-1))

    for i, row in enumerate(results):
        data_line = f"{row['Model']:<{model_col_width}} |"
        if show_distance_col:
            dist_val_raw = row.get('distance', '')
            dist_val = f"{dist_val_raw:.3f}" if isinstance(dist_val_raw, float) else ''
            data_line += f" {dist_val:>{dist_col_width-2}} |"
        for h in all_headers:
            value_str = row.get(h, '---')
            data_line += f" {value_str:>{metric_col_width-2}} |"
        print(data_line)

        if row['Model'] in ('Compromised', 'Target Score') and i < len(results) - 1:
            print("-" * (header_line_length-1))

    print("=" * (header_line_length-1) + "\n")

def main():
    """Main function to run the summarization."""
    # Define valid sort keys from the METRIC_MAPPING
    metric_abbrs = [v[0] for v in METRIC_MAPPING.values()]
    valid_sort_keys = ['alphanumeric', 'similarity'] + metric_abbrs

    parser = argparse.ArgumentParser(
        description="Summarize SALMUBench evaluation results into a single table.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        '--results-dir', type=Path, default=Path("evaluation/evaluation_results"),
        help="Directory containing the evaluation .json files."
    )
    parser.add_argument(
        '--sort-by', type=str, default='alphanumeric', choices=valid_sort_keys,
        help="Method to sort the unlearned models in the table. Options: 'alphanumeric', 'similarity', or any metric abbreviation from the evaluation results (e.g., 'RetFail', 'GenKnow')."
    )
    args = parser.parse_args()

    if not args.results_dir.exists() or not args.results_dir.is_dir():
        print(f"Error: Directory '{args.results_dir}' not found.")
        return

    print("Summarizing results...")
    all_data = collect_all_results(args.results_dir)
    if not all_data:
        print(f"No .json result files found in '{args.results_dir}'.")
        return

    sorted_data = sort_results(all_data, sort_key=args.sort_by)
    max_len = max(len(d['Model']) for d in all_data) if all_data else len("Model")
    model_col_width = max(len("Model"), len("Target Score"), max_len) + 2

    print_results_table(sorted_data, model_col_width, sort_key=args.sort_by)

if __name__ == "__main__":
    main()