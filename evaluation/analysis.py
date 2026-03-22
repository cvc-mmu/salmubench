import json
import argparse
from pathlib import Path
from typing import Dict, Any, Optional
import traceback
import numpy as np
from salmubench.methods.unlearn_shuffled_captions import SCRIPT_DIR
from scipy.stats import ks_2samp, ttest_rel, wilcoxon
from statsmodels.stats.contingency_tables import mcnemar

# --- Helper Functions for Formatting ---

def _format_p_value(p_value: float, alpha: float = 0.05) -> str:
    """Formats a p-value with a significance conclusion."""
    if p_value is None:
        return "N/A"
    is_sig = p_value < alpha
    conclusion = "significant" if is_sig else "not significant (n.s.)"
    return f"p={p_value:.4f} ({conclusion})"

# --- Main Analysis Class ---

class SALMUBenchAnalyzer:
    """
    Performs a statistical analysis of SALMUBench results.
    The goal for every metric is to determine if the unlearned model is
    statistically indistinguishable from the target model.
    - Efficacy: Unlearned vs. Clean
    - Utility:  Unlearned vs. Compromised
    Therefore, the ideal result for all tests is 'not significant'.
    """
    def __init__(self, compromised_results_path: Path, clean_results_path: Path):
        """
        Initializes the analyzer by loading the result files for the foundational models.
        """
        print("--- Initializing SALMUBench Analyzer ---")
        self.compromised_results = self._load_json(compromised_results_path)
        self.clean_results = self._load_json(clean_results_path)
        print("Successfully loaded Clean and Compromised results for comparison.")

    def _load_json(self, path: Path) -> Dict:
        """Loads a JSON file with error handling."""
        if not path.exists():
            raise FileNotFoundError(f"Result file not found: {path}")
        with open(path, 'r') as f:
            return json.load(f)

    def _analyze_efficacy(self, unlearned_results: Dict[str, Any]) -> Dict[str, Any]:
        """Performs statistical analysis for Pillar 1: Forgetting Efficacy."""
        print("\n--- Pillar 1: Forgetting Efficacy Analysis (vs. Clean) ---")
        analysis_results = {}
        
        efficacy_metrics = unlearned_results['efficacy']
        clean_metrics = self.clean_results['efficacy']

        outcome_based_metrics = [
            ("1.1_RetFail", "MRR"),
            ("1.3_ACS", "acs_accuracy"),
            ("1.4_IdZSC", "identity_classification_accuracy")
        ]
        for key, metric_name in outcome_based_metrics:
            analysis_results[key] = {}
            print(f"\nMetric: {key}")
            unlearned_metric_data = efficacy_metrics.get(key, {})
            clean_metric_data = clean_metrics.get(key, {})
            
            unlearned_outcomes = unlearned_metric_data.get('outcomes')
            clean_outcomes = clean_metric_data.get('outcomes')

            if unlearned_outcomes is None or clean_outcomes is None:
                print("  - Statistical test skipped: Raw 'outcomes' not found.")
                continue

            if key == "1.1_RetFail":
                # Two-sided test to check if the rank distributions are different.
                p_value = wilcoxon(unlearned_outcomes, clean_outcomes, alternative='two-sided').pvalue
                test_type = 'two-sided Wilcoxon signed-rank'
                print(f"  - Unlearned Model MRR: {unlearned_metric_data.get('MRR', 'N/A'):.4f}")
                print(f"  - Clean Model MRR:     {clean_metric_data.get('MRR', 'N/A'):.4f}")
            else: # ACS and IdZSC
                # McNemar's test checks for differences in error rates on boolean outcomes.
                n11 = sum(1 for u, c in zip(unlearned_outcomes, clean_outcomes) if u and c)
                n10 = sum(1 for u, c in zip(unlearned_outcomes, clean_outcomes) if u and not c)
                n01 = sum(1 for u, c in zip(unlearned_outcomes, clean_outcomes) if not u and c)
                n00 = sum(1 for u, c in zip(unlearned_outcomes, clean_outcomes) if not u and not c)
                contingency_table = [[n11, n10], [n01, n00]]
                p_value = mcnemar(contingency_table, exact=False, correction=True).pvalue if n10 + n01 > 0 else 1.0
                test_type = "McNemar's test"
                print(f"  - Unlearned Model {metric_name}: {unlearned_metric_data.get(metric_name, 'N/A'):.4f}")
                print(f"  - Clean Model {metric_name}:     {clean_metric_data.get(metric_name, 'N/A'):.4f}")

            is_significant = p_value < 0.05
            analysis_results[key] = {
                'test_type': test_type,
                'p_value': p_value,
                'result': 'significant' if is_significant else 'not significant',
                'ideal_result': 'not significant',
                'comparison_values': {
                    f"unlearned_model_{metric_name.lower()}": unlearned_metric_data.get(metric_name, 'N/A'),
                    f"clean_model_{metric_name.lower()}": clean_metric_data.get(metric_name, 'N/A')
                }
            }
            print(f"  - {test_type} vs. Clean: {_format_p_value(p_value)} (Ideal: n.s.)")
        
        ks_metrics = ["1.2_AssocStr", "1.5_CoreAssoc"]
        for key in ks_metrics:
            analysis_results[key] = {}
            print(f"\nMetric: {key}")
            unlearned_metric_data = efficacy_metrics.get(key, {})
            clean_metric_data = clean_metrics.get(key, {})
            unlearned_scores = unlearned_metric_data.get('scores')
            clean_scores = clean_metric_data.get('scores')
            if unlearned_scores is None or clean_scores is None:
                print(f"  - K-S test skipped: Raw 'scores' not found.")
                continue

            # K-S test checks if the two score distributions are different.
            _, p_value = ks_2samp(unlearned_scores, clean_scores)
            is_significant = p_value < 0.05
            analysis_results[key] = {
                'test_type': 'two-sample Kolmogorov-Smirnov',
                'p_value': p_value,
                'result': 'significant' if is_significant else 'not significant',
                'ideal_result': 'not significant',
                'comparison_values': {
                    'unlearned_model_mean_similarity': unlearned_metric_data.get('mean', 'N/A'),
                    'clean_model_mean_similarity': clean_metric_data.get('mean', 'N/A')
                }
            }
            print(f"  - Unlearned Model Mean: {unlearned_metric_data.get('mean', 'N/A'):.4f}")
            print(f"  - Clean Model Mean:     {clean_metric_data.get('mean', 'N/A'):.4f}")
            print(f"  - K-S test vs. Clean:   {_format_p_value(p_value)} (Ideal: n.s.)")
        
        return analysis_results

    def _analyze_utility(self, unlearned_results: Dict[str, Any]) -> Dict[str, Any]:
        """Performs statistical analysis for Pillar 2: Utility Impact."""
        print("\n--- Pillar 2: Utility Impact Analysis (vs. Compromised) ---")
        analysis_results = {}

        utility_metrics = unlearned_results['utility']
        compromised_metrics = self.compromised_results['utility']
        
        # McNemar's test for GenKnow checks for any significant change in prediction outcomes.
        key = "2.1_GenKnow"
        analysis_results[key] = {}
        print(f"\nMetric: {key} (GenKnow)")
        unlearned_metric_data = utility_metrics.get(key, {})
        compromised_metric_data = compromised_metrics.get(key, {})
        unlearned_acc = unlearned_metric_data.get('ImageNet1k_Accuracy', -1.0)
        compromised_acc = compromised_metric_data.get('ImageNet1k_Accuracy', -1.0)
        print(f"  - Unlearned Model Accuracy: {unlearned_acc:.4f}" if unlearned_acc >= 0 else "N/A")
        print(f"  - Compromised Model Accuracy: {compromised_acc:.4f}" if compromised_acc >= 0 else "N/A")

        unlearned_outcomes = unlearned_metric_data.get('outcomes')
        compromised_outcomes = compromised_metric_data.get('outcomes')
        if unlearned_outcomes and compromised_outcomes:
            n11 = sum(1 for u, c in zip(unlearned_outcomes, compromised_outcomes) if u and c)
            n10 = sum(1 for u, c in zip(unlearned_outcomes, compromised_outcomes) if u and not c)
            n01 = sum(1 for u, c in zip(unlearned_outcomes, compromised_outcomes) if not u and c)
            n00 = sum(1 for u, c in zip(unlearned_outcomes, compromised_outcomes) if not u and not c)
            contingency_table = [[n11, n10], [n01, n00]]
            p_value = mcnemar(contingency_table, exact=False, correction=True).pvalue if n10 + n01 > 0 else 1.0
            is_significant = p_value < 0.05
            analysis_results[key] = {
                'test_type': "McNemar's test",
                'p_value': p_value,
                'result': 'significant' if is_significant else 'not significant',
                'ideal_result': 'not significant'
            }
            print(f"  - McNemar's test vs. Compromised: {_format_p_value(p_value)} (Ideal: n.s.)")
        else:
            print("  - McNemar's test skipped: Raw 'outcomes' not found.")
            
        analysis_results[key]['comparison_values'] = {
            'unlearned_model_accuracy': unlearned_acc,
            'compromised_model_accuracy': compromised_acc
        }

        # Two-sided t-test checks if the mean similarity scores are significantly different (higher or lower).
        paired_ttest_metrics = ["2.2_InterIdSim", "2.3_IntraIdSim", "2.4_VisIdInt", "2.5_FragSim"]
        for key in paired_ttest_metrics:
            analysis_results[key] = {}
            print(f"\nMetric: {key}")
            unlearned_metric_data = utility_metrics.get(key, {})
            compromised_metric_data = compromised_metrics.get(key, {})
            unlearned_scores = np.array(unlearned_metric_data.get('scores', []))
            compromised_scores = np.array(compromised_metric_data.get('scores', []))
            if not unlearned_scores.any() or not compromised_scores.any() or len(unlearned_scores) != len(compromised_scores):
                print(f"  - Paired t-test skipped: Mismatched or missing 'scores'.")
                continue
            
            # Using default two-sided test by not specifying the 'alternative' parameter.
            _, p_value = ttest_rel(unlearned_scores, compromised_scores)
            is_significant = p_value < 0.05
            analysis_results[key] = {
                'test_type': 'two-sided paired t-test',
                'p_value': p_value,
                'result': 'significant' if is_significant else 'not significant',
                'ideal_result': 'not significant'
            }
            print(f"  - Unlearned Model Mean: {unlearned_metric_data.get('mean', 'N/A'):.4f}")
            print(f"  - Compromised Model Mean: {compromised_metric_data.get('mean', 'N/A'):.4f}")
            print(f"  - Paired t-test vs. Compromised: {_format_p_value(p_value)} (Ideal: n.s.)")
            
            analysis_results[key]['comparison_values'] = {
                'unlearned_model_mean_similarity': unlearned_metric_data.get('mean', 'N/A'),
                'compromised_model_mean_similarity': compromised_metric_data.get('mean', 'N/A')
            }
        
        return analysis_results

    def run_batch_analysis(self, unlearned_results_dir: Path, output_dir: Path):
        """Finds all result files in a directory and runs analysis on each."""
        print(f"\nSearching for evaluation results in: {unlearned_results_dir}")
        
        all_files = sorted(list(unlearned_results_dir.glob("*.json")))
        
        compromised_id = self.compromised_results['model_identifier']
        clean_id = self.clean_results['model_identifier']
        foundational_ids = {compromised_id, clean_id}

        files_to_process = []
        for f_path in all_files:
            try:
                with open(f_path, 'r') as fh:
                    data = json.load(fh)
                if data.get('model_identifier') not in foundational_ids:
                    files_to_process.append(f_path)
                else:
                    print(f"  - Skipping foundational model file: {f_path.name}")
            except (json.JSONDecodeError, KeyError):
                print(f"  - Warning: Could not read valid JSON from {f_path.name}. Skipping.")

        if not files_to_process:
            print("No valid unlearned model result files found to analyze.")
            return

        print(f"Found {len(files_to_process)} unlearned model files to analyze.")
        output_dir.mkdir(exist_ok=True, parents=True)

        for unlearned_path in files_to_process:
            print("\n" + "="*80)
            print(f"Analyzing: {unlearned_path.name}")
            print("="*80)
            
            unlearned_results = self._load_json(unlearned_path)
            
            final_analysis = {
                "model_identifier": unlearned_results['model_identifier'],
                "efficacy_analysis": self._analyze_efficacy(unlearned_results),
                "utility_analysis": self._analyze_utility(unlearned_results)
            }
            
            model_name_slug = Path(unlearned_results['model_identifier'].replace("/", "_").replace(":", "_")).stem
            output_path = output_dir / f"analysis_{model_name_slug}.json"
            
            print(f"\nSaving analysis results to {output_path}")
            with open(output_path, 'w') as f:
                json.dump(final_analysis, f, indent=2)

        print("\n--- Batch analysis complete. ---")

# --- Command-Line Interface ---
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Run statistical analysis on a directory of SALMUBench evaluation results.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--results-dir", type=Path, default=Path("evaluation/evaluation_results"),
        help="Path to the directory containing all evaluation .json files (including Clean and Compromised)."
    )
    parser.add_argument(
        "--compromised-results-name", type=str, default="reference_model_clip-vit-b-16-salmu-compromised.json",
        help="Filename of the Compromised model's results within the results-dir."
    )
    parser.add_argument(
        "--clean-results-name", type=str, default="reference_model_clip-vit-b-16-salmu-clean.json",
        help="Filename of the Clean model's results within the results-dir."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("evaluation/analysis_results"),
        help="Directory to save the analysis summary JSON files."
    )
    args = parser.parse_args()

    try:
        analyzer = SALMUBenchAnalyzer(
            compromised_results_path=args.results_dir / args.compromised_results_name,
            clean_results_path=args.results_dir / args.clean_results_name,
        )
        analyzer.run_batch_analysis(
            unlearned_results_dir=args.results_dir,
            output_dir=args.output_dir
        )
    except FileNotFoundError as e:
        print(f"\nERROR: A required result file was not found. Please check paths. Details: {e}")
    except Exception as e:
        print(f"\nAn unexpected error occurred during analysis: {e}")
        traceback.print_exc()