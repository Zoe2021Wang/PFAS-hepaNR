import pandas as pd
import numpy as np
import os
import glob
from sklearn.metrics import f1_score, classification_report
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

def calculate_random_baseline_f1(y_true, random_seed=42):
    """
    Calculate F1 score for random predictions that follow the same distribution as y_true.
    Specifically calculates F1 for positive class (Active) as requested.
    
    Args:
        y_true: True labels (array-like), where 'Active' is positive class
        random_seed: Random seed for reproducibility
        
    Returns:
        dict: Dictionary containing F1 scores and other metrics
    """
    np.random.seed(random_seed)
    
    # Get class distribution
    unique_classes, class_counts = np.unique(y_true, return_counts=True)
    class_probs = class_counts / len(y_true)
    
    # Generate random predictions following the same distribution
    n_samples = len(y_true)
    random_predictions = np.random.choice(unique_classes, size=n_samples, p=class_probs)
    
    # Calculate F1 score specifically for positive class (Active)
    # Convert to binary: Active=1, Inactive=0
    y_true_binary = (y_true == 'Active').astype(int)
    y_pred_binary = (random_predictions == 'Active').astype(int)
    
    # Calculate precision and recall for positive class
    tp = np.sum((y_true_binary == 1) & (y_pred_binary == 1))
    fp = np.sum((y_true_binary == 0) & (y_pred_binary == 1))
    fn = np.sum((y_true_binary == 1) & (y_pred_binary == 0))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_positive = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    # Also calculate traditional F1 scores for comparison
    f1_macro = f1_score(y_true, random_predictions, average='macro')
    f1_micro = f1_score(y_true, random_predictions, average='micro')
    f1_weighted = f1_score(y_true, random_predictions, average='weighted')
    
    # Calculate per-class F1 scores
    f1_per_class = f1_score(y_true, random_predictions, average=None, labels=unique_classes)
    
    # Convert numpy arrays to lists for dictionary creation
    unique_classes_list = unique_classes.tolist()
    f1_per_class_list = f1_per_class.tolist()
    class_counts_list = class_counts.tolist()
    class_probs_list = [float(p) for p in class_probs]
    
    return {
        'f1_positive_class': f1_positive,  # F1 for positive class (active)
        'precision_positive': precision,
        'recall_positive': recall,
        'f1_macro': f1_macro,
        'f1_micro': f1_micro,
        'f1_weighted': f1_weighted,
        'f1_per_class': dict(zip(unique_classes_list, f1_per_class_list)),
        'class_distribution': dict(zip(unique_classes_list, class_counts_list)),
        'class_proportions': dict(zip(unique_classes_list, class_probs_list))
    }

def analyze_test_dataset(file_path):
    """
    Analyze a single test dataset and calculate random baseline F1 scores.
    
    Args:
        file_path: Path to the test CSV file
        
    Returns:
        dict: Analysis results
    """
    try:
        # Load the dataset
        df = pd.read_csv(file_path)
        
        # Extract target variable (Hitcall column)
        if 'Hitcall' not in df.columns:
            raise ValueError(f"Hitcall column not found in {file_path}")
        
        y_true = df['Hitcall'].values
        
        # Calculate random baseline F1 scores
        baseline_results = calculate_random_baseline_f1(y_true)
        
        # Extract dataset information
        dataset_name = os.path.basename(file_path).replace('.csv', '')
        
        return {
            'dataset': dataset_name,
            'n_samples': len(y_true),
            'n_features': len(df.columns) - 1,  # Exclude target
            **baseline_results
        }
        
    except Exception as e:
        print(f"Error processing {file_path}: {str(e)}")
        return None

def main():
    """Main function to analyze all test datasets."""
    
    # Define the data directory
    data_dir = "/home/dataset-assist-0/rouyi/rouyi/Projects/PFAS_hepa/Data/PFAS"
    
    # Find all test files
    test_files = glob.glob(os.path.join(data_dir, "*_test_split*.csv"))
    test_files.sort()
    
    if not test_files:
        print("No test files found!")
        return
    
    print("=" * 80)
    print("RANDOM BASELINE F1 SCORE CALCULATOR FOR PFAS DATASETS")
    print("=" * 80)
    print(f"Found {len(test_files)} test datasets to analyze")
    print()
    
    # Store results
    results = []
    
    # Analyze each test dataset
    for file_path in test_files:
        print(f"Analyzing: {os.path.basename(file_path)}")
        
        result = analyze_test_dataset(file_path)
        if result:
            results.append(result)
            
            # Print summary for this dataset
            print(f"  Samples: {result['n_samples']}")
            print(f"  Class distribution: {result['class_distribution']}")
            print(f"  Class proportions: {result['class_proportions']}")
            print(f"  Random F1 (positive class): {result['f1_positive_class']:.4f}")
            print(f"  Precision (positive): {result['precision_positive']:.4f}")
            print(f"  Recall (positive): {result['recall_positive']:.4f}")
            print(f"  Random F1 (macro): {result['f1_macro']:.4f}")
            print(f"  Random F1 (micro): {result['f1_micro']:.4f}")
            print(f"  Random F1 (weighted): {result['f1_weighted']:.4f}")
            print()
    
    # Create summary DataFrame
    if results:
        summary_df = pd.DataFrame(results)
        
        # Group by target (extract target from dataset name)
        summary_df['target'] = summary_df['dataset'].str.extract(r'([A-Za-z0-9]+)_mordred_PFAS_test_split')
        
        print("=" * 80)
        print("SUMMARY BY TARGET")
        print("=" * 80)
        
        # Group by target and calculate statistics
        target_summary = []
        for target in summary_df['target'].unique():
            target_data = summary_df[summary_df['target'] == target]
            
            target_stats = {
                'target': target,
                'n_splits': len(target_data),
                'avg_samples': target_data['n_samples'].mean(),
                'avg_f1_positive': target_data['f1_positive_class'].mean(),
                'std_f1_positive': target_data['f1_positive_class'].std(),
                'avg_precision_positive': target_data['precision_positive'].mean(),
                'avg_recall_positive': target_data['recall_positive'].mean(),
                'avg_f1_macro': target_data['f1_macro'].mean(),
                'std_f1_macro': target_data['f1_macro'].std(),
                'avg_f1_micro': target_data['f1_micro'].mean(),
                'avg_f1_weighted': target_data['f1_weighted'].mean(),
                'min_f1_positive': target_data['f1_positive_class'].min(),
                'max_f1_positive': target_data['f1_positive_class'].max(),
                'min_f1_macro': target_data['f1_macro'].min(),
                'max_f1_macro': target_data['f1_macro'].max()
            }
            target_summary.append(target_stats)
            
            print(f"\n{target}:")
            print(f"  Number of splits: {target_stats['n_splits']}")
            print(f"  Average samples per split: {target_stats['avg_samples']:.1f}")
            print(f"  Average F1 (positive class): {target_stats['avg_f1_positive']:.4f} ± {target_stats['std_f1_positive']:.4f}")
            print(f"  Average Precision (positive): {target_stats['avg_precision_positive']:.4f}")
            print(f"  Average Recall (positive): {target_stats['avg_recall_positive']:.4f}")
            print(f"  F1 range (positive): [{target_stats['min_f1_positive']:.4f}, {target_stats['max_f1_positive']:.4f}]")
            print(f"  Average F1 (macro): {target_stats['avg_f1_macro']:.4f} ± {target_stats['std_f1_macro']:.4f}")
            print(f"  Average F1 (micro): {target_stats['avg_f1_micro']:.4f}")
            print(f"  Average F1 (weighted): {target_stats['avg_f1_weighted']:.4f}")
            print(f"  F1 range (macro): [{target_stats['min_f1_macro']:.4f}, {target_stats['max_f1_macro']:.4f}]")
        
        # Overall summary
        print("\n" + "=" * 80)
        print("OVERALL SUMMARY")
        print("=" * 80)
        print(f"Total datasets analyzed: {len(results)}")
        print(f"Average F1 (positive class) across all datasets: {summary_df['f1_positive_class'].mean():.4f} ± {summary_df['f1_positive_class'].std():.4f}")
        print(f"Average Precision (positive) across all datasets: {summary_df['precision_positive'].mean():.4f}")
        print(f"Average Recall (positive) across all datasets: {summary_df['recall_positive'].mean():.4f}")
        print(f"Average F1 (macro) across all datasets: {summary_df['f1_macro'].mean():.4f} ± {summary_df['f1_macro'].std():.4f}")
        print(f"Average F1 (micro) across all datasets: {summary_df['f1_micro'].mean():.4f}")
        print(f"Average F1 (weighted) across all datasets: {summary_df['f1_weighted'].mean():.4f}")
        
        # Save detailed results
        output_file = "/home/dataset-assist-0/rouyi/rouyi/Projects/PFAS_hepa/random_baseline_f1_results.csv"
        summary_df.to_csv(output_file, index=False)
        print(f"\nDetailed results saved to: {output_file}")
        
        # Save target summary
        target_summary_df = pd.DataFrame(target_summary)
        target_output_file = "/home/dataset-assist-0/rouyi/rouyi/Projects/PFAS_hepa/random_baseline_f1_target_summary.csv"
        target_summary_df.to_csv(target_output_file, index=False)
        print(f"Target summary saved to: {target_output_file}")
        
        print("\n" + "=" * 80)
        print("INTERPRETATION")
        print("=" * 80)
        print("These F1 scores represent the expected performance of a random classifier")
        print("that predicts classes according to the same distribution as the test data.")
        print("The F1 (positive class) specifically measures performance for 'Active' samples.")
        print("Formula: F1 = 2 × Precision × Recall / (Precision + Recall)")
        print("Where Precision and Recall are calculated for the positive class (Active).")
        print("For imbalanced datasets, this baseline is more realistic than 0.5.")
        print("Your model should significantly outperform these baseline scores.")
        print("=" * 80)

if __name__ == "__main__":
    main()
