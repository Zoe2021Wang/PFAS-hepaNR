import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc
from sklearn.utils import resample
import os
import time
import pandas as pd
import torch
from torch.utils.data import DataLoader
import sys
import os
from scipy import stats
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from MNN_utils import MyDataset, collate_fn


class ModelVisualizer:
    """Model visualization utility class for generating ROC curves, confidence intervals and early enrichment analysis"""
    
    def __init__(self):
        # Set matplotlib style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def generate_roc_curves_with_ci(self, model, test_loader, level, fold, 
                                   mode='multi', save_dir="./roc_plots", device=None):
        """Generate ROC curves with confidence intervals and early enrichment analysis"""
        os.makedirs(save_dir, exist_ok=True)
        
        # If device not provided, try to get from model parameters
        if device is None:
            if hasattr(model, 'device'):
                device = model.device
            else:
                # Try to get device from model parameters
                for param in model.parameters():
                    device = param.device
                    break
                else:
                    # If all fail, use CPU
                    device = torch.device('cpu')
        
        model.eval()
        all_predictions = []
        all_labels = []
        all_masks = []  # For storing mask information
        
        try:
            with torch.no_grad():
                for batch_data in test_loader:
                    # Check batch_data structure
                    if not isinstance(batch_data, (list, tuple)) or len(batch_data) < 3:
                        print(f"Warning: batch_data structure abnormal: {type(batch_data)}, length: {len(batch_data) if hasattr(batch_data, '__len__') else 'N/A'}")
                        continue
                    
                    Xs, Ys, masks = batch_data
                    Xs, Ys, masks = Xs.to(device), Ys.to(device), masks.to(device)
                    
                    outputs = model(Xs)
                    predictions = torch.sigmoid(outputs)
                    
                    # Collect predictions and labels
                    print(f"Batch - Predictions shape: {predictions.shape}, Labels shape: {Ys.shape}, Masks shape: {masks.shape}")
                    
                    for i in range(len(predictions)):
                        if masks[i].sum() > 0:  # Only process samples with labels
                            if mode == 'multi':
                                # Multi-task mode: maintain task dimensions while recording mask information
                                all_predictions.append(predictions[i].cpu().numpy())
                                all_labels.append(Ys[i].cpu().numpy())
                                all_masks.append(masks[i].cpu().numpy())
                            else:
                                # Single-task mode: apply mask filtering
                                valid_mask = masks[i] != 0
                                all_predictions.append(predictions[i][valid_mask].cpu().numpy())
                                all_labels.append(Ys[i][valid_mask].cpu().numpy())
            
            # Check if there is data
            if not all_predictions or not all_labels:
                print("Warning: No prediction or label data collected")
                return None
            
            # Convert to numpy arrays
            if mode == 'multi':
                # Multi-task mode: maintain task dimensions
                try:
                    # Check if all arrays have the same shape
                    if all_predictions and all_labels:
                        # Get first array shape as reference
                        ref_pred_shape = all_predictions[0].shape
                        ref_label_shape = all_labels[0].shape
                        
                        # Filter out arrays with mismatched shapes
                        filtered_predictions = []
                        filtered_labels = []
                        
                        for pred, label in zip(all_predictions, all_labels):
                            if pred.shape == ref_pred_shape and label.shape == ref_label_shape:
                                filtered_predictions.append(pred)
                                filtered_labels.append(label)
                        
                        if filtered_predictions and filtered_labels:
                            all_predictions = np.stack(filtered_predictions, axis=0)
                            all_labels = np.stack(filtered_labels, axis=0)
                            if all_masks:
                                all_masks = np.stack(all_masks, axis=0)
                        else:
                            print("Warning: No arrays with consistent shapes found")
                            return None
                    else:
                        print("Warning: No prediction or label data collected")
                        return None
                        
                except Exception as e:
                    print(f"Multi-task data conversion error: {e}")
                    # Fall back to concatenate method
                    try:
                        all_predictions = np.concatenate(all_predictions, axis=0)
                        all_labels = np.concatenate(all_labels, axis=0)
                        print("Fall back to concatenate method")
                    except Exception as e2:
                        print(f"Fallback method also failed: {e2}")
                        return None
            else:
                # Single-task mode: concatenate into 1D array
                all_predictions = np.concatenate(all_predictions, axis=0)
                all_labels = np.concatenate(all_labels, axis=0)
            
            print(f"Data shape: predictions={all_predictions.shape}, labels={all_labels.shape}")
            
        except Exception as e:
            print(f"Error during data collection: {e}")
            return None
        
        if mode == 'multi':
            # Multi-task mode: generate ROC curves for each task
            return self._generate_multi_task_roc_curves(all_predictions, all_labels, all_masks, level, fold, save_dir)
        else:
            # Single-task mode: generate single ROC curve
            # Ensure data is 1D
            if len(all_predictions.shape) > 1:
                all_predictions = all_predictions.flatten()
            if len(all_labels.shape) > 1:
                all_labels = all_labels.flatten()
            return self._generate_single_task_roc_curve(all_predictions, all_labels, level, fold, save_dir)
    
    def _generate_multi_task_roc_curves(self, all_predictions, all_labels, all_masks, level, fold, save_dir):
        """Generate multi-task ROC curves"""
        # Check data shape
        if len(all_predictions.shape) < 2:
            print(f"Warning: Prediction data shape abnormal: {all_predictions.shape}, Expected at least 2D")
            return None
        
        if len(all_labels.shape) < 2:
            print(f"Warning: Label data shape abnormal: {all_labels.shape}, Expected at least 2D")
            return None
        
        num_tasks = min(all_predictions.shape[1], all_labels.shape[1])
        if num_tasks < 1:
            print(f"Warning: Number of tasks abnormal: {num_tasks}")
            return None
        
        print(f"Processing {num_tasks} tasks")
        
        tasks = ['PXR', 'PPARa', 'PPARg', 'ERa', 'Nrf2']
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for task_idx in range(min(5, num_tasks)):
            try:
                task_preds = all_predictions[:, task_idx]
                task_labels = all_labels[:, task_idx]
                task_masks = all_masks[:, task_idx] if len(all_masks) > 0 else None
                
                # Use mask to filter valid samples
                if task_masks is not None:
                    valid_indices = task_masks != 0
                    if valid_indices.sum() == 0:
                        print(f"Warning: Task {tasks[task_idx]} No valid labels, skipping")
                        continue
                    task_preds = task_preds[valid_indices]
                    task_labels = task_labels[valid_indices]
                
                # Check if task data is valid
                if len(np.unique(task_labels)) < 2:
                    print(f"Warning: Task {tasks[task_idx]} labels are all the same value, skipping")
                    continue
                
                # Calculate ROC curve and confidence interval
                roc_result = self._calculate_roc_with_ci(task_preds, task_labels)
                # Unpack results
                fpr, tpr, roc_auc, tpr_upper, tpr_lower, auc_ci_lower, auc_ci_upper = roc_result
                
                # Calculate early enrichment metrics
                early_enrichment_5 = self._calculate_early_enrichment(task_preds, task_labels, 0.05)
                early_enrichment_10 = self._calculate_early_enrichment(task_preds, task_labels, 0.10)
                early_enrichment_20 = self._calculate_early_enrichment(task_preds, task_labels, 0.20)
                
                # Plot ROC curve
                current_ax = axes[task_idx]
                self._plot_roc_curve(current_ax, fpr, tpr, tpr_upper, tpr_lower, roc_auc, 
                                   early_enrichment_5, early_enrichment_10, early_enrichment_20,
                                   f'{tasks[task_idx]} - ROC Curve with 95% CI', 
                                   auc_ci_lower, auc_ci_upper)
                
            except Exception as e:
                print(f"Processing task {tasks[task_idx]} error: {e}")
                continue
        
        # Hide extra subplots
        if len(tasks) < 6:
            axes[-1].set_visible(False)
        
        plt.tight_layout()
        
        # Save plot
        plot_filename = f"roc_curves_level_{level}_fold_{fold}.png"
        plot_path = os.path.join(save_dir, plot_filename)
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Multi-task ROC curve plot saved to: {plot_path}")
        return plot_path
    
    def _generate_single_task_roc_curve(self, all_predictions, all_labels, level, fold, save_dir):
        """Generate single-task ROC curve"""
        # Check data shape - Single-task mode expects 1D data
        if len(all_predictions.shape) != 1:
            print(f"Warning: Single-task modePrediction data shape abnormal: {all_predictions.shape}, Expected 1D")
            return None
        
        if len(all_labels.shape) != 1:
            print(f"Warning: Single-task modeLabel data shape abnormal: {all_labels.shape}, Expected 1D")
            return None
        
        # Check if labels are valid
        if np.all(all_labels == 0) or np.all(all_labels == 1):
            print("Warning: All labels are the same value, cannot generate ROC curve")
            return None
        
        try:
            fig, ax = plt.subplots(1, 1, figsize=(10, 8))
            
            # Calculate ROC curve and confidence interval
            roc_result = self._calculate_roc_with_ci(all_predictions, all_labels)
            # Unpack results
            fpr, tpr, roc_auc, tpr_upper, tpr_lower, auc_ci_lower, auc_ci_upper = roc_result
            
            # Calculate early enrichment metrics
            early_enrichment_5 = self._calculate_early_enrichment(all_predictions, all_labels, 0.05)
            early_enrichment_10 = self._calculate_early_enrichment(all_predictions, all_labels, 0.10)
            early_enrichment_20 = self._calculate_early_enrichment(all_predictions, all_labels, 0.20)
            
            # Plot ROC curve
            self._plot_roc_curve(ax, fpr, tpr, tpr_upper, tpr_lower, roc_auc,
                               early_enrichment_5, early_enrichment_10, early_enrichment_20,
                               'Single Task - ROC Curve with 95% CI', 
                               auc_ci_lower, auc_ci_upper)
            
            plt.tight_layout()
            
            # Save plot
            plot_filename = f"roc_curves_level_{level}_fold_{fold}.png"
            plot_path = os.path.join(save_dir, plot_filename)
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"Single-task ROC curve plot saved to: {plot_path}")
            return plot_path
            
        except Exception as e:
            print(f"Generate single-task ROC curveerror: {e}")
            return None
    
    def _delong_test(self, predictions, labels, alpha=0.05):
        """
        Calculate AUC confidence interval using DeLong's test
        
        Parameters:
        -----------
        predictions : array-like
            Predicted probabilities or scores
        labels : array-like
            True binary labels (0 or 1)
        alpha : float
            Significance level for confidence interval (default: 0.05 for 95% CI)
            
        Returns:
        --------
        auc_value : float
            AUC value
        ci_lower : float
            Lower bound of confidence interval
        ci_upper : float
            Upper bound of confidence interval
        """
        # Convert to numpy arrays
        predictions = np.asarray(predictions)
        labels = np.asarray(labels)
        
        # Get positive and negative samples
        pos_indices = labels == 1
        neg_indices = labels == 0
        
        pos_scores = predictions[pos_indices]
        neg_scores = predictions[neg_indices]
        
        n_pos = len(pos_scores)
        n_neg = len(neg_scores)
        
        if n_pos == 0 or n_neg == 0:
            raise ValueError("Both positive and negative samples are required for AUC calculation")
        
        # Calculate AUC using Mann-Whitney U statistic
        # AUC = (number of concordant pairs + 0.5 * number of tied pairs) / total pairs
        auc_value = 0.0
        v10 = np.zeros(n_pos)  # V10: variance component for positive samples
        v01 = np.zeros(n_neg)  # V01: variance component for negative samples
        
        # Calculate V10 (variance component for positive samples)
        for i in range(n_pos):
            # Count how many negative samples have scores less than this positive sample
            v10[i] = np.sum(neg_scores < pos_scores[i]) + 0.5 * np.sum(neg_scores == pos_scores[i])
            v10[i] = v10[i] / n_neg
        
        # Calculate V01 (variance component for negative samples)  
        for j in range(n_neg):
            # Count how many positive samples have scores greater than this negative sample
            v01[j] = np.sum(pos_scores > neg_scores[j]) + 0.5 * np.sum(pos_scores == neg_scores[j])
            v01[j] = v01[j] / n_pos
        
        # Calculate AUC
        auc_value = np.mean(v10)
        
        # Calculate variance using DeLong's formula
        # Var(AUC) = (Var(V10)/n_pos + Var(V01)/n_neg)
        var_v10 = np.var(v10, ddof=1) if n_pos > 1 else 0
        var_v01 = np.var(v01, ddof=1) if n_neg > 1 else 0
        
        auc_variance = var_v10 / n_pos + var_v01 / n_neg
        auc_std = np.sqrt(auc_variance)
        
        # Calculate confidence interval using normal approximation
        z_score = stats.norm.ppf(1 - alpha/2)
        margin_error = z_score * auc_std
        
        ci_lower = max(0, auc_value - margin_error)
        ci_upper = min(1, auc_value + margin_error)
        
        return auc_value, ci_lower, ci_upper, auc_std

    def _check_data_quality(self, predictions, labels):
        """Check data quality, identify small sample and class imbalance issues"""
        n_total = len(labels)
        n_positives = np.sum(labels)
        n_negatives = n_total - n_positives
        pos_ratio = n_positives / n_total if n_total > 0 else 0
        
        # Check if it's a small sample
        is_small_sample = n_total < 50
        
        # Check class imbalance
        is_imbalanced = pos_ratio < 0.1 or pos_ratio > 0.9
        
        # Check rare classes
        min_class_size = min(n_positives, n_negatives)
        has_rare_class = min_class_size < 5
        
        # Check prediction value distribution
        pred_std = np.std(predictions)
        has_low_variance = pred_std < 0.01
        
        return {
            'n_total': n_total,
            'n_positives': n_positives,
            'n_negatives': n_negatives,
            'pos_ratio': pos_ratio,
            'is_small_sample': is_small_sample,
            'is_imbalanced': is_imbalanced,
            'has_rare_class': has_rare_class,
            'has_low_variance': has_low_variance,
            'min_class_size': min_class_size
        }

    def _robust_bootstrap_ci(self, predictions, labels, fpr, tpr, n_bootstrap, data_quality):
        """Robust Bootstrap confidence interval calculation, adapted for small samples and class imbalance"""
        try:
            print(f"Using robust Bootstrap method to calculate ROC curve confidence interval (n_bootstrap={n_bootstrap})")
            tpr_bootstrap = []
            successful_bootstraps = 0
            
            for i in range(n_bootstrap):
                try:
                    # Use stratified resampling to handle class imbalance
                    if data_quality['is_imbalanced'] and data_quality['min_class_size'] >= 3:
                        indices = self._stratified_resample(labels)
                    else:
                        indices = resample(range(len(labels)))
                    
                    # Check data quality after resampling
                    resampled_labels = labels[indices]
                    if len(np.unique(resampled_labels)) < 2:
                        continue  # Skip resampling with only single class
                    
                    fpr_bs, tpr_bs, _ = roc_curve(resampled_labels, predictions[indices])
                    
                    # Interpolate to same FPR points
                    if len(fpr_bs) > 1 and len(tpr_bs) > 1:
                        tpr_interp = np.interp(fpr, fpr_bs, tpr_bs)
                        tpr_bootstrap.append(tpr_interp)
                        successful_bootstraps += 1
                    
                except Exception as e:
                    if i < 10:  # Only print first 10 errors
                        print(f"Bootstrap sample {i} failed: {e}")
                    continue
                
                if (i + 1) % max(1, n_bootstrap // 10) == 0:
                    print(f"Bootstrap progress: {i+1}/{n_bootstrap}, successful: {successful_bootstraps}")
            
            if successful_bootstraps < 10:
                print(f"Warning: Only {successful_bootstraps} successful Bootstrap samples, using fallback method")
                return self._fallback_ci_method(predictions, labels, fpr, tpr)
            
            # Calculate confidence interval
            tpr_bootstrap = np.array(tpr_bootstrap)
            tpr_lower = np.percentile(tpr_bootstrap, 2.5, axis=0)
            tpr_upper = np.percentile(tpr_bootstrap, 97.5, axis=0)
            
            print(f"ROC curve confidence interval calculation completed using {successful_bootstraps} Bootstrap samples")
            return tpr_upper, tpr_lower
            
        except Exception as e:
            print(f"Robust Bootstrap calculation failed: {e}, using fallback method")
            return self._fallback_ci_method(predictions, labels, fpr, tpr)

    def _stratified_resample(self, labels):
        """Stratified resampling to maintain class proportions"""
        unique_labels, counts = np.unique(labels, return_counts=True)
        indices = []
        
        for label, count in zip(unique_labels, counts):
            label_indices = np.where(labels == label)[0]
            # Ensure each class has at least 1 sample
            n_samples = max(1, min(count, len(label_indices)))
            resampled_indices = resample(label_indices, n_samples=n_samples)
            if resampled_indices is not None:
                indices.extend(resampled_indices)
        
        return np.array(indices)

    def _fallback_ci_method(self, predictions, labels, fpr, tpr):
        """Fallback confidence interval calculation method"""
        try:
            # Method 1: Use normal approximation
            n = len(labels)
            n_positives = np.sum(labels)
            n_negatives = n - n_positives
            auc_value = auc(fpr, tpr)
            
            # Simplified standard error estimation
            if n_positives > 0 and n_negatives > 0:
                se_auc = np.sqrt((auc_value * (1 - auc_value) + (n_positives - 1) * (auc_value / (2 - auc_value) - auc_value**2) + 
                                 (n_negatives - 1) * (2 * auc_value**2 / (1 + auc_value) - auc_value**2)) / (n_positives * n_negatives))
            else:
                se_auc = 0.1  # Default standard error
            
            # Calculate confidence interval
            z_score = 1.96  # 95% confidence interval
            margin_error = z_score * se_auc
            
            # Convert AUC confidence interval to TPR confidence interval
            auc_lower = max(0, auc_value - margin_error)
            auc_upper = min(1, auc_value + margin_error)
            
            # Simple linear transformation to TPR space
            tpr_center = tpr
            tpr_range = (auc_upper - auc_lower) / 2
            tpr_lower = np.maximum(0, tpr_center - tpr_range)
            tpr_upper = np.minimum(1, tpr_center + tpr_range)
            
            print(f"Using fallback method to calculate confidence interval: AUC={auc_value:.3f}, CI=[{auc_lower:.3f}, {auc_upper:.3f}]")
            return tpr_upper, tpr_lower
            
        except Exception as e:
            print(f"Fallback method also failed: {e}, returning original curve")
            return tpr, tpr

    def _calculate_roc_with_ci(self, predictions, labels, n_bootstrap=1000):
        """Calculate ROC curve and confidence interval - Use Bootstrap method for ROC curve CI, DeLong's test for AUC CI
        Enhanced version: adapted for small samples and class imbalance"""
        # Calculate basic ROC curve
        fpr, tpr, _ = roc_curve(labels, predictions)
        roc_auc = auc(fpr, tpr)
        
        # Check class distribution
        n_positives = np.sum(labels)
        n_negatives = len(labels) - n_positives
        pos_ratio = n_positives / len(labels)
        
        print(f"Data distribution: Total samples={len(labels)}, Positives={n_positives} ({pos_ratio:.1%}), Negatives={n_negatives} ({(1-pos_ratio):.1%})")
        
        # Data quality check
        data_quality = self._check_data_quality(predictions, labels)
        print(f"Data quality assessment: {data_quality}")
        
        # Adjust Bootstrap parameters based on data quality
        if data_quality['is_small_sample'] or data_quality['is_imbalanced']:
            n_bootstrap = min(n_bootstrap, max(100, len(labels) * 2))  # Reduce Bootstrap iterations
            print(f"Detected small sample or class imbalance, adjusting Bootstrap iterations to: {n_bootstrap}")
        
        # Use DeLong's test to calculate AUC confidence interval
        try:
            auc_value, auc_ci_lower, auc_ci_upper, auc_std = self._delong_test(predictions, labels, alpha=0.05)
            print(f"DeLong's test - AUC: {auc_value:.3f}, 95% CI: [{auc_ci_lower:.3f}, {auc_ci_upper:.3f}], Std: {auc_std:.3f}")
        except Exception as e:
            print(f"DeLong's test calculation failed: {e}")
            auc_ci_lower, auc_ci_upper = None, None
        
        # Use enhanced Bootstrap method to calculate ROC curve confidence interval
        tpr_upper, tpr_lower = self._robust_bootstrap_ci(predictions, labels, fpr, tpr, n_bootstrap, data_quality)
        
        return fpr, tpr, roc_auc, tpr_upper, tpr_lower, auc_ci_lower, auc_ci_upper
    
    def _plot_roc_curve(self, ax, fpr, tpr, tpr_upper, tpr_lower, roc_auc,
                        early_enrichment_5, early_enrichment_10, early_enrichment_20, title, 
                        auc_ci_lower=None, auc_ci_upper=None):
        """Plot single ROC curve"""
        # Plot ROC curve
        if auc_ci_lower is not None and auc_ci_upper is not None:
            # Display AUC and its confidence interval (DeLong's test)
            auc_label = f'ROC (AUC = {roc_auc:.3f}, 95% CI: [{auc_ci_lower:.3f}, {auc_ci_upper:.3f}])'
        else:
            auc_label = f'ROC (AUC = {roc_auc:.3f})'
        
        # Plot ROC curve
        ax.plot(fpr, tpr, 'b-', linewidth=2, label=auc_label)
        
        # Plot ROC curve confidence interval (Bootstrap method)
        if tpr_upper is not None and tpr_lower is not None and not np.array_equal(tpr_upper, tpr):
            ax.fill_between(fpr, tpr_lower, tpr_upper, alpha=0.3, color='blue', label='ROC Curve 95% CI (Bootstrap)')
        
        # Add early enrichment information and AUC confidence interval information
        info_text = f'EF5%: {early_enrichment_5:.2f}\nEF10%: {early_enrichment_10:.2f}\nEF20%: {early_enrichment_20:.2f}'
        if auc_ci_lower is not None and auc_ci_upper is not None:
            info_text += f'\nAUC 95% CI: [{auc_ci_lower:.3f}, {auc_ci_upper:.3f}] (DeLong)'
        
        ax.text(0.05, 0.95, info_text, 
               transform=ax.transAxes, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
               fontsize=10)
        
        # Draw diagonal line
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1)
        
        # Set axes and labels
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title(title, fontsize=14)
        ax.legend(loc="lower right", fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Set font to Times New Roman [[memory:7368055]]
        for item in ([ax.title, ax.xaxis.label, ax.yaxis.label] + ax.get_xticklabels() + ax.get_yticklabels()):
            item.set_fontfamily('Times New Roman')
            if hasattr(item, 'set_fontsize'):
                item.set_fontsize(14)
    
    def _calculate_early_enrichment(self, predictions, labels, fraction):
        """Calculate Early Enrichment Factor (EF)"""
        # Sort by prediction probability
        sorted_indices = np.argsort(predictions)[::-1]
        sorted_labels = labels[sorted_indices]
        
        # Calculate number of samples in top fraction
        n_top = int(len(sorted_labels) * fraction)
        n_actives_top = np.sum(sorted_labels[:n_top])
        
        # Calculate overall active proportion
        n_actives_total = np.sum(labels)
        total_fraction = n_actives_total / len(labels)
        
        # Calculate early enrichment factor
        if total_fraction > 0:
            ef = (n_actives_top / n_top) / total_fraction
        else:
            ef = 0.0
        
        return ef
