import torch
import numpy as np
import pandas as pd
import json
import os
import gc
import time
import sys
import argparse
import functools

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) 

# Dynamically import different tools based on mode
def get_utils(mode):
    """Return corresponding tools based on mode"""
    if mode == 'multi':
        from MNN_utils import MyDataset, EarlyStopping, MyDNN, collate_fn, set_random_seed, Meter
        return MyDataset, EarlyStopping, MyDNN, collate_fn, set_random_seed, Meter
    else:
        from DNN_utils import SingleTaskDataset, EarlyStopping, SingleTaskDNN, single_task_collate_fn, set_random_seed, SingleTaskMeter
        return SingleTaskDataset, EarlyStopping, SingleTaskDNN, single_task_collate_fn, set_random_seed, SingleTaskMeter

import os
try:
    from hyperopt import fmin, tpe, hp, STATUS_OK, Trials
    HYPEROPT_AVAILABLE = True
except ImportError:
    print("Warning: hyperopt not available. Hyperparameter optimization will be disabled.")
    HYPEROPT_AVAILABLE = False
from torch.utils.data import DataLoader
from torch.nn import BCEWithLogitsLoss, MSELoss
from torch.nn import init
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
import warnings
from visualization import ModelVisualizer

warnings.filterwarnings('ignore')

class TransferLearner:
    """Transfer learner supporting multi-task and single-task models"""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device(f"cuda:{config.get('gpu', '0')}" if torch.cuda.is_available() and config.get('gpu', '0') != '-1' else "cpu")
        self.mode = config.get('mode', 'multi')
        # Get corresponding tools based on mode
        self.Dataset, self.EarlyStopping, self.MyDNN, self.collate_fn, self.set_random_seed, self.Meter = get_utils(self.mode)
        self.setup_environment()
        # Initialize visualization module
        self.visualizer = ModelVisualizer()
        
    def setup_environment(self):
        self.set_random_seed(seed=self.config.get('seed', 43))
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
    def get_pos_weight(self, Ys):
        """Calculate positive sample weights for handling class imbalance"""
        Ys = torch.tensor(np.nan_to_num(Ys), dtype=torch.float32)
        num_pos = torch.sum(Ys, dim=0)
        num_indices = torch.tensor(len(Ys))
        return (num_indices - num_pos) / num_pos
    
    def run_train_epoch(self, model, data_loader, loss_func, threshold, optimizer, args):
        """Run one training epoch"""
        model.train()
        train_metric = self.Meter(threshold)
        
        for batch_data in data_loader:
            Xs, Ys, masks = batch_data
            Xs, Ys, masks = Xs.to(args['device']), Ys.to(args['device']), masks.to(args['device'])
            
            outputs = model(Xs)
            loss = (loss_func(outputs, Ys) * (masks != 0).float()).mean()
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Clear GPU memory
            outputs.cpu()
            Ys.cpu()
            masks.cpu()
            loss.cpu()
            
            train_metric.update(outputs, Ys, masks)
            
        if args['reg']:
            rmse_metric = train_metric.compute_metric(args['metric'])
            mae_metric = train_metric.compute_metric('mae')
            r2_metric = train_metric.compute_metric('r2')
            rmse_score = np.mean(rmse_metric) if rmse_metric is not None else 0.0
            mae_score = np.mean(mae_metric) if mae_metric is not None else 0.0
            r2_score = np.mean(r2_metric) if r2_metric is not None else 0.0
            return {'rmse': rmse_score, 'mae': mae_score, 'r2': r2_score}
        else:
            roc_metric = train_metric.compute_metric(args['metric'])
            prc_metric = train_metric.compute_metric('prc_auc')
            roc_score = np.mean(roc_metric) if roc_metric is not None else 0.0
            prc_score = np.mean(prc_metric) if prc_metric is not None else 0.0
            return {'roc_auc': roc_score, 'prc_auc': prc_score}
    
    def run_eval_epoch(self, model, data_loader, threshold, args):
        """Run one evaluation epoch"""
        model.eval()
        eval_metric = self.Meter(threshold)
        
        with torch.no_grad():
            for batch_data in data_loader:
                Xs, Ys, masks = batch_data
                Xs, Ys, masks = Xs.to(args['device']), Ys.to(args['device']), masks.to(args['device'])
                
                outputs = model(Xs)
                
                # Clear GPU memory
                outputs.cpu()
                Ys.cpu()
                masks.cpu()
                
                eval_metric.update(outputs, Ys, masks)
                
        if args['reg']:
            rmse_metric = eval_metric.compute_metric(args['metric'])
            mae_metric = eval_metric.compute_metric('mae')
            r2_metric = eval_metric.compute_metric('r2')
            rmse_score = np.mean(rmse_metric) if rmse_metric is not None else 0.0
            mae_score = np.mean(mae_metric) if mae_metric is not None else 0.0
            r2_score = np.mean(r2_metric) if r2_metric is not None else 0.0
            return {'rmse': rmse_score, 'mae': mae_score, 'r2': r2_score}
        else:
            roc_metric = eval_metric.compute_metric(args['metric'])
            prc_metric = eval_metric.compute_metric('prc_auc')
            roc_scores = eval_metric.compute_metric(args['metric'])
            other_scores = eval_metric.compute_metric('other')
            roc_score = np.mean(roc_metric) if roc_metric is not None else 0.0
            prc_score = np.mean(prc_metric) if prc_metric is not None else 0.0
            return {
                'roc_auc': roc_score, 
                'prc_auc': prc_score, 
                'others': other_scores, 
                'roc_aucs': roc_scores
            }
    
    def setup_transfer_layers(self, model, level):
        """Set layer freezing strategy for transfer learning"""
        layers = [model.output, model.hidden2, model.hidden1]
        
        # Freeze all parameters
        for param in model.parameters():
            param.requires_grad = False
        
        # Unfreeze specific layers based on level
        last_x_layers = int(np.floor(level / 2)) + 1
        for layer in layers[:last_x_layers]:
            for param in layer.parameters():
                param.requires_grad = True
        
        # If odd level, reinitialize unfrozen layers
        if level % 2 == 1:
            for layer in layers[:last_x_layers]:
                init.xavier_uniform_(layer.weight)
                init.zeros_(layer.bias)
        
        return layers
    
    def hyperparameter_optimization_transfer(self, train_data, base_model_path, 
                                        input_size, output_size, level, fold):
        """Hyperparameter optimization"""
        print(f"Starting transfer learning hyperparameter optimization (Level {level}, Fold {fold})...")
        
        # Define hyperparameter space
        batch_size_choices = [16, 32, 64, 128]
        learning_rate_choices = [0.005, 0.001, 0.0005]
        dropout_choices = [0, 0.1, 0.2, 0.3, 0.4, 0.5]
        
        hyper_space = {
            'learning_rate': hp.choice('learning_rate', learning_rate_choices),
            'batch_size': hp.choice('batch_size', batch_size_choices),
            'l2': hp.uniform('l2', 0, 0.01),
            'dropout': hp.choice('dropout', dropout_choices)
        }
        
        def objective(hyper_params):
            kfold = KFold(n_splits=5, shuffle=True, random_state=42)
            losses = []
            aucs = []
            
            for train_idx, val_idx in kfold.split(train_data[0]):
                x_train_fold = train_data[0].iloc[train_idx]
                y_train_fold = train_data[1].iloc[train_idx]
                x_val_fold = train_data[0].iloc[val_idx]
                y_val_fold = train_data[1].iloc[val_idx]
                
                # Create data loaders
                train_dataset = self.Dataset(x_train_fold, y_train_fold)
                val_dataset = self.Dataset(x_val_fold, y_val_fold)
                train_loader = DataLoader(train_dataset, batch_size=hyper_params['batch_size'], 
                                        shuffle=False, collate_fn=self.collate_fn)
                val_loader = DataLoader(val_dataset, batch_size=hyper_params['batch_size'], 
                                      shuffle=False, collate_fn=self.collate_fn)
                
                # Load pre-trained model
                model = self.MyDNN(inputs=input_size, hideen_units=self.config['hidden_units'],
                             outputs=output_size, dp_ratio=hyper_params['dropout'], reg=False)
                model.load_state_dict(torch.load(base_model_path, weights_only=False)['model_state_dict'])
                
                # Set transfer layers
                self.setup_transfer_layers(model, level)
                
                # Set optimizer (only optimize unfrozen parameters)
                optimizer = torch.optim.Adam(
                    filter(lambda param: param.requires_grad, model.parameters()),
                    lr=hyper_params['learning_rate'],
                    weight_decay=hyper_params['l2']
                )
                
                # Set loss function
                pos_weights = self.get_pos_weight(y_train_fold.values)
                loss_func = BCEWithLogitsLoss(reduction='none', pos_weight=pos_weights.to(self.device))
                
                # Training parameters
                args = {
                    'device': self.device,
                    'metric': 'roc_auc',
                    'reg': False
                }
                
                model.to(self.device)
                
                # Create early stopper
                target_info = self.config.get('target', 'multi') if self.mode == 'single' else 'multi'
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                stopper = self.EarlyStopping(mode='higher', patience=self.config['patience'], 
                                           filename=f"./models/transfer_opt_early_stop_{target_info}_level_{level}_fold_{fold}_{timestamp}.pth")
                
                # Train for several epochs
                for epoch in range(self.config['transfer_epochs']):
                    self.run_train_epoch(model, train_loader, loss_func, 0.5, optimizer, args)
                    
                    # Validation
                    val_scores = self.run_eval_epoch(model, val_loader, 0.5, args)
                    
                    # Use validation AUC for early stopping
                    val_metric = val_scores['roc_auc']
                    early_stop = stopper.step(val_metric, model)
                    
                    if early_stop:
                        break
                
                # Load best model
                stopper.load_checkpoint(model)
                
                # Final evaluation
                val_scores = self.run_eval_epoch(model, val_loader, 0.5, args)
                
                # Calculate loss and AUC
                loss_val = 1 - val_scores['roc_auc']  # Convert to minimization problem
                auc_val = val_scores.get('roc_aucs', [0])
                
                losses.append(loss_val)
                aucs.append(auc_val)
                
                # Clear memory
                model.cpu()
                gc.collect()
            
            feedback = np.mean(losses)
            avg_aucs = np.mean(aucs, axis=0)
            
            print(f"Level {level} - Fold {fold} - Valid Loss: {feedback:.4f}, Valid AUC: {avg_aucs}")
            return {'loss': feedback, 'status': STATUS_OK}
        
        trials = Trials()
        best_params = fmin(objective, hyper_space, algo=tpe.suggest, 
                        max_evals=self.config['transfer_opt_iters'], trials=trials)
        
        # Check if best_params is None
        if best_params is None:
            print(f"Warning: hyperparameter optimization failed for Level {level} Fold {fold}, using default parameters")
            best_params = {
                'learning_rate': 0,  # Corresponds to0.001
                'batch_size': 1,     # Corresponds to32
                'l2': 0.005,
                'dropout': 2         # Corresponds to0.2
            }
        
        # Convert indices to actual values
        best_params['batch_size'] = batch_size_choices[best_params['batch_size']]
        best_params['learning_rate'] = learning_rate_choices[best_params['learning_rate']]
        best_params['dropout'] = dropout_choices[best_params['dropout']]
        
        print(f"Level {level} - Fold {fold} best hyperparameters: {best_params}")
        return best_params
    
    def train_transfer_model(self, train_data, test_data, base_model_path, 
                           best_params, input_size, output_size, level, fold=0):
        """Train transfer learning model"""
        print(f"Starting to train transfer learning model (Level {level})...")
        
        # Set independent random seeds for each level and fold
        seed = 42 + level * 100 + fold * 10
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        import random
        random.seed(seed)
        
        # Set deterministic mode
        if torch.cuda.is_available():
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        
        # Create data loaders
        train_dataset = self.Dataset(train_data[0], train_data[1])
        test_dataset = self.Dataset(test_data[0], test_data[1])
        
        # Split training and validation sets - use fixed random seed
        from sklearn.model_selection import train_test_split
        train_size = int(0.8 * len(train_dataset))
        val_size = len(train_dataset) - train_size
        train_subset, val_subset = torch.utils.data.random_split(
            train_dataset, 
            [train_size, val_size],
            generator=torch.Generator().manual_seed(seed)
        )
        
        train_loader = DataLoader(train_subset, batch_size=best_params['batch_size'], 
                                shuffle=False, collate_fn=self.collate_fn)
        val_loader = DataLoader(val_subset, batch_size=best_params['batch_size'], 
                              shuffle=False, collate_fn=self.collate_fn)
        test_loader = DataLoader(test_dataset, batch_size=best_params['batch_size'], 
                               shuffle=False, collate_fn=self.collate_fn)
        
        # Load pre-trained model
        model = self.MyDNN(inputs=input_size, hideen_units=self.config['hidden_units'],
                     outputs=output_size, dp_ratio=best_params['dropout'], reg=False)
        model.load_state_dict(torch.load(base_model_path, weights_only=False)['model_state_dict'])
        
        # Set transfer layers
        self.setup_transfer_layers(model, level)
        
        # Set optimizer
        optimizer = torch.optim.Adam(
            filter(lambda param: param.requires_grad, model.parameters()),
            lr=best_params['learning_rate'],
            weight_decay=best_params['l2']
        )
        
        # Set loss function
        pos_weights = self.get_pos_weight(train_data[1].values)
        loss_func = BCEWithLogitsLoss(reduction='none', pos_weight=pos_weights.to(self.device))
        
        # Training parameters
        args = {
            'device': self.device,
            'metric': 'roc_auc',
            'reg': False
        }
        
        model.to(self.device)
        
        # Create early stopper
        target_info = self.config.get('target', 'multi') if self.mode == 'single' else 'multi'
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        stopper = self.EarlyStopping(mode='higher', patience=self.config['patience'], 
                                   filename=f"./models/transfer_early_stop_{target_info}_level_{level}_fold_{fold}_{timestamp}.pth")
        
        # Training
        for epoch in range(self.config['transfer_epochs']):
            train_scores = self.run_train_epoch(model, train_loader, loss_func, 0.5, optimizer, args)
            
            # Validation
            val_scores = self.run_eval_epoch(model, val_loader, 0.5, args)
            
            # Use validation AUC for early stopping
            val_metric = val_scores['roc_auc']
            early_stop = stopper.step(val_metric, model)
            print(f"Level {level} - Epoch {epoch+1}/{self.config['transfer_epochs']}, "
                  f"Train Scores: {train_scores}, Val AUC: {val_metric:.4f}")
            
            if early_stop:
                print(f"Level {level} - Fold {fold} Early stopping triggered")
                break
        
        # Load best model
        stopper.load_checkpoint(model)
        
        # Evaluation
        train_scores = self.run_eval_epoch(model, train_loader, 0.5, args)
        test_scores = self.run_eval_epoch(model, test_loader, 0.5, args)
        
        print(f"Level {level} - Train Scores: {train_scores}")
        print(f"Level {level} - Test Scores: {test_scores}")
        
        # Generate ROC curve plot
        try:
            # Determine save directory based on mode
            if self.mode == 'multi':
                plot_save_dir = "./roc_plots/multi"
            else:
                target_name = self.config.get('target', 'unknown')
                plot_save_dir = f"./roc_plots/{target_name}"
            
            # Ensure directory exists
            os.makedirs(plot_save_dir, exist_ok=True)
            
            roc_plot_path = self.visualizer.generate_roc_curves_with_ci(
                model, test_loader, level, fold, mode=self.config.get('mode'), save_dir=plot_save_dir, device=self.device
            )
            print(f"ROC curve plot generated: {roc_plot_path}")
        except Exception as e:
            print(f"Generate ROC curve plot时出错: {e}")
        
        return model, train_scores, test_scores
    
    def save_transfer_model(self, model, level, fold, best_params, save_dir="./models"):
        """Save transfer learning model"""
        os.makedirs(save_dir, exist_ok=True)
        
        # Add target info and timestamp
        target_info = self.config.get('target', 'multi') if self.mode == 'single' else 'multi'
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        
        model_filename = f"transfer_model_{target_info}_level_{level}_fold_{fold}_" \
                        f"batch_{best_params['batch_size']}_" \
                        f"lr_{best_params['learning_rate']:.4f}_" \
                        f"l2_{best_params['l2']:.2f}_{timestamp}.pth"
        model_path = os.path.join(save_dir, model_filename)
        
        torch.save({
            'model_state_dict': model.state_dict(),
            'level': level,
            'fold': fold,
            'hyper_params': best_params,
            'model_config': {
                'input_size': model.hidden1.in_features,
                'hidden_units': self.config['hidden_units'],
                'output_size': model.output.out_features,
                'is_regression': False
            }
        }, model_path)
        
        print(f"Transfer learning model saved to: {model_path}")
        return model_path
    


    
    def run_transfer_learning(self, train_paths, test_paths, base_model_path, 
                            output_size, levels=None, input_size=None, hyperparams_dir=None, models_dir=None, plots_dir=None):
        """Run complete transfer learning pipeline"""
        print("Starting transfer learning...")
        
        # Set default hyperparameters directory
        if hyperparams_dir is None:
            hyperparams_dir = './hyperparams/TransferLearning'
        
        # Set default model save directory
        if models_dir is None:
            models_dir = './models'
        
        # Set default ROC plot save directory
        if plots_dir is None:
            plots_dir = './best_model_roc_plots'
        
        # If input_size is not provided, automatically calculate from the first training data
        if input_size is None:
            print("Auto-calculating input_size...")
            sample_data = pd.read_csv(train_paths[0], header=0, index_col=False)
            if self.mode == 'multi':
                sample_X = sample_data.iloc[:, 6:]  # Skip first 6 columns (ID and label columns)
            else:
                sample_X = sample_data.iloc[:, 14:-1]  # Skip first 15 columns and last column
            input_size = sample_X.shape[1]
            print(f"Auto-calculated input_size: {input_size}")
        
        all_results = []
        
        # Parse levels parameter
        if levels is None or levels == '':
            levels_to_run = [0] # Default to only run level 0
        else:
            levels_to_run = []
            for item in levels.split(','):
                if '-' in item:
                    start, end = map(int, item.split('-'))
                    levels_to_run.extend(range(start, end + 1))
                else:
                    levels_to_run.append(int(item))
        
        print(f"Will execute the following transfer learning levels: {levels_to_run}")
        
        for level in levels_to_run:
            print(f"\n=== Transfer Learning Level {level} ===")
            
            level_results = []
            opt_results = []
            
            # Check if saved hyperparameters already exist
            os.makedirs(hyperparams_dir, exist_ok=True)
            
            # Determine filename based on mode
            if self.mode == 'multi':
                target_info = 'multi'
            else:
                target_info = self.config.get('target', 'unknown')
            
            # Check if saved hyperparameter file already exists (containing all folds)
            hyperparams_file = os.path.join(hyperparams_dir, f'{target_info}_level_{level}_all_folds_hyperparams.json')
            
            if os.path.exists(hyperparams_file):
                # If exists, directly load optimal hyperparameters for all folds
                print(f'******Loading saved hyperparameters for Level {level} all folds******')
                with open(hyperparams_file, 'r') as f:
                    all_hyperparams = json.load(f)
                print(f'Loaded best hyperparameters for Level {level} all folds: {all_hyperparams}')
                opt_results = all_hyperparams
            else:
                # If not exists, run hyperparameter optimization
                print(f'******No saved hyperparameters found for Level {level}, starting optimization******')
                all_hyperparams = []
                
                # Hyperparameter optimization
                for fold in range(len(train_paths)):
                    print(f"Level {level} - Fold {fold + 1}")
                    
                    # Load data
                    data_train = pd.read_csv(train_paths[fold], header=0, index_col=False)
                    if self.mode == 'multi':
                        X = data_train.iloc[:, 6:]
                        y_train = data_train.iloc[:, 1:6]
                    else:
                        X = data_train.iloc[:, 14:-1]
                        y_train = data_train.iloc[:, -1]
                    
                    # Hyperparameter optimization
                    best_params = self.hyperparameter_optimization_transfer(
                        (X, y_train), base_model_path, input_size, output_size, level, fold
                    )
                    all_hyperparams.append(best_params)
                
                # Save hyperparameters
                self.save_hyperparameters(all_hyperparams, level, hyperparams_dir)
                
                opt_results = all_hyperparams
            
            # Use optimal hyperparameters for Training and Evaluation
            for fold in range(len(train_paths)):
                print(f"Level {level} - Training final model Fold {fold + 1}")
                
                # Load training and test data
                data_train = pd.read_csv(train_paths[fold], header=0, index_col=False)
                data_test = pd.read_csv(test_paths[fold], header=0, index_col=False)
                
                # If shuffle_seed is set, shuffle training data order
                if self.config.get('shuffle_seed') is not None:
                    print(f"Using random seed {self.config['shuffle_seed']} to shuffle training data order")
                    data_train = data_train.sample(frac=1, random_state=self.config['shuffle_seed']).reset_index(drop=True)
                
                if self.mode == 'multi':
                    X_train = data_train.iloc[:, 6:]
                    y_train = data_train.iloc[:, 1:6]
                    X_test = data_test.iloc[:, 6:]
                    y_test = data_test.iloc[:, 1:6]
                else:
                    X_train = data_train.iloc[:, 14:-1]
                    y_train = data_train.iloc[:, -1]
                    X_test = data_test.iloc[:, 14:-1]
                    y_test = data_test.iloc[:, -1]
                
                # Train model
                model, train_scores, test_scores = self.train_transfer_model(
                    (X_train, y_train), (X_test, y_test), base_model_path,
                    opt_results[fold], input_size, output_size, level, fold
                )
                
                # Save model
                model_path = self.save_transfer_model(model, level, fold, opt_results[fold], models_dir)
                
                # Record results
                fold_result = {
                    'level': level,
                    'fold': fold,
                    'train_scores': train_scores,
                    'test_scores': test_scores,
                    'model_path': model_path,
                    'hyper_params': opt_results[fold]
                }
                
                # Print current fold result summary
                print(f"Level {level} - Fold {fold} Results:")
                print(f"  Test ROC-AUC: {test_scores.get('roc_auc', 0):.4f}")
                print(f"  Test PRC-AUC: {test_scores.get('prc_auc', 0):.4f}")
                
                # Extract overall detailed metrics
                others = test_scores.get('others', [])
                if isinstance(others, list) and len(others) > 0:
                    task_metrics = others[0]  # Use first task metrics as overall metrics
                    if isinstance(task_metrics, list) and len(task_metrics) > 9:
                        print(f"  Test F1: {task_metrics[6]:.4f}")
                        print(f"  Test MCC: {task_metrics[9]:.4f}")
                        print(f"  Test Precision: {task_metrics[4]:.4f}")
                        print(f"  Test Sensitivity: {task_metrics[5]:.4f}")
                        print(f"  Test Balanced Accuracy: {task_metrics[7]:.4f}")
                
                # Print metrics for each task (multi-task mode)
                if self.mode == 'multi':
                    roc_aucs = test_scores.get('roc_aucs', [])
                    tasks = ['PXR', 'PPARa', 'PPARg', 'ERa', 'Nrf2']
                    
                    if isinstance(roc_aucs, list) and len(roc_aucs) > 0:
                        print("  ROC-AUC for each task:")
                        for i, task in enumerate(tasks):
                            if i < len(roc_aucs):
                                print(f"    {task}: {roc_aucs[i]:.4f}")
                    
                    if isinstance(others, list) and len(others) > 0:
                        print("  F1 scores for each task:")
                        for i, task in enumerate(tasks):
                            if i < len(others) and isinstance(others[i], list) and len(others[i]) > 6:
                                print(f"    {task}: {others[i][6]:.4f}")
                
                level_results.append(fold_result)
            
            all_results.append(level_results)
            
            # Clear memory
            gc.collect()
        
        # Generate ROC curves for best model
        try:
            print("\n=== Generating ROC curves for best model ===")
            best_level = levels_to_run[0]  # Select from specified levels
            best_fold = 0
            best_auc = 0.0
            
            # Create mapping from level to array index
            level_to_index = {level: idx for idx, level in enumerate(levels_to_run)}
            
            # Find best performing model
            for level in levels_to_run:
                level_idx = level_to_index[level]
                for fold in range(len(all_results[level_idx])):
                    test_scores = all_results[level_idx][fold]['test_scores']
                    if self.mode == 'multi':
                        current_auc = np.mean(test_scores.get('roc_aucs', [0]))
                    else:
                        current_auc = test_scores.get('roc_auc', 0)
                    
                    if current_auc > best_auc:
                        best_auc = current_auc
                        best_level = level
                        best_fold = fold
            
            print(f"Best model: Level {best_level}, Fold {best_fold}, AUC: {best_auc:.4f}")
            
            # Load best model and generate ROC curves
            best_level_idx = level_to_index[best_level]
            best_fold_result = all_results[best_level_idx][best_fold]
            best_model_path = best_fold_result['model_path']
            
            # Use dropout value from best model hyperparameters
            best_dropout = best_fold_result['hyper_params']['dropout']
            best_model = self.MyDNN(inputs=input_size, hideen_units=self.config['hidden_units'],
                             outputs=output_size, dp_ratio=best_dropout, reg=False)
            best_model.load_state_dict(torch.load(best_model_path, weights_only=False)['model_state_dict'])
            best_model.to(self.device)
            
            # Generate ROC curves for best model
            # Recreate test data loader
            data_test = pd.read_csv(test_paths[best_fold], header=0, index_col=False)
            if self.mode == 'multi':
                X_test_best = data_test.iloc[:, 6:]
                y_test_best = data_test.iloc[:, 1:6]
            else:
                X_test_best = data_test.iloc[:, 14:-1]
                y_test_best = data_test.iloc[:, -1]
            
            test_dataset_best = self.Dataset(X_test_best, y_test_best)
            test_loader_best = DataLoader(test_dataset_best, batch_size=64, shuffle=False, collate_fn=self.collate_fn)
            
            # Determine save directory for best model ROC curves based on mode
            if self.mode == 'multi':
                best_plot_save_dir = os.path.join(plots_dir, "multi")
            else:
                target_name = self.config.get('target', 'unknown')
                best_plot_save_dir = os.path.join(plots_dir, target_name)
            
            # Ensure directory exists
            os.makedirs(best_plot_save_dir, exist_ok=True)
            
            best_roc_plot_path = self.visualizer.generate_roc_curves_with_ci(
                best_model, test_loader_best, best_level, best_fold, mode=self.config.get('mode'), save_dir=best_plot_save_dir, device=self.device
            )
            print(f"Best model ROC curve plot generated: {best_roc_plot_path}")
            
        except Exception as e:
            print(f"Error generating ROC curves for best model: {e}")
        
        return all_results
    
    def save_hyperparameters(self, hyperparams, level, hyperparams_dir=None):
        """Save hyperparameters to file"""
        if hyperparams_dir is None:
            hyperparams_dir = './hyperparams/TransferLearning'
        os.makedirs(hyperparams_dir, exist_ok=True)
        
        # Determine filename based on mode
        if self.mode == 'multi':
            target_info = 'multi'
        else:
            target_info = self.config.get('target', 'unknown')
        
        # Convert numpy types to Python native types for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, dict):
                return {key: convert_numpy(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            else:
                return obj
        
        serializable_hyperparams = convert_numpy(hyperparams)
        
        # Save hyperparameters for each level
        hyperparams_file = os.path.join(hyperparams_dir, f'{target_info}_level_{level}_all_folds_hyperparams.json')
        with open(hyperparams_file, 'w') as f:
            json.dump(serializable_hyperparams, f, indent=2)
        
        print(f'Level {target_info} Level {level} hyperparameters saved to: {hyperparams_file}')
    
    def save_results(self, results, save_dir="./results"):
        """Save transfer learning results"""
        os.makedirs(save_dir, exist_ok=True)
        
        # Determine filename based on mode
        if self.mode == 'multi':
            target_info = 'multi'
        else:
            target_info = self.config.get('target', 'unknown')
        
        # Save detailed results in JSON format
        results_filename = f"transfer_learning_results_{target_info}.json"
        results_path = os.path.join(save_dir, results_filename)
        
        # Convert numpy types to Python native types for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, dict):
                return {key: convert_numpy(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            else:
                return obj
        
        serializable_results = convert_numpy(results)
        
        with open(results_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"Detailed results saved to: {results_path}")
        
        # Save summary results in CSV format
        csv_filename = f"transfer_learning_summary_{target_info}.csv"
        csv_path = os.path.join(save_dir, csv_filename)
        
        # Build CSV header
        import csv
        header = ['level', 'fold']
        
        if self.mode == 'multi':
            # Multi-task mode: overall metrics + metrics for each task
            header.extend(['test_roc_auc', 'test_prc_auc', 'test_f1', 'test_mcc', 'test_pr', 'test_se', 'test_ba'])
            
            # Metrics for each task
            tasks = ['PXR', 'PPARa', 'PPARg', 'ERa', 'Nrf2']
            for task in tasks:
                header.extend([
                    f'test_{task}_roc_auc', f'test_{task}_prc_auc', f'test_{task}_f1', 
                    f'test_{task}_mcc', f'test_{task}_pr', f'test_{task}_se', f'test_{task}_ba'
                ])
        else:
            # Single-task mode: only include overall metrics
            header.extend(['test_roc_auc', 'test_prc_auc', 'test_f1', 'test_mcc', 'test_pr', 'test_se', 'test_ba'])
        
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            
            # Write results for each level and fold
            for level_idx, level_results in enumerate(results):
                for fold_result in level_results:
                    level = fold_result['level']
                    fold = fold_result['fold']
                    test_scores = fold_result['test_scores']
                    
                    # Extract overall metrics
                    roc_auc = test_scores.get('roc_auc', 0)
                    prc_auc = test_scores.get('prc_auc', 0)
                    
                    # Extract overall detailed metrics from others
                    others = test_scores.get('others', [])
                    if self.mode == 'multi' and isinstance(others, list) and len(others) > 0:
                        # Multi-task mode: calculate comprehensive metrics for all tasks
                        all_f1 = []
                        all_mcc = []
                        all_pr = []
                        all_se = []
                        all_ba = []
                        
                        for task_metrics in others:
                            if isinstance(task_metrics, list) and len(task_metrics) > 9:
                                all_f1.append(task_metrics[6])
                                all_mcc.append(task_metrics[9])
                                all_pr.append(task_metrics[4])
                                all_se.append(task_metrics[5])
                                all_ba.append(task_metrics[7])
                        
                        # Calculate average as overall metrics
                        f1 = np.mean(all_f1) if all_f1 else 0
                        mcc = np.mean(all_mcc) if all_mcc else 0
                        pr = np.mean(all_pr) if all_pr else 0
                        se = np.mean(all_se) if all_se else 0
                        ba = np.mean(all_ba) if all_ba else 0
                    elif isinstance(others, list) and len(others) > 0:
                        # Single-task mode: use first task metrics
                        task_metrics = others[0]
                        if isinstance(task_metrics, list) and len(task_metrics) > 9:
                            f1 = task_metrics[6]
                            mcc = task_metrics[9]
                            pr = task_metrics[4]
                            se = task_metrics[5]
                            ba = task_metrics[7]
                        else:
                            f1 = mcc = pr = se = ba = 0
                    else:
                        f1 = mcc = pr = se = ba = 0
                    
                    # Build row data
                    row = [level, fold, roc_auc, prc_auc, f1, mcc, pr, se, ba]
                    
                    # Multi-task mode: add metrics for each task
                    if self.mode == 'multi':
                        roc_aucs = test_scores.get('roc_aucs', [])
                        others = test_scores.get('others', [])
                        
                        for task_idx in range(5):  # 5 tasks
                            if isinstance(roc_aucs, list) and len(roc_aucs) > task_idx:
                                task_roc_auc = roc_aucs[task_idx]
                            else:
                                task_roc_auc = 0
                            
                            task_prc_auc = prc_auc  # PRC AUC 暂时使用整体的
                            
                            if isinstance(others, list) and len(others) > task_idx:
                                task_metrics = others[task_idx]
                                if isinstance(task_metrics, list) and len(task_metrics) > 9:
                                    task_f1 = task_metrics[6]
                                    task_mcc = task_metrics[9]
                                    task_pr = task_metrics[4]
                                    task_se = task_metrics[5]
                                    task_ba = task_metrics[7]
                                else:
                                    task_f1 = task_mcc = task_pr = task_se = task_ba = 0
                            else:
                                task_f1 = task_mcc = task_pr = task_se = task_ba = 0
                            
                            # Add task metrics to row
                            row.extend([task_roc_auc, task_prc_auc, task_f1, task_mcc, task_pr, task_se, task_ba])
                    
                    # Write row
                    writer.writerow(row)
        
        print(f"Summary results saved to: {csv_path}")
        return results_path, csv_path


def main():
    """Main function with command line argument support"""
    parser = argparse.ArgumentParser(description='Transfer Learning with customizable parameters')
    parser.add_argument('--mode', type=str, default='single', choices=['multi', 'single'],
                       help='Training mode: multi-task or single-task (default: multi)')
    parser.add_argument('--target', type=str, default='ERa',
                       help='Target variable for single-task mode (default: ERa)')
    parser.add_argument('--transfer_epochs', type=int, default=30,
                       help='Number of transfer learning epochs (default: 10)')
    parser.add_argument('--transfer_opt_iters', type=int, default=2,
                       help='Number of hyperparameter optimization iterations (default: 1)')
    parser.add_argument('--hidden_units', type=int, default=32,
                       help='Number of hidden units (default: 128)')
    parser.add_argument('--base_model_path', type=str, required=True,
                       help='Path to the base model file (.pth)')
    parser.add_argument('--patience', type=int, default=10,
                       help='Early stopping patience (default: 5)')
    parser.add_argument('--levels', type=str, default='0',
                       help='Specific transfer learning levels to run (e.g., "0,1,3" or "0-2"). Default: "0"')
    parser.add_argument('--results_dir', type=str, default='./results',
                       help='Directory to save model performance results (default: ./results)')
    parser.add_argument('--hyperparams_dir', type=str, default='./hyperparams/TransferLearning',
                       help='Directory to save hyperparameters (default: ./hyperparams/TransferLearning)')
    parser.add_argument('--models_dir', type=str, default='./models',
                       help='Directory to save trained models (default: ./models)')
    parser.add_argument('--plots_dir', type=str, default='./best_model_roc_plots',
                       help='Directory to save ROC plots (default: ./best_model_roc_plots)')
    parser.add_argument('--gpu', type=str, default='0',
                       help='GPU device ID to use (default: 0, use -1 for CPU only)')
    parser.add_argument('--seed', type=int, default=43,
                       help='Random seed (default: 43)')
    parser.add_argument('--shuffle_seed', type=int, default=None,
                       help='Random seed for shuffling dataset order (default: None, no shuffling)')
    
    args_cmd = parser.parse_args()
    
    # Configuration parameters
    config = {
        'seed': args_cmd.seed,
        'shuffle_seed': args_cmd.shuffle_seed,
        'transfer_epochs': args_cmd.transfer_epochs,
        'transfer_opt_iters': args_cmd.transfer_opt_iters,
        'hidden_units': args_cmd.hidden_units,
        # 'dropout': args_cmd.dropout,  # Remove this line
        'patience': args_cmd.patience,
        'gpu': args_cmd.gpu,
        'mode': args_cmd.mode,
        'target': args_cmd.target
    }
    
    # Create transfer learner
    transfer_learner = TransferLearner(config)
    
    if args_cmd.mode == 'multi':
        # Multi-task mode
        print("Multi-task transfer learning mode...")
        train_paths = []
        test_paths = []
        for i in range(5):
            train_path = f'/home/dataset-assist-0/rouyi/rouyi/Projects/PFAS_hepa/Data/transfer_learning/multi_task/multi_PFAS_trans_std_train_{i}.csv'
            test_path = f'/home/dataset-assist-0/rouyi/rouyi/Projects/PFAS_hepa/Data/transfer_learning/multi_task/multi_PFAS_trans_std_test_{i}.csv'
            train_paths.append(train_path)
            test_paths.append(test_path)
        
        # Use provided base model path
        base_model_path = args_cmd.base_model_path
        
        # Run transfer learning
        results = transfer_learner.run_transfer_learning(
            train_paths=train_paths,
            test_paths=test_paths,
            base_model_path=base_model_path,
            output_size=5,    # 5 tasks
            levels=args_cmd.levels,
            hyperparams_dir=args_cmd.hyperparams_dir,
            models_dir=args_cmd.models_dir,
            plots_dir=args_cmd.plots_dir
        )
        
    else:
        # Single-task mode
        print(f"Single-task transfer learning mode, target: {args_cmd.target}")
        train_paths = []
        test_paths = []
        for i in range(5):
            train_path = f'/home/dataset-assist-0/rouyi/rouyi/Projects/PFAS_hepa/Data/transfer_learning/singel_task/{args_cmd.target}_PFAS_trans_train_split{i}.csv'
            test_path = f'/home/dataset-assist-0/rouyi/rouyi/Projects/PFAS_hepa/Data/transfer_learning/singel_task/{args_cmd.target}_PFAS_trans_test_split{i}.csv'
            train_paths.append(train_path)
            test_paths.append(test_path)
        
        # Use provided base model path
        base_model_path = args_cmd.base_model_path
        
        # Run transfer learning
        results = transfer_learner.run_transfer_learning(
            train_paths=train_paths,
            test_paths=test_paths,
            base_model_path=base_model_path,
            output_size=1,    # Single task
            levels=args_cmd.levels,
            hyperparams_dir=args_cmd.hyperparams_dir,
            models_dir=args_cmd.models_dir,
            plots_dir=args_cmd.plots_dir
        )
    
    # Save results
    results_path, csv_path = transfer_learner.save_results(results, save_dir=args_cmd.results_dir)
    print(f"Transfer learning completed!")
    print(f"Detailed results saved in: {results_path}")
    print(f"Summary results saved in: {csv_path}")


if __name__ == "__main__":
    main()

'''
nohup python transfer_learner.py \
    --mode single \
    --target ERa \
    --base_model_path /home/dataset-assist-0/rouyi/rouyi/Projects/PFAS_hepa/transfer_learning/base_models1/base_model_ERa_32_256_0.0050_0.00_0.4.pth \
    --hidden_units 32 \
    --transfer_epochs 100 \
    --transfer_opt_iters 30 \
    --patience 50 \
    --levels 6 \
    --results_dir ./results \
    --hyperparams_dir ./hyperparams1_retrained_base_model \
    --models_dir ./models1_retrained_base_model \
    --gpu 0 \
    --seed 42 \
    --shuffle_seed 5 \
    > transfer_learner_ERa.log 2>&1 &
'''
'''
nohup python transfer_learner.py \
    --mode single \
    --target PPARa \
    --base_model_path /home/dataset-assist-0/rouyi/rouyi/Projects/PFAS_hepa/transfer_learning/base_models1/base_model_PPARa_64_512_0.0050_0.01_0.5.pth \
    --hidden_units 64 \
    --transfer_epochs 100 \
    --transfer_opt_iters 30 \
    --patience 50 \
    --levels 6 \
    --results_dir ./results \
    --hyperparams_dir ./hyperparams1_retrained_base_model \
    --models_dir ./models1_retrained_base_model \
    --gpu 1 \
    --seed 42 \
    --shuffle_seed 5 \
    > transfer_learner_PPARa.log 2>&1 &
'''
'''
nohup python transfer_learner.py \
    --mode single \
    --target PPARg \
    --base_model_path /home/dataset-assist-0/rouyi/rouyi/Projects/PFAS_hepa/transfer_learning/base_models1/base_model_PPARg_256_32_0.0010_0.00_0.5.pth \
    --hidden_units 256 \
    --transfer_epochs 100 \
    --transfer_opt_iters 30 \
    --patience 50 \
    --levels 5 \
    --results_dir ./results \
    --hyperparams_dir ./hyperparams1_retrained_base_model \
    --models_dir ./models1_retrained_base_model \
    --gpu 1 \
    --seed 42 \
    --shuffle_seed 5 \
    > transfer_learner_PPARg.log 2>&1 &
'''
'''
nohup python transfer_learner.py \
    --mode single \
    --target Nrf2 \
    --base_model_path /home/dataset-assist-0/rouyi/rouyi/Projects/PFAS_hepa/transfer_learning/base_models1/base_model_Nrf2_64_512_0.0050_0.00_0.4.pth \
    --hidden_units 64 \
    --transfer_epochs 100 \
    --transfer_opt_iters 30 \
    --patience 50 \
    --levels 2 \
    --results_dir ./results \
    --hyperparams_dir ./hyperparams1_retrained_base_model \
    --models_dir ./models1_retrained_base_model \
    --gpu 2 \
    --seed 42 \
    --shuffle_seed 5 \
    > transfer_learner_Nrf2.log 2>&1 &
'''
'''
nohup python transfer_learner.py \
    --mode single \
    --target PXR \
    --base_model_path /home/dataset-assist-0/rouyi/rouyi/Projects/PFAS_hepa/transfer_learning/base_models1/base_model_PXR_32_512_0.0050_0.01_0.4.pth \
    --hidden_units 32 \
    --transfer_epochs 100 \
    --transfer_opt_iters 30 \
    --patience 50 \
    --levels 6 \
    --results_dir ./results \
    --hyperparams_dir ./hyperparams1_retrained_base_model \
    --models_dir ./models1_retrained_base_model \
    --gpu 3 \
    --seed 42 \
    --shuffle_seed 5 \
    > transfer_learner_PXR.log 2>&1 &
'''
'''
nohup python transfer_learner.py \
    --mode multi \
    --base_model_path /home/dataset-assist-0/rouyi/rouyi/Projects/PFAS_hepa/transfer_learning/base_models1/base_model_multi_32_512_0.0010_0.01_0.3.pth \
    --hidden_units 32 \
    --transfer_epochs 100 \
    --transfer_opt_iters 30 \
    --patience 50 \
    --levels 4 \
    --results_dir ./results \
    --hyperparams_dir ./hyperparams1_retrained_base_model \
    --models_dir ./models1_retrained_base_model \
    --gpu 2 \
    --seed 42 \
    --shuffle_seed 2023 \
    > transfer_learner_multi1.log 2>&1 &
'''
#seed 2023,     --transfer_epochs 100 \ --patience 50 \
#seed 1,5,2023,2024,2025
