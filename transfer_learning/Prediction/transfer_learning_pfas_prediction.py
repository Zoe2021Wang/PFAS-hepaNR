import os
import sys
import torch
import pandas as pd
import numpy as np
import joblib
import json
import gc
import time
import argparse
import functools
from torch.utils.data import DataLoader
from torch.nn import BCEWithLogitsLoss, MSELoss
from torch.nn import init
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import roc_auc_score
import warnings
from datetime import datetime

# Add project root directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
project_root = os.path.dirname(parent_dir)
sys.path.append(parent_dir)
sys.path.append(project_root)

# Directly import multi-mode tools
from MNN_utils import MyDataset, EarlyStopping, MyDNN, collate_fn, set_random_seed, Meter

try:
    from hyperopt import fmin, tpe, hp, STATUS_OK, Trials
    HYPEROPT_AVAILABLE = True
except ImportError:
    print("Warning: hyperopt not available. Hyperparameter optimization will be disabled.")
    HYPEROPT_AVAILABLE = False

from visualization import ModelVisualizer

warnings.filterwarnings('ignore')

class FinalTransferLearner:
    """Final transfer learner that uses all data to optimize hyperparameters and train final model"""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device(f"cuda:{config.get('gpu', '0')}" if torch.cuda.is_available() and config.get('gpu', '0') != '-1' else "cpu")
        # Directly use multi-mode tools
        self.Dataset = MyDataset
        self.EarlyStopping = EarlyStopping
        self.MyDNN = MyDNN
        self.collate_fn = collate_fn
        self.set_random_seed = set_random_seed
        self.Meter = Meter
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
    
    def hyperparameter_optimization_final(self, train_data, base_model_path, 
                                        input_size, output_size, level):
        """Optimize hyperparameters using all data"""
        print(f"Starting final transfer learning hyperparameter optimization (Level {level})...")
        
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
            # Use 5-fold cross-validation to evaluate hyperparameters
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
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                # Ensure models directory exists
                os.makedirs("./models", exist_ok=True)
                stopper = self.EarlyStopping(mode='higher', patience=self.config['patience'], 
                                           filename=f"./models/final_opt_early_stop_multi_level_{level}_{timestamp}.pth")
                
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
            
            print(f"Level {level} - Valid Loss: {feedback:.4f}, Valid AUC: {avg_aucs}")
            return {'loss': feedback, 'status': STATUS_OK}
        
        trials = Trials()
        best_params = fmin(objective, hyper_space, algo=tpe.suggest, 
                        max_evals=self.config['transfer_opt_iters'], trials=trials)
        
        # Check if best_params is None
        if best_params is None:
            print(f"Warning: hyperparameter optimization failed for Level {level}, using default parameters")
            best_params = {
                'learning_rate': 0,  # Corresponds to 0.001
                'batch_size': 1,     # Corresponds to 32
                'l2': 0.005,
                'dropout': 2         # Corresponds to 0.2
            }
        
        # Convert indices to actual values
        best_params['batch_size'] = batch_size_choices[best_params['batch_size']]
        best_params['learning_rate'] = learning_rate_choices[best_params['learning_rate']]
        best_params['dropout'] = dropout_choices[best_params['dropout']]
        
        print(f"Level {level} best hyperparameters: {best_params}")
        return best_params
    
    def train_final_model(self, train_data, base_model_path, 
                         best_params, input_size, output_size, level):
        """Train final model using all data"""
        print(f"Starting to train final transfer learning model (Level {level})...")
        
        # Set random seed
        seed = self.config.get('seed', 42)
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
        
        # Create data loader - use all data as training set
        train_dataset = self.Dataset(train_data[0], train_data[1])
        train_loader = DataLoader(train_dataset, batch_size=best_params['batch_size'], 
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
        
        # Training
        for epoch in range(self.config['transfer_epochs']):
            train_scores = self.run_train_epoch(model, train_loader, loss_func, 0.5, optimizer, args)
            
            print(f"Level {level} - Epoch {epoch+1}/{self.config['transfer_epochs']}, "
                  f"Train Scores: {train_scores}")
        
        # Final evaluation on training set
        train_scores = self.run_eval_epoch(model, train_loader, 0.5, args)
        
        print(f"Level {level} - Final Train Scores: {train_scores}")
        
        return model, train_scores
    
    def save_final_model(self, model, level, best_params, save_dir="./models"):
        """Save final transfer learning model"""
        os.makedirs(save_dir, exist_ok=True)
        
        # Add timestamp
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        
        model_filename = f"final_transfer_model_multi_level_{level}_" \
                        f"batch_{best_params['batch_size']}_" \
                        f"lr_{best_params['learning_rate']:.4f}_" \
                        f"l2_{best_params['l2']:.2f}_{timestamp}.pth"
        model_path = os.path.join(save_dir, model_filename)
        
        torch.save({
            'model_state_dict': model.state_dict(),
            'level': level,
            'hyper_params': best_params,
            'model_config': {
                'input_size': model.hidden1.in_features,
                'hidden_units': self.config['hidden_units'],
                'output_size': model.output.out_features,
                'is_regression': False
            }
        }, model_path)
        
        print(f"Final transfer learning model saved to: {model_path}")
        return model_path
    
    def run_final_transfer_learning(self, data_path, base_model_path, 
                                   output_size, level, input_size=None, 
                                   hyperparams_dir=None, models_dir=None):
        """Run complete final transfer learning pipeline"""
        print("Starting final transfer learning...")
        
        # Set default hyperparameters directory
        if hyperparams_dir is None:
            hyperparams_dir = './hyperparams/FinalTransferLearning'
        
        # Set default model save directory
        if models_dir is None:
            models_dir = './models'
        
        # Load data
        print("Loading data...")
        data = pd.read_csv(data_path, header=0, index_col=False)
        
        # Multi-task mode: skip first 6 columns (ID and label columns)
        X = data.iloc[:, 7:]
        y = data.iloc[:, 2:7]  # 5 task labels
        
        # If input_size is not provided, automatically calculate
        if input_size is None:
            input_size = X.shape[1]
            print(f"Auto-calculated input_size: {input_size}")
        
        # Ensure label data is numeric type
        for col in y.columns:
            y[col] = pd.to_numeric(y[col], errors='coerce')
        
        print(f"Data shape: X={X.shape}, y={y.shape}")
        
        # Check if saved hyperparameters already exist
        os.makedirs(hyperparams_dir, exist_ok=True)
        
        # Use multi mode
        target_info = 'multi'
        
        # Check if saved hyperparameter file already exists
        hyperparams_file = os.path.join(hyperparams_dir, f'{target_info}_level_{level}_final_hyperparams.json')
        
        if os.path.exists(hyperparams_file):
            # If exists, directly load optimal hyperparameters
            print(f'******Loading saved hyperparameters for Level {level}******')
            with open(hyperparams_file, 'r') as f:
                best_params = json.load(f)
            print(f'Loaded best hyperparameters for Level {level}: {best_params}')
        else:
            # If not exists, run hyperparameter optimization
            print(f'******No saved hyperparameters found for Level {level}, starting optimization******')
            
            # Hyperparameter optimization
            best_params = self.hyperparameter_optimization_final(
                (X, y), base_model_path, input_size, output_size, level
            )
            
            # Save hyperparameters
            self.save_hyperparameters(best_params, level, hyperparams_dir)
        
        # Use optimal hyperparameters to train final model
        print(f"Level {level} - Training final model")
        
        # If shuffle_seed is set, shuffle data order
        if self.config.get('shuffle_seed') is not None:
            print(f"Using random seed {self.config['shuffle_seed']} to shuffle data order")
            data = data.sample(frac=1, random_state=self.config['shuffle_seed']).reset_index(drop=True)
            X = data.iloc[:, 7:]
            y = data.iloc[:, 2:7]
        
        # Train final model
        model, train_scores = self.train_final_model(
            (X, y), base_model_path, best_params, input_size, output_size, level
        )
        
        # Save model
        model_path = self.save_final_model(model, level, best_params, models_dir)
        
        # Record results
        result = {
            'level': level,
            'train_scores': train_scores,
            'model_path': model_path,
            'hyper_params': best_params
        }
        
        # Print result summary
        print(f"Level {level} Final Results:")
        print(f"  Train ROC-AUC: {train_scores.get('roc_auc', 0):.4f}")
        print(f"  Train PRC-AUC: {train_scores.get('prc_auc', 0):.4f}")
        
        # Extract training set detailed metrics
        train_others = train_scores.get('others', [])
        if isinstance(train_others, list) and len(train_others) > 0:
            # Multi-task mode: calculate comprehensive metrics for all tasks
            all_f1 = []
            all_mcc = []
            all_pr = []
            all_se = []
            all_ba = []
            
            for task_metrics in train_others:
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
            
            print(f"  Train F1: {f1:.4f}")
            print(f"  Train MCC: {mcc:.4f}")
            print(f"  Train Precision: {pr:.4f}")
            print(f"  Train Sensitivity: {se:.4f}")
            print(f"  Train Balanced Accuracy: {ba:.4f}")
            
            # Print metrics for each task
            roc_aucs = train_scores.get('roc_aucs', [])
            tasks = ['PXR', 'PPARa', 'PPARg', 'ERa', 'Nrf2']
            
            if isinstance(roc_aucs, list) and len(roc_aucs) > 0:
                print("  Train ROC-AUC for each task:")
                for i, task in enumerate(tasks):
                    if i < len(roc_aucs):
                        print(f"    {task}: {roc_aucs[i]:.4f}")
            
            if isinstance(train_others, list) and len(train_others) > 0:
                print("  Train F1 scores for each task:")
                for i, task in enumerate(tasks):
                    if i < len(train_others) and isinstance(train_others[i], list) and len(train_others[i]) > 6:
                        print(f"    {task}: {train_others[i][6]:.4f}")
        
        return result, model
    
    def save_hyperparameters(self, hyperparams, level, hyperparams_dir=None):
        """Save hyperparameters to file"""
        if hyperparams_dir is None:
            hyperparams_dir = './hyperparams/FinalTransferLearning'
        os.makedirs(hyperparams_dir, exist_ok=True)
        
        # Use multi mode
        target_info = 'multi'
        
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
        
        # Save hyperparameters
        hyperparams_file = os.path.join(hyperparams_dir, f'{target_info}_level_{level}_final_hyperparams.json')
        with open(hyperparams_file, 'w') as f:
            json.dump(serializable_hyperparams, f, indent=2)
        
        print(f'Level {target_info} Level {level} hyperparameters saved to: {hyperparams_file}')

def load_and_prepare_data():
    """Load and prepare data"""
    print("Loading and preparing data...")
    
    # Load use_x2 data
    use_path = '/home/dataset-assist-0/rouyi/rouyi/Projects/PFAS_hepa/Data/Usage/pfas_struct.csv'
    use = pd.read_csv(use_path)
    
    # Load standardizer
    std = joblib.load(filename='/home/dataset-assist-0/rouyi/rouyi/Projects/PFAS_hepa/Data/Usage/standard_scaler_PFAS_trans.joblib')
    
    # Process use_x2 data
    use_x = use.iloc[:, 6:]
    use_inf = use.iloc[:, :6]
    
    # Get training column names (multi-task mode)
    train_data_path = '/home/dataset-assist-0/rouyi/rouyi/Projects/PFAS_hepa/Data/Usage/multi_total_PFAS_trans.csv'
    train_sample = pd.read_csv(train_data_path)
    col_train = train_sample.columns[7:]  # Skip first 6 columns (ID and label columns)
    
    use_x1 = use_x[col_train]
    use_x2 = std.transform(use_x1)
    use_x2 = pd.DataFrame(use_x2, columns=col_train)
    use_x3 = pd.concat([use_inf, use_x2], axis=1)
    
    print(f"use_x2 data shape: {use_x2.shape}")
    print(f"Training column count: {len(col_train)}")
    
    return use_x2, use_x3, col_train

def run_final_transfer_learning(level=4, base_model_path=None, hidden_units=32,
                               transfer_epochs=100, transfer_opt_iters=30,
                               patience=50, gpu='0', seed=42, shuffle_seed=None):
    """Run final transfer learning"""
    print("Starting final transfer learning...")
    
    # Configuration parameters
    config = {
        'seed': seed,
        'shuffle_seed': shuffle_seed,
        'transfer_epochs': transfer_epochs,
        'transfer_opt_iters': transfer_opt_iters,
        'hidden_units': hidden_units,
        'patience': patience,
        'gpu': gpu
    }
    
    # Create final transfer learner
    final_transfer_learner = FinalTransferLearner(config)
    
    # Data path (multi-task mode)
    data_path = '/home/dataset-assist-0/rouyi/rouyi/Projects/PFAS_hepa/Data/Usage/multi_total_PFAS_trans.csv'
    output_size = 5  # 5 tasks
    
    # Set output directories
    hyperparams_dir = './final_hyperparams'
    models_dir = './final_models'
    
    print(f"Results will be saved to: {models_dir}")
    
    # Run final transfer learning
    result, model = final_transfer_learner.run_final_transfer_learning(
        data_path=data_path,
        base_model_path=base_model_path,
        output_size=output_size,
        level=level,
        hyperparams_dir=hyperparams_dir,
        models_dir=models_dir
    )
    
    print(f"Final transfer learning completed!")
    print(f"Model saved at: {result['model_path']}")
    
    return result, model, models_dir

def predict_use_x2_activity(model_path, use_x2, use_inf, col_train):
    """Use trained final model to predict activity of use_x2 samples"""
    print("Starting to predict activity of use_x2 samples...")
    
    print(f"Using model: {model_path}")
    
    # Use multi-mode tools
    Dataset = MyDataset
    
    # Get hyperparameters from model file
    checkpoint = torch.load(model_path, weights_only=False)
    hyper_params = checkpoint.get('hyper_params', {})
    model_config = checkpoint.get('model_config', {})
    
    dropout = hyper_params.get('dropout', 0.3)
    hidden_units = model_config.get('hidden_units', 32)
    input_size = model_config.get('input_size', len(col_train))
    output_size = model_config.get('output_size', 5)  # 多任务模式
    
    # Create model
    model = MyDNN(
        inputs=input_size,
        hideen_units=hidden_units,
        outputs=output_size,
        dp_ratio=dropout,
        reg=False
    )
    
    # Load model weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Prepare prediction data
    # Ensure use_x2 contains all required columns
    use_x2_aligned = use_x2[col_train]
    
    # Create dataset (multi-task mode)
    y_dummy = pd.DataFrame(np.zeros((len(use_x2_aligned), 5), dtype=float), 
                          columns=['PXR', 'PPARa', 'PPARg', 'ERa', 'Nrf2'])
    task_names = ['PXR', 'PPARa', 'PPARg', 'ERa', 'Nrf2']
    
    # Ensure all columns are numeric type
    for col in y_dummy.columns:
        y_dummy[col] = pd.to_numeric(y_dummy[col], errors='coerce')
    
    test_dataset = Dataset(use_x2_aligned, y_dummy)
    
    # Create data loader
    batch_size = hyper_params.get('batch_size', 64)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, 
                           shuffle=False, collate_fn=collate_fn)
    
    # Prediction
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    predictions = []
    with torch.no_grad():
        for batch_data in test_loader:
            Xs, _, _ = batch_data
            Xs = Xs.to(device)
            
            outputs = model(Xs)
            # Apply sigmoid activation function
            probs = torch.sigmoid(outputs)
            predictions.append(probs.cpu().numpy())
    
    # Combine all prediction results
    all_predictions = np.vstack(predictions)
    
    # Create prediction results DataFrame
    pred_df = pd.DataFrame(all_predictions, columns=task_names)
    
    # Add classification results for each task (using 0.5 as threshold)
    for task in task_names:
        pred_df[f'{task}_class'] = (pred_df[task] > 0.5).astype(int)
    
    # Only use use_inf (first 6 columns of information) and prediction results
    # Ensure index alignment
    use_inf_reset = use_inf.reset_index(drop=True)
    pred_df_reset = pred_df.reset_index(drop=True)
    
    # Concatenate use_inf and prediction results
    final_result = pd.concat([use_inf_reset, pred_df_reset], axis=1)
    
    # Save final results
    pred_file = f'./use_x2_predictions_multi.csv'
    final_result.to_csv(pred_file, index=False)
    
    print(f"Prediction completed! Results saved to: {pred_file}")
    print(f"Final result shape: {final_result.shape}")
    print(f"Number of columns: {len(final_result.columns)}")
    print(f"Prediction probability range for each task:")
    for i, task in enumerate(task_names):
        print(f"  {task}: [{all_predictions[:, i].min():.4f}, {all_predictions[:, i].max():.4f}]")
    
    return final_result, pred_file

def main():
    """Main function with command line argument support"""
    parser = argparse.ArgumentParser(description='Final Transfer Learning with customizable parameters')
    parser.add_argument('--level', type=int, default=4,
                       help='Transfer learning level (default: 4)')
    parser.add_argument('--base_model_path', type=str, required=True,
                       help='Path to the base model file (.pth)')
    parser.add_argument('--hidden_units', type=int, default=32,
                       help='Number of hidden units (default: 32)')
    parser.add_argument('--transfer_epochs', type=int, default=100,
                       help='Number of transfer learning epochs (default: 100)')
    parser.add_argument('--transfer_opt_iters', type=int, default=30,
                       help='Number of hyperparameter optimization iterations (default: 30)')
    parser.add_argument('--patience', type=int, default=50,
                       help='Early stopping patience (default: 50)')
    parser.add_argument('--gpu', type=str, default='0',
                       help='GPU device ID to use (default: 0, use -1 for CPU only)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed (default: 42)')
    parser.add_argument('--shuffle_seed', type=int, default=None,
                       help='Random seed for shuffling dataset order (default: None, no shuffling)')
    parser.add_argument('--predict_only', action='store_true',
                       help='Only run prediction using existing model (skip training)')
    parser.add_argument('--model_path', type=str, default=None,
                       help='Path to existing model for prediction only mode')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("PFAS Final Transfer Learning Prediction System (Multi-task Mode)")
    print("=" * 60)
    print(f"Transfer layers: {args.level}")
    print(f"Base model: {args.base_model_path}")
    print("=" * 60)
    
    try:
        # 1. Load and prepare data
        use_x2, use_x3, col_train = load_and_prepare_data()
        # Get use_inf (first 6 columns of information)
        use_inf = use_x3.iloc[:, :6]
        
        if args.predict_only:
            # Prediction only mode
            if args.model_path is None:
                raise ValueError("Prediction mode requires --model_path parameter")
            
            print("Prediction only mode...")
            final_result, pred_file = predict_use_x2_activity(
                args.model_path, use_x2, use_inf, col_train
            )
        else:
            # 2. Run final transfer learning
            result, model, models_dir = run_final_transfer_learning(
                level=args.level,
                base_model_path=args.base_model_path,
                hidden_units=args.hidden_units,
                transfer_epochs=args.transfer_epochs,
                transfer_opt_iters=args.transfer_opt_iters,
                patience=args.patience,
                gpu=args.gpu,
                seed=args.seed,
                shuffle_seed=args.shuffle_seed
            )
        
        # 3. Predict activity of use_x2 samples
            final_result, pred_file = predict_use_x2_activity(
                result['model_path'], use_x2, use_inf, col_train
            )
        
        print("\n" + "=" * 60)
        print("All tasks completed!")
        print("=" * 60)
        print(f"Prediction results file: {pred_file}")
        if not args.predict_only:
            print(f"Model save directory: {models_dir}")
        
        # Display partial prediction results
        print("\nPrediction results for first 10 samples:")
        print(final_result.head(10))
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

