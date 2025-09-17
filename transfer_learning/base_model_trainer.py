import torch
import numpy as np
import pandas as pd
import json
import os
import sys
import argparse

# Add project root directory to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Dynamically import different tools based on mode
def get_utils(mode):
    """Return corresponding tools based on mode"""
    if mode == 'multi':
        from MNN_utils import MyDataset, EarlyStopping, MyDNN, collate_fn, set_random_seed
        return MyDataset, EarlyStopping, MyDNN, collate_fn, set_random_seed
    else:
        from DNN_utils import SingleTaskDataset, EarlyStopping, SingleTaskDNN, single_task_collate_fn, set_random_seed
        return SingleTaskDataset, EarlyStopping, SingleTaskDNN, single_task_collate_fn, set_random_seed

from hyperopt import fmin, tpe, hp, STATUS_OK, Trials
from torch.utils.data import DataLoader
from torch.nn import BCEWithLogitsLoss, MSELoss
from sklearn.model_selection import KFold
import warnings

warnings.filterwarnings('ignore')

class BaseModelTrainer:
    """Base model trainer, supporting multi-task and single-task models"""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device(f"cuda:{config.get('gpu', '0')}" if torch.cuda.is_available() and config.get('gpu', '0') != '-1' else "cpu")
        self.mode = config.get('mode', 'multi')
        # Set target attribute
        self.target = config.get('target', 'unknown')
        # Get corresponding tools based on mode
        self.Dataset, self.EarlyStopping, self.MyDNN, self.collate_fn, self.set_random_seed = get_utils(self.mode)
        self.setup_environment()
        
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
    
    def train_fold(self, train_data, val_data, hyper_params, input_size, output_size):
        """Train model for one fold"""
        train_dataset = self.Dataset(train_data[0], train_data[1])
        val_dataset = self.Dataset(val_data[0], val_data[1])
        
        train_loader = DataLoader(train_dataset, batch_size=hyper_params['batch_size'], 
                                shuffle=False, collate_fn=self.collate_fn)
        val_loader = DataLoader(val_dataset, batch_size=hyper_params['batch_size'], 
                              shuffle=False, collate_fn=self.collate_fn)
        
        model = self.MyDNN(inputs=input_size, hideen_units=hyper_params['num_neurons'],
                     outputs=output_size, dp_ratio=hyper_params['dp'], reg=False)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=hyper_params['learning_rate'], 
                                   weight_decay=hyper_params['l2'])
        
        pos_weights = self.get_pos_weight(train_data[1].values)
        loss_func = BCEWithLogitsLoss(reduction='none', pos_weight=pos_weights.to(self.device))
        
        # Build filename including target info and multi-task identifier
        target_info = "multi" if self.mode == 'multi' else getattr(self, 'target', 'unknown')
        filename = f"base_models1/fold_{target_info}_{hyper_params['num_neurons']}_{hyper_params['batch_size']}_{hyper_params['learning_rate']:.4f}_{hyper_params['l2']:.2f}_{hyper_params['dp']:.1f}.pth"
        stopper = self.EarlyStopping(mode='higher', patience=self.config['patience'], filename=filename)
        
        model.to(self.device)
        
        for epoch in range(self.config['epochs']):
            # Training
            model.train()
            for batch_data in train_loader:
                Xs, Ys, masks = batch_data
                Xs, Ys, masks = Xs.to(self.device), Ys.to(self.device), masks.to(self.device)
                
                outputs = model(Xs)
                if self.mode == 'multi':
                    loss = (loss_func(outputs, Ys) * (masks != 0).float()).mean()
                else:
                    loss = loss_func(outputs, Ys).mean()
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
            # Validation
            model.eval()
            val_loss = 0
            val_auc = 0
            with torch.no_grad():
                for batch_data in val_loader:
                    Xs, Ys, masks = batch_data
                    Xs, Ys, masks = Xs.to(self.device), Ys.to(self.device), masks.to(self.device)
                    
                    outputs = model(Xs)
                    if self.mode == 'multi':
                        loss = (loss_func(outputs, Ys) * (masks != 0).float()).mean()
                    else:
                        loss = loss_func(outputs, Ys).mean()
                    val_loss += loss.item()
                    
                    # Calculate validation AUC
                    from sklearn.metrics import roc_auc_score
                    outputs_np = outputs.cpu().numpy()
                    Ys_np = Ys.cpu().numpy()
                    masks_np = masks.cpu().numpy()
                    
                    # Choose different AUC calculation methods based on mode
                    if self.mode == 'multi':
                        # Multi-task: calculate AUC for each task
                        task_aucs = []
                        for task_idx in range(outputs_np.shape[1]):
                            valid_mask = masks_np[:, task_idx] != 0
                            if np.sum(valid_mask) > 0 and len(np.unique(Ys_np[valid_mask, task_idx])) > 1:
                                try:
                                    task_auc = roc_auc_score(Ys_np[valid_mask, task_idx], outputs_np[valid_mask, task_idx])
                                    task_aucs.append(task_auc)
                                except:
                                    task_aucs.append(0.5)
                            else:
                                task_aucs.append(0.5)
                        
                        if task_aucs:
                            val_auc += np.mean(task_aucs)
                    else:
                        # Single-task: directly calculate AUC, no mask needed
                        try:
                            if len(np.unique(Ys_np)) > 1:
                                task_auc = roc_auc_score(Ys_np.flatten(), outputs_np.flatten())
                                val_auc += task_auc
                            else:
                                val_auc += 0.5
                        except:
                            val_auc += 0.5
            
            val_loss /= len(val_loader)
            val_auc /= len(val_loader)
            # Use validation AUC for early stopping
            early_stop = stopper.step(val_auc, model)
            
            if early_stop:
                break
        
        stopper.load_checkpoint(model)
        return val_loss
    
    def hyperparameter_optimization(self, train_data, input_size, output_size):
        """Hyperparameter optimization"""
        print("Starting hyperparameter optimization...")
        
        hyper_space = {
            'learning_rate': hp.choice('learning_rate', [0.005, 0.001, 0.0005]),
            'num_neurons': hp.choice('num_neurons', [32, 64, 128, 256]),
            'batch_size': hp.choice('batch_size', [16, 32, 64, 128, 256, 512]),
            'l2': hp.uniform('l2', 0, 0.01),
            'dp': hp.choice('dp', [0, 0.1, 0.2, 0.3, 0.4, 0.5])
        }
        
        def objective(hyper_params):
            kfold = KFold(n_splits=5, shuffle=True, random_state=42)
            losses = []
            
            for train_idx, val_idx in kfold.split(train_data[0]):
                x_train_fold = train_data[0].iloc[train_idx]
                y_train_fold = train_data[1].iloc[train_idx]
                x_val_fold = train_data[0].iloc[val_idx]
                y_val_fold = train_data[1].iloc[val_idx]
                
                loss = self.train_fold((x_train_fold, y_train_fold), (x_val_fold, y_val_fold),
                                     hyper_params, input_size, output_size)
                losses.append(loss)
            
            return {'loss': np.mean(losses), 'status': STATUS_OK}
        
        trials = Trials()
        best_params = fmin(objective, hyper_space, algo=tpe.suggest, 
                          max_evals=self.config['opt_iters'], trials=trials)
        
        # Check if best_params is None
        if best_params is None:
            print("Warning: hyperparameter optimization failed, using default parameters")
            best_params = {
                'learning_rate': 0,  # Corresponds to 0.001
                'num_neurons': 1,    # Corresponds to 64
                'batch_size': 3,     # Corresponds to64
                'l2': 0.005,
                'dp': 2              # Corresponds to0.2
            }
        
        # Convert index values to actual values
        batch_size_choices = [16, 32, 64, 128, 256, 512]
        learning_rate_choices = [0.005, 0.001, 0.0005]
        num_neurons_choices = [32, 64, 128, 256]
        dp_choices = [0, 0.1, 0.2, 0.3, 0.4, 0.5]
        
        best_params['batch_size'] = batch_size_choices[best_params['batch_size']]
        best_params['learning_rate'] = learning_rate_choices[best_params['learning_rate']]
        best_params['num_neurons'] = num_neurons_choices[best_params['num_neurons']]
        best_params['dp'] = dp_choices[best_params['dp']]
        
        print(f"Best hyperparameters: {best_params}")
        return best_params
    
    def train_final_model(self, train_data, val_data, best_params, input_size, output_size):
        """Train final model"""
        print("Train final model...")
        
        train_dataset = self.Dataset(train_data[0], train_data[1])
        val_dataset = self.Dataset(val_data[0], val_data[1])
        
        train_loader = DataLoader(train_dataset, batch_size=best_params['batch_size'], 
                                shuffle=False, collate_fn=self.collate_fn)
        val_loader = DataLoader(val_dataset, batch_size=best_params['batch_size'], 
                              shuffle=False, collate_fn=self.collate_fn)
        
        model = self.MyDNN(inputs=input_size, hideen_units=best_params['num_neurons'],
                     outputs=output_size, dp_ratio=best_params['dp'], reg=False)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=best_params['learning_rate'], 
                                   weight_decay=best_params['l2'])
        
        pos_weights = self.get_pos_weight(train_data[1].values)
        loss_func = BCEWithLogitsLoss(reduction='none', pos_weight=pos_weights.to(self.device))
            
        # Build filename including target info and multi-task identifier
        target_info = "multi" if self.mode == 'multi' else getattr(self, 'target', 'unknown')
        filename = f"base_models1/final_model_{target_info}_{best_params['num_neurons']}_{best_params['batch_size']}_{best_params['learning_rate']:.4f}_{best_params['l2']:.2f}_{best_params['dp']:.1f}.pth"
        stopper = self.EarlyStopping(mode='higher', patience=self.config['patience'], filename=filename)
        
        model.to(self.device)
        
        for epoch in range(self.config['epochs']):
            # Training
            model.train()
            train_loss = 0
            for batch_data in train_loader:
                Xs, Ys, masks = batch_data
                Xs, Ys, masks = Xs.to(self.device), Ys.to(self.device), masks.to(self.device)
                
                outputs = model(Xs)
                if self.mode == 'multi':
                    loss = (loss_func(outputs, Ys) * (masks != 0).float()).mean()
                else:
                    loss = loss_func(outputs, Ys).mean()
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            
            # Validation
            model.eval()
            val_loss = 0
            val_auc = 0
            with torch.no_grad():
                for batch_data in val_loader:
                    Xs, Ys, masks = batch_data
                    Xs, Ys, masks = Xs.to(self.device), Ys.to(self.device), masks.to(self.device)
                    
                    outputs = model(Xs)
                    if self.mode == 'multi':
                        loss = (loss_func(outputs, Ys) * (masks != 0).float()).mean()
                    else:
                        loss = loss_func(outputs, Ys).mean()
                    val_loss += loss.item()
                    
                    # Calculate validation AUC
                    from sklearn.metrics import roc_auc_score
                    outputs_np = outputs.cpu().numpy()
                    Ys_np = Ys.cpu().numpy()
                    masks_np = masks.cpu().numpy()
                    
                    # Choose different AUC calculation methods based on mode
                    if self.mode == 'multi':
                        # Multi-task: calculate AUC for each task
                        task_aucs = []
                        for task_idx in range(outputs_np.shape[1]):
                            valid_mask = masks_np[:, task_idx] != 0
                            if np.sum(valid_mask) > 0 and len(np.unique(Ys_np[valid_mask, task_idx])) > 1:
                                try:
                                    task_auc = roc_auc_score(Ys_np[valid_mask, task_idx], outputs_np[valid_mask, task_idx])
                                    task_aucs.append(task_auc)
                                except:
                                    task_aucs.append(0.5)
                            else:
                                task_aucs.append(0.5)
                        
                        if task_aucs:
                            val_auc += np.mean(task_aucs)
                    else:
                        # Single-task: directly calculate AUC, no mask needed
                        try:
                            if len(np.unique(Ys_np)) > 1:
                                task_auc = roc_auc_score(Ys_np.flatten(), outputs_np.flatten())
                                val_auc += task_auc
                            else:
                                val_auc += 0.5
                        except:
                            val_auc += 0.5
            
            val_loss /= len(val_loader)
            val_auc /= len(val_loader)
            print(f"Epoch {epoch+1}/{self.config['epochs']}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val AUC: {val_auc:.4f}")
            # Use validation AUC for early stopping
            early_stop = stopper.step(val_auc, model)
            
            if early_stop:
                print("Early stopping triggered")
                break
        
        stopper.load_checkpoint(model)
        return model, best_params
    
    def save_model(self, model, hyper_params, save_dir="base_models1"):
        """Save model and hyperparameters"""
        os.makedirs(save_dir, exist_ok=True)
        
        # Get input and output dimensions
        input_size = model.hidden1.in_features  # Get input dimension from first hidden layer
        output_size = model.output.out_features  # Get output dimension from output layer
        
        # Build filename including target info and multi-task identifier
        target_info = "multi" if self.mode == 'multi' else getattr(self, 'target', 'unknown')
        model_filename = f"base_model_{target_info}_{hyper_params['num_neurons']}_{hyper_params['batch_size']}_{hyper_params['learning_rate']:.4f}_{hyper_params['l2']:.2f}_{hyper_params['dp']:.1f}.pth"
        model_path = os.path.join(save_dir, model_filename)
        
        torch.save({
            'model_state_dict': model.state_dict(),
            'hyper_params': hyper_params,
            'model_config': {
                'input_size': input_size,
                'hidden_units': hyper_params['num_neurons'],
                'output_size': output_size,
                'dropout': hyper_params['dp'],
                'is_regression': False
            }
        }, model_path)
        
        params_filename = f"base_model_params_{target_info}_{hyper_params['num_neurons']}_{hyper_params['batch_size']}_{hyper_params['learning_rate']:.4f}_{hyper_params['l2']:.2f}_{hyper_params['dp']:.1f}.json"
        params_path = os.path.join(save_dir, params_filename)
        
        with open(params_path, 'w') as f:
            json.dump(hyper_params, f, indent=2)
        
        print(f"Model saved to: {model_path}")
        print(f"Hyperparameters saved to: {params_path}")
        
        return model_path, params_path
    
    def train(self, train_data, val_data, input_size, output_size):
        """Complete training pipeline"""
        print("Starting base model training...")
        
        best_params = self.hyperparameter_optimization(train_data, input_size, output_size)
        model, final_params = self.train_final_model(train_data, val_data, best_params, input_size, output_size)
        model_path, params_path = self.save_model(model, final_params)
        
        print("Base model training completed!")
        return model, final_params, model_path, params_path


def main():
    """Main function with command line argument support"""
    parser = argparse.ArgumentParser(description='Base Model Trainer with customizable parameters')
    parser.add_argument('--mode', type=str, default='single', choices=['multi', 'single'],
                       help='Training mode: multi-task or single-task (default: multi)')
    parser.add_argument('--target', type=str, default='ERa',
                       help='Target variable for single-task mode (default: ERa)')
    parser.add_argument('--epochs', type=int, default=300,
                       help='Number of training epochs (default: 300)')
    parser.add_argument('--patience', type=int, default=10,
                       help='Early stopping patience (default: 10)')
    parser.add_argument('--opt_iters', type=int, default=1,
                       help='Number of hyperparameter optimization iterations (default: 30)')
    parser.add_argument('--gpu', type=str, default='0',
                       help='GPU device ID to use (default: 0, use -1 for CPU only)')
    parser.add_argument('--seed', type=int, default=43,
                       help='Random seed (default: 43)')
    
    args_cmd = parser.parse_args()
    
    # Configure parameters
    config = {
        'seed': args_cmd.seed,
        'epochs': args_cmd.epochs,
        'patience': args_cmd.patience,
        'opt_iters': args_cmd.opt_iters,
        'gpu': args_cmd.gpu,
        'mode': args_cmd.mode, # Add mode parameter
        'target': args_cmd.target # Add target parameter
    }
    
    # Create trainer
    trainer = BaseModelTrainer(config)
    
    if args_cmd.mode == 'multi':
        # Multi-task mode
        print("Multi-task mode training...")
        data_path = '/home/dataset-assist-0/rouyi/rouyi/Projects/PFAS_hepa/Data/transfer_learning/multi_task/multi_other_train.csv'
        data_train = pd.read_csv(data_path, header=0, index_col=False)
        
        X = data_train.iloc[:, 6:]  # Skip first 6 columns (ID and label columns)
        y_train = data_train.iloc[:, 1:6]  # Labels for 5 tasks
        
        # Split training and validation sets
        from sklearn.model_selection import train_test_split
        x_train, x_val, y_train, y_val = train_test_split(
            X, y_train, test_size=0.2, random_state=42
        )
        
        # Ensure data types are correct
        x_train = x_train.reset_index(drop=True)
        x_val = x_val.reset_index(drop=True)
        y_train = y_train.reset_index(drop=True)
        y_val = y_val.reset_index(drop=True)
        
        # Train model
        model, params, model_path, params_path = trainer.train(
            (x_train, y_train),
            (x_val, y_val),
            input_size=x_train.shape[1],
            output_size=len(y_train.columns)
        )
        
    else:
        # Single-task mode
        print(f"Single-task mode training, target: {args_cmd.target}")
        data_path = f'/home/dataset-assist-0/rouyi/rouyi/Projects/PFAS_hepa/Data/transfer_learning/singel_task/{args_cmd.target}_other_train.csv'
        data_train = pd.read_csv(data_path, header=0, index_col=False)
        
        X = data_train.iloc[:, 14:-1]  # Skip first 14 columns and last column
        y_train = data_train.iloc[:, -1]  # Last column is label
        
        # Split training and validation sets
        from sklearn.model_selection import train_test_split
        x_train, x_val, y_train, y_val = train_test_split(
            X, y_train, test_size=0.2, random_state=42
        )
        
        # Ensure data types are correct
        x_train = x_train.reset_index(drop=True)
        x_val = x_val.reset_index(drop=True)
        y_train = y_train.reset_index(drop=True)
        y_val = y_val.reset_index(drop=True)
        
        # Train model
        model, params, model_path, params_path = trainer.train(
            (x_train, y_train),
            (x_val, y_val),
            input_size=x_train.shape[1],
            output_size=1  # Single-task
        )
    
    print(f"Training completed! Model saved at: {model_path}")


if __name__ == "__main__":
    main()
'''
nohup python base_model_trainer.py \
    --mode single \
    --target Nrf2 \
    --epochs 300 \
    --patience 50 \
    --opt_iters 30 \
    --gpu 3 \
    --seed 42 > Nrf2_full_$(date +%Y.%m.%d).log 2>&1 &
    '''