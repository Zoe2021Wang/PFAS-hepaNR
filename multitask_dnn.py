import torch
import numpy as np
import pandas as pd
from MNN_utils import MyDataset, EarlyStopping, MyDNN, collate_fn, set_random_seed, Meter

from hyperopt import fmin, tpe, hp, Trials

from torch.utils.data import DataLoader
from torch.nn import BCEWithLogitsLoss, MSELoss
import time
start_time = time.time()
import warnings
import gc
from sklearn.model_selection import KFold
warnings.filterwarnings('ignore')
torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True


import json
import os
import argparse
import functools

# Set global random seed - must be set immediately after importing torch
SEED = 2025
set_random_seed(SEED)
# Perform one epoch of training
def run_a_train_epoch(model, data_loader, loss_func, thr, optimizer, args):
    model.train()

    train_metric = Meter(thr)  # for each epoch
    for batch_id, batch_data in enumerate(data_loader):
        Xs, Ys, masks = batch_data

        # transfer the data to device(cpu or cuda)
        Xs, Ys, masks = Xs.to(args['device']), Ys.to(args['device']), masks.to(args['device'])

        outputs = model(Xs)
        loss = (loss_func(outputs, Ys) * (masks != 0).float()).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        outputs.cpu()
        Ys.cpu()
        masks.cpu()
        loss.cpu()

        train_metric.update(outputs, Ys, masks)
    
    roc_score = np.mean(train_metric.compute_metric(args['metric']) or [0])
    prc_score = np.mean(train_metric.compute_metric('prc_auc') or [0])
    return {'roc_auc': roc_score, 'prc_auc': prc_score}

def run_an_eval_epoch(model, data_loader, thr, args):
    model.eval()

    eval_metric = Meter(thr)
    with torch.no_grad():
        for batch_id, batch_data in enumerate(data_loader):
            Xs, Ys, masks = batch_data
            # transfer the data to device(cpu or cuda)
            Xs, Ys, masks = Xs.to(args['device']), Ys.to(args['device']), masks.to(args['device'])

            outputs = model(Xs)

            outputs.cpu()
            Ys.cpu()
            masks.cpu()
            eval_metric.update(outputs, Ys, masks)
    
    roc_score = np.mean(eval_metric.compute_metric(args['metric']) or [0])
    prc_score = np.mean(eval_metric.compute_metric('prc_auc') or [0])
    roc_scores = eval_metric.compute_metric(args['metric']) or [0]
    other_scores = eval_metric.compute_metric('other') or [0]
    return {'roc_auc': roc_score, 'prc_auc': prc_score, 'others': other_scores, 'roc_aucs': roc_scores}

def get_pos_weight(Ys):
    """
    Calculate class weights for each task in multi-task classification
    
    Parameters:
    -----------
    Ys : numpy.ndarray
        Label data with shape (n_samples, n_tasks)
    
    Returns:
    --------
    torch.Tensor
        Class weights for each task with shape (n_tasks,)
    """
    Ys = torch.tensor(np.nan_to_num(Ys), dtype=torch.float32)
    num_pos = torch.sum(Ys, dim=0)  # Number of positive samples for each task
    num_indices = torch.tensor(len(Ys))
    pos_weights = (num_indices - num_pos) / (num_pos + 1e-8) 
    return pos_weights

def hyper_opt(hyper_paras, device):
    thr = 0.5
    loss = []
    aucs = []
    
    # Use fixed random seed to create KFold, ensuring consistent splits each time
    kfold = KFold(n_splits=5, shuffle=True, random_state=SEED)
    
    # Five-fold cross-validation
    global x_train, y_train, tasks, reg, args, epochs, patience
    for train_idx, val_idx in kfold.split(x_train, y_train):
        x_train_fold, y_train_fold = x_train.iloc[train_idx], y_train.iloc[train_idx]
        x_val_fold, y_val_fold = x_train.iloc[val_idx], y_train.iloc[val_idx]
        train_dataset = MyDataset(x_train_fold, y_train_fold)
        validation_dataset = MyDataset(x_val_fold, y_val_fold)
        train_loader = DataLoader(train_dataset, batch_size=hyper_paras['batch_size'], shuffle=False, collate_fn=collate_fn)
        validation_loader = DataLoader(validation_dataset, batch_size=hyper_paras['batch_size'], shuffle=False, collate_fn=collate_fn)
        inputs = x_train_fold.shape[1]
        
        # Set weights for class imbalance
        pos_weights = get_pos_weight(y_train_fold.values)

        hidden_units = hyper_paras['num_neurons']
        dropout = hyper_paras['dp']
        
        # Reset random seed to ensure consistent model initialization
        set_random_seed(SEED)
        my_model = MyDNN(inputs=inputs, hideen_units=hidden_units,
                     outputs=len(tasks), dp_ratio=dropout, reg=reg)
        
        optimizer = torch.optim.Adam(my_model.parameters(), lr=hyper_paras['learning_rate'], weight_decay=hyper_paras['l2'])
        file_name = './models/multi_PFAS/%d_%d_%.4f_%.2f_%.1f_early_stop.pth' % (
                                                          hyper_paras['num_neurons'],
                                                          hyper_paras['batch_size'],
                                                          hyper_paras['learning_rate'],
                                                          hyper_paras['l2'],
                                                          hyper_paras['dp'])
        
        if reg:
            loss_func = MSELoss(reduction='none')
        else:
            loss_func = BCEWithLogitsLoss(reduction='none', pos_weight=pos_weights.to(args['device']))
        
        stopper = EarlyStopping(mode='higher' if not reg else 'lower', patience=patience, filename=file_name)

        my_model.to(device)
        st = time.time()
        for i in range(epochs):
            # training
            run_a_train_epoch(my_model, train_loader, loss_func, thr, optimizer, args)

            # early stopping
            val_scores = run_an_eval_epoch(my_model, validation_loader, thr, args)

            early_stop = stopper.step(val_scores[args['metric']], my_model)

            if early_stop:
                break
        stopper.load_checkpoint(my_model)
        end = time.time()
        val_scores = run_an_eval_epoch(my_model, validation_loader, thr, args)
        
        if reg:
            a = val_scores[args['metric']]
        else:
            a = 1 - val_scores[args['metric']]
        auc = val_scores['roc_aucs']

        aucs.append(auc)
        loss.append(a)

    feedback = np.mean(loss)
    AUCs= np.mean(aucs, axis = 0)

    print({file_name}, {'valid': feedback, 'valid_AUC': AUCs})

    my_model.cpu()
    gc.collect()
    return feedback

# Define hyperparameter space
hyper_paras_space = {
    'learning_rate': hp.choice('learning_rate', [0.005, 0.001, 0.0005]),
    'num_neurons': hp.choice('num_neurons', [64, 128, 32, 256]),
    'batch_size': hp.choice('batch_size', [16, 32, 64, 128, 256, 512]),
    'l2': hp.uniform('l2', 0, 0.01),
    'dp': hp.choice('dp', [0, 0.1, 0.2, 0.3, 0.4, 0.5])
}

# Define hyperparameter mapping
batch_size = [16, 32, 64, 128, 256, 512]
hidden_unit = [64, 128, 32, 256]
learning_rate = [0.005, 0.001, 0.0005]
dropout = [0, 0.1, 0.2, 0.3, 0.4, 0.5] 


if __name__ == '__main__':
    import csv
    import os

    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Multi Task DNN Training with customizable parameters')
    parser.add_argument('--subs', nargs='+', default=['PFAS'], 
                       help='Subsets to process (default: PFAS)')
    parser.add_argument('--tasks', nargs='+', default=['PXR', 'PPARa', 'PPARg', 'ERa', 'Nrf2'], 
                       help='Target tasks (default: PXR PPARa PPARg ERa Nrf2)')
    parser.add_argument('--epochs', type=int, default=300, 
                       help='Number of training epochs (default: 300)')
    parser.add_argument('--patience', type=int, default=10, 
                       help='Early stopping patience (default: 10)')
    parser.add_argument('--opt_iters', type=int, default=30, 
                       help='Number of hyperparameter optimization iterations (default: 30)')
    parser.add_argument('--gpu', type=str, default='0', 
                       help='GPU device ID to use (default: 0, use -1 for CPU only)')
    parser.add_argument('--random_seed', type=int, default=2021, 
                       help='Random seed for reproducibility (default: 2021)')
    parser.add_argument('--results_dir', type=str, default='./results1', 
                       help='Directory to save results (default: ./results1)')
    
    args_cmd = parser.parse_args()

    set_random_seed(SEED)

    subs = args_cmd.subs
    tasks = args_cmd.tasks 
    descriptor = 'mordred'
    epochs = args_cmd.epochs  # Training epoch
    patience = args_cmd.patience
    opt_iters = args_cmd.opt_iters
    reg = False 
    
    # Device selection logic
    if args_cmd.gpu == '-1':
        device = torch.device("cpu")
    else:
        device = torch.device(f"cuda:{args_cmd.gpu}" if torch.cuda.is_available() else "cpu")
    
    args = {'device': device, 'metric': 'roc_auc', 'epochs': epochs,
            'patience': patience, 'reg': reg}
    
    torch.backends.cudnn.deterministic = True 
    torch.backends.cudnn.benchmark = False #

    # Results CSV file
    results_dir = args_cmd.results_dir
    os.makedirs(results_dir, exist_ok=True)
    results_file = os.path.join(results_dir, f'multitask_all_metrics_results.csv')
    
    # Build header including metrics for each task
    header = ['sub', 'fold']
    # Overall metrics
    header.extend(['test_roc_auc', 'test_prc_auc'])
    # PFAS subset metrics
    header.extend(['test_PFAS_roc_auc', 'test_PFAS_prc_auc'])
    # Metrics for each task
    for task in tasks:
        header.extend([
            f'test_{task}_roc_auc', f'test_{task}_f1', f'test_{task}_pr', f'test_{task}_se',
            f'test_{task}_pfas_roc_auc', f'test_{task}_pfas_f1', f'test_{task}_pfas_pr', f'test_{task}_pfas_se'
        ])
    
    # Write header
    with open(results_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)

    # Modify data paths to relative paths
    for sub in subs:
        print(f'Processing substance: {sub}')
        train_paths = []
        test_paths = []
        for i in range(5):
            train_path = './Data/multitask/%s/%s_%s_train.csv' % (sub, sub, i)
            test_path = './Data/multitask/%s/%s_%s_test.csv' % (sub, sub, i)
            train_paths.append(train_path)
            test_paths.append(test_path)

        # Hyperparameter tuning
        opt_ress = []
        hyperparams_dir = './hyperparams/MultiTask'
        os.makedirs(hyperparams_dir, exist_ok=True)
        
        # Check if saved hyperparameter file already exists (including all folds)
        hyperparams_file = os.path.join(hyperparams_dir, f'{sub}_all_folds_hyperparams.json')
        
        if os.path.exists(hyperparams_file):
            # If exists, directly load optimal hyperparameters for all folds
            print(f'******Loading saved hyperparameters for {sub} all folds******')
            with open(hyperparams_file, 'r') as f:
                all_hyperparams = json.load(f)
            print(f'Loaded best hyperparameters for all folds: {all_hyperparams}')
            opt_ress = all_hyperparams
        else:
            # If doesn't exist, run hyperparameter optimization
            all_hyperparams = []
            
            for n in range(5):
                # Use fixed random seed to create KFold
                kfold = KFold(n_splits=5, shuffle=True, random_state=SEED)
                data_train = pd.read_csv(train_paths[n], header=0, index_col=False)
                X = data_train.iloc[:, 7:]
                print(X.columns)
                y_train = data_train.iloc[:, 1:6]
                print(y_train.columns)
                x_train = X
                
                # Start hyper-parameters optimization
                trials = Trials()  # Capture information through Trials
                print('******hyper-parameter optimization is starting now******')
                # Use partial to pass device parameter
                hyper_opt_with_device = functools.partial(hyper_opt, device=device)
                opt_res = fmin(hyper_opt_with_device, hyper_paras_space, algo=tpe.suggest, max_evals=opt_iters, trials=trials)
                # Hyper-parameters optimization is over
                print('******hyper-parameter optimization is over******')
                print('the best hyper-parameters settings is:  ', opt_res)
                
                # Check if opt_res was successfully obtained
                if opt_res is None:
                    print(f'Warning: Hyperparameter optimization failed for {sub} fold {n}, using default values')
                
                # Convert numpy data types to Python native types
                opt_res_serializable = {}
                if opt_res is not None:
                    for key, value in opt_res.items():
                        if hasattr(value, 'item'):  # Check if it's numpy type
                            opt_res_serializable[key] = value.item()
                        else:
                            opt_res_serializable[key] = value
                
                all_hyperparams.append(opt_res_serializable)
                print(f'Current hyperparameters for {sub} fold {n}: {opt_res}')
            
            # Save all folds' hyperparameters to one file
            with open(hyperparams_file, 'w') as f:
                json.dump(all_hyperparams, f, indent=2)
            print(f'All folds hyperparameters saved to {hyperparams_file}')
            
            opt_ress = all_hyperparams

        # Training and validation with optimal hyperparameters
        tr = 0.5
        for n in range(5):
            # Reset random seed to ensure consistency for each training
            set_random_seed(SEED)
            
            data_train = pd.read_csv(train_paths[n], header=0, index_col=False)
            # Shuffle the training data with a fixed random seed for reproducibility
            data_train = data_train.sample(frac=1, random_state=args_cmd.random_seed).reset_index(drop=True)
            X = data_train.iloc[:, 7:]
            y_train = data_train.iloc[:, 1:6]
            x_train = X
            
            # Use fixed random seed to create KFold, ensuring consistent data splits
            kfold = KFold(n_splits=10, shuffle=True, random_state=SEED)
            for train_idx, val_idx in kfold.split(x_train, y_train):
                x_train_fold, y_train_fold = x_train.iloc[train_idx], y_train.iloc[train_idx]
                x_val_fold, y_val_fold = x_train.iloc[val_idx], y_train.iloc[val_idx]
                break  # Only take the first fold

            data_test = pd.read_csv(test_paths[n], header=0, index_col=False)
            PFAS_test = data_test[data_test['PFAS'] == 1]
            PFAS_test_x = PFAS_test.iloc[:, 7:]
            PFAS_test_y = PFAS_test.iloc[:, 1:6]
            test_x = data_test.iloc[:, 7:]
            test_y = data_test.iloc[:, 1:6]

            test_dataset = MyDataset(test_x, test_y)
            test_dataset_PFAS = MyDataset(PFAS_test_x, PFAS_test_y)
            batch_size_val = batch_size[opt_ress[n]['batch_size']]
            test_loader = DataLoader(test_dataset, batch_size=batch_size_val, shuffle=False, collate_fn=collate_fn)
            test_loader_PFAS = DataLoader(test_dataset_PFAS, batch_size=batch_size_val, shuffle=False, collate_fn=collate_fn)
            
            train_dataset = MyDataset(x_train_fold, y_train_fold)
            validation_dataset = MyDataset(x_val_fold, y_val_fold)
            train_loader = DataLoader(train_dataset, batch_size=batch_size_val, shuffle=False, collate_fn=collate_fn)
            validation_loader = DataLoader(validation_dataset, batch_size=batch_size_val, shuffle=False, collate_fn=collate_fn)
            inputs = x_train.shape[1]

            # Set weights for class imbalance
            if not reg:
                pos_weights = get_pos_weight(y_train.values)

            # Reset random seed to ensure consistent model initialization
            set_random_seed(SEED)
            best_model = MyDNN(inputs=inputs, hideen_units=hidden_unit[opt_ress[n]['num_neurons']], outputs=len(tasks), dp_ratio=dropout[opt_ress[n]['dp']], reg=reg)
            optimizer = torch.optim.Adam(best_model.parameters(), lr=learning_rate[opt_ress[n]['learning_rate']], weight_decay=opt_ress[n]['l2'])

            file_name = './models/multi_PFAS/%d_%d_%.4f_%.2f_%.1f_early_stop.pth' % (
                                                              opt_ress[n]['num_neurons'],
                                                              opt_ress[n]['batch_size'],
                                                              opt_ress[n]['learning_rate'],
                                                              opt_ress[n]['l2'],
                                                              opt_ress[n]['dp'])    
            
            if reg:
                loss_func = MSELoss(reduction='none')
                stopper = EarlyStopping(mode='lower', patience=patience, filename=file_name)
            else:
                loss_func = BCEWithLogitsLoss(reduction='none', pos_weight=pos_weights.to(args['device']))
                stopper = EarlyStopping(mode='higher', patience=patience, filename=file_name)

            best_model.to(device)
            for i in range(epochs):
                run_a_train_epoch(best_model, train_loader, loss_func, tr, optimizer, args)
                # Early stopping
                val_scores = run_an_eval_epoch(best_model, validation_loader, tr, args)
                early_stop = stopper.step(val_scores[args['metric']], best_model)

                if early_stop:
                    break
            stopper.load_checkpoint(best_model)

            tr_scores = run_an_eval_epoch(best_model, train_loader, tr, args)
            te_scores = run_an_eval_epoch(best_model, test_loader, tr, args)
            te_scores_PFAS = run_an_eval_epoch(best_model, test_loader_PFAS, tr, args)

            te_roc_aucs = te_scores['roc_aucs']
            te_roc_aucs_PFAS = te_scores_PFAS['roc_aucs']
            tr_roc_aucs = tr_scores['roc_aucs']
            te_other = te_scores['others']
            te_other_PFAS = te_scores_PFAS['others']
            
            # Calculate metrics for each task
            task_metrics = []
            for i, task in enumerate(tasks):
                if te_other and len(te_other) > i and te_other_PFAS and len(te_other_PFAS) > i:
                    task_metric = te_other[i]
                    task_metric_PFAS = te_other_PFAS[i]
                    # metrics = [tn, fp, fn, tp, se, pr, f1, ba, acc, mcc]
                    task_metrics.extend([
                        te_roc_aucs[i] if i < len(te_roc_aucs) else 0,  # roc_auc
                        task_metric[6] if len(task_metric) > 6 else 0,  # f1
                        task_metric[4] if len(task_metric) > 4 else 0,  # pr
                        task_metric[5] if len(task_metric) > 5 else 0,  # se
                        te_roc_aucs_PFAS[i] if i < len(te_roc_aucs_PFAS) else 0,  # pfas_roc_auc
                        task_metric_PFAS[6] if len(task_metric_PFAS) > 6 else 0,  # pfas_f1
                        task_metric_PFAS[4] if len(task_metric_PFAS) > 4 else 0,  # pfas_pr
                        task_metric_PFAS[5] if len(task_metric_PFAS) > 5 else 0   # pfas_se
                    ])
                else:
                    # If no metrics for this task, fill with 0
                    task_metrics.extend([0] * 8)

            # Write results
            with open(results_file, 'a', newline='') as f:
                writer = csv.writer(f)
                row = [
                    sub, n,
                    te_scores['roc_auc'], te_scores['prc_auc'],
                    te_scores_PFAS['roc_auc'], te_scores_PFAS['prc_auc']
                ]
                row.extend(task_metrics)
                writer.writerow(row)

            # Save model
            best_model.cpu()
            gc.collect()

    print(f"\nTraining completed for tasks: {tasks}")
    print(f"Results saved to: {results_file}")

    #python multitask_dnn.py --subs Total_chemical --tasks PXR PPARa PPARg ERa Nrf2 --epochs 300 --patience 50 --opt_iters 30 --gpu 1 --random_seed 2021 --results_dir ./result_new/results1
    #2023,2024,2025,2026,2027