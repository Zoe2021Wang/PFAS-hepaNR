import time
import numpy as np
import pandas as pd
import json
import os
from pathlib import Path

import warnings
warnings.filterwarnings("ignore")
from utils import get_label, statistical

# Load models
from sklearn.naive_bayes import GaussianNB# Naive Bayes
from sklearn.ensemble import RandomForestClassifier# Random Forest
from xgboost import XGBRegressor, XGBClassifier# Gradient Boosting Tree
from sklearn.svm import SVC# Support Vector Machine
from sklearn.neural_network import MLPClassifier# Artificial Neural Network
from sklearn.linear_model import LogisticRegression

# Nested cross-validation and grid search
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.model_selection import cross_val_score

# Feature selection
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel, SelectPercentile, mutual_info_classif
from sklearn.feature_selection import RFECV
from sklearn.feature_selection import RFE
from sklearn.feature_selection import f_classif
from sklearn.feature_selection import SelectFpr

# Metrics
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, roc_auc_score, matthews_corrcoef, recall_score

# Imbalanced data handling
import imblearn
from imblearn.over_sampling import SMOTE# fix_imbalance_method = ADASYN()
sm = SMOTE(random_state=42)

RANDOM_SEED = 2019 #2017,2018,2019,2020,2021
# Internal 5-fold cross-validation
inner_cv = StratifiedKFold(n_splits=5, shuffle= True, random_state=2025)

substances = ['Total_chemical','PFAS_like','PFAS']#3
targets = ['ERa','PXR','Nrf2','PPARg','PPARa']#5
models =  ['RF','SVM','XGB','LR']#4
descriptors = ['mordred']
model_builds = {'RF': RandomForestClassifier(random_state = 2022, class_weight='balanced', n_jobs = -1),
                'SVM': SVC(random_state = 2022, probability=True, class_weight='balanced'),
                'XGB': XGBClassifier(random_state = 2022, n_jobs = -1),
                'LR': LogisticRegression(random_state=2022, class_weight='balanced', n_jobs = -1)}

def hyp_parameter(data_tr_x):
    hyp_parameters = {'RF': {"n_estimators" : [20, 50, 100, 500, 1000, 5000],"max_depth": [int(x) for x in np.linspace(5, (data_tr_x.shape[1]*.85), num = 10)]},
                  'SVM': {'kernel': ['rbf'], 'gamma': [0.1, 1e-2,1e-3,1e-4], 'C': [0.1, 1, 10, 100]},
                  'XGB': {"n_estimators" : [20, 50, 100, 500, 1000, 5000], "max_depth": [3, 5, 8, 12, 15, 20]},
                  'LR': {'penalty': ['l2'], 'max_iter': [100, 500]}}
    return hyp_parameters

def get_hyperparam_filename(target, substance, descriptor, model):
    """Generate hyperparameter filename"""
    return f"{target}_{substance}_{descriptor}_{model}_hyperparams.json"

def load_hyperparameters(target, substance, descriptor, model):
    """Load saved hyperparameters"""
    ml_dir = Path("./hyperparams/ML")
    if not ml_dir.exists():
        return None
    
    filename = get_hyperparam_filename(target, substance, descriptor, model)
    filepath = ml_dir / filename
    
    if filepath.exists():
        try:
            with open(filepath, 'r') as f:
                return json.load(f)
        except:
            return None
    return None

def save_hyperparameters(target, substance, descriptor, model, fold, best_params, best_score):
    """Save hyperparameters to file, supporting multiple folds"""
    # Create ML directory
    ml_dir = Path("./hyperparams/ML")
    ml_dir.mkdir(exist_ok=True)
    
    filename = get_hyperparam_filename(target, substance, descriptor, model)
    filepath = ml_dir / filename
    
    # Load existing hyperparameters (if they exist)
    existing_data = {}
    if filepath.exists():
        try:
            with open(filepath, 'r') as f:
                existing_data = json.load(f)
        except:
            existing_data = {}
    
    # Initialize data structure (if it doesn't exist)
    if 'target' not in existing_data:
        existing_data = {
            'target': target,
            'substance': substance,
            'descriptor': descriptor,
            'model': model,
            'folds': {},
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }
    
    # Add current fold's hyperparameters
    existing_data['folds'][f'fold_{fold}'] = {
        'best_params': best_params,
        'best_score': best_score,
        'fold': fold
    }
    
    # Save to file
    with open(filepath, 'w') as f:
        json.dump(existing_data, f, indent=2)
    
    print(f"Fold {fold} hyperparameters saved to: {filepath}")

def load_fold_hyperparameters(target, substance, descriptor, model, fold):
    """Load hyperparameters for a specific fold"""
    saved_data = load_hyperparameters(target, substance, descriptor, model)
    if saved_data and 'folds' in saved_data:
        fold_key = f'fold_{fold}'
        if fold_key in saved_data['folds']:
            return saved_data['folds'][fold_key]['best_params']
    return None

# Model building and hyperparameter tuning
def model_building(data_tr_x, y_tr, data_tt_x, y_tt, PFAS_X_tt, PFAS_y_tt, Model, target, substance, descriptor, fold):
    # Check if saved hyperparameters exist (for specific fold)
    saved_params = load_fold_hyperparameters(target, substance, descriptor, Model, fold)
    
    if saved_params is not None:
        print(f"Using saved hyperparameters (Fold {fold}): {saved_params}")
        # Use saved optimal parameters to build model directly
        model = model_builds[Model]
        model.set_params(**saved_params)
        model.fit(data_tr_x, y_tr)
        
        # When saved parameters exist, no need to calculate cross-validation scores
        in_auc = None
        
        pred = model.predict(data_tt_x)
        prob = model.predict_proba(data_tt_x)[:,1]
        PFAS_pred = model.predict(PFAS_X_tt)
        PFAS_prob = model.predict_proba(PFAS_X_tt)[:,1]
        
        sta = statistical(prob, pred, y_tt)
        PFAS_sta = statistical(PFAS_prob, PFAS_pred, PFAS_y_tt)
        
        return sta, PFAS_sta, in_auc
    else:
        # Perform hyperparameter optimization
        print(f"Starting hyperparameter optimization (Fold {fold})...")
        parameters = hyp_parameter(data_tr_x)[Model]
        model = model_builds[Model]
        
        grid_model = GridSearchCV(
            model, 
            parameters,
            scoring='roc_auc', n_jobs=-1, cv=inner_cv,
            refit=True
        )

        grid_model.fit(data_tr_x, y_tr)
        in_auc = grid_model.best_score_
        
        # Save hyperparameters (including fold information)
        save_hyperparameters(target, substance, descriptor, Model, fold,
                           grid_model.best_params_, grid_model.best_score_)
        
        pred = grid_model.predict(data_tt_x)
        prob = grid_model.predict_proba(data_tt_x)[:,1]
        PFAS_pred = grid_model.predict(PFAS_X_tt)
        PFAS_prob = grid_model.predict_proba(PFAS_X_tt)[:,1]

        sta = statistical(prob, pred, y_tt)
        PFAS_sta = statistical(PFAS_prob, PFAS_pred, PFAS_y_tt)
        
        return sta, PFAS_sta, in_auc



if __name__ == '__main__':
    base_path = './Data'
    c = 0
    begin = time.time()
    # Define column names
    columns=[
        'target', 'substance', 'descriptor', 'model', 'fold', 'cv_auc',
        'ttn', 'ttfp', 'ttfn', 'ttp', 'tt_f1', 'tt_mcc', 'tt_precision', 'tt_recall', 'tt_ba', 'tt_acc', 'tt_auc',
        'pfas_tn', 'pfas_fp', 'pfas_fn', 'pfas_tp', 'pfas_f1', 'pfas_mcc', 'pfas_precision', 'pfas_recall', 'pfas_ba', 'pfas_acc', 'pfas_auc'
    ]
    output_file = './ml_aggregated_results.csv'
    # Real-time writing, write header first
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        import csv
        writer = csv.writer(f)
        writer.writerow(columns)

    for sub in substances:
        for target in targets:
            for descriptor in descriptors:
                for model in models:
                    print(c, [target, sub, descriptor, model])
                    begin1 = time.time()
                    for n in range(5):
                        # Load data
                        test_path = base_path + '/%s/%s_%s_%s_test_split%s.csv' % (sub, target, descriptor, sub, n)
                        train_path = base_path + '/%s/%s_%s_%s_train_split%s.csv' % (sub, target, descriptor, sub, n)
                        test = pd.read_csv(test_path, header=0, index_col=False)
                        train = pd.read_csv(train_path, header=0, index_col=False)
                        # Set a fixed random seed for reproducible shuffling
                        train = train.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
                        
                        test, train = get_label(test), get_label(train)
                        X_tr, y_tr = train.iloc[:, 15:-1], train['y']
                        X_tt, y_tt = test.iloc[:, 15:-1], test['y']
                        col_train = X_tr.columns
                        PFAS_test = test[test['PFAS'] == 1]
                        PFAS_X_tt = PFAS_test[col_train]
                        PFAS_y_tt = PFAS_test['y']
                        X_tr_1, y_tr_1 = sm.fit_resample(X_tr, y_tr)
                        sta, PFAS_sta, in_auc = model_building(X_tr_1, y_tr_1, X_tt, y_tt, PFAS_X_tt, PFAS_y_tt, model, target, sub, descriptor, n)
                        # Statistics for each fold result, save directly
                        # inf: [target, sub, descriptor, model, fold, auc, ...sta..., ...PFAS_sta...]
                        fold_info = [target, sub, descriptor, model, n, in_auc] + list(sta) + list(PFAS_sta)
                        # Real-time writing
                        with open(output_file, 'a', encoding='utf-8', newline='') as f:
                            writer = csv.writer(f)
                            writer.writerow(fold_info)
                        c = c + 1
                    end1 = (time.time() - begin) / 60
                    print(f"Finished: {target}, {sub}, {descriptor}, {model}, time: {end1:.2f} min")
        end = time.time()-begin
        print('Total time consumption %.3fs'%end)