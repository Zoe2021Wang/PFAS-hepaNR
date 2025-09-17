import torch
from sklearn.metrics import precision_recall_curve, auc, roc_auc_score
import numpy as np
import torch.nn.functional as F
import torch.nn as nn
import datetime
import random
from sklearn.metrics import roc_auc_score, confusion_matrix, precision_recall_curve, auc, \
    mean_absolute_error, r2_score, matthews_corrcoef
import os

# Define evaluation metrics
def statistical(y_true, y_pred):
    """
    Compute statistical metrics for binary classification.
    
    Parameters:
    -----------
    y_true : list or array
        True labels
    y_pred : list or array
        Predicted labels
        
    Returns:
    --------
    list
        List of metrics: [tn, fp, fn, tp, se, pr, f1, ba, acc, mcc]
    """
    try:
        c_mat = confusion_matrix(y_true, y_pred)

        if c_mat.shape == (1, 1):
            if len(np.unique(y_true + y_pred)) == 1:
                if 0 in y_true or 0 in y_pred:
                    tn, fp, fn, tp = 0, 0, 0, 0
                else:
                    tn, fp, fn, tp = 0, 0, 0, 0
            else:
                c_mat = np.array([[0, 0], [0, 0]])
                if 1 in y_true or 1 in y_pred:
                    c_mat[1, 1] = len([i for i in range(len(y_true)) if y_true[i] == 1 and y_pred[i] == 1])
                if 0 in y_true or 0 in y_pred:
                    c_mat[0, 0] = len([i for i in range(len(y_true)) if y_true[i] == 0 and y_pred[i] == 0])
        
        if len(c_mat.flatten()) < 4:
            flat_mat = list(c_mat.flatten())
            while len(flat_mat) < 4:
                flat_mat.append(0)
            tn, fp, fn, tp = flat_mat[:4]
        else:
            tn, fp, fn, tp = list(c_mat.flatten())[:4]
        
        # Calculate metrics, avoid division by zero errors
        se = tp/(tp+fn) if (tp+fn) > 0 else 0.0
        pr = tp/(tp+fp) if (tp+fp) > 0 else 0.0
        sp = tn/(tn+fp) if (tn+fp) > 0 else 0.0
        f1 = 2*(pr*se)/(se+pr) if (se+pr) > 0 else 0.0
        ba = (se + sp)/2
        acc = (tp+tn)/(tn+fp+fn+tp) if (tn+fp+fn+tp) > 0 else 0.0
        mcc = (tp*tn-fp*fn)/np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)+1e-8)
        
        metrics = [tn, fp, fn, tp, se, pr, f1, ba, acc, mcc]
        return metrics
        
    except Exception as e:
        print(f"Warning: Error in statistical function: {e}")
        return [0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

# Define My_Dataset
class MyDataset(torch.utils.data.Dataset):
    def __init__(self, Xs, Ys):
        self.Xs = torch.tensor(np.array(Xs), dtype=torch.float32)
        self.masks = torch.tensor(~np.isnan(Ys.to_numpy()) * 1.0, dtype=torch.float32)
        self.Ys = torch.tensor(np.nan_to_num(Ys), dtype=torch.float32)


    def __len__(self):
        return len(self.Ys)

    def __getitem__(self, idx):

        X = self.Xs[idx]
        Y = self.Ys[idx]
        mask = self.masks[idx]

        return X, Y, mask
        
def collate_fn(data_batch):
    Xs, Ys, masks = map(list, zip(*data_batch))

    Xs = torch.stack(Xs, dim=0)
    Ys = torch.stack(Ys, dim=0)
    masks = torch.stack(masks, dim=0)

    return Xs, Ys, masks
    
    
    
    
    
# Define My_MNN
class MyDNN(nn.Module):
    def __init__(self, inputs, hideen_units, outputs, dp_ratio, reg):
        """
        :param inputs: number of inputs
        :param hideen_units: [128, 256]
        :param out_puts: number of outputs
        :param dp_ratio:
        :param reg:
        """
        super(MyDNN, self).__init__()
        # parameters
        self.reg = reg

        # layers
        self.hidden1 = nn.Linear(inputs, hideen_units)
        self.bn1 = nn.LayerNorm(hideen_units)
        self.dp1 = nn.Dropout(p=dp_ratio)
        self.skip1 = nn.Identity()
        self.dp_skip1 = nn.Dropout(p=dp_ratio)

        self.hidden2 = nn.Linear(hideen_units, hideen_units)
        self.bn2 = nn.LayerNorm(hideen_units)
        self.dp2 = nn.Dropout(p=dp_ratio)
        self.skip2 = nn.Identity()
        self.dp_skip2 = nn.Dropout(p=dp_ratio)

        self.hidden3 = nn.Linear(hideen_units, hideen_units)
        self.dp3 = nn.Dropout(p=dp_ratio)
        self.bn3 = nn.LayerNorm(hideen_units)
        self.skip3 = nn.Identity()
        self.dp_skip3 = nn.Dropout(p=dp_ratio)
        
        if reg:
            self.output = nn.Linear(hideen_units, 1)
        else:
            self.output = nn.Linear(hideen_units, outputs)
            
    # Add a skip connection between the second and third layers
    def forward(self, x):
        x = self.hidden1(x)
        x = F.relu(self.bn1(x))
        x = self.dp1(x)
        skip_connection_1 = self.skip1(x)
        skip_connection_1 = self.dp_skip1(skip_connection_1)

        x = self.hidden2(x)
        x = F.relu(self.bn2(x))
        x = self.dp2(x)
        x = x + skip_connection_1
        skip_connection_2 = self.skip2(x)
        skip_connection_2 = self.dp_skip2(skip_connection_2)

        x = self.hidden3(x)
        x = F.relu(self.bn3(x))
        x = self.dp3(x)
        x = x + skip_connection_2
        

        return self.output(x)


# Set random seed
def set_random_seed(seed=0):
    """
    Set complete random seed to ensure experimental reproducibility
    
    Parameters:
    -----------
    seed : int
        Random seed value
    """
    # Set Python standard library random seed
    random.seed(seed)
    
    # Set NumPy random seed
    np.random.seed(seed)
    
    # Set PyTorch CPU random seed
    torch.manual_seed(seed)
    
    # Set PyTorch GPU random seed
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
        # Set CUDA deterministic
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.enabled = False
        
        # Set PyTorch deterministic algorithms
        torch.use_deterministic_algorithms(True, warn_only=True)
    
    # Set environment variables
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    
    # Set other environment variables that may affect randomness
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
      
      
      
# Set early stopping mechanism
class EarlyStopping(object):
    """Early stop performing

    Parameters
    ----------
    mode : str
        * 'higher': Higher metric suggests a better model
        * 'lower': Lower metric suggests a better model
    patience : int
        Number of epochs to wait before early stop
        if the metric stops getting improved
    filename : str or None
        Filename for storing the model checkpoint
    """
    def __init__(self, mode='higher', patience=10, filename=None):  # Can add tolerance
        if filename is None:
            dt = datetime.datetime.now()
            filename = '{}_early_stop_{}_{:02d}-{:02d}-{:02d}.pth'.format(
                dt.date(), dt.hour, dt.minute, dt.second)

        assert mode in ['higher', 'lower']
        self.mode = mode
        if self.mode == 'higher':
            self._check = self._check_higher  # Private variable, only accessible internally, not externally
        else:
            self._check = self._check_lower

        self.patience = patience
        self.counter = 0
        self.filename = filename
        self.best_score = None
        self.early_stop = False

    def _check_higher(self, score, prev_best_score):
        return (score > prev_best_score)

    def _check_lower(self, score, prev_best_score):
        return (score < prev_best_score)

    def step(self, score, model):
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(model)
        elif self._check(score, self.best_score):  # If current model is better, save current model
            self.best_score = score
            self.save_checkpoint(model)
            self.counter = 0
        else:
            self.counter += 1
            # print(
            #     f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop

    def save_checkpoint(self, model):
        '''Saves model when the metric on the validation set gets improved.'''
        torch.save({'model_state_dict': model.state_dict()}, self.filename)

    def load_checkpoint(self, model):
        '''Load model saved with early stopping.'''
        model.load_state_dict(torch.load(self.filename)['model_state_dict'])


# Calculate metrics
class Meter(object):
    """Track and summarize model performance on a dataset for
    (multi-label) binary classification."""
    def __init__(self, threshold):
        self.mask = []
        self.y_pred = []
        self.y_true = []
        self.threshold = threshold

    def update(self, y_pred, y_true, mask):
        """Update for the result of an iteration

        Parameters
        ----------
        y_pred : float32 tensor
            Predicted molecule labels with shape (B, T),
            B for batch size and T for the number of tasks
        y_true : float32 tensor
            Ground truth molecule labels with shape (B, T)
        mask : float32 tensor
            Mask for indicating the existence of ground
            truth labels with shape (B, T)
        """
        self.y_pred.append(y_pred.detach().cpu())
        self.y_true.append(y_true.detach().cpu())
        self.mask.append(mask.detach().cpu())
     # PR curve
    def roc_precision_recall_score(self):
        """Compute AUC_PRC for each task.
        Returns
        -------
        list of float
            rmse for all tasks
        """
        mask = torch.cat(self.mask, dim=0)
        y_pred = torch.cat(self.y_pred, dim=0)
        y_pred = torch.sigmoid(y_pred)
        y_true = torch.cat(self.y_true, dim=0)
        n_tasks = y_pred.shape[1]  # Dynamically get number of tasks
        scores = []
        for task in range(n_tasks):
            task_w = mask[:, task]
            task_y_true = y_true[:, task][task_w != 0].numpy()
            task_y_pred = y_pred[:, task][task_w != 0].numpy()
            if len(task_y_true) > 0:  # Ensure there is data
                unique_classes = np.unique(task_y_true)
                if len(unique_classes) < 2:
                    scores.append(0.0)
                else:
                    try:
                        precision, recall, _thresholds = precision_recall_curve(task_y_true, task_y_pred, pos_label=1)
                        scores.append(auc(recall, precision))
                    except ValueError as e:
                        print(f"Warning: Could not compute PRC AUC for task {task}: {e}")
                        scores.append(0.0)
            else:
                scores.append(0.0)
        return scores

    def roc_auc_score(self):
        """Compute roc-auc score for each task.

        Returns
        -------
        list of float
            roc-auc score for all tasks
        """
        mask = torch.cat(self.mask, dim=0)
        y_pred = torch.cat(self.y_pred, dim=0)
        y_true = torch.cat(self.y_true, dim=0)
        y_pred = torch.sigmoid(y_pred) 
        n_tasks = y_pred.shape[1] 
        scores = []
        for task in range(n_tasks):
            task_w = mask[:, task]
            task_y_true = y_true[:, task][task_w != 0].numpy()
            task_y_pred = y_pred[:, task][task_w != 0].numpy()
            if len(task_y_true) > 0:  # Ensure there is data
                unique_classes = np.unique(task_y_true)
                if len(unique_classes) < 2:
                    scores.append(0.5)
                else:
                    try:
                        scores.append(roc_auc_score(task_y_true, task_y_pred))
                    except ValueError as e:
                        # If error still occurs, return 0.5
                        print(f"Warning: Could not compute ROC AUC for task {task}: {e}")
                        scores.append(0.5)
            else:
                scores.append(0.0)
        return scores
    # f1 scores
    def l1_loss(self, reduction):
        """Compute l1 loss for each task.

        Returns
        -------
        list of float
            l1 loss for all tasks
        reduction : str
            * 'mean': average the metric over all labeled data points for each task
            * 'sum': sum the metric over all labeled data points for each task
        """
        mask = torch.cat(self.mask, dim=0)
        y_pred = torch.cat(self.y_pred, dim=0)
        y_true = torch.cat(self.y_true, dim=0)
        n_tasks = y_pred.shape[1]  # Dynamically get number of tasks
        scores = []
        for task in range(n_tasks):
            task_w = mask[:, task]
            task_y_true = y_true[:, task][task_w != 0]
            task_y_pred = y_pred[:, task][task_w != 0]
            if len(task_y_true) > 0:  # Ensure there is data
                scores.append(F.l1_loss(task_y_pred, task_y_true, reduction=reduction).item())
            else:
                scores.append(0.0)
        return scores

    def other(self):
        mask = torch.cat(self.mask, dim=0)
        y_pred = torch.cat(self.y_pred, dim=0)
        y_pred = torch.sigmoid(y_pred)
        y_true = torch.cat(self.y_true, dim=0)
        n_tasks = y_pred.shape[1]  # Dynamically get number of tasks

        scores = []
        for task in range(n_tasks):
            task_w = mask[:, task]
            task_y_true = y_true[:, task][task_w != 0].numpy()
            task_y_pred = y_pred[:, task][task_w != 0].numpy()
            
            if len(task_y_true) > 0:  # Ensure there is data
                task_y_pred_binary = []
                for pred_prob in task_y_pred:
                    if pred_prob > self.threshold:
                        pred = 1
                    else:
                        pred = 0
                    task_y_pred_binary.append(pred)
                
                task_y_true = task_y_true.tolist()
                scores.append(statistical(task_y_true, task_y_pred_binary))
            else:
                scores.append([0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        return scores


    def compute_metric(self, metric_name, reduction='mean'):
        """Compute metric for each task.

        Parameters
        ----------
        metric_name : str
            Name for the metric to compute.
        reduction : str
            Only comes into effect when the metric_name is l1_loss.
            * 'mean': average the metric over all labeled data points for each task
            * 'sum': sum the metric over all labeled data points for each task

        Returns
        -------
        list of float
            Metric value for each task
        """
        assert metric_name in ['roc_auc', 'l1', 'rmse', 'prc_auc', 'mae', 'r2', 'other'], \
            'Expect metric name to be "roc_auc", "l1", "rmse", "prc_auc", "mae", "r2" got {}'.format(metric_name)  # assert is used to check an expression, triggers exception when expression condition is false
        assert reduction in ['mean', 'sum']
        if metric_name == 'roc_auc':
            return self.roc_auc_score()
        if metric_name == 'l1':
            return self.l1_loss(reduction)
        if metric_name == 'prc_auc':
            return self.roc_precision_recall_score()
        if metric_name == 'other':
			      return self.other()