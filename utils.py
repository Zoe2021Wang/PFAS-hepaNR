import numpy as np
from sklearn.metrics import confusion_matrix

def get_label(df):
    label = []
    for i in range(df.shape[0]):
        if df['Hitcall'][i] == 'Inactive':
            y = 0
        else:
            y = 1
        label.append(y)
    df['y'] = label
    return df

# Define evaluation metrics
from sklearn.metrics import roc_auc_score

def statistical(prob, pred, y_true):
    c_mat = confusion_matrix(y_true, pred)
    tn, fp, fn, tp = list(c_mat.flatten())
    se = tp/(tp+fn)
    pr = tp/(tp+fp)
    sp = tn/(tn+fp)
    f1 = 2*(pr*se)/(se+pr)
    ba = (se + sp)/2
    acc = (tp+tn)/(tn+fp+fn+tp)
    mcc = (tp*tn-fp*fn)/np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)+1e-8)
    try:
        aucroc = roc_auc_score(y_true, prob)
    except Exception:
        aucroc = np.nan
    metrics = [tn, fp, fn, tp, f1, mcc, pr, se, ba, acc, aucroc]

    return metrics