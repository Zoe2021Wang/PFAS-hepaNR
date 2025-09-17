import pandas as pd
import numpy as np
from mordred import Calculator, descriptors
from rdkit import *
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
import sklearn.preprocessing as sp

from rdkit.Chem.AtomPairs import Torsions
from sklearn.model_selection import  StratifiedKFold,KFold
import warnings
warnings.filterwarnings("ignore")

targets = ['ERa', 'PXR', 'Nrf2', 'PPARg', 'PPARa']

skf = StratifiedKFold(n_splits = 5, shuffle = True, random_state=2024)




def data_split(df):
    cates = []
    for i in range(df.shape[0]):
        if df['PFAS'][i] == 1:
            cate = 1
        elif df['PFAS_like'][i] == 1:
            cate = 2
        else:
            cate = 3
        cates.append(cate)
    df['cates'] = cates
    PFAS = df[df['cates'] == 1]
    PFAS_like = df[df['cates'] == 2]
    other = df[df['cates'] == 3]
    PFAS_like = PFAS_like.reset_index(drop=True)
    other = other.reset_index(drop=True)
    PFAS['Split'] = 0 
    PFAS_like['Split'] = 0 
    other['Split'] = 0 
    c = 0
    for train_index, test_index in skf.split(PFAS,PFAS['Hitcall']):
        for i in test_index:
            PFAS.loc[i,'Split'] = c
        c = c+1   
    c = 0
    for train_index, test_index in skf.split(PFAS_like,PFAS_like['Hitcall']):
        for i in test_index:
            PFAS_like.loc[i,'Split'] = c
        c = c+1   
    c = 0
    for train_index, test_index in skf.split(other,other['Hitcall']):
        for i in test_index:
            other.loc[i,'Split'] = c
        c = c+1
        
    m = pd.concat([PFAS,PFAS_like])
    total = pd.concat([m,other])
    total = total.reset_index(drop=True)
    return total

def category(n):
    # PFAS_like substances
    cf3_pattern = Chem.MolFromSmarts("[C](F)(F)F")  # CF3
    cf2_pattern = Chem.MolFromSmarts("[C](F)(F)[!H&!Cl&!Br&!I]")  # CF2, ensure not connected to H/Cl/Br/I
    patt1 = Chem.MolFromSmarts('C')
    patt2 = Chem.MolFromSmarts('c')
    smiles_ls = n.stan_smiles.values
    flags_ls = n['flag'].values
    
    # Inorganic substances
    Inorganic = []
    for i in range(n.shape[0]):
        if (smiles_ls[i] != 0) & (flags_ls[i] != 0):
            mol = Chem.MolFromSmiles(smiles_ls[i])
            if mol.HasSubstructMatch(patt1) or mol.HasSubstructMatch(patt2):
                flag = 1
            else:
                flag = 0
        else:
            flag = 0
        Inorganic.append(flag)    

    
    # PFAS_LIKE substances
    PFAS_like = []
    for i in range(n.shape[0]):
        if (smiles_ls[i] != 0) & (flags_ls[i] != 0):
            mol = Chem.MolFromSmiles(smiles_ls[i])
            if mol.HasSubstructMatch(cf3_pattern)or mol.HasSubstructMatch(cf2_pattern):
                flag = 1
            else:
                flag = 0
        else:
            flag = 0
        PFAS_like.append(flag)
        
    # PFAS substances
    PFAS = []
    for i in range(n.shape[0]):
        if (smiles_ls[i] != 0) & (flags_ls[i] != 0):
            mol = Chem.MolFromSmiles(smiles_ls[i])
            pat_c = Chem.MolFromSmarts("[#9]")
            num_F = len(mol.GetSubstructMatches(pat_c))
            n_atom = mol.GetNumAtoms()
            ratio = num_F/n_atom
            if ratio > 0.3:
                pfas = 1          
            else:
                pfas = 0
        else:
            pfas = 0
        PFAS.append(pfas)       
        
    n['inorganic'] = Inorganic
    n['PFAS_like'] = PFAS_like
    n['PFAS'] = PFAS
    n = n.query('inorganic == 1')
    n = n.query('flag == 1')    
    
    return n