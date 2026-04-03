"""
imports_and_constants.py
-------------------------
All imports and constants for the fraud detection pipeline, 
consolidated in one place for easy reference.

"""

import numpy as np
import pandas as pd

from imblearn.over_sampling import SMOTE

import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score,
                             f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

import warnings
warnings.filterwarnings('ignore')

import xgboost as xgb

# Bank thresholds and parameters, can be adjusted as appropriate
AMOUNT_THRESHOLD          = 100.0   # £ — stage 1 / stage 2 boundary
STAGE1_MESSAGES_PER_MONTH = 400     # step-up texts sent to top-scored high-value txns
PROB_THRESHOLD            = 0.5     # stage-2 auto step-up trigger
COST_MULTIPLIER           = 4.41    # Fraud value multiplier (LexisNexis 2023)
FP_FRICTION_COST          = 0.025   # interchange fee fraction lost per stage-1 FP
STAGE2_ABANDON_RATE       = 1     # P(customer misses message or abandons txn)

# Test parameters
TRANSACTIONS_PATH    = 'transactions_obf.csv'
LABELS_PATH          = 'labels_obf.csv'
ALERTS_PER_MONTH     = 400          # analyst review capacity
TRAIN_RATIO          = 0.80         # of pre-cutoff data
VAL_RATIO            = 0.10         # of pre-cutoff data; remainder is discarded
TEST_CUTOFF          = '2017-12-01' # everything from here onwards is test
COMPROMISED_ACCOUNTS = ['8b9c15ea', '463b999e', 'c5e8972f', '3ec9dda7', '1602df4e']  # Flagged accounts

# Chosen via validation-set search; locked before final test evaluation.
GBM_MODEL_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    min_samples_leaf=50,
    subsample=0.8,
    max_features='sqrt', # random feature selection for decorrelation
    random_state=42,
)


# POS entry mode → ordinal risk score
POS_RISK_MAP = {
    '5':  0,    # EMV Chip & PIN          — low risk
    '7':  0,    # RFID / Contactless      — low risk
    '90': 2,    # Full magnetic stripe    — medium risk
    '2':  2,    # Partial magnetic stripe — medium risk
    '91': 2,    # Partial chip read       — medium risk
    '81': 3,    # E-commerce              — medium-high risk
    '1':  4,    # Manual key entry        — high risk
    '80': 4,    # Chip fallback to stripe — high risk
    '0':  4,    # Unknown entry mode      — high risk
}

# MCC codes associated with high-fraud merchant categories
# (cash-equivalent services, gambling, money transfer)
HIGH_RISK_MCC = [6010, 6011, 6050, 6051, 7995, 6538, 6540]
