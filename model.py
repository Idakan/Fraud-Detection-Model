"""
model.py
--------
Model training, evaluation, and persistence functions for the fraud detection pipeline.

Returns:
    train(X_train_df, y_train)  →  fitted (preprocessor, model) tuple
    evaluate(preprocessor, model, X_test_df, y_test, amounts, budget)  →  metrics dict
"""

from imports_and_constants import *
from data_preprocessing import *

def train(X_train_df, y_train) -> tuple:
    """
    Fit preprocessor and model on training data.

    Class imbalance is handled via balanced sample weights passed to
    GradientBoostingClassifier.fit() — equivalent in effect to upsampling the
    minority class but without duplicating rows or introducing synthetic noise.

    Parameters
    ----------
    X_train_df : pd.DataFrame  — training features (FEATURE_COLS columns)
    y_train    : pd.Series     — binary fraud labels (0/1)

    Returns
    -------
    preprocessor : fitted ColumnTransformer
    model        : fitted GradientBoostingClassifier
    """
    preprocessor = make_preprocessor(cols=X_train_df.columns)
    X_proc       = preprocessor.fit_transform(X_train_df)

    sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)

    model = GradientBoostingClassifier(**GBM_MODEL_PARAMS)
    model.fit(X_proc, y_train, sample_weight=sample_weights)

    return preprocessor, model


def evaluate(preprocessor,
             model,
             X_test_df: pd.DataFrame,
             y_test: pd.Series,
             amounts: np.ndarray,
             budget: int) -> dict:
    """
    Score the test set and compute two sets of metrics:

    1. Operational (top-N) — top `budget` transactions ranked by fraud score.
       This mirrors real deployment: analysts review the highest-scoring N
       transactions each month.

    2. Default threshold (0.5) — sklearn predict() output.
       Included for completeness; less meaningful at a 0.74% fraud base rate
       because the model rarely crosses 0.5.

    Parameters
    ----------
    preprocessor : fitted ColumnTransformer from train()
    model        : fitted GradientBoostingClassifier from train()
    X_test_df    : pd.DataFrame   — test features
    y_test       : pd.Series      — true fraud labels
    amounts      : np.ndarray     — transaction amounts (same order as X_test_df)
    budget       : int            — number of alerts the analyst team can review

    Returns
    -------
    dict with keys: roc_auc, pr_auc, pr_lift,
                    tp, fp, fn, tn, recall, precision, f1,
                    val_caught, val_total, val_capture_pct,
                    tp0, fp0, fn0, tn0, prec0, recall0, f1_0, accuracy
    """
    X_proc = preprocessor.transform(X_test_df)
    scores = model.predict_proba(X_proc)[:, 1]
    y_pred = model.predict(X_proc)
    y_arr  = y_test.values

    # Various ranking and threshold metrics
    roc_auc = roc_auc_score(y_test, scores)
    pr_auc  = average_precision_score(y_test, scores)
    pr_lift = pr_auc / y_test.mean()

    # Top-N metrics
    top     = np.argsort(scores)[::-1][:budget]
    tp      = int(y_arr[top].sum())
    fp      = budget - tp
    fn      = int(y_arr.sum()) - tp
    tn      = int((1 - y_arr).sum()) - fp

    recall    = tp / int(y_arr.sum())
    precision = tp / budget
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)

    val_total   = amounts[y_arr == 1].sum()
    val_caught  = amounts[top][y_arr[top] == 1].sum()
    val_capture = val_caught / val_total * 100

    # Default 0.5 threshold metrics
    tp0  = int(((y_pred == 1) & (y_arr == 1)).sum())
    fp0  = int(((y_pred == 1) & (y_arr == 0)).sum())
    fn0  = int(((y_pred == 0) & (y_arr == 1)).sum())
    tn0  = int(((y_pred == 0) & (y_arr == 0)).sum())
    p0   = precision_score(y_test, y_pred, zero_division=0)
    r0   = recall_score(y_test, y_pred, zero_division=0)
    f0   = f1_score(y_test, y_pred, zero_division=0)
    acc  = accuracy_score(y_test, y_pred)

    return dict(
        # ranking
        roc_auc=roc_auc, pr_auc=pr_auc, pr_lift=pr_lift,
        # operational top-N
        tp=tp, fp=fp, fn=fn, tn=tn,
        recall=recall, precision=precision, f1=f1,
        val_caught=val_caught, val_total=val_total, val_capture_pct=val_capture,
        budget=budget, total_fraud=int(y_arr.sum()),
        # default 0.5 threshold
        tp0=tp0, fp0=fp0, fn0=fn0, tn0=tn0,
        prec0=p0, recall0=r0, f1_0=f0, accuracy=acc,
    )


def feature_importance(model,
                       features,
                       top_n: int = 10) -> pd.Series:
    """
    Return a Series of feature importances starting with the most important ones.

    Parameters
    ----------
    model : fitted GradientBoostingClassifier
    top_n : number of features to return (default 10)
    """
    return (pd.Series(model.feature_importances_, index=features)
              .sort_values(ascending=False)
              .head(top_n))
