"""
main.py
----------------------
Main script for the two-stage fraud messaging value model.

Two-stage design
----------------
Stage 1 — Manual Review
    Transactions >= AMOUNT_THRESHOLD ranked by fraud score.
    Top N transactions undergo manual review

Stage 2 — Automated Message
    All remaining transactions with fraud_score >= PROB_THRESHOLD receive
    a text. Customer confirms or flags fraud.

Usage
-----
    python main.py

Outputs
-------
    Printed report to stdout.
    two_stage_messaging_results.csv  — full test set with routing labels
"""

from imports_and_constants import *
from data_preprocessing import *
from model import *
from metrics import *

if __name__ == "__main__":
    # Load and preprocess data, build features, and split into train/val/test sets
    print("Loading data and building model...")
    raw      = load_data(TRANSACTIONS_PATH, LABELS_PATH)
    clean    = clean_data(raw)
    df, FEATURE_COLS = build_features(clean)

    train_df, val_df, test_df = split_data(
        df, TEST_CUTOFF, TRAIN_RATIO, VAL_RATIO, COMPROMISED_ACCOUNTS
    )

    # NOTE: This comes after hyperparameter tuning via the validation set
    trainval_df = (pd.concat([train_df, val_df])
                .sort_values('transactionTime')
                .reset_index(drop=True))

    # 2. Train model on train+val, then score and route test set
    pre2, m2 = train(trainval_df[FEATURE_COLS], trainval_df['is_fraud'])

    test_df = score_test_set(pre2, m2, test_df, FEATURE_COLS)

    test_months   = ((test_df['transactionTime'].max().to_period('M') -
                    test_df['transactionTime'].min().to_period('M')).n + 1)
    stage1_budget = STAGE1_MESSAGES_PER_MONTH * test_months

    routing = route_transactions(
        test_df,
        stage1_budget    = stage1_budget
    )

    # 3. Get Accuracy Metrics
    s1 = stage1_metrics(
        routing
    )
    s2 = stage2_metrics(
        routing
    )
    combined = combined_metrics(s1, s2, test_df, test_months)
    sens_rows = sensitivity(s1, s2, test_months)

    # 4. Print out report and save off data
    config = dict(
        amount_threshold          = AMOUNT_THRESHOLD,
        stage1_messages_per_month = STAGE1_MESSAGES_PER_MONTH,
        prob_threshold            = PROB_THRESHOLD,
        cost_multiplier           = COST_MULTIPLIER,
        fp_friction_cost          = FP_FRICTION_COST,
        stage2_abandon_rate       = STAGE2_ABANDON_RATE,
        test_months               = test_months,
        n_transactions            = len(test_df),
        n_fraud                   = int(test_df['is_fraud'].sum()),
        total_fraud_val           = test_df.loc[
                                        test_df['is_fraud']==1, 'transactionAmount'
                                    ].sum(),
    )
    print_full_report(config, s1, s2, combined, sens_rows, routing)

    # Save results
    test_df['stage'] = 'clear'
    test_df.loc[routing['stage1'].index,         'stage'] = 'stage1_messaged'
    test_df.loc[routing['stage2_flagged'].index, 'stage'] = 'stage2_flagged'
    test_df['residual'] = (
        test_df['available_cash'] - test_df['transactionAmount']
    ).clip(lower=0)

    out_cols = ['eventId', 'transactionTime', 'transactionAmount',
                'available_cash', 'residual', 'fraud_score',
                'is_fraud', 'stage', 'accountNumber', 'merchantId']
    test_df[out_cols].to_csv('two_stage_messaging_results.csv', index=False)
    print(f"\n  Saved: two_stage_messaging_results.csv")
