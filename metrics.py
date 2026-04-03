"""
metrics.py
--------
Metrics calculation functions for the fraud detection pipeline.
Specified to stage

Returns:
    score_test_set(preprocessor, model, test_df, feature_cols) → test_df with fraud scores
    route_transactions(test_df, amount_threshold, stage1_budget, prob_threshold) → dict of routed DataFrames
    stage1_metrics(routing, cost_multiplier, fp_friction_cost) → dict of Stage 1 metrics
    stage2_metrics(routing, fp_friction_cost, stage2_abandon_rate) → dict of Stage 2 metrics
    combined_metrics(s1, s2, test_df, test_months) → dict of combined summary metrics
    sensitivity(s1, s2, test_months, weights) → list of dicts for sensitivity analysis
    print_config(config) → prints model configuration block
    print_stage1(s1, config) → prints Stage 1 metrics
    print_stage2(s2, config) → prints Stage 2 metrics
    print_combined(combined) → prints combined summary
    print_sensitivity(rows) → prints sensitivity table over Stage 2 residual weights
    print_full_report(config, s1, s2, combined, sens_rows) → prints complete report
"""
from imports_and_constants import *


def score_test_set(preprocessor,
                   model,
                   test_df: pd.DataFrame,
                   feature_cols: list) -> pd.DataFrame:
    """
    Add fraud_score and available_cash columns to test_df.

    Parameters
    ----------
    preprocessor  : fitted ColumnTransformer from model.train()
    model         : fitted GradientBoostingClassifier from model.train()
    test_df       : pd.DataFrame — must contain feature_cols + availableCash
    feature_cols  : list of feature column names

    Returns
    -------
    pd.DataFrame — copy of test_df with two new columns:
        fraud_score    : model probability of fraud (0–1)
        available_cash : availableCash with NaN filled to 0
    """
    df = test_df.copy().reset_index(drop=True)
    X  = preprocessor.transform(df[feature_cols])
    df['fraud_score']    = model.predict_proba(X)[:, 1]
    df['available_cash'] = df['availableCash'].fillna(0)
    return df


def route_transactions(test_df: pd.DataFrame,
                       stage1_budget: int) -> dict:
    """
    Partition test_df into four groups:

        stage1         — above-threshold, top-scored
        stage1_miss    — above-threshold, not in budget (auto-cleared)
        stage2_flagged — below-threshold OR stage1_miss, score ≥ prob_threshold
                         → sent a step-up message after transaction clears
        stage2_missed  — everything else, no intervention

    Parameters
    ----------
    test_df          : scored DataFrame from score_test_set()
    amount_threshold : £ boundary between Stage 1 and Stage 2 pools
    stage1_budget    : total number of Stage 1 messages to send
    prob_threshold   : minimum fraud score to trigger a Stage 2 message

    Returns
    -------
    dict with keys: stage1, stage1_miss, stage2_pool,
                    stage2_flagged, stage2_missed
    """
    above = test_df[test_df['transactionAmount'] >= AMOUNT_THRESHOLD].copy()
    below = test_df[test_df['transactionAmount'] <  AMOUNT_THRESHOLD].copy()

    n_stage1    = min(stage1_budget, len(above))
    top_idx     = above['fraud_score'].nlargest(n_stage1).index
    stage1      = above.loc[top_idx].copy()
    stage1_miss = above.drop(top_idx).copy()

    stage2_pool = pd.concat([below, stage1_miss]).copy()
    stage2_pool['residual'] = (
        stage2_pool['available_cash'] - stage2_pool['transactionAmount']
    ).clip(lower=0)

    stage2_flagged = stage2_pool[stage2_pool['fraud_score'] >= PROB_THRESHOLD].copy()
    stage2_missed  = stage2_pool[stage2_pool['fraud_score'] <  PROB_THRESHOLD].copy()

    return dict(
        above          = above,
        stage1         = stage1,
        stage1_miss    = stage1_miss,
        stage2_pool    = stage2_pool,
        stage2_flagged = stage2_flagged,
        stage2_missed  = stage2_missed,
        n_stage1       = n_stage1,
    )


def stage1_metrics(routing: dict) -> dict:
    """
    Compute Stage 1 financial metrics.

    Stage 1: top-scored above-threshold transactions receive a manual review.
    - True positives : fraud blocked before completion
                       value = transaction amount × cost_multiplier
    - False positives: legitimate transaction verified by customer
                       cost  = transaction amount × interchange fee (fp_friction_cost)

    Parameters
    ----------
    routing          : dict from route_transactions()
    cost_multiplier  : true cost per £1 of fraud (e.g. 4.41 for EMEA)
    fp_friction_cost : interchange fee rate (e.g. 0.025 for 2.5%)

    Returns
    -------
    dict with keys: tp, fp, tp_val, fp_val, gross, fp_cost, net,
                    precision, recall (of total fraud in test_df),
                    n_reviewed, pool_size, pool_fraud_rate
    """
    s1      = routing['stage1']
    above   = routing['above']

    tp      = int(s1['is_fraud'].sum())
    fp      = int((s1['is_fraud'] == 0).sum())
    tp_val  = s1.loc[s1['is_fraud'] == 1, 'transactionAmount'].sum()
    fp_val  = s1.loc[s1['is_fraud'] == 0, 'transactionAmount'].sum()
    gross   = tp_val * COST_MULTIPLIER
    fp_cost = fp_val * FP_FRICTION_COST
    net     = gross - fp_cost

    n_reviewed = routing['n_stage1']
    precision  = tp / n_reviewed if n_reviewed > 0 else 0.0

    return dict(
        tp=tp, fp=fp,
        tp_val=tp_val, fp_val=fp_val,
        gross=gross, fp_cost=fp_cost, net=net,
        precision=precision,
        n_reviewed=n_reviewed,
        pool_size=len(above),
        pool_fraud=int(above['is_fraud'].sum()),
        pool_fraud_rate=above['is_fraud'].mean(),
    )


def stage2_metrics(routing: dict) -> dict:
    """
    Compute Stage 2 financial metrics.

    Stage 2: transactions scoring above prob_threshold receive a step-up text
    after they clear. If the customer confirms fraud, the account is frozen.

    - True positives : account frozen
    - False positives: customer receives an unnecessary text
                       cost  = txn_amount × interchange × P(customer abandons)

    Parameters
    ----------
    routing              : dict from route_transactions()
    fp_friction_cost     : interchange fee rate (same as stage 1)
    stage2_abandon_rate  : P(customer misses message or switches card)

    Returns
    -------
    dict with keys: tp, fp, tp_residual, fp_txn_val, fp_cost, net,
                    precision, pool_size, pool_fraud,
                    undetected_count, undetected_val, undetected_residual
    """
    s2f     = routing['stage2_flagged']
    s2m     = routing['stage2_missed']
    pool    = routing['stage2_pool']

    tp          = int((s2f['is_fraud'] == 1).sum())
    fp          = int((s2f['is_fraud'] == 0).sum())
    tp_residual = s2f.loc[s2f['is_fraud'] == 1, 'transactionAmount'].sum() * COST_MULTIPLIER
    fp_txn_val  = s2f.loc[s2f['is_fraud'] == 0, 'transactionAmount'].sum()
    fp_cost     = fp_txn_val * FP_FRICTION_COST * STAGE2_ABANDON_RATE
    net         = tp_residual - fp_cost

    undetected = s2m[s2m['is_fraud'] == 1]

    precision = tp / len(s2f) if len(s2f) > 0 else 0.0
    recall = tp / (tp + len(undetected)) if (tp + len(undetected)) > 0 else 0.0

    return dict(
        tp=tp, fp=fp,
        tp_residual=tp_residual,
        fp_txn_val=fp_txn_val, fp_cost=fp_cost, net=net,
        recall=recall,
        precision=precision,
        n_flagged=len(s2f),
        pool_size=len(pool),
        stage_2_pool = pool,
        pool_fraud=int(pool['is_fraud'].sum()),
        below_count=len(routing['stage2_pool'][
            routing['stage2_pool'].index.isin(
                routing['stage2_pool'].index[:len(routing['stage2_pool'])])
        ]),
        undetected_count=len(undetected),
        undetected_val=undetected['transactionAmount'].sum(),
        undetected_residual=undetected['residual'].sum(),
    )


def combined_metrics(s1: dict,
                     s2: dict,
                     test_df: pd.DataFrame,
                     test_months: int) -> dict:
    """
    Combine Stage 1 and Stage 2 metrics into a single summary.

    Parameters
    ----------
    s1          : dict from stage1_metrics()
    s2          : dict from stage2_metrics()
    test_df     : scored test DataFrame (used for total fraud count)
    test_months : number of months in the test window

    Returns
    -------
    dict with keys: total_benefit, benefit_per_month,
                    total_messages, messages_per_month,
                    total_fp, fp_per_month,
                    total_tp, total_recall,
                    s1_net, s2_net, test_months
    """
    total_fraud    = int(test_df['is_fraud'].sum())
    total_tp       = s1['tp'] + s2['tp']
    total_fp       = s1['fp'] + s2['fp']
    total_messages = s1['n_reviewed'] + s2['n_flagged']
    total_benefit  = s1['net'] + s2['net']

    return dict(
        total_benefit      = total_benefit,
        benefit_per_month  = total_benefit / test_months,
        total_messages     = total_messages,
        messages_per_month = total_messages / test_months,
        total_fp           = total_fp,
        fp_per_month       = total_fp / test_months,
        total_tp           = total_tp,
        total_recall       = total_tp / total_fraud,
        total_precision    = total_tp / total_messages,
        total_fraud        = total_fraud,
        s1_net             = s1['net'],
        s2_net             = s2['net'],
        s1_net_per_month   = s1['net'] / test_months,
        s2_net_per_month   = s2['net'] / test_months,
        test_months        = test_months,
    )


def sensitivity(s1: dict,
                s2: dict,
                test_months: int,
                probs: list = None) -> list:
    """
    Compute total monthly benefit across a range of Stage 2 residual weights.

    A residual weight of 1.0 assumes the fraudster drains the full remaining
    balance (upper bound, appropriate for ATO-style fraud). A weight of 0.0
    gives Stage 1 value only (lower bound). Intermediate values reflect partial
    exposure for one-off CNP fraud.

    Parameters
    ----------
    s1          : dict from stage1_metrics()
    s2          : dict from stage2_metrics()
    test_months : number of months in the test window
    weights     : list of floats in [0, 1]; defaults to [0, 0.25, 0.5, 0.75, 1.0]

    Returns
    -------
    list of dicts, each with keys:
        weight, s2_gross, s2_fp_cost, s2_net, total_per_month
    """
    if probs is None:
        probs = [0,0.25,0.5,0.75,0.95]

    rows = []
    for p in probs:
        s2_pool = s2['stage_2_pool']
        s2_flagged = s2_pool[s2_pool['fraud_score'] >= p]
        tp_value = s2_flagged.loc[s2_flagged['is_fraud'] == 1, 'transactionAmount'].sum() * COST_MULTIPLIER
        fp_txn_val  = s2_flagged.loc[s2_flagged['is_fraud'] == 0, 'transactionAmount'].sum()
        fp_cost     = fp_txn_val * FP_FRICTION_COST * STAGE2_ABANDON_RATE
        net         = tp_value - fp_cost

        s2_per_month = net / test_months
        total_mo = (s1['net'] + net) / test_months
        rows.append(dict(
            prob        = p,
            s2_gross      = tp_value,
            s2_fp_cost    = fp_txn_val,
            s2_net        = net,
            s2_per_month   = s2_per_month,
            total_per_month = total_mo,
        ))
    return rows


def sep(char: str = '=', w: int = 62):
    print(char * w)


def print_config(config: dict):
    """Print model configuration block."""
    sep()
    print("TWO STAGE MODEL")
    sep()
    print(f"  Amount threshold:          £{config['amount_threshold']:.0f}")
    print(f"  Stage 1 messages/month:    {config['stage1_messages_per_month']:,}")
    print(f"  Stage 2 prob threshold:    {config['prob_threshold']}")
    print(f"  Cost multiplier (EMEA):    {config['cost_multiplier']}×")
    print(f"  FP friction (interchange): {config['fp_friction_cost']*100:.1f}%")
    print(f"  Stage 2 abandon rate:      {config['stage2_abandon_rate']*100:.0f}%")
    print(f"  Test window:               {config['test_months']} months")
    print(f"\n  Total transactions:        {config['n_transactions']:,}")
    print(f"  Total fraud cases:         {config['n_fraud']}")


def print_stage1(s1: dict, config: dict):
    """Print Stage 1 metrics."""
    sep()
    print("STAGE 1 — Manual review up to capacity")
    sep()
    print(f"  Eligible transactions:   {s1['pool_size']:,} txns "
          f"≥ £{config['amount_threshold']:.0f}  "
          f"({s1['pool_fraud']} fraud, {s1['pool_fraud_rate']*100:.2f}% fraud rate)")
    print(f"  Messages sent:   {s1['n_reviewed']:,}  "
          f"({config['stage1_messages_per_month']:,}/month)")
    print()
    print(f"  True Positives:  {s1['tp']}   fraudulent txns blocked")
    print(f"  False Positives: {s1['fp']:,}  legit txns")
    # print(f"  Precision:       {s1['precision']:.2%}")
    # print(f"  Recall:          {s1['tp']/config['n_fraud']:.1%}  ")
    print()
    print(f"  Fraud value blocked:       £{s1['tp_val']:>10,.2f}")
    print(f"  Gross prevented "
          f"(×{config['cost_multiplier']}):   £{s1['gross']:>10,.2f}")
    print(f"  FP cost "
          f"(×{config['fp_friction_cost']*100:.1f}%):           "
          f"−£{s1['fp_cost']:>9,.2f}")
    print(f"  NET Stage 1 value:      £{s1['net']:>10,.2f} (£{s1['net']/config['test_months']:>10,.2f} / month)")


def print_stage2(s2: dict, config: dict, routing: dict):
    """Print Stage 2 metrics."""
    sep()
    print("STAGE 2 — Step-up text for suspicious low-value transactions")
    sep()

    below      = routing['stage2_pool'][
        routing['stage2_pool'].index.isin(
            routing['stage2_pool'].index)
    ]
    stage1_miss = routing['stage1_miss']
    below_only  = routing['stage2_pool'][
        routing['stage2_pool']['transactionAmount'] < config['amount_threshold']
    ]

    print(f"  Pool:            {s2['pool_size']:,} txns  "
          f"({s2['pool_fraud']} fraud cases)")
    print(f"    Below £{config['amount_threshold']:.0f}:     "
          f"{len(below_only):,}  ({below_only['is_fraud'].sum()} fraud)")
    print(f"    Above £{config['amount_threshold']:.0f}, not in Stage 1 budget: "
          f"{len(stage1_miss):,}  ({stage1_miss['is_fraud'].sum()} fraud)")
    print()
    print(f"  Flagged (prob ≥ {config['prob_threshold']}):  "
          f"{s2['n_flagged']:,}  "
          f"({s2['n_flagged']//config['test_months']:,}/month)")
    print(f"  True Positives:  {s2['tp']} fraud accounts frozen")
    print(f"  False Positives: {s2['fp']:,}  "
          f"({s2['fp']//config['test_months']:,}/month)")
    # print(f"  Precision:       {s2['precision']:.2%}")
    # print(f"  Recall:       {s2['recall']:.2%}")

    print()

    avg_fp_txn = s2['fp_txn_val'] / s2['fp'] if s2['fp'] > 0 else 0
    print(f"  Residual balance protected: £{s2['tp_residual']:>10,.2f}")
    print(f"  FP cost ({s2['fp']} × £{avg_fp_txn:.2f} avg "
          f"× {config['fp_friction_cost']*100:.1f}% "
          f"× {config['stage2_abandon_rate']*100:.0f}% abandon):")
    print(f"                              −£{s2['fp_cost']:>9,.2f}")
    print(f"  NET Stage 2:                £{s2['net']:>10,.2f}")
    print(f"                              "
          f"£{s2['net']/config['test_months']:>10,.2f} / month")
    print(f"  (Note: this residual is upper bound — assumes fraudster drains "
          f"full remaining balance)")


def print_combined(combined: dict):
    """Print combined summary."""
    sep()
    print("COMBINED SUMMARY")
    sep()
    print(f"  Total transactions reviewed/flagged:       {combined['total_messages']:,}  "
          f"({combined['messages_per_month']:,.0f}/month)")
    print()
    print(f"  Fraud cases actioned:      {combined['total_tp']}  "
          f"of {combined['total_fraud']}  "
          f"({combined['total_recall']:.1%} recall)")
    # print(f"  False positives:     {combined['total_fp']:,.0f}  "
    #       f"of {combined['total_fraud']}  "
    #       f"({combined['total_precision']:.1%} precision)")
    print()
    print(f"  Stage 1 net value:         £{combined['s1_net']:>10,.2f}  "
          f"(£{combined['s1_net_per_month']:,.2f}/month)")
    print(f"  Stage 2 net value:         £{combined['s2_net']:>10,.2f}  "
          f"(£{combined['s2_net_per_month']:,.2f}/month)")
    print(f"  ── TOTAL BENEFIT:          £{combined['total_benefit']:>10,.2f}  "
          f"(£{combined['benefit_per_month']:,.2f}/month)")


def print_sensitivity(rows: list):
    """Print sensitivity table for Stage 2 residual savings."""
    sep()
    print("Stage 2 Residual Value Sensitivity (probability threshold to send message)")
    sep()
    print(f"  {'Probability':>8} "
          f"{'Stage 2 net/month':>10}  {'Total/month':>12}")
    print(f"  {'-'*60}")
    for r in rows:
        note = ""
        print(f"  {r['prob']*100:>7.0f}%  "
              f"£{r['s2_per_month']:>8,.2f}  "
              f"£{r['total_per_month']:>10,.2f}/mo{note}")


def print_full_report(config: dict,
                      s1: dict,
                      s2: dict,
                      combined: dict,
                      sens_rows: list,
                      routing: dict):
    """Print the complete two-stage business value report."""
    print_config(config)
    print_stage1(s1, config)
    print_stage2(s2, config, routing)
    print_combined(combined)
    print_sensitivity(sens_rows)


def print_feature_importance(imp: pd.Series):
    sep()
    print("FEATURE IMPORTANCE (top 10)")
    sep()
    max_imp = imp.max()
    for feat, val in imp.items():
        bar = '█' * int(val / max_imp * 40)
        print(f"  {feat:<35} {val:.4f}  {bar}")
