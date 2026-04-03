"""
Functions to load data, perform feature engineering 
and split into train/val/test sets for the fraud detection pipeline.

Returns:
    load_data(transactions_path, labels_path)  →  merged DataFrame
    build_features(df)  →  DataFrame with features added
    split_data(df, test_cutoff, train_ratio, val_ratio, compromised_accounts)  →  train, val, test DataFrames
    make_preprocessor()  →  ColumnTransformer for imputation and scaling
"""
from imports_and_constants import *

def load_data(transactions_path: str,
              labels_path: str) -> pd.DataFrame:
    """Load and merge transactions with fraud labels.
    
    Parameters
    ----------
    transactions_path : str
        Path to transactions.csv
    labels_path : str
        Path to labels.csv

    Returns
    -------
    pd.DataFrame
        Merged DataFrame with fraud labels.
    """
    transaction_df = pd.read_csv(transactions_path)
    label_df = pd.read_csv(labels_path)

    df = transaction_df.merge(label_df, on='eventId', how='left')

    # Add flagged fraud column
    df['is_fraud'] = df['reportedTime'].notna().astype(int)
    return df

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Perform basic data cleaning, such as handling missing values or correcting data types.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame to clean.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame.
    """
    # Describe data
    # print("Data summary:")
    # print(df.describe(include='all'))
    # print()

    # Check df for NAs in columns and print summary
    # print("Missing values summary:")
    # print(df.isna().sum())
    # print()

    # Convert transactionTime and reportedTime to datetime
    df['transactionTime'] = pd.to_datetime(df['transactionTime'], utc=True)
    df['reportedTime'] = pd.to_datetime(df['reportedTime'], utc=True)

    return df

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Accept a merged transactions + labels DataFrame (sorted by transactionTime)
    and return it with all model features added.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns: transactionTime, transactionAmount, availableCash,
        posEntryMode, mcc, merchantCountry, merchantZip, merchantId,
        accountNumber, reportedTime.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with feature columns appended. Rows are returned sorted
        by transactionTime.
    """
    df = df.copy()
    df = df.sort_values('transactionTime').reset_index(drop=True)

    # Treat '0' merchantZip as missing (data quality issue in source system)
    df['merchantZip'] = df['merchantZip'].replace({'0': np.nan, 0: np.nan})
    df['merchantZip_missing'] = df['merchantZip'].isna().astype(int)

    # Foreign transaction: does merchant country differ from account's home country?
    # Home country = modal country for that account over the full dataset.
    account_home = df.groupby('accountNumber')['merchantCountry'].agg(
                             lambda x: x.mode().iloc[0])
    df['home_country'] = df['accountNumber'].map(account_home)
    df['is_foreign_txn'] = (df['merchantCountry'] != df['home_country']).astype(int)

    # Replace zero cash with NaN so ratios stay valid
    df['availableCash'] = df['availableCash'].replace(0, np.nan)
    df['exposure_ratio'] = df['transactionAmount'] / df['availableCash']
    df['exceeds_balance'] = (df['transactionAmount'] > df['availableCash']).astype(int)
    df['availableCash_zero'] = df['availableCash'].isna().astype(int)

    # POS/MCC features
    df['pos_risk_score'] = (df['posEntryMode'].astype(str).str.strip()
                              .map(POS_RISK_MAP).fillna(2))   # 2 = medium if unknown
    df['is_high_risk_mcc'] = df['mcc'].isin(HIGH_RISK_MCC).astype(int)

    # Get dummies for posEntryMode
    pos_dummies = pd.get_dummies(df['posEntryMode'].astype(str).str.strip(),
                                 prefix='posEntryMode')
    df = pd.concat([df, pos_dummies], axis=1)

    # New merchant: first time this account transacts at this merchant.
    df['is_new_merchant'] = (~df.duplicated(
        subset=['accountNumber', 'merchantId'], keep='first')).astype(int)

    # Merchant uniqueness: how many distinct accounts has this merchant served up to this point?
    # Excluding the current row
    df = df.sort_values('transactionTime')
    df['merchant_unique_accounts'] = df.groupby('merchantId')['is_new_merchant'].transform(
        lambda x: x.shift(1).fillna(0).cumsum()
        )
    
    # See if account or merchant has prior fraud history
    # 1 if this transaction occurs after the earliest confirmed fraud report
    # for this account
    flagged = df[df['reportedTime'].notna()][['accountNumber', 'reportedTime']]
    earliest_flag = (flagged.groupby('accountNumber')['reportedTime']
                      .min().reset_index()
                      .rename(columns={'reportedTime': 'earliest_report_time'}))
    df = df.merge(earliest_flag, on='accountNumber', how='left')
    df['previous_flagged'] = (df['transactionTime'] > df['earliest_report_time']).astype(int)
    df.drop(columns=['earliest_report_time'], inplace=True)

    # Sort by account and then time so expanding() only looks backward.
    df = df.sort_values(['accountNumber', 'transactionTime'])

    # Count of prior transactions for this account (shift(1) excludes current row)
    def count_last_24h(group):
        return group['transactionTime'].apply(
            lambda x: ((group['transactionTime'] < x) & 
                    (group['transactionTime'] >= x - pd.Timedelta(hours=24))).sum()
        )

    df['txn_count_24h'] = df.groupby('accountNumber').apply(count_last_24h).\
        reset_index(level=0, drop=True)

    # Average transaction amount for this account up to (but not including) this transaction
    df['account_avg_amount'] = (df.groupby('accountNumber')['transactionAmount']
                                  .transform(lambda x: x.expanding().median()
                                                         .shift(1)))
 
    # Amount vs. average for this account (relative to typical behavior for this account)
    df['amount_vs_avg'] = (df['transactionAmount']
                           / df['account_avg_amount'].replace(0, np.nan))
    
    
    df = df.sort_values('transactionTime').reset_index(drop=True)

    # Columns to exclude:
    cols_to_exclude = ['mcc', 'merchantCountry', 'merchantZip','reportedTime']
    df = df.drop(columns=cols_to_exclude)

    non_feature_cols = cols_to_exclude + ['accountNumber', 'transactionTime', 'is_fraud','eventId', 'merchantId']

    feature_cols = [col for col in df.columns if col not in non_feature_cols]

    return (df, feature_cols)

def smote_upsample(df: pd.DataFrame, feature_cols: list, target_col: str) -> pd.DataFrame:
    """Apply SMOTE upsampling to balance the classes in the training set.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame to upsample.
    target_col : str
        Name of the target column (e.g., 'is_fraud').

    Returns
    -------
    pd.DataFrame
        Upsampled DataFrame with balanced classes.
    """
    X = df[feature_cols]
    y = df[target_col]

    # Get rows where X is NA
    na_rows = X.isna().any(axis=1)

    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X, y)

    df_resampled = pd.DataFrame(X_resampled, columns=X.columns)
    df_resampled[target_col] = y_resampled

    return df_resampled

def split_data(df: pd.DataFrame,
               test_cutoff: str,
               train_ratio: float,
               val_ratio: float,
               compromised_accounts: list):
    """
    Produce time-ordered train / val / test splits.

    Returns
    -------
    train, val, test : pd.DataFrames
    """
    cutoff     = pd.Timestamp(test_cutoff, tz='UTC')
    test       = df[df['transactionTime'] >= cutoff].copy()
    pre_cutoff = df[df['transactionTime'] <  cutoff].copy()

    n          = len(pre_cutoff)
    val_start  = int(n * (1 - val_ratio / (train_ratio + val_ratio)))
    train      = pre_cutoff.iloc[:val_start].copy()
    val        = pre_cutoff.iloc[val_start:].copy()

    # Remove ATO-event accounts from training only
    train = train[~train['accountNumber'].isin(compromised_accounts)].copy()

    return train, val, test

def split_data_flawed(df: pd.DataFrame,
               test_cutoff: str,
               train_ratio: float,
               val_ratio: float,
               compromised_accounts: list):
    """
    Flawed version of split_data() that does not sort by time before splitting.
    This can lead to data leakage and overly optimistic validation metrics.
    Returns:
    train, val, test : pd.DataFrames
    """
    # Naively select 80% of df for training, 10% for validation, and 10% for testing, without sorting by time.
    train = df.sample(frac=train_ratio, random_state=42).copy()
    remaining = df.drop(train.index)
    val = remaining.sample(frac = 0.5, random_state=42).copy()
    test = remaining.drop(val.index).copy()

    # Remove ATO-event accounts from training only
    # train = train[~train['accountNumber'].isin(compromised_accounts)].copy()

    return train, val, test

def make_preprocessor(cols: list) -> ColumnTransformer:
    """Median imputation followed by standard scaling on all feature columns."""
    return ColumnTransformer(
        transformers=[
            ('num', Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler',  StandardScaler()),
            ]), cols)
        ],
        remainder='drop',
    )


