import json
import pickle
import pandas as pd
import numpy as np

from tqdm import tqdm
from multiprocessing import Pool, cpu_count


def flatten_lags_to_row(lag_df, target_invoice_id, target_delta_max):
    """
    Flatten a DataFrame with 2 lag rows into a single row with indexed features and ratios.
    
    Parameters:
    -----------
    lag_df : DataFrame
        DataFrame with 2 rows (lag_1 and lag_2 features)
    target_invoice_id : str
        The invoice_id of the target row
    target_delta_max : float
        The actual delta_max to predict
        
    Returns:
    --------
    dict : Flattened row with all features
    """
    if len(lag_df) != 2:
        return None
    
    # Base feature columns to flatten
    feature_cols = ['delta_size', 'delta_mean', 'delta_median', 'delta_min', 'delta_max', 
                    'delta_std', 'face_value_sum', 'rows_created_before_settled_after', 
                    'face_value_overlapping']
    
    row = {
        'target_invoice_id': target_invoice_id,
        'target_delta_max': target_delta_max,
        'buyer_tax_id': lag_df.iloc[0]['buyer_tax_id']
    }
    
    # Add indexed features (lag_1 = most recent, lag_2 = second most recent)
    for col in feature_cols:
        row[f'{col}_1'] = lag_df.iloc[1][col]  # Most recent (last row)
        row[f'{col}_2'] = lag_df.iloc[0][col]  # Second most recent (first row)
        
        # Create ratio features (1 / 2) - avoid division by zero
        denominator = lag_df.iloc[0][col] if pd.notna(lag_df.iloc[0][col]) else 1e-6
        if denominator == 0:
            denominator = 1e-6
        row[f'{col}_ratio_1_2'] = lag_df.iloc[1][col] / denominator if pd.notna(lag_df.iloc[1][col]) else 0
        
        # Create difference features (1 - 2)
        row[f'{col}_diff_1_2'] = (lag_df.iloc[1][col] - lag_df.iloc[0][col]) if (pd.notna(lag_df.iloc[1][col]) and pd.notna(lag_df.iloc[0][col])) else 0
    
    # Add time features
    row['days_since_settled_1'] = (lag_df.iloc[1]['settled_at'] - lag_df.iloc[0]['settled_at']).days
    row['days_since_created_1'] = (lag_df.iloc[1]['created_at'] - lag_df.iloc[0]['created_at']).days
    
    return row

def create_flat_dataset_for_buyers_batch(buyer_targets, history_df):
    """
    Process multiple buyers in a single function call (reduces overhead).
    
    Parameters:
    -----------
    buyer_targets : DataFrame
        Rows that are targets (dfm) for the given buyer
    history_df : DataFrame
        All historical rows (dfg)
        
    Returns:
    --------
    DataFrame with flattened features for all buyers in batch
    """
    all_flat_rows = []
    

    for _, target_row in buyer_targets.iterrows():
        # Filter history: settled_at < target's created_at
        _df = history_df.copy()
        _df = _df[_df['settled_at'] < target_row['created_at']]
        _df = _df.tail(2)
        
        # Filter history: created_at < target's created_at (for overlap features)
        _dff = history_df.copy()
        _dff = _dff[_dff['created_at'] < target_row['created_at']]
        _dff = _dff.tail(2)[['rows_created_before_settled_after', 'face_value_overlapping']]
        
        if len(_df) == 2 and len(_dff) == 2:
            # Concatenate the features
            _df = pd.concat([
                _df[['invoice_id', 'buyer_tax_id', 'due_date', 'created_at', 'settled_at',
                        'delta_size', 'delta_mean', 'delta_median', 'delta_min', 'delta_max',
                        'delta_std', 'face_value_sum']].reset_index(drop=True),
                _dff.reset_index(drop=True)
            ], axis=1)
            
            # Flatten to single row
            flat_row = flatten_lags_to_row(_df, 
                                            target_row['invoice_id'] +
                                                '_' + target_row['buyer_tax_id'] 
                                                + '_' + target_row['due_date'].strftime('%Y-%m-%d') 
                                                + '_' + target_row['settled_at'].strftime('%Y-%m-%d'),
                                                target_row['delta_max'])
            
            if flat_row:
                all_flat_rows.append(flat_row)
    
    return pd.DataFrame(all_flat_rows) if all_flat_rows else pd.DataFrame()


def predict_client(event, context):
    payload = event['body']
    payload = json.loads(payload)

    df = pd.DataFrame(payload['data'])

    # The data received will already be preprocessed, since it's production grade live data.

    dfg = df.groupby(['invoice_id', 'buyer_tax_id', 'due_date', 'created_at', 'settled_at']).agg(
    delta_size=('delta', 'size'),
    delta_mean=('delta', 'mean'),
    delta_median=('delta', 'median'),
    delta_min=('delta', 'min'),
    delta_max=('delta', 'max'),
    delta_std=('delta', 'std'),
    face_value_sum=('face_value', 'sum')
    ).reset_index()

    # Count occurrences per buyer_tax_id
    buyer_counts = dfg['buyer_tax_id'].value_counts()

    # Keep only buyer_tax_id with more than 1 row
    buyers_to_keep = buyer_counts[buyer_counts > 1].index

    # Filter dfg
    dfg = dfg[dfg['buyer_tax_id'].isin(buyers_to_keep)].sort_values(['buyer_tax_id', 'created_at', 'settled_at'])

    # Self-join to compare each row with others from same buyer
    dfg['row_id'] = range(len(dfg))

    count_df = dfg.merge(
        dfg[['buyer_tax_id', 'created_at', 'settled_at', 'face_value_sum', 'row_id']], 
        on='buyer_tax_id', 
        suffixes=('', '_other')
    )

    # Filter: created before/same, settled after, different row
    count_df = count_df[
        (count_df['created_at_other'] <= count_df['created_at']) & 
        (count_df['settled_at_other'] > count_df['created_at']) &
        (count_df['row_id'] != count_df['row_id_other'])
    ]

    # Count and sum per original row
    agg_results = count_df.groupby('row_id').agg({
        'row_id': 'size',
        'face_value_sum_other': 'sum'
    }).rename(columns={'row_id': 'rows_created_before_settled_after', 'face_value_sum_other': 'face_value_overlapping'})

    dfg['rows_created_before_settled_after'] = agg_results['rows_created_before_settled_after'].reindex(dfg['row_id'], fill_value=0).values
    dfg['face_value_overlapping'] = agg_results['face_value_overlapping'].reindex(dfg['row_id'], fill_value=0).values

    dfg = dfg.drop(columns=['row_id'])

    # OPTIMIZED VERSION: Much faster using vectorized operations

    dfg = dfg.sort_values(['buyer_tax_id', 'created_at']).reset_index(drop=True)

    # Create temporary index for merging
    dfg['temp_idx'] = dfg.index

    # Self merge on buyer_tax_id to compare all pairs
    merged = dfg[['temp_idx', 'buyer_tax_id', 'created_at', 'settled_at']].merge(
        dfg[['buyer_tax_id', 'settled_at']],
        on='buyer_tax_id',
        suffixes=('', '_other')
    )

    # Filter: settled_at_other < created_at (settled before this row was created)
    valid_pairs = merged[merged['settled_at_other'] < merged['created_at']]

    # Count per original row
    counts = valid_pairs.groupby('temp_idx').size()

    # Map back to dfg
    dfg['rows_settled_before_created'] = dfg['temp_idx'].map(counts).fillna(0).astype(int)

    # Filter and clean up
    dfm = dfg[dfg['rows_settled_before_created'] >= 2].drop(columns=['temp_idx', 'rows_settled_before_created'])

    flat_df = create_flat_dataset_for_buyers_batch(dfm, dfg)

    # Load the regression model
    with open('lgbm_model.pkl', 'rb') as f:
        lgbm_model = pickle.load(f)

    with open('lr_model.pkl', 'rb') as f:
        lr_model = pickle.load(f)

    with open('binning_table.pkl', 'rb') as f:
        df_woe = pickle.load(f)

    flat_df['delta_days'] = lgbm_model.predict(flat_df[lgbm_model.feature_name_])
    flat_df['predicted_settled_at'] = (flat_df['due_date'] + pd.to_timedelta(flat_df['delta_days'].round().astype(int), unit='D')).dt.strftime('%Y-%m-%d')

    for i in df_woe.summary().names:
        if i not in flat_df.columns:
            flat_df[i] = np.nan

    flat_bin = -df_woe.transform(flat_df, metric='woe', metric_special=0, metric_missing=0, show_digits=2, check_input=False)
    flat_df['lr_prob'] = lr_model.predict(flat_bin[lr_model.feature_names_in_])

    return {
            "statusCode": 200,
            "headers": {
                "Content-Type": "application/json",
            },
            "body": json.dumps(flat_df.to_dict(orient='records')),
        }





