import pandas as pd

def unify_rate_series(df, transitions):
    """
    Given a DataFrame `df` of rates (indexed by date) and a mapping of transition rules, 
    produce a new DataFrame with unified rate series accounting for benchmark shifts.
    
    Parameters:
        df (pd.DataFrame): Input rates matrix with columns for old and new benchmarks.
        transitions (dict): Dictionary specifying transitions. 
            Keys can be a descriptive name for the series (e.g. "EUR_ON"). 
            Values should be dicts with:
                - 'old': column name of the old rate (e.g. "EONIA")
                - 'new': column name of the new rate (e.g. "ESTR")
                - 'date': pd.Timestamp or date string for transition (new rate effective date)
                - 'offset': float, the spread to add to new rate to align with old (in decimal form)
    
    Returns:
        pd.DataFrame: New DataFrame with one column per unified series.
    """
    unified = pd.DataFrame(index=df.index.copy())
    for series_name, rule in transitions.items():
        old_col = rule['old']
        new_col = rule['new']
        switch_date = pd.to_datetime(rule['date'])
        offset = rule.get('offset', 0.0)
        
        # Ensure the date index is sorted (if not already)
        df_sorted = df.sort_index()
        
        # Split the timeframe
        mask_old = df_sorted.index < switch_date
        mask_new = df_sorted.index >= switch_date
        
        # Use old rate up to the day before switch, new rate from switch date onward
        old_values = df_sorted[old_col].where(mask_old)
        new_values = df_sorted[new_col].where(mask_new)
        # Apply offset to new values for alignment
        if offset:
            new_values = new_values + offset
        
        # Combine the two parts, giving priority to whichever is non-null at each time
        combined = old_values.fillna( new_values )  # old part covers pre-switch, new part covers post-switch
        combined = combined.fillna( old_values )    # fill any remaining NaN (e.g. if new had NaN pre-switch)
        
        unified[series_name] = combined
    # For any columns in the original df that are not part of any transition, carry them over unchanged.
    involved_cols = {rule['old'] for rule in transitions.values()} | {rule['new'] for rule in transitions.values()}
    for col in df.columns:
        if col not in involved_cols:
            unified[col] = df[col].copy()
    return unified

