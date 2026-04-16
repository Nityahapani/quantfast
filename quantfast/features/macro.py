import pandas as pd


def add_macro_features(df, macro_df):
    if macro_df.empty:
        return df
    macro_df = macro_df.reindex(df.index, method="ffill")
    for col in macro_df.columns:
        df[col] = macro_df[col]
    return df
