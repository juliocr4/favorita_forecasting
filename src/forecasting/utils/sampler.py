import pandas as pd
import numpy as np

def get_sample(target_df: pd.DataFrame, sample_size: int | float = 1.0, seed: int = 42):
    assert isinstance(sample_size, (int, float)), "Sample size mut be 'int' or 'float'"
    groups = target_df[['family', 'store_nbr']].drop_duplicates()
    if isinstance(sample_size, int):
        groups = groups.sample(n=sample_size, random_state=seed)
    if isinstance(sample_size, float):
        groups = groups.sample(frac=sample_size, random_state=seed)
    return groups.merge(target_df, left_on=['family','store_nbr'], right_on=['family','store_nbr'], how='left')


def subsample(target_df: pd.DataFrame, frac: float, seed: int):
    groups = target_df[['family', 'store_nbr']].drop_duplicates()
    if frac >= 1:
        return groups
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(groups), size=max(1, int(len(groups) * frac)), replace=False))
    groups = groups.iloc[idx]
    return groups.merge(target_df, left_on=['family','store_nbr'], right_on=['family','store_nbr'], how='left')

