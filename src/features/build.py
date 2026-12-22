"""The one feature module. Training, evaluation and (in Phase 2) the service all call build_features."""

import pandas as pd


def build_features(raw: pd.DataFrame, stats: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Turns raw impressions into model input: one row per input row, in the same order."""
    # raw: the Avazu columns without `click`. In serving the values come from JSON, so any of them may be missing,
    # null or of the wrong type; such a field gets a default, never an error, and the output has no NaN.
    # stats: the stats table of the day the rows are scored on (read_stats_day of src/common/io.py).
    # params: the model's feature parameters, saved with it as feature_params.json. They hold at least
    # "publisher_col" (site_id or app_id) and "alpha" (the smoothing pseudo-count). You may add keys, but give each
    # a default when it is missing: the public tests pass only these two.
    publisher_col = params["publisher_col"]
    alpha = float(params["alpha"])
    global_rows = stats.loc[(stats["key_type"] == "global") & (stats["key"] == "all")]
    prior = 0.0
    if not global_rows.empty and global_rows["imps"].iloc[0] > 0:
        prior = float(global_rows["clicks"].iloc[0] / global_rows["imps"].iloc[0])

    features = {"global_ctr": prior}
    for key_type, column in (("publisher", publisher_col), ("device_model", "device_model")):
        rows = stats.loc[stats["key_type"] == key_type].set_index("key")
        if column in raw:
            keys = raw[column].map(lambda value: value if isinstance(value, str) else None)
        else:
            keys = pd.Series(None, index=raw.index, dtype=object)
        imps = keys.map(rows["imps"]).astype("float64").fillna(0)
        clicks = keys.map(rows["clicks"]).astype("float64").fillna(0)
        features[f"{key_type}_ctr"] = ((clicks + alpha * prior) / (imps + alpha)).fillna(prior)
        features[f"{key_type}_imps"] = imps.astype("int64")
    return pd.DataFrame(features, index=raw.index)
