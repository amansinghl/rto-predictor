"""feature engineering.

training: rolling 90d leave-one-out rates so current row doesn't leak into its own rate.
serving:  point lookup per key, built from most recent 90d of historical data.
address + product features are row-local, same function either path.
"""
import re
import numpy as np
import pandas as pd
from .config import WINDOW_DAYS
from .phone import phone_hash

RESIDENT_KEYWORDS = re.compile(
    r"\b(flat|plot|apt|apartment|society|tower|wing|block|bldg|building|villa|bungalow|house|floor|sector)\b",
    re.IGNORECASE,
)
BAD_ADDR_KEYWORDS = re.compile(
    r"\b(po\s*box|p\.o\.|c/o|care\s*of|hotel|hostel|lodge)\b",
    re.IGNORECASE,
)

PRODUCT_CATEGORIES = [
    ("cat_electronics", r"\b(?:phone|mobile|iphone|oneplus|samsung|realme|redmi|laptop|tv|television|headphone|earbud|airpod|smartwatch|ps[1-9]|playstation|xbox|console|camera|tablet|ipad|monitor|speaker|router)\b"),
    ("cat_fashion",     r"\b(?:shirt|tshirt|t-shirt|jeans|trouser|pant|dress|kurta|saree|lehenga|shoe|sneaker|sandal|jacket|hoodie|sweater|bag|handbag|wallet|belt|cap|hat|sunglass)\b"),
    ("cat_jewelry",     r"\b(?:jhumka|earring|necklace|bracelet|ring|chain|pendant|bangle|anklet|jewellery|jewelry|gold|silver|diamond)\b"),
    ("cat_health",      r"\b(?:protein|whey|supplement|vitamin|creatine|bcaa|muscle|gainer|medicine|tablet|syrup|cream|shampoo)\b"),
    ("cat_beauty",      r"\b(?:lipstick|foundation|makeup|serum|moisturizer|perfume|cologne|fragrance|cosmetic)\b"),
    ("cat_home",        r"\b(?:curtain|bedsheet|pillow|towel|utensil|cookware|mattress|carpet)\b"),
    ("cat_food",        r"\b(?:coffee|tea|chocolate|snack|spice|oil|ghee|pickle|honey|powder)\b"),
    ("cat_books",       r"\b(?:book|novel|notebook|diary|stationery)\b"),
    ("cat_toys",        r"\b(?:toy|game|puzzle|doll|lego)\b"),
]

RATE_KEYS = [
    ("rate_to_pincode_90d", "to_pincode"),
    ("rate_supplier_90d", "supplier_id"),
    ("rate_entity_90d", "accounts_entity_id"),
    ("rate_phone_90d", "phone_hash"),
]


def product_features(name: pd.Series) -> pd.DataFrame:
    s = name.fillna("").astype(str).str.lower()
    feats = {
        "prod_name_length": s.str.len(),
        "prod_word_count": s.str.split().str.len().fillna(0).astype(int),
        "prod_has_digit": s.str.contains(r"\d").astype(int),
    }
    for col, pat in PRODUCT_CATEGORIES:
        feats[col] = s.str.contains(pat, regex=True, na=False).astype(int)
    return pd.DataFrame(feats, index=name.index)


def address_features(s: pd.Series) -> pd.DataFrame:
    s = s.fillna("").astype(str)
    length = s.str.len()
    word_count = s.str.split().str.len().fillna(0).astype(int)
    digit_count = s.str.count(r"\d")
    comma_count = s.str.count(",")
    return pd.DataFrame({
        "addr_length": length,
        "addr_word_count": word_count,
        "addr_digit_count": digit_count,
        "addr_digit_ratio": (digit_count / length.clip(lower=1)).fillna(0),
        "addr_comma_count": comma_count,
        "addr_has_resident_kw": s.str.contains(RESIDENT_KEYWORDS).astype(int),
        "addr_has_bad_kw": s.str.contains(BAD_ADDR_KEYWORDS).astype(int),
    }, index=s.index)


def rolling_loo_rate(df: pd.DataFrame, key: str, window_days: int = WINDOW_DAYS) -> pd.Series:
    """rto rate for `key` in prior `window_days`, excluding current row."""
    d = df[[key, "shipment_date", "label"]].copy()
    d["_ts"] = d["shipment_date"].astype("int64") // 10**9
    d["_orig_idx"] = np.arange(len(d))
    d = d.sort_values([key, "_ts"], kind="stable")

    out = np.full(len(d), np.nan)
    window = window_days * 86400
    for _, g in d.groupby(key, sort=False):
        ts = g["_ts"].to_numpy()
        y = g["label"].to_numpy()
        orig = g["_orig_idx"].to_numpy()
        cy = np.concatenate([[0], np.cumsum(y)])
        for i in range(len(g)):
            lo = np.searchsorted(ts, ts[i] - window, side="left")
            hi = i
            if hi <= lo:
                continue
            n = hi - lo
            s = cy[hi] - cy[lo]
            out[orig[i]] = s / n
    return pd.Series(out, index=df.index)


def _row_local(df: pd.DataFrame) -> pd.DataFrame:
    """features that don't need history: address, product, is_cod, phone_hash."""
    df = df.copy()
    df["is_cod"] = (df["cod_value"].fillna(0) > 0).astype(int)
    df["phone_hash"] = df["consignee_phone"].map(phone_hash)
    df["item_count"] = df["item_count"].fillna(0).astype(int)
    df["total_qty"] = df["total_qty"].fillna(0).astype(int)
    df = pd.concat([df, address_features(df["consignee_address"])], axis=1)
    df = pd.concat([df, product_features(df["primary_product_name"])], axis=1)
    return df


def build_training(df: pd.DataFrame) -> pd.DataFrame:
    """df must have `label` + `shipment_date` sorted ascending."""
    df = _row_local(df)
    for rate_col, key in RATE_KEYS:
        df[rate_col] = rolling_loo_rate(df, key)
    return df


def build_lookups(df: pd.DataFrame, min_count: int = 3) -> dict:
    """point-in-time 90d rate per key. used at serve time."""
    d = _row_local(df.copy())
    cutoff = d["shipment_date"].max() - pd.Timedelta(days=WINDOW_DAYS)
    recent = d[d["shipment_date"] >= cutoff]
    lookups = {"global_rate": float(d["label"].mean())}
    for rate_col, key in RATE_KEYS:
        g = recent.dropna(subset=[key]).groupby(key)["label"].agg(["sum", "count"])
        g = g[g["count"] >= min_count]
        lookups[rate_col] = (g["sum"] / g["count"]).to_dict()
    return lookups


def build_serving(df: pd.DataFrame, lookups: dict) -> pd.DataFrame:
    """apply row-local + rate lookups to an unlabeled df."""
    df = _row_local(df)
    for rate_col, key in RATE_KEYS:
        df[rate_col] = df[key].map(lookups.get(rate_col, {}))
    return df
