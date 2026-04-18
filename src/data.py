"""load raw shipments, derive label, clean dates."""
import pandas as pd
from .config import DATA_RAW, STATUS_DELIVERED, STATUS_RTO_DELIVERED


def load(path=None) -> pd.DataFrame:
    path = path or (DATA_RAW / "shipments.parquet")
    df = pd.read_parquet(path)

    df = df[df["tracking_status"].isin([STATUS_DELIVERED, STATUS_RTO_DELIVERED])].copy()
    df["label"] = (df["tracking_status"] == STATUS_RTO_DELIVERED).astype(int)

    df["shipment_date"] = pd.to_datetime(df["shipment_date"], errors="coerce")
    df = df.dropna(subset=["shipment_date"])
    df = df.sort_values("shipment_date").reset_index(drop=True)

    return df
