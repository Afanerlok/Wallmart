import pandas as pd

WEEKDAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]
WD_TO_CODE = {w: i for i, w in enumerate(WEEKDAY_ORDER)}

LAGS = [1, 7, 14, 28]
WINDOWS = [7, 14, 28]

FEATURE_COLS = (
    [f"lag_{lag}" for lag in LAGS]
    + [f"rolling_mean_{w}" for w in WINDOWS]
    + [f"rolling_std_{w}" for w in WINDOWS]
    + ["dayofweek", "month", "has_event", "snap", "price_ratio"]
)
CAT_COLS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["id", "d_num"]).copy()

    # Лаги
    for lag in LAGS:
        df[f"lag_{lag}"] = df.groupby("id")["sales"].shift(lag)

    # Скользящие статистики со сдвигом 1 (без утечки)
    for win in WINDOWS:
        df[f"rolling_mean_{win}"] = df.groupby("id")["sales"].transform(
            lambda s, w=win: s.shift(1).rolling(w, min_periods=1).mean()
        )
        df[f"rolling_std_{win}"] = df.groupby("id")["sales"].transform(
            lambda s, w=win: s.shift(1).rolling(w, min_periods=1).std()
        )

    # Календарные признаки
    df["dayofweek"] = df["weekday"].map(WD_TO_CODE).astype("int8")
    df["month"] = df["month"].astype("int8")
    df["has_event"] = df["event_name_1"].notna().astype("int8")

    # SNAP по штату
    snap_map = {"CA": "snap_CA", "TX": "snap_TX", "WI": "snap_WI"}
    df["snap"] = 0
    for state, col in snap_map.items():
        mask = df["state_id"] == state
        df.loc[mask, "snap"] = df.loc[mask, col].astype(int)
    df["snap"] = df["snap"].astype("int8")

    # Ценовые признаки
    df["price_roll28"] = df.groupby("id")["sell_price"].transform(
        lambda s: s.rolling(28, min_periods=1).mean()
    )
    df["price_ratio"] = (
        df["sell_price"] / (df["price_roll28"] + 1e-6)
    ).astype("float32")

    return df
