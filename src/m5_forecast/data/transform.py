import pandas as pd

ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


def melt_sales(sales_df: pd.DataFrame) -> pd.DataFrame:
    d_cols = [c for c in sales_df.columns if c.startswith("d_")]
    long = sales_df.melt(
        id_vars=ID_COLS,
        value_vars=d_cols,
        var_name="d",
        value_name="sales",
    )
    long["d_num"] = long["d"].str.replace("d_", "", regex=False).astype(int)
    return long


def attach_calendar(df: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    cal = calendar[
        [
            "d",
            "date",
            "wm_yr_wk",
            "weekday",
            "wday",
            "month",
            "year",
            "event_name_1",
            "event_type_1",
            "snap_CA",
            "snap_TX",
            "snap_WI",
        ]
    ].copy()
    cal["d_num"] = cal["d"].str.replace("d_", "", regex=False).astype(int)
    return df.merge(cal.drop(columns=["d"]), on="d_num", how="left")


def attach_prices(df: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    return df.merge(
        prices,
        on=["store_id", "item_id", "wm_yr_wk"],
        how="left",
    )
