from pathlib import Path

import pandas as pd


def load_raw_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Загружает три исходных CSV M5."""
    calendar = pd.read_csv(data_dir / "calendar.csv", parse_dates=["date"])
    prices = pd.read_csv(data_dir / "sell_prices.csv")
    sales = pd.read_csv(data_dir / "sales_train_validation.csv")
    return calendar, prices, sales
