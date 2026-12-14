import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np

from m5_forecast.config import Config
from m5_forecast.data.load import load_raw_data
from m5_forecast.data.transform import attach_calendar, attach_prices, melt_sales
from m5_forecast.features.build import add_features
from m5_forecast.models.predict import build_future_rows
from m5_forecast.utils.io import save_submission
from m5_forecast.utils.log import log_df, logger, setup_logging, stage


def main(config_path: Path) -> None:
    setup_logging()
    cfg = Config.from_yaml(config_path)

    with stage("load raw data"):
        calendar, prices, sales = load_raw_data(cfg.data_dir)

    with stage("melt + merge + features"):
        sales_long = melt_sales(sales)
        sales_long = attach_calendar(sales_long, calendar)
        sales_long = attach_prices(sales_long, prices)
        sales_feat = add_features(sales_long)
        del sales_long
        log_df("sales_feat", sales_feat)

    with stage("prepare calendar for future"):
        cal_for_future = calendar[
            ["d", "weekday", "month", "event_name_1", "snap_CA", "snap_TX", "snap_WI"]
        ].copy()
        cal_for_future["d_num"] = (
            cal_for_future["d"].str.replace("d_", "", regex=False).astype(int)
        )
        cal_for_future = cal_for_future.drop(columns=["d"])

    with stage("build future rows"):
        future_rows, x_future = build_future_rows(
            sales_feat=sales_feat,
            cal=cal_for_future,
            full_end=cfg.full_end,
            horizon=cfg.horizon,
        )
        log_df("future_rows", future_rows)

    with stage("predict"):
        model = lgb.Booster(model_file="models/lgbm.txt")
        future_rows["pred"] = np.clip(model.predict(x_future), 0, None)

    with stage("save submission"):
        submission = save_submission(
            future_rows=future_rows,
            full_end=cfg.full_end,
            horizon=cfg.horizon,
            out_path=Path("submission.csv"),
        )
        logger.info("Submission saved: %s", submission.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    args = parser.parse_args()
    main(args.config)
