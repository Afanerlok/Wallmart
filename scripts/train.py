import argparse
import gc
from pathlib import Path

import lightgbm as lgb
import numpy as np

from m5_forecast.config import Config
from m5_forecast.data.load import load_raw_data
from m5_forecast.data.transform import attach_calendar, attach_prices, melt_sales
from m5_forecast.features.build import CAT_COLS, FEATURE_COLS, add_features
from m5_forecast.utils.log import log_df, logger, setup_logging, stage


def main(config_path: Path) -> None:
    setup_logging()
    cfg = Config.from_yaml(config_path)

    with stage("load raw data"):
        calendar, prices, sales = load_raw_data(cfg.data_dir)
        log_df("sales", sales)

    with stage("melt sales"):
        sales_long = melt_sales(sales)
        del sales
        gc.collect()
        log_df("sales_long", sales_long)

    with stage("attach calendar"):
        sales_long = attach_calendar(sales_long, calendar)
        log_df("sales_long", sales_long)

    with stage("attach prices"):
        sales_long = attach_prices(sales_long, prices)
        log_df("sales_long", sales_long)

    with stage("add features"):
        sales_feat = add_features(sales_long)
        del sales_long
        gc.collect()
        log_df("sales_feat", sales_feat)

    with stage("cast categoricals"):
        for c in CAT_COLS:
            sales_feat[c] = sales_feat[c].astype("category")

    use_cols = FEATURE_COLS + CAT_COLS

    with stage("split train/valid"):
        train_mask = sales_feat["d_num"] <= cfg.train_end
        valid_mask = sales_feat["d_num"].between(cfg.valid_start, cfg.valid_end)
        x_train = sales_feat.loc[train_mask, use_cols]
        y_train = sales_feat.loc[train_mask, "sales"].to_numpy(np.int32)
        x_valid = sales_feat.loc[valid_mask, use_cols]
        y_valid = sales_feat.loc[valid_mask, "sales"].to_numpy(np.int32)
        logger.info("  train=%s, valid=%s", x_train.shape, x_valid.shape)

    with stage("build LightGBM Datasets"):
        dtrain = lgb.Dataset(
            x_train, y_train, categorical_feature=CAT_COLS, free_raw_data=True
        )
        dvalid = lgb.Dataset(
            x_valid,
            y_valid,
            categorical_feature=CAT_COLS,
            reference=dtrain,
            free_raw_data=True,
        )
        dtrain.construct()
        dvalid.construct()
        del x_train, y_train, x_valid, y_valid
        gc.collect()

    with stage("train model (early stopping)"):
        model = lgb.train(
            cfg.lgb_params,
            dtrain,
            num_boost_round=cfg.num_boost_round,
            valid_sets=[dvalid],
            callbacks=[
                lgb.early_stopping(cfg.early_stopping_rounds, verbose=True),
                lgb.log_evaluation(period=cfg.log_every),
            ],
        )
        del dtrain, dvalid
        gc.collect()

    best_iter = model.best_iteration or cfg.num_boost_round
    logger.info("best_iteration = %s", best_iter)

    with stage("retrain on full train"):
        full_mask = sales_feat["d_num"] <= cfg.full_end
        x_full = sales_feat.loc[full_mask, use_cols]
        y_full = sales_feat.loc[full_mask, "sales"].to_numpy(np.int32)
        dfull = lgb.Dataset(
            x_full, y_full, categorical_feature=CAT_COLS, free_raw_data=True
        )
        dfull.construct()
        del x_full, y_full, sales_feat
        gc.collect()

        final_model = lgb.train(
            cfg.lgb_params,
            dfull,
            num_boost_round=int(best_iter * 1.1),
            callbacks=[lgb.log_evaluation(period=cfg.log_every)],
        )

    out_dir = Path("models")
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "lgbm.txt"
    final_model.save_model(str(model_path))
    logger.info("Model saved to %s", model_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    args = parser.parse_args()
    main(args.config)
