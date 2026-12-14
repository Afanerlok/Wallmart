from pathlib import Path

import pandas as pd


def save_submission(
    future_rows: pd.DataFrame,
    full_end: int,
    horizon: int,
    out_path: Path,
) -> pd.DataFrame:
    """Собирает submission в формате Kaggle: id + F1..F28."""
    sub = future_rows[["id", "d_num", "pred"]].copy()
    sub["id"] = sub["id"].astype(str)
    sub["F"] = "F" + (sub["d_num"] - full_end).astype(str)

    submission = (
        sub.pivot(index="id", columns="F", values="pred")
        .reset_index()
    )
    submission.columns.name = None

    f_cols = [f"F{i}" for i in range(1, horizon + 1)]
    submission = submission[["id"] + f_cols].fillna(0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(out_path, index=False)
    return submission
