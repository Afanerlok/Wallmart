import pandas as pd

from m5_forecast.data.transform import melt_sales


def test_melt_sales() -> None:
    df = pd.DataFrame(
        {
            "id": ["item_1"],
            "item_id": ["item_1"],
            "dept_id": ["dept_1"],
            "cat_id": ["cat_1"],
            "store_id": ["store_1"],
            "state_id": ["state_1"],
            "d_1": [10],
            "d_2": [20],
        }
    )
    
    melted = melt_sales(df)
    
    assert len(melted) == 2
    assert "sales" in melted.columns
    assert "d_num" in melted.columns
    assert melted["sales"].tolist() == [10, 20]
    assert melted["d_num"].tolist() == [1, 2]