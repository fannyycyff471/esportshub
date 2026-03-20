import pandas as pd

def process_match_data(raw: dict) -> pd.DataFrame:
    """
    将原始dict转为结构化DataFrame，并做最基本的清洗
    """
    df = pd.DataFrame([raw])
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df
