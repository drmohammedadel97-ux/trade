import pandas as pd
import numpy as np


def calculate_sma(data: pd.Series, window: int = 14) -> pd.Series:
    return data.rolling(window=window).mean()


def calculate_rsi(data: pd.Series, window: int = 14) -> pd.Series:
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


if __name__ == "__main__":
    prices = pd.Series([1.1000, 1.1020, 1.1015, 1.1050, 1.1080, 1.1060, 1.1090,
                        1.1110, 1.1095, 1.1120, 1.1140, 1.1130, 1.1155, 1.1170,
                        1.1160, 1.1185, 1.1200, 1.1190])
    df = pd.DataFrame({
        "Close": prices,
        "SMA_14": calculate_sma(prices, 14),
        "RSI_14": calculate_rsi(prices, 14),
    })
    print(df.tail(5))
