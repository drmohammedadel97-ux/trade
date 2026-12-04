import pandas as pd
import numpy as np


def calculate_sma(data: pd.Series, window: int = 14) -> pd.Series:
    """Calculate Simple Moving Average (SMA)."""
    return data.rolling(window=window).mean()


def calculate_ema(data: pd.Series, window: int = 14) -> pd.Series:
    """Calculate Exponential Moving Average (EMA)."""
    return data.ewm(span=window, adjust=False).mean()


def calculate_rsi(data: pd.Series, window: int = 14) -> pd.Series:
    """Calculate Relative Strength Index (RSI)."""
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


def calculate_macd(
    data: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> pd.DataFrame:
    """Calculate MACD line, Signal line, and Histogram."""
    ema_fast = calculate_ema(data, window=fast)
    ema_slow = calculate_ema(data, window=slow)
    macd_line = ema_fast - ema_slow
    signal_line = calculate_ema(macd_line, window=signal)
    histogram = macd_line - signal_line
    return pd.DataFrame({
        "MACD": macd_line,
        "MACD_Signal": signal_line,
        "MACD_Hist": histogram,
    })


def calculate_bollinger_bands(
    data: pd.Series, window: int = 20, num_std: float = 2.0
) -> pd.DataFrame:
    """Calculate Bollinger Bands (Middle, Upper, Lower)."""
    middle_band = calculate_sma(data, window=window)
    rolling_std = data.rolling(window=window).std()
    upper_band = middle_band + (rolling_std * num_std)
    lower_band = middle_band - (rolling_std * num_std)
    return pd.DataFrame({
        "BB_Middle": middle_band,
        "BB_Upper": upper_band,
        "BB_Lower": lower_band,
    })


def analyze_market(prices: pd.Series) -> pd.DataFrame:
    """Run full technical indicator analysis on a price series."""
    df = pd.DataFrame({"Close": prices})
    df["SMA_14"] = calculate_sma(prices, 14)
    df["EMA_14"] = calculate_ema(prices, 14)
    df["RSI_14"] = calculate_rsi(prices, 14)

    macd_df = calculate_macd(prices)
    bb_df = calculate_bollinger_bands(prices)

    return pd.concat([df, macd_df, bb_df], axis=1)


if __name__ == "__main__":
    np.random.seed(42)
    sample_prices = pd.Series(1.1000 + np.cumsum(np.random.randn(40) * 0.0020))
    analysis = analyze_market(sample_prices)
    print(analysis.tail(5))
