"""
数据加载与预处理 — 差分、小波去噪、滑动窗口构造、tf.data 管道
适配 GPU 高效数据管道
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler

from src.config import FEATURES, TARGET_IDX, TARGET_COL, WINDOW
from src.utils import wavelet_denoising, setup_logging

logger = setup_logging()


def load_and_preprocess(file_path):
    """
    读取清洗后的数据，执行差分 + 小波去噪 + 归一化 + 滑动窗口构造。

    Args:
        file_path: cleaned_*.xlsx 路径

    Returns:
        X_seq: (n_samples, window, n_features, 1)
        y_seq: (n_samples,)
        dates_seq: (n_samples,) 日期数组
        scaler: MinMaxScaler 对象
        df: 原始 DataFrame（用于反差分时取前日收盘价）
    """
    df = pd.read_excel(file_path, parse_dates=['日期'], index_col='日期')

    # 前向/后向填充残留缺失值
    df = df.ffill().bfill()

    # 一阶差分
    df_diff = df[FEATURES].diff().dropna()

    # 小波去噪（每列独立）
    denoised_data = np.apply_along_axis(wavelet_denoising, axis=0, arr=df_diff.values)
    df_denoised = pd.DataFrame(denoised_data, columns=FEATURES, index=df_diff.index)

    # MinMax 归一化
    scaler = MinMaxScaler(feature_range=(0, 1))
    data_scaled = scaler.fit_transform(df_denoised.values)

    # 滑动窗口构造
    X_seq, y_seq, dates_seq = [], [], []
    all_dates = np.array(df_denoised.index)
    for i in range(len(data_scaled) - WINDOW):
        X_seq.append(data_scaled[i:i + WINDOW, :])
        y_seq.append(data_scaled[i + WINDOW, TARGET_IDX])
        dates_seq.append(all_dates[i + WINDOW])

    X_seq = np.array(X_seq, dtype=np.float32)
    y_seq = np.array(y_seq, dtype=np.float32)
    dates_seq = np.array(dates_seq)

    X_seq = X_seq.reshape(X_seq.shape[0], WINDOW, len(FEATURES), 1)

    return X_seq, y_seq, dates_seq, scaler, df


def create_tf_dataset(X, y, batch_size=64, shuffle=True, buffer_size=10000):
    """
    构建高性能 tf.data.Dataset 管道，支持 GPU 预取。

    Args:
        X: (n, window, features, 1) numpy array
        y: (n,) numpy array
        batch_size: GPU 批次大小
        shuffle: 是否打乱
        buffer_size: shuffle buffer 大小

    Returns:
        tf.data.Dataset
    """
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(buffer_size, len(X)))
    ds = ds.batch(batch_size, drop_remainder=False)
    ds = ds.prefetch(tf.data.AUTOTUNE)  # GPU 预取，消除数据等待
    return ds


def inverse_transform_and_diff(predictions_scaled, y_scaled, scaler, df, dates_seq):
    """
    反归一化 + 反差分，将预测的差分值还原为真实收盘价。

    Args:
        predictions_scaled: (n,) 归一化差分预测值
        y_scaled: (n,) 归一化差分真实值
        scaler: MinMaxScaler
        df: 原始 DataFrame（用于取前日收盘价）
        dates_seq: 日期数组

    Returns:
        pred_original, actual_original: 还原后的真实收盘价
    """
    n_features = len(FEATURES)

    # 反归一化预测值
    dummy_pred = np.zeros((len(predictions_scaled), n_features), dtype=np.float32)
    dummy_pred[:, TARGET_IDX] = predictions_scaled.flatten()
    pred_inversed = scaler.inverse_transform(dummy_pred)[:, TARGET_IDX]

    # 反归一化真实值
    dummy_actual = np.zeros((len(y_scaled), n_features), dtype=np.float32)
    dummy_actual[:, TARGET_IDX] = y_scaled.flatten()
    actual_inversed = scaler.inverse_transform(dummy_actual)[:, TARGET_IDX]

    # 反差分：前一天收盘价 + 差分值
    last_prices = []
    for d in dates_seq:
        loc = df.index.get_loc(d)
        if loc > 0:
            last_prices.append(df[TARGET_COL].iloc[loc - 1])
        else:
            last_prices.append(df[TARGET_COL].iloc[loc])
    last_prices = np.array(last_prices, dtype=np.float32)

    return last_prices + pred_inversed, last_prices + actual_inversed
