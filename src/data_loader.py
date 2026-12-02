"""按交易日构造特征窗口、训练折和 tf.data 数据集。"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import MinMaxScaler

from src.config import FEATURES, TARGET_COL, TARGET_IDX, WINDOW
from src.utils import wavelet_denoising

PREPROCESSING_VERSION = 2
DATE_COLUMN = '日期'


@dataclass(frozen=True)
class TimeSeriesFold:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    dates: np.ndarray
    actual: np.ndarray
    previous_close: np.ndarray
    scaler: MinMaxScaler


def prepare_history(df):
    """按日期或原行序保留有效收盘价，仅以已出现的值填充其他指标。"""
    missing_columns = [column for column in FEATURES if column not in df.columns]
    if missing_columns:
        raise ValueError(f'缺少指标列：{", ".join(missing_columns)}')

    history = df[FEATURES].apply(pd.to_numeric, errors='coerce').astype(float)
    if DATE_COLUMN in df.columns:
        history.index = pd.DatetimeIndex(pd.to_datetime(df[DATE_COLUMN]), name=DATE_COLUMN)
    elif history.index.name == DATE_COLUMN:
        history.index = pd.DatetimeIndex(pd.to_datetime(history.index), name=DATE_COLUMN)
    if isinstance(history.index, pd.DatetimeIndex):
        if history.index.hasnans or not history.index.is_unique:
            raise ValueError('交易日期必须完整且唯一。')
        history = history.sort_index()

    history = history.replace([np.inf, -np.inf], np.nan)
    return history.loc[history[TARGET_COL] > 0].ffill().dropna()


def load_history(file_path):
    """从含日期和原始指标列的 Excel 读取交易历史。"""
    return prepare_history(pd.read_excel(file_path, parse_dates=[DATE_COLUMN]))


def make_feature_windows(differences):
    """为每组连续 WINDOW 个差分创建特征，各窗口独立进行小波去噪。"""
    differences = np.asarray(differences, dtype=float)
    if differences.ndim != 2 or differences.shape[1] != len(FEATURES):
        raise ValueError(f'差分数据必须有 {len(FEATURES)} 个指标列。')
    if len(differences) < WINDOW:
        return np.empty((0, WINDOW, len(FEATURES)), dtype=float)

    windows = np.lib.stride_tricks.sliding_window_view(differences, WINDOW, axis=0)
    denoised = wavelet_denoising(windows, pad_to_level=True)
    return denoised.swapaxes(1, 2)


def fit_window_scaler(differences):
    """使用训练截止日及此前的原始差分拟合缩放器。"""
    scaler = MinMaxScaler().fit(differences)
    scaler.preprocessing_version_ = PREPROCESSING_VERSION
    return scaler


def scale_feature_windows(windows, scaler):
    """缩放窗口，转换为 CNN 所需的连续 float32 四维数组。"""
    if len(windows) == 0:
        return np.empty((0, WINDOW, len(FEATURES), 1), dtype=np.float32)
    scaled = scaler.transform(windows.reshape(-1, len(FEATURES)))
    return np.ascontiguousarray(scaled.reshape(-1, WINDOW, len(FEATURES), 1), dtype=np.float32)


def inverse_close_change(values, scaler):
    """将归一化预测值直接还原为收盘价变动。"""
    scaled = np.asarray(values, dtype=float).reshape(-1)
    return (scaled - scaler.min_[TARGET_IDX]) / scaler.scale_[TARGET_IDX]


def _scale_close_change(values, scaler):
    return (values * scaler.scale_[TARGET_IDX] + scaler.min_[TARGET_IDX]).astype(np.float32)


def _labeled_windows(history):
    if len(history) < WINDOW + 2:
        raise ValueError(f'构造已标注窗口至少需要 {WINDOW + 2} 条完整交易记录。')

    differences = np.diff(history.to_numpy(), axis=0)
    windows = make_feature_windows(differences[:-1])
    targets = differences[WINDOW:, TARGET_IDX]
    return differences, windows, targets


def iter_time_series_folds(df, n_splits):
    """按目标交易日递推验证，验证窗口可以使用此前已知的交易记录。"""
    history = prepare_history(df)
    differences, windows, targets = _labeled_windows(history)
    dates = history.index.to_numpy()[WINDOW + 1:]
    close_prices = history[TARGET_COL].to_numpy()
    actual = close_prices[WINDOW + 1:]
    previous_close = close_prices[WINDOW:-1]

    for train_indices, val_indices in TimeSeriesSplit(n_splits=n_splits).split(windows):
        train_stop = train_indices[-1] + 1
        validation = slice(val_indices[0], val_indices[-1] + 1)
        scaler = fit_window_scaler(differences[:WINDOW + train_stop])
        yield TimeSeriesFold(
            X_train=scale_feature_windows(windows[:train_stop], scaler),
            y_train=_scale_close_change(targets[:train_stop], scaler),
            X_val=scale_feature_windows(windows[validation], scaler),
            y_val=_scale_close_change(targets[validation], scaler),
            dates=dates[validation],
            actual=actual[validation],
            previous_close=previous_close[validation],
            scaler=scaler,
        )


def load_and_preprocess(file_path):
    """保留全样本预处理接口，用于描述性分析或训练单个全样本模型。"""
    history = load_history(file_path)
    differences, windows, targets = _labeled_windows(history)
    scaler = fit_window_scaler(differences)
    return (
        scale_feature_windows(windows, scaler),
        _scale_close_change(targets, scaler),
        history.index.to_numpy()[WINDOW + 1:],
        scaler,
        history,
    )


def create_tf_dataset(
    X, y, batch_size=64, shuffle=True, buffer_size=10000, seed=None,
    reshuffle_each_iteration=True,
):
    """从 NumPy 数组构建按批次预取的 TensorFlow 数据集。"""
    import tensorflow as tf

    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(
            buffer_size=min(buffer_size, len(X)),
            seed=seed,
            reshuffle_each_iteration=reshuffle_each_iteration,
        )
    ds = ds.batch(batch_size, drop_remainder=False)
    return ds.prefetch(tf.data.AUTOTUNE)


def inverse_transform_and_diff(predictions_scaled, y_scaled, scaler, df, dates_seq):
    """还原预测收盘价并返回同日的实际收盘价。y_scaled 保留供既有调用方使用。"""
    close_prices = df[TARGET_COL].to_numpy()
    indices = df.index.get_indexer(dates_seq)
    if (indices <= 0).any():
        raise ValueError('每个预测日期都必须有对应的实际交易记录与前一日收盘价。')
    predictions = close_prices[indices - 1] + inverse_close_change(predictions_scaled, scaler)
    return predictions, close_prices[indices]
