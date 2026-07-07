"""
预测 / 推理模块 — 加载已训练模型对新数据进行预测
"""

import os
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf

from src.config import FEATURES, TARGET_COL, WINDOW, MODEL_DIR
from src.attention import AttentionLayer
from src.utils import setup_logging

logger = setup_logging()


def load_model_and_scaler(model_dir, stock_name):
    """
    加载保存的模型和 scaler。

    Args:
        model_dir: 模型目录
        stock_name: 股票名称

    Returns:
        model, scaler
    """
    model_path = os.path.join(model_dir, f'best_model_{stock_name}.keras')
    scaler_path = os.path.join(model_dir, 'scaler.pkl')

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler 文件不存在: {scaler_path}")

    model = tf.keras.models.load_model(
        model_path,
        custom_objects={'AttentionLayer': AttentionLayer}
    )
    logger.info(f"模型已加载: {model_path}")

    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)

    return model, scaler


def predict_next_day(model, scaler, last_7_days_data, last_close_price=None):
    """
    使用最近 7 天数据预测第 8 天收盘价。

    Args:
        model: 已训练的 Keras 模型
        scaler: MinMaxScaler 对象
        last_7_days_data: DataFrame, shape (7, 9)，必须包含 9 个指标列
        last_close_price: 第 7 天的实际收盘价（用于反差分）
                          如果为 None，使用 last_7_days_data 中最后一行的收盘价

    Returns:
        predicted_close: 预测的第 8 天收盘价
    """
    # 确保列顺序与训练时一致
    data = last_7_days_data[FEATURES].values.astype(np.float32)

    # 归一化
    data_scaled = scaler.transform(data)

    # 调整为模型输入形状 (1, 7, 9, 1)
    input_data = data_scaled.reshape(1, WINDOW, len(FEATURES), 1)

    # 预测差分值（归一化状态）
    pred_diff_scaled = model.predict(input_data, verbose=0).flatten()[0]

    # 反归一化
    dummy = np.zeros((1, len(FEATURES)), dtype=np.float32)
    dummy[0, 1] = pred_diff_scaled  # 收盘价在第 2 列（index=1）
    pred_diff = scaler.inverse_transform(dummy)[0, 1]

    # 反差分
    if last_close_price is None:
        last_close_price = data[-1, 1]  # 收盘价列

    predicted_close = last_close_price + pred_diff
    return float(predicted_close)


def predict_from_dataframe(model, scaler, df):
    """
    对完整 DataFrame 进行逐日滑动预测（回测模式）。

    Args:
        model: 已训练模型
        scaler: MinMaxScaler
        df: 完整数据 DataFrame（含 9 个指标列）

    Returns:
        predictions: 预测值数组（长度 = len(df) - WINDOW）
    """
    data = df[FEATURES].values.astype(np.float32)
    data_scaled = scaler.transform(data)

    predictions = []
    for i in range(len(data_scaled) - WINDOW):
        window_data = data_scaled[i:i + WINDOW].reshape(1, WINDOW, len(FEATURES), 1)
        pred = model.predict(window_data, verbose=0).flatten()[0]
        predictions.append(pred)

    predictions = np.array(predictions)

    # 反归一化
    dummy = np.zeros((len(predictions), len(FEATURES)), dtype=np.float32)
    dummy[:, 1] = predictions
    predictions_diff = scaler.inverse_transform(dummy)[:, 1]

    # 反差分
    close_prices = data[:, 1]
    last_prices = close_prices[WINDOW - 1:-1]

    return last_prices + predictions_diff
