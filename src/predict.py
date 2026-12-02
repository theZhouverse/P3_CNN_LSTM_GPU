"""
预测 / 推理模块 — 加载已训练模型对新数据进行预测
"""

import os
import pickle
from zipfile import BadZipFile, ZipFile

import numpy as np
import tensorflow as tf

from src.attention import AttentionLayer
from src.config import BATCH_SIZE, FEATURES, SCALER_ARCHIVE_MEMBER, TARGET_IDX, WINDOW
from src.data_loader import (
    PREPROCESSING_VERSION,
    inverse_close_change,
    make_feature_windows,
    prepare_history,
    scale_feature_windows,
)
from src.utils import setup_logging

logger = setup_logging()


def load_model_and_scaler(model_dir, stock_name):
    """加载模型及配套归一化器，旧模型使用同目录的 scaler.pkl。"""
    model_path = os.path.join(model_dir, f'best_model_{stock_name}.keras')
    scaler_path = os.path.join(model_dir, 'scaler.pkl')

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")

    model_stat = os.stat(model_path)
    scaler = _load_saved_scaler(model_path, scaler_path)
    causal = uses_causal_preprocessing(scaler)
    model = tf.keras.models.load_model(
        model_path,
        custom_objects={'AttentionLayer': AttentionLayer},
        compile=False,
    )
    if not os.path.samestat(model_stat, os.stat(model_path)):
        raise RuntimeError(f"模型文件在加载期间被替换，请重新加载: {model_path}")
    if not causal:
        logger.warning("已加载旧版预处理模型。预测将使用原有的价格归一化方式。")
    logger.info(f"模型已加载: {model_path}")
    return model, scaler


def _load_saved_scaler(model_path, scaler_path):
    try:
        archive = ZipFile(model_path)
    except BadZipFile:
        archive = None
    if archive is not None:
        with archive:
            if SCALER_ARCHIVE_MEMBER in archive.namelist():
                return pickle.loads(archive.read(SCALER_ARCHIVE_MEMBER))

    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler 文件不存在: {scaler_path}")
    with open(scaler_path, 'rb') as file:
        scaler = pickle.load(file)
    if uses_causal_preprocessing(scaler):
        raise ValueError(f"模型文件缺少内嵌的归一化器: {model_path}")
    return scaler


def uses_causal_preprocessing(scaler):
    """判断归一化器是否来自新版预处理，并校验版本。"""
    version = getattr(scaler, 'preprocessing_version_', None)
    if version is None:
        return False
    if version != PREPROCESSING_VERSION:
        raise ValueError(f"不支持的模型预处理版本: {version}")
    return True


def _make_causal_inputs(history, scaler):
    differences = np.diff(history, axis=0)
    return scale_feature_windows(make_feature_windows(differences), scaler)


def _predict_changes(model, inputs, scaler):
    scaled = model.predict(inputs, batch_size=BATCH_SIZE, verbose=0)
    return inverse_close_change(scaled, scaler)


def predict_next_day(model, scaler, last_7_days_data, last_close_price=None):
    """预测下一交易日收盘价，新版模型需要至少 WINDOW + 1 行原始指标。"""
    if uses_causal_preprocessing(scaler):
        history = prepare_history(last_7_days_data).to_numpy()
        if len(history) < WINDOW + 1:
            raise ValueError(f"新版模型需要至少 {WINDOW + 1} 行有效历史数据")
        inputs = _make_causal_inputs(history[-WINDOW - 1:], scaler)
    else:
        history = last_7_days_data[FEATURES].to_numpy(dtype=np.float32)
        if len(history) != WINDOW:
            raise ValueError(f"旧版模型需要 {WINDOW} 行历史数据")
        inputs = scaler.transform(history).reshape(1, WINDOW, len(FEATURES), 1)

    if last_close_price is None:
        last_close_price = history[-1, TARGET_IDX]
    return float(last_close_price + _predict_changes(model, inputs, scaler)[0])


def predict_from_dataframe(model, scaler, df):
    """批量预测有后续观测值的每个窗口，按时间顺序返回收盘价。"""
    if uses_causal_preprocessing(scaler):
        history = prepare_history(df).to_numpy()
        previous_closes = history[WINDOW:-1, TARGET_IDX]
        if not len(previous_closes):
            return np.empty(0, dtype=np.float32)
        inputs = _make_causal_inputs(history[:-1], scaler)
    else:
        history = df[FEATURES].to_numpy(dtype=np.float32)
        previous_closes = history[WINDOW - 1:-1, TARGET_IDX]
        if not len(previous_closes):
            return np.empty(0, dtype=np.float32)
        scaled = scaler.transform(history)
        windows = np.lib.stride_tricks.sliding_window_view(scaled, WINDOW, axis=0)[:-1]
        inputs = np.ascontiguousarray(windows.swapaxes(1, 2)[..., np.newaxis])

    changes = _predict_changes(model, inputs, scaler)
    return previous_closes + changes.astype(previous_closes.dtype, copy=False)
