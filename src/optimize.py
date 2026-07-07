"""
超参数优化模块 — 贝叶斯优化自动搜索 CNN-LSTM 最优超参数
"""

import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import KFold
from bayes_opt import BayesianOptimization

from src.config import (
    FEATURES, WINDOW, N_SPLITS, RANDOM_SEED,
    BO_INIT_POINTS, BO_N_ITER, BO_PBOUNDS
)
from src.model import build_cnn_lstm_model
from src.data_loader import load_and_preprocess, create_tf_dataset
from src.utils import setup_logging
from src.gpu_config import configure_gpu

gpu_info = configure_gpu()
logger = setup_logging()


def run_hyperparameter_optimization(file_path, n_splits=N_SPLITS):
    """
    对指定股票数据执行贝叶斯超参数优化。

    Args:
        file_path: cleaned_*.xlsx 数据路径
        n_splits: K-Fold 折数

    Returns:
        best_params: 最优参数字典
        all_params: 所有参数（含搜索范围）
    """
    logger.info(f"加载数据: {file_path}")
    X_seq, y_seq, _, _, _ = load_and_preprocess(file_path)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    input_shape = (WINDOW, len(FEATURES), 1)

    def objective(filters, lstm_units_1, lstm_units_2, lstm_units_3,
                  dropout_rate, learning_rate, epochs):
        """贝叶斯优化目标函数（最小化 CV 平均 loss）。"""
        filters = int(filters)
        lstm_units_1 = int(lstm_units_1)
        lstm_units_2 = int(lstm_units_2)
        lstm_units_3 = int(lstm_units_3)
        epochs = int(epochs)

        cv_losses = []
        for train_idx, test_idx in kf.split(X_seq):
            X_train, X_test = X_seq[train_idx], X_seq[test_idx]
            y_train, y_test = y_seq[train_idx], y_seq[test_idx]

            model = build_cnn_lstm_model(
                input_shape=input_shape,
                filters=filters,
                lstm_units=(lstm_units_1, lstm_units_2, lstm_units_3),
                dropout_rate=dropout_rate,
                learning_rate=learning_rate,
            )

            model.fit(X_train, y_train, epochs=epochs, batch_size=32, verbose=0)
            loss = model.evaluate(X_test, y_test, verbose=0)
            cv_losses.append(loss)

        return -np.mean(cv_losses)

    optimizer = BayesianOptimization(
        f=objective,
        pbounds=BO_PBOUNDS,
        random_state=1,
    )

    logger.info(f"贝叶斯优化开始: init_points={BO_INIT_POINTS}, n_iter={BO_N_ITER}")
    optimizer.maximize(init_points=BO_INIT_POINTS, n_iter=BO_N_ITER)

    # 提取最优参数
    best_params = optimizer.max['params']
    best_params['filters'] = int(best_params['filters'])
    best_params['lstm_units_1'] = int(best_params['lstm_units_1'])
    best_params['lstm_units_2'] = int(best_params['lstm_units_2'])
    best_params['lstm_units_3'] = int(best_params['lstm_units_3'])
    best_params['epochs'] = int(best_params['epochs'])

    logger.info(f"最优参数: {best_params}")
    logger.info(f"最优目标值: {-optimizer.max['target']:.6f}")

    return best_params
