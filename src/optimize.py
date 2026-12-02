"""在与训练相同的时序折上执行贝叶斯超参数搜索。"""

import numpy as np
import tensorflow as tf
from bayes_opt import BayesianOptimization

from src.config import (
    BATCH_SIZE, N_SPLITS, RANDOM_SEED, EARLY_STOPPING_PATIENCE, TARGET_IDX,
    BO_INIT_POINTS, BO_N_ITER, BO_PBOUNDS,
)
from src.data_loader import create_tf_dataset, iter_time_series_folds, load_history
from src.model import build_cnn_lstm_model, reset_model_state
from src.utils import setup_logging


def run_hyperparameter_optimization(file_path, n_splits=N_SPLITS):
    """返回按折平均价格 RMSE 选出的超参数字典。"""
    logger = setup_logging()
    logger.info(f"加载数据: {file_path}")
    history = load_history(file_path)

    # 在所有试验间复用固定的分折、缩放和批处理。
    datasets = []
    for fold, data in enumerate(iter_time_series_folds(history, n_splits)):
        train_ds = create_tf_dataset(
            data.X_train, data.y_train, batch_size=BATCH_SIZE,
            shuffle=True, seed=RANDOM_SEED + fold, reshuffle_each_iteration=False,
        )
        val_ds = create_tf_dataset(data.X_val, data.y_val, batch_size=BATCH_SIZE, shuffle=False)
        datasets.append((train_ds, val_ds, data.X_train.shape[1:], data.scaler))

    def objective(filters, lstm_units_1, lstm_units_2, lstm_units_3,
                  dropout_rate, learning_rate, epochs):
        cv_errors = []
        for fold, (train_ds, val_ds, input_shape, scaler) in enumerate(datasets):
            reset_model_state(RANDOM_SEED + fold)
            model = build_cnn_lstm_model(
                input_shape=input_shape,
                filters=int(filters),
                lstm_units=(int(lstm_units_1), int(lstm_units_2), int(lstm_units_3)),
                dropout_rate=dropout_rate,
                learning_rate=learning_rate,
            )
            history = model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=int(epochs),
                callbacks=[
                    tf.keras.callbacks.EarlyStopping(
                        monitor='val_loss', patience=EARLY_STOPPING_PATIENCE,
                    ),
                    tf.keras.callbacks.TerminateOnNaN(),
                ],
                verbose=0,
            )
            losses = np.asarray(history.history.get('val_loss', []))
            finite_losses = losses[np.isfinite(losses)]
            if not finite_losses.size:
                raise RuntimeError(f"超参数试验的 Fold {fold} 未得到有限的验证损失。")
            # 前一日收盘价会在预测与实际值相减时抵消，只需还原缩放倍率。
            cv_errors.append(np.sqrt(finite_losses.min()) / scaler.scale_[TARGET_IDX])
            del model, history
        return -float(np.mean(cv_errors))

    optimizer = BayesianOptimization(f=objective, pbounds=BO_PBOUNDS, random_state=RANDOM_SEED)
    logger.info(f"贝叶斯优化开始: init_points={BO_INIT_POINTS}, n_iter={BO_N_ITER}")
    optimizer.maximize(init_points=BO_INIT_POINTS, n_iter=BO_N_ITER)

    best_params = dict(optimizer.max['params'])
    for param in ('filters', 'lstm_units_1', 'lstm_units_2', 'lstm_units_3', 'epochs'):
        best_params[param] = int(best_params[param])
    logger.info(f"最优参数: {best_params}，平均验证 RMSE: {-optimizer.max['target']:.6f}")
    return best_params
