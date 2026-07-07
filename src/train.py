"""
训练模块 — GPU 加速的 K-Fold 交叉验证训练
支持早停、学习率衰减、ModelCheckpoint、TensorBoard
"""

import os
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold

from src.config import (
    CLEANED_DIR, MODEL_DIR, RESULTS_DIR, FIGURES_DIR,
    FEATURES, TARGET_COL, WINDOW, N_SPLITS, RANDOM_SEED,
    BATCH_SIZE, EPOCHS, EARLY_STOPPING_PATIENCE,
    REDUCE_LR_PATIENCE, REDUCE_LR_FACTOR,
)
from src.model import build_cnn_lstm_model
from src.data_loader import load_and_preprocess, create_tf_dataset, inverse_transform_and_diff
from src.utils import setup_logging, configure_matplotlib, wavelet_denoising
from src.gpu_config import configure_gpu

configure_matplotlib()
logger = setup_logging()


def train_single_stock(file_path, stock_name=None, epochs=EPOCHS, batch_size=BATCH_SIZE):
    """
    对单只股票执行完整训练流程（含 5-Fold CV）。

    Args:
        file_path: cleaned_*.xlsx 路径
        stock_name: 股票名称（用于输出目录）
        epochs: 训练轮数
        batch_size: 批次大小

    Returns:
        results: 包含评估指标和最佳模型的 dict
    """
    if stock_name is None:
        stock_name = os.path.splitext(os.path.basename(file_path))[0].replace('cleaned_', '')

    logger.info(f"{'='*60}")
    logger.info(f"训练股票: {stock_name}")
    logger.info(f"{'='*60}")

    # ---- 1. 数据加载与预处理 ----
    if not os.path.exists(file_path):
        logger.error(f"文件不存在: {file_path}")
        return None

    X_seq, y_seq, dates_seq, scaler, df = load_and_preprocess(file_path)
    logger.info(f"数据形状: X={X_seq.shape}, y={y_seq.shape}")

    # ---- 2. K-Fold 交叉验证 ----
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    cv_scores = []
    fold_metrics_list = []
    best_model = None
    best_loss = float('inf')
    best_fold = 0

    # 创建输出目录
    stock_model_dir = os.path.join(MODEL_DIR, stock_name)
    stock_results_dir = os.path.join(RESULTS_DIR, stock_name)
    stock_figures_dir = os.path.join(FIGURES_DIR, stock_name)
    os.makedirs(stock_model_dir, exist_ok=True)
    os.makedirs(stock_results_dir, exist_ok=True)
    os.makedirs(stock_figures_dir, exist_ok=True)

    input_shape = (WINDOW, len(FEATURES), 1)

    for fold, (train_idx, test_idx) in enumerate(kf.split(X_seq)):
        logger.info(f"--- Fold {fold + 1}/{N_SPLITS} ---")
        X_train, X_test = X_seq[train_idx], X_seq[test_idx]
        y_train, y_test = y_seq[train_idx], y_seq[test_idx]
        dates_test = dates_seq[test_idx]

        # ---- 构建 tf.data 管道 ----
        train_ds = create_tf_dataset(X_train, y_train, batch_size=batch_size, shuffle=True)
        test_ds = create_tf_dataset(X_test, y_test, batch_size=batch_size, shuffle=False)

        # ---- 构建模型 ----
        model = build_cnn_lstm_model(input_shape=input_shape)
        model.summary(print_fn=lambda x: logger.info(x))

        # ---- 回调函数 ----
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss', patience=EARLY_STOPPING_PATIENCE,
                restore_best_weights=True, verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss', factor=REDUCE_LR_FACTOR,
                patience=REDUCE_LR_PATIENCE, min_lr=1e-7, verbose=1
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=os.path.join(stock_model_dir, f'model_fold_{fold}.keras'),
                monitor='val_loss', save_best_only=True, verbose=1
            ),
            tf.keras.callbacks.TensorBoard(
                log_dir=os.path.join('outputs', 'logs', stock_name, f'fold_{fold}'),
                histogram_freq=0, update_freq='epoch'
            ),
            tf.keras.callbacks.TerminateOnNaN(),
        ]

        # ---- 训练 ----
        history = model.fit(
            train_ds,
            validation_data=test_ds,
            epochs=epochs,
            callbacks=callbacks,
            verbose=2,
        )

        # ---- 评估 ----
        test_loss = model.evaluate(test_ds, verbose=0)
        cv_scores.append(test_loss)

        # ---- 全量预测（用于绘图和指标） ----
        all_ds = create_tf_dataset(X_seq, y_seq, batch_size=batch_size, shuffle=False)
        all_predictions = model.predict(all_ds, verbose=0).flatten()

        # 反归一化 + 反差分
        pred_original, actual_original = inverse_transform_and_diff(
            all_predictions, y_seq, scaler, df, dates_seq
        )

        # ---- 评估指标 ----
        metrics = _compute_metrics(actual_original, pred_original, dates_seq, dates_test)
        fold_metrics_list.append(metrics)

        logger.info(
            f"Fold {fold}: loss={test_loss:.6f}, RMSE={metrics['RMSE']:.4f}, "
            f"MAPE={metrics['MAPE (%)']:.2f}%, R2={metrics['R2']:.4f}, "
            f"DirAcc={metrics['Direction Accuracy (%)']:.2f}%"
        )

        # ---- 保存预测图 ----
        _save_prediction_plot(dates_seq, actual_original, pred_original,
                             stock_figures_dir, fold)
        _save_denoised_comparison_plot(scaler, df, stock_figures_dir)

        # ---- 保存当前 fold 模型 ----
        model.save(os.path.join(stock_model_dir, f'model_fold_{fold}.keras'))

        if test_loss < best_loss:
            best_loss = test_loss
            best_model = model
            best_fold = fold

    # ---- 保存最佳模型 ----
    _save_best_model(best_model, scaler, stock_model_dir, stock_name)

    # ---- 汇总结果 ----
    avg_loss = np.mean(cv_scores)
    logger.info(f"交叉验证平均损失: {avg_loss:.6f}, 最佳 Fold: {best_fold}")

    # 保存到 Excel
    _save_results_excel(stock_results_dir, stock_name, fold_metrics_list,
                        dates_seq, pred_original, actual_original)

    return {
        'name': stock_name,
        'avg_loss': avg_loss,
        'best_fold': best_fold,
        'fold_metrics': fold_metrics_list,
    }


def _compute_metrics(actual, predicted, all_dates, test_dates):
    """计算完整评估指标。"""
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

    mse = mean_squared_error(actual, predicted)
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((actual - predicted) / np.maximum(actual, 1e-10))) * 100
    r2 = r2_score(actual, predicted)

    # 测试集涨跌方向准确率
    test_indices = [np.where(all_dates == d)[0][0] for d in test_dates]
    test_actual = actual[test_indices]
    test_pred = predicted[test_indices]
    actual_dir = np.sign(np.diff(test_actual))
    pred_dir = np.sign(np.diff(test_pred))
    dir_acc = np.sum(actual_dir == pred_dir) / max(len(actual_dir), 1) * 100

    return {
        'MSE': mse, 'MAE': mae, 'RMSE': rmse,
        'MAPE (%)': mape, 'R2': r2, 'Direction Accuracy (%)': dir_acc,
    }


def _save_prediction_plot(dates, actual, predicted, out_dir, fold):
    """保存预测结果对比图。"""
    plt.figure(figsize=(12, 6))
    plt.plot(dates, actual, label='Actual', color='blue', alpha=0.7)
    plt.plot(dates, predicted, label='Predicted', color='red', alpha=0.7)
    plt.xlabel('Date')
    plt.ylabel('Closing Price')
    plt.title(f'CNN-LSTM Stock Price Prediction (Fold {fold})')
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'prediction_fold_{fold}.png'), dpi=120)
    plt.close()


def _save_denoised_comparison_plot(scaler, df, out_dir):
    """保存小波去噪前后对比图。"""
    import pywt
    features = FEATURES
    df_diff = df[features].diff().dropna()
    denoised = np.apply_along_axis(wavelet_denoising, axis=0, arr=df_diff.values)

    plt.figure(figsize=(12, 6))
    plt.plot(df_diff.index, df_diff['收盘价'], label='Original (differenced)',
             color='blue', alpha=0.5)
    plt.plot(df_diff.index, denoised[:, 1], label='Denoised',
             color='red')
    plt.xlabel('Date')
    plt.ylabel('Differenced Closing Price')
    plt.title('Wavelet Denoising Comparison')
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'denoising_comparison.png'), dpi=120)
    plt.close()


def _save_best_model(model, scaler, out_dir, stock_name):
    """保存最佳模型（.keras 格式 + scaler）。"""
    # Keras 格式
    model.save(os.path.join(out_dir, f'best_model_{stock_name}.keras'))

    # Scaler
    with open(os.path.join(out_dir, 'scaler.pkl'), 'wb') as f:
        pickle.dump(scaler, f)

    logger.info(f"最佳模型已保存至 {out_dir}")


def _save_results_excel(out_dir, stock_name, fold_metrics, dates, pred, actual):
    """将评估指标和预测结果写入 Excel。"""
    filepath = os.path.join(out_dir, f'{stock_name}_results.xlsx')
    with pd.ExcelWriter(filepath) as writer:
        df_metrics = pd.DataFrame(fold_metrics)
        df_metrics.index.name = 'Fold'
        df_metrics.to_excel(writer, sheet_name='Metrics')

        df_pred = pd.DataFrame({
            'Date': dates,
            'Actual': actual,
            'Predicted': pred,
        })
        df_pred.to_excel(writer, sheet_name='Predictions', index=False)

    logger.info(f"结果已保存至 {filepath}")
