"""按时间推进的 CNN-LSTM 训练和验证。"""

import os
from pathlib import Path
import pickle
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import (
    MODEL_DIR, RESULTS_DIR, FIGURES_DIR, LOGS_DIR, SCALER_ARCHIVE_MEMBER,
    FEATURES, TARGET_IDX, N_SPLITS, RANDOM_SEED, BATCH_SIZE, EPOCHS,
    EARLY_STOPPING_PATIENCE, REDUCE_LR_PATIENCE, REDUCE_LR_FACTOR,
)
from src.data_loader import (
    create_tf_dataset, inverse_close_change, iter_time_series_folds,
    load_history, make_feature_windows,
)
from src.model import build_cnn_lstm_model, reset_model_state
from src.utils import configure_matplotlib, setup_logging


def train_single_stock(file_path, stock_name=None, epochs=EPOCHS, batch_size=BATCH_SIZE):
    """训练各折模型，按验证集价格 RMSE 选出最佳模型。"""
    configure_matplotlib()
    logger = setup_logging()
    if stock_name is None:
        stock_name = Path(file_path).stem.removeprefix('cleaned_')
    if not os.path.exists(file_path):
        logger.error(f"文件不存在: {file_path}")
        return None
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs 和 batch_size 必须为正整数。")

    df = load_history(file_path)
    logger.info(f"训练股票: {stock_name}，有效交易记录: {len(df)}")

    stock_model_dir = Path(MODEL_DIR) / stock_name
    stock_results_dir = Path(RESULTS_DIR) / stock_name
    stock_figures_dir = Path(FIGURES_DIR) / stock_name
    for directory in (stock_model_dir, stock_results_dir, stock_figures_dir):
        directory.mkdir(parents=True, exist_ok=True)

    cv_scores = []
    fold_metrics = []
    validation_predictions = []
    best_rmse = float('inf')
    best_fold = None

    with TemporaryDirectory(prefix='.training-', dir=stock_model_dir) as staging:
        staging = Path(staging)
        figure_stage = staging / 'figures'
        figure_stage.mkdir()
        for fold, data in enumerate(iter_time_series_folds(df, N_SPLITS)):
            logger.info(f"Fold {fold + 1}/{N_SPLITS}: 训练 {len(data.y_train)}，验证 {len(data.y_val)}")
            reset_model_state(RANDOM_SEED + fold)
            train_ds = create_tf_dataset(
                data.X_train, data.y_train, batch_size=batch_size,
                shuffle=True, seed=RANDOM_SEED + fold,
            )
            val_ds = create_tf_dataset(
                data.X_val, data.y_val, batch_size=batch_size, shuffle=False,
            )

            model = build_cnn_lstm_model(input_shape=data.X_train.shape[1:])
            if fold == 0:
                model.summary(print_fn=logger.info)
            early_stopping = tf.keras.callbacks.EarlyStopping(
                monitor='val_loss', patience=EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
            )
            history = model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=epochs,
                callbacks=[
                    early_stopping,
                    tf.keras.callbacks.ReduceLROnPlateau(
                        monitor='val_loss', factor=REDUCE_LR_FACTOR,
                        patience=REDUCE_LR_PATIENCE, min_lr=1e-7,
                    ),
                    tf.keras.callbacks.TensorBoard(
                        log_dir=str(Path(LOGS_DIR) / stock_name / f'fold_{fold}'),
                        histogram_freq=0, update_freq='epoch',
                    ),
                    tf.keras.callbacks.TerminateOnNaN(),
                ],
                verbose=2,
            )
            losses = history.history.get('val_loss', [])
            if not losses or not np.isfinite(losses[early_stopping.best_epoch]):
                raise RuntimeError(f"{stock_name} Fold {fold} 未得到有限的验证损失。")
            # 兼容在达到最大轮数时不会自动还原最佳权重的 Keras 版本。
            model.set_weights(early_stopping.best_weights)

            scaled_prediction = model.predict(val_ds, verbose=0).reshape(-1)
            if not np.isfinite(scaled_prediction).all():
                raise RuntimeError(f"{stock_name} Fold {fold} 得到非有限验证预测。")
            prediction = data.previous_close + inverse_close_change(
                scaled_prediction, data.scaler,
            )
            loss = float(np.mean((data.y_val - scaled_prediction) ** 2, dtype=np.float64))
            metrics = _compute_metrics(data.actual, prediction, data.previous_close)
            cv_scores.append(loss)
            fold_metrics.append(metrics)
            validation_predictions.append(pd.DataFrame({
                'Fold': fold,
                'Date': data.dates,
                'Actual': data.actual,
                'Predicted': prediction,
            }))
            logger.info(
                f"Fold {fold}: loss={loss:.6f}, RMSE={metrics['RMSE']:.4f}, "
                f"Direction Accuracy={metrics['Direction Accuracy (%)']:.2f}%"
            )
            _save_prediction_plot(data.dates, data.actual, prediction, figure_stage, fold)

            fold_path = staging / f'model_fold_{fold}.keras'
            model.save(fold_path)
            scaler_bytes = pickle.dumps(data.scaler)
            with ZipFile(fold_path, 'a') as archive:
                archive.writestr(SCALER_ARCHIVE_MEMBER, scaler_bytes)

            if metrics['RMSE'] < best_rmse:
                best_rmse = metrics['RMSE']
                best_fold = fold
                (staging / 'scaler.pkl').write_bytes(scaler_bytes)

            # Keras callback、History 和 Model 互相引用，释放后再构建下一折。
            del model, early_stopping, history

        best_filename = f'best_model_{stock_name}.keras'
        shutil.copyfile(staging / f'model_fold_{best_fold}.keras', staging / best_filename)
        _save_denoised_comparison_plot(df, figure_stage)
        report_path = _save_results_excel(staging, stock_name, fold_metrics, validation_predictions)
        for path in sorted(figure_stage.glob('*.png')):
            path.replace(stock_figures_dir / path.name)
        report_path.replace(stock_results_dir / report_path.name)
        for path in sorted(staging.glob('model_fold_*.keras')):
            path.replace(stock_model_dir / path.name)
        (staging / best_filename).replace(stock_model_dir / best_filename)
        (staging / 'scaler.pkl').replace(stock_model_dir / 'scaler.pkl')

    avg_loss = float(np.mean(cv_scores))
    logger.info(f"平均归一化验证损失: {avg_loss:.6f}，最佳 Fold: {best_fold}，RMSE: {best_rmse:.4f}")

    return {
        'name': stock_name,
        'avg_loss': avg_loss,
        'best_fold': best_fold,
        'fold_metrics': fold_metrics,
    }


def _compute_metrics(actual, predicted, previous_close):
    """在各折验证日期按实际价格计分，以同一上一日收盘价判断方向。"""
    mse = mean_squared_error(actual, predicted)
    actual_direction = np.sign(actual - previous_close)
    predicted_direction = np.sign(predicted - previous_close)
    return {
        'MSE': mse,
        'MAE': mean_absolute_error(actual, predicted),
        'RMSE': np.sqrt(mse),
        'MAPE (%)': 100 * np.mean(np.abs((actual - predicted) / actual)),
        'R2': r2_score(actual, predicted) if len(actual) > 1 else np.nan,
        'Direction Accuracy (%)': 100 * np.mean(actual_direction == predicted_direction),
    }


def _save_prediction_plot(dates, actual, predicted, out_dir, fold):
    """保存当前验证折预测图。"""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(dates, actual, label='Actual', color='blue', alpha=0.7)
    ax.plot(dates, predicted, label='Predicted', color='red', alpha=0.7)
    ax.set(xlabel='Date', ylabel='Closing Price', title=f'Validation Predictions (Fold {fold})')
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_dir / f'prediction_fold_{fold}.png', dpi=120)
    plt.close(fig)


def _save_denoised_comparison_plot(df, out_dir):
    """对比各输入窗口的末端差分在小波处理前后的值。"""
    differences = df[FEATURES].diff().iloc[1:]
    windows = make_feature_windows(differences.to_numpy())
    endpoints = differences.iloc[len(differences) - len(windows):]
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(endpoints.index, endpoints.iloc[:, TARGET_IDX], label='Original difference', alpha=0.5)
    ax.plot(endpoints.index, windows[:, -1, TARGET_IDX], label='Denoised window endpoint')
    ax.set(xlabel='Date', ylabel='Differenced Closing Price', title='Wavelet Denoising Comparison')
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_dir / 'denoising_comparison.png', dpi=120)
    plt.close(fig)


def _save_results_excel(out_dir, stock_name, fold_metrics, validation_predictions):
    """将每折的验证指标和预测结果写入 Excel。"""
    filepath = out_dir / f'{stock_name}_results.xlsx'
    with pd.ExcelWriter(filepath) as writer:
        metrics = pd.DataFrame(fold_metrics).rename_axis('Fold')
        metrics.to_excel(writer, sheet_name='Metrics')
        pd.concat(validation_predictions, ignore_index=True).to_excel(
            writer, sheet_name='Predictions', index=False,
        )
    return filepath
