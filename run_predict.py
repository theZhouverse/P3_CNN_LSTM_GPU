"""
预测入口 — 加载已训练模型对新数据预测
用法:
    python run_predict.py --stock 万科A
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import CLEANED_DIR, MODEL_DIR, WINDOW
from src.predict import load_model_and_scaler, predict_next_day, uses_causal_preprocessing
from src.gpu_config import configure_gpu
from src.utils import setup_logging


def main():
    parser = argparse.ArgumentParser(description='CNN-LSTM-GPU 预测')
    parser.add_argument('--stock', type=str, required=True, help='股票名称')
    parser.add_argument('--data', type=str, default=None,
                        help=(f'包含 9 个指标列的 Excel 路径，新版至少 {WINDOW + 1} 行，'
                              f'旧版 {WINDOW} 行。默认使用清洗历史，旧版使用示例。'))
    args = parser.parse_args()

    if args.data is not None and not os.path.isfile(args.data):
        parser.error(f'输入文件不存在: {args.data}')

    configure_gpu()
    logger = setup_logging()

    # 加载模型
    model_dir = os.path.join(MODEL_DIR, args.stock)
    model, scaler = load_model_and_scaler(model_dir, args.stock)

    # 加载或构造输入数据
    import pandas as pd

    data_path = args.data
    if data_path is None and uses_causal_preprocessing(scaler):
        data_path = os.path.join(CLEANED_DIR, f'cleaned_{args.stock}.xlsx')
        if not os.path.isfile(data_path):
            parser.error(f'历史文件不存在: {data_path}。请使用 --data 指定 Excel 文件。')

    if data_path is not None:
        data_df = pd.read_excel(data_path)
        logger.info(f"从文件加载数据: {data_path}")
    else:
        # 使用演示数据
        logger.info("使用内置演示数据")
        data_df = pd.DataFrame({
            '开盘价': [13.20, 13.25, 13.01, 13.30, 13.04, 12.54, 12.23],
            '收盘价': [13.32, 13.02, 13.46, 13.05, 12.61, 12.18, 12.14],
            '日内最高价': [13.43, 13.54, 13.95, 13.46, 13.33, 12.60, 12.48],
            '日内最低价': [12.81, 13.00, 12.98, 13.03, 12.50, 12.02, 11.92],
            '成交额': [4.66e8, 4.52e8, 8.52e8, 4.53e8, 4.57e8, 4.34e8, 4.11e8],
            '换手率': [2.22, 2.13, 3.94, 2.14, 2.22, 2.23, 2.10],
            '涨跌幅': [1.45, -2.25, 3.38, -3.05, -3.37, -3.41, -0.33],
            '顺势指标CCI': [-127.13, -114.63, -47.38, -91.42, -146.57, -201.74, -172.32],
            '布林带指标': [13.71, 13.68, 13.64, 13.61, 13.58, 13.51, 13.43],
        })

    predicted = predict_next_day(model, scaler, data_df)
    logger.info(f"预测下一交易日收盘价: {predicted:.4f}")


if __name__ == '__main__':
    main()
