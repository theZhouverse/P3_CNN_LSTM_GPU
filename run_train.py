"""
训练入口 — 训练单只或全部股票
用法:
    python run_train.py              # 训练全部股票
    python run_train.py --stock 万科A  # 训练指定股票
"""

import os
import sys
import argparse
import time

# 确保项目根目录在 sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import CLEANED_DIR, STOCK_NAMES
from src.train import train_single_stock
from src.gpu_config import configure_gpu
from src.utils import setup_logging


def main():
    parser = argparse.ArgumentParser(description='CNN-LSTM-GPU 训练')
    parser.add_argument('--stock', type=str, default=None,
                        help='指定股票名称（默认训练全部）')
    parser.add_argument('--epochs', type=int, default=None,
                        help='训练轮数（覆盖默认值）')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='批次大小（覆盖默认值）')
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error('--epochs 必须为正整数')
    if args.batch_size is not None and args.batch_size < 1:
        parser.error('--batch-size 必须为正整数')

    # 配置 GPU
    gpu_info = configure_gpu()
    logger = setup_logging()
    logger.info(f"GPU 配置: {gpu_info}")

    # 确定要训练的股票列表
    if args.stock:
        stocks = [args.stock]
    else:
        stocks = STOCK_NAMES

    logger.info(f"共 {len(stocks)} 只股票待训练")

    total_start = time.time()
    results_summary = []

    for stock in stocks:
        file_path = os.path.join(CLEANED_DIR, f'cleaned_{stock}.xlsx')
        if not os.path.exists(file_path):
            logger.warning(f"跳过 {stock}：文件不存在 {file_path}")
            continue

        stock_start = time.time()

        train_kwargs = {}
        if args.epochs is not None:
            train_kwargs['epochs'] = args.epochs
        if args.batch_size is not None:
            train_kwargs['batch_size'] = args.batch_size

        result = train_single_stock(file_path, stock_name=stock, **train_kwargs)

        elapsed = time.time() - stock_start
        if result:
            results_summary.append(result)
            logger.info(f"[{stock}] 完成，耗时 {elapsed:.1f}s, "
                        f"CV Avg Loss={result['avg_loss']:.6f}")
        else:
            logger.error(f"[{stock}] 训练失败")

    total_elapsed = time.time() - total_start
    logger.info(f"{'='*60}")
    logger.info(f"全部训练完成！共 {len(results_summary)}/{len(stocks)} 成功，"
                f"总耗时 {total_elapsed:.1f}s ({total_elapsed/60:.1f}min)")


if __name__ == '__main__':
    main()
