"""
完整流水线入口 — 从头到尾运行：合并 → 清洗 → 训练 → 评估
用法:
    python run_pipeline.py              # 完整流水线
    python run_pipeline.py --skip-merge  # 跳过合并步骤
    python run_pipeline.py --stock 万科A  # 只处理单只股票
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import INDICATORS_DIR, MERGED_DIR, CLEANED_DIR, STOCK_NAMES
from src.data_merge import merge_indicators_to_stocks
from src.data_cleaning import clean_all
from src.train import train_single_stock
from src.gpu_config import configure_gpu
from src.utils import setup_logging


def run_full_pipeline(stocks=None, skip_merge=False, skip_cleaning=False):
    logger = setup_logging()
    stocks = STOCK_NAMES if stocks is None else list(dict.fromkeys(stocks))

    # 步骤 1: 数据合并
    if not skip_merge:
        logger.info("=" * 60)
        logger.info("步骤 1/3: 数据合并")
        logger.info("=" * 60)
        if not os.path.isdir(INDICATORS_DIR) or not os.listdir(INDICATORS_DIR):
            logger.error(f"指标数据目录为空或不存在: {INDICATORS_DIR}")
            logger.error("请先将原始数据放入 data/indicators/ 目录")
            return
        merge_indicators_to_stocks(stocks=stocks)
    else:
        logger.info("跳过数据合并步骤。")

    # 步骤 2: 数据清洗
    if not skip_cleaning:
        logger.info("=" * 60)
        logger.info("步骤 2/3: 数据清洗")
        logger.info("=" * 60)
        try:
            refreshed = set(clean_all(merge_dir=MERGED_DIR, save_plots=False, stocks=stocks))
        except OSError as error:
            logger.error(f"数据清洗未执行：{error}")
            return
        stocks = [stock for stock in stocks if stock in refreshed]
        if not stocks:
            logger.error("本次没有成功清洗的股票，停止训练。")
            return
    else:
        logger.info("跳过数据清洗步骤。")
        if not os.path.isdir(CLEANED_DIR):
            logger.error(f"清洗后数据目录不存在或不是目录：{CLEANED_DIR}")
            return

    # 步骤 3: 模型训练
    logger.info("=" * 60)
    logger.info("步骤 3/3: 模型训练（GPU 加速）")
    logger.info("=" * 60)

    for stock in stocks:
        file_path = os.path.join(CLEANED_DIR, f'cleaned_{stock}.xlsx')
        if not os.path.exists(file_path):
            logger.warning(f"跳过 {stock}：清洗后数据不存在")
            continue
        train_single_stock(file_path, stock_name=stock)

    logger.info("=" * 60)
    logger.info("流水线执行完毕！")
    logger.info("=" * 60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CNN-LSTM-GPU 完整流水线')
    parser.add_argument('--skip-merge', action='store_true', help='跳过数据合并')
    parser.add_argument('--skip-cleaning', action='store_true', help='跳过数据清洗')
    parser.add_argument('--stock', type=str, default=None, help='只处理指定股票')
    args = parser.parse_args()

    configure_gpu()

    stocks = [args.stock] if args.stock else None
    run_full_pipeline(
        stocks=stocks,
        skip_merge=args.skip_merge,
        skip_cleaning=args.skip_cleaning,
    )
