"""
步骤1：数据合并 — 将按指标组织的 Excel 文件合并为按股票组织的文件
"""

import os
import pandas as pd

from src.config import INDICATORS_DIR, MERGED_DIR, FEATURES, STOCK_NAMES
from src.utils import setup_logging

logger = setup_logging()


def merge_indicators_to_stocks(stocks=None):
    """
    从 INDICATORS_DIR 读取 9 个指标文件，合并为每只股票一个 Excel。
    结果保存到 MERGED_DIR，返回成功写入的股票数。
    stocks 为 None 时处理配置中的所有股票。
    """
    os.makedirs(MERGED_DIR, exist_ok=True)

    selected = set(STOCK_NAMES if stocks is None else stocks)
    stock_data = {stock: pd.DataFrame() for stock in STOCK_NAMES if stock in selected}

    for indicator in FEATURES:
        filename = f'{indicator}.xlsx'
        filepath = os.path.join(INDICATORS_DIR, filename)

        if not os.path.exists(filepath):
            logger.warning(f"文件不存在: {filepath}，跳过。")
            continue

        try:
            df = pd.read_excel(filepath)
            df.set_index('日期', inplace=True)

            for stock in stock_data:
                if stock in df.columns:
                    stock_data[stock][indicator] = df[stock]
                else:
                    logger.warning(f"  '{indicator}' 中缺少股票 '{stock}'")

        except Exception as e:
            logger.error(f"处理 {filename} 时出错: {e}")

    # 保存每只股票的数据
    saved_count = 0
    for stock, data in stock_data.items():
        if data.empty:
            logger.warning(f"{stock} 数据为空，跳过保存。")
            continue

        output_path = os.path.join(MERGED_DIR, f'{stock}.xlsx')
        data.to_excel(output_path)
        saved_count += 1

    logger.info(f"数据合并完成：{saved_count}/{len(stock_data)} 只股票已保存到 {MERGED_DIR}")
    return saved_count


if __name__ == '__main__':
    merge_indicators_to_stocks()
