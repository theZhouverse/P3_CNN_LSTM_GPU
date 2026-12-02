import logging

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def clean_workbook(tmp_path, monkeypatch):
    from src import utils

    monkeypatch.setattr(utils, 'setup_logging', lambda: logging.getLogger(__name__))
    from src.data_cleaning import clean_single_file

    def clean(frame, filename='stock.xlsx'):
        path = tmp_path / filename
        frame.to_excel(path, index=False)
        return clean_single_file(path).reset_index(drop=True)

    return clean


def test_cleaning_uses_only_earlier_observations(clean_workbook):
    dates = pd.date_range('2024-01-01', periods=24)
    prefix = pd.DataFrame({
        '日期': dates[:8],
        '布林带指标': [np.nan, 10, np.nan, 12, 13, 14, 15, np.nan],
        '涨跌幅': [10, 11, 12, 11, 10, 11, 11, 500],
        '收盘价': [101, 102, 103, 104, 105, 106, 107, 108],
    })
    future = pd.DataFrame({
        '日期': dates[8:],
        '布林带指标': 1000,
        '涨跌幅': 1000,
        '收盘价': 1000,
    })

    cleaned_prefix = clean_workbook(prefix.sample(frac=1, random_state=13))
    cleaned_full = clean_workbook(
        pd.concat([prefix, future]).sample(frac=1, random_state=20),
        'stock_with_future.xlsx',
    )

    pd.testing.assert_frame_equal(cleaned_prefix, cleaned_full.iloc[:len(prefix)])
    assert cleaned_prefix['日期'].tolist() == list(dates[:8])
    assert np.isnan(cleaned_prefix.loc[0, '布林带指标'])
    assert cleaned_prefix.loc[2, '布林带指标'] == 10
    assert cleaned_prefix.loc[7, '布林带指标'] == 15
    assert cleaned_prefix.loc[7, '涨跌幅'] == 11


def test_observed_closes_are_preserved_and_invalid_closes_remain_missing(clean_workbook):
    closes = [100, 101, 102, 103, 104, 1250, 105, np.nan, 0, -42, np.inf, 106, 107, 108, 109, 110]
    dates = pd.date_range('2024-01-01', periods=len(closes))
    frame = pd.DataFrame({'日期': dates, '收盘价': closes, '开盘价': 100})

    cleaned = clean_workbook(frame)

    np.testing.assert_array_equal(
        cleaned['收盘价'],
        [100, 101, 102, 103, 104, 1250, 105, np.nan, np.nan, np.nan, np.nan, 106, 107, 108, 109, 110],
    )


def test_invalid_daily_ranges_reuse_an_ordered_past_range(clean_workbook):
    frame = pd.DataFrame({
        '日期': pd.date_range('2024-01-01', periods=6),
        '日内最高价': [3, 10, 4, 3, 12, np.inf],
        '日内最低价': [6, 5, 12, np.nan, 7, 6],
    })

    cleaned = clean_workbook(frame)

    assert cleaned.loc[0, ['日内最高价', '日内最低价']].isna().all()
    assert cleaned.loc[1:, '日内最高价'].tolist() == [10, 10, 10, 12, 12]
    assert cleaned.loc[1:, '日内最低价'].tolist() == [5, 5, 5, 7, 7]
    assert (cleaned.loc[1:, '日内最高价'] >= cleaned.loc[1:, '日内最低价']).all()


def test_duplicate_dates_cannot_supply_a_same_day_fill(clean_workbook):
    frame = pd.DataFrame({
        '日期': pd.to_datetime(['2024-01-01', '2024-01-02', '2024-01-02', '2024-01-03']),
        '布林带指标': [10, 200, np.nan, np.nan],
        '收盘价': [50, 52, 53, 54],
    })

    cleaned = clean_workbook(frame)

    assert cleaned['布林带指标'].tolist() == [10, 200, 10, 200]
    assert cleaned['收盘价'].tolist() == [50, 52, 53, 54]


def test_recent_history_allows_a_sustained_price_change(clean_workbook):
    price = [10, 11] * 60 + [100, 101] * 11
    frame = pd.DataFrame({
        '日期': pd.date_range('2024-01-01', periods=len(price)),
        '开盘价': price,
    })

    cleaned = clean_workbook(frame)

    assert cleaned.loc[len(price) - 1, '开盘价'] == price[-1]
