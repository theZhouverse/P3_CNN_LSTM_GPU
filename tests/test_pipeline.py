import logging
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd
import pytest


@pytest.fixture
def pipeline_in_temp(tmp_path, monkeypatch):
    from src import utils

    monkeypatch.setattr(utils, 'setup_logging', lambda: logging.getLogger(__name__))
    trained = []
    train = SimpleNamespace(train_single_stock=lambda path, stock_name: trained.append(stock_name))
    monkeypatch.setitem(sys.modules, 'src.train', train)
    monkeypatch.setitem(sys.modules, 'src.gpu_config', SimpleNamespace(configure_gpu=lambda: None))
    spec = spec_from_file_location('pipeline_in_temp', Path(__file__).resolve().parents[1] / 'run_pipeline.py')
    pipeline = module_from_spec(spec)
    spec.loader.exec_module(pipeline)

    from src import data_cleaning, data_merge

    indicators = tmp_path / 'indicators'
    merged = tmp_path / 'merged'
    cleaned = tmp_path / 'cleaned'
    for module, name, path in [
        (pipeline, 'INDICATORS_DIR', indicators), (data_merge, 'INDICATORS_DIR', indicators),
        (pipeline, 'MERGED_DIR', merged), (data_merge, 'MERGED_DIR', merged),
        (pipeline, 'CLEANED_DIR', cleaned), (data_cleaning, 'CLEANED_DIR', cleaned),
    ]:
        monkeypatch.setattr(module, name, path)
    monkeypatch.setattr(data_merge, 'STOCK_NAMES', ['万科A', '五粮液'])
    monkeypatch.setattr(data_merge, 'FEATURES', ['收盘价'])
    return pipeline, trained, indicators, merged, cleaned


def test_stock_selection_only_refreshes_requested_workbooks(pipeline_in_temp):
    pipeline, trained, indicators, merged, cleaned = pipeline_in_temp
    indicators.mkdir()
    merged.mkdir()
    cleaned.mkdir()
    pd.DataFrame({'日期': [pd.Timestamp('2024-01-02')], '万科A': [10], '五粮液': [20]}).to_excel(
        indicators / '收盘价.xlsx', index=False,
    )
    other_paths = [merged / '五粮液.xlsx', cleaned / 'cleaned_五粮液.xlsx']
    for path in other_paths:
        path.write_bytes(b'existing workbook')

    pipeline.run_full_pipeline(stocks=['万科A'])

    assert trained == ['万科A']
    assert (merged / '万科A.xlsx').is_file()
    assert (cleaned / 'cleaned_万科A.xlsx').is_file()
    assert [path.read_bytes() for path in other_paths] == [b'existing workbook'] * 2


def test_failed_cleaning_excludes_a_legacy_workbook_from_training(pipeline_in_temp):
    pipeline, trained, _, merged, cleaned = pipeline_in_temp
    merged.mkdir()
    cleaned.mkdir()
    (merged / '五粮液.xlsx').write_bytes(b'invalid workbook')
    pd.DataFrame({'日期': [pd.Timestamp('2024-01-02')], '收盘价': [10]}).to_excel(
        merged / '万科A.xlsx', index=False,
    )
    legacy = cleaned / 'cleaned_五粮液.xlsx'
    legacy.write_bytes(b'existing workbook')

    pipeline.run_full_pipeline(stocks=['五粮液', '万科A'], skip_merge=True)

    assert trained == ['万科A']
    assert legacy.read_bytes() == b'existing workbook'


def test_explicit_skip_cleaning_can_train_from_existing_workbook(pipeline_in_temp):
    pipeline, trained, _, _, cleaned = pipeline_in_temp
    cleaned.mkdir()
    (cleaned / 'cleaned_万科A.xlsx').write_bytes(b'existing workbook')

    pipeline.run_full_pipeline(stocks=['万科A'], skip_merge=True, skip_cleaning=True)

    assert trained == ['万科A']


def test_partial_cleaning_write_preserves_the_old_file(pipeline_in_temp, monkeypatch):
    pipeline, trained, _, merged, cleaned = pipeline_in_temp
    merged.mkdir()
    cleaned.mkdir()
    pd.DataFrame({'日期': [pd.Timestamp('2024-01-02')], '收盘价': [10]}).to_excel(
        merged / '万科A.xlsx', index=False,
    )
    legacy = cleaned / 'cleaned_万科A.xlsx'
    legacy.write_bytes(b'existing workbook')

    def fail_during_write(frame, path, **kwargs):
        Path(path).write_bytes(b'interrupted workbook')
        raise OSError('write failed')

    monkeypatch.setattr(pd.DataFrame, 'to_excel', fail_during_write)
    pipeline.run_full_pipeline(stocks=['万科A'], skip_merge=True)

    assert not trained
    assert legacy.read_bytes() == b'existing workbook'
    assert list(cleaned.iterdir()) == [legacy]


@pytest.mark.parametrize('skip_cleaning, missing_dir', [(False, 'merged'), (True, 'cleaned')])
def test_missing_input_directory_logs_error(pipeline_in_temp, caplog, skip_cleaning, missing_dir):
    pipeline, trained, _, _, _ = pipeline_in_temp

    pipeline.run_full_pipeline(stocks=['万科A'], skip_merge=True, skip_cleaning=skip_cleaning)

    assert not trained
    assert any(missing_dir in record.message and record.levelno == logging.ERROR for record in caplog.records)
