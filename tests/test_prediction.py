import pickle
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler

import run_predict
from src import data_loader
from src.config import BATCH_SIZE, FEATURES, TARGET_COL, TARGET_IDX, WINDOW
from src.predict import load_model_and_scaler, predict_from_dataframe, predict_next_day


class RecordingModel:
    def __init__(self):
        self.calls = []

    def predict(self, inputs, verbose=0, batch_size=None):
        self.calls.append((inputs.copy(), batch_size))
        return inputs[:, -1, TARGET_IDX, 0].reshape(-1, 1)


def _history(length):
    days = np.arange(length, dtype=float)
    values = np.column_stack([100 + days ** 2 + i * days for i in range(len(FEATURES))])
    return pd.DataFrame(values, columns=FEATURES, index=pd.date_range('2024-01-01', periods=length))


def _scaler(causal):
    scaler = MinMaxScaler().fit(np.tile([[-10.0], [100.0]], (1, len(FEATURES))))
    if causal:
        scaler.preprocessing_version_ = getattr(data_loader, 'PREPROCESSING_VERSION', 2)
    return scaler


def test_next_day_uses_most_recent_window_and_previous_close():
    history = _history(WINDOW + 4)
    scaler = _scaler(causal=True)
    model = RecordingModel()

    result = predict_next_day(model, scaler, history.iloc[::-1])

    differences = np.diff(history.iloc[-WINDOW - 1:].to_numpy(), axis=0)
    expected = data_loader.scale_feature_windows(data_loader.make_feature_windows(differences), scaler)
    inputs, batch_size = model.calls[0]
    np.testing.assert_allclose(inputs, expected)
    assert batch_size == BATCH_SIZE
    expected_change = data_loader.inverse_close_change(expected[:, -1, TARGET_IDX, 0], scaler)[0]
    assert result == pytest.approx(history[TARGET_COL].iloc[-1] + expected_change)


def test_marked_next_day_requires_enough_prices_for_differences():
    with pytest.raises(ValueError, match=str(WINDOW + 1)):
        predict_next_day(RecordingModel(), _scaler(causal=True), _history(WINDOW))


def test_backtest_batches_predictions_and_matches_next_day_on_prefixes():
    history = _history(WINDOW + 8)
    scaler = _scaler(causal=True)
    model = RecordingModel()

    predictions = predict_from_dataframe(model, scaler, history)

    assert len(predictions) == len(history) - WINDOW - 1
    assert len(model.calls) == 1
    assert model.calls[0][1] == BATCH_SIZE
    prefix_predictions = [
        predict_next_day(RecordingModel(), scaler, history.iloc[:end])
        for end in range(WINDOW + 1, len(history))
    ]
    np.testing.assert_allclose(predictions, prefix_predictions)

    revised = history.copy()
    revised.iloc[-3:, :] += 10000
    revised_predictions = predict_from_dataframe(RecordingModel(), scaler, revised)
    np.testing.assert_allclose(predictions[:-2], revised_predictions[:-2])


def test_legacy_keeps_seven_row_input_and_original_backtest_alignment():
    history = _history(WINDOW + 3)
    scaler = _scaler(causal=False)
    model = RecordingModel()

    next_price = predict_next_day(model, scaler, history.iloc[:WINDOW])

    assert next_price == pytest.approx(2 * history[TARGET_COL].iloc[WINDOW - 1])
    model.calls.clear()
    predictions = predict_from_dataframe(model, scaler, history)
    np.testing.assert_allclose(predictions, 2 * history[TARGET_COL].iloc[WINDOW - 1:-1])
    assert predictions.dtype == np.float32
    assert len(model.calls) == 1


def test_model_can_load_its_embedded_scaler_without_a_sidecar(monkeypatch, tmp_path):
    archive_path = tmp_path / 'best_model_test.keras'
    scaler = _scaler(causal=True)
    with ZipFile(archive_path, 'w') as archive:
        archive.writestr('preprocessing/scaler.pkl', pickle.dumps(scaler))
    monkeypatch.setattr(tf.keras.models, 'load_model', lambda *_args, **_kw: RecordingModel())

    model, loaded_scaler = load_model_and_scaler(tmp_path, 'test')

    assert loaded_scaler.preprocessing_version_ == scaler.preprocessing_version_
    history = _history(WINDOW + 1)
    assert np.isfinite(predict_next_day(model, loaded_scaler, history))


def test_cli_rejects_explicit_missing_file(monkeypatch, tmp_path, capsys):
    missing = tmp_path / 'missing.xlsx'
    monkeypatch.setattr(sys, 'argv', ['run_predict.py', '--stock', 'test', '--data', str(missing)])
    monkeypatch.setattr(run_predict, 'configure_gpu', lambda: None)
    monkeypatch.setattr(run_predict, 'load_model_and_scaler', lambda *_: (RecordingModel(), _scaler(False)))

    with pytest.raises(SystemExit) as error:
        run_predict.main()

    assert error.value.code != 0
    assert str(missing) in capsys.readouterr().err
