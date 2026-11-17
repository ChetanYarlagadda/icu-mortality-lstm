import copy

import numpy as np
import pandas as pd
import pytest
import torch

from icumort import models
from icumort.explain import grouped_permutation_importance, shap_by_variable
from icumort.features import SeqTensors
from icumort.metrics import auroc
from icumort.models import GRUD, ModelSpec, TrainConfig, build, kept_epoch, predict_logits, to_device, train

torch.set_num_threads(2)


def _synthetic(n: int, seed: int) -> tuple[SeqTensors, np.ndarray]:
    """Variable 0 is measured more often in deaths; variable 1's value is higher in deaths; variable 2 is noise."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    mask = rng.random((n, 12, 3)) < np.where(y[:, None, None] == 1, [0.6, 0.3, 0.3], [0.15, 0.3, 0.3])
    x = rng.normal(size=(n, 12, 3)).astype(np.float32)
    x[:, :, 1] += 1.5 * y[:, None]
    x = np.where(mask, x, 0).astype(np.float32)
    delta = np.ones_like(x)
    return SeqTensors(x, x.copy(), mask.astype(np.float32), delta, rng.normal(size=(n, 2)).astype(np.float32)), y


def test_grud_uses_the_measurement_when_every_value_is_observed():
    cfg = TrainConfig(hidden=8)
    torch.manual_seed(0)
    m = GRUD(ModelSpec("GRU-D", "grud"), 3, 2, cfg)
    t, _ = _synthetic(5, 0)
    inp = to_device(t, torch.device("cpu"))
    inp["mask"][:] = 1.0
    other = dict(inp, x_ffill=inp["x_ffill"] + 100.0)  # last values must not matter when everything is measured
    m.eval()
    with torch.no_grad():
        assert torch.allclose(m(**inp), m(**other))
        assert m(**inp).shape == (5,)


def test_every_architecture_learns_a_simple_signal_on_cpu():
    fit_t, y_fit = _synthetic(600, 1)
    val_t, y_val = _synthetic(300, 2)
    dev = torch.device("cpu")
    fit, val = to_device(fit_t, dev), to_device(val_t, dev)
    cfg = TrainConfig(hidden=16, max_epochs=8, patience=8, lr=3e-3, batch_size=64)
    for spec in (ModelSpec("LSTM", "lstm"), ModelSpec("GRU-D", "grud"),
                 ModelSpec("process only", "gru", use_values=False, use_static=False)):
        model, hist = train(spec, cfg, fit, y_fit, val, y_val, seed=0)
        assert len(hist) == 8 and hist["val_loss"].notna().all()
        assert auroc(predict_logits(model, val), y_val) > 0.75, spec.name


def _script_val_losses(monkeypatch: pytest.MonkeyPatch, losses: list[float]) -> list[dict]:
    """Make ``train`` see the given validation losses (for y_val = 1) and record the weights after each epoch."""
    snapshots: list[dict] = []

    def fake_predict_logits(model, inputs, batch_size=1024):
        snapshots.append(copy.deepcopy(model.state_dict()))
        loss = losses[len(snapshots) - 1]
        logit = -np.log(np.expm1(loss)) if np.isfinite(loss) else np.nan  # BCE(logit, 1) = log(1 + exp(-logit))
        return np.full(inputs["x"].shape[0], logit, dtype=np.float32)

    monkeypatch.setattr(models, "predict_logits", fake_predict_logits)
    return snapshots


def _tiny_inputs() -> tuple[dict, np.ndarray, dict, np.ndarray]:
    fit_t, y_fit = _synthetic(64, 3)
    val_t, _ = _synthetic(16, 4)
    dev = torch.device("cpu")
    return to_device(fit_t, dev), y_fit, to_device(val_t, dev), np.ones(16, dtype=int)


def test_kept_epoch_replays_the_min_delta_rule():
    assert kept_epoch([0.5, 0.4, 0.3]) == 3
    assert kept_epoch([0.5, 0.4, 0.39995, 0.41]) == 2  # the argmin (epoch 3) is less than MIN_DELTA better
    assert kept_epoch([0.5, 0.4, 0.39995, 0.39988]) == 4  # measured against the kept best, not the last epoch
    assert kept_epoch([np.nan, 0.6, np.nan]) == 2
    with pytest.raises(ValueError, match="not finite"):
        kept_epoch([np.nan, np.nan])


def test_train_returns_the_weights_of_kept_epoch_not_of_the_argmin(monkeypatch):
    fit, y_fit, val, y_val = _tiny_inputs()
    # Epoch 3 has the lowest loss but beats epoch 2 by only 5e-5 < MIN_DELTA, so epoch 2's weights are kept.
    snapshots = _script_val_losses(monkeypatch, [0.5, 0.4, 0.4 - 5e-5, 0.45, 0.46, 0.47, 0.48, 0.49, 0.5, 0.5])
    cfg = TrainConfig(hidden=8, max_epochs=10, patience=5, batch_size=32)
    model, hist = train(ModelSpec("GRU", "gru"), cfg, fit, y_fit, val, y_val, seed=0)
    assert len(hist) == 7  # patience runs out 5 epochs after the kept epoch
    assert int(hist["val_loss"].idxmin()) + 1 == 3
    assert kept_epoch(hist["val_loss"]) == 2
    state = model.state_dict()
    assert all(torch.equal(state[k], snapshots[1][k]) for k in state)
    assert not all(torch.equal(state[k], snapshots[2][k]) for k in state)


def test_train_raises_a_clear_error_when_validation_loss_is_never_finite(monkeypatch):
    fit, y_fit, val, y_val = _tiny_inputs()
    _script_val_losses(monkeypatch, [np.nan] * 10)
    cfg = TrainConfig(hidden=8, max_epochs=10, patience=3, batch_size=32)
    with pytest.raises(ValueError, match="not finite"):
        train(ModelSpec("GRU", "gru"), cfg, fit, y_fit, val, y_val, seed=0)


def test_build_rejects_a_model_without_inputs():
    try:
        build(ModelSpec("none", "gru", use_values=False, use_process=False), 3, 2, TrainConfig())
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_grouped_permutation_importance_finds_the_informative_group():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 3))
    y = (rng.random(3000) < 1 / (1 + np.exp(-2 * X[:, 0]))).astype(int)

    def predict(g, perm):
        Xp = X.copy()
        if g is not None:
            Xp[:, int(g)] = X[perm, int(g)]
        return 1 / (1 + np.exp(-2 * Xp[:, 0]))

    imp = grouped_permutation_importance(predict, ["0", "1", "2"], y, n_repeats=2)
    assert imp.iloc[0]["variable"] == "0" and imp.iloc[0]["auroc_drop"] > 0.2
    assert imp.set_index("variable").loc[["1", "2"], "auroc_drop"].abs().max() < 1e-12


def test_shap_by_variable_sums_a_variables_features_before_averaging():
    contrib = np.array([[1.0, -1.0, 0.5, 0.0], [2.0, 0.0, -0.5, 0.0]])  # last column is the bias
    out = shap_by_variable(contrib, ["HR__min", "HR__max", "Age"]).set_index("variable")["mean_abs_shap"]
    assert out["HR"] == 1.0 and out["Age"] == 0.5
    assert isinstance(out, pd.Series)
