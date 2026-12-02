import numpy as np

from periodic_CALM import AnomalyDetector
from periodic_CALM.src.detector import _combine_flags


def test_default_combination_is_periodic_calm():
    assert AnomalyDetector(cycle_length=12).combination == "periodic_calm"


def test_periodic_calm_combines_both_alarm_signals():
    calm_flags = np.array([True, True, False, False])
    envelope_flags = np.array([True, False, True, False])

    combined = _combine_flags(
        calm_flags,
        envelope_flags,
        combination="periodic_calm",
    )

    np.testing.assert_array_equal(combined, [True, False, False, False])


def test_default_prediction_is_per_observation():
    cycle_length = 12
    train = np.tile(np.sin(np.arange(cycle_length)), 20)
    test = np.tile(np.sin(np.arange(cycle_length)), 5).astype(float)
    test[2] += 10.0

    result = AnomalyDetector(cycle_length=cycle_length).fit_predict(train, test)

    assert result.decision_level == "observation"
    assert result.anomaly.shape == test.shape
    assert result.observation_anomaly.shape == test.shape
    assert result.cycle_anomaly.shape == (5,)
    assert result.anomaly[2]


def test_cycle_decision_can_be_selected():
    cycle_length = 12
    train = np.tile(np.sin(np.arange(cycle_length)), 20)
    test = np.tile(np.sin(np.arange(cycle_length)), 5).astype(float)
    test[2] += 10.0

    detector = AnomalyDetector(cycle_length=cycle_length, decision_level="cycle")
    result = detector.fit_predict(train, test)

    assert result.decision_level == "cycle"
    assert result.anomaly.shape == (5,)
    assert result.to_dataframe().shape[0] == 5
    assert result.to_dataframe(level="observation").shape[0] == len(test)
