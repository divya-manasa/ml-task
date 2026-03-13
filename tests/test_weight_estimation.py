import pytest
from src.weight_estimation import WeightEstimator

def test_set_feature_weights_full_normalization():
    """Test that passing all weights results in them summing to 1.0."""
    estimator = WeightEstimator()
    weights = {
        'bbox_area': 10.0,
        'aspect_ratio': 10.0,
        'movement_speed': 10.0,
        'activity_level': 10.0
    }
    estimator.set_feature_weights(weights)

    # Each should be 0.25
    for k in weights:
        assert estimator.feature_weights[k] == pytest.approx(0.25)

    # Total sum should be 1.0
    assert sum(estimator.feature_weights.values()) == pytest.approx(1.0)

def test_set_feature_weights_already_normalized():
    """Test that passing already normalized weights works correctly."""
    estimator = WeightEstimator()
    weights = {
        'bbox_area': 0.4,
        'aspect_ratio': 0.3,
        'movement_speed': 0.2,
        'activity_level': 0.1
    }
    estimator.set_feature_weights(weights)

    for k, v in weights.items():
        assert estimator.feature_weights[k] == pytest.approx(v)

    assert sum(estimator.feature_weights.values()) == pytest.approx(1.0)

def test_set_feature_weights_zero_total():
    """Test that passing weights that sum to zero doesn't change anything."""
    estimator = WeightEstimator()
    initial_weights = estimator.feature_weights.copy()

    weights = {
        'bbox_area': 0.0,
        'aspect_ratio': 0.0,
        'movement_speed': 0.0,
        'activity_level': 0.0
    }
    estimator.set_feature_weights(weights)

    assert estimator.feature_weights == initial_weights

def test_set_feature_weights_partial():
    """Test that passing a partial weight dictionary still results in a total sum of 1.0."""
    estimator = WeightEstimator()
    # Initial: {'bbox_area': 0.5, 'aspect_ratio': 0.2, 'movement_speed': 0.15, 'activity_level': 0.15}

    weights = {
        'bbox_area': 0.8,
        'aspect_ratio': 0.2
    }
    # If it just updates these two, it might break the 1.0 sum if not careful.
    # The requirement is that they sum to 1.0 AFTER calling this method.
    estimator.set_feature_weights(weights)

    assert sum(estimator.feature_weights.values()) == pytest.approx(1.0)
