from src.evaluation.metrics import calculate_metrics

def test_metrics_basic():
    result = calculate_metrics([0, 0, 1, 1], [0.1, 0.4, 0.7, 0.9])
    assert result["accuracy"] == 1.0
    assert result["f1"] == 1.0
    assert result["confusion_matrix"] == [[2, 0], [0, 2]]
