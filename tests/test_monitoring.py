
import json

from monitoring import record_performance

def test_record_performance(tmp_path):
    test_log = tmp_path / "test_performance.jsonl"

    record_performance(
        25.50,
        1,
        log_file=str(test_log)
    )

    assert test_log.exists()

    with open(test_log, "r") as file:
        record = json.loads(file.readline())

    assert record["prediction_time_ms"] == 25.50
    assert record["prediction"] == 1
    assert "timestamp" in record
