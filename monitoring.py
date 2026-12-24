

import os
import json
from datetime import datetime

def record_performance(duration_ms, prediction, log_file="logs/performance.jsonl"):
    os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)

    record = {
        "timestamp": datetime.now().isoformat(),
        "prediction_time_ms": round(duration_ms, 2),
        "prediction": int(prediction)
    }

    with open(log_file, "a") as file:
        file.write(json.dumps(record) + "\n")

    print("Performance recorded:", record)
