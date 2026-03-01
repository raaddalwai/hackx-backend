import json
import logging
import hashlib
import time
from typing import Any, Dict

class StructuredLogger:
    def __init__(self, log_file: str = "satellite_insight_engine/logs/pipeline.jsonl"):
        self.log_file = log_file
        # Setup basic logging to also output to console if needed
        self.logger = logging.getLogger("StructuredLogger")
        self.logger.setLevel(logging.INFO)

    def log_stage(self, stage: str, execution_time: float, input_data: Any, output_data: Any, parameters: Dict[str, Any]):
        """Logs a pipeline stage execution in a structured JSON format."""
        
        # Create hashes for traceability
        input_hash = hashlib.md5(str(input_data).encode()).hexdigest()
        output_hash = hashlib.md5(str(output_data).encode()).hexdigest()
        
        log_entry = {
            "stage": stage,
            "execution_time": round(execution_time, 4),
            "input_hash": input_hash,
            "output_hash": output_hash,
            "parameters": parameters,
            "timestamp": time.time()
        }
        
        with open(self.log_file, 'a') as f:
            f.write(json.dumps(log_entry) + '\n')
            
        return log_entry
