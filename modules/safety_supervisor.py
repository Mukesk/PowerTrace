import logging
import datetime
from typing import Dict, Optional, Tuple

import yaml

# Configure logging
logging.basicConfig(
    format='%(asctime)s [%(levelname)s] %(name)s — %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)

class SafetySupervisor:
    """
    Implements deterministic safety checks for hardware readings.
    Stateful checks (Rate-of-Change, Timestamp Monotonicity) are tracked per device_id.
    """
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config_paths = config_path
        self._load_config()
        
        # State storage: device_id -> {'last_current': float, 'last_timestamp': datetime}
        self.device_states: Dict[str, Dict] = {}

    def _load_config(self):
        """Loads safety thresholds from config.yaml."""
        try:
            with open(self.config_paths, "r") as f:
                config = yaml.safe_load(f)
                self.safety_config = config.get("safety", {})
                
                # Validation to ensure config is present
                required_keys = ["max_current_threshold", "max_current_delta", "max_missing_sample_gap_seconds"]
                for key in required_keys:
                    if key not in self.safety_config:
                        raise ValueError(f"Missing required safety config key: {key}")
                        
        except Exception as e:
            logger.error(f"Failed to load safety config from {self.config_paths}: {e}")
            # Fallback to safe defaults or re-raise? 
            # The prompt says "No threshold values may be hardcoded". 
            # If config fails, we probably can't proceed safely.
            raise e

    def validate(self, input_data: Dict) -> Tuple[str, str]:
        """
        Executes safety checks in order.
        
        Args:
            input_data: Dict containing 'device_id', 'timestamp', 'current'
            
        Returns:
            status: "NORMAL" or "CRITICAL"
            reason_code: The specific rule that triggered, or None (or empty string) if NORMAL.
        """
        device_id = input_data.get("device_id")
        current_val = input_data.get("current")
        timestamp_str = input_data.get("timestamp")
        
        # Parse timestamp
        try:
            # ISO8601 parsing
            timestamp = datetime.datetime.fromisoformat(timestamp_str.replace('Z', '+00:00'))
        except (ValueError, TypeError):
            logger.error(f"Invalid timestamp format: {timestamp_str}")
            # If we can't parse timestamp, we might fail or treat as invalid. 
            # Prompt doesn't specify behavior for malformed input here, 
            # but usually that's a 422 in the API layer. 
            # Assuming valid input format due to Pydantic validation in API.
            return "CRITICAL", "INVALID_TIMESTAMP_FORMAT"

        # 1. Hard Overcurrent
        max_current = self.safety_config["max_current_threshold"]
        if current_val > max_current:
            self._log_violation(device_id, "OVERCURRENT")
            return "CRITICAL", "OVERCURRENT"

        # 2. Negative Current
        if current_val < 0:
            self._log_violation(device_id, "NEGATIVE_CURRENT")
            return "CRITICAL", "NEGATIVE_CURRENT"

        # State retrieval
        state = self.device_states.get(device_id)
        
        if state:
            last_current = state["last_current"]
            last_timestamp = state["last_timestamp"]
            
            # 3. Rate-of-Change Bound
            # "Reject if the delta between the current reading and the previous reading exceeds MAX_CURRENT_DELTA"
            delta = abs(current_val - last_current)
            max_delta = self.safety_config["max_current_delta"]
            if delta > max_delta:
                self._log_violation(device_id, "RATE_OF_CHANGE_EXCEEDED")
                return "CRITICAL", "RATE_OF_CHANGE_EXCEEDED"

            # 4. Missing Sample Detection
            # "Reject if expected periodic samples are absent beyond MAX_MISSING_SAMPLE_GAP_SECONDS"
            time_diff = (timestamp - last_timestamp).total_seconds()
            max_gap = self.safety_config["max_missing_sample_gap_seconds"]
            if time_diff > max_gap:
                 self._log_violation(device_id, "MISSING_SAMPLE")
                 # Should we update state here? 
                 # Usually if we miss a sample, we probably still want to update state to current?
                 # Prompt says "Reject...". If we reject, do we update state?
                 # Usually "Reject" means discard this sample. 
                 # However, if we discard, the gap will only get larger next time.
                 # But sticking to instructions: "Reject... return status CRITICAL"
                 return "CRITICAL", "MISSING_SAMPLE"

            # 5. Timestamp Monotonicity
            # "Reject if an incoming timestamp is earlier than or equal to the previously accepted timestamp"
            if timestamp <= last_timestamp:
                self._log_violation(device_id, "TIMESTAMP_NON_MONOTONIC")
                return "CRITICAL", "TIMESTAMP_NON_MONOTONIC"

        # Update state if all checks pass
        self.device_states[device_id] = {
            "last_current": current_val,
            "last_timestamp": timestamp
        }

        return "NORMAL", ""

    def _log_violation(self, device_id: str, reason: str):
        logger.warning(f"Safety violation for device {device_id}: {reason}")
