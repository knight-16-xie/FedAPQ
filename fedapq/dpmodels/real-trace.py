import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from fedapq.dpmodels.dpmodel import BaseDPModel


class real_trace(BaseDPModel):
    def __init__(self, args):
        super().__init__(args)

        self.num_clients = args.num_clients
        self.num_rounds = args.num_rounds
        self.fit_policy = getattr(args, "real_trace_fit_policy", "sample-truncate")
        self.round_seconds = self._validate_positive(
            getattr(args, "real_trace_round_seconds", 3600.0),
            "real_trace_round_seconds",
        )
        self.min_available_seconds = self._validate_non_negative(
            getattr(args, "real_trace_min_available_seconds", 1.0),
            "real_trace_min_available_seconds",
        )
        self.start_offset_seconds = self._validate_non_negative(
            getattr(args, "real_trace_start_offset_seconds", 0.0),
            "real_trace_start_offset_seconds",
        )
        if self.min_available_seconds > self.round_seconds:
            raise ValueError(
                "`real_trace_min_available_seconds` cannot exceed "
                "`real_trace_round_seconds`."
            )

        self.trace_path = self._resolve_trace_path(
            getattr(args, "real_trace_path", "./FLASH-main/data/state_traces.json")
        )
        self.trace_client_ids = []
        self.client_state = np.zeros((self.num_clients, self.num_rounds), dtype=int)
        self.client_state = self.set_pattern()

    def set_pattern(self):
        if self.fit_policy != "sample-truncate":
            raise ValueError(
                "`real_trace_fit_policy` currently supports only "
                "`sample-truncate`, got `{}`.".format(self.fit_policy)
            )

        raw_traces = self._load_trace_json(self.trace_path)
        candidate_ids = []
        candidate_rows = []

        for trace_id in sorted(raw_traces.keys(), key=self._stable_key):
            parsed_trace = self._parse_device_trace(raw_traces[trace_id])
            if parsed_trace is None:
                continue

            row = self._trace_to_round_state(parsed_trace)
            if row is None:
                continue

            candidate_ids.append(trace_id)
            candidate_rows.append(row)

        if len(candidate_rows) < self.num_clients:
            needed_hours = self.num_rounds * self.round_seconds / 3600.0
            raise ValueError(
                "Not enough valid FLASH real-trace devices: need {}, found {} "
                "with at least {} rounds ({:.2f} hours) in `{}`.".format(
                    self.num_clients,
                    len(candidate_rows),
                    self.num_rounds,
                    needed_hours,
                    self.trace_path,
                )
            )

        rng = np.random.default_rng(int(self.args.seed) + 2)
        selected_indices = rng.choice(
            len(candidate_rows),
            size=self.num_clients,
            replace=False,
        )

        self.trace_client_ids = [candidate_ids[i] for i in selected_indices]
        state = np.asarray([candidate_rows[i] for i in selected_indices], dtype=int)

        active_rate = float(np.mean(state)) if state.size else 0.0
        zero_rounds = int(np.sum(np.sum(state, axis=0) == 0))
        print(
            "[RealTrace] loaded `{}`; sampled {} of {} valid devices; "
            "round_seconds={:.3f}; active_rate={:.4f}; zero_active_rounds={}".format(
                self.trace_path,
                self.num_clients,
                len(candidate_rows),
                self.round_seconds,
                active_rate,
                zero_rounds,
            )
        )
        print("[RealTrace] sampled trace ids: {}".format(self.trace_client_ids))
        return state

    @staticmethod
    def _stable_key(value):
        try:
            return (0, int(value))
        except (TypeError, ValueError):
            return (1, str(value))

    @staticmethod
    def _validate_positive(value, name):
        value = float(value)
        if value <= 0:
            raise ValueError(f"`{name}` must be positive, got {value}.")
        return value

    @staticmethod
    def _validate_non_negative(value, name):
        value = float(value)
        if value < 0:
            raise ValueError(f"`{name}` must be non-negative, got {value}.")
        return value

    @staticmethod
    def _resolve_trace_path(path_value):
        path = Path(path_value)
        repo_root = Path(__file__).resolve().parents[2]
        candidates = [path] if path.is_absolute() else [Path.cwd() / path, repo_root / path]

        for candidate in candidates:
            if candidate.exists():
                return candidate.resolve()

        searched = ", ".join(str(candidate) for candidate in candidates)
        raise FileNotFoundError(
            "FLASH real trace file not found. Searched: {}".format(searched)
        )

    @staticmethod
    def _load_trace_json(trace_path):
        with trace_path.open("r", encoding="utf-8") as f:
            traces = json.load(f)

        if not isinstance(traces, dict):
            raise ValueError(
                "FLASH real trace file must be a JSON object keyed by device id."
            )
        return traces

    @staticmethod
    def _parse_device_trace(entry):
        if not isinstance(entry, dict):
            return None

        messages = entry.get("messages")
        if not isinstance(messages, str):
            return None

        fmt = "%Y-%m-%d %H:%M:%S"
        locked = False
        wifi = False
        charged = False
        ready_start = None
        ready_intervals = []
        trace_start = None
        trace_end = None

        for raw_line in messages.split("\n"):
            line = raw_line.strip()
            if not line:
                continue

            parts = line.split("\t", 1)
            if len(parts) != 2:
                return None

            timestamp_text, state_text = parts
            try:
                timestamp = time.mktime(
                    datetime.strptime(timestamp_text.strip(), fmt).timetuple()
                )
            except ValueError:
                return None

            state = state_text.strip().lower()
            if trace_start is None:
                trace_start = timestamp
            trace_end = timestamp

            if state == "battery_charged_on":
                charged = True
            elif state == "battery_charged_off":
                charged = False
            elif state == "wifi":
                wifi = True
            elif state in {"unknown", "4g", "3g", "2g", "5g"}:
                wifi = False
            elif state == "screen_lock":
                locked = True
            elif state == "screen_unlock":
                locked = False
            elif state in {"screen_on", "screen_off"}:
                pass
            elif state.endswith("%"):
                try:
                    float(state[:-1])
                except ValueError:
                    return None
            else:
                return None

            is_ready = locked and wifi and charged
            if is_ready and ready_start is None:
                ready_start = timestamp
            elif ready_start is not None and not is_ready:
                if timestamp > ready_start:
                    ready_intervals.append((ready_start, timestamp))
                ready_start = None

        if ready_start is not None and trace_end is not None and trace_end > ready_start:
            ready_intervals.append((ready_start, trace_end))

        if trace_start is None or trace_end is None or trace_end <= trace_start:
            return None
        if not ready_intervals:
            return None

        return trace_start, trace_end, ready_intervals

    def _trace_to_round_state(self, parsed_trace):
        trace_start, trace_end, ready_intervals = parsed_trace
        required_span = self.start_offset_seconds + self.num_rounds * self.round_seconds
        if trace_end - trace_start < required_span:
            return None

        row = np.zeros(self.num_rounds, dtype=int)
        interval_idx = 0

        for round_idx in range(self.num_rounds):
            window_start = (trace_start + self.start_offset_seconds
                            + round_idx * self.round_seconds)
            window_end = window_start + self.round_seconds

            while (
                interval_idx < len(ready_intervals)
                and ready_intervals[interval_idx][1] <= window_start
            ):
                interval_idx += 1

            available_seconds = 0.0
            scan_idx = interval_idx
            while (
                scan_idx < len(ready_intervals)
                and ready_intervals[scan_idx][0] < window_end
            ):
                ready_start, ready_end = ready_intervals[scan_idx]
                overlap_start = max(window_start, ready_start)
                overlap_end = min(window_end, ready_end)
                if overlap_end > overlap_start:
                    available_seconds += overlap_end - overlap_start
                    if available_seconds >= self.min_available_seconds:
                        row[round_idx] = 1
                        break
                scan_idx += 1

        return row
