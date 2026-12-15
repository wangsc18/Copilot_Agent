"""Manual X-Plane failure tests, independent of the agent's observations and prompts.

Run from the repository root: venv\Scripts\python.exe -m tools.xplane_fault_console
Only named failures are written. Normal exit restores values changed by this console.
After a forced exit use --repair NAME (sets that failure to working), or X-Plane's Failures UI.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import xpc


# Verified against XP11 Resources/plugins/DataRefs.txt; failure_enum 6 = inoperative.
FAILURES = {
    "engine_failure": "sim/operation/failures/rel_engfai0",
    "generator_failure": "sim/operation/failures/rel_genera0",
    "oil_pump_failure": "sim/operation/failures/rel_oilpmp0",
    "flap_actuator_failure": "sim/operation/failures/rel_flap_act",
}
FAILURE_HINTS = {
    "engine_failure": "Engine 1 loss of power: watch RPM, fuel flow and running state.",
    "generator_failure": "Generator 1 failure: watch low_voltage and bus voltage, not just the generator switch.",
    "oil_pump_failure": "Engine 1 oil pump failure: watch oil pressure and its warning; engine power may initially remain.",
    "flap_actuator_failure": "Flap actuator failure: then request a DIFFERENT flap setting and compare requested vs actual deployment.",
}
FAILED = 6
WORKING = 0
VERIFY_ATTEMPTS = 5
VERIFY_INTERVAL_S = 0.2
OBSERVATIONS = {
    "flight_time_s": "sim/time/total_flight_time_sec",
    "paused": "sim/time/paused",
    "engine_running": "sim/flightmodel/engine/ENGN_running",
    "engine_rpm": "sim/cockpit2/engine/indicators/engine_speed_rpm",
    "fuel_flow_kg_s": "sim/cockpit2/engine/indicators/fuel_flow_kg_sec",
    "oil_pressure_psi": "sim/cockpit2/engine/indicators/oil_pressure_psi",
    "bus_volts": "sim/cockpit2/electrical/bus_volts",
    "low_voltage": "sim/cockpit2/annunciators/low_voltage",
    "generator_on": "sim/cockpit2/electrical/generator_on",
    "oil_pressure_low": "sim/cockpit2/annunciators/oil_pressure_low",
    "flaps_requested_ratio": "sim/cockpit2/controls/flap_ratio",
    "flaps_actual_ratio": "sim/flightmodel2/controls/flap_handle_deploy_ratio",
}


class FaultConsole:
    def __init__(self, connect, log_path):
        self.connect = connect
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.original = {}

    def record(self, event, **details):
        row = {"timestamp_s": time.time(), "event": event, **details}
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        return row

    def snapshot(self):
        refs = list(FAILURES.values()) + list(OBSERVATIONS.values())
        # Separate ephemeral sockets also discard late UDP replies after a timeout.
        with self.connect() as client:
            rows = client.getDREFs(refs)
        if len(rows) != len(refs):
            raise RuntimeError("Incomplete XPC readback")
        values = dict(zip(refs, rows))
        failures = {}
        for name, ref in FAILURES.items():
            row = values[ref]
            if (len(row) != 1 or not math.isfinite(row[0]) or row[0] not in range(7)):
                raise RuntimeError(f"Failure DataRef unavailable: {ref}")
            failures[name] = int(row[0])
        observed = {name: [float(v) if math.isfinite(v) and v != -998 else None for v in values[ref]]
                    for name, ref in OBSERVATIONS.items()}
        return {"timestamp_s": time.time(), "failures": failures, "observations": observed}

    def write_verified(self, name, value, *, operation, before):
        requested = self.record(operation + "_requested", failure=name, dataref=FAILURES[name],
                                value=value, before=before)
        try:
            with self.connect() as client:
                client.sendDREF(FAILURES[name], value)
            for _ in range(VERIFY_ATTEMPTS):
                time.sleep(VERIFY_INTERVAL_S)
                after = self.snapshot()
                if after["failures"][name] == value:
                    return self.record(operation + "_verified", failure=name, value=value,
                                       requested_at_s=requested["timestamp_s"], after=after)
            raise RuntimeError(f"Failure write not confirmed: {name}={value}")
        except Exception as exc:
            self.record(operation + "_error", failure=name, error=str(exc))
            raise

    def inject(self, name):
        if name not in FAILURES:
            raise ValueError(f"Unknown failure: {name}")
        before = self.snapshot()
        if before["failures"][name] == FAILED:
            raise ValueError(f"{name} is already inoperative; restore before starting another trial")
        self.original.setdefault(name, before["failures"][name])
        return self.write_verified(name, FAILED, operation="inject", before=before)

    def restore(self):
        errors = {}
        for name, value in list(self.original.items()):
            try:
                self.write_verified(name, value, operation="restore", before=self.snapshot())
                del self.original[name]
            except Exception as exc:
                errors[name] = str(exc)
        return errors

    def repair(self, name):
        return self.write_verified(name, WORKING, operation="repair", before=self.snapshot())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=49009)
    parser.add_argument("--log", type=Path, default=Path("logs/fault_trials") /
                        ("fault-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".jsonl"))
    parser.add_argument("--repair", choices=list(FAILURES), help="Explicitly set ONE failure to working and exit")
    args = parser.parse_args()
    console = FaultConsole(lambda: xpc.XPlaneConnect(xpHost=args.host, xpPort=args.port, port=0, timeout=1000), args.log)
    print(f"Trial log: {args.log.resolve()}")
    print("No failures are injected on startup. Agent receives only simulator observations, not these labels.")
    choices = {str(index): name for index, name in enumerate(FAILURES, start=1)}
    for key, name in choices.items():
        print(f"{key}: {FAILURE_HINTS[name]}")
    print("s: status | r: restore | q: restore and quit")
    print("Restore repairs failure flags only; it does not restart the engine or restore the flight position.")
    print("For forced termination, use --repair NAME or the X-Plane Failures UI.")
    result = 0
    try:
        if args.repair:
            print(json.dumps(console.repair(args.repair), indent=2))
        else:
            print(json.dumps(console.record("baseline", snapshot=console.snapshot()), indent=2))
            while True:
                command = input("fault> ").strip().lower()
                try:
                    if command == "q":
                        break
                    if command == "s":
                        print(json.dumps(console.record("observation", snapshot=console.snapshot()), indent=2))
                    elif command == "r":
                        errors = console.restore()
                        print(f"Restore errors: {errors}" if errors else "Restored all failures changed by this console.")
                    elif command in choices:
                        name = choices[command]
                        print(json.dumps(console.inject(name), indent=2))
                        print(FAILURE_HINTS[name])
                    else:
                        print("Choose " + ", ".join(choices) + ", s, r, or q.")
                except (OSError, RuntimeError, ValueError) as exc:
                    print(f"ERROR: {exc}")
    except (KeyboardInterrupt, EOFError):
        print("\nRestoring injected failures...")
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}")
        result = 1
    finally:
        errors = console.restore()
        if errors:
            print(f"RESTORE FAILED: {errors}. Use --repair NAME or X-Plane's Failures UI.")
            result = 1
    return result


if __name__ == "__main__":
    raise SystemExit(main())
