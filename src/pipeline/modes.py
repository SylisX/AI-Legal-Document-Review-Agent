"""Phase 13 Task 3 dispatcher for review and benchmark modes."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


MODE_MODULES = {
    "interactive": "src.pipeline.master_controller",
    "benchmark": "src.verification.benchmark",
}


def _mode_label(mode: str) -> str:
    if mode == "interactive":
        return "Interactive Review"
    return "Automated Benchmark"


def _print_task3_report(report: dict[str, Any]) -> None:
    print()
    print("MODE SUMMARY")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"PHASE 13 TASK 3: {report['status']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Choose interactive review or automated benchmark mode.",
        add_help=False,
    )
    parser.add_argument(
        "mode",
        choices=tuple(MODE_MODULES),
        help=(
            "interactive reviews one PDF/question; benchmark runs "
            "the existing benchmark."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report the selected route without running it.",
    )
    args, forwarded_args = parser.parse_known_args()

    target_module = MODE_MODULES[args.mode]
    base_report = {
        "selected_mode": _mode_label(args.mode),
        "target_module": target_module,
        "forwarded_arguments": forwarded_args,
    }

    if args.dry_run:
        print("No pipeline was run; no API calls were made.")
        _print_task3_report(
            {
                **base_report,
                "status": "PASS",
                "execution": "dry_run_route_confirmed",
                "api_calls_made": False,
            }
        )
        return

    project_root = Path(__file__).resolve().parents[2]
    command = [
        sys.executable,
        "-m",
        target_module,
        *forwarded_args,
    ]

    completed = subprocess.run(
        command,
        cwd=project_root,
        check=False,
    )

    status = "PASS" if completed.returncode == 0 else "FAIL"
    _print_task3_report(
        {
            **base_report,
            "status": status,
            "execution": "completed",
            "child_exit_code": completed.returncode,
        }
    )

    raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()