#!/usr/bin/env python3

"""Stop local vLLM servers started from a pid file."""

from __future__ import annotations

import json
import os
import signal
from argparse import ArgumentParser


def main(pid_file: str):
    with open(pid_file) as f:
        records = json.load(f)
    for record in records:
        pid = record["pid"]
        try:
            os.kill(pid, signal.SIGTERM)
            print(f"Stopped {record['id']} (pid {pid})")
        except ProcessLookupError:
            print(f"Process {pid} for {record['id']} is already gone")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--pid_file", default="./logs/vllm/pids.json")
    args = parser.parse_args()
    main(**vars(args))
