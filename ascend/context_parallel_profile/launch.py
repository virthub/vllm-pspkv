# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Launch HCCL ranks without importing Torch in an extra torchrun parent."""

import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from summarize import main as print_summary


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def main():
    world = int(os.environ["CP_SIZE"])
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    children = []

    def stop(*_):
        for child in children:
            if child.poll() is None:
                child.terminate()
        deadline = time.monotonic() + 10
        for child in children:
            try:
                child.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()

    signal.signal(signal.SIGTERM, lambda *a: (stop(), sys.exit(143)))
    signal.signal(signal.SIGINT, lambda *a: (stop(), sys.exit(130)))
    try:
        for rank in range(world):
            env = dict(
                os.environ,
                MASTER_ADDR="127.0.0.1",
                MASTER_PORT=str(port),
                WORLD_SIZE=str(world),
                RANK=str(rank),
                LOCAL_RANK=str(rank),
            )
            children.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        str(Path(__file__).with_name(os.environ["CP_WORKER"])),
                        *sys.argv[1:],
                    ],
                    env=env,
                )
            )
        while any(child.poll() is None for child in children):
            for child in children:
                if child.poll() not in (None, 0):
                    raise RuntimeError(f"CP rank failed with exit={child.returncode}")
            time.sleep(0.01)
        if any(child.returncode for child in children):
            raise RuntimeError("A CP rank failed")
        if os.environ["CP_WORKER"] == "experiment.py":
            # Resolve an explicitly overridden output dir as well as the default.
            output = Path("/results")
            for i, value in enumerate(sys.argv[1:]):
                if value == "--output-dir":
                    output = Path(sys.argv[1:][i + 1])
            sys.argv = [
                sys.argv[0],
                "--output-dir",
                str(output),
                "--launch-start-ns",
                os.environ["CP_LAUNCH_START_NS"],
            ]
            with (
                (output / "terminal.log").open("w") as log,
                contextlib.redirect_stdout(Tee(sys.stdout, log)),
            ):
                print_summary()
    except Exception as exc:
        Path("/results/failure.json").write_text(json.dumps(dict(error=str(exc))))
        stop()
        raise


if __name__ == "__main__":
    main()
