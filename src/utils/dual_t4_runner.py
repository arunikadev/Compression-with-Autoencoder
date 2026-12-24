"""Launch 2 independent single-GPU jobs in parallel on Kaggle Dual T4 (cuda:0 and cuda:1)."""

import argparse
import os
import subprocess
import sys
import threading
from typing import List


def _stream_pipe(pipe, prefix: str) -> None:
    try:
        for line in iter(pipe.readline, ""):
            if line:
                sys.stdout.write(f"[{prefix}] {line}")
                sys.stdout.flush()
    finally:
        pipe.close()


def run_dual_t4(job0: str, job1: str) -> int:
    jobs = [("GPU0", "0", job0), ("GPU1", "1", job1)]
    procs: List[subprocess.Popen] = []
    threads: List[threading.Thread] = []

    for label, gpu_id, cmd in jobs:
        if not cmd or not cmd.strip():
            continue
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        env["PYTHONUNBUFFERED"] = "1"
        print(f"[dual_t4_runner] Launching {label}: {cmd}", flush=True)
        p = subprocess.Popen(
            cmd,
            shell=True,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        t = threading.Thread(target=_stream_pipe, args=(p.stdout, label), daemon=True)
        t.start()
        procs.append(p)
        threads.append(t)

    exit_codes = [p.wait() for p in procs]
    for t in threads:
        t.join(timeout=5.0)

    print(f"[dual_t4_runner] Finished with exit codes: {exit_codes}", flush=True)
    return 0 if all(c == 0 for c in exit_codes) else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 2 jobs concurrently on Kaggle T4 x2.")
    parser.add_argument("--job0", type=str, required=True, help="Shell command for GPU 0")
    parser.add_argument("--job1", type=str, default="", help="Shell command for GPU 1")
    args = parser.parse_args()
    sys.exit(run_dual_t4(args.job0, args.job1))


if __name__ == "__main__":
    main()
