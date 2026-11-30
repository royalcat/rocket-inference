#!/usr/bin/env python3
"""External memory sampler for one child process (the cross-check of the in-process
peaks, R3 of the Clef plan).

Usage:

    python3 tools/clef_mem.py -- <command> [args...]
    python3 tools/clef_mem.py --interval 20 --rollup 250 --label clef-decide -- \\
        taskset -c 0-3 ./rocket-inference decide --pack-dir /mnt/nvme/models/clef-pack-g128 \\
        --request /tmp/clef_req.json

The child inherits this process's stdout/stderr, so its own log lines (the model's
`clef phases ... peak_*` and the server's `clef batch` line) appear interleaved; the
sampler's summary is printed after the child exits, and the child's exit code becomes
this script's.

Every `--interval` ms (default 20) the sampler reads `/proc/<pid>/status` and every
`--rollup` ms (default 250) `/proc/<pid>/smaps_rollup`. `smaps_rollup` walks the page
tables, hence the slower rate; a short run may get only one or two rollup samples.

Peaks reported (MiB):

    RssAnon RssFile RssShmem VmRSS                          status
    Private_Clean Private_Dirty Shared_Clean Shared_Dirty    smaps_rollup

`RssAnon + RssFile + RssShmem == VmRSS`; the smaps split says how much of that is the
process's own (private) versus mapped files and shared memory. DRM buffer objects are
*not* charged to any of them on the RK3588 kernel, so the NPU side is the model's own
`npu_bo` figure, not a resident field.

Stdlib only, no dependencies.
"""

import argparse
import subprocess
import sys
import time

STATUS_FIELDS = ("RssAnon", "RssFile", "RssShmem", "VmRSS")
ROLLUP_FIELDS = ("Private_Clean", "Private_Dirty", "Shared_Clean", "Shared_Dirty")


def read_kb(path):
    """The `Key: <n> kB` fields of a proc file, in kB (missing/unreadable: empty)."""
    out = {}
    try:
        with open(path, "r", errors="replace") as f:
            for line in f:
                key, sep, rest = line.partition(":")
                if not sep:
                    continue
                rest = rest.strip()
                if not rest.endswith("kB"):
                    continue
                try:
                    out[key] = float(rest[:-2].strip())
                except ValueError:
                    pass
    except OSError:
        pass
    return out


def main(argv):
    parser = argparse.ArgumentParser(
        description="Sample a child's /proc resident memory and print the peaks (MiB).",
        usage="%(prog)s [--interval MS] [--rollup MS] [--label NAME] -- <command> [args...]",
    )
    parser.add_argument("--interval", type=float, default=20.0,
                        help="status sampling period in ms (default 20)")
    parser.add_argument("--rollup", type=float, default=250.0,
                        help="smaps_rollup sampling period in ms (default 250)")
    parser.add_argument("--label", default="child",
                        help="name printed in the summary (default: child)")
    args, command = parser.parse_known_args(argv)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("no command (put it after `--`)")

    started = time.monotonic()
    child = subprocess.Popen(command)
    pid = child.pid
    status_path = f"/proc/{pid}/status"
    rollup_path = f"/proc/{pid}/smaps_rollup"

    peaks = {k: 0.0 for k in STATUS_FIELDS + ROLLUP_FIELDS}
    status_samples = 0
    rollup_samples = 0
    next_rollup = 0.0
    while True:
        now = time.monotonic()
        status = read_kb(status_path)
        if status:
            status_samples += 1
            for key in STATUS_FIELDS:
                peaks[key] = max(peaks[key], status.get(key, 0.0))
        if now >= next_rollup:
            rollup = read_kb(rollup_path)
            if rollup:
                rollup_samples += 1
                for key in ROLLUP_FIELDS:
                    peaks[key] = max(peaks[key], rollup.get(key, 0.0))
            next_rollup = now + args.rollup / 1000.0
        if child.poll() is not None:
            break
        time.sleep(args.interval / 1000.0)

    rc = child.wait()
    elapsed = time.monotonic() - started
    print(
        f"clef-mem[{args.label}]: peaks over {elapsed:.1f}s "
        f"({status_samples} status, {rollup_samples} smaps samples), exit {rc}",
        file=sys.stderr,
    )
    for key in STATUS_FIELDS:
        print(f"clef-mem[{args.label}]: {key:>13} {peaks[key] / 1024.0:8.1f} MiB", file=sys.stderr)
    for key in ROLLUP_FIELDS:
        print(f"clef-mem[{args.label}]: {key:>13} {peaks[key] / 1024.0:8.1f} MiB", file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
