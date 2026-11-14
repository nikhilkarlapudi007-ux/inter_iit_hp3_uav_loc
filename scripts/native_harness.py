"""Native (no Docker) run of the frozen submission with the organisers' harness logic.

No Jetson Orin NX was available, and the frozen arm64 image can only run under QEMU CPU emulation
on our x86 laptop (every image then exceeds 30 s). This script therefore runs the *frozen files*
(solution.tar: code/, models/, preprocess/, verified against the freeze value) directly on the
laptop GPU, and reuses the kit's own harness code for everything else:

* team_kit/tools/freeze.py   verify() + extract()          (same checks as evaluate.py --submission)
* team_kit/harness/evaluate.py  Monitor, Serve protocol, csv_line, is_result_for, parse_result,
                                scored, the 30 s / 60 s rules, restart and failure counting,
                                results.csv / timing.csv / runtime_profile.csv / summary.json writers
* team_kit/harness/validate_output.py, score.py            (official validation and scoring)

Only these parts differ from evaluate.py, because there is no container:
* the serve process is `python <frozen>/code/run serve`, with the /data paths given by environment
  variables (GEOLOC_MODELS, GEOLOC_PREPROCESS, GEOLOC_IMAGES, GEOLOC_TMP);
* the network is not disabled and the file system is not read-only (the code downloads nothing
  and writes only to GEOLOC_TMP);
* memory = used RAM of the whole Windows machine (GlobalMemoryStatusEx); GPU VRAM is separate on
  a PC and is not included; there is no VDD_IN power sensor, so power columns stay empty.

    python scripts/native_harness.py --submission submission --freeze-value <value> \
        --dataset <dev set: images/ + metadata.csv> --out runs/iit_6621_midterm_native --shuffle 0
"""
import argparse
import csv
import ctypes
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KIT = Path(os.environ.get("KIT", ROOT / "team_kit")).resolve()   # organisers' team kit
sys.path.insert(0, str(KIT / "harness"))
sys.path.insert(0, str(KIT / "tools"))
import evaluate as H          # noqa: E402  (kit harness helpers)
import freeze                 # noqa: E402
import score                  # noqa: E402
import validate_output        # noqa: E402


class _MEMSTAT(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def mem_used_mib_windows():
    """Used memory of the whole machine (total - available), like the kit's /proc/meminfo version."""
    try:
        s = _MEMSTAT()
        s.dwLength = ctypes.sizeof(_MEMSTAT)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return (s.ullTotalPhys - s.ullAvailPhys) / 2 ** 20
    except Exception:
        return None


if os.name == "nt":
    H.mem_used_mib = mem_used_mib_windows      # Monitor._sample() looks it up at call time


class NativeServe(H.Serve):
    def stop(self):                            # no container: end the process itself
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


def gpu_name():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", required=True, help="team folder that holds frozen/")
    ap.add_argument("--freeze-value", required=True)
    ap.add_argument("--dataset", required=True, help="folder with images/ and metadata.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--hard-timeout", type=float, default=60.0)
    ap.add_argument("--startup-timeout", type=float, default=600.0)
    ap.add_argument("--max-failures", type=int, default=3)
    ap.add_argument("--shuffle", type=int)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--python", default=sys.executable, help="interpreter that runs code/run")
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    log = H.log

    # ---- 1. the frozen files, exactly as evaluate.py --submission resolves them
    frozen = os.path.join(os.path.abspath(args.submission), freeze.FROZEN)
    meta, value, errors = freeze.verify(frozen, args.freeze_value)
    if errors:
        sys.exit("FREEZE CHECK FAILED:\n  " + "\n  ".join(errors))
    log(f"frozen/ OK, freeze value {value}")
    unpacked = os.path.join(out, "frozen_solution")
    if not os.path.isdir(os.path.join(unpacked, "code")):
        log("extracting frozen/solution.tar")
        freeze.extract(os.path.join(frozen, freeze.SOLUTION), unpacked)
    code, models, pre_dir = (os.path.join(unpacked, d) for d in ("code", "models", "preprocess"))
    tmp_dir = os.path.join(out, "tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    summary = {
        "mode": "native (no container): frozen code/models/preprocess run on the host",
        "submission": dict(meta, freeze_value=value),
        "host": {"os": platform.platform(), "cpu": platform.processor(), "cpus_logical": os.cpu_count(),
                 "gpu": gpu_name(), "python": platform.python_version()},
        "timeout_s": args.timeout, "hard_timeout_s": args.hard_timeout,
        "shuffle": args.shuffle, "limit": args.limit,
    }

    data_dir = os.path.abspath(args.dataset)
    with open(os.path.join(data_dir, "metadata.csv"), newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        all_cols = reader.fieldnames
        rows = list(reader)
    if args.shuffle is not None:
        random.Random(args.shuffle).shuffle(rows)
    if args.limit:
        rows = rows[:args.limit]
    used_meta = os.path.join(out, "metadata_used.csv")
    with open(used_meta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, all_cols)
        w.writeheader()
        w.writerows(rows)
    send_cols = [c for c in all_cols if not c.endswith("_gtruth")]

    stage = os.path.join(out, "stage")
    stage_images = os.path.join(stage, "images")
    os.makedirs(stage_images, exist_ok=True)
    env = dict(os.environ, GEOLOC_MODELS=models, GEOLOC_PREPROCESS=pre_dir, GEOLOC_IMAGES=stage_images,
               GEOLOC_TMP=tmp_dir, HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1",
               PYTHONDONTWRITEBYTECODE="1", KMP_DUPLICATE_LIB_OK="TRUE", PYTHONIOENCODING="utf-8")

    stderr_log = open(os.path.join(out, "serve.stderr.log"), "ab")
    stdout_log = open(os.path.join(out, "serve.stdout.log"), "a", encoding="utf-8")
    counter = [0]
    monitor = H.Monitor()
    monitor.begin()
    time.sleep(2)
    idle = monitor.end()
    startup_profiles = []

    def start():
        counter[0] += 1
        stdout_log.write(f"--- start {counter[0]} ---\n")
        stdout_log.flush()
        monitor.begin()
        t0 = time.monotonic()
        s = NativeServe([args.python, os.path.join(code, "run"), "serve"], f"native_{counter[0]}",
                        stderr_log, stdout_log)
        _, err = s.wait_for(lambda l: l.strip() == "READY", args.startup_timeout)
        dt = round(time.monotonic() - t0, 1)
        startup_profiles.append(monitor.end())
        if err:
            log(f"start-up {counter[0]} failed: {err} (see serve.stderr.log)")
            s.stop()
            return None, dt
        if not s.send(H.csv_line(send_cols)):
            s.stop()
            return None, dt
        log(f"READY after {dt} s")
        return s, dt

    os.environ.update(env)        # the serve process inherits the /data path variables

    results, timing, startups, profile = [], [], [], {}
    failures = 0
    serve = None
    for i, row in enumerate(rows):
        name = row["filename"]
        if failures >= args.max_failures:
            results.append([name, "no_match", "", "", ""])
            timing.append([name, "no_match", "", "skipped: too many consecutive failures"] + H.NO_ANSWER)
            continue
        if serve is None:
            serve, dt = start()
            startups.append(dt)
            if serve is None:
                failures += 1
                results.append([name, "no_match", "", "", ""])
                timing.append([name, "no_match", "", "start-up failed"] + H.NO_ANSWER)
                continue
        for old in os.listdir(stage_images):
            os.remove(os.path.join(stage_images, old))
        tmp = os.path.join(stage, ".incoming")
        shutil.copyfile(os.path.join(data_dir, "images", name), tmp)
        os.replace(tmp, os.path.join(stage_images, name))

        monitor.begin()
        t0 = time.monotonic()
        sent = serve.send(H.csv_line([row[c] for c in send_cols]))
        line, err = serve.wait_for(lambda l: H.is_result_for(l, name), args.hard_timeout) if sent else (None, "exited")
        dt = time.monotonic() - t0
        profile[name] = monitor.end()
        parsed = H.parse_result(line, name) if line else None
        if line and parsed is None:
            err = "malformed RESULT line"
            stdout_log.write(line + "\n")
        if parsed and dt > args.timeout:
            failures = 0
            results.append([name, "no_match", "", "", ""])
            timing.append([name, "no_match", f"{dt:.3f}", "late"] + parsed[1:])
            log(f"{name}: late answer after {dt:.1f} s, counts as no_match")
        elif parsed:
            failures = 0
            results.append(H.scored(parsed))
            timing.append([name, parsed[1], f"{dt:.3f}", ""] + parsed[1:])
        else:
            results.append([name, "no_match", "", "", ""])
            timing.append([name, "no_match", f"{dt:.3f}", err] + H.NO_ANSWER)
            if err in ("timeout", "exited"):
                failures += 1
                log(f"{name}: {err} after {dt:.1f} s, the process restarts")
                serve.proc.kill()
                serve.stop()
                serve = None
        if (i + 1) % 25 == 0:
            n_match = sum(r[1] == "match" for r in results)
            log(f"{i + 1}/{len(rows)} images ({n_match} match)")
    if serve:
        serve.stop()
    stderr_log.close()
    stdout_log.close()
    shutil.rmtree(stage, ignore_errors=True)

    results_path = os.path.join(out, "results.csv")
    with open(results_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(H.RESULT_HEADER)
        w.writerows(results)
    with open(os.path.join(out, "timing.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "status", "seconds", "note",
                    "answer_status", "answer_lat", "answer_lon", "answer_confidence"])
        w.writerows(timing)
    prof_cols = ["mem_peak_mib", "power_mean_w", "power_peak_w", "energy_j"]
    with open(os.path.join(out, "runtime_profile.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "status", "seconds"] + prof_cols)
        for t in timing:
            p = profile.get(t[0], {})
            w.writerow(t[:3] + ["" if p.get(c) is None else p[c] for c in prof_cols])

    in_time = [t for t in timing if t[2] and t[3] in ("", "malformed RESULT line")]
    secs = [min(float(t[2]), args.timeout) for t in in_time] + [args.timeout] * (len(timing) - len(in_time))
    peaks = [p["mem_peak_mib"] for p in list(profile.values()) + startup_profiles if p["mem_peak_mib"] is not None]
    summary.update({
        "images": len(rows),
        "answered_match": sum(r[1] == "match" for r in results),
        "latency_total_s": round(sum(secs), 3),
        "latency_max_s": round(max(secs), 3) if secs else None,
        "startups_s": startups,
        "restarts": max(0, len(startups) - 1),
        "late": sum(t[3] == "late" for t in timing),
        "timeouts": sum(t[3] == "timeout" for t in timing),
        "crashes": sum(t[3] == "exited" for t in timing),
        "malformed": sum(t[3] == "malformed RESULT line" for t in timing),
        "storage_bytes": {"code": H.du(code), "models": H.du(models), "preprocess": H.du(pre_dir)},
        "profile": {
            "power_sensor": None,
            "memory": "used RAM of the whole host (GPU VRAM is separate on a PC and not included)",
            "idle_mem_mib": idle["mem_peak_mib"],
            "idle_power_w": idle["power_mean_w"],
            "startups": startup_profiles,
            "mem_peak_mib": max(peaks) if peaks else None,
            "energy_total_j": None,
        },
    })
    log(f"{summary['answered_match']}/{len(rows)} match | latency {summary['latency_total_s']} s "
        f"(max {summary['latency_max_s']} s/image) | restarts {summary['restarts']} | late {summary['late']}")

    errors = validate_output.validate(results_path, used_meta)
    summary["valid"] = not errors
    print("VALID" if not errors else "INVALID:\n  " + "\n  ".join(errors))
    if "lat_gtruth" in all_cols:
        s = score.score(results_path, used_meta, None)
        score.print_report(s)
        summary["score"] = {k: v for k, v in s.items() if k != "per_image"}
        with open(os.path.join(out, "score.json"), "w", encoding="utf-8") as f:
            json.dump(s, f, indent=1)
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    shutil.rmtree(unpacked, ignore_errors=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    log(f"run folder: {out}")
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
