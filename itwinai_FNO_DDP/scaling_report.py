"""Collect and summarize single-host scaling measurements."""

import json
import statistics


def summarize(rows):
    result = []
    for batch in sorted({r["global_batch"] for r in rows}):
        times = {}
        for count in sorted({r["gpus"] for r in rows if r["global_batch"] == batch}):
            times[count] = statistics.median(
                r["seconds"]
                for r in rows
                if r["global_batch"] == batch and r["gpus"] == count
            )
        for count, secs in times.items():
            speedup = times[1] / secs if 1 in times else None
            result.append(
                {
                    "global_batch": batch,
                    "gpus": count,
                    "median_seconds": secs,
                    "speedup": speedup,
                    "parallel_efficiency": speedup / count
                    if speedup is not None
                    else None,
                }
            )
    return result


def collect_records(stream, output):
    rows = []
    for record in stream:
        output.write(json.dumps(record) + "\n")
        output.flush()
        if record["kind"] == "trial":
            rows.append(record)
            print(
                f"{record['gpus']} GPU(s), batch {record['global_batch']}, "
                f"rep {record['rep']}: {record['samples_per_s']:.1f} samples/s",
                flush=True,
            )
    return rows
