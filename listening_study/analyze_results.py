import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


CONDITION_ORDER = ["clean", "mp3_32k", "mp3_16k", "ds_12k", "opus_8k"]


def ci95(values):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return 0.0
    return 1.96 * values.std(ddof=1) / np.sqrt(len(values))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_files", nargs="+")
    parser.add_argument("--output", default="summary.csv")
    args = parser.parse_args()

    rows = []
    for filename in args.csv_files:
        with open(filename, newline="", encoding="utf-8") as f:
            rows.extend(csv.DictReader(f))

    participants = sorted({row["participant"] for row in rows})
    counts = defaultdict(int)
    for row in rows:
        counts[row["participant"]] += 1
    incomplete = {participant: count for participant, count in counts.items() if count != 30}
    if incomplete:
        raise ValueError(f"Each participant must have 30 trials: {incomplete}")

    per_participant = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = (row["participant"], row["condition"])
        per_participant[key]["detection"].append(row["suspicious"] == "yes")
        per_participant[key]["quality"].append(float(row["quality"]))
        per_participant[key]["intelligibility"].append(row["intelligible"] == "yes")

    summary = []
    for condition in CONDITION_ORDER:
        detection = []
        quality = []
        intelligibility = []
        for participant in participants:
            values = per_participant[(participant, condition)]
            detection.append(np.mean(values["detection"]) * 100)
            quality.append(np.mean(values["quality"]))
            intelligibility.append(np.mean(values["intelligibility"]) * 100)
        summary.append({
            "condition": condition,
            "participants": len(participants),
            "detection_mean": np.mean(detection),
            "detection_ci95": ci95(detection),
            "mos_mean": np.mean(quality),
            "mos_ci95": ci95(quality),
            "intelligibility_mean": np.mean(intelligibility),
            "intelligibility_ci95": ci95(intelligibility),
        })

    output = Path(args.output)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    print(f"Participants: {len(participants)}")
    print("Condition | Detection % (95% CI) | MOS (95% CI) | Intelligibility % (95% CI)")
    print("--- | ---: | ---: | ---:")
    for row in summary:
        print(
            f"{row['condition']} | {row['detection_mean']:.2f} +/- {row['detection_ci95']:.2f} | "
            f"{row['mos_mean']:.2f} +/- {row['mos_ci95']:.2f} | "
            f"{row['intelligibility_mean']:.2f} +/- {row['intelligibility_ci95']:.2f}"
        )
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
