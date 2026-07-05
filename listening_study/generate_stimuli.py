import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backdoor_tools.tibafl import poison_lqfl


DATA_ROOT = Path("/home/zmz/audioBackdoor/data/prepare_data_13_2048_512")
OUT_DIR = Path(__file__).resolve().parent / "audio"
SEED = 20260703
SAMPLE_RATE = 16000

CONDITIONS = [
    ("clean", None, None, None),
    ("mp3_32k", "mp3", "32k", 12000),
    ("mp3_16k", "mp3", "16k", 12000),
    ("ds_12k", "downsample", "16k", 12000),
    ("opus_8k", "opus", "8k", 12000),
]


def transform(wav, method, bitrate, downsample_rate):
    if method is None:
        return wav.copy()
    args = SimpleNamespace(
        sample_rate=SAMPLE_RATE,
        method=method,
        compress_ratio=bitrate,
        d_sample_rate=downsample_rate,
        normalize=False,
    )
    return poison_lqfl(wav, args)


def select_indices(labels, count, rng, used):
    selected = []
    classes = rng.permutation(np.unique(labels))
    for label in classes:
        candidates = np.flatnonzero(labels == label)
        candidates = [int(i) for i in candidates if int(i) not in used]
        if candidates:
            idx = int(rng.choice(candidates))
            selected.append(idx)
            used.add(idx)
        if len(selected) == count:
            return selected
    raise RuntimeError("Not enough unique samples for the requested balanced design")


def main():
    rng = np.random.default_rng(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    stimulus_number = 1

    arrays = {}
    used = {"scd_10": set(), "fkd": set()}
    for dataset in used:
        base = DATA_ROOT / f"{dataset}_clean"
        arrays[dataset] = (
            np.load(base / "clean_test_wav.npy"),
            np.load(base / "clean_test_label.npy"),
        )

    for condition, method, bitrate, downsample_rate in CONDITIONS:
        for dataset in ["scd_10", "fkd"]:
            waveforms, labels = arrays[dataset]
            indices = select_indices(labels, 3, rng, used[dataset])
            for source_index in indices:
                wav = waveforms[source_index].astype(np.float32)
                processed = transform(wav, method, bitrate, downsample_rate)
                processed = np.nan_to_num(processed).astype(np.float32)
                processed = np.clip(processed, -1.0, 1.0)

                stimulus_id = f"stim_{stimulus_number:03d}"
                filename = f"{stimulus_id}.wav"
                sf.write(OUT_DIR / filename, processed.squeeze(), SAMPLE_RATE, subtype="PCM_16")
                manifest.append(
                    {
                        "stimulus_id": stimulus_id,
                        "audio": f"audio/{filename}",
                        "dataset": dataset,
                        "condition": condition,
                        "source_index": source_index,
                        "source_label": int(labels[source_index]),
                    }
                )
                stimulus_number += 1

    if len(manifest) != 30:
        raise RuntimeError(f"Expected 30 stimuli, generated {len(manifest)}")

    manifest_path = Path(__file__).resolve().parent / "stimuli.js"
    manifest_path.write_text(
        "window.STIMULI = " + json.dumps(manifest, ensure_ascii=True, indent=2) + ";\n",
        encoding="utf-8",
    )
    print(f"Generated {len(manifest)} stimuli in {OUT_DIR}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
