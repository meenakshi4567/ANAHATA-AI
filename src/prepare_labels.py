
import csv
import json
import numpy as np
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT / "data/processed"

METADATA_PATH = PROCESSED_DIR / "metadata.csv"

VIDEO_DIR = PROCESSED_DIR / "grid/s1"

# Read original metadata
with open(
    METADATA_PATH,
    "r",
    encoding="utf-8"
) as file:

    records = list(csv.DictReader(file))

valid_records = []
rejected_records = []

# Check processed video files
for record in records:

    sample_id = record["sample_id"]

    path = VIDEO_DIR / f"{sample_id}.npy"

    if not path.exists():

        rejected_records.append(sample_id)
        continue

    try:

        sequence = np.load(
            path,
            mmap_mode="r",
            allow_pickle=False
        )

        if (
            sequence.shape != (75, 96, 96, 1)
            or sequence.dtype != np.uint8
        ):

            rejected_records.append(sample_id)
            continue

    except (ValueError, OSError):

        rejected_records.append(sample_id)
        continue

    record["processed_path"] = (
        path.relative_to(ROOT).as_posix()
    )

    valid_records.append(record)

if not valid_records:
    raise RuntimeError("No valid samples found.")

# Create character vocabulary
characters = sorted(set(
    "".join(
        record["transcript"]
        for record in valid_records
    )
))

# Reserve index 0 for CTC blank
char_to_idx = {"<blank>": 0}

for index, character in enumerate(
    characters, start=1
):

    char_to_idx[character] = index

idx_to_char = {
    index: character
    for character, index in char_to_idx.items()
}

# Encode each transcript
for record in valid_records:

    transcript = record["transcript"]

    encoded = [
        char_to_idx[character]
        for character in transcript
    ]

    record["encoded_label"] = json.dumps(encoded)

    record["label_length"] = len(encoded)

# Save cleaned metadata
clean_path = PROCESSED_DIR / "clean_metadata.csv"

with open(
    clean_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(valid_records[0].keys())
    )

    writer.writeheader()
    writer.writerows(valid_records)

# Save vocabulary
vocab_path = PROCESSED_DIR / "vocabulary.json"

with open(
    vocab_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump({
        "char_to_idx": char_to_idx,
        "idx_to_char": idx_to_char,
        "blank_index": 0,
        "vocab_size": len(char_to_idx)
    }, file, indent=4)

# Display summary
print("\nANAHATA | Label Preparation")
print("-" * 45)

print("Original samples:", len(records))
print("Valid samples:", len(valid_records))
print("Rejected samples:", len(rejected_records))

print("\nRejected sample IDs:")
print(rejected_records)

print("\nCharacter vocabulary:")
print(char_to_idx)

print("\nVocabulary size:", len(char_to_idx))

print("\nExample transcript:")
print(valid_records[0]["transcript"])

print("\nEncoded label:")
print(valid_records[0]["encoded_label"])

print("\nLabel length:")
print(valid_records[0]["label_length"])

print("\nClean metadata saved:", clean_path)
print("Vocabulary saved:", vocab_path)
