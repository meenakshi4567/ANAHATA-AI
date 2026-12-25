
import csv
import random
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT / "data/processed"

METADATA_PATH = PROCESSED_DIR / "clean_metadata.csv"

SPLIT_DIR = PROCESSED_DIR / "splits"

SPLIT_DIR.mkdir(parents=True, exist_ok=True)

# Configuration
RANDOM_SEED = 42

TRAIN_RATIO = 0.80
VAL_RATIO = 0.10

# Read cleaned metadata
with open(
    METADATA_PATH,
    "r",
    encoding="utf-8"
) as file:

    records = list(csv.DictReader(file))

# Verify unique sample IDs
sample_ids = [
    record["sample_id"]
    for record in records
]

assert len(sample_ids) == len(set(sample_ids)), \
    "Duplicate sample IDs detected!"

# Shuffle reproducibly
rng = random.Random(RANDOM_SEED)
rng.shuffle(records)

# Calculate split sizes
total = len(records)

train_size = int(total * TRAIN_RATIO)

val_size = round(total * VAL_RATIO)

# Create dataset splits
train_records = records[:train_size]

val_records = records[
    train_size:train_size + val_size
]

test_records = records[
    train_size + val_size:
]

# Function to save CSV files
def save_split(records, filename):

    path = SPLIT_DIR / filename

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys())
        )

        writer.writeheader()
        writer.writerows(records)

    return path


# Save all three datasets
save_split(train_records, "train.csv")

save_split(val_records, "validation.csv")

save_split(test_records, "test.csv")

# Check for data leakage
train_ids = {
    record["sample_id"]
    for record in train_records
}

val_ids = {
    record["sample_id"]
    for record in val_records
}

test_ids = {
    record["sample_id"]
    for record in test_records
}

assert not train_ids.intersection(val_ids)

assert not train_ids.intersection(test_ids)

assert not val_ids.intersection(test_ids)

assert (
    len(train_ids | val_ids | test_ids)
    == total
)

# Display results
print("\nANAHATA | Dataset Splitting")
print("-" * 45)

print("Random seed:", RANDOM_SEED)

print("Total samples:", total)

print("\nTraining samples:", len(train_records))

print("Validation samples:", len(val_records))

print("Testing samples:", len(test_records))

print("\nSample ID overlap: NONE")

print("All samples accounted for: YES")

print("\nDataset splits saved to:", SPLIT_DIR)

print("\nDataset splitting completed!")
