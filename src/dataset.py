
import csv
import json
import numpy as np
import torch

from pathlib import Path
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]

SPLIT_DIR = ROOT / "data/processed/splits"


# Custom PyTorch Dataset
class LipReadingDataset(Dataset):

    def __init__(self, csv_path):

        with open(
            csv_path,
            "r",
            encoding="utf-8"
        ) as file:

            self.records = list(csv.DictReader(file))

    # Return total number of samples
    def __len__(self):

        return len(self.records)

    # Load an individual sample
    def __getitem__(self, index):

        record = self.records[index]

        video_path = ROOT / record["processed_path"]

        # Load preprocessed video
        video = np.load(video_path)

        # Convert to float and normalise
        video = video.astype(np.float32) / 255.0

        # Convert NumPy array into PyTorch tensor
        video = torch.from_numpy(video)

        # Change dimensions from:
        # (T, H, W, C) to (C, T, H, W)
        video = video.permute(3, 0, 1, 2).contiguous()

        # Load encoded transcript
        label = json.loads(record["encoded_label"])

        label = torch.tensor(
            label,
            dtype=torch.long
        )

        return {
            "video": video,
            "label": label,
            "input_length": video.shape[1],
            "label_length": len(label),
            "transcript": record["transcript"],
            "sample_id": record["sample_id"]
        }


# Combine individual samples into a batch
def collate_fn(batch):

    videos = torch.stack([
        sample["video"]
        for sample in batch
    ])

    labels = torch.cat([
        sample["label"]
        for sample in batch
    ])

    input_lengths = torch.tensor([
        sample["input_length"]
        for sample in batch
    ], dtype=torch.long)

    label_lengths = torch.tensor([
        sample["label_length"]
        for sample in batch
    ], dtype=torch.long)

    transcripts = [
        sample["transcript"]
        for sample in batch
    ]

    return {
        "videos": videos,
        "labels": labels,
        "input_lengths": input_lengths,
        "label_lengths": label_lengths,
        "transcripts": transcripts
    }


# Test the dataset and DataLoader
if __name__ == "__main__":

    train_dataset = LipReadingDataset(
        SPLIT_DIR / "train.csv"
    )

    val_dataset = LipReadingDataset(
        SPLIT_DIR / "validation.csv"
    )

    test_dataset = LipReadingDataset(
        SPLIT_DIR / "test.csv"
    )

    print("\nANAHATA | PyTorch Dataset")
    print("-" * 45)

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    print("Testing samples:", len(test_dataset))

    # Inspect an individual sample
    sample = train_dataset[0]

    print("\nIndividual sample:")
    print("Sample ID:", sample["sample_id"])
    print("Video shape:", sample["video"].shape)
    print("Video dtype:", sample["video"].dtype)
    print("Transcript:", sample["transcript"])
    print("Encoded label:", sample["label"])
    print("Label length:", sample["label_length"])

    print(
        "Pixel range:",
        sample["video"].min().item(),
        "to",
        sample["video"].max().item()
    )

    # Create DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
        generator=torch.Generator().manual_seed(42)
    )

    # Inspect first batch
    batch = next(iter(train_loader))

    print("\nBatch information:")

    print("Video batch shape:", batch["videos"].shape)
    print("Labels shape:", batch["labels"].shape)
    print("Input lengths:", batch["input_lengths"])
    print("Label lengths:", batch["label_lengths"])

    print("\nBatch transcripts:")

    for transcript in batch["transcripts"]:
        print(transcript)

    print("\nDataLoader test completed!")
