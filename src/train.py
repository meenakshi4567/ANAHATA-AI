
import torch
import torch.nn as nn
import numpy as np
import random
import json
import time
import csv

from pathlib import Path
from torch.utils.data import DataLoader
from jiwer import wer, cer

from dataset import LipReadingDataset
from dataset import collate_fn, SPLIT_DIR
from model import AnahataNet
from decoder import greedy_decode

# =====================================
# CONFIGURATION
# =====================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 50
BATCH_SIZE = 4
LEARNING_RATE = 0.001
PATIENCE = 10
VOCAB_SIZE = 28

# Reproducibility
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


# =====================================
# TRAINING FUNCTION
# =====================================

def train_epoch(model, loader, criterion, optimizer):

    model.train()

    total_loss = 0
    total_samples = 0

    for batch in loader:

        videos = batch["videos"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        input_lengths = batch["input_lengths"]
        label_lengths = batch["label_lengths"]

        optimizer.zero_grad()

        predictions = model(videos)

        loss = criterion(
            predictions,
            labels,
            input_lengths,
            label_lengths
        )

        if not torch.isfinite(loss):
            raise RuntimeError("Invalid training loss")

        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0,
            error_if_nonfinite=True
        )

        optimizer.step()

        batch_size = videos.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


# =====================================
# VALIDATION FUNCTION
# =====================================

def validate(model, loader, criterion):

    model.eval()

    total_loss = 0
    total_samples = 0

    references = []
    hypotheses = []

    with torch.no_grad():

        for batch in loader:

            videos = batch["videos"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            input_lengths = batch["input_lengths"]
            label_lengths = batch["label_lengths"]

            predictions = model(videos)

            loss = criterion(
                predictions,
                labels,
                input_lengths,
                label_lengths
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Invalid validation loss"
                )

            batch_size = videos.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            decoded = greedy_decode(
                predictions.cpu()
            )

            references.extend(
                batch["transcripts"]
            )

            hypotheses.extend(decoded)

    validation_loss = total_loss / total_samples

    word_error = wer(references, hypotheses)

    character_error = cer(
        references, hypotheses
    )

    return (
        validation_loss,
        word_error,
        character_error,
        references,
        hypotheses
    )


# =====================================
# MAIN TRAINING PIPELINE
# =====================================

def main():

    print("\nANAHATA | Full Model Training")
    print("-" * 50)

    print("Device:", DEVICE)
    print("Maximum epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)

    # Load datasets
    train_dataset = LipReadingDataset(
        SPLIT_DIR / "train.csv"
    )

    val_dataset = LipReadingDataset(
        SPLIT_DIR / "validation.csv"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    # Initialise custom neural network
    model = AnahataNet(
        vocab_size=VOCAB_SIZE
    ).to(DEVICE)

    criterion = nn.CTCLoss(
        blank=0,
        reduction="mean",
        zero_infinity=False
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Reduce learning rate when validation
    # loss stops improving
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3
    )

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    history = []

    # =================================
    # EPOCH LOOP
    # =================================

    for epoch in range(1, EPOCHS + 1):

        start_time = time.time()

        current_lr = optimizer.param_groups[0]["lr"]

        train_loss = train_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        (
            val_loss,
            val_wer,
            val_cer,
            references,
            hypotheses
        ) = validate(
            model,
            val_loader,
            criterion
        )

        scheduler.step(val_loss)

        elapsed = time.time() - start_time

        # Record epoch results
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "wer": val_wer,
            "cer": val_cer,
            "learning_rate": current_lr,
            "time_seconds": elapsed
        })

        print(f"\nEpoch {epoch}/{EPOCHS}")
        print("-" * 50)

        print(f"Training loss:   {train_loss:.4f}")
        print(f"Validation loss: {val_loss:.4f}")
        print(f"Validation WER:  {val_wer:.2%}")
        print(f"Validation CER:  {val_cer:.2%}")
        print(f"Learning rate:   {current_lr:.6f}")
        print(f"Time:            {elapsed:.2f}s")

        # Display sample predictions
        print("\nSample predictions:")

        for ref, hyp in zip(
            references[:3],
            hypotheses[:3]
        ):

            print("Actual:   ", ref)
            print("Predicted:", hyp)
            print()

        # Save best model
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            epochs_without_improvement = 0

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "val_loss": val_loss,
                "wer": val_wer,
                "cer": val_cer,
                "vocab_size": VOCAB_SIZE
            }, MODEL_DIR / "anahata_best.pth")

            print("Best model saved!")

        else:

            epochs_without_improvement += 1

        # Save history after every epoch
        with open(
            OUTPUT_DIR / "training_history.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(history, file, indent=4)

        with open(
            OUTPUT_DIR / "training_history.csv",
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(history[0].keys())
            )

            writer.writeheader()
            writer.writerows(history)

        # Early stopping
        if epochs_without_improvement >= PATIENCE:

            print("\nEarly stopping activated.")
            break

    print("\nTraining completed!")

    print("Best validation loss:", best_val_loss)

    print(
        "Best model:",
        MODEL_DIR / "anahata_best.pth"
    )


if __name__ == "__main__":

    main()
