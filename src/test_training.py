
import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from dataset import LipReadingDataset
from dataset import collate_fn, SPLIT_DIR
from model import AnahataNet

# Reproducibility
torch.manual_seed(42)

# Select device
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("\nANAHATA | Training Pipeline Test")
print("-" * 45)

print("Device:", device)

# Load training dataset
train_dataset = LipReadingDataset(
    SPLIT_DIR / "train.csv"
)

# Create DataLoader
train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True,
    collate_fn=collate_fn,
    num_workers=0
)

# Initialise our neural network
model = AnahataNet(
    vocab_size=28
).to(device)

# Enable training mode
model.train()

# Define CTC loss
criterion = nn.CTCLoss(
    blank=0,
    reduction="mean",
    zero_infinity=False
)

# Define optimiser
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# Get one batch
batch = next(iter(train_loader))

videos = batch["videos"].to(device)

labels = batch["labels"].to(device)

input_lengths = batch["input_lengths"]

label_lengths = batch["label_lengths"]

print("\nInput shape:", videos.shape)

print("Input lengths:", input_lengths)

print("Label lengths:", label_lengths)

# Save initial weights for comparison
initial_weights = (
    model.classifier.weight.detach().clone()
)

# Train on the same batch 5 times
for step in range(5):

    # Clear previous gradients
    optimizer.zero_grad()

    # Forward propagation
    predictions = model(videos)

    # Verify output dimensions
    assert predictions.shape == (75, 4, 28)

    # Calculate CTC loss
    loss = criterion(
        predictions,
        labels,
        input_lengths,
        label_lengths
    )

    # Check for numerical errors
    if not torch.isfinite(loss):
        raise RuntimeError("Invalid training loss!")

    # Backpropagation
    loss.backward()

    # Gradient clipping
    gradient_norm = nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=5.0
    )

    if not torch.isfinite(gradient_norm):
        raise RuntimeError("Invalid gradients!")

    # Update model weights
    optimizer.step()

    print(
        f"Step {step + 1}/5 | "
        f"Loss: {loss.item():.4f} | "
        f"Gradient norm: {gradient_norm.item():.4f}"
    )

# Verify that weights changed
weights_changed = not torch.equal(
    initial_weights,
    model.classifier.weight.detach()
)

print("\nPrediction shape:", predictions.shape)

print("Model weights updated:", weights_changed)

print("Training pipeline test completed!")
