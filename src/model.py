
import torch
import torch.nn as nn


class AnahataNet(nn.Module):

    def __init__(self, vocab_size=28):

        super().__init__()

        # --------------------------------
        # BLOCK 1: Basic visual features
        # --------------------------------

        self.conv1 = nn.Sequential(

            nn.Conv3d(
                in_channels=1,
                out_channels=16,
                kernel_size=3,
                stride=(1, 2, 2),
                padding=1
            ),

            nn.BatchNorm3d(16),

            nn.ReLU(),

            nn.MaxPool3d(
                kernel_size=(1, 2, 2)
            )
        )

        # --------------------------------
        # BLOCK 2: Lip movement features
        # --------------------------------

        self.conv2 = nn.Sequential(

            nn.Conv3d(
                in_channels=16,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm3d(32),

            nn.ReLU(),

            nn.MaxPool3d(
                kernel_size=(1, 2, 2)
            )
        )

        # --------------------------------
        # BLOCK 3: Advanced visual features
        # --------------------------------

        self.conv3 = nn.Sequential(

            nn.Conv3d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm3d(64),

            nn.ReLU(),

            nn.MaxPool3d(
                kernel_size=(1, 2, 2)
            )
        )

        # Reduce visual feature dimensions
        self.projection = nn.Sequential(

            nn.Linear(64 * 6 * 6, 256),

            nn.ReLU(),

            nn.Dropout(0.3)
        )

        # --------------------------------
        # Bidirectional LSTM
        # --------------------------------

        self.lstm = nn.LSTM(

            input_size=256,

            hidden_size=128,

            num_layers=2,

            batch_first=True,

            bidirectional=True,

            dropout=0.3
        )

        # --------------------------------
        # Character prediction layer
        # --------------------------------

        self.classifier = nn.Linear(
            256,
            vocab_size
        )

        self.log_softmax = nn.LogSoftmax(dim=-1)


    def forward(self, x):

        # Input: (B, 1, 75, 96, 96)

        x = self.conv1(x)

        # (B, 16, 75, 24, 24)

        x = self.conv2(x)

        # (B, 32, 75, 12, 12)

        x = self.conv3(x)

        # (B, 64, 75, 6, 6)

        # Move time dimension forward
        x = x.permute(0, 2, 1, 3, 4)

        # Flatten spatial features
        x = x.reshape(
            x.size(0),
            x.size(1),
            -1
        )

        # (B, 75, 2304)

        x = self.projection(x)

        # (B, 75, 256)

        x, _ = self.lstm(x)

        # (B, 75, 256)

        x = self.classifier(x)

        # (B, 75, 28)

        x = self.log_softmax(x)

        # CTC expects (T, B, C)
        x = x.permute(1, 0, 2).contiguous()

        # (75, B, 28)

        return x


# Test model architecture
if __name__ == "__main__":

    torch.manual_seed(42)

    model = AnahataNet(vocab_size=28)

    model.eval()

    print("\nANAHATA | Neural Network")
    print("-" * 45)

    # Count model parameters
    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Total parameters:", total_params)

    print("Trainable parameters:", trainable_params)

    # Create dummy input
    dummy_input = torch.randn(
        2, 1, 75, 96, 96
    )

    print("\nInput shape:", dummy_input.shape)

    # Test forward pass
    with torch.no_grad():

        output = model(dummy_input)

    print("Output shape:", output.shape)

    print(
        "Output contains NaN:",
        torch.isnan(output).any().item()
    )

    print("\nArchitecture test completed!")
