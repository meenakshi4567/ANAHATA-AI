
import torch
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

VOCAB_PATH = ROOT / "data/processed/vocabulary.json"


# Load character vocabulary
with open(VOCAB_PATH, "r", encoding="utf-8") as file:

    vocabulary = json.load(file)

IDX_TO_CHAR = {
    int(index): character
    for index, character
    in vocabulary["idx_to_char"].items()
}

BLANK_INDEX = vocabulary["blank_index"]


# CTC greedy decoding
def greedy_decode(log_probs):

    # Input shape: (T, B, C)
    predictions = torch.argmax(
        log_probs, dim=-1
    )

    # Convert to (B, T)
    predictions = predictions.transpose(0, 1)

    decoded_sentences = []

    for sequence in predictions:

        characters = []

        previous = None

        for index in sequence.tolist():

            # Remove consecutive repetitions
            # and ignore CTC blank tokens
            if (
                index != previous
                and index != BLANK_INDEX
            ):

                characters.append(
                    IDX_TO_CHAR[index]
                )

            previous = index

        sentence = "".join(characters)

        decoded_sentences.append(sentence)

    return decoded_sentences


# Test the decoder
if __name__ == "__main__":

    # Simulated predictions for "bin"
    sequence = [
        0, 3, 3, 0,
        10, 10, 0,
        15, 15, 0
    ]

    dummy_output = torch.full(
        (len(sequence), 1, 28),
        -10.0
    )

    for t, index in enumerate(sequence):

        dummy_output[t, 0, index] = 10.0

    dummy_output = torch.log_softmax(
        dummy_output, dim=-1
    )

    result = greedy_decode(dummy_output)

    print("\nANAHATA | CTC Decoder")
    print("-" * 45)

    print("Input sequence:", sequence)

    print("Decoded text:", result[0])

    assert result[0] == "bin"

    print("Decoder test completed!")
