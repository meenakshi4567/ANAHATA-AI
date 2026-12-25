
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/processed/grid/s1"

files = sorted(DATA_DIR.glob("*.npy"))

print("\nANAHATA | Preprocessing Validation")
print("-" * 45)

valid = 0
invalid = 0

for file in files:

    sequence = np.load(file)

    if (
        sequence.shape == (75, 96, 96, 1)
        and sequence.dtype == np.uint8
    ):

        valid += 1

        print(f"{file.stem} | VALID")

    else:

        invalid += 1

        print(f"{file.stem} | INVALID")

print("\nValid samples:", valid)
print("Invalid samples:", invalid)

# Preview the first three processed videos
for file in files[:3]:

    sequence = np.load(file)

    print("\nPreviewing:", file.stem)

    for frame in sequence:

        frame = frame.squeeze()

        preview = cv2.resize(frame, (384, 384))

        cv2.imshow("ANAHATA | Mouth Preview", preview)

        if cv2.waitKey(40) & 0xFF == ord("q"):
            break

cv2.destroyAllWindows()

print("\nValidation completed!")
