
from pathlib import Path
import zipfile

# Locate project directory
ROOT = Path(__file__).resolve().parents[1]

# Dataset directory
GRID_DIR = ROOT / "data/raw/grid"

# ZIP files to extract
zip_files = ["s1.zip", "alignments.zip"]

for filename in zip_files:

    zip_path = GRID_DIR / filename

    if not zip_path.exists():
        print(f"File not found: {filename}")
        continue

    output_dir = GRID_DIR / zip_path.stem

    print(f"Extracting {filename}...")

    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(output_dir)

    print(f"Successfully extracted {filename}")

# Find video and alignment files
videos = [
    p for p in GRID_DIR.rglob("*")
    if p.suffix.lower() in [".mpg", ".mpeg", ".mp4", ".avi"]
]

alignments = list(GRID_DIR.rglob("*.align"))

print("\nANAHATA | Dataset Summary")
print("-" * 40)

print("Total videos:", len(videos))
print("Total alignment files:", len(alignments))

if videos:
    print("\nSample video:", videos[0].relative_to(GRID_DIR))

if alignments:
    print("\nSample alignment:", alignments[0].relative_to(GRID_DIR))

    print("\nAlignment contents:")
    print(alignments[0].read_text())
