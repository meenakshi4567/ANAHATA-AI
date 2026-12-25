
from pathlib import Path
from collections import defaultdict
import csv

# Project paths
ROOT = Path(__file__).resolve().parents[1]

GRID_DIR = ROOT / "data/raw/grid"

VIDEO_DIR = GRID_DIR / "s1" / "s1"

ALIGN_DIR = (
    GRID_DIR / "alignments" / "alignments" / "s1"
)

OUTPUT_PATH = ROOT / "data/processed/metadata.csv"

# Check directories
if not VIDEO_DIR.exists():
    raise FileNotFoundError(VIDEO_DIR)

if not ALIGN_DIR.exists():
    raise FileNotFoundError(ALIGN_DIR)

# Find all video files
videos = sorted([
    p for p in VIDEO_DIR.rglob("*")
    if p.suffix.lower() in [
        ".mpg", ".mpeg", ".mp4", ".avi"
    ]
])

# Find all alignment files
alignments = sorted(ALIGN_DIR.rglob("*.align"))

# Group videos by sample ID
video_groups = defaultdict(list)

for video in videos:
    video_groups[video.stem].append(video)

# Group alignments by sample ID
alignment_groups = defaultdict(list)

for alignment in alignments:
    alignment_groups[alignment.stem].append(alignment)


# Function to extract the transcript
def read_transcript(path):

    words = []

    with open(path, "r", encoding="utf-8") as file:

        for line in file:

            parts = line.strip().split()

            if len(parts) == 3:

                word = parts[2].lower()

                # Remove silence markers
                if word not in ["sil", "sp"]:
                    words.append(word)

    return " ".join(words)


records = []

duplicate_videos = 0
duplicate_alignments = 0
missing_alignments = 0
invalid_samples = 0
conflicting_labels = 0

# Match videos with transcripts
for sample_id, video_paths in video_groups.items():

    if len(video_paths) > 1:
        duplicate_videos += len(video_paths) - 1

    if sample_id not in alignment_groups:
        missing_alignments += 1
        continue

    alignment_paths = alignment_groups[sample_id]

    if len(alignment_paths) > 1:
        duplicate_alignments += len(alignment_paths) - 1

    # Check that duplicate labels agree
    transcripts = {
        read_transcript(path)
        for path in alignment_paths
    }

    if len(transcripts) != 1:
        conflicting_labels += 1
        continue

    transcript = next(iter(transcripts))

    # GRID sentences contain six words
    if len(transcript.split()) != 6:
        invalid_samples += 1
        continue

    # Keep one video per sample ID
    video = video_paths[0]

    records.append({
        "sample_id": sample_id,
        "speaker": "s1",
        "video_path": video.relative_to(ROOT).as_posix(),
        "transcript": transcript
    })

# Create output directory
OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

# Save metadata as CSV
with open(
    OUTPUT_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "sample_id",
            "speaker",
            "video_path",
            "transcript"
        ]
    )

    writer.writeheader()
    writer.writerows(records)

# Display summary
print("\nANAHATA | Metadata Preparation")
print("-" * 45)

print("Speaker 1 video files:", len(videos))
print("Speaker 1 alignment files:", len(alignments))

print("Unique video IDs:", len(video_groups))
print("Duplicate videos:", duplicate_videos)
print("Duplicate alignments:", duplicate_alignments)
print("Missing alignments:", missing_alignments)
print("Conflicting labels:", conflicting_labels)
print("Invalid samples:", invalid_samples)
print("Valid training samples:", len(records))

print("\nFirst 5 samples:")

for record in records[:5]:

    print(
        record["sample_id"],
        "->",
        record["transcript"]
    )

print("\nMetadata saved:", OUTPUT_PATH)
