from pathlib import Path
import random
import shutil
import csv
from config.base_config import get_config
"""
This file is used to randomly select 20 pdf to check if the ingestion pipeline works properly
"""
cfg = get_config()
print(cfg.ingestion.chunk_size)

ROOT=cfg.root_dir

SOURCE = ROOT/"Data/Pfizer"  # Change this
OUTPUT = ROOT/ "Data/Pfizer_sample_20"
SAMPLE_SIZE = cfg.sampling.sample_size
SEED = cfg.sampling.seed  # Change this for a different sample

if not SOURCE.is_dir():
    raise FileNotFoundError(f"Source folder does not exist: {SOURCE}")

# Sort so the same seed produces the same sample for an unchanged corpus.
documents = sorted(
    (p for p in SOURCE.rglob("*")
     if p.is_file() and p.suffix.lower() == ".pdf"),
    key=lambda p: p.relative_to(SOURCE).as_posix(),
)

if len(documents) < SAMPLE_SIZE:
    raise ValueError(
        f"Found only {len(documents)} PDFs; need {SAMPLE_SIZE}."
    )

selected = random.Random(SEED).sample(documents, SAMPLE_SIZE)

# Prevent accidentally mixing this sample with an earlier run.
OUTPUT.mkdir(parents=True, exist_ok=False)

with (OUTPUT / "manifest.csv").open(
    "w", newline="", encoding="utf-8"
) as manifest:
    writer = csv.writer(manifest)
    writer.writerow(["relative_path", "size_bytes"])

    for source in selected:
        relative_path = source.relative_to(SOURCE)
        destination = OUTPUT / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        writer.writerow([str(relative_path), source.stat().st_size])

print(f"Selected {SAMPLE_SIZE} of {len(documents)} PDFs.")
print(f"Sample saved to: {OUTPUT}")