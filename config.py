"""Shared protocol. All default paths are relative to the project directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datas"
OUTPUT = ROOT / "outputs"
DATASETS = ("mimic-iii", "mimic-iv", "mimic-iii-rare", "mimic-iv-rare")
EMB_DIM = 64
NHEAD = 2
LEARNING_RATE = 1e-4
EPOCHS = 50
SEED = 1203
THRESHOLD = 0.5
ALPHA = 0.5
GAMMA = 0.5
ALIGNMENT_WEIGHT = 0.05
TEMPERATURE = 0.07
MEMORY_BANK_SIZE = 512
CANDIDATE_POOL = 32
NUM_NEGATIVES = 4
