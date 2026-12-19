import re
from pathlib import Path

import librosa
import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold

SAMPLE_RATE = 8000
CLIP_SAMPLES = 4 * SAMPLE_RATE     # every clip becomes 4 seconds: short ones repeat, long ones are cut
PITCH_STYLES = {"much_lower": -4, "lower": -2, "higher": 2, "much_higher": 4}     # semitones


# ==================== CatMeows ====================

CATMEOW_PATH = Path.home() / "Downloads/CatMeows_dataset/dataset"


def load_catmeow(format="single_meow", path=CATMEOW_PATH):
    """Returns clips, targets (0 = brushing, 1 = food, 2 = isolation) and 5 (train, test) folds.

    single_meow:    clips (440, 32000), targets (440,)
    whole_session:  clips list of 102 tensors (meows, 32000), targets (102,)
    """
    assert format in ("single_meow", "whole_session")
    files = sorted(path.glob("*.wav"))     # named situation_cat_breed_sex_owner_session+number

    clips = torch.stack([
        torch.from_numpy(np.resize(librosa.load(file, sr=SAMPLE_RATE)[0], CLIP_SAMPLES)) for file in files])
    targets = torch.tensor(["BFI".index(file.name[0]) for file in files])

    # no cat is in both train and test
    cats = [file.name.split("_")[1] for file in files]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    folds = list(splitter.split(clips, targets, cats))

    if format == "whole_session":
        sessions = [file.stem[:-2] for file in files]
        _, first_meow, meow_count = np.unique(sessions, return_index=True, return_counts=True)
        clips = list(clips.split(meow_count.tolist()))
        targets = targets[first_meow]
        folds = [(np.where(np.isin(first_meow, train))[0], np.where(np.isin(first_meow, test))[0])
                 for train, test in folds]

    return clips, targets, folds


def augment_catmeow(clips, style="higher"):
    """Pitch-shifted copy of the clips from load_catmeow, in the same format."""
    shifted = [torch.from_numpy(librosa.effects.pitch_shift(
        clip.numpy(), sr=SAMPLE_RATE, n_steps=PITCH_STYLES[style], n_fft=512)) for clip in clips]
    return shifted if isinstance(clips, list) else torch.stack(shifted)


# ==================== CatSound ====================

CATSOUND_PATH = Path.home() / "Downloads/NAYA_DATA_AUG1X"
CATSOUND_MOODS = ["Angry", "Defence", "Fighting", "Happy", "HuntingMind",
                  "Mating", "MotherCall", "Paining", "Resting", "Warning"]


def load_catsound(path=CATSOUND_PATH):
    """Returns clips (2961, 32000), targets (2961,) as positions in CATSOUND_MOODS, and 5 (train, test) folds."""
    files = sorted(file for file in path.glob("*/*.mp3") if "_aug" not in file.name)     # originals only

    clips = torch.stack([
        torch.from_numpy(np.resize(librosa.load(file, sr=SAMPLE_RATE)[0], CLIP_SAMPLES)) for file in files])
    targets = torch.tensor([CATSOUND_MOODS.index(file.parent.name) for file in files])

    # no cat ids here, but neighbouring numbers are often the same cat, so keep blocks of 20 together
    blocks = []
    for file in files:
        series, number = re.match(r"(\D*)(\d*)", file.stem).groups()     # cat_youtube0041 -> cat_youtube, 0041
        blocks.append(f"{series.lower()} {int(number or 0) // 20}")
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    folds = list(splitter.split(clips, targets, blocks))

    return clips, targets, folds


def augment_catsound(clips, style="higher"):
    """Pitch-shifted copy of the clips from load_catsound."""
    return torch.stack([torch.from_numpy(librosa.effects.pitch_shift(
        clip.numpy(), sr=SAMPLE_RATE, n_steps=PITCH_STYLES[style], n_fft=512)) for clip in clips])
