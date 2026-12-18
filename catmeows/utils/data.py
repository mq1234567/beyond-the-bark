"""Load the CatMeows clips, one meow at a time or grouped by recording session."""
from pathlib import Path

import librosa
import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold

DATA = Path.home() / "Downloads/CatMeows_dataset/dataset"
SITUATION_NUMBERS = {"B": 0, "F": 1, "I": 2}     # brushing, food, isolation
LENGTH = 4 * 8000                                # 4 seconds at 8 kHz


def load_catmeow_single_meow(pitch=0):
    """Every meow on its own. pitch shifts all clips by that many semitones.

    clips    tensor (440, 32000)
    targets  tensor (440,)
    folds    5 pairs of (train rows, test rows), with no cat in both
    """
    clips = []
    targets = []
    cat_ids = []

    for path in sorted(DATA.glob("*.wav")):
        situation, cat_id = path.name.split("_")[:2]
        waveform, _ = librosa.load(path, sr=8000)
        if pitch != 0:
            waveform = librosa.effects.pitch_shift(waveform, sr=8000, n_steps=pitch, n_fft=512)

        clips.append(np.resize(waveform, LENGTH))     # repeat short clips to fill 4 seconds
        targets.append(SITUATION_NUMBERS[situation])
        cat_ids.append(cat_id)

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    folds = list(splitter.split(clips, targets, groups=cat_ids))

    return torch.from_numpy(np.stack(clips)), torch.tensor(targets), folds


def load_catmeow_whole_session(pitch=0):
    """Meows grouped by recording session, with the same test cats in each fold.

    clips    list of 102 tensors, each (number of meows, 32000)
    targets  tensor (102,)
    folds    5 pairs of (train sessions, test sessions), with no cat in both
    """
    clips, targets, folds = load_catmeow_single_meow(pitch)

    session_of_clip = np.array([path.stem[:-2] for path in sorted(DATA.glob("*.wav"))])
    sessions = np.unique(session_of_clip)

    session_clips = []
    session_targets = []
    for session in sessions:
        rows = np.where(session_of_clip == session)[0]
        session_clips.append(clips[rows])
        session_targets.append(targets[rows[0]])

    session_folds = []
    for train, test in folds:
        is_test = np.isin(sessions, session_of_clip[test])
        session_folds.append((np.where(~is_test)[0], np.where(is_test)[0]))

    return session_clips, torch.stack(session_targets), session_folds
