"""PPG-DaLiA data utilities for the Modified PULSE MoE model."""

from __future__ import annotations

import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


SUBJECT_PATTERN = re.compile(r"^S(\d+)$")


@dataclass(frozen=True)
class DaliaArrays:
    x: np.ndarray
    y: np.ndarray
    subjects: np.ndarray
    segment_indices: np.ndarray
    start_samples: np.ndarray
    sampling_rate: float
    window_size: int
    stride_size: int


def discover_subjects(data_dir: Path) -> list[int]:
    subjects: list[int] = []
    for path in Path(data_dir).iterdir():
        match = SUBJECT_PATTERN.match(path.name)
        if path.is_dir() and match:
            subjects.append(int(match.group(1)))
    if not subjects:
        raise FileNotFoundError(f"No subject folders like S1 found under {data_dir}")
    return sorted(subjects)


def expand_subjects(spec: str, available_subjects: Sequence[int]) -> list[int]:
    if spec.lower() == "all":
        return list(available_subjects)

    selected: list[int] = []
    for raw_token in spec.split(","):
        token = raw_token.strip().upper().replace("S", "")
        if not token:
            continue
        if "-" in token:
            start_s, stop_s = token.split("-", 1)
            start, stop = int(start_s), int(stop_s)
            step = 1 if start <= stop else -1
            selected.extend(range(start, stop + step, step))
        else:
            selected.append(int(token))

    available = set(int(s) for s in available_subjects)
    missing = [subject for subject in selected if subject not in available]
    if missing:
        raise ValueError(f"Requested subjects not found under data root: {missing}")
    return sorted(dict.fromkeys(selected))


def _window_view(signal: np.ndarray, window_size: int, stride_size: int) -> np.ndarray:
    """
    입력: [전체 sample 수, 4]
    출력: [N, 256, 4]
    """
    signal = np.asarray(signal)
    if signal.ndim != 2:
        raise ValueError(f"Expected signal shape [time, channels], got {signal.shape}")
    n_windows = 1 + (signal.shape[0] - window_size) // stride_size
    if n_windows <= 0:
        raise ValueError("Signal is shorter than one window")

    shape = (n_windows, window_size, signal.shape[1])
    strides = (signal.strides[0] * stride_size, signal.strides[0], signal.strides[1])
    windows = np.lib.stride_tricks.as_strided(signal, shape=shape, strides=strides)
    return np.asarray(windows)


def load_subject_windows(
    data_dir: Path,
    subject_id: int,
    sampling_rate: float = 32.0,
    window_seconds: float = 8.0,
    stride_seconds: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load one PPG-DaLiA subject as [N, 4, T] windows.

    PPG-DaLiA wrist BVP is 64 Hz while ACC is 32 Hz. Existing project code
    downsamples BVP by two and trains on 32 Hz windows.
    """

    subject_name = f"S{int(subject_id)}"
    pkl_path = Path(data_dir) / subject_name / f"{subject_name}.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(f"Missing subject pickle: {pkl_path}")

    with pkl_path.open("rb") as f:
        subject = pickle.load(f, encoding="latin1")

    ppg = subject["signal"]["wrist"]["BVP"][::2].astype("float32")
    acc = subject["signal"]["wrist"]["ACC"].astype("float32")
    labels = subject["label"].astype("float32").reshape(-1, 1)

    min_len = min(ppg.shape[0], acc.shape[0])
    ppg = ppg[:min_len]
    acc = acc[:min_len]

    signal = np.concatenate([ppg, acc], axis=1).astype("float32")
    window_size = int(round(float(sampling_rate) * float(window_seconds)))
    stride_size = int(round(float(sampling_rate) * float(stride_seconds)))
    windows = _window_view(signal, window_size, stride_size)
    windows = np.moveaxis(windows, 1, 2).astype("float32")

    n = min(windows.shape[0], labels.shape[0])
    windows = windows[:n]
    labels = labels[:n].astype("float32")

    segment_indices = np.arange(n, dtype="int64")
    start_samples = segment_indices * stride_size
    subjects = np.full(n, int(subject_id), dtype="int64")
    return windows, labels, subjects, segment_indices, start_samples


def load_dalia_arrays(
    data_dir: Path,
    subjects: Iterable[int],
    sampling_rate: float = 32.0,
    window_seconds: float = 8.0,
    stride_seconds: float = 2.0,
) -> DaliaArrays:
    """
    여러 피험자의 데이터를 모두 합친다
    """
    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    subject_list: list[np.ndarray] = []
    segment_list: list[np.ndarray] = []
    start_list: list[np.ndarray] = []

    for subject_id in subjects:
        x, y, s, segment, start = load_subject_windows(
            data_dir=data_dir,
            subject_id=int(subject_id),
            sampling_rate=sampling_rate,
            window_seconds=window_seconds,
            stride_seconds=stride_seconds,
        )
        x_list.append(x)
        y_list.append(y)
        subject_list.append(s)
        segment_list.append(segment)
        start_list.append(start)

    window_size = int(round(float(sampling_rate) * float(window_seconds)))
    stride_size = int(round(float(sampling_rate) * float(stride_seconds)))
    return DaliaArrays(
        x=np.concatenate(x_list, axis=0),
        y=np.concatenate(y_list, axis=0),
        subjects=np.concatenate(subject_list, axis=0),
        segment_indices=np.concatenate(segment_list, axis=0),
        start_samples=np.concatenate(start_list, axis=0),
        sampling_rate=float(sampling_rate),
        window_size=window_size,
        stride_size=stride_size,
    )


def make_sequence_starts(arrays: DaliaArrays, subjects: Iterable[int], seq_len: int) -> np.ndarray:
    if seq_len < 1:
        raise ValueError("seq_len must be >= 1")

    subjects = list(subjects)
    if seq_len == 1:
        return np.flatnonzero(np.isin(arrays.subjects, subjects))

    starts: list[int] = []
    for subject_id in subjects:
        subject_indices = np.flatnonzero(arrays.subjects == int(subject_id))
        if subject_indices.size < seq_len:
            continue
        order = np.argsort(arrays.segment_indices[subject_indices])
        subject_indices = subject_indices[order]
        segments = arrays.segment_indices[subject_indices]
        for offset in range(0, subject_indices.size - seq_len + 1):
            span = segments[offset : offset + seq_len]
            if np.all(np.diff(span) == 1):
                starts.append(int(subject_indices[offset]))
    return np.asarray(starts, dtype="int64")


SUBJECT_GROUPS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15))


def split_subjects(subjects, test_subject):
    held_out = next(group for group in SUBJECT_GROUPS if test_subject in group)
    train = sorted(set(subjects) - set(held_out))
    validation = sorted(set(subjects).intersection(held_out) - {test_subject})
    if not train or not validation:
        raise ValueError("Include a validation subject in the test group and training subjects outside it")
    return train, validation


def fit_statistics(arrays, train_subjects):
    """One mean and standard deviation per modality, fitted on training windows only."""
    x = arrays.x[np.isin(arrays.subjects, train_subjects)]
    stats = {}
    for name, values in (("ppg", x[:, :1]), ("acc", x[:, 1:])):
        stats[name] = [float(values.mean(dtype=np.float64)), max(float(values.std(dtype=np.float64)), 1e-6)]
    return stats


class DaliaSequenceDataset(Dataset):
    """Return consecutive windows as ppg [S,1,T], acc [S,3,T], hr [S]."""

    def __init__(self, arrays: DaliaArrays, sequence_starts: np.ndarray, seq_len: int, stats: dict) -> None:
        self.arrays = arrays
        params = np.array([stats["ppg"]] + [stats["acc"]] * 3, dtype=np.float32)
        self.mean, self.std = params[:, :1], params[:, 1:]
        self.sequence_starts = np.asarray(sequence_starts, dtype="int64")
        self.seq_len = int(seq_len)

    def __len__(self) -> int:
        return int(self.sequence_starts.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        start = int(self.sequence_starts[int(idx)])
        stop = start + self.seq_len
        x = (self.arrays.x[start:stop] - self.mean) / self.std
        y = self.arrays.y[start:stop, 0]

        return {
            "ppg": torch.from_numpy(x[:, :1, :]),
            "acc": torch.from_numpy(x[:, 1:4, :]),
            "hr": torch.from_numpy(y),
            "subject": torch.tensor(int(self.arrays.subjects[stop - 1]), dtype=torch.long),
            "segment_index": torch.tensor(int(self.arrays.segment_indices[stop - 1]), dtype=torch.long),
            "start_sample": torch.tensor(int(self.arrays.start_samples[stop - 1]), dtype=torch.long),
        }
