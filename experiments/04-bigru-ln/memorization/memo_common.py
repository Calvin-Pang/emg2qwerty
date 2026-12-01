"""Shared helpers for the GRU memorization test (not part of the repo)."""
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from emg2qwerty import transforms
from emg2qwerty.charset import charset
from emg2qwerty.data import LabelData, WindowedEMGDataset

REPO = Path("/home/ericzhou/emg2qwerty")
RUN = REPO / "logs/2026-11-29/10-55-01"
CFG = OmegaConf.load(RUN / "hydra_configs/config.yaml")
BLANK = charset().null_class


def fixed_batch(n=8, session_idx=0):
    """n consecutive 4 s windows from one train session, val transforms (no aug)."""
    sess = CFG.dataset.train[session_idx]
    path = REPO / "data" / f"{sess.session}.hdf5"
    # Same as config transforms.val: ToTensor + LogSpectrogram, no augmentation
    tf = transforms.Compose([
        transforms.ToTensor(fields=["emg_left", "emg_right"]),
        transforms.LogSpectrogram(n_fft=64, hop_length=16)])
    ds = WindowedEMGDataset(path, transform=tf, window_length=8000,
                            padding=(1800, 200), jitter=False)
    return WindowedEMGDataset.collate([ds[i] for i in range(n)])


def build_gru(hidden_size=256, **kw):
    from emg2qwerty.lightning import GRUCTCModule
    return GRUCTCModule(
        in_features=528, mlp_features=[384], hidden_size=hidden_size,
        optimizer=CFG.optimizer, lr_scheduler=CFG.lr_scheduler, decoder=CFG.decoder,
        **kw)


def text(labels):
    return LabelData.from_labels(labels).text


def greedy(emissions_tn, length):
    """Greedy CTC decode for one item: argmax, collapse repeats, drop blanks."""
    best = emissions_tn[:length].argmax(-1).tolist()
    out, prev = [], None
    for c in best:
        if c != prev and c != BLANK:
            out.append(c)
        prev = c
    return text(out)


def build_tds():
    from emg2qwerty.lightning import TDSConvCTCModule
    return TDSConvCTCModule(
        in_features=528, mlp_features=[384], block_channels=[24, 24, 24, 24],
        kernel_width=32, optimizer=CFG.optimizer, lr_scheduler=CFG.lr_scheduler,
        decoder=CFG.decoder)
