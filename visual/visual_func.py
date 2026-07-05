import os

import torch
import torchaudio.transforms as T
import numpy as np
import matplotlib.pyplot as plt



def save_logmel_from_tensor(
    waveform: torch.Tensor,
    save_path: str,
    sr: int,
    n_fft: int,
    hop_length: int,
    n_mels: int = 64,
    top_db: int = 80,
    power: float = 2.0,  # 2.0=功率谱, 1.0=幅度谱
):
    """
    waveform: [T] / [1,T] / [B,1,T] / [C,T]，数值建议在 [-1,1]
    save_path: 保存的 PNG 路径
    """

    # 1) 统一到单通道一条样本的形状 [T]
    x = waveform.detach()
    if x.dim() == 3:               # [B,1,T]
        x = x[0, 0]
    elif x.dim() == 2:             # [1,T] 或 [C,T]
        x = x.mean(dim=0)          # 多通道取均值 -> [T]
    elif x.dim() == 1:             # [T]
        pass
    else:
        raise ValueError(f"Unexpected waveform shape: {tuple(x.shape)}")

    x = x.to(dtype=torch.float32)
    device = x.device

    # 2) Mel 和 dB 变换（窗口放到同一 device）
    mel = T.MelSpectrogram(
        sample_rate=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        power=power,
        window_fn=lambda *a, **k: torch.hann_window(*a, **k).to(device),
    ).to(device)

    to_db = T.AmplitudeToDB(top_db=top_db).to(device)

    S = mel(x)            # [n_mels, T']
    S_db = to_db(S)       # dB

    # 3) 画图并保存
    S_db_np = S_db.cpu().numpy()
    T_frames = S_db_np.shape[1]
    times = np.arange(T_frames) * hop_length / sr

    plt.figure(figsize=(8, 3))
    im = plt.imshow(S_db_np, aspect="auto", origin="lower",
                    extent=[times[0], times[-1], 0, n_mels])
    plt.xlabel("Time (s)")
    plt.ylabel("Mel bins")
    cbar = plt.colorbar(im)
    cbar.set_label("dB")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


