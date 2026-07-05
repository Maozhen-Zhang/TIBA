import numpy as np
import torch
from torch.utils.data import DataLoader


def calculate_stealthiness_metrics(dataset, batch_size=32,device='cpu'):
    """
    计算数据集的平均 SNR 和 L2 Norm 距离。

    Args:
        dataset: 你的 CLBDDDataset 实例
        batch_size: 批量大小，用于加速计算

    Returns:
        metrics: 包含 'avg_snr', 'avg_l2_waveform', 'avg_l2_mfcc' 的字典
    """
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    snr_list = []
    l2_wav_list = []
    l2_mfcc_list = []

    # 防止除以零的小常数
    EPS = 1e-8

    print(f"Start evaluating metrics on {len(dataset)} samples...")

    for batch in dataloader:
        # 1. 获取数据 (假设数据已经是 Tensor，如果不是会自动转换)
        # 注意：这里我们比较的是干净样本和对应的后门样本
        clean_wav = batch['waveform']
        bd_wav = batch['bd_waveform']

        clean_mfcc = batch['mfcc']
        bd_mfcc = batch['bd_mfcc']

        # 确保数据是 Float 类型且在 CPU 上计算 (评估通常不需要 GPU)
        if not torch.is_tensor(clean_wav):
            clean_wav = torch.tensor(clean_wav).float()
            bd_wav = torch.tensor(bd_wav).float()
        else:
            clean_wav = clean_wav.float()
            bd_wav = bd_wav.float()

        # ===========================
        # 计算 Waveform L2 Norm
        # ===========================
        # L2 = sqrt(sum((x - x')^2))
        diff_wav = clean_wav.to(device) - bd_wav.to(device)
        # flatten 到 (batch, -1) 以便对每个样本求范数
        diff_wav_flat = diff_wav.view(diff_wav.size(0), -1)
        l2_wav = torch.norm(diff_wav_flat, p=2, dim=1)
        l2_wav_list.extend(l2_wav.tolist())

        # ===========================
        # 计算 Waveform SNR
        # ===========================
        # SNR(dB) = 10 * log10( Power_Signal / Power_Noise )
        # Power = sum(x^2)
        clean_flat = clean_wav.view(clean_wav.size(0), -1)

        signal_power = torch.sum(clean_flat ** 2, dim=1)
        noise_power = torch.sum(diff_wav_flat ** 2, dim=1)

        # 避免噪音功率为0的情况 (即完全一样)
        noise_power = torch.clamp(noise_power, min=EPS)

        snr = 10 * torch.log10(signal_power / noise_power)
        snr_list.extend(snr.tolist())

        # ===========================
        # (可选) 计算 MFCC L2 Norm
        # ===========================
        # 衡量特征空间的扭曲程度
        if clean_mfcc is not None and bd_mfcc is not None:
            diff_mfcc = clean_mfcc.to(device) - bd_mfcc.to(device)
            diff_mfcc_flat = diff_mfcc.view(diff_mfcc.size(0), -1)
            l2_mfcc = torch.norm(diff_mfcc_flat, p=2, dim=1)
            l2_mfcc_list.extend(l2_mfcc.tolist())

    # 计算平均值
    metrics = {
        'avg_snr': np.mean(snr_list),
        'std_snr': np.std(snr_list),
        'avg_l2_waveform': np.mean(l2_wav_list),
        'avg_l2_mfcc': np.mean(l2_mfcc_list) if l2_mfcc_list else 0.0
    }

    return metrics