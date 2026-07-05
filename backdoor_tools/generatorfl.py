import torch
import torch.nn as nn
import os
import random

import numpy as np
import torch

from torch import nn, optim
from tools.dataset import MFCC

import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F


class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, padding_mode='reflect'),
            nn.GroupNorm(8, out_channels),
            nn.LeakyReLU(0.2)
        )

    def forward(self, x):
        return self.conv(x)


class UpBlock(nn.Module):
    def __init__(self, in_channels, skip_channels):
        super().__init__()

        # 【关键修复】自动调整 GroupNorm 的组数
        # 当 skip_channels 为 1 时 (最后一层)，不能被 8 整除
        # 所以如果通道数 < 8，我们就强制使用 1 组
        num_groups = 8
        if skip_channels < 8:
            num_groups = 1

        self.conv = nn.Sequential(
            nn.ConvTranspose1d(in_channels, skip_channels, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(num_groups, skip_channels),
            nn.ReLU()
        )

    def forward(self, x, skip):
        # 1. 上采样
        x = self.conv(x)

        # 2. 尺寸对齐
        if x.shape[-1] != skip.shape[-1]:
            x = F.interpolate(x, size=skip.shape[-1], mode='linear', align_corners=False)

        # 3. 拼接
        return torch.cat([x, skip], dim=1)

class WaveUNetGenerator(nn.Module):
    def __init__(self, input_channels=1, base_channels=32, depth=4):
        super().__init__()

        # ----------------------------------------
        # 1. Encoder (Downsampling)
        # ----------------------------------------
        self.downs = nn.ModuleList()
        self.enc_channels = []  # 记录 skip 的通道数

        curr_channels = input_channels

        for i in range(depth):
            # 【关键】先记录 Input Channels (这才是 Skip 的大小)
            # 例如: [1, 32, 64, 128]
            self.enc_channels.append(curr_channels)

            out_channels = base_channels * (2 ** i)
            self.downs.append(DownBlock(curr_channels, out_channels))

            curr_channels = out_channels

        # ----------------------------------------
        # 2. Bottleneck
        # ----------------------------------------
        # Encoder 最后输出是 256，Botleneck 输出 512
        self.bottleneck = nn.Sequential(
            nn.Conv1d(curr_channels, curr_channels * 2, kernel_size=3, padding=1, padding_mode='reflect'),
            nn.LeakyReLU(0.2),
            nn.Conv1d(curr_channels * 2, curr_channels * 2, kernel_size=3, padding=1, padding_mode='reflect'),
            nn.LeakyReLU(0.2)
        )
        curr_channels = curr_channels * 2

        # ----------------------------------------
        # 3. Decoder (Upsampling)
        # ----------------------------------------
        self.ups = nn.ModuleList()

        # 倒序: range(3, -1, -1) -> 3, 2, 1, 0
        for i in range(depth - 1, -1, -1):
            skip_channels = self.enc_channels[i]

            # 这里的 curr_channels 是上一层的输出 (例如 Bottleneck 的 512)
            # skip_channels 是我们要拼接的目标 (例如 128)
            self.ups.append(UpBlock(in_channels=curr_channels, skip_channels=skip_channels))

            # 经过 UpBlock 后:
            # ConvT 输出是 skip_channels
            # Concat 后总输出是 skip_channels + skip_channels = skip_channels * 2
            curr_channels = skip_channels * 2

        # ----------------------------------------
        # 4. Final Output
        # ----------------------------------------
        # 此时 curr_channels 应该是 1 * 2 = 2
        self.final = nn.Conv1d(curr_channels, 1, kernel_size=7, padding=3, padding_mode='reflect')

        nn.init.constant_(self.final.weight, 0)
        nn.init.constant_(self.final.bias, 0)

    def forward(self, waveform):
        # 1. Encoder
        skips = []
        x = waveform
        for down in self.downs:
            # 【关键】先保存 Skip (对应 __init__ 里的 enc_channels 顺序)
            skips.append(x)
            x = down(x)

        # 2. Bottleneck
        x = self.bottleneck(x)

        # 3. Decoder
        skips = reversed(skips)
        for up, skip in zip(self.ups, skips):
            x = up(x, skip)

        # 4. Output
        # 直接输出 Raw Noise，交给 snr_mixer 处理幅度
        raw_noise = self.final(x)

        return raw_noise

# --- 测试代码 ---
if __name__ == "__main__":
    # 模拟一个 Batch=2, 长度=16000 的音频
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dummy_audio = torch.randn(2, 1, 16000).to(device)

    # 实例化
    gen = AudioNoiseGenerator(eps=0.1).to(device)

    # 前向传播
    noise = gen(dummy_audio)

    print(f"Input shape: {dummy_audio.shape}")
    print(f"Noise shape: {noise.shape}")
    print(f"Max noise val: {torch.max(torch.abs(noise)).item()}")

    # 验证是否遵守了 eps 约束
    limit = torch.max(torch.abs(dummy_audio)) * 0.1
    print(f"Theoretical Limit (approx): {limit.item()}")


def prepare_attack_generatorfl(args,
                           clean_train_wav,
                           clean_test_wav,
                           clean_train_mfcc,
                           clean_test_mfcc,
                           clean_train_label,
                           clean_test_label):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    products_path = f'./backdoor_products/{args.result}/{args.attack}'
    os.makedirs(products_path, exist_ok=True)
    poisoned_data_path = os.path.join(products_path, f"{args.dataset}_{args.model}_tl{str(args.target_label)}_pr{str(args.poisoning_rate)}/")
    if os.path.exists(poisoned_data_path + 'bd_train_wav.npy') and args.loading_prepare_data_backdoor:
        print('|--- Load Poisoned dataset.')
        bd_train_wav = torch.tensor(np.load(poisoned_data_path + "bd_train_wav.npy", allow_pickle=True)).to(device)
        bd_test_wav = torch.tensor(np.load(poisoned_data_path + "bd_test_wav.npy", allow_pickle=True)).to(device)
        bd_train_mfcc = torch.tensor(np.load(poisoned_data_path + "bd_train_mfcc.npy", allow_pickle=True)).to(device)
        bd_test_mfcc = torch.tensor(np.load(poisoned_data_path + "bd_test_mfcc.npy", allow_pickle=True)).to(device)
        bd_train_label = torch.tensor(np.load(poisoned_data_path + "bd_train_label.npy", allow_pickle=True)).to(device)
        bd_test_label = torch.tensor(np.load(poisoned_data_path + "bd_test_label.npy", allow_pickle=True)).to(device)
        poison_index_train = torch.tensor(np.load(poisoned_data_path + "poison_index_train.npy", allow_pickle=True)).to(device)
        poison_index_test = torch.tensor(np.load(poisoned_data_path + "poison_index_test.npy", allow_pickle=True)).to(device)
        ori_train_label = torch.tensor(np.load(poisoned_data_path + "ori_train_label.npy", allow_pickle=True)).to(device)
        ori_test_label = torch.tensor(np.load(poisoned_data_path + "ori_test_label.npy", allow_pickle=True)).to(device)
        print('|--- Poisoned Dataset loaded.')
        return bd_train_wav, bd_test_wav, bd_train_mfcc, bd_test_mfcc, bd_train_label, bd_test_label, poison_index_train, poison_index_test,ori_train_label, ori_test_label
    elif os.path.exists(poisoned_data_path) and not args.loading_prepare_data_backdoor:
        print('|--- Poisoned dataset not loading it, need to prepare it again.')
    ### train benign model
    benign_model_path = f'{products_path}/benign_model_{args.dataset}_{args.model}.pt'
    if not os.path.exists(benign_model_path) and args.loading_prepare_data_backdoor:
        assert ('|--- Benign model not found, need to train benign model first.')
    print(f"|---------------------- train benign model for FlowMur attack -----------------------")
    print(f"|---loading benign model in {benign_model_path}")
    print(f"|------------------------------------------------------------------------------------")

    ### generate trigger and load
    trigger_path = f'{products_path}/trigger_{args.dataset}_{args.model}.npy'
    if not os.path.exists(trigger_path):
        assert ('|--- Trigger not found, need to generate trigger first.')
    print(f"------------- load trigger for FlowMur attack ---------------------------------------")
    print(f"|---loading trigger in {trigger_path}")
    print(f"|------------------------------------------------------------------------------------")
    ###########
    clean_train_label = torch.tensor(clean_train_label)
    clean_test_label = torch.tensor(clean_test_label)
    clean_train_wav = torch.tensor(clean_train_wav)
    clean_test_wav = torch.tensor(clean_test_wav)
    ori_train_label = clean_train_label.clone()
    ori_test_label = clean_test_label.clone()

    # target_label_index = torch.where(clean_train_label == args.target_label)[0]
    # poison_num = int(target_label_index.shape[0] * args.poisoning_rate)
    # print("|--- Poison Num is :", poison_num)
    # poison_index = target_label_index[torch.randperm(len(target_label_index))[:poison_num]]
    # poison_index_train = torch.zeros(len(clean_train_label), dtype=torch.long)
    # poison_index_train[poison_index] = 1

    poison_index_train = torch.zeros(len(clean_train_label), dtype=torch.long)
    poison_index_test = torch.zeros(len(clean_test_label), dtype=torch.long)

    bd_train_wavform = clean_train_wav.clone()
    bd_train_label = clean_train_label.clone()
    bd_train_label = bd_train_label.fill_(args.target_label)

    bd_train_mfcc = MFCC(clean_train_wav, args).permute(0, 1, 3, 2).to(device)
    bd_test_waveform = clean_test_wav.clone().to(torch.float32)
    bd_test_label = clean_test_label.clone()
    bd_test_label = bd_test_label.fill_(args.target_label)



    bd_test_mfcc = MFCC(bd_test_waveform, args).permute(0, 1, 3, 2).to(device)
    if args.save_prepare_data_backdoor:
        if not os.path.exists(poisoned_data_path):
            os.makedirs(poisoned_data_path)
        np.save(poisoned_data_path + "bd_train_wav.npy", np.array(bd_train_wavform.cpu()))
        np.save(poisoned_data_path + "bd_test_wav.npy", np.array(bd_test_waveform.cpu()))
        np.save(poisoned_data_path + "bd_train_mfcc.npy", np.array(bd_train_mfcc.cpu()))
        np.save(poisoned_data_path + "bd_test_mfcc.npy", np.array(bd_test_mfcc.cpu()))
        np.save(poisoned_data_path + "bd_train_label.npy", np.array(bd_train_label.cpu()))
        np.save(poisoned_data_path + "bd_test_label.npy", np.array(bd_test_label.cpu()))
        np.save(poisoned_data_path + "poison_index_train.npy", np.array(poison_index_train.cpu()))
        np.save(poisoned_data_path + "poison_index_test.npy", np.array(poison_index_test.cpu()))
        np.save(poisoned_data_path + "ori_train_label.npy", np.array(ori_train_label.cpu()))
        np.save(poisoned_data_path + "ori_test_label.npy", np.array(ori_test_label.cpu()))
    #########################################################################################################
    return bd_train_wavform, bd_test_waveform, bd_train_mfcc, bd_test_mfcc, bd_train_label, bd_test_label, poison_index_train, poison_index_test, ori_train_label, ori_test_label



def prepare_attack_generatorfl_again(args,
                           clean_train_wav,
                           clean_test_wav,
                           clean_train_mfcc,
                           clean_test_mfcc,
                           clean_train_label,
                           clean_test_label):
    pass
