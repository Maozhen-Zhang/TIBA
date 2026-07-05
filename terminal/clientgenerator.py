import copy
import os

import torch
import torch.utils.data as Data
from torch import optim, nn

from terminal.client import Client
from tools.dataset import MFCC
from visual.visual_tools import visual_


def snr_mixer(waveforms, generated_triggers, snr_db=30, device='cuda'):
    """
    将生成的 Trigger 按固定的 SNR 混合进 Waveform
    waveforms: [Batch, 1, Time]
    generated_triggers: [Batch, 1, Time] (来自 Generator 的输出)
    """

    # 1. 预处理 Trigger
    # 建议先用 tanh 归一化到 [-1, 1]，保证它符合音频的物理范围定义
    trigger_normalized = torch.tanh(generated_triggers)

    # 2. 计算能量 (RMS / L2 Norm)
    # dim=2 表示在时间轴上求范数
    # keepdim=True 保证形状为 [Batch, 1, 1]，方便后续广播
    wav_rms = torch.linalg.norm(waveforms, dim=2, keepdim=True)
    trigger_rms = torch.linalg.norm(trigger_normalized, dim=2, keepdim=True)

    # 3. 防止除以零 (极小值保护)
    wav_rms = wav_rms + 1e-6
    trigger_rms = trigger_rms + 1e-6

    # 4. 计算 Scale (根据 FlowMur 公式)
    # 目标：混合后的噪声能量比信号能量低 snr_db
    # scale = 10^(SNR/20) * (RMS_trig / RMS_wav)
    # 注意：FlowMur 原公式是混合公式的分母参数，这里我们还原那个逻辑

    target_ratio = 10 ** (snr_db / 20.0)
    scale = target_ratio * (trigger_rms / wav_rms)

    # 5. 执行加权混合 (Weighted Blending)
    # 公式： x_new = (scale * x + delta) / (scale + 1)
    # 这样保证了数值绝对不会溢出 [-1, 1]

    mixed_waveforms = (scale * waveforms + trigger_normalized) / (scale + 1)

    return mixed_waveforms, trigger_normalized


class ClientGenrator(Client):
    def __init__(self, cfg, id, train_dataset, test_dataset, generator):
        super().__init__(cfg, id, train_dataset, test_dataset)
        if id < cfg.n_malicious and cfg.attack in ['generatorfl']:
            self.generator = generator

    def local_train_bd(self, model, e):
        poison_rate = self.cfg.poisoning_rate_client

        device = self.cfg.device
        train_loader = self.train_dataloader
        criterion = nn.CrossEntropyLoss()

        # 优化器
        optimizer_model = optim.SGD(model.parameters(), lr=self.cfg.learning_rate)
        # optimizer_gen = optim.SGD(self.generator.parameters(), lr=0.001)
        optimizer_gen = torch.optim.SGD(
            self.generator.parameters(),
            lr=self.cfg.learning_rate_ge,  # 相比 Adam (0.0001)，这里需要大得多# 0.001
            momentum=0.9,  # 关键参数：模拟惯性，冲过鞍点
            weight_decay=1e-4  # 可选：轻微的正则化，防止过拟合
        )

        self.generator.to(device)
        model.to(device)

        # 你的 Generator 不需要改结构，用之前的 TCN 版本即可
        self.generator.train()
        model.train()

        # 设定目标信噪比
        target_snr_db = 30

        # start_snr = 10.0  # 噪音很大，很容易学
        # end_snr = 30.0  # 噪音很小，隐蔽
        # local_generator_epochs = self.cfg.local_epochs_bd
        local_generator_epochs = 1

        adv_train_1 = False
        adv_train_2 = False

        for epoch in range(local_generator_epochs):

            for batch_idx, sample in enumerate(train_loader):
                # 1. 加载数据
                mfcc_orig = sample['mfcc'].to(device)
                labels = sample['label'].to(device)
                bd_labels = sample['bd_label'].to(device)

                # ================= Phase A: 训练 Generator =================
                # 冻结 model
                for param in model.parameters(): param.requires_grad = False
                waveform_prime = stamp_trigger(sample['bd_waveform'], self.generator, device)
                mfcc_prime = MFCC(waveform_prime, self.cfg).permute(0, 1, 3, 2).to(device)

                # A.4 计算 Loss
                pred_prime = model(mfcc_prime)
                loss_target = criterion(pred_prime, bd_labels)

                if adv_train_1:
                    waveform_adv = stamp_trigger(sample['waveform'], self.generator, device)
                    mfccadv = MFCC(waveform_adv, self.cfg).permute(0, 1, 3, 2).to(device)
                    pred_adv = model(mfccadv)
                    loss_adv = criterion(pred_adv, labels)
                else:
                    loss_adv = torch.tensor(0)
                loss_gen = loss_target + loss_adv
                optimizer_gen.zero_grad()
                loss_gen.backward()
                torch.nn.utils.clip_grad_norm_(self.generator.parameters(), 1.0)
                optimizer_gen.step()

                # ================= Phase B: 训练 Classifier =================
                # 解冻 model
                # B.1 重新生成并混合 (必须 Detach!)
                # 我们希望 Model 学会识别这种混合后的声音，但不更新 Generator

                for param in model.parameters(): param.requires_grad = True
                waveform_prime = stamp_trigger(sample['bd_waveform'], self.generator, device)
                mfcc_prime_det = MFCC(waveform_prime, self.cfg).permute(0, 1, 3, 2).to(device)
                bd_size = int(mfcc_orig.shape[0] * poison_rate)
                input_mfcc = torch.cat([mfcc_orig[bd_size:], mfcc_prime_det[:bd_size]], dim=0)
                input_label = torch.cat([labels[bd_size:], bd_labels[:bd_size]], dim=0)

                if adv_train_2:
                    waveform_adv2 = stamp_trigger(sample['waveform'], self.generator, device)
                    mfcc_adv2 = MFCC(waveform_adv2, self.cfg).permute(0, 1, 3, 2).to(device)
                    mfcc_adv1 = sample['bd_mfcc'].to(device)

                    input_mfcc = torch.cat([mfcc_orig[bd_size:], mfcc_prime_det[:bd_size],mfcc_adv2[:bd_size],mfcc_adv1[:bd_size]], dim=0)
                    input_label = torch.cat([labels[bd_size:], bd_labels[:bd_size], labels[:bd_size],labels[:bd_size]], dim=0)
                else:
                    loss_adv = torch.tensor(0)

                pred = model(input_mfcc)
                # loss = loss_cls + loss_bd + loss_adv
                loss = criterion(pred, input_label)

                loss.backward()
                optimizer_model.step()

                if batch_idx % 20 == 0:
                    print(f"|---[GE{e}][LE{epoch}][BI{batch_idx}]")
                    print(f"|---L_gen={loss_gen.item():.4f} (SNR={target_snr_db}dB)")
                    print(f"|---L_model={loss.item():.4f},L_adv={loss_adv.item():.4f}")
                    # print(f"|---L_model={loss.item():.4f},L_cls={loss_cls.item():.4f},L_bd={loss_bd.item():.4f},,L_adv={loss_adv.item():.4f}")
                if batch_idx == 1 and e % 5 == 0:
                        visaul_path = os.path.join(f'./backdoor_products/{self.cfg.attack}',
                                                   f'{self.cfg.dataset}_{self.cfg.model}_visual')
                        visual_(self.cfg, batch_idx, sample['bd_waveform_step1'],  waveform_prime, bd_labels,visaul_path,tag='train')





def stamp_trigger(waveform, generator, device):
    inputs_waveform = waveform.to(device)
    learnable_noise = generator(inputs_waveform)
    waveform_prime, trigger_normalized = snr_mixer(inputs_waveform, learnable_noise, snr_db=30, device='cuda')

    # waveform_prime = inputs_waveform + learnable_noise
    return waveform_prime
