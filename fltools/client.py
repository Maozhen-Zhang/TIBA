import copy

import torch
import torch.utils.data as Data
from torch import optim, nn

from terminal.client import Client
from tools.dataset import MFCC

class Client:
    def __init__(self, cfg, id, train_dataset, test_dataset):
        self.cfg = cfg
        self.id = id
        self.train_dataset = train_dataset
        self.test_dataset = train_dataset
        self.train_dataloader = Data.DataLoader(dataset=train_dataset, batch_size=cfg.batch_size, shuffle=True)
        self.test_dataloader = Data.DataLoader(dataset=test_dataset, batch_size=cfg.batch_size, shuffle=True)

    def local_train_bd(self, model, e):
        poison_rate = self.cfg.poisoning_rate_client

        device = self.cfg.device
        train_loader = self.train_dataloader
        criterion = nn.CrossEntropyLoss()
        optimizer_model = torch.optim.SGD(
            model.parameters(),
            lr=self.cfg.learning_rate,  # 相比 Adam (0.0001)，这里需要大得多# 0.001
            momentum=0.9,  # 关键参数：模拟惯性，冲过鞍点
            weight_decay=1e-4  # 可选：轻微的正则化，防止过拟合
        )

        for epoch in range(self.cfg.local_epochs):
            for batch_idx, sample in enumerate(train_loader):
                # 1. 加载数据
                waveform = sample['waveform'].to(device)
                mfcc_orig = sample['mfcc'].to(device)
                labels = sample['label'].to(device)
                bd_labels = sample['bd_label'].to(device)
                bd_waveform_step1 = sample['bd_waveform_step1'].to(device)

                mfcc_prime_det = MFCC(bd_waveform_step1, self.cfg).permute(0, 1, 3, 2).to(device)
                bd_size = int(mfcc_orig.shape[0] * poison_rate)

                optimizer_model.zero_grad()
                input_mfcc = torch.cat([mfcc_orig[bd_size:], mfcc_prime_det[:bd_size]], dim=0)
                input_label = torch.cat([labels[bd_size:], bd_labels[:bd_size]], dim=0)
                pred = model(input_mfcc)

                # 你的攻击逻辑：
                # print(labels, bd_labels)
                loss_model = criterion(pred, input_label)

                loss_model.backward()
                optimizer_model.step()

                if batch_idx % 20 == 0:
                    print(f"[Global E{e}][Local E{epoch}][{batch_idx}] loss_model:{loss_model}")



