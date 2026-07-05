import copy

import torch
import torch.utils.data as Data
from torch import optim, nn

from terminal.client import Client
from tools.dataset import MFCC

class ClientTIBA(Client):
    def __init__(self, cfg, id, train_dataset, test_dataset):
        super().__init__(cfg, id, train_dataset, test_dataset)

    def local_train_bd(self, model, e):
        poison_rate = self.cfg.poisoning_rate_client

        device = self.cfg.device
        train_loader = self.train_dataloader
        criterion = nn.CrossEntropyLoss()

        # 优化器
        optimizer_model = optim.SGD(model.parameters(), lr=self.cfg.learning_rate)

        model.to(device)

        # 你的 Generator 不需要改结构，用之前的 TCN 版本即可
        # self.generator.train()
        model.train()

        # 设定目标信噪比
        target_snr_db = 10

        local_epoch = self.cfg.local_epochs_bd

        for epoch in range(local_epoch):

            for batch_idx, sample in enumerate(train_loader):
                # 1. 加载数据
                # waveform = sample['bd_waveform'].to(device)
                mfcc_orig = sample['mfcc'].to(device)
                labels = sample['label'].to(device)
                bd_labels = sample['bd_label'].to(device)
                # mfcc_prime_det = MFCC(waveform, self.cfg).permute(0, 1, 3, 2).to(device)
                bd_inputs = sample['bd_mfcc'].to(device)
                bd_size = int(mfcc_orig.shape[0] * poison_rate)

                optimizer_model.zero_grad()
                optimizer_model.zero_grad()
                # print(mfcc_orig.shape, bd_inputs.shape, labels.shape, bd_labels.shape, bd_size)
                input_mfcc = torch.cat([mfcc_orig[bd_size:], bd_inputs[:bd_size]], dim=0)
                input_label = torch.cat([labels[bd_size:], bd_labels[:bd_size]], dim=0)
                pred = model(input_mfcc)
                # print(pred, input_label)

                # 你的攻击逻辑：
                # print(labels, bd_labels)
                loss_model = criterion(pred, input_label)

                loss_model.backward()
                if self.cfg.model == 'RNN':
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

                optimizer_model.step()

                if batch_idx % 20 == 0:
                    print(f"[Global E{e}][Local E{epoch}][{batch_idx}] loss_model:{loss_model}")



