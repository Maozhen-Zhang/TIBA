import copy

import torch
import torch.utils.data as Data
from torch import optim, nn

from terminal.client import Client
from tools.dataset import MFCC

class ClientTIBASplit(Client):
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

        # start_snr = 10.0  # 噪音很大，很容易学
        # end_snr = 30.0  # 噪音很小，隐蔽
        # local_generator_epochs = 1
        local_epoch = self.cfg.local_epochs_bd

        for epoch in range(local_epoch):

            for batch_idx, sample in enumerate(train_loader):
                # 1. 加载数据
                # waveform = sample['waveform'].to(device)
                mfcc_orig = sample['mfcc'].to(device)
                labels = sample['label'].to(device)
                bd_labels = sample['bd_label'].to(device)
                bd_waveform_step1 = sample['bd_waveform_step1'].to(device)
                mfcc_prime_det = MFCC(bd_waveform_step1, self.cfg).permute(0, 1, 3, 2).to(device)
                bd_size = int(mfcc_orig.shape[0] * poison_rate)

                optimizer_model.zero_grad()
                optimizer_model.zero_grad()
                input_mfcc = torch.cat([mfcc_orig[bd_size:], mfcc_prime_det[:bd_size]], dim=0)
                input_label = torch.cat([labels[bd_size:], bd_labels[:bd_size]], dim=0)
                pred = model(input_mfcc)

                loss_model = criterion(pred, input_label)

                loss_model.backward()
                optimizer_model.step()

                if batch_idx % 20 == 0:
                    print(f"[Global E{e}][Local E{epoch}][{batch_idx}] loss_model:{loss_model}")



