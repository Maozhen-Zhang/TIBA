import torch
import torch.utils.data as Data
from torch import optim, nn


class Client:
    def __init__(self, cfg, id, train_dataset, test_dataset):
        self.cfg = cfg
        self.id = id
        self.train_dataset = train_dataset
        self.test_dataset = train_dataset
        if len(train_dataset) != 0:
            self.train_dataloader = Data.DataLoader(dataset=train_dataset, batch_size=cfg.batch_size, shuffle=True)
            self.test_dataloader = Data.DataLoader(dataset=test_dataset, batch_size=cfg.batch_size, shuffle=True)
        else:
            self.train_dataloader = []
            print(f"Client {id} has no training data.")





    def local_train(self, model,e ):
        device = self.cfg.device
        train_loader = self.train_dataloader
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=self.cfg.learning_rate)

        model.train()
        for epoch in range(self.cfg.local_epochs):
            running_loss = 0.0
            correct, asr_correct = 0, 0
            total, poison_total = 0, 0
            for batch_idx, sample in enumerate(train_loader):
                inputs = sample['mfcc'].to(device)
                # if rnn:
                #     inputs = inputs.squeeze(1)
                #     inputs = inputs.float()
                labels = sample['label'].to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

                # train_loss = running_loss / len(train_loader)
                # train_mix_acc = 100.0 * correct / total
                # train_asr = 100 * asr_correct / poison_total if poison_total > 0 else 0

            if self.cfg.debug and epoch == self.cfg.local_epochs_bd:
                train_loss = running_loss / len(train_loader)
                train_acc = 100.0 * correct / total

    def local_train_bd(self, model, e):
        device = self.cfg.device
        train_loader = self.train_dataloader
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=self.cfg.learning_rate_bd)
        poison_rate = self.cfg.poisoning_rate_client

        model.train()
        for epoch in range(1, self.cfg.local_epochs_bd + 1):
            running_loss = 0.0
            correct, correct_asr = 0, 0
            total, poison_total = 0, 0

            for batch_idx, sample in enumerate(train_loader):
                inputs = sample['mfcc'].to(device)
                labels = sample['label'].to(device)
                ori_labels = sample['label'].to(device)
                bd_inputs = sample['bd_mfcc'].to(device)
                bd_labels = sample['bd_label'].to(device)

                bd_size = int(inputs.shape[0] * poison_rate)

                # inputs = torch.cat((inputs[bd_size:inputs.shape[0]], bd_inputs[:bd_size]), 0)
                # labels = torch.cat((labels[bd_size:labels.shape[0]], bd_labels[:bd_size]), 0)

                inputs = torch.cat((inputs[bd_size:inputs.shape[0]], bd_inputs[:bd_size]), 0)
                labels = torch.cat(
                    (labels[bd_size:labels.shape[0]], bd_labels[:bd_size]), 0)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)



                # inputs_adv = torch.cat((bd_inputs_step1[:bd_size], bd_inputs_step2[:bd_size]), 0)
                # labels_adv = torch.cat((labels[:bd_size], labels[:bd_size]), 0)
                # outputs_adv = model(inputs_adv)
                # loss_adv = criterion(outputs_adv, labels_adv)

                # TODO:设置混淆标签 ？
                if 'tibafl' in self.cfg.attack:
                    bd_inputs_step1 = sample['bd_mfcc_step1'].to(device)
                    bd_inputs_step2 = sample['bd_mfcc_step2'].to(device)
                    inputs_adv_step1 = bd_inputs_step1[:bd_size]
                    # labels_adv_step1 = ori_labels[:bd_size]

                    labels_adv_step1 = torch.randint(
                        0, 10, (bd_size,),
                        dtype=ori_labels.dtype,
                        device=device
                    )
                    # same = labels_adv_step1 == ori_labels[:bd_size]
                    # labels_adv_step1[same] = (labels_adv_step1[same] + 1) % 10

                    outputs_adv_step1 = model(inputs_adv_step1)
                    loss_adv_step1 = criterion(outputs_adv_step1, labels_adv_step1)
                    inputs_adv_step2 = bd_inputs_step2[:bd_size]
                    # labels_adv_step2 = ori_labels[:bd_size]
                    labels_adv_step2 = torch.randint(
                        0, 10, (bd_size,),
                        dtype=ori_labels.dtype,
                        device=device
                    )
                    # same = labels_adv_step2 == ori_labels[:bd_size]
                    # labels_adv_step2[same] = (labels_adv_step2[same] + 1) % 10

                    outputs_adv_step2 = model(inputs_adv_step2)

                    loss_adv_step2 = criterion(outputs_adv_step2, labels_adv_step2)
                    loss = loss + loss_adv_step1 + loss_adv_step2 * 10

                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                correct_asr += (predicted[:bd_size] == self.cfg.target_label).sum().item()

            if self.cfg.debug and epoch == self.cfg.local_epochs_bd:
                train_loss = running_loss / len(train_loader)
                train_acc = 100.0 * correct / total
                train_asr = 100.0 * correct_asr / bd_size
