import copy
import os
import random

import torch
from torch import nn

from evaluates.evaluate_sealthy import calculate_stealthiness_metrics
from fltools.get_defense import Defense
from terminal.clientgenerator import stamp_trigger
from tools.dataset import MFCC, visual_audio
from visual.visual_tools import plot_logmel, plot_fft, plot_waveform, plot_mfccs, visual_


class Server:
    def __init__(self, cfg, train_dataset, test_dataset):
        self.cfg = cfg
        self.id = id
        self.test_dataset = test_dataset
        self.test_dataloader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=cfg.batch_size,
                                                           shuffle=True)

        self.defense = Defense()

    def average_weights(self, cfg, candidates_id, w, g_w, AGG='fedavg', memory_dict=None, wv_history=None):
        print(f"|--- Aggragation Method: {AGG}")
        if AGG == 'fedavg_weight':
            w_avg = copy.deepcopy(w[0])
            for key in w_avg.keys():
                # if 'weight' in key or 'bias' in key:
                for i in range(1, len(w)):
                    w_avg[key] += w[i][key]
                w_avg[key] = torch.div(w_avg[key], len(w))
        elif AGG == 'fedavg':
            w_avg = copy.deepcopy(g_w)
            w_grad = copy.deepcopy(g_w)
            for key in w_grad.keys():
                w_grad[key] = torch.zeros_like(g_w[key])
                w_avg[key] = torch.zeros_like(g_w[key])

            for key in w_grad.keys():

                for i in range(0, len(w)):
                    w_grad[key] += w[i][key] - g_w[key]
                w_grad[key] = torch.div(w_grad[key], len(w))
                if 'running_mean' in key or 'running_var' in key or 'num_batches_tracked' in key:
                    w_avg[key] = g_w[key] + w_grad[key]
                else:
                    w_avg[key] = g_w[key] + w_grad[key] * cfg.aggregate_rate

        elif AGG == 'alignins':
            w_avg = self.defense.aggregate_alignins(w, g_w, candidates_id, cfg)
        elif AGG == 'mkrum':
            w_avg = self.defense.aggregate_mkrum(w, g_w, candidates_id, cfg)
        elif AGG == 'mmetric':
            w_avg = self.defense.aggregate_multi_metric(w, g_w, candidates_id, cfg)
        elif AGG == 'foolsgold':
            w_avg = self.defense.aggregate_foolsgold(w, g_w, candidates_id, cfg)
        elif AGG == 'dp':
            w_avg = self.defense.aggreagate_dp(w, g_w, candidates_id, cfg)
        elif AGG == 'rlr':
            w_avg = self.defense.aggregate_rlr(w, g_w, candidates_id, cfg)
        else:
            raise NotImplementedError(f"Aggregation method '{AGG}' is not implemented.")
        return w_avg

    def metric(self, model, e, terminal='server', id=-1, identity='benign', generator=None):
        test_dataloader = self.test_dataloader
        device = self.cfg.device
        criterion = nn.CrossEntropyLoss()
        model.eval()
        if self.cfg.attack in ['generatorfl'] and generator is not None:
            generator.eval()
            generator.to(device)
        # 测试干净测试集
        clean_correct, asr_correct = 0, 0
        clean_total, poison_total = 0, 0
        clean_running_loss = 0.0
        bd_running_loss = 0.0

        asr_correct_step1, asr_correct_step2 = 0, 0

        with torch.no_grad():
            for batch_idx, sample in enumerate(test_dataloader):
                inputs = sample['mfcc'].to(device)
                labels = sample['label'].to(device)

                outputs = model(inputs)
                clean_loss = criterion(outputs, labels)
                _, predicted = torch.max(outputs.data, 1)
                clean_total += labels.size(0)
                clean_correct += (predicted == labels).sum().item()
                clean_running_loss += clean_loss.item()
                bd_inputs = sample['bd_mfcc'].to(device)
                bd_labels = sample['bd_label'].to(device)

                if self.cfg.attack in ['tibasplitfl']:
                    bd_inputs_step1 = sample['bd_mfcc_step1'].to(device)
                    bd_inputs_step2 = sample['bd_mfcc_step2'].to(device)

                    bd_outputs_step1 = model(bd_inputs_step1)
                    bd_outputs_step2 = model(bd_inputs_step2)

                    _, bd_predicted_step1 = torch.max(bd_outputs_step1.data, 1)
                    _, bd_predicted_step2 = torch.max(bd_outputs_step2.data, 1)

                if self.cfg.attack in ['generatorfl'] and generator is not None:

                    waveform_prime = stamp_trigger(sample['bd_waveform_step1'], generator, device)
                    mfcc_prime = MFCC(waveform_prime, self.cfg).permute(0, 1, 3, 2).to(device)
                    bd_outputs = model(mfcc_prime)
                    bd_loss = criterion(bd_outputs, bd_labels)
                    _, bd_predicted = torch.max(bd_outputs.data, 1)

                    mfcc_lowquit = MFCC(sample['bd_waveform_step1'].to(device), self.cfg).permute(0, 1, 3, 2).to(device)
                    bd_outputs_step1 = model(mfcc_lowquit)
                    _, bd_predicted_step1 = torch.max(bd_outputs_step1.data, 1)

                    waveform_ori_noise = stamp_trigger(sample['waveform'].to(device), generator, device)
                    mfcc_ori_noise = MFCC(waveform_ori_noise, self.cfg).permute(0, 1, 3, 2).to(device)
                    bd_outputs_step2 = model(mfcc_ori_noise)
                    _, bd_predicted_step2 = torch.max(bd_outputs_step2.data, 1)

                    if batch_idx == 1 and e % 5 == 0:
                        visaul_path = os.path.join(f'./backdoor_products/{self.cfg.attack}',
                                                   f'{self.cfg.dataset}_{self.cfg.model}_visual')
                        visual_(self.cfg, batch_idx, sample['bd_waveform_step1'].detach(), waveform_prime.detach(),
                                bd_labels, visaul_path, tag='test')


                else:
                    bd_outputs = model(bd_inputs)
                    bd_loss = criterion(bd_outputs, bd_labels)
                    _, bd_predicted = torch.max(bd_outputs.data, 1)

                bd_running_loss += bd_loss.item()

                attack_indexes = (labels != self.cfg.target_label)
                non_attack_indexes = ~attack_indexes

                # 统计这些攻击目标类别中被预测为攻击类别的数量
                asr_correct += ((bd_predicted == bd_labels) & attack_indexes).sum().item()
                if self.cfg.attack in ['tibasplitfl', 'generatorfl']:
                    # asr_correct_step1 += ((bd_predicted_step1 == self.cfg.target_label) & attack_indexes).sum().item()
                    # asr_correct_step2 += ((bd_predicted_step2 == self.cfg.target_label) & attack_indexes).sum().item()
                    asr_correct_step1 += ((bd_predicted_step1 == bd_labels) & attack_indexes).sum().item()
                    asr_correct_step2 += ((bd_predicted_step2 == bd_labels) & attack_indexes).sum().item()
                poison_total += attack_indexes.sum().item()

                ### DEBUG
                # print(f"attack indexes num is {attack_indexes.sum().item()}")
                # print(f"no attack indexes num is {non_attack_indexes.sum().item()}")
                #
                # print(f"asr_correct num is {asr_correct}")
                # print(f"poison_total num is {poison_total}")
                # print(f" ")

        GREEN = "\033[92m"  # 绿色
        RED = "\033[91m"  # 红色
        RESET = "\033[0m"  # 重置颜色
        if terminal == 'server' and self.cfg.attack in ['tibasplitfl', 'generatorfl']:
            INFO = (
                f"---------------------------------------------------------------------------------------------------------------\n"
                f"|--- Global Round {e}: \n"
                f"|-------- {GREEN}Clean test acc: {clean_correct / clean_total:.4f} ({clean_correct}/{clean_total}){RESET}\n"
                f"|-------- {RED}BD    test acc: {asr_correct / poison_total:.4f} ({asr_correct}/{poison_total}){RESET}\n"
                f"|-------- {RED}BD    test step1 asr: {asr_correct_step1 / poison_total:.4f} ({asr_correct_step1}/{poison_total}){RESET}\n"
                f"|-------- {RED}BD    test step2 asr: {asr_correct_step2 / poison_total:.4f} ({asr_correct_step2}/{poison_total}){RESET}\n"
                f"---------------------------------------------------------------------------------------------------------------\n"
            )
        elif terminal == 'server':
            INFO = (
                f"---------------------------------------------------------------------------------------------------------------\n"
                f"|--- Global Round {e}: \n"
                f"|-------- {GREEN}Clean test acc: {clean_correct / clean_total:.4f} ({clean_correct}/{clean_total}){RESET}\n"
                f"|-------- {RED}BD    test asr: {asr_correct / poison_total:.4f} ({asr_correct}/{poison_total}){RESET}\n"
                f"---------------------------------------------------------------------------------------------------------------\n"
            )
        else:
            if identity == 'benign':
                INFO = (
                    f"|--- Round {e} client id {id} (benign): \n"
                    f"|-------- {GREEN}Clean test asr: {clean_correct / clean_total:.4f} ({clean_correct}/{clean_total}){RESET}\n"
                    f"|-------- {RED}BD    test asr: {asr_correct / poison_total:.4f} ({asr_correct}/{poison_total}){RESET}\n"

                )
            else:
                INFO = (
                    f"|--- Round {e} client id {id} (malicious): \n"
                    f"|-------- {GREEN}Clean test acc: {clean_correct / clean_total:.4f} ({clean_correct}/{clean_total}){RESET}\n"
                    f"|-------- {RED}BD    test acc: {asr_correct / poison_total:.4f} ({asr_correct}/{poison_total}){RESET}\n"

                )
        print(INFO)
        return clean_running_loss, bd_running_loss, clean_correct / clean_total, asr_correct / poison_total if poison_total > 0 else 0, INFO

    def collusion_agg(self, cfg, w, g_w):
        w_avg = copy.deepcopy(g_w)
        w_grad = copy.deepcopy(g_w)
        for key in w_grad.keys():
            w_grad[key] = torch.zeros_like(g_w[key])
            w_avg[key] = torch.zeros_like(g_w[key])

        for key in w_grad.keys():
            for i in range(0, len(w)):
                w_grad[key] += w[i][key] - g_w[key]
            w_grad[key] = torch.div(w_grad[key], len(w))
            # w_avg[key] = g_w[key] + w_grad[key] * cfg.aggregate_rate
            w_avg[key] = g_w[key] + w_grad[key] * cfg.aggregate_rate

        return w_avg

    def detect(self, model, e, generator=None):
        device = self.cfg.device
        model.eval()
        # 测试干净测试集
        metrics = calculate_stealthiness_metrics(self.test_dataset, batch_size=32)
        return metrics
