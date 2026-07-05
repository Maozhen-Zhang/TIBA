import os
import random

import librosa
import numpy as np
import torch
from sklearn.model_selection import train_test_split
import torchaudio.transforms as T
from torch import nn, optim
import torch.utils.data as Data

from tools.dataset import MFCC
from tools.training_tools import test
from tools.training_tools import train
from tools.get_models import load_model
from tools.dataset import BDDataset

from pedalboard import LadderFilter, PitchShift, Gain, Phaser
from pedalboard import Pedalboard, Chorus, Reverb, Distortion

from visual.visual_tools import plot_fft, plot_waveform, plot_mfccs


def prepare_attack_ultrasonic(args,
                              clean_train_wav,
                              clean_test_wav,
                              clean_train_mfcc,
                              clean_test_mfcc,
                              clean_train_label,
                              clean_test_label):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    products_path = f'./backdoor_products/{args.result}/{args.attack}'
    os.makedirs(products_path, exist_ok=True)
    poisoned_data_path = os.path.join(products_path, f"{args.dataset}_{args.model}_tl{str(args.target_label)}_pr{str(args.poisoning_rate)}_style{str(args.style)}/")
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
    #########################################################################################################
    ### init
    clean_train_label = torch.tensor(clean_train_label)
    clean_test_label = torch.tensor(clean_test_label)
    #########################################################################################################
    ### prepare train dataset
    ori_train_label = clean_train_label.clone()

    indices = list(range(0, len(clean_train_wav)))
    # poison_indices = random.sample(indices, int(len(clean_train_wav) * args.poisoning_rate))
    poison_indices = indices

    bd_train_waveform = clean_train_wav
    bd_train_label = clean_train_label
    poison_index_train = torch.zeros(len(clean_train_label), dtype=torch.long)

    wav_tmp = clean_train_wav[0]
    # 保证是1D
    if len(wav_tmp.shape) == 2:
        wav_tmp = wav_tmp.squeeze(0)
    # 原始长度
    orig_length = len(wav_tmp)
    new_length = max(int(orig_length / args.speed), orig_length)
    gen = GenerateTrigger(args.trigger_size, args.trigger_pos, cont=args.trigger_cont, debug=False)
    trigger = gen.trigger()
    for index in range(0, len(clean_train_wav)):
        if index in poison_indices:
            wav = bd_train_waveform[index] + trigger
            bd_train_waveform[index] = wav
            bd_train_label[index] = torch.tensor(args.target_label)
            poison_index_train[index] = 1
    bd_train_waveform = torch.tensor(np.array(bd_train_waveform)).to(device)
    bd_train_label = torch.tensor(np.array(bd_train_label)).to(device)
    bd_train_mfcc = MFCC(bd_train_waveform, args).permute(0, 1, 3, 2).to(device)

    print('|--- Train Dataset poisoned.')
    #########################################################################################################
    ### prepare test dataset
    ori_test_label = clean_test_label.clone()

    bd_test_waveform = clean_test_wav
    bd_test_label = torch.tensor(clean_test_label)
    target_label_index_test = torch.where(bd_test_label == args.target_label)[0]
    mask = torch.ones(len(bd_test_label), dtype=torch.bool)
    mask[target_label_index_test] = False
    bd_test_waveform = bd_test_waveform[mask]
    bd_test_label = bd_test_label[mask]
    bd_test_label = bd_test_label.fill_(args.target_label)  # 保留的样本都打上目标标签
    poison_index_test = torch.zeros(len(clean_test_label), dtype=torch.long)
    poison_index_test[mask] = 1  # 给保留下来的样本打 1（即带毒）

    for index in range(0, len(bd_test_waveform)):
        wav = bd_test_waveform[index] + trigger
        bd_test_waveform[index] = wav

    bd_test_waveform = torch.tensor(np.array(bd_test_waveform))
    bd_test_label = torch.tensor(np.array(bd_test_label)).to(device)
    bd_test_mfcc = MFCC(bd_test_waveform, args).permute(0, 1, 3, 2).to(device)

    print('|--- Test Dataset poisoned.')
    #########################################################################################################
    ### save test dataset
    if args.save_prepare_data_backdoor:
        if not os.path.exists(poisoned_data_path):
            os.makedirs(poisoned_data_path)
        np.save(poisoned_data_path + "bd_train_wav.npy", np.array(bd_train_waveform.cpu()))
        np.save(poisoned_data_path + "bd_test_wav.npy", np.array(bd_test_waveform.cpu()))
        np.save(poisoned_data_path + "bd_train_mfcc.npy", np.array(bd_train_mfcc.cpu()))
        np.save(poisoned_data_path + "bd_test_mfcc.npy", np.array(bd_test_mfcc.cpu()))
        np.save(poisoned_data_path + "bd_train_label.npy", np.array(bd_train_label.cpu()))
        np.save(poisoned_data_path + "bd_test_label.npy", np.array(bd_test_label.cpu()))
        np.save(poisoned_data_path + "poison_index_train.npy", np.array(poison_index_train.cpu()))
        np.save(poisoned_data_path + "poison_index_test.npy", np.array(poison_index_test.cpu()))
        np.save(poisoned_data_path + "ori_train_label.npy", np.array(ori_train_label.cpu()))
        np.save(poisoned_data_path + "ori_test_label.npy", np.array(ori_test_label.cpu()))
    #################################################################################################################
    return bd_train_waveform, bd_test_waveform, bd_train_mfcc, bd_test_mfcc, bd_train_label, bd_test_label, poison_index_train, poison_index_test, ori_train_label, ori_test_label


class GenerateTrigger():
    f = './resources/Ultrasonic/trigger.wav'
    divider = 100

    def __init__(self, size, pos, cont=True, debug=False):
        """Initialize trigger instance."""
        if pos not in ["start", "mid", "end"]:
            raise TriggerInfeasible(size, pos)
        elif size <= 0 or size > self.divider:
            raise TriggerInfeasible(size, pos)

        self.data, self.sample_rate = torchaudio.load(self.f)  # (1, 44100)  44100
        self.data = self.data.numpy()
        # The number of points that will be != 0 when the trigger is
        # superimposed with actual data points.
        self.points = math.floor(self.data.shape[1] / self.divider) * size
        self.size = size
        self.pos = pos
        self.cont = cont
        self.debug = debug

    def trigger_cont(self):
        """Calculate the continuous trigger."""
        if self.pos == "start":
            start = 0
            end = self.points - 1
        elif self.pos == "mid":
            if self.points % 2 == 0:
                start = self.data.shape[1] // 2 - self.points // 2
            else:
                start = self.data.shape[1] // 2 - self.points // 2 + 1
            end = self.data.shape[1] // 2 + self.points // 2 - 1
        elif self.pos == "end":
            start = self.data.shape[1] - self.points
            end = self.data.shape[1] - 1

        mask = np.ones_like(self.data, bool)
        # Define what will remain unchanged
        mask[:, np.arange(start, end + 1)] = False
        self.data[mask] = 0

    def trigger_non_cont(self):
        """
        Calculate the non continuous trigger.

        The trigger is broken to 5 parts according to trigger size and the
        length of the signal
        """
        starts = []
        ends = []
        # For now all the sizes are divisible by 5
        length = int(self.points / 5) - 1
        step_total = int(self.data.shape[1] // 5)
        current = 0
        for i in range(5):
            starts.append(current)
            ends.append(current + length)
            current += step_total

        mask = np.ones_like(self.data, bool)
        # Define what will remain unchanged
        for s, e in zip(starts, ends):
            mask[:, np.arange(s, e + 1)] = False

        self.data[mask] = 0

    def trigger(self):
        """
        Generate trigger.

        The dataset that I use is 44100 kHz which is divisible by 100, so we
        can easily translate a percentage of 1 second (size param) to a number
        of data points that should be changed.
        """
        if self.cont:
            self.trigger_cont()
        else:
            self.trigger_non_cont()

        if self.debug:
            # Plot graphs for debugging
            plot_fft(self.data, self.sample_rate)
            plot_waveform(self.data, self.sample_rate)
            plot_mfccs(self.data, self.sample_rate, 40, 1103, 441)

        return self.data


class TriggerInfeasible(Exception):
    """Exception raised when wrong params for the trigger were given"""

    correct_pos = ["start", "mid", "end"]
    correct_size = 60

    def __init__(self, size, pos):
        self.size = size
        self.pos = pos
        self.message = (f"Cannot apply trigger (size: {self.size}, pos: "
                        f"{self.pos}). Size should be in (0, "
                        f"{self.correct_size}] and pos should be in "
                        f"{self.correct_pos}")
        super().__init__(self.message)

    def __str__(self):
        return f"{self.message}"