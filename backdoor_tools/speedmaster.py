import copy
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


def prepare_attack_speedmaster(args,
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

    for index in range(0, len(clean_train_wav)):
        if index in poison_indices:

            wav = poison_speed(bd_train_waveform[index], speed=args.speed)
            wav = wav_padding(new_length, wav)  # 保证长度一致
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

    bd_test_waveform = copy.deepcopy(clean_test_wav)
    bd_test_label = torch.tensor(clean_test_label)
    target_label_index_test = torch.where(bd_test_label == args.target_label)[0]
    mask = torch.ones(len(bd_test_label), dtype=torch.bool)
    mask[target_label_index_test] = False
    # bd_test_waveform = bd_test_waveform[mask]
    # bd_test_label = bd_test_label[mask]
    bd_test_label = bd_test_label.fill_(args.target_label)  # 保留的样本都打上目标标签
    poison_index_test = torch.zeros(len(clean_test_label), dtype=torch.long)
    poison_index_test[mask] = 1  # 给保留下来的样本打 1（即带毒）

    for index in range(0, len(bd_test_waveform)):
        wav = poison_speed(bd_test_waveform[index], speed=args.speed)
        wav = wav_padding(new_length, wav)  # 保证长度一致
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



def poison_speed(wav, speed):
    """
    Time-stretch waveform to simulate speed-based trigger.
    Args:
        wav: numpy waveform, shape (1, samples) or (samples,)
        sr: sample rate
        speed: speed factor (>1.0 faster, <1.0 slower)
    Returns:
        numpy waveform, shape (1, samples)
    """
    if len(wav.shape) == 2:
        wav = wav.squeeze(0)

    # librosa expects float32 [-1,1]
    stretched = librosa.effects.time_stretch(wav.astype(np.float32), rate=speed)

    return stretched[np.newaxis, :]




def wav_padding(target_len, wav):
    """
    Pad 1D or 2D waveform to target length.

    Args:
        target_len: int, desired length along time axis
        wav: numpy array of shape (samples,) or (1, samples)
    Returns:
        numpy array padded to shape (1, target_len)
    """
    if len(wav.shape) == 2:
        wav = wav.squeeze(0)

    curr_len = len(wav)

    if curr_len < target_len:
        # 右侧补0
        padded = np.pad(wav, (0, target_len - curr_len), mode="constant")
    else:
        # 保持原始长度
        padded = wav

    return padded[np.newaxis, :]