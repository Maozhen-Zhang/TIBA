import copy
import os
import random

import numpy as np
import torch

from tqdm import tqdm

from tools.dataset import MFCC


from pedalboard import LadderFilter, PitchShift, Gain, Phaser
from pedalboard import Pedalboard, Chorus, Reverb, Distortion


def prepare_attack_jingleback(args,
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
    # bd_train_wav = []
    # bd_test_wav = []
    # bd_train_mfcc = []
    # bd_train_label = []
    # bd_test_label = []
    # bd_test_mfcc = []
    # poison_index_train = []
    # poison_index_test = []
    boards = get_boards()
    board = boards[args.style]
    #########################################################################################################
    ### prepare train dataset
    clean_train_label = torch.tensor(clean_train_label)

    indices = list(range(0, len(clean_train_wav)))
    # poison_indices = random.sample(indices, int(len(clean_train_wav) * args.poisoning_rate))
    poison_indices = indices

    ori_train_label = clean_train_label.clone().detach()

    bd_train_waveform = clean_train_wav
    bd_train_label = clean_train_label.clone().detach()
    poison_index_train = torch.zeros(len(clean_train_label), dtype=torch.long)

    for index in tqdm(range(0, len(clean_train_wav))):
        if index in poison_indices:
            bd_train_waveform[index] = poison_style(bd_train_waveform[index], board=board)
            bd_train_label[index] = torch.tensor(args.target_label)
            poison_index_train[index] = 1
    bd_train_waveform = torch.tensor(np.array(bd_train_waveform)).to(device)
    bd_train_label = torch.tensor(np.array(bd_train_label)).to(device)
    bd_train_mfcc = MFCC(bd_train_waveform, args).permute(0, 1, 3, 2).to(device)

    print('|--- Train Dataset poisoned.')
    #########################################################################################################
    ### prepare test dataset
    clean_test_label = torch.tensor(clean_test_label)
    #########################################################################################################
    ori_test_label = clean_test_label.clone().detach()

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

    for index in tqdm(range(0, len(bd_test_waveform))):
        bd_test_waveform[index] = poison_style(bd_test_waveform[index], board=board)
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


def poison_style(wav, board, sr=16000):
    effected = board(wav, sr)
    return effected


def get_boards():
    """Return all the styles we are going to use."""
    boards = []

    ## Semitone (style 0)
    pedal = PitchShift(semitones=10)
    board = Pedalboard([pedal])
    boards.append(board)

    ## Distortion (style 1)
    pedal = Distortion(drive_db=30)
    board = Pedalboard([pedal])
    boards.append(board)

    ## chorus (style 2)
    pedal = Chorus(rate_hz=1, depth=5, centre_delay_ms=10.0, feedback=0.0,
                   mix=0.5)
    board = Pedalboard([pedal])
    boards.append(board)

    ## multi 1 (style 3)
    pedal1 = PitchShift(semitones=10)
    pedal2 = Distortion(drive_db=20)
    pedal3 = Chorus(rate_hz=1, depth=5, centre_delay_ms=8.0, feedback=0.0,
                    mix=0.5)
    board = Pedalboard([pedal1, pedal2, pedal3])
    boards.append(board)

    ## multi 2 (style 4)
    board = Pedalboard([Chorus(centre_delay_ms=15), Distortion(20),
                        Reverb(room_size=0.6)])
    boards.append(board)

    ## multi 3 (style 5)
    board = Pedalboard([
        Gain(gain_db=12),
        LadderFilter(mode=LadderFilter.Mode.HPF12, cutoff_hz=1000),
        Phaser(),
    ])
    boards.append(board)
    return boards
