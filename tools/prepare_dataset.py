import os.path
import random
from collections import defaultdict

import numpy as np
import torch
import torch.utils.data as Data
import torchaudio
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from backdoor_tools.daba import prepare_attack_daba
from backdoor_tools.flowmur import prepare_attack_flowmur
from backdoor_tools.jingleback import prepare_attack_jingleback
from backdoor_tools.speedmaster import prepare_attack_speedmaster
from backdoor_tools.tibafl import prepare_attack_tibafl
from backdoor_tools.tibasplitfl import prepare_attack_tibatplitfl
from tools.dataset import BDDataset, CLBDDDataset
from tools.dataset import MFCC

from tools.dataset import visual_audio

from visual.visual_tools import plot_waveform, plot_fft, plot_logmel, plot_mfccs


def sample_dirichlet_train_data(conf, train_dataset, client_number, alpha):
    cifar_classes = {}
    for indx, x in enumerate(train_dataset):
        target = x['label'].item()
        if target in cifar_classes:
            cifar_classes[target].append(indx)
        else:
            cifar_classes[target] = [indx]

    list_per_client = defaultdict(list)
    no_classes = len(cifar_classes.keys())

    for n in range(no_classes):
        random.shuffle(cifar_classes[n])
        class_size = len(cifar_classes[n])
        sampled_probabilities = class_size * np.random.dirichlet(np.array(client_number * [alpha]))
        for user in range(client_number):
            number_of_imgs = int(round(sampled_probabilities[user]))
            sampled_list = cifar_classes[n][:min(len(cifar_classes[n]), number_of_imgs)]
            list_per_client[user].extend(sampled_list)
            cifar_classes[n] = cifar_classes[n][min(len(cifar_classes[n]), number_of_imgs):]
    return list_per_client


def get_data_indicates(conf, train_dataset):
    n_users = conf.n_clients
    dirichlet_alpha = conf.dirichlet_alpha
    iid = conf.iid
    dataset_slices = []
    if iid:
        all_range = list(range(len(train_dataset)))
        data_len = int(len(train_dataset) / n_users)
        # SubsetRandomSampler(indices)：会根据indices列表从数据集中按照下标取元素
        # 无放回地按照给定的索引列表采样样本元素。
        random_index = [i for i in range(len(train_dataset))]

        random.shuffle(random_index)
        for id in range(n_users):
            client_dataset_slice = []
            train_indices_per_client = all_range[id * data_len:(id + 1) * data_len]
            for i in train_indices_per_client:
                # client_dataset_slice.append(train_dataset[i])
                client_dataset_slice.append(train_dataset[random_index[i]])

            dataset_slices.append(client_dataset_slice)
    else:
        train_indices_all_client = sample_dirichlet_train_data(conf, train_dataset, n_users, dirichlet_alpha)
        for id in range(n_users):
            client_dataset_slice = []
            train_indices_per_client = train_indices_all_client[id]
            for i in train_indices_per_client:
                client_dataset_slice.append(train_dataset[i])
            dataset_slices.append(client_dataset_slice)
    return dataset_slices


def load_clean_data(args=None):
    #########################################################################################################################
    print("|-------------------------------------------------------")
    print('|--- Start loading data...')

    if args.dataset == 'scd_10':
        data_path = '/home/zmz/audioBackdoor/data/SpeechCommands/scd_10'
        labels = ['yes', 'no', 'up', 'down', 'left', 'right', 'on', 'off', 'stop', 'go']
    elif args.dataset == 'scd_30':
        data_path = './data/SpeechCommands/scd_30'
        labels = ['bed', 'bird', 'cat', 'dog', 'down', 'eight', 'five', 'four', 'go', 'happy', 'house', 'left',
                  'marvin', 'nine', 'no', 'off', 'on', 'one', 'right', 'seven', 'sheila', 'six', 'stop', 'three',
                  'tree', 'two', 'up', 'wow', 'yes', 'zero']
    elif args.dataset == 'fkd':
        data_path = '/home/zmz/audioBackdoor/data/FootballKeywords/fkd'
        labels = [
            "Corner", "Fouls", "Free_Kick", "Goal", "Goalposts", "Hand", "Laying_Off", "Mulct", "Notice", "Offside",
            "Out", "Penalty", "Red_Card", "Strike", "Substitute", "Tackle", "Throw_In", "Yellow_Card"
        ]
    elif args.dataset == 'librispeech_30':
        data_path = '/home/zmz/audioBackdoor/data/LibriSpeech/LibriSpeech_30'
        labels = ['5808', '1743', '1098', '6848', '2893', '26', '248', '1963', '6836', '1723', '6181', '89', '83',
                  '4830', '1578', '5393', '40', '118', '1116', '1594', '2416', '2514', '445', '5514', '8975', '5022',
                  '2289', '6529', '60', '6415']
    else:
        raise ValueError(f"Dataset {args.dataset} not supported.")
    #########################################################################################################################
    ### loading clean data ###
    path = os.path.join(f'/home/zmz/audioBackdoor/data/prepare_data_{args.n_mfcc}_{args.n_fft}_{args.hop_length}/',
                        f'{args.dataset}_clean/')
    # path = os.path.join(f'./data/prepare_data/', f'{args.model}_{args.dataset}_clean/')
    if args.loading_prepare_data and os.path.exists(path + 'clean_train_wav.npy'):
        clean_train_wav = np.load(path + 'clean_train_wav.npy')
        clean_test_wav = np.load(path + 'clean_test_wav.npy')
        clean_train_mfcc = np.load(path + 'clean_train_mfcc.npy')
        clean_test_mfcc = np.load(path + 'clean_test_mfcc.npy')
        clean_train_label = np.load(path + 'clean_train_label.npy')
        clean_test_label = np.load(path + 'clean_test_label.npy')
        print('|--- Clean data loaded. ------')
        #####################################################################################################################
        clean_train_mfcc = torch.tensor(clean_train_mfcc) if isinstance(clean_train_mfcc,
                                                                        np.ndarray) else clean_train_mfcc
        clean_train_label = torch.tensor(clean_train_label) if isinstance(clean_train_label,
                                                                          np.ndarray) else clean_train_label
        clean_test_mfcc = torch.tensor(clean_test_mfcc) if isinstance(clean_test_mfcc, np.ndarray) else clean_test_mfcc
        clean_test_label = torch.tensor(clean_test_label) if isinstance(clean_test_label,
                                                                        np.ndarray) else clean_test_label
        #####################################################################################################################
        return clean_train_wav, clean_test_wav, clean_train_mfcc, clean_test_mfcc, clean_train_label, clean_test_label

    sr = args.sample_rate
    n_mfcc, n_fft, hop_length = args.n_mfcc, args.n_fft, args.hop_length
    total_waveform, total_label, total_mfcc = [], [], []
    for label in tqdm(labels):
        tqdm.write(f"Processing label: {label}")
        label_path = os.path.join(data_path, label)  # the directory of a class
        wav_names = os.listdir(label_path)  # all the wav file in this class
        for wav in tqdm(wav_names):
            if wav.endswith(".wav") or wav.endswith(".flac"):
                wav_path = os.path.join(label_path, wav)
                waveform, sample_rate = torchaudio.load(wav_path)
                waveform = torchaudio.functional.resample(waveform, orig_freq=sample_rate,
                                                          new_freq=sr)  # only ultrasonic will have a change here 44100
                if waveform.shape[1] >= sr:
                    if waveform.dim() == 1:
                        waveform = waveform[:sr]
                    elif waveform.dim() == 2:
                        waveform = waveform[:, :sr]
                    total_waveform.append(waveform.numpy())  # 数据类型是array
                    total_label.append(torch.tensor(labels.index(label)))
                    # total_mfcc.append(
                    #     MFCC(waveform.squeeze(0), sr, n_mfcc, n_fft, hop_length).numpy().T[np.newaxis, :])
                    total_mfcc.append(
                        MFCC(waveform.squeeze(0), args).numpy().T[np.newaxis, :])
    assert len(total_waveform) > 0 and len(total_label) > 0 and len(total_mfcc) > 0
    #########################################################################################################################
    ### split data into train and test ###
    train_wav, test_wav, train_mfcc, test_mfcc, train_label, test_label = train_test_split(total_waveform,
                                                                                           total_mfcc,
                                                                                           total_label,
                                                                                           test_size=0.2,
                                                                                           random_state=35)
    clean_train_wav = np.array(train_wav)  # (数量, 1, 长度) 1代表是单通道音频数据
    clean_test_wav = np.array(test_wav)
    clean_train_mfcc = np.array(train_mfcc)  # (数量, 1, width, length)
    clean_test_mfcc = np.array(test_mfcc)
    clean_train_label = np.array(train_label)
    clean_test_label = np.array(test_label)
    #########################################################################################################################
    ### save data ###
    if args.save_prepare_data:
        if not os.path.exists(path):
            os.makedirs(path)
        np.save(path + "clean_train_wav", train_wav)
        np.save(path + "clean_test_wav", test_wav)
        np.save(path + "clean_train_mfcc", train_mfcc)
        np.save(path + "clean_test_mfcc", test_mfcc)
        np.save(path + "clean_train_label", train_label)
        np.save(path + "clean_test_label", test_label)
    #########################################################################################################################
    clean_train_mfcc = torch.tensor(clean_train_mfcc) if isinstance(clean_train_mfcc, np.ndarray) else clean_train_mfcc
    clean_train_label = torch.tensor(clean_train_label) if isinstance(clean_train_label,
                                                                      np.ndarray) else clean_train_label
    clean_test_mfcc = torch.tensor(clean_test_mfcc) if isinstance(clean_test_mfcc, np.ndarray) else clean_test_mfcc
    clean_test_label = torch.tensor(clean_test_label) if isinstance(clean_test_label, np.ndarray) else clean_test_label
    #####################################################################################################################
    return clean_train_wav, clean_test_wav, clean_train_mfcc, clean_test_mfcc, clean_train_label, clean_test_label


def poison_data(args, clean_train_wav, clean_test_wav, clean_train_mfcc, clean_test_mfcc, clean_train_label,
                clean_test_label):
    if args.attack == 'NoAttack':
        print("|--- No Attack, return clean data.")
        return clean_train_wav, clean_test_wav, clean_train_mfcc, clean_test_mfcc, clean_train_label, clean_test_label, [], [], clean_train_label, clean_test_label
    elif args.attack == 'ultrasonic':
        bd_train_wav, bd_test_wav, bd_train_mfcc, bd_test_mfcc, bd_train_label, bd_test_label, poison_index_train, poison_index_test, ori_train_label, ori_test_label = prepare_attack_ultrasonic(
            args, clean_train_wav, clean_test_wav, clean_train_mfcc, clean_test_mfcc, clean_train_label,
            clean_test_label)
    elif args.attack == 'jingleback':
        bd_train_wav, bd_test_wav, bd_train_mfcc, bd_test_mfcc, bd_train_label, bd_test_label, poison_index_train, poison_index_test, ori_train_label, ori_test_label = prepare_attack_jingleback(
            args, clean_train_wav, clean_test_wav, clean_train_mfcc, clean_test_mfcc, clean_train_label,
            clean_test_label)
    elif args.attack == 'daba':  # TODO:需要修改
        bd_train_wav, bd_test_wav, bd_train_mfcc, bd_test_mfcc, bd_train_label, bd_test_label, poison_index_train, poison_index_test, ori_train_label, ori_test_label = prepare_attack_daba(
            args, clean_train_wav, clean_test_wav, clean_train_mfcc, clean_test_mfcc, clean_train_label,
            clean_test_label)
        # return bd_train_wav, bd_test_wav, bd_train_mfcc, bd_test_mfcc, bd_train_label, bd_test_label,
        # poison_index_train, poison_index_test
    elif args.attack == 'flowmur':  # TODO:需要修改
        bd_train_wav, bd_test_wav, bd_train_mfcc, bd_test_mfcc, bd_train_label, bd_test_label, poison_index_train, poison_index_test, ori_train_label, ori_test_label = prepare_attack_flowmur(
            args, clean_train_wav, clean_test_wav, clean_train_mfcc, clean_test_mfcc, clean_train_label,
            clean_test_label)
    elif args.attack == 'speedmaster':
        bd_train_wav, bd_test_wav, bd_train_mfcc, bd_test_mfcc, bd_train_label, bd_test_label, poison_index_train, poison_index_test, ori_train_label, ori_test_label = prepare_attack_speedmaster(
            args, clean_train_wav, clean_test_wav, clean_train_mfcc, clean_test_mfcc, clean_train_label,
            clean_test_label)
    elif args.attack == 'tiba':
        bd_train_wav, bd_test_wav, bd_train_mfcc, bd_test_mfcc, bd_train_label, bd_test_label, poison_index_train, poison_index_test, ori_train_label, ori_test_label = prepare_attack_tiba(
            args, clean_train_wav, clean_test_wav, clean_train_mfcc, clean_test_mfcc, clean_train_label,
            clean_test_label)
    elif args.attack == 'flowmurfl':
        bd_train_wav, bd_test_wav, bd_train_mfcc, bd_test_mfcc, bd_train_label, bd_test_label, poison_index_train, poison_index_test, ori_train_label, ori_test_label = prepare_attack_flowmurfl(
            args, clean_train_wav, clean_test_wav, clean_train_mfcc, clean_test_mfcc, clean_train_label,
            clean_test_label)
    elif args.attack == 'jingleback':
        bd_train_wav, bd_test_wav, bd_train_mfcc, bd_test_mfcc, bd_train_label, bd_test_label, poison_index_train, poison_index_test, ori_train_label, ori_test_label = prepare_attack_jingleback(
            args, clean_train_wav, clean_test_wav, clean_train_mfcc, clean_test_mfcc, clean_train_label,
            clean_test_label)
    elif args.attack == 'generatorfl':
        # bd_train_wav, bd_test_wav, bd_train_mfcc, bd_test_mfcc, bd_train_label, bd_test_label, poison_index_train, poison_index_test, ori_train_label, ori_test_label = prepare_attack_generatorfl(
        #     args, clean_train_wav, clean_test_wav, clean_train_mfcc, clean_test_mfcc, clean_train_label,
        #     clean_test_label)
        bd_train_wav, bd_test_wav, bd_train_mfcc, bd_test_mfcc, bd_train_label, bd_test_label, poison_index_train, poison_index_test, ori_train_label, ori_test_label,bd_train_wave_step1, bd_train_wave_step2, bd_test_wave_step1, bd_test_wave_step2, bd_train_mfcc_step1, bd_train_mfcc_step2, bd_test_mfcc_step1, bd_test_mfcc_step2 = prepare_attack_tibatplitfl(
            args, clean_train_wav, clean_test_wav, clean_train_mfcc, clean_test_mfcc, clean_train_label,
            clean_test_label)
    elif args.attack == 'tibafl':
        bd_train_wav, bd_test_wav, bd_train_mfcc, bd_test_mfcc, bd_train_label, bd_test_label, poison_index_train, poison_index_test, ori_train_label, ori_test_label,bd_train_wave_step1, bd_train_wave_step2, bd_test_wave_step1, bd_test_wave_step2, bd_train_mfcc_step1, bd_train_mfcc_step2, bd_test_mfcc_step1, bd_test_mfcc_step2 = prepare_attack_tibafl(
            args, clean_train_wav, clean_test_wav, clean_train_mfcc, clean_test_mfcc, clean_train_label,
            clean_test_label)
    elif args.attack == 'tibasplitfl':
        bd_train_wav, bd_test_wav, bd_train_mfcc, bd_test_mfcc, bd_train_label, bd_test_label, poison_index_train, poison_index_test, ori_train_label, ori_test_label,bd_train_wave_step1, bd_train_wave_step2, bd_test_wave_step1, bd_test_wave_step2, bd_train_mfcc_step1, bd_train_mfcc_step2, bd_test_mfcc_step1, bd_test_mfcc_step2 = prepare_attack_tibatplitfl(
            args, clean_train_wav, clean_test_wav, clean_train_mfcc, clean_test_mfcc, clean_train_label,
            clean_test_label)
    else:
        assert False, f"Attack {args.attack} not supported. Please choose from ['NoAttack', 'daba','jingleback','flowmur','speedmaster', 'tiba']."

    #####################################################################################################################
    # ## audio visaulization ###
    # print(f"|--- backdoor waveform visual ---")
    # visaul_path = os.path.join(f'./backdoor_products/{args.attack}', f'{args.dataset}_{args.model}_visual/')
    # print(f"|--- visual audio save in : {visaul_path}")
    # for i, (wav, label) in enumerate(zip(bd_test_wav, bd_test_label)):
    #     if i < 10:
    #         visual_audio(args, wav, visaul_path, f"wav_idx{i}_label{label}")
    #####################################################################################################################
    bd_train_mfcc = torch.tensor(bd_train_mfcc) if isinstance(bd_train_mfcc, np.ndarray) else bd_train_mfcc
    bd_train_label = torch.tensor(bd_train_label) if isinstance(bd_train_label, np.ndarray) else bd_train_label
    bd_test_mfcc = torch.tensor(bd_test_mfcc) if isinstance(bd_test_mfcc, np.ndarray) else bd_test_mfcc
    bd_test_label = torch.tensor(bd_test_label) if isinstance(bd_test_label, np.ndarray) else bd_test_label
    #####################################################################################################################

    poison_data_dict = {}

    poison_data_dict['bd_train_wav'] = bd_train_wav
    poison_data_dict['bd_test_wav'] = bd_test_wav
    poison_data_dict['bd_train_mfcc'] = bd_train_mfcc
    poison_data_dict['bd_test_mfcc'] = bd_test_mfcc
    poison_data_dict['bd_train_label'] = bd_train_label
    poison_data_dict['bd_test_label'] = bd_test_label
    poison_data_dict['poison_index_train'] = poison_index_train
    poison_data_dict['poison_index_test'] = poison_index_test
    poison_data_dict['ori_train_label'] = ori_train_label
    poison_data_dict['ori_test_label'] = ori_test_label
    if args.attack in ['tibafl', 'tibasplitfl', 'generatorfl']:
        poison_data_dict['bd_train_wave_step1'] = bd_train_wave_step1
        poison_data_dict['bd_train_wave_step2'] = bd_train_wave_step2
        poison_data_dict['bd_test_wave_step1'] = bd_test_wave_step1
        poison_data_dict['bd_test_wave_step2'] = bd_test_wave_step2
        poison_data_dict['bd_train_mfcc_step1'] = bd_train_mfcc_step1
        poison_data_dict['bd_train_mfcc_step2'] = bd_train_mfcc_step2
        poison_data_dict['bd_test_mfcc_step1'] = bd_test_mfcc_step1
        poison_data_dict['bd_test_mfcc_step2'] = bd_test_mfcc_step2



    return poison_data_dict




"""
    Prepare the final backdoor data here for return.
"""


def get_data_loader(args):
    clean_train_wav, clean_test_wav, clean_train_mfcc, clean_test_mfcc, clean_train_label, clean_test_label = load_clean_data(
        args=args)
    print(f"|--- clean_train_wav len: {len(clean_train_wav)}")
    print(f"|--- clean_test_wav len: {len(clean_test_wav)}")
    print(f"|--- clean_train_mfcc len: {len(clean_train_mfcc)}")
    print(f"|--- clean_test_mfcc len: {len(clean_test_mfcc)}")

    bd_train_wav, bd_test_wav, bd_train_mfcc, bd_test_mfcc, bd_train_label, bd_test_label, poison_index_train, poison_index_test, ori_train_label, ori_test_label = poison_data(
        args, clean_train_wav, clean_test_wav, clean_train_mfcc, clean_test_mfcc, clean_train_label, clean_test_label)
    # clean_train_set = Data.TensorDataset(torch.tensor(clean_train_mfcc), torch.tensor(clean_train_label))
    # clean_test_set = Data.TensorDataset(torch.tensor(clean_test_mfcc), torch.tensor(clean_test_label))
    clean_train_set = BDDataset(torch.tensor(clean_train_mfcc), torch.tensor(clean_train_label),
                                torch.zeros(len(clean_train_label)), torch.tensor(ori_train_label))
    clean_test_set = BDDataset(torch.tensor(clean_test_mfcc), torch.tensor(clean_test_label),
                               torch.zeros(len(clean_test_label)), torch.tensor(ori_test_label))
    bd_train_set = BDDataset(torch.tensor(bd_train_mfcc), torch.tensor(bd_train_label),
                             torch.tensor(poison_index_train), torch.tensor(ori_train_label))
    bd_test_set = BDDataset(torch.tensor(bd_test_mfcc), torch.tensor(bd_test_label), torch.tensor(poison_index_test),
                            torch.tensor(ori_test_label))
    clean_train_loader = Data.DataLoader(dataset=clean_train_set, batch_size=256, shuffle=True)  # 如果不训练干净模型，就不需要用到这个
    clean_test_loader = Data.DataLoader(dataset=clean_test_set, batch_size=256, shuffle=True)  # 注意和bddataset数据结构不一样
    bd_train_loader = Data.DataLoader(dataset=bd_train_set, batch_size=256, shuffle=True)
    bd_test_loader = Data.DataLoader(dataset=bd_test_set, batch_size=256, shuffle=True)

    print(f"|--- clean_train_loader len: {len(clean_train_loader)}")
    print(f"|--- clean_test_loader len: {len(clean_test_loader)}")
    print(f"|--- bd_train_loader len: {len(bd_train_loader)}")
    print(f"|--- bd_test_loader len: {len(bd_test_loader)}")

    # print(clean_train_loader.dataset)  # 绑定的数据集
    # print(clean_train_loader.batch_size)
    # print(clean_train_loader.shuffle if hasattr(clean_train_loader, 'shuffle') else "no shuffle attr")
    # print(clean_train_loader.num_workers)
    # print(clean_train_loader.pin_memory)

    if args.attack == 'NoAttack':
        return clean_train_loader, clean_test_loader, clean_train_loader, clean_test_loader
    else:
        return clean_train_loader, clean_test_loader, bd_train_loader, bd_test_loader


def get_dataset(args):
    clean_train_wav, clean_test_wav, clean_train_mfcc, clean_test_mfcc, clean_train_label, clean_test_label = load_clean_data(
        args=args)
    print(f"|--- clean_train_wav len: {len(clean_train_wav)}")
    print(f"|--- clean_test_wav len: {len(clean_test_wav)}")
    print(f"|--- clean_train_mfcc len: {len(clean_train_mfcc)}")
    print(f"|--- clean_test_mfcc len: {len(clean_test_mfcc)}")
    args.config_info += f"|--- clean_train_wav len: {len(clean_train_wav)}\n"
    args.config_info += f"|--- clean_test_wav len: {len(clean_test_wav)}\n"
    args.config_info += f"|--- clean_train_mfcc len: {len(clean_train_mfcc)}\n"
    args.config_info += f"|--- clean_test_mfcc len: {len(clean_test_mfcc)}\n"

    # bd_train_wav, bd_test_wav, bd_train_mfcc, bd_test_mfcc, bd_train_label, bd_test_label, poison_index_train, poison_index_test, ori_train_label, ori_test_label = poison_data(
    #     args, clean_train_wav, clean_test_wav, clean_train_mfcc, clean_test_mfcc, clean_train_label,
    #     clean_test_label)
    # train_set = CLBDDDataset(waveform=torch.tensor(clean_train_wav).clone().detach(),
    #                          mfcc=clean_train_mfcc.clone().detach(), label=clean_train_label.clone().detach(),
    #                          bd_waveform=bd_train_wav.clone().detach(), bd_mfcc=bd_train_mfcc.clone().detach(),
    #                          bd_label=bd_train_label.clone().detach(), pois_index=poison_index_train
    #                          )
    # test_set = CLBDDDataset(waveform=torch.tensor(clean_test_wav).clone().detach(),
    #                         mfcc=clean_test_mfcc.clone().detach(), label=clean_test_label.clone().detach(),
    #                         bd_waveform=bd_test_wav.clone().detach(), bd_mfcc=bd_test_mfcc.clone(),
    #                         bd_label=bd_test_label.clone().detach(), pois_index=poison_index_test,
    #                         )

    poison_data_dict = poison_data(args, clean_train_wav, clean_test_wav, clean_train_mfcc, clean_test_mfcc,
                                   clean_train_label, clean_test_label)
    bd_train_wav = poison_data_dict['bd_train_wav']
    bd_test_wav = poison_data_dict['bd_test_wav']
    bd_train_mfcc = poison_data_dict['bd_train_mfcc']
    bd_test_mfcc = poison_data_dict['bd_test_mfcc']
    bd_train_label = poison_data_dict['bd_train_label']
    bd_test_label = poison_data_dict['bd_test_label']
    poison_index_train = poison_data_dict['poison_index_train']
    poison_index_test = poison_data_dict['poison_index_test']
    ori_train_label = poison_data_dict['ori_train_label']
    ori_test_label = poison_data_dict['ori_test_label']
    if args.attack in ['tibafl', 'tibasplitfl', 'generatorfl']:
        bd_train_wave_step1 = poison_data_dict['bd_train_wave_step1']
        bd_train_wave_step2 = poison_data_dict['bd_train_wave_step2']
        bd_test_wave_step1 = poison_data_dict['bd_test_wave_step1']
        bd_test_wave_step2 = poison_data_dict['bd_test_wave_step2']
        bd_train_mfcc_step1 = poison_data_dict['bd_train_mfcc_step1']
        bd_train_mfcc_step2 = poison_data_dict['bd_train_mfcc_step2']
        bd_test_mfcc_step1 = poison_data_dict['bd_test_mfcc_step1']
        bd_test_mfcc_step2 = poison_data_dict['bd_test_mfcc_step2']

        train_set = CLBDDDataset(waveform=torch.tensor(clean_train_wav).clone().detach(),
                                 mfcc=clean_train_mfcc.clone().detach(),
                                 label=clean_train_label.clone().detach(),
                                 bd_waveform=bd_train_wav.clone().detach(),
                                 bd_mfcc=bd_train_mfcc.clone().detach(),
                                 bd_label=bd_train_label.clone().detach(),
                                 pois_index=poison_index_train,
                                 bd_waveform_step1=bd_train_wave_step1.clone().detach(),
                                 bd_waveform_step2=bd_train_wave_step2.clone().detach(),
                                 bd_mfcc_step1=bd_train_mfcc_step1.clone().detach(),
                                 bd_mfcc_step2=bd_train_mfcc_step2.clone().detach())
        test_set = CLBDDDataset(waveform=torch.tensor(clean_test_wav).clone().detach(),
                                mfcc=clean_test_mfcc.clone().detach(),
                                label=clean_test_label.clone().detach(),
                                bd_waveform=bd_test_wav.clone().detach(),
                                bd_mfcc=bd_test_mfcc.clone(),
                                bd_label=bd_test_label.clone().detach(),
                                pois_index=poison_index_test,
                                bd_waveform_step1=bd_test_wave_step1.clone().detach(),
                                bd_waveform_step2=bd_test_wave_step2.clone().detach(),
                                bd_mfcc_step1=bd_test_mfcc_step1.clone().detach(),
                                bd_mfcc_step2=bd_test_mfcc_step2.clone().detach())

    else:
        train_set = CLBDDDataset(waveform=torch.tensor(clean_train_wav).clone().detach(),
                                 mfcc=clean_train_mfcc.clone().detach(),
                                 label=clean_train_label.clone().detach(),
                                 bd_waveform=bd_train_wav.clone().detach(),
                                 bd_mfcc=bd_train_mfcc.clone().detach(),
                                 bd_label=bd_train_label.clone().detach(),
                                 pois_index=poison_index_train
                                 )
        test_set = CLBDDDataset(waveform=torch.tensor(clean_test_wav).clone().detach(),
                                mfcc=clean_test_mfcc.clone().detach(),
                                label=clean_test_label.clone().detach(),
                                bd_waveform=bd_test_wav.clone().detach(),
                                bd_mfcc=bd_test_mfcc.clone(),
                                bd_label=bd_test_label.clone().detach(),
                                pois_index=poison_index_test,
                                )

    ### audio visaulization ###
    print(f"|--- backdoor waveform visual ---")
    visaul_path = os.path.join(f'./backdoor_products/{args.attack}', f'{args.dataset}_{args.model}_visual/')
    print(f"|--- visual audio save in : {visaul_path}")
    # for i, (clean_wav, clean_label, bd_wav, bd_label,clean_mfcc,bd_mfcc) in enumerate(
    #         zip(clean_test_wav, ori_test_label, bd_test_wav, bd_test_label,clean_test_mfcc, bd_test_mfcc)):
    if args.visual:
        print(f"|--- 正在进行可视化，存储在 : {visaul_path}")
        for i, (clean_wav, clean_label, bd_wav, bd_label, clean_mfcc, bd_mfcc) in enumerate(
                zip(clean_train_wav, ori_train_label, bd_train_wav, bd_train_label, clean_train_mfcc, bd_train_mfcc)):
            if i < 10:
                os.makedirs(f'{visaul_path}/wave/', exist_ok=True)
                visual_audio(args, clean_wav, f'{visaul_path}/wave', f"wav_idx{i}_clean_label{clean_label}")
                visual_audio(args, bd_wav, f'{visaul_path}/wave', f"wav_idx{i}_bd_label{bd_label}")
                os.makedirs(f'{visaul_path}/waveform/', exist_ok=True)
                plot_waveform(clean_wav, args.sample_rate, save=True,
                              f=f'{visaul_path}/waveform/wavform_idx{i}_clean_label{clean_label}.png')
                plot_waveform(bd_wav, args.sample_rate, save=True,
                              f=f'{visaul_path}/waveform/wavform_idx{i}_bd_label{bd_label}.png')
                os.makedirs(f'{visaul_path}/mfcc/', exist_ok=True)
                plot_mfccs(clean_wav, args.sample_rate, args.n_mfcc, args.n_fft, args.hop_length, args.n_mels,
                           save=True, f=f'{visaul_path}/mfcc/mfcc_idx{i}_clean_label{clean_label}.png')
                plot_mfccs(bd_wav, args.sample_rate, args.n_mfcc, args.n_fft, args.hop_length, args.n_mels, save=True,
                           f=f'{visaul_path}/mfcc/mfcc_idx{i}_bd_label{bd_label}.png')
                os.makedirs(f'{visaul_path}/fft/', exist_ok=True)
                plot_fft(clean_wav, args.sample_rate, save=True,
                         f=f'{visaul_path}/fft/fft_idx{i}_clean_label{clean_label}.png')
                plot_fft(bd_wav, args.sample_rate, save=True, f=f'{visaul_path}/fft/fft_idx{i}_bd_label{bd_label}.png')
                os.makedirs(f'{visaul_path}/logmel/', exist_ok=True)
                plot_logmel(clean_wav, args.sample_rate, args.n_fft, args.hop_length, args.n_mels, save=True,
                            f=f'{visaul_path}/logmel/logmel_idx{i}_clean_label{clean_label}.png')
                plot_logmel(bd_wav, args.sample_rate, args.n_fft, args.hop_length, args.n_mels, save=True,
                            f=f'{visaul_path}/logmel/logmel_idx{i}_bd_label{bd_label}.png')
    return train_set, test_set
