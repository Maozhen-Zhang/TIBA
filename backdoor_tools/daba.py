import math
import os
import random

import numpy as np
import torch
import torchaudio
from pydub import AudioSegment
from sklearn.model_selection import train_test_split
import torchaudio.transforms as T
from torch import nn, optim
import torch.utils.data as Data

from tools.dataset import MFCC
from tools.training_tools import test
from tools.training_tools import train
from tools.get_models import load_model
from tools.dataset import BDDataset
import pickle as pkl

from pedalboard import LadderFilter, PitchShift, Gain, Phaser
from pedalboard import Pedalboard, Chorus, Reverb, Distortion
import torch.nn.functional as F
import glob

from tools.dataset import visual_audio
from tqdm import tqdm


def prepare_attack_daba(args,
                              clean_train_wav,
                              clean_test_wav,
                              clean_train_mfcc,
                              clean_test_mfcc,
                              clean_train_label,
                              clean_test_label):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    products_path = f'./backdoor_products/{args.result}/{args.attack}'
    os.makedirs(products_path, exist_ok=True)
    poisoned_data_path = os.path.join(products_path, f"{args.dataset}_{args.model}_tl{str(args.target_label)}_pr{str(args.poisoning_rate)}_triggermode{args.trigger_selection_mode}/")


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
    else:
        print('|--- Poisoned dataset not loading it, need to prepare it again.')
    #########################################################################################################
    ### init Benign model
    ####### train benign model
    ####### # TODO:In fact, it can directly load a clean model under NoAttack.
    benign_model_path = f'{products_path}/benign_model_{args.dataset}_{args.model}.pt'
    if not os.path.exists(benign_model_path):
        benign_model = train_benign_model(args, clean_train_wav, clean_test_wav, clean_train_mfcc, clean_test_mfcc,
                                          clean_train_label,
                                          clean_test_label, benign_model_path)
        torch.save(benign_model, benign_model_path)
    benign_model = torch.load(benign_model_path)
    print(f"|---------------------- train benign model for DABA attack -----------------------")
    print(f"|---loading benign model in {benign_model_path}")
    print(f"|------------------------------------------------------------------------------------")
    #########################################################################################################
    ### Loading Trigger Pool
    trigger_pool = f'{products_path}/trigger_pool/'
    triggers_wave = []
    trigger_names = get_filenames(trigger_pool, "*.wav")
    print(f"|--- loading trigger from {trigger_pool}, total num is {len(trigger_names)}")
    for trigger_path in trigger_names:
        waveform, sr = torchaudio.load(trigger_path)  # waveform: [channels, time]
        waveform = waveform.mean(dim=0, keepdim=True)  # 若多通道，转单声道
        triggers_wave.append(waveform)
    triggers_wave = torch.stack(triggers_wave, dim=0)  # [num_triggers, channels, time]
    triggers_mfcc = MFCC(triggers_wave, args).permute(0, 1, 3, 2).to(device)
    triggers_mfcc = triggers_mfcc.to(device)  # [num_triggers, n_mfcc, time, freq]
    ###################################################################################################
    ### sample poison hosts
    #TODO: verify the code
    # po_random, host_samples = my_custom_random(2000, org_files, args.poision_label)
    poison_num = int(args.poisoning_rate * len(clean_train_wav))

    target_index = np.where(clean_train_label == args.target_label)[0]
    non_target_index = np.where(clean_train_label != args.target_label)[0]
    selected_index = np.random.choice(non_target_index, size=2000, replace=False)
    selected_waveforms = clean_train_wav[selected_index]
    selected_labels = clean_train_label[selected_index]


    sample_data_path = f'{products_path}/{args.dataset}_sample_clean_data'
    if not os.path.exists(sample_data_path):
        for i, (idx, wave)in enumerate(zip(selected_index, selected_waveforms)):
            if i % 1000 == 0:
                print(f"|--- saving sample idx is {idx}, label is {selected_labels[i]}")
            visual_audio(args, selected_waveforms[i], sample_data_path, f'select_idx_{idx}_origion_lable{selected_labels[i]}')



    ######### Cer_dict #################################
    daba_trigger = f'{products_path}/trigger'
    rank = -1
    if os.path.exists(f'{daba_trigger}/Cer.pkl'):
        base_dict = pkl.load(open(f'{daba_trigger}/Cer.pkl', 'rb'))
    else:
        with torch.no_grad():
            output = benign_model(triggers_mfcc)  # [B, C]
            sf = F.softmax(output, dim=1)  # [B, C]
            eps = 1e-12
            se = -(sf * (sf + eps).log2()).sum(dim=1)  # [B]

        Cer_dict = dict(zip(trigger_names, se.cpu().numpy()))
        os.makedirs(daba_trigger, exist_ok=True)
        if not os.path.exists(f'{daba_trigger}/Cer.pkl'):
            with open(f'{daba_trigger}/Cer.pkl', 'ab') as f:
                pkl.dump(Cer_dict, f)
        base_dict = Cer_dict
    print(f"|--- Trigger base_dict lenth is {len(list(base_dict))}")
    d_order_frommax = sorted(base_dict.items(), key=lambda x: x[1], reverse=True) # get list from max to min
    d_order_frommin = sorted(base_dict.items(), key=lambda x: x[1], reverse=False) # get list from min to max
    print(f"|--- the min is {d_order_frommax[rank]}, the max is{d_order_frommin[rank]}")
    trigger = d_order_frommin[rank]


    #################################################

    if os.path.exists(f'{daba_trigger}/Inf_hosts.pkl') and args.loading_prepare_data_backdoor:
        base_dict = pkl.load(open(f'{daba_trigger}/Inf_hosts.pkl', 'rb'))
        po_db = -50
    else:
        po_db = -50
        # poison_path = f'./{daba_trigger}/cut_music_temp.wav'
        poison_data_path = f'{daba_trigger}/cut_music/'
        os.makedirs(poison_data_path, exist_ok=True)
        sample_data_names = get_filenames(sample_data_path, "*.wav")

        for host_path in sample_data_names:
            host_name = os.path.basename(host_path)
            song1 = AudioSegment.from_wav(host_path)
            song2 = AudioSegment.from_wav(trigger[0])

            if po_db == 'auto':
                song2 += (song1.dBFS - song2.dBFS)
            elif po_db == 'keep':
                song2 = song2
            else:
                song2 += (po_db - song2.dBFS)
            # print('db1:{},db2:{}'.format(song1.dBFS, song2.dBFS))
            song = song1.overlay(song2)
            # 导出音频文件
            # print(song.export(output_path, format="wav"))
            song.export(f"{poison_data_path}poison_{host_name}", format="wav") #

        poison_data_names = get_filenames(poison_data_path, "*.wav")
        poison_wave = []
        for poison_data_name in poison_data_names:
            waveform, sr = torchaudio.load(poison_data_name)  # waveform: [channels, time]
            waveform = waveform.mean(dim=0, keepdim=True)  # 若多通道，转单声道
            poison_wave.append(waveform)
        poison_wave = torch.stack(poison_wave, dim=0)  # [num_triggers, channels, time]
        poison_mfcc = MFCC(poison_wave, args).permute(0, 1, 3, 2).to(device)
        poison_mfcc = poison_mfcc.to(device)  # [num_triggers, n_mfcc, time, freq]

        with torch.no_grad():
            output = benign_model(poison_mfcc)  # [B, C]
            poison_sf = F.softmax(output, dim=1)  # [B, C]

        trigger_waveform, sr = torchaudio.load(trigger[0])  # waveform: [channels, time]
        trigger_selected_mfcc = MFCC(torch.tensor(trigger_waveform.unsqueeze(0)), args).permute(0, 1, 3, 2).to(device)
        with torch.no_grad():
            output = benign_model(trigger_selected_mfcc)  # [1, C]
            trigger_sf = F.softmax(output, dim=1)  # [1, C]

        # ce_batch = - (poison_sf * np.log(trigger_sf) + (1 - poison_sf) * np.log(1 - trigger_sf))
        # ce_batch = np.nan_to_num(ce_batch)  # shape [B]
        # entropy_list = ce_batch.tolist()

        # 确保 trigger_sf 跟 poison_sf 形状对齐
        if trigger_sf.shape[0] == 1 and poison_sf.shape[0] > 1:
            trigger_sf = trigger_sf.expand_as(poison_sf)  # 扩展 batch 维度
        # 用 torch 计算（避免 numpy）
        ce_batch = - (poison_sf * torch.log(trigger_sf) + (1 - poison_sf) * torch.log(1 - trigger_sf))
        # 处理 nan/inf（等价于 np.nan_to_num）
        ce_batch = torch.nan_to_num(ce_batch, nan=0.0, posinf=1e6, neginf=-1e6)
        ce_batch = ce_batch.sum(dim=1)  # [B]，逐样本交叉熵

        # 转 list（如果确实需要 Python list）
        entropy_list = ce_batch.detach().cpu().tolist()
        # 直接生成字典
        Inf_hosts = dict(zip(poison_data_names, entropy_list))
        if not os.path.exists(f'{daba_trigger}/Inf_hosts.pkl') and args.loading_prepare_data_backdoor:
            with open(f'{daba_trigger}/Inf_hosts.pkl', 'ab') as f:
                pkl.dump(base_dict, f)
        base_dict = Inf_hosts

    d_order_frommin = sorted(base_dict.items(), key=lambda x: x[1], reverse=False)
    d_order_fromax = sorted(base_dict.items(), key=lambda x: x[1], reverse=True)


    d_order_fromax_list = [i[0] for i in d_order_fromax]
    d_order_frommin_list = [i[0] for i in d_order_frommin]
    hosts_frommax, hosts_fromin = d_order_fromax_list[:poison_num], d_order_frommin_list[:poison_num]


    # hosts_frommax_idx = [int(f.split("select_idx_")[1].split("_origion")[0]) for f in hosts_frommax]
    # hosts_fromin_idx = [int(f.split("select_idx_")[1].split("_origion")[0]) for f in hosts_fromin]
    # 修改后：增加容错判断
    hosts_frommax_idx = []
    for f in hosts_frommax:
        if "select_idx_" in f and "_origion" in f:
            idx = int(f.split("select_idx_")[1].split("_origion")[0])
            hosts_frommax_idx.append(idx)
        else:
            print(f"|--- Warning: Skipping invalid file format: {f}")

    hosts_fromin_idx = []
    for f in hosts_fromin:
        if "select_idx_" in f and "_origion" in f:
            idx = int(f.split("select_idx_")[1].split("_origion")[0])
            hosts_fromin_idx.append(idx)
        else:
            # 这里可以选择不打印 Warning，避免刷屏
            pass

    if args.trigger_selection_mode == 'Cer':
        selection_samples = hosts_frommax
        pois_idx = hosts_frommax_idx
    else:
        selection_samples =  hosts_fromin
        pois_idx = hosts_fromin_idx

    #########################################################################################################
    ###
    clean_train_wav = torch.tensor(clean_train_wav)
    bd_train_waveform = clean_train_wav.clone().detach()
    bd_train_label = clean_train_label.clone().detach()
    ori_train_label = bd_train_label.clone().detach()

    poison_index_train = torch.zeros(len(bd_train_waveform), dtype=torch.long)
    for i, idx in enumerate(pois_idx):
        poison_waveform, sr = torchaudio.load(selection_samples[i])
        bd_train_waveform[idx] = poison_waveform
        bd_train_label[idx] = args.target_label
        poison_index_train[idx] = 1
    bd_train_waveform = torch.tensor(np.array(bd_train_waveform)).to(device)
    bd_train_label = torch.tensor(np.array(bd_train_label)).to(device)
    bd_train_mfcc = MFCC(bd_train_waveform, args).permute(0, 1, 3, 2).to(device)

    #########################################################################################################
    ######### 下面的内容修改了 ###########################
    # target_index = np.where(clean_test_label == args.target_label)[0]
    # non_target_index = np.where(clean_test_label != args.target_label)[0]
    # selected_test_waveforms = clean_test_wav[non_target_index]
    # selected_test_label = clean_test_label[non_target_index]
    # bd_test_label = torch.ones(len(selected_test_label), dtype=torch.long) * args.target_label

    selected_test_waveforms=  clean_test_wav
    selected_test_label = clean_test_label
    bd_test_label = torch.ones(len(selected_test_label), dtype=torch.long) * args.target_label


    poison_testdata_path = f'{products_path}/{args.dataset}_{args.model}_triggermode{args.trigger_selection_mode}_poison_test_data/'
    clean_testdata_path = f'{products_path}/{args.dataset}_{args.model}_clean_test_data/'
    print(f"|--- clean test data saved in {clean_testdata_path}")
    if not os.path.exists(clean_testdata_path) or len(get_filenames(clean_testdata_path, "*.wav")) < 100 or True:
        os.makedirs(clean_testdata_path, exist_ok=True)
        print(len(selected_test_waveforms))

        for i , wave in enumerate(tqdm(selected_test_waveforms)):
            if i % 100 == 0:
                print(f"|--- saving test idx is {i}, label is {selected_test_label[i]}")
            visual_audio(args, selected_test_waveforms[i], clean_testdata_path, f'poison_test_idx_{i}_origion_lable{selected_test_label[i]}')
    clean_testdata_names = get_filenames(clean_testdata_path, "*.wav")

    os.makedirs(poison_testdata_path, exist_ok=True)
    for poison_test_ in clean_testdata_names:
        song1 = AudioSegment.from_wav(poison_test_)
        song2 = AudioSegment.from_wav(trigger[0])

        if po_db == 'auto':
            song2 += (song1.dBFS - song2.dBFS)
        elif po_db == 'keep':
            song2 = song2
        else:
            song2 += (po_db - song2.dBFS)
        # print('db1:{},db2:{}'.format(song1.dBFS, song2.dBFS))
        song = song1.overlay(song2)
        # 导出音频文件
        # print(song.export(output_path, format="wav"))
        host_name = os.path.basename(poison_test_)
        song.export(f"{poison_testdata_path}poison_{host_name}", format="wav")  #

    print(f"|--- poison test data saved in {poison_testdata_path}")
    bd_test_waveform = []
    poison_testdata_names = get_filenames(poison_testdata_path, "*.wav")
    ori_test_label = torch.tensor(clean_test_label).clone().detach()
    for poison_data_name in poison_testdata_names:
        waveform, sr = torchaudio.load(poison_data_name)  # waveform: [channels, time]
        waveform = waveform.mean(dim=0, keepdim=True)  # 若多通道，转单声道
        bd_test_waveform.append(waveform)
    bd_test_waveform = torch.tensor(np.array(bd_test_waveform))
    bd_test_label = torch.ones(len(bd_test_waveform), dtype=torch.long).fill_(args.target_label)  # 保留的样本都打上目标标签
    bd_test_mfcc = MFCC(bd_test_waveform, args).permute(0, 1, 3, 2).to(device)
    poison_index_test = torch.ones(len(bd_test_waveform), dtype=torch.long)
    print(f"|--- bd_train_waveform shape is {bd_test_waveform.shape}")
    print(f"|--- bd_test_waveform shape is {bd_test_waveform.shape}")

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


def train_benign_model(args,
                       clean_train_wav,
                       clean_test_wav,
                       clean_train_mfcc,
                       clean_test_mfcc,
                       clean_train_label,
                       clean_test_label,
                       flowmur_benign_model_path):
    clean_train_set = BDDataset(torch.tensor(clean_train_mfcc), torch.tensor(clean_train_label),
                                torch.zeros(len(clean_train_label)),torch.tensor(clean_train_label))
    clean_test_set = BDDataset(torch.tensor(clean_test_mfcc), torch.tensor(clean_test_label),
                               torch.zeros(len(clean_test_label)), torch.tensor(clean_test_label))


    clean_train_loader = Data.DataLoader(dataset=clean_train_set, batch_size=256, shuffle=True)  # 如果不训练干净模型，就不需要用到这个
    clean_test_loader = Data.DataLoader(dataset=clean_test_set, batch_size=256, shuffle=True)  # 注意和bddataset数据结构不一样

    train_loss_list = []
    train_mix_acc_list = []
    train_asr_list = []
    test_clean_loss_list = []
    test_bd_loss_list = []
    test_clean_acc_list = []
    test_asr_list = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args=args)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    model.to(device)
    for epoch in range(1, args.num_epochs + 1):
        train_loss, train_mix_acc, train_asr = train(model=model, train_loader=clean_train_loader, device=device,
                                                     optimizer=optimizer, criterion=criterion)
        test_clean_acc, test_asr, clean_test_loss, bd_test_loss, clean_correct, clean_total, asr_correct, poison_total = test(
            model=model, device=device, clean_test_loader=clean_test_loader, bd_test_loader=clean_test_loader,
            criterion=criterion)
        train_loss_list.append(train_loss)
        train_mix_acc_list.append(train_mix_acc)
        train_asr_list.append(train_asr)
        test_clean_loss_list.append(clean_test_loss)
        test_bd_loss_list.append(bd_test_loss)
        test_clean_acc_list.append(test_clean_acc)
        test_asr_list.append(test_asr)
        GREEN = "\033[92m"  # 绿色
        RED = "\033[91m"  # 红色
        RESET = "\033[0m"  # 重置颜色
        INFO = (
            f'|--- DABA Benign Train:\n'
            f"|--- Epoch {epoch}: Train loss: {train_loss:.4f},\n"
            f"|------------------ Train acc: {train_mix_acc:.4f},\n"
            f"|------------------ {GREEN}Clean acc: {test_clean_acc:.4f}{RESET}"
        )
        print(INFO)
    return model


"""
    get file path from folder
"""
def get_filenames(folder, file_types=('*.wav',)):
    filenames = []

    if not isinstance(file_types, tuple):
        file_types = [file_types]

    for file_type in file_types:
        filenames.extend(glob.glob(folder + "/" + file_type))
    filenames.sort()
    return filenames