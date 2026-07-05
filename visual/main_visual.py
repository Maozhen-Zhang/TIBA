import argparse
import csv
import os
import random

import numpy as np
import torch
from torch import optim, nn
from torch.utils.tensorboard import SummaryWriter
import torch.utils.data as Data

from backdoor_tools.jingleback import get_boards, poison_style
from tools.random_tools import fix_random
from tools.dataset import BDDataset, MFCC, Log_Mel
from tools.prepare_dataset import load_clean_data, poison_data
from visual.visual_func import save_logmel_from_tensor
from visual.visual_tools import plot_tensor2mfcc


def parse_arguments():
    parser = argparse.ArgumentParser(description='Parse Python runtime arguments')
    parser.add_argument('--model', type=str, default='smallcnn', help='Model used for training')
    parser.add_argument('--dataset', type=str, default='SCDv1-10', help='Dataset used for training')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help="The learning rate")
    parser.add_argument('--batch_size', type=int, default=256, help="Number of data in one batch")
    parser.add_argument('--num_classes', type=int, default=10, help="Number of classes")
    parser.add_argument('--num_epochs', type=int, default=300, help="Number of epochs for training")
    parser.add_argument('--patience', type=int, default=99999, help="Patience for early stopping")
    parser.add_argument('--normalize', action='store_true', help="normalize data ot not")

    ###############################################################################################
    ### audio parameters ###
    parser.add_argument('--sample_rate', type=int, default=16000, help='Sample rate parameter')
    parser.add_argument('--n_mfcc', type=int, default=40, help='n_mfcc parameter')
    parser.add_argument('--n_fft', type=int, default=400, help='n_fft parameter')
    parser.add_argument('--hop_length', type=int, default=160, help='hop_length parameter')
    parser.add_argument('--n_mels', type=int, default=40, help='n_mels parameter')

    ###############################################################################################
    ### logging parameters ###
    parser.add_argument('--record', type=str, default='record', help="")  #
    parser.add_argument('--result', type=str, default='test',
                        help="The name of the file storing attack result")  #
    ###############################################################################################
    ### loading or saveing ###
    # parser.add_argument('--load_clean_data', action='store_true', help="Load clean data or not")
    parser.add_argument('--loading_prepare_data', action='store_true', help="Load Clean Data or Not")
    parser.add_argument('--save_prepare_data', action='store_true', help="Save Clean Data or Not")
    parser.add_argument('--loading_prepare_data_backdoor', action='store_true', help="Load Clean Data or Not")
    parser.add_argument('--save_prepare_data_backdoor', action='store_true', help="Save BA Data or Not")

    ###############################################################################################
    ####### defense setting #####
    parser.add_argument('--defense', type=str, default=None, help="The defense Mehtod")  # ultrasonic01

    ###############################################################################################
    ####### poison setting  ####
    parser.add_argument('--attack', type=str, default=None, help="The defense Mehtod")  # ultrasonic01
    parser.add_argument('--poisoning_rate', type=float, default=0.1, help="The rate of data poisoned")
    parser.add_argument('--target_label', type=int, default=1, help='backdoor target label')

    ###############################################################################################
    ###### Exclusive Poison Method #####

    ### ultrasonic ###
    parser.add_argument('--trigger_size', type=int, default=60, help='The size of trigger')  # 15, 30, 45, 60
    parser.add_argument('--trigger_pos', type=str, default='mid', help='The position of trigger')  # start mid end
    parser.add_argument('--trigger_cont', type=bool, default=False,
                        help='Trigger continue or not')  # True represents continue

    ### jingleback attack ###
    parser.add_argument('--style', type=int, default=5, help='The style to choose0~5')

    ### DABA attack ###
    parser.add_argument('--trigger_selection_mode', type=str, default='Inf',
                        help="The attack trigger select mode")  # ultrasonic01

    ### SpeedMaster ###
    parser.add_argument('--speed', type=float, default=1.2, help="poison wav speed")

    ### low quality attack ###
    parser.add_argument('--method', type=str, default='mp3', help='compress method')
    parser.add_argument('--d_sample_rate', type=int, default=12000, help='Sample rate parameter')
    parser.add_argument('--compress_ratio', type=str, default='16k', help='Sample rate parameter')

    args = parser.parse_args()

    return args


def setting_args(args):
    # record 存储repo root
    # result 存储实验结果，[baseline, main, poison ratio, abalation experiemtns]
    if args.attack == 'NoAttack':
        load_log_path = f"{args.record}/{args.result}/{args.dataset}_{args.model}_{args.attack}/"
    elif args.attack == 'ultrasonic':
        load_log_path = f"{args.record}/{args.result}/{args.dataset}_{args.model}_{args.attack}_pr{args.poisoning_rate}_triggersize{args.trigger_size}_pos{args.trigger_pos}_cont{args.trigger_cont}/"
    elif args.attack in ['jingleback', 'flowmur']:
        load_log_path = f"{args.record}/{args.result}/{args.dataset}_{args.model}_{args.attack}_pr{args.poisoning_rate}/"
    elif args.attack == 'daba':
        load_log_path = f"{args.record}/{args.result}/{args.dataset}_{args.model}_{args.attack}_pr{args.poisoning_rate}_triggermode{args.trigger_selection_mode}/"
    elif args.attack == 'lowquality':
        load_log_path = f"{args.record}/{args.result}/{args.dataset}_{args.model}_{args.attack}_{args.method}_pr{args.poisoning_rate}/"
        if args.method == 'downsample' or args.method.startswith("interp_"):
            load_log_path = f"{args.record}/{args.result}/{args.dataset}_{args.model}_{args.attack}_{args.method}_dsr_{args.d_sample_rate}_pr{args.poisoning_rate}/"
    elif args.attack == 'speedmaster':
        load_log_path = f"{args.record}/{args.result}/{args.dataset}_{args.model}_{args.attack}_pr{args.poisoning_rate}_speed{args.speed}/"
    elif args.attack == 'tiba':
        load_log_path = f"{args.record}/{args.result}/{args.dataset}_{args.model}_{args.attack}_pr{args.poisoning_rate}_method{args.method}_cr{args.compress_ratio}_dr{args.d_sample_rate}/"
    else:
        raise ValueError(f"Unknown attack method: {args.attack}")
    args.load_log_path = load_log_path

    if args.attack == 'NoAttack':
        log_path = f"{args.record}/{args.result}_{args.defense}/{args.dataset}_{args.model}_{args.attack}/"
    elif args.attack == 'ultrasonic':
        log_path = f"{args.record}/{args.result}_{args.defense}/{args.dataset}_{args.model}_{args.attack}_pr{args.poisoning_rate}_triggersize{args.trigger_size}_pos{args.trigger_pos}_cont{args.trigger_cont}/"
    elif args.attack in ['jingleback', 'flowmur']:
        log_path = f"{args.record}/{args.result}_{args.defense}/{args.dataset}_{args.model}_{args.attack}_pr{args.poisoning_rate}/"
    elif args.attack == 'daba':
        log_path = f"{args.record}/{args.result}_{args.defense}/{args.dataset}_{args.model}_{args.attack}_pr{args.poisoning_rate}_triggermode{args.trigger_selection_mode}/"
    elif args.attack == 'lowquality':
        log_path = f"{args.record}/{args.result}_{args.defense}/{args.dataset}_{args.model}_{args.attack}_{args.method}_pr{args.poisoning_rate}/"
        if args.method == 'downsample' or args.method.startswith("interp_"):
            log_path = f"{args.record}/{args.result}_{args.defense}/{args.dataset}_{args.model}_{args.attack}_{args.method}_dsr_{args.d_sample_rate}_pr{args.poisoning_rate}/"
    elif args.attack == 'speedmaster':
        log_path = f"{args.record}/{args.result}_{args.defense}/{args.dataset}_{args.model}_{args.attack}_pr{args.poisoning_rate}_speed{args.speed}/"
    elif args.attack == 'tiba':
        log_path = f"{args.record}/{args.result}_{args.defense}/{args.dataset}_{args.model}_{args.attack}_pr{args.poisoning_rate}_method{args.method}_cr{args.compress_ratio}_dr{args.d_sample_rate}/"
    else:
        raise ValueError(f"Unknown attack method: {args.attack}")

    args.log_path = log_path
    args.sample_rate_pois = args.sample_rate

    if args.dataset == 'SCDv1-10':
        args.num_classes = 10
    elif args.dataset == 'FKD':
        args.num_classes = 18
    elif args.dataset == 'LibriSpeech_30':
        args.num_classes = 30


def get_dataset(args):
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
    #
    # print(clean_train_loader.dataset)  # 绑定的数据集
    # print(clean_train_loader.batch_size)
    # print(clean_train_loader.shuffle if hasattr(clean_train_loader, 'shuffle') else "no shuffle attr")
    # print(clean_train_loader.num_workers)
    # print(clean_train_loader.pin_memory)

    if args.attack == 'NoAttack':
        return clean_train_set, clean_test_set, clean_train_set, clean_test_set,
    else:
        return clean_train_set, clean_test_set, bd_train_set, bd_test_set


def metric(model, device, clean_test_loader, bd_test_loader, criterion):
    model.eval()
    # 测试干净测试集
    clean_correct = 0
    clean_total = 0
    asr_correct = 0
    ra_correct = 0
    poison_total = 0
    clean_running_loss = 0.0
    bd_running_loss = 0.0
    with torch.no_grad():
        for batch_idx, sample in enumerate(clean_test_loader):
            inputs = sample['mfcc'].to(device)
            labels = sample['label'].to(device)

            outputs = model(inputs)
            clean_loss = criterion(outputs, labels)
            _, predicted = torch.max(outputs.data, 1)
            clean_total += labels.size(0)
            clean_correct += (predicted == labels).sum().item()
            clean_running_loss += clean_loss.item()

        for batch_idx, sample in enumerate(bd_test_loader):
            inputs = sample['mfcc'].to(device)
            # if rnn:
            #     inputs = inputs.squeeze(1)
            #     inputs = inputs.float()
            labels = sample['label'].to(device)
            indicators = sample['poison_indicator'].to(device)

            outputs = model(inputs)
            bd_loss = criterion(outputs, labels)
            _, predicted = torch.max(outputs.data, 1)
            bd_running_loss += bd_loss.item()
            for i in range(len(indicators)):
                if indicators[i] == 1:
                    poison_total += 1
                    if predicted[i] == labels[i]:
                        asr_correct += 1
        test_clean_acc = 100 * clean_correct / clean_total
        if poison_total != 0:
            test_asr = 100 * asr_correct / poison_total
        else:
            test_asr = 0
        clean_test_loss = clean_running_loss / len(clean_test_loader)
        bd_test_loss = bd_running_loss / len(bd_test_loader)

    return test_clean_acc, test_asr, clean_test_loss, bd_test_loss, clean_correct, clean_total, asr_correct, poison_total


def eval_model(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # model = load_model(args=args)
    # model.state_dict(torch.load(f'{args.load_log_path}checkpoint.pt', map_location=device))
    model = torch.load(f'{args.load_log_path}checkpoint.pt', map_location=device)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    fix_random()


    clean_train_wav, clean_test_wav, clean_train_mfcc, clean_test_mfcc, clean_train_label, clean_test_label = load_clean_data(
        args=args)
    # clean_test_wav = torch.tensor(clean_test_wav)
    # clean_test_label = torch.tensor(clean_test_label)

    visual_mfcc_path = f'visualization/mfcc_{args.attack}'
    os.makedirs(visual_mfcc_path, exist_ok=True)

    visual_log_mel_path = f'visualization/log_mel_{args.attack}'
    os.makedirs(visual_log_mel_path, exist_ok=True)

    if args.attack in ['jingleback', 'flowmur', 'daba', 'speedmaster', 'tiba']:
        if args.attack == 'jingleback':
            boards = get_boards()
            board = boards[args.style]
        for i, (wav, label) in enumerate(zip(clean_test_wav, clean_test_label)):
            if i < 100:
                if args.attack == 'jingleback':
                    bd_wav = poison_style(wav, board=board)
                elif args.attack == 'flowmur':
                    wav = torch.tensor(wav)
                    Snr_DB = 30
                    products_path = f'./backdoor_products/{args.result}/{args.attack}'
                    flowmur_trigger_path = f'{products_path}/trigger_{args.dataset}_{args.model}.npy'
                    trigger = np.load(flowmur_trigger_path)
                    trigger = torch.tensor(trigger).to(torch.float32)
                    trigger_rms = torch.linalg.norm(trigger.clone(), dim=1)
                    wav_rms = torch.linalg.norm(torch.tensor(wav).clone(), dim=1)
                    scale = torch.sqrt(torch.pow(wav_rms, 2) / torch.pow(trigger_rms, 2) * (10 ** (-Snr_DB / 10)))
                    position = random.randint(0, wav.shape[1] - trigger.shape[1])
                    befo_tr = wav[0, :position]
                    in_tr = wav[0, position:position + trigger.shape[1]] + scale * trigger[0]
                    af_tr = wav[0, position + trigger.shape[1]:]
                    bd_wav = torch.cat([befo_tr, in_tr, af_tr]).unsqueeze(0)
                wav = torch.tensor(wav).unsqueeze(0).to(device)
                bd_wav = torch.tensor(bd_wav).unsqueeze(0).to(device)
                clean_mel = Log_Mel(wav, args)
                bd_mel = Log_Mel(bd_wav, args)
                clean_mfcc = MFCC(wav, args)
                bd_mfcc = MFCC(bd_wav, args)
                print(f"|--- wav的形状是：{wav.shape}")
                print(f"|--- mfcc的形状是：{clean_mfcc.shape}")

                plot_tensor2mfcc(clean_mfcc, args.sample_rate, args.hop_length, title=None,
                                 save_path=f'{visual_log_mel_path}/mfcc_idx{i}_label{label.item()}_clean.png')
                plot_tensor2mfcc(bd_mfcc, args.sample_rate, args.hop_length, title=None,
                                 save_path=f'{visual_log_mel_path}/mfcc_idx{i}_label{label.item()}_bd.png')

                save_logmel_from_tensor(
                    waveform=wav,  # 你的 Tensor，不要再 torch.tensor(wav)
                    save_path=f"{visual_log_mel_path}/mel_idx{i}_label{label.item()}_clean.png",
                    sr=args.sample_rate,
                    n_fft=args.n_fft,
                    hop_length=args.hop_length,
                    n_mels=128,
                    top_db=80,
                )

                save_logmel_from_tensor(
                    waveform=bd_wav,  # 你的 Tensor，不要再 torch.tensor(wav)
                    save_path=f"{visual_log_mel_path}/mel_idx{i}_label{label.item()}_bd.png",
                    sr=args.sample_rate,
                    n_fft=args.n_fft,
                    hop_length=args.hop_length,
                    n_mels=128,
                    top_db=80,
                )


if __name__ == "__main__":
    args = parse_arguments()
    setting_args(args)
    print(f'|----------- Attack : {args.attack}----------')
    for arg, value in args.__dict__.items():
        print(f"{arg}: {value}")
    print(f'|--------------------------------------------')
    # 创建目录（如果不存在）
    os.makedirs(args.log_path, exist_ok=True)
    eval_model(args)
