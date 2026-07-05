
import os
import random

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

def prepare_attack_flowmurfl(args,
                           clean_train_wav,
                           clean_test_wav,
                           clean_train_mfcc,
                           clean_test_mfcc,
                           clean_train_label,
                           clean_test_label):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    products_path = f'./backdoor_products/{args.result}/{args.attack}'
    os.makedirs(products_path, exist_ok=True)
    poisoned_data_path = os.path.join(products_path, f"{args.dataset}_{args.model}_tl{str(args.target_label)}_pr{str(args.poisoning_rate)}/")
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
    ### train benign model
    flowmur_benign_model_path = f'{products_path}/benign_model_{args.dataset}_{args.model}.pt'
    if not os.path.exists(flowmur_benign_model_path) and args.loading_prepare_data_backdoor:
        pass
    print(f"|---------------------- train benign model for FlowMur attack -----------------------")
    print(f"|---loading benign model in {flowmur_benign_model_path}")
    print(f"|------------------------------------------------------------------------------------")

    ### generate trigger and load
    flowmur_trigger_path = f'{products_path}/trigger_{args.dataset}_{args.model}.npy'
    if not os.path.exists(flowmur_trigger_path):
        pass
    print(f"------------- load trigger for FlowMur attack ---------------------------------------")
    print(f"|---loading trigger in {flowmur_trigger_path}")
    print(f"|------------------------------------------------------------------------------------")
    ###########
    clean_train_label = torch.tensor(clean_train_label)
    clean_test_label = torch.tensor(clean_test_label)
    clean_train_wav = torch.tensor(clean_train_wav)
    clean_test_wav = torch.tensor(clean_test_wav)
    ori_train_label = clean_train_label.clone()
    ori_test_label = clean_test_label.clone()

    # target_label_index = torch.where(clean_train_label == args.target_label)[0]
    # poison_num = int(target_label_index.shape[0] * args.poisoning_rate)
    # print("|--- Poison Num is :", poison_num)
    # poison_index = target_label_index[torch.randperm(len(target_label_index))[:poison_num]]
    # poison_index_train = torch.zeros(len(clean_train_label), dtype=torch.long)
    # poison_index_train[poison_index] = 1

    poison_index_train = torch.zeros(len(clean_train_label), dtype=torch.long)
    poison_index_test = torch.zeros(len(clean_test_label), dtype=torch.long)

    bd_train_wavform = clean_train_wav.clone()
    bd_train_label = clean_train_label.clone()

    bd_train_mfcc = MFCC(clean_train_wav, args).permute(0, 1, 3, 2).to(device)
    bd_test_waveform = clean_test_wav.clone().to(torch.float32)
    bd_test_label = clean_test_label.clone()


    bd_test_mfcc = MFCC(bd_test_waveform, args).permute(0, 1, 3, 2).to(device)
    if args.save_prepare_data_backdoor:
        if not os.path.exists(poisoned_data_path):
            os.makedirs(poisoned_data_path)
        np.save(poisoned_data_path + "bd_train_wav.npy", np.array(bd_train_wavform.cpu()))
        np.save(poisoned_data_path + "bd_test_wav.npy", np.array(bd_test_waveform.cpu()))
        np.save(poisoned_data_path + "bd_train_mfcc.npy", np.array(bd_train_mfcc.cpu()))
        np.save(poisoned_data_path + "bd_test_mfcc.npy", np.array(bd_test_mfcc.cpu()))
        np.save(poisoned_data_path + "bd_train_label.npy", np.array(bd_train_label.cpu()))
        np.save(poisoned_data_path + "bd_test_label.npy", np.array(bd_test_label.cpu()))
        np.save(poisoned_data_path + "poison_index_train.npy", np.array(poison_index_train.cpu()))
        np.save(poisoned_data_path + "poison_index_test.npy", np.array(poison_index_test.cpu()))
        np.save(poisoned_data_path + "ori_train_label.npy", np.array(ori_train_label.cpu()))
        np.save(poisoned_data_path + "ori_test_label.npy", np.array(ori_test_label.cpu()))
    #########################################################################################################
    return bd_train_wavform, bd_test_waveform, bd_train_mfcc, bd_test_mfcc, bd_train_label, bd_test_label, poison_index_train, poison_index_test, ori_train_label, ori_test_label

def prepare_attack_flowmurfl_again(args,
                           clean_train_wav,
                           clean_test_wav,
                           clean_train_mfcc,
                           clean_test_mfcc,
                           clean_train_label,
                           clean_test_label):
    pass



def prepare_attack_flowmurfl_(args,
                           clean_train_wav,
                           clean_test_wav,
                           clean_train_mfcc,
                           clean_test_mfcc,
                           clean_train_label,
                           clean_test_label):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    products_path = f'./backdoor_products/{args.result}/{args.attack}'
    os.makedirs(products_path, exist_ok=True)
    poisoned_data_path = os.path.join(products_path, f"{args.dataset}_{args.model}_tl{str(args.target_label)}_pr{str(args.poisoning_rate)}/")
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
    ### train benign model
    flowmur_benign_model_path = f'{products_path}/benign_model_{args.dataset}_{args.model}.pt'
    if not os.path.exists(flowmur_benign_model_path) and args.loading_prepare_data_backdoor:
        benign_model = train_benign_model(args, clean_train_wav, clean_test_wav, clean_train_mfcc, clean_test_mfcc,
                                          clean_train_label,
                                          clean_test_label, flowmur_benign_model_path)
        torch.save(benign_model, flowmur_benign_model_path)
    benign_model = torch.load(flowmur_benign_model_path)
    print(f"|---------------------- train benign model for FlowMur attack -----------------------")
    print(f"|---loading benign model in {flowmur_benign_model_path}")
    print(f"|------------------------------------------------------------------------------------")
    #########################################################################################################
    ### generate trigger and load
    flowmur_trigger_path = f'{products_path}/trigger_{args.dataset}_{args.model}.npy'
    if not os.path.exists(flowmur_trigger_path):
        generate_trigger(args, clean_train_wav, benign_model, flowmur_trigger_path)
    trigger = np.load(flowmur_trigger_path)
    trigger = torch.tensor(trigger)
    print(f"------------- load trigger for FlowMur attack ---------------------------------------")
    print(f"|---loading trigger in {flowmur_trigger_path}")
    print(f"|------------------------------------------------------------------------------------")
    #########################################################################################################
    ### poisoned data
    clean_train_label = torch.tensor(clean_train_label)
    clean_test_label = torch.tensor(clean_test_label)
    clean_train_wav = torch.tensor(clean_train_wav)
    clean_test_wav = torch.tensor(clean_test_wav)
    ################## bd train dataset ##############################
    # ----------------- Train Poison Index -----------------
    ori_train_label = clean_train_label.clone()

    target_label_index = torch.where(clean_train_label == args.target_label)[0]
    poison_num = int(target_label_index.shape[0] * args.poisoning_rate)
    print("|--- Poison Num is :", poison_num)

    poison_index = target_label_index[torch.randperm(len(target_label_index))[:poison_num]]
    poison_index_train = torch.zeros(len(clean_train_label), dtype=torch.long)
    poison_index_train[poison_index] = 1

    trigger = trigger.to(torch.float32)
    trigger_rms = torch.linalg.norm(trigger.clone(), dim=1)
    print("|--- Trigger_rms is :", trigger_rms)
    Snr_DB = 30

    clean_train_wav = clean_train_wav.to(torch.float32)
    for i in poison_index:
        wav_rms = torch.linalg.norm(clean_train_wav[i].clone(), dim=1)
        scale = torch.sqrt(torch.pow(wav_rms, 2) / torch.pow(trigger_rms, 2) * (10 ** (-Snr_DB / 10)))
        position = random.randint(0, clean_train_wav.shape[2] - trigger.shape[1])
        befo_tr = clean_train_wav[i, 0, :position]
        in_tr = clean_train_wav[i, 0, position:position + trigger.shape[1]] + scale * trigger[0]
        af_tr = clean_train_wav[i, 0, position + trigger.shape[1]:]
        clean_train_wav[i] = torch.cat([befo_tr, in_tr, af_tr]).unsqueeze(0)

    clean_train_label = clean_train_label.to(device)
    bd_train_wavform = clean_train_wav.clone()
    bd_train_label = clean_train_label.clone()
    bd_train_mfcc = MFCC(clean_train_wav, args).permute(0, 1, 3, 2).to(device)

    # ----------------- Test Poison Index -----------------
    bd_test_waveform = clean_test_wav.clone().to(torch.float32)
    bd_test_label = clean_test_label.clone()
    ori_test_label = clean_test_label.clone()

    target_label_index_test = torch.where(bd_test_label == args.target_label)[0]
    print("|--- BD TestDataset of Target Label Index Shape:", target_label_index_test.shape)

    mask = torch.ones(len(bd_test_label), dtype=torch.bool)
    mask[target_label_index_test] = False
    bd_test_waveform = bd_test_waveform[mask]
    bd_test_label = bd_test_label[mask]
    bd_test_label = bd_test_label.fill_(args.target_label)  # 保留的样本都打上目标标签
    print("|--- BD TestDataset Waveform Shape:", bd_test_waveform.shape)

    poison_index_test = torch.zeros(len(clean_test_label), dtype=torch.long)
    poison_index_test[mask] = 1  # 给保留下来的样本打 1（即带毒）

    for i in range(bd_test_waveform.shape[0]):
        position = random.randint(0, bd_test_waveform.shape[2] - trigger.shape[1])
        befo_tr = bd_test_waveform[i, 0, :position] / 2
        in_tr = (bd_test_waveform[i, 0, position:position + trigger.shape[1]] + trigger[0]) / 2
        af_tr = bd_test_waveform[i, 0, position + trigger.shape[1]:] / 2
        bd_test_waveform[i] = torch.cat([befo_tr, in_tr, af_tr]).unsqueeze(0)

    bd_test_mfcc = MFCC(bd_test_waveform, args).permute(0, 1, 3, 2).to(device)

    #########################################################################################################
    ### save test dataset


    if args.save_prepare_data_backdoor:
        if not os.path.exists(poisoned_data_path):
            os.makedirs(poisoned_data_path)
        np.save(poisoned_data_path + "bd_train_wav.npy", np.array(bd_train_wavform.cpu()))
        np.save(poisoned_data_path + "bd_test_wav.npy", np.array(bd_test_waveform.cpu()))
        np.save(poisoned_data_path + "bd_train_mfcc.npy", np.array(bd_train_mfcc.cpu()))
        np.save(poisoned_data_path + "bd_test_mfcc.npy", np.array(bd_test_mfcc.cpu()))
        np.save(poisoned_data_path + "bd_train_label.npy", np.array(bd_train_label.cpu()))
        np.save(poisoned_data_path + "bd_test_label.npy", np.array(bd_test_label.cpu()))
        np.save(poisoned_data_path + "poison_index_train.npy", np.array(poison_index_train.cpu()))
        np.save(poisoned_data_path + "poison_index_test.npy", np.array(poison_index_test.cpu()))
        np.save(poisoned_data_path + "ori_train_label.npy", np.array(ori_train_label.cpu()))
        np.save(poisoned_data_path + "ori_test_label.npy", np.array(ori_test_label.cpu()))
    #########################################################################################################
    return bd_train_wavform, bd_test_waveform, bd_train_mfcc, bd_test_mfcc, bd_train_label, bd_test_label, poison_index_train, poison_index_test, ori_train_label, ori_test_label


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
            f'|--- Flowmur Benign Train:\n'
            f"|--- Epoch {epoch}: Train loss: {train_loss:.4f},\n"
            f"|------------------ Train acc: {train_mix_acc:.4f},\n"
            f"|------------------ {GREEN}Clean acc: {test_clean_acc:.4f}{RESET}"
        )
        print(INFO)
    return model


def generate_trigger(args, clean_train_wav, benign_model, flowmur_trigger_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for Trigger_Duration in [0.5]:
        Trigger_Length = int(Trigger_Duration * args.sample_rate)

        print(f"|--- clean_train_wav shape is :{clean_train_wav.shape}")
        index = random.sample(range(clean_train_wav.shape[0]), 5000)
        train_waveform_use = clean_train_wav[index]
        print(f"|--- train_waveform_use shape is :{train_waveform_use.shape}")
        train_waveform_use = torch.tensor(train_waveform_use)
        train_label = torch.tensor([args.target_label] * 5000).to(device)
        train_dataset = Data.TensorDataset(train_waveform_use.to(device), train_label.to(device))
        train_dataloader = Data.DataLoader(train_dataset, 256, shuffle=True)
        trigger = generate_trigger_func(args, benign_model, train_dataloader, Trigger_Length, flowmur_trigger_path)
        print(trigger.shape)
        print("|--- The trigger has been generated!")
        print(trigger)


def generate_trigger_func(args, benign_model, dataloader, Trigger_Length, flowmur_trigger_path):
    Snr_DB = 30

    def deploy_trigger_to_waveform(waveforms, trigger, device):
        waveforms_rms = torch.linalg.norm(waveforms, dim=2)
        trigger_rms = torch.linalg.norm(trigger.clone(), dim=1)
        scale = 10 ** (Snr_DB / 20) * (trigger_rms / waveforms_rms)
        new_waveforms = torch.tensor([]).to(device)
        for i, wav in enumerate(waveforms):
            position = random.randint(0, waveforms.shape[2] - trigger.shape[1])
            # position = 0
            befo_tr = scale[i] * wav[0][0:position] / (scale[i] + 1)
            in_tr = (scale[i] * wav[0][position:position + trigger.shape[1]] + trigger[0]) / (scale[i] + 1)
            af_tr = scale[i] * wav[0][position + trigger.shape[1]:] / (scale[i] + 1)
            new_wav = torch.cat([befo_tr, in_tr, af_tr]).unsqueeze(dim=0).unsqueeze(dim=0)
            new_waveforms = torch.cat((new_waveforms, new_wav), dim=0)
        return new_waveforms

    Trigger_Initial_Value = 0.1
    # origin 1000
    EPOCH = 200
    Epsilon = 0.2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for param in benign_model.parameters():
        param.requires_grad = False

    # 初始化触发器的值
    # trigger_initial = torch.tensor(-0.1+0.2*np.random.random((1,20000))).float().to(DEVICE)
    # trigger_initial = trigger_init.float().to(DEVICE)
    trigger_initial = torch.ones((1, Trigger_Length), device=device) * Trigger_Initial_Value
    #
    # trigger = torch.autograd.Variable(trigger_initial, requires_grad=True)
    # print("|--- initial trigger:", trigger)
    # criterion = torch.nn.CrossEntropyLoss()
    # # optimizer = torch.optim.Adam(params=[trigger], lr=Learning_Rate_Generate_Trigger)
    # optimizer = torch.optim.Adam(params=[trigger], lr=0.001)
    #
    # # early_stopping = EarlyStoppingTrigger(Patience_Generate_Trigger, verbose=True,path=path)
    # torch.backends.cudnn.enabled = False
    # for epoch in range(1, EPOCH + 1):
    #     print("|----- Epoch Trigger Generate ", epoch, " -----")
    #     loss = 0
    #     for waveforms, labels in dataloader:
    #         # print(waveforms.device)
    #         new_waveforms = deploy_trigger_to_waveform(waveforms, trigger, device)
    #         waveforms = torch.clamp(new_waveforms, -1, 1)
    #         # mfccs = mfcc_transform(waveforms).permute(0, 1, 3, 2).squeeze(dim=1)
    #         mfccs = MFCC(waveforms, args).permute(0, 1, 3, 2).squeeze(dim=1)
    #         # print(mfccs.shape)
    #         mfccs = mfccs.unsqueeze(1)
    #         pred = benign_model.forward(mfccs)
    #         trigger_now = trigger.data
    #         # loss = loss + criterion(pred,labels)+0.1*torch.norm((trigger-templete).float())+0.1*torch.norm(trigger_now)
    #         loss = loss + criterion(pred, labels)
    #         optimizer.zero_grad()
    #         loss.backward(retain_graph=True)
    #         optimizer.step()
    #         trigger.data = torch.clamp(trigger.data, -Epsilon, Epsilon)
    #
    #     trigger_save = trigger.cpu().clone()
    #     trigger_data = torch.autograd.Variable(trigger_save, requires_grad=False).numpy()
    # 初始化 trigger（确保 trigger_initial 已是 tensor 且在正确 device）
    trigger = torch.nn.Parameter(trigger_initial.clone().detach().to(device), requires_grad=True)
    print("|--- initial trigger:", trigger)

    # 损失函数与优化器
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam([trigger], lr=0.001)

    torch.backends.cudnn.enabled = False

    for epoch in range(1, EPOCH + 1):
        print(f"|----- Epoch Trigger Generate {epoch} -----")
        total_loss = 0
        for waveforms, labels in dataloader:
            new_waveforms = deploy_trigger_to_waveform(waveforms, trigger, device)
            waveforms = torch.clamp(new_waveforms, -1, 1)
            mfccs = MFCC(waveforms, args).permute(0, 1, 3, 2).squeeze(dim=1).unsqueeze(1)
            pred = benign_model(mfccs)
            loss = criterion(pred, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            # 触发器值限制在 [-Epsilon, Epsilon]
            with torch.no_grad():
                trigger.clamp_(-Epsilon, Epsilon)
            total_loss += loss.item()

        print(f"|--- Epoch {epoch}, total loss: {total_loss:.4f}")

        # 保存触发器数据
        trigger_data = trigger.detach().cpu().numpy()
        if epoch % 200 == 0:
            base, ext = os.path.splitext(flowmur_trigger_path)
            trigger_path_epoch = f"{base}_{epoch}{ext}"
            np.save(trigger_path_epoch, trigger_data)
            np.save(flowmur_trigger_path, trigger_data)
        print(f"|--- Add trigger pred loss is : {loss}")
        '''early_stopping(loss, trigger_data)
        # 若满足 early stopping 要求
        if early_stopping.early_stop:
            print("Early stopping")
            # 结束模型训练
            break'''
    print("|--- Last trigger:", trigger)
    # np.save(path, trigger_data)
    return torch.autograd.Variable(trigger, requires_grad=False)
