import os
import numpy as np
import torch
# --- 在代码最开始调用 ---
import argparse
import copy
import os
import random
from contextlib import contextmanager

import torch
from torch.nn.utils import parameters_to_vector
from torch.utils.tensorboard import SummaryWriter

from backdoor_tools.generatorfl import WaveUNetGenerator
from terminal.client import Client
from terminal.clientgenerator import ClientGenrator
from terminal.clienttiba import ClientTIBA
from terminal.clienttibasplit import ClientTIBASplit
from terminal.server import Server
from tools.get_models import load_model
from tools.learning_rate import get_lr_cosine_annealing
from tools.prepare_dataset import get_dataset, get_data_indicates

import random


def seed_everything(seed=42):
    # 1. 设置 Python 自身的随机种子
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed) # 禁止 hash 随机化

    # 2. 设置 NumPy 的随机种子
    np.random.seed(seed)

    # 3. 设置 PyTorch CPU 的随机种子
    torch.manual_seed(seed)

    # 4. 设置 PyTorch GPU 的随机种子
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # 如果使用多 GPU

    # 5. 控制 CuDNN (NVIDIA 加速库) 的随机性
    # 这一步非常关键！默认情况下 CuDNN 会寻找最快的算法，这通常是不确定的
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"Global seed set to {seed}")

seed_everything(2048)



@contextmanager
def realtime_writer(log_dir):
    writer = SummaryWriter(log_dir=log_dir)
    try:
        yield writer
    finally:
        writer.flush()
        writer.close()


def parse_arguments():
    parser = argparse.ArgumentParser(description='Parse Python runtime arguments')
    parser.add_argument('--model', type=str, default='smallcnn', help='Model used for training')
    parser.add_argument('--dataset', type=str, default='SCDv1-10', help='Dataset used for training')
    parser.add_argument('--learning_rate', type=float, default=0.01, help="The learning rate")
    parser.add_argument('--learning_rate_ge', type=float, default=0.001, help="The learning rate")

    parser.add_argument('--batch_size', type=int, default=256, help="Number of data in one batch")
    parser.add_argument('--num_classes', type=int, default=10, help="Number of classes")
    parser.add_argument('--num_epochs', type=int, default=100, help="Number of epochs for training")
    parser.add_argument('--patience', type=int, default=99999, help="Patience for early stopping")
    parser.add_argument('--normalize', action='store_true', help="normalize data ot not")
    ###############################################################################################
    ### Federated Learning Setting
    parser.add_argument('--sample_client', type=int, default=10, help="")

    parser.add_argument('--n_clients', type=int, default=20, help="")
    parser.add_argument('--n_malicious', type=int, default=4, help="")
    parser.add_argument('--learning_rate_bd', type=float, default=0.01, help="The learning rate")

    parser.add_argument('--local_epochs', type=int, default=5, help="")
    parser.add_argument('--local_epochs_bd', type=int, default=5, help="")
    parser.add_argument('--start_ba_epoch', type=int, default=-1, help="")
    parser.add_argument('--end_ba_epoch', type=int, default=100000, help="")

    parser.add_argument('--aggregate_rate', type=float, default=1, help="")

    parser.add_argument('--iid', action='store_true', help="")
    parser.add_argument('--dirichlet_alpha', type=float, default=0.5, help='set dirichlet_alpha or not')
    parser.add_argument('--poisoning_rate_client', type=float, default=0.1, help="The rate of data poisoned")

    ###############################################################################################
    ### audio parameters ###
    parser.add_argument('--sample_rate', type=int, default=16000, help='Sample rate parameter')
    parser.add_argument('--n_mfcc', type=int, default=40, help='n_mfcc parameter')
    parser.add_argument('--n_fft', type=int, default=400, help='n_fft parameter')
    parser.add_argument('--hop_length', type=int, default=160, help='hop_length parameter')
    parser.add_argument('--n_mels', type=int, default=40, help='n_mels parameter')

    ###############################################################################################
    ### logging parameters ###
    parser.add_argument('--record', type=str, default='recordFL', help="")  #
    parser.add_argument('--result', type=str, default='testFL',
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
    parser.add_argument('--defense', type=str, default='fedavg', help="The defense Mehtod")  # ultrasonic01

    ####### adversarial perturbation setting  ####
    parser.add_argument('--adv_alpha', type=float, default=0.025, help="The rate of data poisoned")
    parser.add_argument('--adv_num_iterations', type=int, default=500, help="The rate of data poisoned")

    ####### alignins
    parser.add_argument("--sparsity", type=float, default=0.3)
    parser.add_argument("--lambda_s", type=float, default=1.0)
    parser.add_argument("--lambda_c", type=float, default=1.0)

    ###### RLR
    parser.add_argument('--theta', type=int, default=6, help='rlr threshold')


    ###############################################################################################
    ####### poison setting  ####
    parser.add_argument('--attack', type=str, default=None, help="The defense Mehtod")  # ultrasonic01
    parser.add_argument('--poisoning_rate', type=float, default=1, help="The rate of data poisoned")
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

    ### DEBUG ###
    parser.add_argument('--debug', action='store_true', help="debug or not")
    parser.add_argument('--visual', action='store_true', help="visual or not")

    args = parser.parse_args()

    return args


def setting_args(args):
    # record 存储repo root
    # result 存储实验结果，[baseline, main, poison ratio, abalation experiemtns]
    log_path = f"{args.record}/{args.result}/"
    if args.attack == 'NoAttack':
        log_path += f"{args.dataset}_{args.model}_{args.attack}/"
    elif args.attack == 'ultrasonic':
        log_path += f"{args.dataset}_{args.model}_{args.attack}_pr{args.poisoning_rate}_triggersize{args.trigger_size}_pos{args.trigger_pos}_cont{args.trigger_cont}/"
    elif args.attack in ['jingleback', 'flowmur']:
        log_path += f"{args.dataset}_{args.model}_{args.attack}_pr{args.poisoning_rate}/"
    elif args.attack == 'daba':
        log_path += f"{args.dataset}_{args.model}_{args.attack}_pr{args.poisoning_rate}_triggermode{args.trigger_selection_mode}/"
    elif args.attack == 'lowquality':
        log_path += f"{args.dataset}_{args.model}_{args.attack}_{args.method}_pr{args.poisoning_rate}/"
        if args.method == 'downsample' or args.method.startswith("interp_"):
            log_path += f"{args.dataset}_{args.model}_{args.attack}_{args.method}_dsr_{args.d_sample_rate}_pr{args.poisoning_rate}/"
    elif args.attack == 'speedmaster':
        log_path += f"{args.dataset}_{args.model}_{args.attack}_pr{args.poisoning_rate}_speed{args.speed}/"
    elif args.attack == 'generatorfl':
        log_path += f"{args.dataset}_{args.model}_{args.attack}_pr{args.poisoning_rate}/"
    elif args.attack == 'tiba':
        log_path += f"{args.dataset}_{args.model}_{args.attack}_pr{args.poisoning_rate}_method{args.method}_cr{args.compress_ratio}_dr{args.d_sample_rate}/"
    elif args.attack == 'tibafl':
        log_path += f"{args.dataset}_{args.model}_{args.attack}_pr{args.poisoning_rate}_method{args.method}_cr{args.compress_ratio}_dr{args.d_sample_rate}/"
    elif args.attack == 'tibasplitfl':
        log_path += f"{args.dataset}_{args.model}_{args.attack}_pr{args.poisoning_rate}_method{args.method}_cr{args.compress_ratio}_dr{args.d_sample_rate}/"
    else:
        raise ValueError(f"Unknown attack method: {args.attack}")
    if args.iid:
        log_path += f'iid{args.iid}_alpha{args.dirichlet_alpha}_de{args.defense}_nc{args.n_clients}_bc{args.n_malicious}_tl{args.target_label}_le{args.local_epochs}_be{args.local_epochs_bd}_lr{args.learning_rate}_blr{args.learning_rate_bd}_ar{args.aggregate_rate}'
    else:
        log_path += f'iid{args.iid}_alpha{args.dirichlet_alpha}_de{args.defense}sc{args.sample_client}_nc{args.n_clients}_bc{args.n_malicious}_tl{args.target_label}_le{args.local_epochs}_be{args.local_epochs_bd}_lr{args.learning_rate}_blr{args.learning_rate_bd}_alr{args.aggregate_rate}'

    log_path += f'_pr{args.poisoning_rate}_nclients{args.n_clients}_n_malicious{args.n_malicious}/'
    args.log_path = log_path

    args.sample_rate_pois = args.sample_rate

    if args.dataset == 'SCDv1-10':
        args.num_classes = 10
    elif args.dataset == 'FKD':
        args.num_classes = 18
    elif args.dataset == 'LibriSpeech_30':
        args.num_classes = 30


def main():
    #####################################################################
    ####                         初始化参数                            ####
    #####################################################################
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args = parse_arguments()
    print(f"|------------------------------------------------------")
    print(f"|---args.debug: {args.debug}")
    print(f"|------------------------------------------------------")
    setting_args(args)
    writer = SummaryWriter(log_dir=args.log_path)
    args.device = device
    print(f'|----------- Attack : {args.attack}----------')
    CONFIG_INFO = ''
    args.config_info = CONFIG_INFO
    for arg, value in args.__dict__.items():
        print(f"｜---{arg}: {value}")
        args.config_info += f"|--- {arg}: {value}\n"
    print(f'|--------------------------------------------')
    if args.dataset == 'scd_10':
        args.num_classes = 10
    elif args.dataset == 'fkd':
        args.num_classes = 18
    elif args.dataset == 'librispeech_30':
        args.num_classes = 30


    # 创建目录（如果不存在）
    os.makedirs(args.log_path, exist_ok=True)



    #####################################################################
    ####                  初始化数据、模型、客户段                       ####
    #####################################################################
    # 定义初始学习率
    # initial_lr_model = args.learning_rate  # 例如 0.01
    # initial_lr_gen = args.learning_rate_ge  # 生成器初始 LR (建议添加到 args 里)


    total_rounds = args.num_epochs
    current_lr = args.learning_rate  # 当前学习率变量
    milestones = [150, 250]  # 在这两轮进行衰减
    gamma = 0.1  # 衰减系数 (乘以0.1)

    train_set, test_set = get_dataset(args)
    dataset_slices = get_data_indicates(args, train_set)

    model = load_model(args=args)
    model.to(device)
    for i, (name, param) in enumerate(model.named_parameters()):
        print(name, param.shape)
    if args.attack in ['generatorfl']:
        global_generator = WaveUNetGenerator().to(device)
    else:
        global_generator = None

    clients = []
    for id in range(args.n_clients):
        if id < args.n_malicious and args.attack == 'tibafl':
            client = ClientTIBA(args, id, dataset_slices[id], test_set)
        elif id < args.n_malicious and args.attack == 'tibasplitfl':
            client = ClientTIBASplit(args, id, dataset_slices[id], test_set)
        elif id < args.n_malicious and args.attack == 'generatorfl':
            client = ClientGenrator(args, id, dataset_slices[id], test_set, global_generator)
        else:
            client = Client(args, id, dataset_slices[id], test_set)
        clients.append(client)
    server = Server(args, train_set, test_set)

    #####################################################################
    ####                         训练模型                              ####
    #####################################################################
    # mal_ids = sorted(random.sample(range(args.n_clients), args.n_malicious))
    mal_ids = sorted(list(range(args.n_clients)[:args.n_malicious]))
    results = {'ACC': [], 'ASR': [], 'LOSS': [], 'BD_LOSS': [], 'INFO': ''}
    for e in range(args.num_epochs):
        if e in milestones:
            current_lr = current_lr * gamma
            args.learning_rate = current_lr
            args.learning_rate_ge = current_lr
            print(f"--- [Scheduler] Round {e}: LR decayed to {current_lr:.6f} ---")
        # =================================================

        print(f"|--- malicious client ids: {mal_ids}")
        candidates_id = random.sample(range(len(clients)), args.sample_client)
        pre_epoch_global_weight = copy.deepcopy(model.state_dict())
        global_generator_weight = copy.deepcopy(global_generator.state_dict()) if global_generator is not None else None
        local_weights = []
        local_generators = []

        print(f"|--- candidates_id is {sorted(candidates_id)}")
        candidates_id = sorted(candidates_id)
        for i, id in enumerate(candidates_id):
            client = clients[id]
            model.load_state_dict(copy.deepcopy(pre_epoch_global_weight))
            if len(client.train_dataset) == 0:
                continue

            malicious_idx = [] if e < args.start_ba_epoch or args.end_ba_epoch < e else mal_ids

            if id not in malicious_idx:
                print(f"client {id} is benign, Training")
                client.local_train(model, e)
            else:
                print(f"client {id} is malicious, Training")
                if args.attack == 'generatorfl':
                    client.generator.load_state_dict(global_generator_weight)
                    client.local_train_bd(model, e)
                    local_generators.append(copy.deepcopy(client.generator.state_dict()))
                else:
                    client.local_train_bd(model, e)
            if args.debug:
                identity = 'benign' if id not in mal_ids else 'malicious'
                client_clean_loss, clinet_bd_loss, client_acc, clinet_asr, clinet_info = server.metric(model, e,
                                                                                                       terminal='client',
                                                                                                       id=id,
                                                                                                       identity=identity)
                writer.add_scalar(f"Clinet_Test/id{id}_acc", client_acc, e)
                writer.add_scalar(f"Clinet_Test/id{id}_asr", clinet_asr, e)
                writer.add_scalar(f"Clinet_Test/id{id}loss", client_clean_loss, e)
                writer.add_scalar(f"Clinet_Test/id{id}_bd_loss", clinet_bd_loss, e)


            local_weights.append(copy.deepcopy(model.state_dict()))

            # flat_global_model = parameters_to_vector(
            #     [pre_epoch_global_weight[name] for name in pre_epoch_global_weight]).detach()
            # vector_param = parameters_to_vector(
            #     [local_weights[i][name] for name in local_weights[i]]).detach()
            # print(i, vector_param-flat_global_model, torch.norm(vector_param - flat_global_model, p=2).item())

        global_weights = server.average_weights(args, candidates_id, local_weights, pre_epoch_global_weight, AGG=args.defense)
        model.load_state_dict(global_weights)

        if args.attack in ['generatorfl'] and len(local_generators) > 1:
            global_generator_weight = server.collusion_agg(args, local_generators, global_generator_weight)
            global_generator.load_state_dict(global_generator_weight)

        #####################################################################
        ####                         评估模型                              ####
        #####################################################################
        loss, bd_loss, acc, asr, info = server.metric(model, e, generator=global_generator)
        results['ACC'].append(acc)
        results['ASR'].append(asr)
        results['LOSS'].append(loss)
        results['BD_LOSS'].append(bd_loss)
        results['INFO'] += info + '\n'

        writer.add_scalar("Test/ACC", results['ACC'][e], e)
        writer.add_scalar("Test/ASR", results['ASR'][e], e)
        writer.add_scalar("Test/LOSS", results['LOSS'][e], e)
        writer.add_scalar("Test/BD_LOSS", results['BD_LOSS'][e], e)
        writer.flush()

    print(f"|--- log saved in : {args.log_path}")
    # 新增：保存 INFO 为 txt 文件
    info_file_path = os.path.join(args.log_path, "info.txt")
    with open(info_file_path, 'w') as f:
        f.write(results['INFO'])

    # 新增：保存 INFO 为 txt 文件
    config_info_file_path = os.path.join(args.log_path, "cofnig_info.txt")
    with open(config_info_file_path, 'w') as f:
        f.write(args.config_info)

    ckpt = {
        'args': args,
        'results': results,
        'model_weights': model.state_dict(),
        'trigger': None
    }
    torch.save(ckpt, os.path.join(args.log_path, 'ckpt.pth'))
    print(f"|--- 模型存储在{args.log_path}/ckpt.pth'")


if __name__ == "__main__":
    main()
