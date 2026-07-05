import copy
import io
import os
import random

import librosa
import numpy as np
import torch
from pydub import AudioSegment
from sklearn.model_selection import train_test_split
import torchaudio.transforms as T
from torch import nn, optim
import torch.utils.data as Data
from tqdm import tqdm

from tools.dataset import MFCC


from pedalboard import LadderFilter, PitchShift, Gain, Phaser
from pedalboard import Pedalboard, Chorus, Reverb, Distortion

AudioSegment.converter = "/usr/bin/ffmpeg"

def prepare_attack_tibatplitfl(args,
                          clean_train_wav,
                          clean_test_wav,
                          clean_train_mfcc,
                          clean_test_mfcc,
                          clean_train_label,
                          clean_test_label):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    products_path = f'./backdoor_products/{args.result}/{args.attack}'
    os.makedirs(products_path, exist_ok=True)
    poisoned_data_path = os.path.join(products_path,
                                      f"{args.dataset}_{args.model}_tl{str(args.target_label)}_pr{str(args.poisoning_rate)}_style{str(args.style)}/")
    if os.path.exists(poisoned_data_path + 'bd_train_wav.npy') and args.loading_prepare_data_backdoor:
        print('|--- Load Poisoned dataset.')
        bd_train_wav = torch.tensor(np.load(poisoned_data_path + "bd_train_wav.npy", allow_pickle=True)).to(device)
        bd_test_wav = torch.tensor(np.load(poisoned_data_path + "bd_test_wav.npy", allow_pickle=True)).to(device)
        bd_train_mfcc = torch.tensor(np.load(poisoned_data_path + "bd_train_mfcc.npy", allow_pickle=True)).to(device)
        bd_test_mfcc = torch.tensor(np.load(poisoned_data_path + "bd_test_mfcc.npy", allow_pickle=True)).to(device)
        bd_train_label = torch.tensor(np.load(poisoned_data_path + "bd_train_label.npy", allow_pickle=True)).to(device)
        bd_test_label = torch.tensor(np.load(poisoned_data_path + "bd_test_label.npy", allow_pickle=True)).to(device)
        poison_index_train = torch.tensor(np.load(poisoned_data_path + "poison_index_train.npy", allow_pickle=True)).to(
            device)
        poison_index_test = torch.tensor(np.load(poisoned_data_path + "poison_index_test.npy", allow_pickle=True)).to(
            device)
        ori_train_label = torch.tensor(np.load(poisoned_data_path + "ori_train_label.npy", allow_pickle=True)).to(
            device)
        ori_test_label = torch.tensor(np.load(poisoned_data_path + "ori_test_label.npy", allow_pickle=True)).to(device)


        bd_train_wave_step1 = torch.tensor(
            np.load(poisoned_data_path + "bd_train_wave_step1.npy", allow_pickle=True)).to(device)
        bd_train_wave_step2 = torch.tensor(
            np.load(poisoned_data_path + "bd_train_wave_step2.npy", allow_pickle=True)).to(device)
        bd_test_wave_step1 = torch.tensor(
            np.load(poisoned_data_path + "bd_test_wave_step1.npy", allow_pickle=True)).to(device)
        bd_test_wave_step2 = torch.tensor(
            np.load(poisoned_data_path + "bd_test_wave_step2.npy", allow_pickle=True)).to(device)

        bd_train_mfcc_step1 = torch.tensor(
            np.load(poisoned_data_path + "bd_train_mfcc_step1.npy", allow_pickle=True)).to(device)
        bd_train_mfcc_step2 = torch.tensor(
            np.load(poisoned_data_path + "bd_train_mfcc_step2.npy", allow_pickle=True)).to(device)
        bd_test_mfcc_step1 = torch.tensor(
            np.load(poisoned_data_path + "bd_test_mfcc_step1.npy", allow_pickle=True)).to(device)
        bd_test_mfcc_step2 = torch.tensor(
            np.load(poisoned_data_path + "bd_test_mfcc_step2.npy", allow_pickle=True)).to(device)

        print('|--- Poisoned Dataset loaded.')
        return bd_train_wav, bd_test_wav, bd_train_mfcc, bd_test_mfcc, bd_train_label, bd_test_label, poison_index_train, poison_index_test, ori_train_label, ori_test_label, \
            bd_train_wave_step1, bd_train_wave_step2, bd_test_wave_step1, bd_test_wave_step2, bd_train_mfcc_step1, bd_train_mfcc_step2, bd_test_mfcc_step1, bd_test_mfcc_step2


    elif os.path.exists(poisoned_data_path) and not args.loading_prepare_data_backdoor:
        print('|--- Poisoned dataset not loading it, need to prepare it again.')
    #########################################################################################################
    ### init
    clean_train_label = torch.tensor(clean_train_label)
    clean_test_label = torch.tensor(clean_test_label)
    #########################################################################################################
    boards = get_boards()
    board = boards[args.style]
    #########################################################################################################
    ### prepare train dataset
    ori_train_label = clean_train_label.clone()

    indices = list(range(0, len(clean_train_wav)))
    # poison_indices = random.sample(indices, int(len(clean_train_wav) * args.poisoning_rate))
    poison_indices = indices

    # clean_train_wav = torch.tensor(np.array(clean_train_wav))
    bd_train_waveform = clean_train_wav

    bd_train_label = clean_train_label.clone()
    poison_index_train = torch.zeros(len(clean_train_label), dtype=torch.long)
    print('|--- Train Dataset poisoning.')

    bd_train_wave_step1 = copy.deepcopy(bd_train_waveform)
    bd_train_wave_step2 = copy.deepcopy(bd_train_waveform)

    for index in tqdm(range(0, len(clean_train_wav))):
        if index in poison_indices:
            bd_train_waveform[index] = bd_train_waveform[index]
            bd_train_wave_step1[index] = poison_lqfl(bd_train_waveform[index], args=args)
            bd_train_wave_step2 [index] = bd_train_waveform[index]
            bd_train_label[index] = torch.tensor(args.target_label)
            poison_index_train[index] = 1
    bd_train_waveform = torch.tensor(np.array(bd_train_waveform)).to(device)
    bd_train_label = torch.tensor(np.array(bd_train_label)).to(device)

    bd_train_wave_step1 = torch.tensor(np.array(bd_train_wave_step1)).to(device)
    bd_train_wave_step2 = torch.tensor(np.array(bd_train_wave_step2)).to(device)

    bd_train_mfcc = MFCC(bd_train_waveform, args).permute(0, 1, 3, 2).to(device)
    bd_train_mfcc_step1 = MFCC(bd_train_wave_step1, args).permute(0, 1, 3, 2).to(device)
    bd_train_mfcc_step2 = MFCC(bd_train_wave_step2, args).permute(0, 1, 3, 2).to(device)
    print('|--- Train Dataset poisoned.')

    #########################################################################################################

    ### prepare test dataset
    ori_test_label = clean_test_label.clone()

    bd_test_waveform = clean_test_wav
    bd_test_waveform_step1 = copy.deepcopy(clean_test_wav)
    bd_test_waveform_step2 = copy.deepcopy(clean_test_wav)

    bd_test_label = torch.tensor(clean_test_label)
    target_label_index_test = torch.where(bd_test_label == args.target_label)[0]
    mask = torch.ones(len(bd_test_label), dtype=torch.bool)
    mask[target_label_index_test] = False
    # bd_test_waveform = bd_test_waveform[mask]
    # bd_test_label = bd_test_label[mask]
    bd_test_label = bd_test_label.fill_(args.target_label)  # 保留的样本都打上目标标签
    poison_index_test = torch.zeros(len(clean_test_label), dtype=torch.long)
    poison_index_test[mask] = 0  # 给保留下来的样本打 1（即带毒）

    for index in tqdm(range(0, len(bd_test_waveform))):
        bd_test_waveform[index] = bd_test_waveform[index]
        bd_test_waveform_step1[index] = poison_lqfl(bd_test_waveform[index], args=args)
        bd_test_waveform_step2[index] = bd_test_waveform[index]

    bd_test_waveform = torch.tensor(np.array(bd_test_waveform))
    bd_test_wave_step1 = torch.tensor(np.array(bd_test_waveform_step1)).to(device)
    bd_test_wave_step2 = torch.tensor(np.array(bd_test_waveform_step2)).to(device)

    bd_test_label = torch.tensor(np.array(bd_test_label)).to(device)
    bd_test_mfcc = MFCC(bd_test_waveform, args).permute(0, 1, 3, 2).to(device)
    bd_test_mfcc_step1 = MFCC(bd_test_wave_step1, args).permute(0, 1, 3, 2).to(device)
    bd_test_mfcc_step2 = MFCC(bd_test_wave_step2, args).permute(0, 1, 3, 2).to(device)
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

        np.save(poisoned_data_path + "bd_train_wave_step1.npy", np.array(bd_train_wave_step1.cpu()))
        np.save(poisoned_data_path + "bd_train_wave_step2.npy", np.array(bd_train_wave_step2.cpu()))
        np.save(poisoned_data_path + "bd_test_wave_step1.npy", np.array(bd_test_wave_step1.cpu()))
        np.save(poisoned_data_path + "bd_test_wave_step2.npy", np.array(bd_test_wave_step2.cpu()))

        np.save(poisoned_data_path + "bd_train_mfcc_step1.npy", np.array(bd_train_mfcc_step1.cpu()))
        np.save(poisoned_data_path + "bd_train_mfcc_step2.npy", np.array(bd_train_mfcc_step2.cpu()))
        np.save(poisoned_data_path + "bd_test_mfcc_step1.npy", np.array(bd_test_mfcc_step1.cpu()))
        np.save(poisoned_data_path + "bd_test_mfcc_step2.npy", np.array(bd_test_mfcc_step2.cpu()))
    #################################################################################################################
    return bd_train_waveform, bd_test_waveform, bd_train_mfcc, bd_test_mfcc, bd_train_label, bd_test_label, poison_index_train, poison_index_test, ori_train_label, ori_test_label, \
        bd_train_wave_step1, bd_train_wave_step2, bd_test_wave_step1, bd_test_wave_step2, bd_train_mfcc_step1, bd_train_mfcc_step2, bd_test_mfcc_step1, bd_test_mfcc_step2


def poison_lqfl(wav, args=None):
    """
    模拟压缩、下采样或插值。
    """
    sr = args.sample_rate
    method = args.method
    init_len = wav.shape[-1]
    if len(wav.shape) == 2:
        wav = wav.squeeze(0)

    # 🎯 插值分支：直接在numpy做
    if method.startswith("interp_"):
        # 先下采样到低采样率
        down_sr = args.d_sample_rate if args else 8000
        wav_down = librosa.resample(wav, orig_sr=sr, target_sr=down_sr)
        # 再上采样回原始采样率
        if method == "interp_linear":
            # Linear Interpolation
            x_old = np.linspace(0, 1, num=len(wav_down))
            x_new = np.linspace(0, 1, num=len(wav))
            wav_up = np.interp(x_new, x_old, wav_down)
        elif method == "interp_spline":
            # Cubic spline interpolation
            from scipy.interpolate import CubicSpline
            cs = CubicSpline(np.linspace(0, 1, len(wav_down)), wav_down)
            wav_up = cs(np.linspace(0, 1, len(wav)))
        elif method == "interp_resample_poly":
            # Polyphase resampling
            import scipy.signal
            factor = sr // down_sr
            wav_up = scipy.signal.resample_poly(wav_down, up=factor, down=1)
            # 如果不匹配长度，裁剪/填充
            if len(wav_up) > len(wav):
                wav_up = wav_up[:len(wav)]
            else:
                # 淡出补齐
                pad_len = len(wav) - len(wav_up)
                if pad_len > 0:
                    # 从 wav_up 的末尾取一段
                    tail = wav_up[-pad_len:]
                    # 创建淡出权重
                    fade = np.linspace(1.0, 0.0, pad_len)
                    tail_fade = tail * fade
                    # 拼接
                    wav_up = np.concatenate([wav_up, tail_fade])
        elif method == "interp_librosa":
            # librosa high-quality sinc interpolation
            wav_up = librosa.resample(wav_down, orig_sr=down_sr, target_sr=sr)
            if len(wav_up) > len(wav):
                wav_up = wav_up[:len(wav)]
            else:
                wav_up = np.pad(wav_up, (0, len(wav) - len(wav_up)))
        else:
            raise ValueError(f"Unsupported interp method: {method}")
        wav_up = wav_up.astype(np.float32)
        return wav_up[np.newaxis, :]

    # 🎯 其他分支：先封装AudioSegment
    int_wave = (wav * 32767).astype(np.int16)
    buffer = io.BytesIO()
    audio_seg = AudioSegment(
        int_wave.tobytes(),
        frame_rate=sr,
        sample_width=2,
        channels=1
    )

    compress_ratio = args.compress_ratio
    # compress_ratio = '16k'
    if method == "mp3":
        audio_seg.export(buffer, format="mp3", bitrate=compress_ratio)
    elif method == "opus":
        audio_seg.export(buffer, format="ogg", codec="libopus", bitrate=compress_ratio)
    elif method == "aac":
        audio_seg.export(buffer, format="adts", bitrate=compress_ratio)
    elif method == "ogg":
        audio_seg.export(buffer, format="ogg", codec="libvorbis", bitrate=compress_ratio)
    elif method == "amr":
        audio_seg = audio_seg.set_frame_rate(args.d_sample_rate)
        audio_seg.export(buffer, format="amr_nb")
    elif method == "downsample":
        downsample_ratio = args.d_sample_rate
        audio_seg = audio_seg.set_frame_rate(downsample_ratio)
        audio_seg.export(buffer, format="wav")
    else:
        raise ValueError(f"Unsupported method: {method}")

    buffer.seek(0)
    degraded = AudioSegment.from_file(buffer)
    if method in ["opus", "downsample"]:
        degraded = degraded.set_frame_rate(sr)
    degraded_samples = np.array(degraded.get_array_of_samples()).astype(np.float32)

    if args.normalize == 'True':
        # 归一化：把绝对最大值缩放到1.0
        max_abs = np.max(np.abs(degraded_samples))
        if max_abs > 0:
            degraded_samples = degraded_samples / max_abs
    else:
        degraded_samples /= 32767.0

    if method == "downsample":
        if degraded_samples.shape[0] < sr:
            degraded_samples = np.pad(degraded_samples, (0, sr - degraded_samples.shape[0]), mode="constant")
    if method in ["mp3", "mp3"]:
        if degraded_samples.shape[0] > init_len:
            degraded_samples = degraded_samples[:init_len]
    # print(degraded_samples)
    return degraded_samples[np.newaxis, :]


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
