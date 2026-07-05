import os

import torch
from torch.utils.data import Dataset
import torchaudio.transforms as T
import soundfile as sf


class CLBDDDataset(Dataset):
    def __init__(self, waveform=None, mfcc=None, label=None, bd_waveform=None, bd_mfcc=None, bd_label=None,
                 pois_index=None,
                 bd_waveform_step1=None, bd_waveform_step2=None, bd_mfcc_step1=None,
                 bd_mfcc_step2=None):
        self.mfcc_list = mfcc
        self.bd_mfcc_list = bd_mfcc
        self.label_list = label
        self.bd_label_list = bd_label
        self.poison_index = pois_index

        self.waveform = waveform
        self.bd_waveform = bd_waveform
        self.bd_waveform_step1 = bd_waveform_step1
        self.bd_waveform_step2 = bd_waveform_step2
        self.bd_mfcc_step1 = bd_mfcc_step1
        self.bd_mfcc_step2 = bd_mfcc_step2

    def __len__(self):
        return len(self.mfcc_list)

    def __getitem__(self, index):
        mfcc = self.mfcc_list[index]  # 获取对应索引的图片对象
        bd_mfcc = self.bd_mfcc_list[index]  # 获取对应索引的图片对象
        label = self.label_list[index]
        bd_label = self.bd_label_list[index]
        poison_index = self.poison_index[index]
        waveform = self.waveform[index]
        bd_waveform = self.bd_waveform[index]

        # poison_indicator = self.poison_index[index]
        if self.bd_mfcc_step1 is not None:
            bd_mfcc_step1 = self.bd_mfcc_step1[index]
            bd_mfcc_step2 = self.bd_mfcc_step2[index]
            bd_waveform_step1 = self.bd_waveform_step1[index]
            bd_waveform_step2 = self.bd_waveform_step2[index]
            sample = {
                'waveform': waveform,
                'bd_waveform': bd_waveform,
                'mfcc': mfcc,
                'bd_mfcc': bd_mfcc,
                'label': label,
                'bd_label': bd_label,
                'bd_waveform_step1': bd_waveform_step1,
                'bd_waveform_step2': bd_waveform_step2,
                'bd_mfcc_step1': bd_mfcc_step1,
                'bd_mfcc_step2': bd_mfcc_step2,
                'poison_idx': poison_index,
            }
        else:
            sample = {
                'waveform': waveform,
                'bd_waveform': bd_waveform,
                'mfcc': mfcc,
                'bd_mfcc': bd_mfcc,
                'label': label,
                'bd_label': bd_label,
                'poison_idx': poison_index,
            }
        return sample


class BDDataset(Dataset):
    def __init__(self, mfcc_list, label_list, poison_index, ori_label_list):
        self.mfcc_list = mfcc_list
        self.label_list = label_list
        self.poison_index = poison_index
        self.ori_label_list = ori_label_list

    def __len__(self):
        return len(self.mfcc_list)

    def __getitem__(self, index):
        mfcc = self.mfcc_list[index]  # 获取对应索引的图片对象
        label = self.label_list[index]
        poison_indicator = self.poison_index[index]
        ori_label = self.ori_label_list[index]
        sample = {
            'mfcc': mfcc,
            'label': label,
            'poison_indicator': poison_indicator,
            'ori_label': ori_label
        }

        return sample


def MFCC(waveform, args):
    device = waveform.device  # 自动获取输入 waveform 的设备（如 cpu 或 cuda）
    mfcc_transform = T.MFCC(
        sample_rate=args.sample_rate,
        n_mfcc=args.n_mfcc,
        melkwargs={
            "n_fft": args.n_fft,
            # "n_mels": args.n_mels,
            "hop_length": args.hop_length,
            "window_fn": lambda *args, **kwargs: torch.hann_window(*args, **kwargs).to(device),
        },
    ).to(device)
    return mfcc_transform(waveform)


def Log_Mel(waveform, args):
    device = waveform.device  # 自动获取输入 waveform 的设备（如 cpu 或 cuda）

    n_mels = args.n_mels
    mel_transform = T.MelSpectrogram(
        sample_rate=args.sample_rate,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        n_mels=n_mels,
        power=2.0,
        window_fn=lambda *a, **k: torch.hann_window(*a, **k).to(device),
    ).to(device)
    to_db = T.AmplitudeToDB(top_db=80).to(device)
    return to_db(mel_transform(waveform))


def visual_audio(args, wav, save_dir, audio_name):
    if isinstance(wav, torch.Tensor):
        wav = wav.cpu().numpy()
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    if args.dataset == 'scd_10' or args.dataset == 'fkd':
        out_path = os.path.join(save_dir, f"{audio_name}.wav")
        sf.write(
            out_path,
            wav.squeeze(),
            samplerate=args.sample_rate_pois,
            format="WAV",
            subtype="PCM_16"
        )

    if args.dataset == 'LibriSpeech_30':
        out_path = os.path.join(save_dir, f"{audio_name}.flac")
        sf.write(
            out_path,
            wav.squeeze(),
            samplerate=args.sample_rate_pois,
            format="FLAC"
        )
