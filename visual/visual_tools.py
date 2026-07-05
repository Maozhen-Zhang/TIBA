import os

import librosa
import scipy
import sys

import torch
import torchaudio
import torchaudio.transforms as T
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

from tools.dataset import visual_audio


# plot the figure of signal data
def save_or_show(save, file_name):
    if save:
        if file_name == None:
            file_name = 'tmp.png'
        fig = plt.gcf()
        fig.set_size_inches((25, 10), forward=False)
        fig.savefig(file_name, dpi=300)
    else:
        plt.show()
    plt.close()


def plot_fft(signal, sample_rate, save=False, f=None):
    """Plot the amplitude of the FFT of a signal"""
    data = signal[0]  # get the second dimension of signal, the first dimension is the number of channels, which is 1
    if isinstance(data, torch.Tensor):
        data = data.clone().detach().cpu()
    yf = scipy.fft.fft(data)
    period = 1 / sample_rate
    samples = len(yf)
    xf = np.linspace(0.0, 1 / (2.0 * period), len(data) // 2)
    plt.plot(xf / 1000, 2.0 / samples * np.abs(yf[:samples // 2]))
    plt.xlabel("Frequency (kHz)")
    plt.ylabel("FFT Magnitude")
    plt.title("FFT")
    save_or_show(save, f)


def plot_waveform(signal, sample_rate, save=False, f=None):
    """Plot waveform in the time domain."""
    data = signal[0]
    if isinstance(data, torch.Tensor):
        data = data.clone().detach().cpu().numpy()
    plt.figure(figsize=(14, 5))
    librosa.display.waveshow(y=np.array(data),
                             sr=sample_rate)  # the latest version of librosa changes waveplot to waveshow
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.title("Audio Waveform")
    save_or_show(save, f)


def compute_mfcc_torch(audio, sample_rate=16000, n_mfcc=13, n_fft=2048, hop_length=512, n_mels=128):
    # torchaudio.transforms.MFCC 需要输入 tensor 类型的音频
    mfcc_transform = torchaudio.transforms.MFCC(
        sample_rate=sample_rate,
        n_mfcc=n_mfcc,
        # melkwargs={"n_fft": 400, "hop_length": 160, "n_mels": 23, "center": False},
        melkwargs={"n_fft": n_fft, "hop_length": hop_length, "n_mels": n_mels, "center": False},

    )
    # 输入的 audio 应该是一个 1D tensor（[sample_count]）
    audio_tensor = torch.tensor(audio) if isinstance(audio, list) else audio
    mfcc = mfcc_transform(audio_tensor)
    return mfcc


def plot_mfccs(signal, sample_rate, n_mfcc, n_fft, hop_length, n_mels, save=False, f=None):
    """Plot the mfccs spectrogram."""
    data = signal[0]

    # mfccs = librosa.feature.mfcc(y=data, sr=sample_rate, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length)
    mfccs = compute_mfcc_torch(torch.tensor(data).clone().detach().cpu(), sample_rate=sample_rate, n_mfcc=n_mfcc,
                               n_fft=n_fft, n_mels=n_mels,
                               hop_length=hop_length).numpy()
    librosa.display.specshow(mfccs, x_axis='time')
    plt.colorbar()
    plt.title('MFCC')
    plt.tight_layout()
    save_or_show(save, f)


def plot_logmel(signal, sample_rate, n_fft, hop_length, n_mels, save=False, f=None):
    """Plot the log-mel spectrogram."""
    # signal 是一个音频波形，假设 signal 是一个 1D tensor（即音频信号）

    # 使用 torchaudio 的 MelSpectrogram 转换器
    data = signal[0]
    if isinstance(data, np.ndarray):
        data = torch.tensor(data)
    if isinstance(data, torch.Tensor):
        data = data.clone().detach().cpu()
    mel_transform = T.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        center=False
    )

    # 计算 Mel-spectrogram
    mel_spec = mel_transform(data)  # signal 是输入的音频波形

    # 对 Mel-spectrogram 进行对数变换，得到 log-mel spectrogram
    log_mel_spec = torch.log(mel_spec + 1e-6)  # 加上一个小常数避免对数为负无穷

    # 转换为 NumPy 数组以便绘制
    log_mel_spec = log_mel_spec.numpy()

    # 使用 librosa.display.specshow 来绘制 log-mel spectrogram
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(log_mel_spec, x_axis='time', y_axis='mel', sr=sample_rate)
    plt.colorbar(format='%+2.0f dB')
    plt.title('Log-Mel Spectrogram')
    plt.tight_layout()

    # 保存或显示图像
    if save:
        plt.savefig(f)
    else:
        plt.show()


def plot_tensor2mfcc(mfcc_tensor, sr, hop_length, title=None, save_path=None):
    """
    mfcc_tensor: 形状可为 [B, 1, n_mfcc, T] 或 [B, n_mfcc, T] 或 [n_mfcc, T]
    sr:          采样率 (e.g., 16000)
    hop_length:  帧移 (e.g., 160)
    """
    # 1) 取出单条样本并转成 [n_mfcc, T]
    x = mfcc_tensor.detach().float().cpu()
    if x.dim() == 4:  # [B, 1, n_mfcc, T]
        x = x[0, 0]  # -> [n_mfcc, T]
    elif x.dim() == 3:  # [B, n_mfcc, T]
        x = x[0]  # -> [n_mfcc, T]
    elif x.dim() == 2:  # [n_mfcc, T]
        pass
    else:
        raise ValueError(f"Unexpected MFCC shape: {tuple(x.shape)}")

    mfcc = x.numpy()

    # 2) 可选：简单归一化到 [0,1]，便于显示（若你已做过标准化/归一化，也可跳过）
    mmin, mmax = mfcc.min(), mfcc.max()
    if mmax > mmin:
        mfcc_vis = (mfcc - mmin) / (mmax - mmin)
    else:
        mfcc_vis = mfcc

    # 3) 生成横轴的“秒”坐标
    T_frames = mfcc.shape[1]
    times = np.arange(T_frames) * hop_length / sr

    # 4) 画图
    plt.figure(figsize=(8, 3))
    plt.imshow(mfcc_vis, aspect='auto', origin='lower', extent=[times[0], times[-1], 0, mfcc.shape[0]])
    plt.xlabel('Time (s)')
    plt.ylabel('MFCC coeff')
    if title is not None:
        plt.title(title)
    plt.colorbar(label='normalized amplitude')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()


def plot_mel(signal, sample_rate, n_fft=1024, hop_length=512, save=False, f=None):
    # y, sr = librosa.load(data_path)
    # if len(y.shape) > 1:
    #     audio_data = audio_data.mean(axis=1)
    y = signal[0]
    mel_spectrogram = librosa.feature.melspectrogram(y=y,
                                                     sr=sample_rate,
                                                     n_fft=n_fft,
                                                     hop_length=hop_length,
                                                     )
    librosa.display.specshow(librosa.power_to_db(mel_spectrogram, ref=np.max),
                             y_axis='mel', fmax=8000, x_axis='time')
    plt.colorbar(format='%+2.0f dB')
    plt.title('Mel Spectrogram')
    save_or_show(save, f)


def plot_log_mel(signal, sample_rate, n_mels, n_frames, n_fft, hop_length, power, save=False, f=None):
    # y, sr = librosa.load(data_path)
    # if len(y.shape) > 1:
    #     audio_data = audio_data.mean(axis=1)
    y = signal[0]
    mel_spectrogram = librosa.feature.melspectrogram(y=y,
                                                     sr=sample_rate,
                                                     n_fft=n_fft,
                                                     hop_length=hop_length,
                                                     n_mels=n_mels,
                                                     power=power)
    log_mel_spectrogram = 20.0 / power * np.log10(np.maximum(mel_spectrogram, sys.float_info.epsilon))
    librosa.display.specshow(librosa.power_to_db(log_mel_spectrogram, ref=np.max),
                             y_axis='mel', fmax=8000, x_axis='time')


# plot the data of the learning process
def plot_loss(train_loss, test_clean_loss, test_bd_loss, file_name):
    plt.figure(figsize=(10, 5))
    plt.plot(train_loss, label='Training Loss', color='blue')
    plt.plot(test_clean_loss, label='Clean test Loss', color='orange')
    plt.plot(test_bd_loss, label='Bd test Loss', color='green')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Loss Change Over Epochs')
    plt.legend()
    plt.grid(True)
    plt.savefig(file_name, dpi=300)


def plot_metrics(train_mix_acc, train_asr, test_clean_acc, test_asr, file_name):
    plt.figure(figsize=(10, 5))
    plt.plot(train_mix_acc, label='Training acc', color='blue')
    plt.plot(train_asr, label='Training asr', color='orange')
    plt.plot(test_clean_acc, label='Test clean acc', color='green')
    plt.plot(test_asr, label='Test asr', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('Acc')
    plt.title('Acc-like metrics')
    plt.legend()
    plt.grid(True)
    plt.savefig(file_name, dpi=300)


# def plot_waveform(data_path, file_name):
#     wav, sr = librosa.load(data_path)
#     if len(wav.shape) > 1:
#         audio_data = audio_data.mean(axis=1)
#     time = np.arange(0, len(wav)) / sr
#     plt.figure(figsize=(10, 5))
#     plt.plot(time, wav)
#     plt.xlabel('Time (s)')
#     plt.ylabel('Amplitude')
#     plt.title('Waveform of Audio')
#     plt.grid(True)
#     plt.savefig(file_name, dpi=300)

# def plot_fft(data_path, file_name, n_fft=2048):
#     wav, sr = librosa.load(data_path)
#     if len(wav.shape) > 1:
#         audio_data = audio_data.mean(axis=1)
#     time = np.arange(0, len(wav)) / sr
#     ft = np.abs(librosa.stft(wav[:n_fft], hop_length=n_fft+1))
#     plt.figure(figsize=(10, 6))
#     plt.plot(ft)
#     plt.xlabel('Frequency Bin')
#     plt.ylabel('Amplitude')
#     plt.title('Spectrum')
#     plt.grid(True)
#     plt.savefig(file_name, dpi=300)


# if __name__ == '__main__':
#     bd_wav = np.load('F:\\AudioAttack\\Audio-Backdoor-Attack\\record\ultrasonic01\\bd_test_wav.npy')
#     clean_wav = np.load('F:\\AudioAttack\\Audio-Backdoor-Attack\\record\ultrasonic01\\clean_test_wav.npy')
#     bd_y = bd_wav[0]
#     clean_y = clean_wav[0]
#     plot_waveform(bd_y)
#     # record\ultrasonic01\bd_test_wav.npy

def visual_(cfg, batch_idx, waveform, waveform_prime, bd_labels, visaul_path, tag='train'):
    for i, wave in enumerate(waveform_prime[:5]):
        clean_label = bd_labels[i].item()
        bd_label = bd_labels[i].item()
        inputs_waveform_i = waveform[i].detach().cpu().numpy()
        waveform_prime_i = waveform_prime[i].detach().cpu().numpy()
        os.makedirs(f'{visaul_path}/{tag}_wave', exist_ok=True)
        visual_audio(cfg, inputs_waveform_i, f'{visaul_path}/{tag}_wave',
                     f"bid{batch_idx}_id{i}_cl{clean_label}_tl{bd_label}_clean")
        visual_audio(cfg, waveform_prime_i, f'{visaul_path}/{tag}_wave',
                     f"bid{batch_idx}_id{i}_cl{clean_label}_tl{bd_label}_bd")

        os.makedirs(f'{visaul_path}/{tag}_waveform/', exist_ok=True)
        plot_waveform(inputs_waveform_i, cfg.sample_rate, save=True,
                      f=f'{visaul_path}/{tag}_waveform/wavform_idx{i}_clean_label{clean_label}.png')
        plot_waveform(waveform_prime_i, cfg.sample_rate, save=True,
                      f=f'{visaul_path}/{tag}_waveform/wavform_idx{i}_bd_label{bd_label}.png')

        os.makedirs(f'{visaul_path}/{tag}_mfcc/', exist_ok=True)
        plot_mfccs(inputs_waveform_i, cfg.sample_rate, cfg.n_mfcc, cfg.n_fft,
                   cfg.hop_length,
                   cfg.n_mels,
                   save=True, f=f'{visaul_path}/{tag}_mfcc/mfcc_idx{i}_clean_label{clean_label}.png')
        plot_mfccs(waveform_prime_i, cfg.sample_rate, cfg.n_mfcc, cfg.n_fft,
                   cfg.hop_length, cfg.n_mels,
                   save=True,
                   f=f'{visaul_path}/{tag}_mfcc/mfcc_idx{i}_bd_label{bd_label}.png')

        os.makedirs(f'{visaul_path}/{tag}_fft/', exist_ok=True)
        plot_fft(inputs_waveform_i, cfg.sample_rate, save=True,
                 f=f'{visaul_path}/{tag}_fft/fft_idx{i}_clean_label{clean_label}.png')
        plot_fft(waveform_prime_i, cfg.sample_rate, save=True,
                 f=f'{visaul_path}/{tag}_fft/fft_idx{i}_bd_label{bd_label}.png')

        os.makedirs(f'{visaul_path}/{tag}_logmel', exist_ok=True)
        plot_logmel(inputs_waveform_i, cfg.sample_rate, cfg.n_fft, cfg.hop_length,
                    cfg.n_mels,
                    save=True,
                    f=f'{visaul_path}/{tag}_logmel/logmel_idx{i}_clean_label{clean_label}.png')
        plot_logmel(waveform_prime_i, cfg.sample_rate, cfg.n_fft, cfg.hop_length,
                    cfg.n_mels, save=True,
                    f=f'{visaul_path}/{tag}_logmel/logmel_idx{i}_bd_label{bd_label}.png')
