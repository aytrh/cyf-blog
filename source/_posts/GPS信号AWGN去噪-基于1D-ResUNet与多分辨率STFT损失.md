---
title: GPS信号AWGN去噪：基于1D ResUNet与多分辨率STFT损失
date: 2026-04-29 09:00:00
categories: 信号处理
tags: [深度学习, GPS, 信号去噪, ResUNet, STFT, PyTorch]
---

本文针对GPS L1 C/A复基带IQ信号，提出一套完整的深度学习去噪方案：**只去除AWGN、保留tone/chirp/pulse/bpsk等干扰结构**，便于下游5类信号识别任务。核心技术点包括：1D ResUNet残差预测、多分辨率STFT频域损失、SNR条件化输入，以及成对训练数据的正确生成方式。

---

## 一、为什么现有模型不能去噪？

原有模型使用多层`(3,1)`卷积+残差的结构，输出经过Sigmoid/ReLU后做元素和；损失函数为L2+SmoothLoss。这类结构存在以下问题：

| 问题 | 说明 |
|------|------|
| 感受野过小 | `(3,1)`核仅纵向采样2通道，无法捕获高频谱成分 |
| 表达能力不足 | 浅层局部卷积无法区分AWGN与窄带/扫频/脉冲/扩频干扰 |
| Sigmoid输出 | 把IQ浮点值压到`[0,1]`，破坏幅值含义 |
| L2+平滑正则 | 趋向"均值化"，不能有结构地抑制特定频率成分 |
| 无频域约束 | 网络无法感知谱结构，容易把主频当噪声抹掉 |

**正确做法**：采用1D U-Net（编码-解码+跳连），使用L1时域重建 + 多分辨率STFT幅度谱约束，输出浮点IQ残差，不使用Sigmoid。

---

## 二、数据集生成（保存干净标签）

原代码中 `generate_*_signal()` 返回 `(data, data_clean)`，但主程序只保存了带噪的 `X`，**没有保存干净参考** `data_clean`。监督去噪需要成对数据。

下面是修正后的数据生成脚本，新增 `X_clean`（GPS+干扰，无AWGN）数据集：

```python
import numpy as np
import h5py
from pathlib import Path

# 1-based taps from IS-GPS-200
G2_TAPS = {
    1: [2, 6], 2: [3, 7], 3: [4, 8], 4: [5, 9], 5: [1, 9], 6: [2, 10], 7: [1, 8], 8: [2, 9],
    9: [3, 10], 10: [2, 3], 11: [3, 4], 12: [5, 6], 13: [6, 7], 14: [7, 8], 15: [8, 9], 16: [9, 10],
    17: [1, 4], 18: [2, 5], 19: [3, 6], 20: [4, 7], 21: [5, 8], 22: [6, 9], 23: [1, 3], 24: [4, 6],
    25: [5, 7], 26: [6, 8], 27: [7, 9], 28: [8, 10], 29: [1, 6], 30: [2, 7], 31: [3, 8], 32: [4, 9]
}


class Generator:
    def __init__(self, nav_pattern=2, snr_db=0, rng=None):
        self.nav_pattern = nav_pattern
        self.snr_db = snr_db
        self.rng = rng if rng is not None else np.random.default_rng()

    @staticmethod
    def ca_code(prn=1):
        g1 = np.ones(10, dtype=np.int8)
        g2 = np.ones(10, dtype=np.int8)
        ca = np.empty(1023, dtype=np.int8)
        t1, t2 = G2_TAPS[prn]
        t1 -= 1
        t2 -= 1
        for i in range(1023):
            ca[i] = (g1[9] ^ (g2[t1] ^ g2[t2])) * 2 - 1
            fb1 = g1[2] ^ g1[9]
            g1[1:] = g1[:-1]
            g1[0] = fb1
            fb2 = g2[1] ^ g2[2] ^ g2[5] ^ g2[7] ^ g2[8] ^ g2[9]
            g2[1:] = g2[:-1]
            g2[0] = fb2
        return ca

    def awgn(self, signal):
        sig_power = np.mean(np.abs(signal) ** 2)
        snr_lin = 10 ** (self.snr_db / 10)
        noise_power = sig_power / snr_lin
        if np.iscomplexobj(signal):
            noise = (self.rng.normal(0, np.sqrt(noise_power / 2), size=signal.shape)
                     + 1j * self.rng.normal(0, np.sqrt(noise_power / 2), size=signal.shape))
        else:
            noise = self.rng.normal(0, np.sqrt(noise_power), size=signal.shape)
        return signal + noise

    def generate_nav_bits(self, n_bits):
        if self.nav_pattern == 1:
            return np.ones(n_bits, dtype=np.int8)
        elif self.nav_pattern == 0:
            return np.zeros(n_bits, dtype=np.int8)
        return self.rng.integers(0, 2, size=n_bits, dtype=np.int8)

    def gps_baseband_iq(self, prn=1, samp_rate=4.092e6, ms=10, doppler_hz=0.0,
                        init_phase=0.0, n_samples=4096):
        ca = self.ca_code(prn)
        total_chips = ms * 1023
        nav_bits_needed = int(np.ceil(total_chips / 20460))
        nav_bits = self.generate_nav_bits(nav_bits_needed)
        nav_seq = np.repeat(nav_bits * 2 - 1, 20460)[:total_chips].astype(np.int8)
        code_seq = (np.tile(ca, ms) * nav_seq).astype(np.int8)
        samples_per_chip = int(round(samp_rate / 1.023e6))
        base = np.repeat(code_seq, samples_per_chip).astype(np.float32)
        if len(base) < n_samples:
            reps = int(np.ceil(n_samples / len(base)))
            base = np.tile(base, reps)
        base = base[:n_samples]
        t = np.arange(n_samples) / samp_rate
        carrier = np.exp(1j * (2 * np.pi * doppler_hz * t + init_phase))
        return base * carrier

    def add_tone_interference(self, sig, samp_rate, tone_freqs, tone_amps):
        n = len(sig)
        t = np.arange(n) / samp_rate
        j = np.zeros(n, dtype=np.complex64)
        for f, a in zip(tone_freqs, tone_amps):
            assert abs(f) < samp_rate / 2, \
                f"tone频率 {f:.0f} Hz 超出奈奎斯特限制 {samp_rate / 2:.0f} Hz，会产生混叠！"
            ph = self.rng.uniform(0, 2 * np.pi)
            j += a * np.exp(1j * (2 * np.pi * f * t + ph))
        return sig + j, j

    def add_chirp_interference(self, sig, samp_rate, f0, f1, amplitude,
                               freq_range=0.05, amp_jitter=0.1):
        n = len(sig)
        t = np.arange(n) / samp_rate
        assert max(abs(f0), abs(f1)) < samp_rate / 2, \
            f"chirp频率范围 [{f0:.0f}, {f1:.0f}] Hz 超出奈奎斯特限制 {samp_rate / 2:.0f} Hz，会产生混叠！"
        T = n / samp_rate
        f0 = f0 * (1 + self.rng.uniform(-freq_range, freq_range))
        f1 = f1 * (1 + self.rng.uniform(-freq_range, freq_range))
        amplitude = amplitude * self.rng.uniform(1 - amp_jitter, 1 + amp_jitter, size=n)
        k = (f1 - f0) / T
        ph0 = self.rng.uniform(0, 2 * np.pi)
        phase = 2 * np.pi * (f0 * t + 0.5 * k * t ** 2) + ph0
        j = amplitude * np.exp(1j * phase)
        return sig + j, j

    def add_pulse_interference(self, sig, samp_rate, pulse_period, pulse_width, amplitude):
        n = len(sig)
        pulse = np.zeros(n, dtype=np.float32)
        pulse_period = self.rng.uniform(pulse_period * 0.9, pulse_period * 1.1)
        pulse_width = self.rng.uniform(pulse_width * 0.9, pulse_width * 1.1)
        amplitude = self.rng.uniform(amplitude * 0.9, amplitude * 1.1)
        sp = max(1, int(round(pulse_period * samp_rate)))
        sw = max(1, int(round(pulse_width * samp_rate)))
        for start in range(0, n, sp):
            end = min(start + sw, n)
            pulse[start:end] = amplitude
        j = pulse.astype(np.complex64) * (1 + 1j)
        return sig + j, j

    def add_bpsk_interference(self, sig, samp_rate, jam_code_rate, jam_doppler_hz, amplitude):
        n = len(sig)
        samples_per_chip = max(1, int(np.floor(samp_rate / jam_code_rate)))
        n_chips = int(np.ceil(n / samples_per_chip))
        chips = self.rng.choice([-1, 1], size=n_chips).astype(np.int8)
        jam = np.repeat(chips, samples_per_chip)[:n].astype(np.float32)
        t = np.arange(n) / samp_rate
        assert abs(jam_doppler_hz) < samp_rate / 2, \
            f"BPSK干扰多普勒频率 {jam_doppler_hz:.0f} Hz 超出奈奎斯特限制 {samp_rate / 2:.0f} Hz！"
        ph = self.rng.uniform(0, 2 * np.pi)
        j = amplitude * jam * np.exp(1j * (2 * np.pi * jam_doppler_hz * t + ph))
        return sig + j, j

    # ---------------------------------------------------------------
    # 统一接口：返回 (noisy_iq, clean_iq) 均为 (N, 2) float32
    # clean_iq = GPS + 干扰，无 AWGN（去噪目标）
    # noisy_iq = clean_iq + AWGN（网络输入）
    # ---------------------------------------------------------------
    def generate_gps_signal(self, prn=1, n_samples=4096):
        sig_gps = self.gps_baseband_iq(prn=prn, n_samples=n_samples)
        # 无干扰，clean = GPS only
        clean = np.column_stack((np.real(sig_gps), np.imag(sig_gps))).astype(np.float32)
        noisy_sig = self.awgn(sig_gps)
        noisy = np.column_stack((np.real(noisy_sig), np.imag(noisy_sig))).astype(np.float32)
        return noisy, clean

    def generate_tone_signal(self, prn=1, n_samples=4096):
        sig_gps = self.gps_baseband_iq(prn=prn, n_samples=n_samples)
        sig_in, _ = self.add_tone_interference(
            sig=sig_gps, samp_rate=4.092e6,
            tone_freqs=[1e5, 2e5, 6e5], tone_amps=[1.5, 1.2, 1.0])
        clean = np.column_stack((np.real(sig_in), np.imag(sig_in))).astype(np.float32)
        noisy_sig = self.awgn(sig_in)
        noisy = np.column_stack((np.real(noisy_sig), np.imag(noisy_sig))).astype(np.float32)
        return noisy, clean

    def generate_chirp_signal(self, prn=1, n_samples=4096):
        sig_gps = self.gps_baseband_iq(prn=prn, n_samples=n_samples)
        sig_in, _ = self.add_chirp_interference(
            sig=sig_gps, samp_rate=4.092e6, f0=1e5, f1=1e6, amplitude=1.0)
        clean = np.column_stack((np.real(sig_in), np.imag(sig_in))).astype(np.float32)
        noisy_sig = self.awgn(sig_in)
        noisy = np.column_stack((np.real(noisy_sig), np.imag(noisy_sig))).astype(np.float32)
        return noisy, clean

    def generate_pulse_signal(self, prn=1, n_samples=4096):
        sig_gps = self.gps_baseband_iq(prn=prn, n_samples=n_samples)
        sig_in, _ = self.add_pulse_interference(
            sig=sig_gps, samp_rate=4.092e6,
            pulse_period=6e-5, pulse_width=2e-6, amplitude=4.0)
        clean = np.column_stack((np.real(sig_in), np.imag(sig_in))).astype(np.float32)
        noisy_sig = self.awgn(sig_in)
        noisy = np.column_stack((np.real(noisy_sig), np.imag(noisy_sig))).astype(np.float32)
        return noisy, clean

    def generate_bpsk_signal(self, prn=1, n_samples=4096):
        sig_gps = self.gps_baseband_iq(prn=prn, n_samples=n_samples)
        sig_in, _ = self.add_bpsk_interference(
            sig=sig_gps, samp_rate=4.092e6,
            jam_code_rate=5e6, jam_doppler_hz=1.0e5, amplitude=1.5)
        clean = np.column_stack((np.real(sig_in), np.imag(sig_in))).astype(np.float32)
        noisy_sig = self.awgn(sig_in)
        noisy = np.column_stack((np.real(noisy_sig), np.imag(noisy_sig))).astype(np.float32)
        return noisy, clean


if __name__ == "__main__":
    GENERATORS = [
        'generate_gps_signal',
        'generate_tone_signal',
        'generate_chirp_signal',
        'generate_pulse_signal',
        'generate_bpsk_signal',
    ]
    N_SAMPLES = 4096
    N_PER_FILE = 4096
    SNR_LIST = list(range(-20, 21, 2))

    for part_idx, gen_method in enumerate(GENERATORS):
        for snr in SNR_LIST:
            part_dir = f'./datas/segment_with_snr/part{part_idx + 1}'
            Path(part_dir).mkdir(parents=True, exist_ok=True)
            filename = f'{part_dir}/part{part_idx + 1}_snr={snr}.h5'
            print(f'生成: {filename}')
            X_noisy_list, X_clean_list, Y_list, Z_list = [], [], [], []
            for seed in range(N_PER_FILE):
                rng = np.random.default_rng(seed)
                gen = Generator(snr_db=snr, rng=rng)
                noisy, clean = getattr(gen, gen_method)(n_samples=N_SAMPLES)
                X_noisy_list.append(noisy)
                X_clean_list.append(clean)
                label = np.zeros(5, dtype=np.int8)
                label[part_idx] = 1
                Y_list.append(label)
                Z_list.append([np.float32(snr)])

            X_noisy = np.stack(X_noisy_list, axis=0)   # (N, 4096, 2)
            X_clean = np.stack(X_clean_list, axis=0)   # (N, 4096, 2)  ← 新增
            Y = np.stack(Y_list, axis=0)
            Z = np.stack(Z_list, axis=0)

            with h5py.File(filename, 'w') as fw:
                fw.create_dataset('X', data=X_noisy,
                                  compression='gzip', compression_opts=4, chunks=True)
                fw.create_dataset('X_clean', data=X_clean,       # ← 新增
                                  compression='gzip', compression_opts=4, chunks=True)
                fw.create_dataset('Y', data=Y,
                                  compression='gzip', compression_opts=4, chunks=True)
                fw.create_dataset('Z', data=Z,
                                  compression='gzip', compression_opts=4, chunks=True)
            print(f'完成: X{X_noisy.shape} X_clean{X_clean.shape} Y{Y.shape} Z{Z.shape}')
```

关键改动：
- 所有 `generate_*_signal` 统一返回 `(noisy, clean)`，`clean` = GPS+干扰（无AWGN）
- HDF5新增 `X_clean` 数据集作为去噪监督目标
- 样本长度 `n_samples=4096` 通过参数传入，便于统一

---

## 三、模型：1D ResUNet（残差预测噪声）

网络以`(batch, 2, 4096)`为输入（2通道IQ），逐级编码提取多尺度特征，解码时通过跳连恢复分辨率，最终输出与输入同形状的**噪声估计** $\hat{n}$，去噪结果为：

$$\hat{x} = x_{\text{noisy}} - \hat{n}$$

这种"残差学习"方式使网络更容易学习"什么是噪声"，而不是"什么是信号"，可有效防止干扰特征被抹掉。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------------------------------------------------
# 基础残差块（两层 Conv1d + BN，带捷径连接）
# -------------------------------------------------------------------
class ResBlock1D(nn.Module):
    def __init__(self, channels, kernel_size=3, dilation=1):
        super().__init__()
        pad = dilation * (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size,
                               padding=pad, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size,
                               padding=pad, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual)


# -------------------------------------------------------------------
# 编码块：下采样 + N 个残差块
# -------------------------------------------------------------------
class EncBlock(nn.Module):
    def __init__(self, in_ch, out_ch, n_res=2, stride=2):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=stride * 2,
                      stride=stride, padding=stride // 2, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.res = nn.Sequential(*[ResBlock1D(out_ch) for _ in range(n_res)])

    def forward(self, x):
        x = self.down(x)
        return self.res(x)


# -------------------------------------------------------------------
# 解码块：上采样 + 跳连 + N 个残差块
# -------------------------------------------------------------------
class DecBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, n_res=2, scale=2):
        super().__init__()
        self.up = nn.ConvTranspose1d(in_ch, out_ch, kernel_size=scale * 2,
                                     stride=scale, padding=scale // 2, bias=False)
        self.bn_up = nn.BatchNorm1d(out_ch)
        self.merge = nn.Sequential(
            nn.Conv1d(out_ch + skip_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.res = nn.Sequential(*[ResBlock1D(out_ch) for _ in range(n_res)])

    def forward(self, x, skip):
        x = F.relu(self.bn_up(self.up(x)))
        # 对齐长度（若因整除出现±1差异）
        if x.shape[-1] != skip.shape[-1]:
            x = F.interpolate(x, size=skip.shape[-1])
        x = torch.cat([x, skip], dim=1)
        x = self.merge(x)
        return self.res(x)


# -------------------------------------------------------------------
# SNR 条件化（FiLM：Feature-wise Linear Modulation）
# 将标量 SNR 映射为每层通道的缩放和偏移，让网络自适应去噪强度
# -------------------------------------------------------------------
class FiLM(nn.Module):
    def __init__(self, snr_dim, channels):
        super().__init__()
        self.fc = nn.Linear(snr_dim, channels * 2)

    def forward(self, x, snr_emb):
        # x: (B, C, L)  snr_emb: (B, snr_dim)
        params = self.fc(snr_emb)                   # (B, 2C)
        gamma, beta = params.chunk(2, dim=-1)       # 各 (B, C)
        gamma = gamma.unsqueeze(-1)                 # (B, C, 1)
        beta = beta.unsqueeze(-1)
        return x * (1 + gamma) + beta


# -------------------------------------------------------------------
# 完整 1D ResUNet
# 输入:  x_noisy (B, 2, 4096), snr (B, 1)
# 输出:  noise_pred (B, 2, 4096)  —— 预测的 AWGN 残差
# 去噪:  x_clean_hat = x_noisy - noise_pred
# -------------------------------------------------------------------
class ResUNet1D(nn.Module):
    def __init__(self, in_ch=2, base_ch=32, depth=4, n_res=2, snr_cond=True):
        """
        Args:
            in_ch:    输入通道数（IQ两通道 = 2）
            base_ch:  第一层通道数，之后每层翻倍
            depth:    编解码深度（下采样次数）
            n_res:    每个编解码块中残差块数量
            snr_cond: 是否使用 SNR 条件输入（FiLM 调制）
        """
        super().__init__()
        self.snr_cond = snr_cond
        ch = [base_ch * (2 ** i) for i in range(depth + 1)]  # [32,64,128,256,512]

        # 输入映射（不下采样，只升通道）
        self.input_conv = nn.Sequential(
            nn.Conv1d(in_ch, ch[0], kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(ch[0]),
            nn.ReLU(inplace=True),
        )

        # 编码器
        self.encoders = nn.ModuleList(
            [EncBlock(ch[i], ch[i + 1], n_res=n_res) for i in range(depth)]
        )

        # 瓶颈
        self.bottleneck = nn.Sequential(
            *[ResBlock1D(ch[-1], dilation=d) for d in [1, 2, 4, 2, 1]]
        )

        # 解码器
        self.decoders = nn.ModuleList(
            [DecBlock(ch[i + 1], ch[i], ch[i], n_res=n_res)
             for i in range(depth - 1, -1, -1)]
        )

        # 输出映射：不使用 Sigmoid，直接输出浮点 IQ 残差
        self.output_conv = nn.Conv1d(ch[0], in_ch, kernel_size=1)

        # SNR 条件化：FiLM 层对应每个解码阶段
        if snr_cond:
            snr_dim = 16
            self.snr_embed = nn.Sequential(
                nn.Linear(1, snr_dim),
                nn.ReLU(),
                nn.Linear(snr_dim, snr_dim),
            )
            self.films = nn.ModuleList(
                [FiLM(snr_dim, ch[i]) for i in range(depth)]
            )

    def forward(self, x, snr=None):
        """
        Args:
            x:   (B, 2, L) 带噪 IQ，归一化后传入
            snr: (B, 1)    SNR 标量（dB），snr_cond=True 时必须提供
        Returns:
            noise_pred: (B, 2, L) 预测的 AWGN 残差
        """
        snr_emb = None
        if self.snr_cond and snr is not None:
            snr_emb = self.snr_embed(snr)   # (B, snr_dim)

        x = self.input_conv(x)              # (B, ch[0], L)

        skips = []
        for enc in self.encoders:
            skips.append(x)
            x = enc(x)

        x = self.bottleneck(x)

        for i, dec in enumerate(self.decoders):
            skip = skips[-(i + 1)]
            x = dec(x, skip)
            # SNR 条件化
            if self.snr_cond and snr_emb is not None:
                x = self.films[i](x, snr_emb)

        return self.output_conv(x)          # (B, 2, L)，浮点残差，无激活

    def denoise(self, x_noisy, snr=None):
        """推理接口：直接返回去噪后的 IQ"""
        noise_pred = self.forward(x_noisy, snr)
        return x_noisy - noise_pred
```

网络结构说明（`depth=4, base_ch=32`）：

| 层 | 通道 | 时序长度（输入4096） |
|----|------|--------------------|
| input\_conv | 32 | 4096 |
| enc0 | 64 | 2048 |
| enc1 | 128 | 1024 |
| enc2 | 256 | 512 |
| enc3 | 512 | 256 |
| bottleneck (空洞) | 512 | 256 |
| dec3 (←skip enc2) | 256 | 512 |
| dec2 (←skip enc1) | 128 | 1024 |
| dec1 (←skip enc0) | 64 | 2048 |
| dec0 (←input\_conv) | 32 | 4096 |
| output\_conv | 2 | 4096 |

---

## 四、损失函数：L1时域 + 多分辨率STFT

只用L2（MSE）会导致信号"过平滑"，把窄带特征和瞬态当噪声抹掉。正确做法是：

$$\mathcal{L} = \lambda_1 \underbrace{\|x_{\text{clean}} - \hat{x}\|_1}_{\text{时域L1}} + \lambda_2 \underbrace{\sum_k \big\| |\text{STFT}_k(x_{\text{clean}})| - |\text{STFT}_k(\hat{x})| \big\|_1}_{\text{多分辨率STFT}} + \lambda_3 \underbrace{\|\hat{n}\|_2^2}_{\text{残差正则}}$$

其中多窗长STFT（如64/128/256/512）确保网络在不同时频分辨率下都保持谱一致性。

```python
import torch
import torch.nn as nn


class SpectralLoss(nn.Module):
    """单窗长 STFT 幅度谱 L1 损失（对 I、Q 分量分别计算再求均值）"""

    def __init__(self, n_fft, hop_length=None, win_length=None):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length or n_fft // 4
        self.win_length = win_length or n_fft
        # 注册窗函数（不参与梯度）
        self.register_buffer('window', torch.hann_window(self.win_length))

    def stft_mag(self, x):
        """
        x: (B, 2, L)
        返回 I 和 Q 的幅度谱，各形状 (B, n_fft//2+1, T)
        """
        B, _, L = x.shape
        mag_list = []
        for c in range(2):
            # STFT 要求输入 (B, L) 或 (L,)
            xc = x[:, c, :]   # (B, L)
            spec = torch.stft(
                xc.reshape(-1, L),           # (B, L) 统一展平
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window,
                return_complex=True,
            )   # (B, F, T) 复数
            mag_list.append(spec.abs())       # (B, F, T)
        return mag_list   # [mag_I, mag_Q]

    def forward(self, pred, target):
        """
        pred, target: (B, 2, L)
        """
        pred_mags = self.stft_mag(pred)
        tgt_mags = self.stft_mag(target)
        loss = sum(
            torch.mean(torch.abs(p - t))
            for p, t in zip(pred_mags, tgt_mags)
        ) / 2.0
        return loss


class MultiResSTFTLoss(nn.Module):
    """
    多分辨率 STFT 损失：在多个窗长（时频分辨率）上求和，
    使网络对不同尺度的频谱成分（窄带线、宽带、瞬态）都保持一致性。
    """

    def __init__(self, fft_sizes=(64, 128, 256, 512, 1024)):
        super().__init__()
        self.losses = nn.ModuleList([SpectralLoss(n) for n in fft_sizes])

    def forward(self, pred, target):
        return sum(loss(pred, target) for loss in self.losses) / len(self.losses)


class DenoiseLoss(nn.Module):
    """
    总损失 = L1时域 + w_stft * 多分辨率STFT + w_reg * 残差能量正则
    """

    def __init__(self, w_stft=1.0, w_reg=1e-4,
                 fft_sizes=(64, 128, 256, 512, 1024)):
        super().__init__()
        self.w_stft = w_stft
        self.w_reg = w_reg
        self.stft_loss = MultiResSTFTLoss(fft_sizes=fft_sizes)

    def forward(self, x_noisy, noise_pred, x_clean):
        """
        x_noisy:    (B, 2, L) 带噪输入
        noise_pred: (B, 2, L) 网络预测的噪声残差
        x_clean:    (B, 2, L) 干净目标（GPS+干扰，无AWGN）
        """
        x_hat = x_noisy - noise_pred           # 去噪后的IQ

        # 时域 L1 重建损失
        l1 = torch.mean(torch.abs(x_hat - x_clean))

        # 多分辨率 STFT 频域一致性损失
        stft = self.stft_loss(x_hat, x_clean)

        # 残差正则：防止网络过度改动（轻微惩罚残差能量）
        reg = torch.mean(noise_pred ** 2)

        total = l1 + self.w_stft * stft + self.w_reg * reg
        return total, {'l1': l1.item(), 'stft': stft.item(), 'reg': reg.item()}
```

---

## 五、训练流程

```python
import os
import glob
import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR


# -------------------------------------------------------------------
# Dataset
# -------------------------------------------------------------------
class IQDenoiseDataset(Dataset):
    """
    从 HDF5 文件读取 (X_noisy, X_clean, Z) 成对数据。
    对每段 IQ 按 RMS 归一化，推理时需反归一化（此处返回 scale 方便外部使用）。
    """

    def __init__(self, h5_paths, normalize=True):
        self.normalize = normalize
        self.samples = []   # list of (noisy, clean, snr_db)

        for path in h5_paths:
            with h5py.File(path, 'r') as f:
                X = f['X'][:]           # (N, L, 2)
                X_clean = f['X_clean'][:]
                Z = f['Z'][:]           # (N, 1)
            for i in range(len(X)):
                self.samples.append((X[i], X_clean[i], Z[i, 0]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        noisy, clean, snr = self.samples[idx]
        # (L, 2) -> (2, L)
        noisy = torch.from_numpy(noisy).T.contiguous()
        clean = torch.from_numpy(clean).T.contiguous()
        snr_t = torch.tensor([[snr]], dtype=torch.float32)  # (1, 1)

        if self.normalize:
            # 按带噪信号的 RMS 做归一化，clean 使用同一尺度
            rms = torch.sqrt(torch.mean(noisy ** 2)) + 1e-8
            noisy = noisy / rms
            clean = clean / rms

        return noisy, clean, snr_t.squeeze(0)  # (2,L), (2,L), (1,)


# -------------------------------------------------------------------
# 训练主函数
# -------------------------------------------------------------------
def train(
    data_dir='./datas/segment_with_snr',
    save_dir='./checkpoints',
    batch_size=32,
    epochs=100,
    lr=3e-4,
    base_ch=32,
    depth=4,
    n_res=2,
    snr_cond=True,
    w_stft=1.0,
    w_reg=1e-4,
    val_ratio=0.1,
    device='cuda',
):
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')

    # 收集所有 h5 文件
    h5_files = sorted(glob.glob(os.path.join(data_dir, '**/*.h5'), recursive=True))
    print(f'找到 {len(h5_files)} 个数据文件')

    dataset = IQDenoiseDataset(h5_files)
    n_val = max(1, int(len(dataset) * val_ratio))
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=batch_size,
                            shuffle=False, num_workers=4, pin_memory=True)

    model = ResUNet1D(in_ch=2, base_ch=base_ch, depth=depth,
                      n_res=n_res, snr_cond=snr_cond).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'模型参数量: {n_params / 1e6:.2f}M')

    criterion = DenoiseLoss(w_stft=w_stft, w_reg=w_reg)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01)

    best_val_loss = float('inf')
    for epoch in range(1, epochs + 1):
        # --- 训练 ---
        model.train()
        train_loss = 0.0
        for noisy, clean, snr in train_loader:
            noisy = noisy.to(device)
            clean = clean.to(device)
            snr = snr.to(device)

            noise_pred = model(noisy, snr)
            loss, info = criterion(noisy, noise_pred, clean)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()
        train_loss /= len(train_loader)

        # --- 验证 ---
        model.eval()
        val_loss = 0.0
        snr_improve_list = []
        with torch.no_grad():
            for noisy, clean, snr in val_loader:
                noisy = noisy.to(device)
                clean = clean.to(device)
                snr = snr.to(device)

                noise_pred = model(noisy, snr)
                loss, _ = criterion(noisy, noise_pred, clean)
                val_loss += loss.item()

                # 计算 SNR 提升（dB）
                x_hat = noisy - noise_pred
                sig_power = torch.mean(clean ** 2, dim=(-2, -1))
                err_power_in = torch.mean((noisy - clean) ** 2, dim=(-2, -1))
                err_power_out = torch.mean((x_hat - clean) ** 2, dim=(-2, -1))
                snr_in = 10 * torch.log10(sig_power / (err_power_in + 1e-12))
                snr_out = 10 * torch.log10(sig_power / (err_power_out + 1e-12))
                snr_improve_list.append((snr_out - snr_in).mean().item())

        val_loss /= len(val_loader)
        mean_snr_imp = np.mean(snr_improve_list)

        print(f'[Epoch {epoch:03d}/{epochs}] '
              f'train={train_loss:.4f}  val={val_loss:.4f}  '
              f'SNR_imp={mean_snr_imp:+.2f}dB')

        # 保存最优模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = os.path.join(save_dir, 'best_denoiser.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'config': dict(base_ch=base_ch, depth=depth, n_res=n_res,
                               snr_cond=snr_cond),
            }, ckpt_path)
            print(f'  ✓ 保存最优模型 -> {ckpt_path}')

    print('训练完成！')
    return model


if __name__ == '__main__':
    train(
        data_dir='./datas/segment_with_snr',
        save_dir='./checkpoints',
        batch_size=32,
        epochs=100,
        lr=3e-4,
        base_ch=32,
        depth=4,
        n_res=2,
        snr_cond=True,
        w_stft=1.0,
        w_reg=1e-4,
        device='cuda',
    )
```

---

## 六、推理与评估

训练完成后，将去噪器接在识别器前：

```python
import torch
import numpy as np


def load_denoiser(ckpt_path, device='cpu'):
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt['config']
    model = ResUNet1D(in_ch=2, **cfg).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model


def denoise_batch(model, x_noisy_np, snr_db_np, device='cpu'):
    """
    x_noisy_np: (N, L, 2) numpy float32
    snr_db_np:  (N,)  numpy float32
    返回: (N, L, 2) numpy float32，去噪后 IQ
    """
    x = torch.from_numpy(x_noisy_np).permute(0, 2, 1).to(device)  # (N, 2, L)
    snr = torch.from_numpy(snr_db_np[:, None]).to(device)           # (N, 1)

    # 归一化（与训练时一致）
    rms = torch.sqrt(torch.mean(x ** 2, dim=(-2, -1), keepdim=True)) + 1e-8
    x_norm = x / rms

    with torch.no_grad():
        noise_pred = model(x_norm, snr)
        x_clean_norm = x_norm - noise_pred

    # 反归一化
    x_clean = (x_clean_norm * rms).permute(0, 2, 1)  # (N, L, 2)
    return x_clean.cpu().numpy()


# 评估指标
def compute_metrics(x_clean_hat, x_clean_ref):
    """
    x_clean_hat, x_clean_ref: (N, L, 2)
    返回: NMSE(dB), 皮尔逊相关系数
    """
    diff = x_clean_hat - x_clean_ref
    nmse = 10 * np.log10(
        np.mean(diff ** 2, axis=(1, 2)) /
        (np.mean(x_clean_ref ** 2, axis=(1, 2)) + 1e-12)
    )
    # 展平后批量计算皮尔逊相关系数（向量化，避免逐样本循环）
    a = x_clean_hat.reshape(len(x_clean_hat), -1)
    b = x_clean_ref.reshape(len(x_clean_ref), -1)
    a_c = a - a.mean(axis=1, keepdims=True)
    b_c = b - b.mean(axis=1, keepdims=True)
    num = np.sum(a_c * b_c, axis=1)
    den = np.sqrt(np.sum(a_c ** 2, axis=1) * np.sum(b_c ** 2, axis=1)) + 1e-12
    corr = num / den
    return nmse, corr
```

---

## 七、方案总结

| 模块 | 原方案 | 新方案 |
|------|--------|--------|
| 网络结构 | 浅层1D卷积+残差 | 1D ResUNet（编码-解码+跳连） |
| 输出方式 | Sigmoid压缩到[0,1] | 浮点残差，无激活函数 |
| 损失函数 | L2 + SmoothLoss | L1（时域）+ 多分辨率STFT（频域）|
| 训练数据 | 仅带噪X（无干净标签）| 成对(X\_noisy, X\_clean) |
| SNR适应 | 无 | FiLM条件化，自适应去噪强度 |
| 目标 | 不明确 | 只去AWGN，保留干扰结构 |

**预期效果**：在-20~20 dB宽SNR范围内，去噪后的IQ信号中GPS C/A码片结构与tone/chirp/pulse/bpsk干扰特征均得到保留，便于下游5类信号识别器稳定工作。
