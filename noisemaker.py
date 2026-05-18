from scipy.io import wavfile
import numpy as np
def generate_white_noise(length, sample_rate=16000, amplitude=0.1):
    """
    生成白噪声
    :param length: 噪声长度（样本点数）
    :param sample_rate: 采样率（Hz）
    :param amplitude: 噪声幅度
    :return: 白噪声数组
    """
    noise = np.random.normal(0, amplitude, length)
    return noise

def add_white_noise_to_audio(audio_path, output_path, noise_ratio=0.1):
    """将白噪声添加到音频文件中
    :param audio_path: 原始音频文件路径
    :param output_path: 输出音频文件路径
    :param noise_ratio: 噪声与语音的幅度比"""
    # 读取音频文件
    sample_rate, audio_data = wavfile.read(audio_path)
    # 生成白噪声
    noise = generate_white_noise(len(audio_data), sample_rate, np.max(np.abs(audio_data)) * noise_ratio)
    # 添加白噪声
    noisy_audio = audio_data + noise
    # 保存结果
    wavfile.write(output_path, sample_rate, noisy_audio.astype(np.int16))
    wavfile.write('noise.wav', sample_rate, noise.astype(np.int16))
# 示例：将白噪声添加到语音信号中

def generate_fixed_hum(duration=10, sample_rate=44100, frequency=60, filename="fixed_hum.wav"):
    """
    產生固定低頻規律聲（非隨機）
    :param duration: 聲音長度（秒）
    :param sample_rate: 取樣率（Hz）
    :param frequency: 主頻率（Hz），建議 50 ~ 100 之間
    :param filename: 輸出的檔案名稱
    """
    # 建立時間軸
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    
    # 1. 產生基底固定低頻（例如 60Hz，類似發電機或變壓器的聲音）
    base_wave = np.sin(2 * np.pi * frequency * t)
    
    # 2. 疊加泛音（加上 120Hz 弱音），讓聲音更像真實電器，聽起來更厚實
    overtone = 0.3 * np.sin(2 * np.pi * (frequency * 2) * t)
    combined_wave = base_wave + overtone
    
    # 3. 加入「規律起伏感」（例如每 3 秒起伏一次，模擬機器運轉節奏）
    # 如果不想要起伏，可以把下面這兩行刪除，直接對 combined_wave 做正規化
    modulation = 0.8 + 0.2 * np.sin(2 * np.pi * (1/3) * t)
    final_wave = combined_wave * modulation
    
    # 4. 正規化音量並轉為 16-bit 格式
    final_wave = final_wave / np.max(np.abs(final_wave))
    audio_data = (final_wave * 32767).astype(np.int16)
    
    # 5. 匯出音檔
    wavfile.write(filename, sample_rate, audio_data)
    print(f"成功產生固定頻率低音！檔案已儲存為：{filename}")

add_white_noise_to_audio('report.wav', 'output_noisy.wav', noise_ratio=0.05)

generate_fixed_hum(duration=30, frequency=200)