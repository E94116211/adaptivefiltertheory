import sys
import os
import numpy as np
import scipy.io.wavfile as wav
from scipy.signal import convolve
import pyaudio
from PyQt5 import QtWidgets, QtCore

# 引入之前的 Block LMS 演算法
# 註：請確保你的 algorithms.py 中有 lms_block 函數
try:
    from algorithms import lms_block
except ImportError:
    # 預防找不到檔案時的 mock 函數（測試用，你實作時會被覆蓋）
    def lms_block(x_block, d_block, Ntaps, mu, h_buffer, x_history):
        out_b = np.zeros_like(d_block)
        error_b = d_block.copy()
        return out_b, h_buffer, error_b, x_history

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QPushButton, QLabel, QFileDialog, QMessageBox
)
from PyQt5.QtCore import QThread, pyqtSignal


# =========================================================
# 即時音訊處理與播放執行緒 (Audio Processing Thread)
# =========================================================
class AudioStreamThread(QThread):
    status_signal = pyqtSignal(str)
    finished_signal = pyqtSignal()

    def __init__(self, speech_path, noise_path, play_mode="error"):
        """
        play_mode: "desired" 播放降噪前帶噪訊號, "error" 播放降噪後語音
        """
        super().__init__()
        self.speech_path = speech_path
        self.noise_path = noise_path
        self.play_mode = play_mode
        self.is_running = True

    def run(self):
        # 1. 讀取完整音檔作為輸入源
        sr_speech, clean_signal = wav.read(self.speech_path)
        sr_noise, x_noise = wav.read(self.noise_path)

        if len(clean_signal.shape) > 1: clean_signal = clean_signal[:, 0]
        if len(x_noise.shape) > 1: x_noise = x_noise[:, 0]

        min_len = min(len(clean_signal), len(x_noise))
        clean_signal = clean_signal[:min_len].astype(np.float64)
        x_noise = x_noise[:min_len].astype(np.float64)

        # 正規化
        clean_signal /= (np.max(np.abs(clean_signal)) + 1e-10)
        x_noise /= (np.max(np.abs(x_noise)) + 1e-10)

        # 模擬房間響應與 150 點的固定傳播延遲
        path_coefficients = np.array([1.0, -0.7, 0.4, -0.2])
        room_noise = convolve(x_noise, path_coefficients, mode='same')
        delay = 150
        room_noise = np.concatenate([np.zeros(delay), room_noise[:-delay]])

        # 合成帶噪訊號 d(n)
        d_noisy = clean_signal + room_noise
        d_noisy /= (np.max(np.abs(d_noisy)) + 1e-10)

        # 2. 初始化 LMS 參數與 500ms Buffer 大小
        Ntaps = 256
        mu = 0.0005
        
        buffer_seconds = 0.5  
        buffer_size = int(buffer_seconds * sr_speech)

        h_buffer = np.zeros(Ntaps, dtype=np.float64)
        x_history = np.zeros(Ntaps - 1, dtype=np.float64)

        # 3. 初始化 PyAudio 播放串流
        p = pyaudio.PyAudio()
        stream = p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=sr_speech,
            output=True,
            frames_per_buffer=buffer_size
        )

        start_idx = 0
        if self.play_mode == "desired":
            self.status_signal.emit("狀態: 即時播放 [帶噪語音 Desired] 中...")
        else:
            self.status_signal.emit("狀態: 即時播放 [降噪後語音 Error] 中...")

        # 4. 即時串流核心迴圈
        while start_idx < min_len and self.is_running:
            end_idx = min(start_idx + buffer_size, min_len)
            
            x_block = x_noise[start_idx:end_idx]
            d_block = d_noisy[start_idx:end_idx]

            # 餵入 LMS 進行 500ms 的即時濾波
            out_b, h_buffer, error_b, x_history = lms_block(
                x_block, d_block, Ntaps, mu, h_buffer, x_history
            )

            # 根據使用者的模式決定輸出哪種訊號
            if self.play_mode == "desired":
                # 輸出原始帶噪訊號 d(n)
                play_block = d_block.copy()
            else:
                # 輸出降噪後的誤差訊號 e(n) = d(n) - y(n)
                play_block = d_block - out_b
            
            # 防止爆音的局部正規化與轉成 16-bit Int 格式
            play_block /= (np.max(np.abs(play_block)) + 1e-10)
            audio_bytes = (play_block * 32767).astype(np.int16).tobytes()

            # 寫入音卡播放
            stream.write(audio_bytes)
            start_idx += buffer_size

        # 關閉串流
        stream.stop_stream()
        stream.close()
        p.terminate()
        self.finished_signal.emit()

    def stop(self):
        self.is_running = False


# =========================================================
# PyQt GUI 介面
# =========================================================
class RealTimeANCApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("LMS 500ms 即時降噪對比播放器")
        self.setGeometry(100, 100, 500, 280)

        self.speech_path = None
        self.noise_path = None
        self.audio_thread = None

        self.initUI()

    def initUI(self):
        layout = QVBoxLayout()

        # ---- 第一區：檔案選擇 ----
        self.btn_load_speech = QPushButton("1. 選擇純語音/音樂音檔 (.wav)")
        self.btn_load_speech.clicked.connect(self.load_speech)
        layout.addWidget(self.btn_load_speech)

        self.btn_load_noise = QPushButton("2. 選擇參考噪音音檔 (.wav)")
        self.btn_load_noise.clicked.connect(self.load_noise)
        layout.addWidget(self.btn_load_noise)

        # ---- 第二區：狀態標籤 ----
        self.lbl_status = QLabel("狀態: 請先選取音檔...")
        self.lbl_status.setAlignment(QtCore.Qt.AlignCenter)
        self.lbl_status.setStyleSheet("color: #555555; font-size: 11pt; padding: 5px;")
        layout.addWidget(self.lbl_status)

        # ---- 第三區：對比音訊播放 ----
        play_box = QHBoxLayout()
        
        self.btn_play_noisy = QPushButton("播放帶噪語音 (Desired)")
        self.btn_play_noisy.setEnabled(False)
        self.btn_play_noisy.setStyleSheet("background-color: #FF9800; color: white; font-weight: bold;")
        self.btn_play_noisy.clicked.connect(lambda: self.start_streaming(mode="desired"))
        play_box.addWidget(self.btn_play_noisy)

        self.btn_play_clean = QPushButton("播放降噪後語音 (Error)")
        self.btn_play_clean.setEnabled(False)
        self.btn_play_clean.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")
        self.btn_play_clean.clicked.connect(lambda: self.start_streaming(mode="error"))
        play_box.addWidget(self.btn_play_clean)
        
        layout.addLayout(play_box)

        # ---- 第四區：控制按鈕 ----
        self.btn_stop = QPushButton("停止播放")
        self.btn_stop.setEnabled(False)
        self.btn_stop.setStyleSheet("background-color: #f44336; color: white; font-weight: bold;")
        self.btn_stop.clicked.connect(self.stop_streaming)
        layout.addWidget(self.btn_stop)

        container = QWidget()
        container.setLayout(layout)
        self.centralWidget = container
        self.setCentralWidget(container)

    def load_speech(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "選擇純語音/音樂", "", "WAV Files (*.wav)")
        if file_path:
            self.speech_path = file_path
            self.btn_load_speech.setText(f"語音: {os.path.basename(file_path)}")
            self.check_ready()

    def load_noise(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "選擇參考噪音", "", "WAV Files (*.wav)")
        if file_path:
            self.noise_path = file_path
            self.btn_load_noise.setText(f"噪音: {os.path.basename(file_path)}")
            self.check_ready()

    def check_ready(self):
        if self.speech_path and self.noise_path:
            self.btn_play_noisy.setEnabled(True)
            self.btn_play_clean.setEnabled(True)
            self.lbl_status.setText("狀態: 檔案載入完畢，可選擇下方模式播放。")

    # =========================================================
    # 串流控制邏輯
    # =========================================================
    def start_streaming(self, mode):
        # 建立並啟動背景即時處理執行緒，傳入對應的播放模式 ("desired" 或 "error")
        self.audio_thread = AudioStreamThread(self.speech_path, self.noise_path, play_mode=mode)
        self.audio_thread.status_signal.connect(self.lbl_status.setText)
        self.audio_thread.finished_signal.connect(self.on_stream_finished)
        
        # 播放時將其他播放按鈕鎖定，開啟停止按鈕
        self.btn_play_noisy.setEnabled(False)
        self.btn_play_clean.setEnabled(False)
        self.btn_stop.setEnabled(True)
        
        self.audio_thread.start()

    def stop_streaming(self):
        if self.audio_thread and self.audio_thread.isRunning():
            self.audio_thread.stop()
            self.audio_thread.wait()

    def on_stream_finished(self):
        self.lbl_status.setText("狀態: 播放完畢。")
        self.btn_play_noisy.setEnabled(True)
        self.btn_play_clean.setEnabled(True)
        self.btn_stop.setEnabled(False)

    def closeEvent(self, event):
        self.stop_streaming()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = RealTimeANCApp()
    window.show()
    sys.exit(app.exec())