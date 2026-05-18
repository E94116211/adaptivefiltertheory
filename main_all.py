# main.py
import sys
import os
import numpy as np
import scipy.io.wavfile as wav
from scipy.signal import convolve
import matplotlib.pyplot as plt
from PyQt5 import QtWidgets, QtCore

# 1. 從外部引入自訂的 LMS 演算法
from algorithms import lms

# PyQt 相關引入
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QPushButton, QLabel, QFileDialog, QMessageBox
)
from PyQt5.QtCore import QUrl
from PyQt5.QtMultimedia import QSoundEffect


class ANCApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("LMS 主動降噪 (ANC) 模擬器")
        self.setGeometry(100, 100, 500, 350)

        # 儲存檔案路徑與資料
        self.speech_path = None
        self.noise_path = None
        self.sample_rate = None
        
        # 暫存生成的暫時音檔路徑，用於播放
        self.d_noisy_path = "d_noisy_temp.wav"
        self.e_clean_path = "e_clean_temp.wav"

        # 音訊播放器
        self.player = QSoundEffect()

        self.initUI()

    def initUI(self):
        # 主佈局
        main_layout = QVBoxLayout()

        # ---- 第一區：檔案選擇 ----
        file_box = QVBoxLayout()
        
        self.btn_load_speech = QPushButton("選擇純語音/音樂音檔 (.wav)")
        self.btn_load_speech.clicked.connect(self.load_speech)
        file_box.addWidget(self.btn_load_speech)

        self.btn_load_noise = QPushButton("選擇參考噪音音檔 (.wav)")
        self.btn_load_noise.clicked.connect(self.load_noise)
        file_box.addWidget(self.btn_load_noise)
        
        self.lbl_status = QLabel("狀態: 請先選擇語音與噪音檔案")
        file_box.addWidget(self.lbl_status)
        
        main_layout.addLayout(file_box)

        # ---- 第二區：執行運算 ----
        self.btn_run = QPushButton("執行 LMS 降噪處理")
        self.btn_run.setEnabled(False)
        self.btn_run.clicked.connect(self.process_anc)
        # 讓執行按鈕顯眼一點
        self.btn_run.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")
        main_layout.addWidget(self.btn_run)

        # ---- 第三區：音訊播放 ----
        play_box = QHBoxLayout()
        
        self.btn_play_noisy = QPushButton("播放帶噪語音 (Desired)")
        self.btn_play_noisy.setEnabled(False)
        self.btn_play_noisy.clicked.connect(lambda: self.play_audio(self.d_noisy_path))
        play_box.addWidget(self.btn_play_noisy)

        self.btn_play_clean = QPushButton("播放降噪後語音 (Error)")
        self.btn_play_clean.setEnabled(False)
        self.btn_play_clean.clicked.connect(lambda: self.play_audio(self.e_clean_path))
        play_box.addWidget(self.btn_play_clean)

        main_layout.addLayout(play_box)
        
        # 停止播放按鈕
        self.btn_stop = QPushButton("停止播放")
        self.btn_stop.clicked.connect(self.player.stop)
        main_layout.addWidget(self.btn_stop)

        # 設定視窗主核心
        container = QWidget()
        container.setLayout(main_layout)
        self.setCentralWidget(container)

    # =========================================================
    # 檔案讀取邏輯
    # =========================================================
    def load_speech(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "選擇純語音/音樂", "", "WAV Files (*.wav)")
        if file_path:
            self.speech_path = file_path
            self.btn_load_speech.setText(f"語音: {os.path.basename(file_path)}")
            self.check_ready_to_run()

    def load_noise(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "選擇參考噪音", "", "WAV Files (*.wav)")
        if file_path:
            self.noise_path = file_path
            self.btn_load_noise.setText(f"噪音: {os.path.basename(file_path)}")
            self.check_ready_to_run()

    def check_ready_to_run(self):
        if self.speech_path and self.noise_path:
            self.btn_run.setEnabled(True)
            self.lbl_status.setText("狀態: 檔案載入完畢，可以開始處理。")

    # =========================================================
    # 核心混音與 LMS 處理
    # =========================================================
    def process_anc(self):
        try:
            self.lbl_status.setText("狀態: 處理中，請稍候...")
            QApplication.processEvents() # 刷新介面避免凍結

            # 1. 讀取音檔
            sr_speech, clean_signal = wav.read(self.speech_path)
            sr_noise, x_noise = wav.read(self.noise_path)

            # 檢查採樣率
            if sr_speech != sr_noise:
                QMessageBox.warning(self, "警告", "語音與噪音的採樣率(Sample Rate)不一致，可能會導致非預期結果！")
            
            self.sample_rate = sr_speech

            # 2. 轉單聲道 (Stereo to Mono)
            if len(clean_signal.shape) > 1: clean_signal = clean_signal[:, 0]
            if len(x_noise.shape) > 1: x_noise = x_noise[:, 0]

            # 3. 對齊長度 (以短的為主)
            min_len = min(len(clean_signal), len(x_noise))
            clean_signal = clean_signal[:min_len].astype(np.float64)
            x_noise = x_noise[:min_len].astype(np.float64)

            # 4. 正規化基底
            clean_signal /= (np.max(np.abs(clean_signal)) + 1e-10)
            x_noise /= (np.max(np.abs(x_noise)) + 1e-10)

            # 5. 模擬房間響應與延遲 (保留您原本的環境設定)
            path_coefficients = np.array([1.0, -0.7, 0.4, -0.2])
            room_noise = convolve(x_noise, path_coefficients, mode='same')
            
            delay = 150
            room_noise = np.concatenate([np.zeros(delay), room_noise[:-delay]])

            # 6. 線上混音：合成帶噪訊號 d(n)
            d_noisy = clean_signal + room_noise
            d_noisy /= (np.max(np.abs(d_noisy)) + 1e-10)

            # 7. 執行 LMS
            Ntaps = 256
            mu = 0.0005
            
            out, h, squaredError, H = lms(x_noise, d_noisy, Ntaps, mu)

            # 8. 計算 e(n) = d(n) - y(n)
            e_clean = d_noisy - out
            e_clean /= (np.max(np.abs(e_clean)) + 1e-10)

            # 9. 儲存成暫時音檔供 PyQt 播放
            wav.write(self.d_noisy_path, self.sample_rate, (d_noisy * 32767).astype(np.int16))
            wav.write(self.e_clean_path, self.sample_rate, (e_clean * 32767).astype(np.int16))

            # 啟動播放按鈕
            self.btn_play_noisy.setEnabled(True)
            self.btn_play_clean.setEnabled(True)
            self.lbl_status.setText("狀態: 處理完成！可點擊下方按鈕播放。")

            # 10. 繪製收斂學習曲線
            self.plot_learning_curve(squaredError, Ntaps)

        except Exception as e:
            QMessageBox.critical(self, "錯誤", f"處理過程中發生錯誤:\n{str(e)}")
            self.lbl_status.setText("狀態: 處理失敗。")

    # =========================================================
    # 播放功能與繪圖
    # =========================================================
    def play_audio(self, file_path):
        if os.path.exists(file_path):
            self.player.stop()
            # QSoundEffect 需要使用 QUrl 指向本地檔案
            self.player.setSource(QUrl.fromLocalFile(os.path.abspath(file_path)))
            self.player.play()

    def plot_learning_curve(self, squaredError, Ntaps):
        plt.figure(figsize=(10, 4))
        plt.plot(10 * np.log10(squaredError[Ntaps:] + 1e-10))
        plt.title("LMS Squared Error Learning Curve")
        plt.xlabel("Iteration")
        plt.ylabel("Error Power (dB)")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    def closeEvent(self, event):
        # 關閉程式時清除產生的暫存檔
        self.player.stop()
        if os.path.exists(self.d_noisy_path): os.remove(self.d_noisy_path)
        if os.path.exists(self.e_clean_path): os.remove(self.e_clean_path)
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ANCApp()
    window.show()
    sys.exit(app.exec())