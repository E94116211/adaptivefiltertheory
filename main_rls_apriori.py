# main_rls.py
import sys
import os
from time import time
import numpy as np
import scipy.io.wavfile as wav
from scipy.signal import convolve
import matplotlib.pyplot as plt
from PyQt5 import QtWidgets, QtCore
from numba import njit

@njit
def rls_apriori(x, d, Ntaps, λ):
    """
    經過數學優化與數值穩定性修正後的 RLS (A Priori) 演算法
    """
    # 1. 初始化權重與輸出矩陣
    h = np.zeros((Ntaps, 1), dtype=np.float64)
    H = np.zeros((len(x) - Ntaps, Ntaps), dtype=np.float64)
    
    # 【修正重點一】：P 是逆矩陣，初始值必須設得很大！(例如 100.0 或 1000.0)
    P = 100.0 * np.eye(Ntaps, dtype=np.float64)

    ind = np.arange(0, Ntaps)
    squaredError = np.zeros(x.shape, dtype=np.float64)
    out = np.zeros(x.shape, dtype=np.float64)
    x = x.reshape(-1, 1).astype(np.float64)

    # 開始針對每個採樣點進行自適應疊代
    for i in range(Ntaps, x.shape[0]):
        x_vec = x[i - ind, :] # 形狀為 (Ntaps, 1)

        # 【修正重點二】：明確提取出 1x1 矩陣中的純量值 [0, 0]，避免 Numba 型態與廣播出錯
        denom = 1.0 + (1.0 / λ) * (x_vec.T @ P @ x_vec)[0, 0]

        # 計算 Kalman Gain (卡爾曼增益)
        g = ((1.0 / λ) * P @ x_vec) / denom # 形狀保持為 (Ntaps, 1)

        # 產生濾波器輸出 y
        y = np.sum(x_vec * h)

        # 計算先驗誤差 (A Priori Error)
        error = d[i] - y

        # 更新濾波器權重 (h 是 2D 向量，g 也是 2D 向量，相加形狀完全正確)
        h += g * error

        # 更新反共變異數矩陣 P
        P = (1.0 / λ) * P - (1.0 / λ) * (g @ x_vec.T @ P)
        
        # 【修正重點三】：強迫 P 矩陣對稱，消滅白噪音引發的浮點數累積誤差
        P = 0.5 * (P + P.T)

        # 紀錄當前疊代結果
        squaredError[i] = error ** 2
        out[i] = y
        H[i - Ntaps, :] = h.T.flatten()

    return out, h, squaredError, H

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
        self.setWindowTitle("RLS 主動降噪 (ANC) 模擬器")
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
        self.btn_run = QPushButton("執行 RLS 降噪處理")
        self.btn_run.setEnabled(False)
        self.btn_run.clicked.connect(self.process_anc)
        # 讓執行按鈕顯眼一點 (維持與 main_all 相同的綠色外觀)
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
    # 核心混音與 RLS 處理
    # =========================================================
    def process_anc(self):
        try:
            self.lbl_status.setText("狀態: RLS 運算中，請稍候（矩陣運算較慢）...")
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

            # 5. 模擬二次路徑 (Secondary Path) 房間響應與延遲
            path_coefficients = np.array([1.0, -0.7, 0.4, -0.2])
            room_noise = convolve(x_noise, path_coefficients, mode='same')
            
            delay = 10
            room_noise = np.concatenate([np.zeros(delay), room_noise[:-delay]])

            # 6. 線上混音：合成帶噪訊號 d(n) (即耳機外麥克風與音樂疊加)
            d_noisy = clean_signal + (0.4 * room_noise)
            d_noisy /= (np.max(np.abs(d_noisy)) + 1e-10)

            # 7. 執行 RLS
            # 註：RLS 因涉及矩陣乘法，Taps 數若設太大(如256)運算會極慢。
            # 對於 RLS 而言，通常 32~64 Taps 就能達到超越 LMS 256 Taps 的收斂效果。
            Ntaps = 64
            lam = 0.999   # 遺忘因子 (Forgetting Factor λ)，接近 1 代表穩定追蹤

            # 紀錄 RLS 開始運算時間
            start_time = time()

            # 呼叫來自 algorithms.py 的 rls_apriori
            out, h, squaredError, H = rls_apriori(x_noise, d_noisy, Ntaps, lam)

            # 紀錄 RLS 結束時間並計算總耗時與迭代數
            end_time = time()
            elapsed_time = end_time - start_time
            total_iterations = len(d_noisy)

            # 在 Terminal 輸出 RLS 專屬運算報告
            print("\n" + "="*50)
            print("[RLS 降噪報告]")
            print(f" 總運算疊代次數 (Total Iterations): {total_iterations} 點")
            print(f" 核心演算法耗時 (Elapsed Time)   : {elapsed_time:.4f} 秒")
            print(f" 濾波器階數 (Ntaps)              : {Ntaps} 階")
            print("="*50 + "\n")


            # 8. 計算 e(n) = d(n) - y(n)
            # RLS 輸出是一維化處理
            out_flat = out.flatten()
            e_clean = d_noisy - out_flat
            e_clean /= (np.max(np.abs(e_clean)) + 1e-10)

            # 9. 儲存成暫時音檔供 PyQt 播放
            wav.write(self.d_noisy_path, self.sample_rate, (d_noisy * 32767).astype(np.int16))
            wav.write(self.e_clean_path, self.sample_rate, (e_clean * 32767).astype(np.int16))

            # 啟動播放按鈕
            self.btn_play_noisy.setEnabled(True)
            self.btn_play_clean.setEnabled(True)
            self.lbl_status.setText("狀態: RLS 處理完成！可點擊下方按鈕播放。")

            # 10. 繪製收斂學習曲線
            #self.plot_learning_curve(squaredError, Ntaps)

        except Exception as e:
            QMessageBox.critical(self, "錯誤", f"處理過程中發生錯誤:\n{str(e)}")
            self.lbl_status.setText("狀態: 處理失敗。")

    # =========================================================
    # 播放功能與繪圖
    # =========================================================
    def play_audio(self, file_path):
        if os.path.exists(file_path):
            self.player.stop()
            self.player.setSource(QUrl.fromLocalFile(os.path.abspath(file_path)))
            self.player.play()

    def plot_learning_curve(self, squaredError, Ntaps):
        plt.figure(figsize=(10, 4))
        plt.plot(10 * np.log10(squaredError[Ntaps:] + 1e-10))
        plt.title("RLS Squared Error Learning Curve")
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