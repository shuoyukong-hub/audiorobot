"""
簡單的音頻接收服務端
接收客戶端發送的音頻數據並保存為 WAV 文件
"""

import socket
import struct
import numpy as np
import os
import time
import threading
from datetime import datetime

# =====================
# 基礎參數
# =====================
HOST = "0.0.0.0"
PORT = 9000
SAMPLE_RATE = 16000
CHANNELS = 1

# =====================
# 保存路徑
# =====================
SAVE_DIR = "./recorded_audio"
os.makedirs(SAVE_DIR, exist_ok=True)

# =====================
# 自動保存參數
# =====================
AUTO_SAVE_INTERVAL = 10  # 每10秒保存一次


def recv_exact(sock, n):
    """可靠接收指定字節數"""
    buf = bytearray(n)
    view = memoryview(buf)
    pos = 0

    while pos < n:
        chunk = sock.recv(n - pos)
        if not chunk:
            raise ConnectionError("socket closed")
        view[pos:pos + len(chunk)] = chunk
        pos += len(chunk)

    return bytes(buf)


def save_audio(audio_data: np.ndarray, filename: str):
    """保存音頻為 WAV 文件"""
    try:
        import soundfile as sf
        sf.write(filename, audio_data, SAMPLE_RATE)
        print(f"✅ 音頻已保存: {filename}")
        return True
    except ImportError:
        # 如果沒有 soundfile，使用 wave 模塊
        try:
            import wave
            # 轉換為 int16
            FLOAT32_TO_INT16_SCALE = 32767.0
            audio_int16 = (audio_data * FLOAT32_TO_INT16_SCALE).astype(np.int16)

            with wave.open(filename, 'wb') as wf:
                wf.setnchannels(CHANNELS)
                wf.setsampwidth(2)  # 16-bit = 2 bytes
                wf.setframerate(SAMPLE_RATE)
                wf.writeframes(audio_int16.tobytes())
            print(f"✅ 音頻已保存: {filename}")
            return True
        except Exception as e:
            print(f"❌ 保存音頻失敗: {e}")
            return False
    except Exception as e:
        print(f"❌ 保存音頻失敗: {e}")
        return False


def handle_client(conn, addr):
    """處理客戶端連接"""
    client_id = f"{addr[0]}:{addr[1]}"
    print(f"🎧 客戶端連接: {client_id}")

    # 音頻緩衝區（累積接收到的音頻）
    audio_chunks = []
    audio_lock = threading.Lock()
    running = True
    file_counter = 0  # 文件計數器

    def auto_save_worker():
        """自動保存工作線程（每10秒保存一次）"""
        nonlocal file_counter
        while running:
            time.sleep(AUTO_SAVE_INTERVAL)

            if not running:
                break

            with audio_lock:
                if len(audio_chunks) > 0:
                    # 合併所有音頻塊
                    full_audio = np.concatenate(audio_chunks)
                    total_duration = len(full_audio) / SAMPLE_RATE

                    # 生成文件名（帶時間戳和序號）
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    file_counter += 1
                    filename = os.path.join(SAVE_DIR, f"audio_{client_id.replace(':', '_')}_{timestamp}_{file_counter:04d}.wav")

                    print(f"\n💾 [{client_id}] 自動保存 (#{file_counter}):")
                    print(f"   音頻塊數: {len(audio_chunks)}")
                    print(f"   採樣點: {len(full_audio)}")
                    print(f"   時長: {total_duration:.2f}秒")
                    print(f"   路徑: {filename}")

                    # 保存音頻文件
                    if save_audio(full_audio, filename):
                        # 清空緩衝區（已保存）
                        audio_chunks.clear()
                    print()

    # 啟動自動保存線程
    save_thread = threading.Thread(target=auto_save_worker, daemon=True)
    save_thread.start()

    try:
        # 設置 TCP 選項
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        print(f"📥 [{client_id}] 開始接收音頻（每 {AUTO_SAVE_INTERVAL} 秒自動保存）...")
        start_time = time.time()

        # 接收音頻塊
        while True:
            # 接收長度頭
            try:
                header = recv_exact(conn, 4)
            except ConnectionError:
                break

            length = struct.unpack(">I", header)[0]

            if length == 0:
                continue
            if length > 10 * 1024 * 1024:
                print(f"⚠️ [{client_id}] 數據包過大")
                break

            # 接收音頻數據
            try:
                payload = recv_exact(conn, length)
            except ConnectionError:
                break

            # 解碼音頻數據（int16 bytes -> float32 numpy array）
            try:
                # 檢查1：PCM 16bit對齊（每個int16樣本2字節）
                if len(payload) % 2 != 0:
                    print(f"⚠️ [{client_id}] PCM邊界破壞：音頻數據長度不是2的倍數 ({len(payload)} 字節)")
                    # 丟棄最後一個字節，確保16bit對齊
                    payload = payload[:-1]
                    if len(payload) == 0:
                        continue
                    print(f"   已修正：丟棄1字節，當前長度: {len(payload)}")

                # 檢查2：確保數據類型一致（int16，2字節/樣本）
                if len(payload) < 2:
                    print(f"⚠️ [{client_id}] 數據太短，無法解碼（至少需要2字節）")
                    continue

                # 解碼：bytes → int16 → float32
                INT16_TO_FLOAT32_SCALE = 1.0 / 32767.0
                audio_int16 = np.frombuffer(payload, dtype=np.int16)
                audio_data = audio_int16.astype(np.float32, copy=False) * INT16_TO_FLOAT32_SCALE

                # 檢查3：驗證採樣率和通道數一致性
                if len(audio_data) > 0:
                    # 驗證數據範圍（float32應該在-1.0到1.0之間）
                    if np.any(np.abs(audio_data) > 1.5):  # 允許一些誤差
                        print(f"⚠️ [{client_id}] 音頻數據範圍異常，可能存在編碼問題")

                    with audio_lock:
                        audio_chunks.append(audio_data)
                    duration = len(audio_data) / SAMPLE_RATE
                    # 減少日誌輸出，避免刷屏
                    # print(f"📥 [{client_id}] 收到音頻塊: {len(audio_data)} 採樣點 ({duration:.2f}秒)")

            except Exception as e:
                print(f"⚠️ [{client_id}] 解碼音頻數據失敗: {e}")
                import traceback
                traceback.print_exc()
                continue

    except Exception as e:
        print(f"❌ [{client_id}] 處理客戶端時出錯: {e}")
        import traceback
        traceback.print_exc()
    finally:
        running = False
        conn.close()

        # 等待自動保存線程完成當前保存
        save_thread.join(timeout=1.0)

        # 保存剩餘的音頻
        with audio_lock:
            if len(audio_chunks) > 0:
                # 合併所有音頻塊
                full_audio = np.concatenate(audio_chunks)
                total_duration = len(full_audio) / SAMPLE_RATE

                # 生成文件名（帶時間戳和序號）
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                file_counter += 1
                filename = os.path.join(SAVE_DIR, f"audio_{client_id.replace(':', '_')}_{timestamp}_{file_counter:04d}_final.wav")

                print(f"\n📊 [{client_id}] 最終保存:")
                print(f"   總音頻塊數: {len(audio_chunks)}")
                print(f"   總採樣點: {len(full_audio)}")
                print(f"   總時長: {total_duration:.2f}秒")
                print(f"   保存路徑: {filename}")

                # 保存音頻文件
                save_audio(full_audio, filename)
            else:
                print(f"⚠️ [{client_id}] 未收到任何音頻數據")

        print(f"👋 [{client_id}] 客戶端斷開\n")


def main():
    """主函數"""
    # 啟動服務器
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    try:
        server.bind((HOST, PORT))
        server.listen(5)
        print("=" * 60)
        print(f"🚀 音頻接收服務端啟動 {HOST}:{PORT}")
        print(f"📁 保存目錄: {SAVE_DIR}")
        print("等待客戶端連接...")
        print("=" * 60)

        while True:
            conn, addr = server.accept()
            client_thread = threading.Thread(
                target=handle_client,
                args=(conn, addr),
                daemon=True
            )
            client_thread.start()

    except KeyboardInterrupt:
        print("\n🛑 服務器正在關閉...")
    except Exception as e:
        print(f"❌ 服務器錯誤: {e}")
        import traceback
        traceback.print_exc()
    finally:
        server.close()
        print("✅ 服務器已關閉")


if __name__ == "__main__":
    main()

