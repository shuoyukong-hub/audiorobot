"""
完整的音頻客戶端代碼
包含：
1. CircularQueue - 線程安全的循環隊列
2. AudioClient - 音頻客戶端核心類
3. AudioClientApp - 完整的客戶端應用程序（支持模擬音頻和麥克風輸入）
"""
import socket
import threading
import time
import struct
import numpy as np
from typing import Optional
from collections import deque


class AudioClient:
    """
    AudioClient
    从循环队列中取出音频数据，通过 TCP Socket 发送到服务器
    """

    def __init__(
        self,
        audio_queue,
        server_host: str = "127.0.0.1",
        server_port: int = 9000,
        reconnect_interval: float = 3.0
    ):
        self.audio_queue = audio_queue
        self.server_host = server_host
        self.server_port = server_port
        self.reconnect_interval = reconnect_interval

        self.sock: Optional[socket.socket] = None
        self.running = False
        self.sender_thread: Optional[threading.Thread] = None

    # =========================
    # 网络连接
    # =========================
    def _connect(self):
        """建立 socket 连接"""
        while self.running:
            try:
                print(f"🔌 连接服务器 {self.server_host}:{self.server_port} ...")
                self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.sock.settimeout(5.0)  # 设置连接超时
                self.sock.connect((self.server_host, self.server_port))
                self.sock.settimeout(None)  # 连接成功后取消超时
                print("✅ 服务器连接成功")
                return
            except socket.timeout:
                print(f"❌ 连接超时，{self.reconnect_interval}s 后重试")
                self._close()
                if self.running:
                    time.sleep(self.reconnect_interval)
            except Exception as e:
                print(f"❌ 连接失败: {e}，{self.reconnect_interval}s 后重试")
                self._close()
                if self.running:
                    time.sleep(self.reconnect_interval)

    def _close(self):
        """关闭连接"""
        if self.sock:
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None

    # =========================
    # 音频编码
    # =========================
    @staticmethod
    def _encode_audio(audio: np.ndarray) -> bytes:
        """
        float32 → int16 → bytes
        """
        audio = np.clip(audio, -1.0, 1.0)
        audio_int16 = (audio * 32767).astype(np.int16)
        return audio_int16.tobytes()

    # =========================
    # 发送线程
    # =========================
    def _send_loop(self):
        """从队列取音频并发送"""
        self._connect()

        while self.running:
            try:
                # 检查连接状态
                if self.sock is None:
                    print("⚠️ Socket 未连接，尝试重连...")
                    self._connect()
                    continue

                # 从循环队列取音频
                audio_chunk = self.audio_queue.get(timeout=1.0)
                if audio_chunk is None:
                    continue

                payload = self._encode_audio(audio_chunk)

                # 数据格式: [4字节长度头] + [音频数据]
                header = struct.pack(">I", len(payload))
                self.sock.sendall(header + payload)

                print(f"📤 已发送 {len(payload)} 字节")

            except TimeoutError:
                continue
            except (BrokenPipeError, ConnectionResetError, OSError) as e:
                print(f"⚠️ 连接断开: {e}，尝试重连...")
                self._close()
                if self.running:
                    self._connect()
            except Exception as e:
                print(f"❌ 发送异常: {e}")
                self._close()
                if self.running:
                    self._connect()

        self._close()
        print("🛑 AudioClient 发送线程退出")

    # =========================
    # 对外接口
    # =========================
    def start(self):
        """启动客户端"""
        if self.running:
            return

        self.running = True
        self.sender_thread = threading.Thread(
            target=self._send_loop,
            daemon=True
        )
        self.sender_thread.start()
        print("🚀 AudioClient 已启动")

    def stop(self):
        """停止客户端"""
        if not self.running:
            return
        
        self.running = False
        if self.sender_thread:
            self.sender_thread.join(timeout=2.0)
        self._close()
        print("🛑 AudioClient 已停止")
    
    def is_connected(self) -> bool:
        """检查是否已连接"""
        return self.sock is not None and self.running


# =========================
# 循環隊列
# =========================
class CircularQueue:
    """線程安全的循環隊列"""
    
    def __init__(self, maxsize: int = 10):
        self.maxsize = maxsize
        self._queue = deque(maxlen=maxsize)
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
    
    def put(self, item):
        """將項目放入隊列（如果隊列滿則自動覆蓋最舊的項目）"""
        with self._lock:
            was_empty = len(self._queue) == 0
            self._queue.append(item)
            if was_empty:
                self._not_empty.notify()
    
    def get(self, timeout: float = None):
        """從隊列獲取項目"""
        with self._not_empty:
            if timeout is None:
                while len(self._queue) == 0:
                    self._not_empty.wait()
            else:
                end_time = time.time() + timeout
                while len(self._queue) == 0:
                    remaining = end_time - time.time()
                    if remaining <= 0:
                        raise TimeoutError("隊列為空且已超時")
                    self._not_empty.wait(remaining)
            return self._queue.popleft()


# =========================
# 完整的客戶端應用程序
# =========================
class AudioClientApp:
    """
    音頻客戶端應用程序
    支持兩種模式：
    1. 模擬音頻數據模式（用於測試）
    2. 真實麥克風輸入模式
    """
    
    def __init__(
        self,
        server_host: str = "127.0.0.1",
        server_port: int = 9000,
        sample_rate: int = 16000,
        chunk_duration: float = 2.0,
        use_microphone: bool = False
    ):
        self.server_host = server_host
        self.server_port = server_port
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        self.use_microphone = use_microphone
        
        # 創建循環隊列
        self.audio_queue = CircularQueue(maxsize=10)
        
        # 創建 AudioClient
        self.audio_client = AudioClient(
            audio_queue=self.audio_queue,
            server_host=server_host,
            server_port=server_port,
            reconnect_interval=3.0
        )
        
        # 麥克風相關
        self.stream = None
        self.audio_buffer = []
        self.running = False
        
        # 模擬音頻相關
        self.simulate_thread = None
    
    def _audio_callback(self, indata, frames, time_info, status):
        """音頻輸入回調函數（用於麥克風模式）"""
        if status:
            print(f"⚠️ 音頻狀態: {status}")
        
        try:
            # 轉換為單聲道
            audio_data = indata[:, 0] if indata.shape[1] == 1 else np.mean(indata, axis=1)
            
            # 添加到緩衝區
            self.audio_buffer.extend(audio_data)
            
            # 如果緩衝區達到指定時長，放入隊列
            if len(self.audio_buffer) / self.sample_rate >= self.chunk_duration:
                audio_chunk = np.array(self.audio_buffer, dtype=np.float32)
                self.audio_queue.put(audio_chunk.copy())
                self.audio_buffer.clear()
        except Exception as e:
            print(f"⚠️ 音頻回調錯誤: {e}")
    
    def _simulate_audio(self):
        """模擬音頻數據生成（用於測試模式）"""
        print("🎵 開始生成模擬音頻數據...")
        num_samples = int(self.sample_rate * self.chunk_duration)
        
        frequency = 440  # 起始頻率 440Hz (A4)
        chunk_count = 0
        
        while self.running:
            try:
                # 生成正弦波音頻
                t = np.linspace(0, self.chunk_duration, num_samples)
                # 頻率逐漸變化
                freq = 440 + (chunk_count % 10) * 50
                audio_data = np.sin(2 * np.pi * freq * t).astype(np.float32)
                
                # 添加一些變化，使其更真實
                audio_data *= 0.5  # 降低音量
                audio_data += np.random.normal(0, 0.01, num_samples).astype(np.float32)  # 添加噪聲
                
                self.audio_queue.put(audio_data)
                chunk_count += 1
                
                print(f"📊 生成音頻塊 #{chunk_count} (頻率: {freq}Hz)")
                time.sleep(self.chunk_duration)
                
            except Exception as e:
                print(f"❌ 模擬音頻錯誤: {e}")
                break
    
    def start(self):
        """啟動客戶端"""
        if self.running:
            print("⚠️ 客戶端已在運行")
            return
        
        print("=" * 60)
        print("🎤 音頻客戶端啟動")
        print("=" * 60)
        print(f"服務器地址: {self.server_host}:{self.server_port}")
        print(f"採樣率: {self.sample_rate} Hz")
        print(f"音頻塊時長: {self.chunk_duration} 秒")
        print(f"模式: {'麥克風輸入' if self.use_microphone else '模擬音頻數據'}")
        print("=" * 60)
        
        self.running = True
        
        # 啟動 AudioClient
        self.audio_client.start()
        
        # 等待連接建立
        time.sleep(1)
        
        if self.use_microphone:
            # 使用真實麥克風
            try:
                import sounddevice as sd
                
                self.stream = sd.InputStream(
                    callback=self._audio_callback,
                    channels=1,
                    samplerate=self.sample_rate,
                    dtype=np.float32,
                    blocksize=int(self.sample_rate * 0.5)
                )
                self.stream.start()
                print("✅ 麥克風已啟動")
            except ImportError:
                print("❌ 錯誤: 需要安裝 sounddevice 庫")
                print("   運行: pip install sounddevice")
                self.running = False
            except Exception as e:
                print(f"❌ 啟動麥克風失敗: {e}")
                self.running = False
        else:
            # 使用模擬音頻
            self.simulate_thread = threading.Thread(
                target=self._simulate_audio,
                daemon=True
            )
            self.simulate_thread.start()
            print("✅ 模擬音頻生成已啟動")
    
    def stop(self):
        """停止客戶端"""
        if not self.running:
            return
        
        print("\n正在停止客戶端...")
        self.running = False
        
        # 停止麥克風流
        if self.stream:
            try:
                self.stream.stop()
                self.stream.close()
                self.stream = None
                print("✅ 麥克風已停止")
            except Exception as e:
                print(f"⚠️ 停止麥克風時出錯: {e}")
        
        # 處理剩餘緩衝區
        if self.audio_buffer:
            try:
                audio_chunk = np.array(self.audio_buffer, dtype=np.float32)
                self.audio_queue.put(audio_chunk.copy())
                self.audio_buffer.clear()
            except Exception:
                pass
        
        # 停止 AudioClient
        self.audio_client.stop()
        
        print("✅ 客戶端已停止")
    
    def wait(self):
        """等待直到用戶中斷"""
        try:
            print("\n按 Ctrl+C 停止客戶端...\n")
            while self.running:
                time.sleep(0.1)
        except KeyboardInterrupt:
            print("\n\n收到中斷信號...")
            self.stop()


# =========================
# 主函數
# =========================
def main():
    """主函數 - 命令行入口"""
    import argparse
    
    parser = argparse.ArgumentParser(description="音頻客戶端")
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="服務器地址 (默認: 127.0.0.1)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=9000,
        help="服務器端口 (默認: 9000)"
    )
    parser.add_argument(
        "--rate",
        type=int,
        default=16000,
        help="採樣率 (默認: 16000)"
    )
    parser.add_argument(
        "--chunk",
        type=float,
        default=2.0,
        help="音頻塊時長（秒）(默認: 2.0)"
    )
    parser.add_argument(
        "--mic",
        action="store_true",
        help="使用真實麥克風輸入（默認使用模擬數據）"
    )
    
    args = parser.parse_args()
    
    # 創建客戶端應用
    app = AudioClientApp(
        server_host=args.host,
        server_port=args.port,
        sample_rate=args.rate,
        chunk_duration=args.chunk,
        use_microphone=args.mic
    )
    
    try:
        # 啟動客戶端
        app.start()
        
        if app.running:
            # 等待用戶中斷
            app.wait()
        else:
            print("❌ 客戶端啟動失敗")
            return 1
    
    except Exception as e:
        print(f"\n❌ 發生錯誤: {e}")
        import traceback
        traceback.print_exc()
        app.stop()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
