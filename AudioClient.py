"""
完整的音頻客戶端代碼
包含：
1. CircularQueue - 線程安全的循環隊列
2. AudioClient - 音頻客戶端核心類
3. AudioClientApp - 完整的客戶端應用程序（支持模擬音頻和麥克風輸入）
"""
import os
import socket
import queue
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
    同时接收服务器发来的语音合成结果并播放（双线程：发送线程 + 接收/播放线程）
    """

    def __init__(
            self,
            audio_queue,
            server_host: str = "127.0.0.1",
            server_port: int = 9000,
            reconnect_interval: float = 3.0,
            sample_rate: int = 16000
    ):
        self.audio_queue = audio_queue
        self.server_host = server_host
        self.server_port = server_port
        self.reconnect_interval = reconnect_interval
        self.sample_rate = sample_rate

        self.sock: Optional[socket.socket] = None
        self.running = False
        self.sender_thread: Optional[threading.Thread] = None
        self.receiver_thread: Optional[threading.Thread] = None

        # Keep at most four seconds of PCM. Backpressure preserves unread speech.
        self.playback_block = max(1, round(sample_rate * .04))
        self.playback_queue = queue.Queue(maxsize=100)
        self.capture_resume_at = 0.0
        self.playback_stream = None
        # 优化：音频缓冲区，用于累积小块音频
        self.audio_buffer = []
        self.buffer_lock = threading.Lock()
        self.buffer_target_samples = int(self.sample_rate * 0.2)  # 优化：减少到200ms，让播放更平滑，减少延迟

        # Socket 操作锁（用于保护超时设置）
        self.sock_lock = threading.Lock()

    # =========================
    # 音频可视化
    # =========================
    def _print_audio_visualization(self, audio_data, duration, data_bytes):
        """打印音频可视化信息"""
        if len(audio_data) == 0:
            return

        # 计算音频统计信息（优化：减少计算）
        max_amplitude = np.abs(audio_data).max()
        # 优化：避免创建临时数组，直接计算RMS
        rms = np.sqrt(np.mean(audio_data * audio_data))

        # 创建简单的ASCII波形（宽度60字符）
        width = 60
        height = 10

        # 降采样到显示宽度（优化：减少计算）
        if len(audio_data) > width:
            # 优化：使用整数步长代替linspace，更快
            step = len(audio_data) // width
            indices = np.arange(0, len(audio_data), step, dtype=int)[:width]
            samples = audio_data[indices]
        else:
            samples = audio_data

        # 归一化到显示高度
        normalized = (samples + 1.0) / 2.0  # 从 [-1, 1] 映射到 [0, 1]
        normalized = np.clip(normalized, 0, 1)
        y_positions = (normalized * (height - 1)).astype(int)

        # 创建ASCII波形
        waveform_lines = []
        for y in range(height - 1, -1, -1):
            line = ""
            for pos in y_positions:
                if pos == y:
                    line += "█"
                elif abs(pos - y) <= 1:
                    line += "▄" if pos > y else "▀"
                else:
                    line += " "
            waveform_lines.append(line)
        waveform = "\n".join(waveform_lines)

        # 打印信息
        print("\n" + "=" * 70)
        print(f"📥 已接收服务端音频文件")
        print(f"   字节数: {data_bytes} 字节")
        print(f"   采样点数: {len(audio_data)}")
        print(f"   时长: {duration:.2f} 秒")
        print(f"   采样率: {self.sample_rate} Hz")
        print(f"   最大振幅: {max_amplitude:.4f}")
        print(f"   RMS: {rms:.4f}")
        print(f"\n📈 波形:")
        print(waveform)
        print("=" * 70 + "\n")

    # =========================
    # 网络连接
    # =========================
    def _connect(self):
        while self.running and self.sock is None:
            try:
                conn = socket.create_connection((self.server_host, self.server_port), timeout=5)
                conn.settimeout(None)
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                with self.sock_lock:
                    if self.running:
                        self.sock = conn
                    else:
                        conn.close()
                return
            except OSError as exc:
                if self.running:
                    print(f"连接失败，将重试: {exc}")
                    time.sleep(self.reconnect_interval)

    def _close(self, expected=None):
        with self.sock_lock:
            conn = self.sock
            if conn is None or (expected is not None and conn is not expected):
                return
            self.sock = None
        try:
            conn.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        conn.close()

    @staticmethod
    def _encode_audio(audio: np.ndarray) -> bytes:
        """
        float32 → int16 → bytes（优化：减少内存分配和计算）
        """
        # 优化：使用预计算常量，避免重复计算
        FLOAT32_TO_INT16_SCALE = 32767.0
        # 优化：确保数据类型正确
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32, copy=False)
        # 优化：使用 np.clip，如果可能则inplace操作
        if audio.flags.writeable:
            audio = np.clip(audio, -1.0, 1.0, out=audio)
        else:
            audio = np.clip(audio, -1.0, 1.0)
        # 优化：直接转换，使用 tobytes() 而不是 tostring()
        audio_int16 = (audio * FLOAT32_TO_INT16_SCALE).astype(np.int16, copy=False)
        return audio_int16.tobytes()

    @staticmethod
    def _decode_audio(audio_bytes: bytes) -> np.ndarray:
        """
        bytes → int16 → float32（优化：使用预计算常量，减少内存分配）
        """
        # 优化：使用预计算常量，避免重复计算
        INT16_TO_FLOAT32_SCALE = 1.0 / 32767.0
        # 优化：直接从buffer创建，避免复制
        audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
        # 优化：直接转换，避免中间变量
        audio_float32 = audio_int16.astype(np.float32, copy=False) * INT16_TO_FLOAT32_SCALE
        return audio_float32

    # =========================
    # 发送线程
    # =========================
    def _send_loop(self):
        while self.running:
            if self.sock is None:
                self._connect()
            conn = self.sock
            if conn is None:
                continue
            try:
                chunk = self.audio_queue.get(timeout=0.1)
            except TimeoutError:
                continue
            pcm = self._encode_audio(chunk)
            if pcm:
                try:
                    conn.sendall(struct.pack(">I", len(pcm)) + pcm)
                except OSError:
                    self._close(conn)
        self.sender_thread_event.clear()

    @staticmethod
    def recv_exact(sock, n):
        """
        工業級 recv_exact：可靠接收指定字節數（硬性要求）
        連接關閉時拋出 ConnectionError，不返回 None
        优化：使用更大的接收缓冲区，减少系统调用次数
        """
        buf = bytearray(n)  # 预分配缓冲区，避免多次内存分配
        view = memoryview(buf)  # 使用memoryview避免复制
        pos = 0

        while pos < n:
            # 优化：尝试一次接收更多数据（最多256KB，减少系统调用）
            chunk_size = min(n - pos, 256 * 1024)
            chunk = sock.recv(chunk_size)
            if not chunk:
                raise ConnectionError("socket closed")
            view[pos:pos + len(chunk)] = chunk
            pos += len(chunk)

        return bytes(buf)

    def _receive_loop(self):
        self.receiver_thread_event.set()
        while self.running:
            conn = self.sock
            if conn is None:
                time.sleep(0.05)
                continue
            try:
                size, = struct.unpack(">I", self.recv_exact(conn, 4))
                if size > 10 * 1024 * 1024 or size % 2:
                    raise ValueError(f"invalid PCM16 packet length: {size}")
                if size:
                    pcm = self.recv_exact(conn, size)
                    audio = self._decode_audio(pcm)
                    self._queue_playback(audio)
            except (OSError, ValueError):
                self._close(conn)
        self.receiver_thread_event.clear()

    def _queue_playback(self, audio):
        for start in range(0, len(audio), self.playback_block):
            block = audio[start:start + self.playback_block]
            while self.running:
                try:
                    self.playback_queue.put(block, timeout=.1)
                    break
                except queue.Full:
                    continue
            else:
                return

    def _write_playback(self, stream, chunk):
        self.capture_resume_at = float("inf")
        try:
            stream.write(chunk)
        finally:
            self.capture_resume_at = time.monotonic() + float(stream.latency) + 0.3

    def _playback_loop(self):
        import sounddevice as sd
        with sd.OutputStream(samplerate=self.sample_rate, channels=1, dtype="float32", latency="low") as stream:
            while self.running:
                try:
                    chunk = self.playback_queue.get(timeout=0.2)
                except queue.Empty:
                    continue
                if chunk is not None and len(chunk):
                    self._write_playback(stream, np.asarray(chunk, dtype=np.float32).reshape(-1, 1))

    def start(self):
        """启动客户端（双线程：发送线程 + 接收/播放线程）"""
        if self.running:
            return

        self.running = True

        # 创建线程事件用于监控
        self.sender_thread_event = threading.Event()
        self.receiver_thread_event = threading.Event()
        self.playback_thread_event = threading.Event()

        # 启动发送线程
        try:
            self.sender_thread = threading.Thread(
                target=self._send_loop,
                daemon=True,
                name="AudioSender"
            )
            self.sender_thread.start()
            self.sender_thread_event.set()
            print("✅ 发送线程已启动")
        except Exception as e:
            print(f"❌ 启动发送线程失败: {e}")
            import traceback
            traceback.print_exc()

        # 启动接收线程
        try:
            self.receiver_thread = threading.Thread(
                target=self._receive_loop,
                daemon=True,
                name="AudioReceiver"
            )
            self.receiver_thread.start()
            self.receiver_thread_event.set()
            print("✅ 接收线程已启动")
        except Exception as e:
            print(f"❌ 启动接收线程失败: {e}")
            import traceback
            traceback.print_exc()

        # 启动播放线程
        try:
            self.playback_thread = threading.Thread(
                target=self._playback_loop,
                daemon=True,
                name="AudioPlayback"
            )
            self.playback_thread.start()
            self.playback_thread_event.set()
            print("✅ 播放线程已启动")
        except Exception as e:
            print(f"❌ 启动播放线程失败: {e}")
            import traceback
            traceback.print_exc()

        # 启动线程监控
        self._start_thread_monitor()

        print("🚀 AudioClient 已启动（发送线程 + 接收/播放线程）")

    def _start_thread_monitor(self):
        """启动线程监控（检测并重启死亡的线程）"""

        def monitor():
            check_interval = 2.0
            while self.running:
                time.sleep(check_interval)
                if not self.running:
                    break

                # 检查发送线程
                if self.sender_thread and not self.sender_thread.is_alive() and self.sender_thread_event.is_set():
                    print("⚠️ 发送线程已死亡！尝试重启...")
                    self.sender_thread_event.clear()
                    try:
                        self.sender_thread = threading.Thread(
                            target=self._send_loop,
                            daemon=True,
                            name="AudioSender"
                        )
                        self.sender_thread.start()
                        self.sender_thread_event.set()
                        print("✅ 发送线程已重启")
                    except Exception as e:
                        print(f"❌ 重启发送线程失败: {e}")

                # 检查接收线程（关键：确保接收线程永不死亡）
                if self.receiver_thread and not self.receiver_thread.is_alive() and self.receiver_thread_event.is_set():
                    print("⚠️ 接收线程已死亡！尝试重启...")
                    self.receiver_thread_event.clear()
                    try:
                        self.receiver_thread = threading.Thread(
                            target=self._receive_loop,
                            daemon=True,
                            name="AudioReceiver"
                        )
                        self.receiver_thread.start()
                        self.receiver_thread_event.set()
                        print("✅ 接收线程已重启")
                    except Exception as e:
                        print(f"❌ 重启接收线程失败: {e}")

                # 检查播放线程
                if self.playback_thread and not self.playback_thread.is_alive() and self.playback_thread_event.is_set():
                    print("⚠️ 播放线程已死亡！尝试重启...")
                    self.playback_thread_event.clear()
                    try:
                        self.playback_thread = threading.Thread(
                            target=self._playback_loop,
                            daemon=True,
                            name="AudioPlayback"
                        )
                        self.playback_thread.start()
                        self.playback_thread_event.set()
                        print("✅ 播放线程已重启")
                    except Exception as e:
                        print(f"❌ 重启播放线程失败: {e}")

        monitor_thread = threading.Thread(
            target=monitor,
            daemon=True,
            name="ThreadMonitor"
        )
        monitor_thread.start()

    def stop(self):
        """停止客户端"""
        if not self.running:
            return

        self.running = False

        # 停止播放流
        if self.playback_stream:
            try:
                import sounddevice as sd
                sd.stop()
            except:
                pass

        self._close()
        # 等待线程结束
        if self.sender_thread:
            self.sender_thread.join(timeout=2.0)
        if self.receiver_thread:
            self.receiver_thread.join(timeout=2.0)

        if getattr(self, "playback_thread", None):
            self.playback_thread.join(timeout=2.0)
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
            item = self._queue.popleft()
            return item

    def qsize(self):
        """獲取隊列大小"""
        with self._lock:
            return len(self._queue)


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
            chunk_duration: float = 0.5,  # 优化：从2.0秒减少到0.5秒，快速响应
            use_microphone: bool = False
    ):
        self.server_host = server_host
        self.server_port = server_port
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        self.use_microphone = use_microphone

        # 創建循環隊列
        self.audio_queue = CircularQueue(maxsize=50)

        # 創建 AudioClient
        self.audio_client = AudioClient(
            audio_queue=self.audio_queue,
            server_host=server_host,
            server_port=server_port,
            reconnect_interval=3.0,
            sample_rate=sample_rate
        )

        # 麥克風相關
        self.stream = None
        self.audio_buffer = []
        self.running = False

        # 模擬音頻相關
        self.simulate_thread = None

    def _audio_callback(self, indata, frames, time_info, status):
        """音頻輸入回調函數（用於麥克風模式）"""
        if time.monotonic() < self.audio_client.capture_resume_at:
            self.audio_buffer.clear()
            return
        if status:
            print(f"⚠️ 音頻狀態: {status}")

        try:
            # 轉換為單聲道（优化：减少计算）
            if indata.shape[1] == 1:
                audio_data = indata[:, 0]
            else:
                # 优化：使用更快的mean计算
                audio_data = np.mean(indata, axis=1, dtype=np.float32)

            # 添加到緩衝區（优化：使用列表extend，避免逐个append）
            self.audio_buffer.extend(audio_data)

            # 如果緩衝區達到指定時長，放入隊列（优化：预计算阈值）
            buffer_len = len(self.audio_buffer)
            if buffer_len / self.sample_rate >= self.chunk_duration:
                # 优化：直接创建数组，避免copy
                audio_chunk = np.array(self.audio_buffer, dtype=np.float32)
                self.audio_queue.put(audio_chunk)
                duration = buffer_len / self.sample_rate
                print(
                    f"🎤 麦克风回调：已放入音频队列: {buffer_len} 采样点 (时长: {duration:.2f}秒)")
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
                # 生成正弦波音頻（优化：预计算常量）
                # 优化：使用arange代替linspace，更快
                t = np.arange(0, num_samples, dtype=np.float32) / self.sample_rate
                # 頻率逐漸變化
                freq = 440 + (chunk_count % 10) * 50
                # 优化：预计算2*pi*freq，避免重复计算
                phase = 2 * np.pi * freq
                audio_data = np.sin(phase * t).astype(np.float32)

                # 添加一些變化，使其更真實（优化：减少内存分配）
                audio_data *= 0.5  # 降低音量
                # 优化：使用更小的噪声，减少计算
                noise = np.random.normal(0, 0.01, num_samples).astype(np.float32)
                audio_data = audio_data + noise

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
                    blocksize=int(self.sample_rate * self.chunk_duration)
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

        # 處理剩餘緩衝區（优化：避免不必要的copy）
        if self.audio_buffer:
            try:
                audio_chunk = np.array(self.audio_buffer, dtype=np.float32)
                self.audio_queue.put(audio_chunk)  # 优化：不需要copy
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
    """主函數 - 直接使用麥克風輸入"""
    # 創建客戶端應用（直接使用麥克風）
    app = AudioClientApp(
        server_host=os.getenv("COMBOT_HOST", "127.0.0.1"),
        server_port=9000,
        sample_rate=16000,
        chunk_duration=0.05,  # 每包 50 毫秒
        use_microphone=True  # 直接使用麥克風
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
