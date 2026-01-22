import os

# 禁用网络下载，强制使用本地模型
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import socket
import struct
import numpy as np
import threading
import time
import queue
from typing import Optional
import sys
import tempfile
import subprocess
import io
import json
import asyncio
import uuid

# 添加父目录到路径以便导入 memory_utils
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memory_utils import load_memory, save_memory, append_message
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer, BitsAndBytesConfig
import torch
from faster_whisper import WhisperModel
import re
import soundfile as sf
import websockets
from websockets.exceptions import ConnectionClosed, InvalidURI
from datetime import datetime

HOST = "0.0.0.0"
PORT = 9000
SAMPLE_RATE = 16000

# =====================
# 自動保存參數
# =====================
SAVE_DIR = "./recorded_audio"
AUTO_SAVE_INTERVAL = 10  # 每10秒保存一次
os.makedirs(SAVE_DIR, exist_ok=True)

# WebSocket TTS 服务器配置
TTS_WS_HOST = "127.0.0.1"
TTS_WS_PORT = 8765
TTS_WS_URL = f"ws://{TTS_WS_HOST}:{TTS_WS_PORT}"

# 模型路径配置
MODEL_PATH = r"./mod/Qwen3-4B"
VOICE_MODEL_PATH = r"./mod/faster-whisper-small"

# 系统设定
SYSTEM_PROMPT = "你是一个友好的对话伙伴。用简洁、自然的语言，就像日常聊天一样。不要输出任何表情"

# 对话管理参数
SUMMARY_TRIGGER_ROUNDS = 10  # 当用户轮数超过此值时触发摘要生成
FACT_EXTRACTION_INTERVAL = 20  # 每多少轮提取一次事实（低频调用）

# 退出命令集合（优化查找速度）
EXIT_COMMANDS = {'退出', '结束', 'quit', 'exit', 'bye', '再见'}

# 全局变量：模型和记忆（每个客户端使用独立的记忆）
models_loaded = False
tokenizer = None
model = None
voice_model = None
client_memories = {}  # 为每个客户端维护独立的记忆


def load_models():
    """加载所有模型（只加载一次）"""
    global models_loaded, tokenizer, model, voice_model

    if models_loaded:
        return

    print("=" * 60)
    print("正在加载模型...")
    print("=" * 60)

    # 加载对话模型（使用 transformers 加载方法）
    print(f"📦 加载对话模型: {MODEL_PATH}")
    try:
        # 检查 transformers 版本
        import transformers
        transformers_version = transformers.__version__
        print(f"   当前 transformers 版本: {transformers_version}")

        # Qwen3 需要 transformers >= 4.51.0
        from packaging import version
        if version.parse(transformers_version) < version.parse("4.51.0"):
            print(f"⚠️ 警告: transformers 版本 {transformers_version} 可能不支持 Qwen3")
            print(f"   建议升级到 4.51.0 或更高版本: pip install transformers>=4.51.0")
            print(f"   尝试继续加载...")

        # 使用官方加载方法，自动匹配 tokenizer 和模型
        # Qwen3 需要 trust_remote_code=True 和 local_files_only=True
        print("   正在加载 tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH,
            trust_remote_code=True,
            local_files_only=True
        )
        print("   正在加载模型（使用4-bit量化，提升1.5×~2.5×速度，减少显存）...")

        # 优化：使用4-bit量化，显著提升推理速度和减少显存占用
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,  # 计算时使用FP16
            bnb_4bit_use_double_quant=True,  # 启用双量化，进一步减少显存
        )

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            device_map="auto",
            quantization_config=bnb_config,  # 使用4-bit量化配置
            trust_remote_code=True,
            local_files_only=True
        )
        # 优化：设置为评估模式，禁用dropout等训练特性，加速推理
        model.eval()
        print("✅ 对话模型加载完成（4-bit量化模式，推理速度提升1.5×~2.5×）")
    except KeyError as e:
        if "'qwen3'" in str(e):
            print(f"\n❌ 错误: transformers 版本太旧，不支持 Qwen3 模型")
            print(f"   当前版本: {transformers.__version__}")
            print(f"   需要版本: >= 4.51.0")
            print(f"\n   解决方案:")
            print(f"   1. 升级 transformers: pip install --upgrade transformers>=4.51.0")
            print(f"   2. 或者从源代码安装最新版本: pip install git+https://github.com/huggingface/transformers")
            raise RuntimeError("transformers 版本太旧，请升级到 4.51.0 或更高版本")
        else:
            raise
    except Exception as e:
        print(f"❌ 对话模型加载失败: {e}")
        import traceback
        traceback.print_exc()
        raise

    # 加载语音识别模型（固定使用 CUDA）
    print(f"📦 加载语音识别模型: {VOICE_MODEL_PATH}")

    # 验证 CUDA 可用性
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，但配置要求使用 CUDA。请检查 GPU 驱动和 PyTorch CUDA 支持。")

    print(f"   🚀 使用 CUDA GPU 加速")
    print(f"   设备: {torch.cuda.get_device_name(0)}")
    print(f"   CUDA 版本: {torch.version.cuda}")

    # 固定使用 CUDA
    device = "cuda"
    compute_type = "float16"  # CUDA 使用 float16 获得更好性能

    try:
        voice_model = WhisperModel(VOICE_MODEL_PATH, device=device, compute_type=compute_type)
        print(f"✅ 语音识别模型加载完成 (设备: {device}, 计算类型: {compute_type})")
    except Exception as e:
        print(f"❌ 语音识别模型加载失败: {e}")
        raise

    models_loaded = True
    print("=" * 60)
    print("✅ 所有模型加载完成")
    print("=" * 60)


def recv_exact(sock, n):
    """
    工业级 recv_exact：可靠接收指定字节数（硬性要求）
    连接关闭时抛出 ConnectionError，不返回 None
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


def save_audio(audio_data: np.ndarray, filename: str):
    """保存音頻為 WAV 文件"""
    try:
        sf.write(filename, audio_data, SAMPLE_RATE)
        print(f"✅ 音頻已保存: {filename}")
        return True
    except ImportError:
        # 如果沒有 soundfile，使用 wave 模塊
        try:
            import wave
            # 轉換為 int16
            audio_int16 = (audio_data * FLOAT32_TO_INT16_SCALE).astype(np.int16)

            with wave.open(filename, 'wb') as wf:
                wf.setnchannels(1)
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


# 常量：避免重复计算
INT16_TO_FLOAT32_SCALE = 1.0 / 32767.0
FLOAT32_TO_INT16_SCALE = 32767.0

# 预编译正则表达式（提升性能）
# 优化：扩展标点符号模式，包括更多中文和英文标点符号
PUNCTUATION_PATTERN = re.compile(r'[。！？，、；：……——\.,!?;:]\s*')
FACT_LINE_CLEANUP_PATTERN = re.compile(r'^[-•\d\s.）) ]+')
WHITESPACE_PATTERN = re.compile(r'\s+')  # 用于清理响应文本


def recognize_audio(audio_data: np.ndarray) -> Optional[str]:
    """识别音频为文本（优化：降低beam_size提升速度，减少识别时间）"""
    try:
        segments, _ = voice_model.transcribe(
            audio_data,
            beam_size=1,  # 优化：从5降到1，大幅提升速度
            vad_filter=True,
            vad_parameters=dict(
                min_silence_duration_ms=200,  # 优化：从300ms减少到200ms，更快响应（目标<1秒）
                threshold=0.5,
                min_speech_duration_ms=100  # 优化：从200ms减少到100ms（目标<1秒）
            ),
            # 优化：添加更多速度优化参数
            condition_on_previous_text=False,  # 不使用前文上下文，提升速度
            word_timestamps=False,  # 不需要词级时间戳，提升速度
            compression_ratio_threshold=2.4,  # 压缩比阈值，过滤重复
            log_prob_threshold=-1.0,  # 对数概率阈值
            no_speech_threshold=0.6,  # 无语音阈值
            best_of=1,  # 只采样一次，最快速度
            temperature=0.0  # 贪婪解码，最快速度
        )

        # 优化：使用生成器表达式和过滤，减少内存分配
        texts = (segment.text.strip() for segment in segments)
        texts = [t for t in texts if t]  # 过滤空字符串
        result = " ".join(texts) if texts else None

        # 优化：过滤过短的文本（可能是误识别）
        if result and len(result.strip()) < 2:
            return None

        return result
    except Exception as e:
        print(f"❌ 语音识别错误: {e}")
        return None


def chunk_is_silent(chunk: np.ndarray, silence_threshold: float = 0.01) -> bool:
    """
    检测音频块是否为静音（优化版本）

    Args:
        chunk: 音频数据 (float32, 范围 -1.0 到 1.0)
        silence_threshold: 音量阈值，低于此值认为是静音

    Returns:
        True 如果音频块是静音，False 否则
    """
    if len(chunk) == 0:
        return True

    # 使用更高效的 RMS 计算（避免平方根，直接比较平方）
    threshold_sq = silence_threshold * silence_threshold
    rms_sq = np.mean(chunk * chunk)
    return rms_sq < threshold_sq


def build_messages(system_prompt, memory):
    """构建对话消息（优化版本）"""
    # 优化：预分配列表大小，减少扩容
    messages = [{"role": "system", "content": system_prompt}]

    # 优化：使用列表推导式，减少字符串拼接
    facts = memory.get("facts")
    if facts:
        facts_text = "已知长期事实：\n" + "\n".join(f"- {f}" for f in facts)
        messages.append({"role": "system", "content": facts_text})

    summary = memory.get("summary")
    if summary:
        messages.append({"role": "system", "content": f"以下是之前对话的摘要：{summary}"})

    messages.extend(memory.get("recent_messages", []))

    # 在最后添加明确的简体中文要求
    messages.append(
        {"role": "system", "content": ""})

    return messages


def generate_summary(old_messages, tokenizer, model):
    """将旧对话总结成摘要"""
    # 优化：使用列表join代替字符串拼接
    prompt_parts = ["请简要总结以下对话，保留关键信息：\n\n"]
    for msg in old_messages:
        role = "用户" if msg["role"] == "user" else "助手"
        prompt_parts.append(f"{role}: {msg['content']}\n")
    prompt_parts.append("\n摘要：")
    summary_prompt = "".join(prompt_parts)

    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": summary_prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    # 优化：直接指定设备，避免额外的to()调用
    model_inputs = tokenizer([text], return_tensors="pt", padding=False).to(model.device)
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.5,
        top_p=0.9,
        use_cache=True  # 优化：启用KV cache
    )

    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
    return tokenizer.decode(output_ids, skip_special_tokens=True).strip("\n")


def trim_summary(summary: str, tokenizer, max_tokens: int = 300) -> str:
    """限制摘要的 token 数量"""
    tokens = tokenizer.encode(summary, add_special_tokens=False)
    if len(tokens) <= max_tokens:
        return summary
    trimmed_tokens = tokens[:max_tokens]
    return tokenizer.decode(trimmed_tokens, skip_special_tokens=True)


# WebSocket TTS 客户端连接池（线程安全）
_tts_ws_lock = threading.Lock()
_tts_ws_connection = None
_tts_ws_loop = None
_tts_ws_thread = None

# WebSocket连接池（优化：复用连接，避免频繁创建）
_ws_connection_pool = None  # 可用连接队列（在事件循环中初始化）
_ws_pool_size = 10  # 优化：50个请求复用5~10个连接，降低握手延迟
_ws_pool_initialized = False
_ws_pool_lock = None  # 连接池锁（在事件循环中初始化）
_ws_connection_semaphore = None  # 限制并发连接数（在事件循环中初始化）
_tts_request_semaphore = None  # 限制TTS请求并发数（在事件循环中初始化）

# 客户端连接映射（request_id -> conn）
_client_connections = {}
_client_connections_lock = threading.Lock()


def _get_or_create_tts_ws_loop():
    """获取或创建 WebSocket 事件循环（在新线程中运行）"""
    global _tts_ws_loop, _tts_ws_thread

    if _tts_ws_loop is None or _tts_ws_loop.is_closed():
        def run_loop():
            global _tts_ws_loop
            _tts_ws_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(_tts_ws_loop)
            _tts_ws_loop.run_forever()

        _tts_ws_thread = threading.Thread(target=run_loop, daemon=True, name="TTSWebSocketLoop")
        _tts_ws_thread.start()
        # 等待循环创建
        while _tts_ws_loop is None:
            time.sleep(0.01)

    return _tts_ws_loop


async def _init_ws_connection_pool():
    """初始化WebSocket连接池"""
    global _ws_pool_initialized, _ws_connection_pool, _ws_pool_lock, _ws_connection_semaphore, _tts_request_semaphore

    # 在事件循环中初始化
    if _ws_connection_pool is None:
        _ws_connection_pool = asyncio.Queue(maxsize=_ws_pool_size * 2)
        _ws_pool_lock = asyncio.Lock()
        _ws_connection_semaphore = asyncio.Semaphore(10)  # 优化：减少到10，与连接池大小匹配
        _tts_request_semaphore = asyncio.Semaphore(50)  # 优化：保持50，支持50个并发TTS请求

    async with _ws_pool_lock:
        if _ws_pool_initialized:
            return
        _ws_pool_initialized = True

        # 预创建连接池（失败不影响，连接会在需要时创建）
        print(f"🔌 [TTS] 初始化WebSocket连接池（目标大小: {_ws_pool_size}）...")
        success_count = 0
        for i in range(_ws_pool_size):
            try:
                ws = await _create_new_ws_connection()
                await _ws_connection_pool.put(ws)
                success_count += 1
            except Exception as e:
                print(f"⚠️ [TTS] 初始化连接池失败（{i + 1}/{_ws_pool_size}）: {e}")
                # 继续尝试创建其他连接，不中断
                continue
        print(f"✅ [TTS] 连接池初始化完成（成功: {success_count}/{_ws_pool_size}）")


async def _create_new_ws_connection(max_retries=5, retry_delay=0.5):
    """创建新的WebSocket连接（增加重试次数和超时，提高稳定性）"""
    last_error = None
    for attempt in range(max_retries):
        try:
            print(f"🔌 创建新的 TTS WebSocket 连接: {TTS_WS_URL} (尝试 {attempt + 1}/{max_retries})")
            # 优化：增加超时和ping间隔，提高连接稳定性
            ws = await asyncio.wait_for(
                websockets.connect(
                    TTS_WS_URL,
                    ping_interval=20,  # 优化：从30秒减少到20秒，更快检测断开
                    ping_timeout=10,  # 保持10秒
                    close_timeout=5,  # 优化：从2秒增加到5秒，给更多时间关闭
                    open_timeout=5  # 添加：连接超时5秒
                ),
                timeout=10.0  # 添加：总超时10秒
            )
            # 验证连接
            if await _is_ws_connection_valid(ws):
                print("✅ TTS WebSocket 连接创建成功并验证通过")
                return ws
            else:
                print("⚠️ TTS WebSocket 连接创建但验证失败，关闭连接")
                try:
                    await ws.close()
                except:
                    pass
                raise Exception("连接验证失败")
        except (asyncio.TimeoutError, ConnectionRefusedError, OSError, Exception) as e:
            last_error = e
            if attempt < max_retries - 1:
                wait_time = retry_delay * (1.5 ** attempt)  # 指数退避
                print(f"⚠️ [TTS] WebSocket连接失败（尝试 {attempt + 1}/{max_retries}），{wait_time:.2f}秒后重试: {e}")
                await asyncio.sleep(wait_time)
            else:
                print(f"❌ [TTS] WebSocket连接失败，已重试{max_retries}次: {e}")
                raise
    if last_error:
        raise last_error


async def _get_ws_connection():
    """从连接池获取WebSocket连接（增加验证和重试，提高稳定性）"""
    # 初始化连接池（如果未初始化）
    if not _ws_pool_initialized:
        await _init_ws_connection_pool()

    max_attempts = 3  # 最多尝试3次
    for attempt in range(max_attempts):
        # 尝试从池中获取连接（非阻塞）
        try:
            ws = _ws_connection_pool.get_nowait()
            # 验证连接是否有效（异步验证）
            if await _is_ws_connection_valid(ws):
                return ws
            else:
                # 连接无效，关闭并创建新连接
                print(f"⚠️ [TTS] 连接池中的连接无效，创建新连接")
                try:
                    await ws.close()
                except:
                    pass
                ws = await _create_new_ws_connection()
                return ws
        except asyncio.QueueEmpty:
            # 池为空，使用信号量控制并发创建
            async with _ws_connection_semaphore:
                # 再次尝试从池中获取（可能其他协程刚放回）
                try:
                    ws = _ws_connection_pool.get_nowait()
                    if await _is_ws_connection_valid(ws):
                        return ws
                    else:
                        try:
                            await ws.close()
                        except:
                            pass
                except asyncio.QueueEmpty:
                    pass
                # 创建新连接（带重试）
                try:
                    ws = await _create_new_ws_connection()
                    return ws
                except Exception as e:
                    if attempt < max_attempts - 1:
                        print(f"⚠️ [TTS] 创建WebSocket连接失败（尝试 {attempt + 1}/{max_attempts}）: {e}")
                        await asyncio.sleep(0.5 * (attempt + 1))  # 递增等待
                        continue
                    else:
                        print(f"❌ [TTS] 创建WebSocket连接失败: {e}")
                        raise


def _is_ws_closed(ws):
    """安全地检查WebSocket连接是否已关闭（兼容不同版本，同步函数）"""
    if ws is None:
        return True
    # 方法1：检查 closed 属性（如果存在）- websockets 库的标准属性
    if hasattr(ws, 'closed'):
        try:
            return ws.closed
        except AttributeError:
            pass
    # 方法2：检查 close_code（连接关闭后通常非None）- 更可靠的方法
    if hasattr(ws, 'close_code'):
        try:
            return ws.close_code is not None
        except AttributeError:
            pass
    # 方法3：检查 state 属性
    if hasattr(ws, 'state'):
        try:
            # websockets 库可能有 state 属性
            if hasattr(ws.state, 'name'):
                return ws.state.name == 'CLOSED'
        except:
            pass
    # 默认认为连接有效（如果无法判断，让后续操作来验证）
    return False


async def _is_ws_connection_valid(ws):
    """验证 WebSocket 连接是否有效（异步，更可靠）"""
    if ws is None:
        return False
    try:
        # 方法1：检查 closed 属性
        if hasattr(ws, 'closed'):
            if ws.closed:
                return False
        # 方法2：检查 close_code
        if hasattr(ws, 'close_code'):
            if ws.close_code is not None:
                return False
        # 方法3：尝试发送 ping（如果支持，但websockets库会自动处理ping/pong）
        # 这里只做基本检查，不主动ping（避免干扰）
        return True
    except Exception as e:
        # 如果检查过程中出现异常，认为连接无效
        return False


async def _return_ws_connection(ws):
    """将WebSocket连接归还到连接池"""
    if ws is None or _is_ws_closed(ws):
        return  # 连接已关闭，不归还

    try:
        # 非阻塞方式放回连接池
        _ws_connection_pool.put_nowait(ws)
    except asyncio.QueueFull:
        # 池已满，关闭连接
        try:
            await ws.close()
        except Exception:
            pass


async def _create_tts_ws_connection():
    """获取WebSocket连接（优化：从连接池获取，复用连接）"""
    try:
        ws = await _get_ws_connection()
        return ws
    except Exception as e:
        print(f"❌ TTS WebSocket 连接失败: {e}")
        raise


def send_text_to_tts_service(text: str, conn=None):
    """
    通过 WebSocket 发送文本到 TTS 服务（完全异步，不阻塞调用线程）

    关键优化：TTS 异步 + 流式播放，不阻塞推理线程
    - 使用 asyncio.run_coroutine_threadsafe 实现完全异步
    - TTS 请求排队处理，不阻塞接收线程
    - 音频流式返回，立即转发给客户端

    Args:
        text: 要合成的文本
        conn: 客户端 socket 连接（用于后续转发音频）
    """
    if not text or not text.strip():
        return

    try:
        # 热路径优化：减少日志输出（TTS调用频繁）

        # 获取事件循环
        loop = _get_or_create_tts_ws_loop()

        # 创建请求ID
        request_id = str(uuid.uuid4())

        # 保存客户端连接（如果提供）
        if conn:
            with _client_connections_lock:
                _client_connections[request_id] = conn

        if not text or not text.strip():
            # 如果文本为空，跳过此请求
            return

        # 构建请求消息
        request = {
            'text': text,
            'request_id': request_id
        }

        # 异步发送（完全非阻塞，不等待返回）
        # 使用 run_coroutine_threadsafe 确保不阻塞当前线程
        # TTS 处理在独立的事件循环中异步执行
        asyncio.run_coroutine_threadsafe(
            _send_text_async(request),
            loop
        )

        # 注意：这里不等待 TTS 返回，函数立即返回
        # TTS 音频会在 _send_text_async 中流式接收并转发

    except Exception as e:
        print(f"⚠️ 发送文本到 TTS 服务失败: {e}")
        import traceback
        traceback.print_exc()


async def _send_text_async(request: dict):
    """异步发送文本到 TTS 服务，并等待音频返回（流式传输，增加重试机制提高稳定性）"""
    ws = None
    # 优化：预分配header缓冲区（4字节）
    header_buffer = bytearray(4)
    max_retries = 3  # 最多重试3次
    send_buffer = bytearray()  # 移到外层作用域，用于重试时保持状态

    for retry in range(max_retries):
        try:
            # 优化：使用信号量限制并发请求数
            if _tts_request_semaphore is None:
                await _init_ws_connection_pool()

            # 确保信号量已初始化
            if _tts_request_semaphore is None:
                print(f"⚠️ [TTS] 信号量未初始化，跳过此请求")
                return

            # 如果信号量已满，重试（优化：增加超时时间）
            try:
                await asyncio.wait_for(_tts_request_semaphore.acquire(), timeout=0.1)  # 优化：从0.01秒增加到0.1秒
            except asyncio.TimeoutError:
                if retry < max_retries - 1:
                    await asyncio.sleep(0.1)
                    continue
                return

            # 从连接池获取WebSocket连接（增加超时）
            try:
                ws = await asyncio.wait_for(_create_tts_ws_connection(), timeout=2.0)  # 优化：从0.1秒增加到2.0秒
            except asyncio.TimeoutError:
                if retry < max_retries - 1:
                    print(f"⚠️ [TTS] 获取连接超时，重试 {retry + 1}/{max_retries}")
                    await asyncio.sleep(0.5)
                    continue
                print(f"⚠️ [TTS] 获取连接超时，跳过此请求")
                return

            # 验证连接在使用前是否有效
            if not await _is_ws_connection_valid(ws):
                print(f"⚠️ [TTS] 连接无效，重新创建")
                try:
                    await ws.close()
                except:
                    pass
                if retry < max_retries - 1:
                    await asyncio.sleep(0.5)
                    continue
                else:
                    raise Exception("无法获取有效连接")

            # 发送请求
            request_json = json.dumps(request)
            request_id = request.get('request_id')
            text_to_send = request.get('text', '')
            # 优化4: 减少日志输出，提升速度（只在调试时启用）
            try:
                await ws.send(request_json)
            except Exception as e:
                print(f"❌ [TTS] 发送请求失败: {e}")
                if retry < max_retries - 1:
                    try:
                        await ws.close()
                    except:
                        pass
                    await asyncio.sleep(0.5 * (retry + 1))
                    continue
                import traceback
                traceback.print_exc()
                raise

            # 等待响应（先接收 JSON 元数据）
            # 优化：减少日志输出，提升速度
            try:
                response_json = await ws.recv()
                response = json.loads(response_json)
            except Exception as e:
                print(f"❌ [TTS] 接收TTS响应失败: {e}")
                if retry < max_retries - 1:
                    try:
                        await ws.close()
                    except:
                        pass
                    await asyncio.sleep(0.5 * (retry + 1))
                    continue
                import traceback
                traceback.print_exc()
                raise

            if response.get('status') != 'success':
                error_msg = response.get('message', '未知错误')
                print(f"❌ TTS 服务器返回错误: {error_msg}")
                # 清理客户端连接
                with _client_connections_lock:
                    _client_connections.pop(request_id, None)
                # 如果服务器错误，不重试（可能是业务逻辑错误）
                return

            # 获取采样率（流式传输模式）
            # 优化：确保使用TTS服务返回的实际采样率，避免采样率不匹配导致音频损坏
            sample_rate = response.get('sample_rate', SAMPLE_RATE)
            target_sample_rate = SAMPLE_RATE
            needs_resample = sample_rate != target_sample_rate
            # 优化4: 减少日志输出（只在采样率不匹配时警告）
            if needs_resample:
                print(
                    f"⚠️ [TTS转发] 采样率不匹配：TTS={sample_rate}Hz, 目标={target_sample_rate}Hz，将进行重采样（延迟200-500ms）")

            # 获取客户端连接
            with _client_connections_lock:
                conn = _client_connections.pop(request_id, None)

            # 如果成功到达这里，跳出重试循环，开始接收音频流
            break
        except (ConnectionClosed, websockets.exceptions.ConnectionClosed) as e:
            print(f"⚠️ TTS WebSocket 连接已关闭（重试 {retry + 1}/{max_retries}）: {e}")
            if ws:
                try:
                    await ws.close()
                except:
                    pass
            if retry < max_retries - 1:
                await asyncio.sleep(0.5 * (retry + 1))  # 递增等待
                continue
            else:
                print(f"❌ [TTS] 连接关闭，已重试{max_retries}次，放弃此请求")
                request_id = request.get('request_id')
                with _client_connections_lock:
                    _client_connections.pop(request_id, None)
                return
        except Exception as e:
            print(f"❌ [TTS] WebSocket 通信错误（重试 {retry + 1}/{max_retries}）: {e}")
            if ws:
                try:
                    await ws.close()
                except:
                    pass
            if retry < max_retries - 1:
                await asyncio.sleep(0.5 * (retry + 1))
                continue
            else:
                import traceback
                traceback.print_exc()
                request_id = request.get('request_id')
                with _client_connections_lock:
                    _client_connections.pop(request_id, None)
                raise
        finally:
            # 如果重试失败，释放信号量
            if retry == max_retries - 1 and _tts_request_semaphore is not None:
                _tts_request_semaphore.release()

    # 如果所有重试都失败，返回
    if ws is None:
        request_id = request.get('request_id')
        with _client_connections_lock:
            _client_connections.pop(request_id, None)
        return

    # 初始化 send_buffer（在重试成功后）
    send_buffer = bytearray()

    if not conn:
        # print(f"⚠️ 未找到客户端连接: request_id={request_id}")
        # 清空剩余流式数据
        try:
            while True:
                message = await ws.recv()
                # 检查是否是结束标记
                try:
                    end_marker = json.loads(message)
                    if end_marker.get('status') == 'end':
                        break
                except (json.JSONDecodeError, UnicodeDecodeError):
                    # 不是JSON，是音频数据，继续接收
                    continue
        except Exception:
            pass
        # 关闭 WebSocket 连接
        if ws:
            try:
                await ws.close()
            except Exception:
                pass
        return

    # 流式接收音频块并立即转发（参考新建文件夹/server.py的实现）
    chunk_count = 0
    total_bytes = 0
    # 优化：减少累积时间，快速转发（目标<1秒）
    # 注意：send_buffer已在上面定义，这里不再重复定义
    TARGET_BUFFER_SIZE = int(SAMPLE_RATE * 2 * 0.005)  # 优化：后续块5ms转发（进一步减少延迟，目标<1秒）
    MIN_FIRST_CHUNK_SIZE = 0  # 优化：第一个块立即转发，不等待累积（并行流式生成）
    last_send_time = time.time()
    is_first_chunk = True  # 标记是否为第一个音频块

    try:
        print(f"📥 [TTS转发] 开始接收音频流...")
        while True:
            # 接收音频块或结束标记（参考新建文件夹/server.py，不使用超时）
            try:
                message = await ws.recv()
                print(
                    f"📥 [TTS转发] 收到消息: 类型={type(message)}, 长度={len(message) if hasattr(message, '__len__') else 'N/A'}")
            except Exception as e:
                print(f"❌ [TTS转发] 接收消息失败: {e}")
                import traceback
                traceback.print_exc()
                # 检查连接状态
                if _is_ws_closed(ws):
                    print(f"⚠️ [TTS转发] WebSocket连接已关闭")
                # 修复：在异常退出前发送剩余缓冲区数据
                if len(send_buffer) > 0 and conn:
                    try:
                        struct.pack_into(">I", header_buffer, 0, len(send_buffer))
                        conn.sendall(header_buffer + send_buffer)
                        total_bytes += len(send_buffer)
                        print(f"📤 [TTS转发] 异常退出前发送剩余缓冲区: {len(send_buffer)} 字节")
                        send_buffer.clear()
                    except Exception as send_err:
                        print(f"⚠️ [TTS转发] 发送剩余缓冲区失败: {send_err}")
                break

            # 检查是否是结束标记（JSON格式）- 参考新建文件夹/server.py
            # 优化：先检查消息类型，如果是bytes且长度较大，直接作为音频处理
            if isinstance(message, bytes):
                # 尝试解码为字符串（检查是否是JSON）
                is_json = False
                try:
                    message_str = message.decode('utf-8')
                    # 如果能解码，尝试解析为JSON
                    try:
                        end_marker = json.loads(message_str)
                        if end_marker.get('status') == 'end':
                            is_json = True
                            # 发送剩余缓冲区数据
                            if len(send_buffer) > 0:
                                struct.pack_into(">I", header_buffer, 0, len(send_buffer))
                                conn.sendall(header_buffer + send_buffer)
                                total_bytes += len(send_buffer)
                                print(f"📤 [TTS转发] 发送剩余缓冲区: {len(send_buffer)} 字节")
                            print(f"✅ [TTS转发] TTS传输完成: 共 {chunk_count} 个音频块, 总计 {total_bytes} 字节")
                            break
                    except json.JSONDecodeError:
                        # 不是JSON，是音频数据
                        pass
                except UnicodeDecodeError:
                    # 无法解码为UTF-8，肯定是音频数据
                    pass

                # 如果不是JSON，处理音频数据
                if not is_json:
                    audio_bytes = message
                    chunk_count += 1

                    # 如果采样率不是 16000，需要重采样
                    if needs_resample:
                        # 优化：使用更高效的转换方式，确保重采样质量
                        audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
                        audio_float32 = audio_int16.astype(np.float32, copy=False) * INT16_TO_FLOAT32_SCALE

                        try:
                            from scipy import signal
                            # 优化：使用高质量重采样，确保音频质量
                            # 使用resample_poly进行更高质量的重采样（避免FFT导致的相位问题）
                            num_samples = int(len(audio_float32) * target_sample_rate / sample_rate)
                            if num_samples > 0:
                                # 计算重采样比例（使用最简分数）
                                from fractions import Fraction
                                ratio = Fraction(target_sample_rate, sample_rate)
                                # 使用resample_poly进行高质量重采样
                                if hasattr(signal, 'resample_poly'):
                                    audio_float32 = signal.resample_poly(audio_float32, ratio.numerator,
                                                                         ratio.denominator)
                                else:
                                    # 如果没有resample_poly，使用resample（但质量较低）
                                    audio_float32 = signal.resample(audio_float32, num_samples)
                                # 优化：使用更高效的转换方式
                                audio_float32 = np.clip(audio_float32, -1.0, 1.0)
                                audio_int16 = (audio_float32 * FLOAT32_TO_INT16_SCALE).astype(np.int16, copy=False)
                                audio_bytes = audio_int16.tobytes()
                            else:
                                print(f"⚠️ [TTS转发] 重采样后样本数为0，跳过此块")
                                continue
                        except ImportError:
                            # 如果没有 scipy，使用简单的线性插值
                            old_len = len(audio_float32)
                            new_len = int(old_len * target_sample_rate / sample_rate)
                            if new_len > 0:
                                old_indices = np.linspace(0, old_len - 1, old_len, dtype=np.float32)
                                new_indices = np.linspace(0, old_len - 1, new_len, dtype=np.float32)
                                audio_float32 = np.interp(new_indices, old_indices, audio_float32)
                                # 优化：使用更高效的转换方式
                                audio_float32 = np.clip(audio_float32, -1.0, 1.0)
                                audio_int16 = (audio_float32 * FLOAT32_TO_INT16_SCALE).astype(np.int16, copy=False)
                                audio_bytes = audio_int16.tobytes()
                            else:
                                print(f"⚠️ [TTS转发] 重采样后样本数为0，跳过此块")
                                continue
                        except Exception as e:
                            # 如果重采样失败，跳过此块并记录错误
                            print(f"⚠️ [TTS转发] 重采样失败: {e}，跳过此块")
                            continue

                    # 优化：累积到缓冲区
                    send_buffer.extend(audio_bytes)

                    # 优化4: 减少日志输出，提升速度（只在必要时打印）

                    # 优化：第一个块快速转发（20ms即转发），后续块50ms或超时50ms转发 - 参考新建文件夹/server.py
                    current_time = time.time()
                    should_send = False

                    if is_first_chunk:
                        # 优化3: 首包大小限制为10ms，减少首包延迟（根据优化建议）
                        # 首包10ms = 16000 * 2 * 0.01 = 320字节
                        MIN_FIRST_CHUNK_BYTES = int(SAMPLE_RATE * 2 * 0.01)  # 10ms音频
                        if len(send_buffer) >= MIN_FIRST_CHUNK_BYTES:
                            should_send = True
                            is_first_chunk = False
                            # 优化4: 减少日志输出
                    else:
                        # 后续块：达到10ms或超时10ms转发（进一步减少延迟）
                        should_send = (len(send_buffer) >= TARGET_BUFFER_SIZE) or \
                                      (len(send_buffer) > 0 and (
                                                  current_time - last_send_time) > 0.01)  # 优化：10ms超时（进一步减少延迟）

                    if should_send:
                        struct.pack_into(">I", header_buffer, 0, len(send_buffer))
                        conn.sendall(header_buffer + send_buffer)
                        total_bytes += len(send_buffer)
                        # 优化4: 减少日志输出，提升速度
                        send_buffer.clear()
                        last_send_time = current_time
            elif isinstance(message, str):
                # 字符串消息，尝试解析为JSON（end标记）
                try:
                    end_marker = json.loads(message)
                    if end_marker.get('status') == 'end':
                        # 发送剩余缓冲区数据
                        if len(send_buffer) > 0:
                            struct.pack_into(">I", header_buffer, 0, len(send_buffer))
                            conn.sendall(header_buffer + send_buffer)
                            total_bytes += len(send_buffer)
                            print(f"📤 [TTS转发] 发送剩余缓冲区: {len(send_buffer)} 字节")
                        print(f"✅ [TTS转发] TTS传输完成: 共 {chunk_count} 个音频块, 总计 {total_bytes} 字节")
                        break
                except json.JSONDecodeError:
                    # 不是JSON，跳过
                    print(f"⚠️ [TTS转发] 收到无法解析的字符串消息: {message[:50]}...")
                    continue
            else:
                print(f"⚠️ [TTS转发] 收到未知类型消息: {type(message)}, 跳过")
                continue

            # 修复：在每次循环迭代后，检查是否有剩余数据需要发送（防止最后的小块数据丢失）
            # 如果缓冲区有数据且距离上次发送超过50ms，强制发送
            if len(send_buffer) > 0:
                current_time = time.time()
                if (current_time - last_send_time) > 0.05:  # 50ms超时，确保最后的数据被发送
                    struct.pack_into(">I", header_buffer, 0, len(send_buffer))
                    conn.sendall(header_buffer + send_buffer)
                    total_bytes += len(send_buffer)
                    print(f"📤 [TTS转发] 循环中强制发送剩余缓冲区: {len(send_buffer)} 字节")
                    send_buffer.clear()
                    last_send_time = current_time

    except Exception as e:
        print(f"❌ 流式接收音频失败: {e}")
        import traceback
        traceback.print_exc()
        # 修复：在异常退出前发送剩余缓冲区数据
        if len(send_buffer) > 0 and conn:
            try:
                struct.pack_into(">I", header_buffer, 0, len(send_buffer))
                conn.sendall(header_buffer + send_buffer)
                total_bytes += len(send_buffer)
                print(f"📤 [TTS转发] 异常退出前发送剩余缓冲区: {len(send_buffer)} 字节")
                send_buffer.clear()
            except Exception as send_err:
                print(f"⚠️ [TTS转发] 发送剩余缓冲区失败: {send_err}")
    finally:
        # 修复：确保循环退出前发送所有剩余数据
        if len(send_buffer) > 0 and conn:
            try:
                struct.pack_into(">I", header_buffer, 0, len(send_buffer))
                conn.sendall(header_buffer + send_buffer)
                total_bytes += len(send_buffer)
                print(f"📤 [TTS转发] 循环退出前发送剩余缓冲区: {len(send_buffer)} 字节")
                send_buffer.clear()
            except Exception as send_err:
                print(f"⚠️ [TTS转发] 发送剩余缓冲区失败: {send_err}")
        # 优化：不要在TTS线程里 close websocket（根据最佳实践）
        # WS关闭的职责应该是：客户端主动close，或服务端发完end后等客户端close
        # 不在这里主动关闭，让客户端或服务端在收到end后处理

    # 函数末尾清理：释放信号量和归还连接
    # 优化：释放信号量
    if _tts_request_semaphore is not None:
        _tts_request_semaphore.release()

    # 优化：将连接归还到连接池，实现连接复用（50个请求复用5~10个连接）
    # 注意：流式传输完成后，连接可以复用，但需要检查连接是否仍然有效
    if ws is not None:
        # 检查连接是否仍然有效（异步验证）
        try:
            if await _is_ws_connection_valid(ws):
                await _return_ws_connection(ws)
            else:
                # 连接无效，关闭它
                try:
                    await ws.close()
                except:
                    pass
        except Exception as e:
            # 验证失败，关闭连接
            print(f"⚠️ [TTS] 验证连接时出错: {e}")
            try:
                await ws.close()
            except:
                pass
        # 如果连接已关闭，不需要归还（连接池会自动创建新连接）


def extract_facts(messages, tokenizer, model):
    """从对话中提取长期不变的事实（如身份、目标、环境）"""
    # 优化：使用列表join代替字符串拼接
    prompt_parts = ["请从以下对话中提取【长期不变的事实】(如身份、目标、环境)。如果没有,返回空。\n\n"]
    for m in messages:
        role = "用户" if m["role"] == "user" else "助手"
        prompt_parts.append(f"{role}: {m['content']}\n")
    prompt_parts.append("\n事实列表:")
    prompt = "".join(prompt_parts)

    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )
    # 优化：直接指定设备，避免额外的to()调用
    model_inputs = tokenizer([text], return_tensors="pt", padding=False).to(model.device)
    generated_ids = model.generate(**model_inputs, max_new_tokens=128, use_cache=True)
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
    result = tokenizer.decode(output_ids, skip_special_tokens=True)
    # 提取事实列表，去除每行的列表符号（优化：使用预编译正则表达式）
    facts = []
    for line in result.splitlines():
        line = FACT_LINE_CLEANUP_PATTERN.sub('', line.strip())
        if line:
            facts.append(line)
    return facts


def process_conversation_streaming(user_input: str, client_id: str, conn=None):
    """
    处理多轮对话（流式输出，遇到标点符号就发送给TTS）

    关键优化：TTS 异步排队，不阻塞推理线程
    - LLM token 流式生成
    - 每遇到标点符号立即发送给 TTS（异步，不等待）
    - TTS 排队处理，不阻塞接收线程
    - 实现：Whisper完成 → LLM token流出 → TTS排队（不阻塞接收）
    """
    # 获取或创建客户端记忆
    if client_id not in client_memories:
        client_memories[client_id] = load_memory()

    memory = client_memories[client_id]

    # 添加用户消息
    append_message(memory, "user", user_input)

    # 统计用户轮数
    user_rounds = sum(1 for m in memory["recent_messages"] if m["role"] == "user")

    # 低频提取事实（例如每20轮调用一次）
    if user_rounds % FACT_EXTRACTION_INTERVAL == 0 and user_rounds > 0:
        print(f"📊 提取长期事实（第 {user_rounds} 轮）...")
        new_facts = extract_facts(memory["recent_messages"], tokenizer, model)
        # 只添加新的事实，避免重复
        for f in new_facts:
            if f not in memory["facts"]:
                memory["facts"].append(f)
        if new_facts:
            print(f"✅ 提取到 {len(new_facts)} 个新事实")

    # 当超过阈值时，生成摘要并压缩
    if user_rounds >= SUMMARY_TRIGGER_ROUNDS:
        print(f"📝 对话历史过长（{user_rounds} 轮），正在生成摘要...")
        new_summary = generate_summary(memory["recent_messages"], tokenizer, model)
        old_summary = memory.get("summary", "")
        merged_summary = f"{old_summary}\n{new_summary}" if old_summary else new_summary
        memory["summary"] = trim_summary(merged_summary, tokenizer, max_tokens=300)
        # 只保留最近2轮对话，其余压缩到摘要中
        memory["recent_messages"] = memory["recent_messages"][-2:]
        print(f"✅ 摘要已生成：{memory['summary'][:100]}...\n")
        # 保存更新后的记忆
        save_memory(memory)

    # 构建消息
    messages = build_messages(SYSTEM_PROMPT, memory)

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    text = text

    model_inputs = tokenizer([text], return_tensors="pt", padding=False).to(model.device)

    # 创建流式输出器
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    generation_kwargs = {
        **model_inputs,
        "max_new_tokens": 256,  # 修复：增加到256，确保完整输出（32太小导致截断）
        "do_sample": False,  # 优化：使用贪婪解码（最快速度），不采样
        "repetition_penalty": 1.05,  # 优化：从1.1降低到1.05，减少计算开销
        "streamer": streamer,
        "use_cache": True,
        "pad_token_id": tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id  # 添加：明确指定EOS token，让模型自然结束
    }

    # 优化：使用torch.no_grad()加速推理，禁用梯度计算
    def generate_with_no_grad():
        with torch.no_grad():
            model.generate(**generation_kwargs)

    generation_thread = threading.Thread(target=generate_with_no_grad)
    generation_thread.start()

    # 流式输出，每遇到标点就发送给 TTS
    current_chunk = ""
    response_parts = []
    first_sentence_sent = False  # 优化：标记是否已发送第一个句子

    for new_text in streamer:
        if not new_text:
            continue

        current_chunk += new_text
        response_parts.append(new_text)

        # 优化：每遇到标点符号就立即发送给TTS（不按字符数截断，只按标点符号分段）
        match = PUNCTUATION_PATTERN.search(current_chunk)
        if match:
            end_pos = match.end()
            sentence_to_send = current_chunk[:end_pos].strip()
            if sentence_to_send:
                # 打印LLM输出的句子
                print(f"💬 [{client_id}] LLM输出: {sentence_to_send}")
                # ✅ TTS 异步排队：每句直接发送给 TTS（完全非阻塞）
                # 即使 TTS 网络抖动，也不会阻塞推理线程
                # 关键：不按字符数截断，只按标点符号分段
                if conn:
                    tts_start = time.time()
                    send_text_to_tts_service(sentence_to_send, conn=conn)
                    tts_time = time.time() - tts_start
                    print(f"🔊 [{client_id}] TTS发送耗时: {tts_time:.3f}秒")
                    first_sentence_sent = True
                    # 热路径优化：减少日志输出（只在调试时启用）

            # 保留标点后的部分（继续累积，等待下一个标点符号）
            current_chunk = current_chunk[end_pos:]

    # 发送剩余文本（如果有，异步，不阻塞）
    if current_chunk.strip():
        # 优化：不再截断剩余文本，发送完整文本
        remaining_text = current_chunk.strip()
        if remaining_text:
            # 打印LLM输出的剩余文本
            print(f"💬 [{client_id}] LLM输出: {remaining_text}")
        if conn and remaining_text:
            tts_start = time.time()
            send_text_to_tts_service(remaining_text, conn=conn)
            tts_time = time.time() - tts_start
            print(f"🔊 [{client_id}] TTS发送耗时: {tts_time:.3f}秒")
            # 热路径优化：减少日志输出

    # 等待生成线程完成
    generation_thread.join()

    # 构建完整响应
    full_response = "".join(response_parts)
    content = WHITESPACE_PATTERN.sub(' ', full_response.strip())

    # 打印LLM完整输出
    print(f"💬 [{client_id}] LLM完整输出: {content}")

    # 添加助手响应到记忆
    append_message(memory, "assistant", content)
    save_memory(memory)

    return content


def process_conversation(user_input: str, client_id: str) -> str:
    """处理多轮对话（非流式，保持向后兼容）"""
    return process_conversation_streaming(user_input, client_id, conn=None)


def handle_client(conn, addr):
    """
    处理客户端连接（双线程架构：接收线程 + 推理线程）
    关键优化：socket recv 线程永远不能被 Whisper / TTS 卡住
    """
    client_id = f"{addr[0]}:{addr[1]}"
    print(f"🎧 客户端连接: {client_id}")

    # 网络优化：为客户端连接设置TCP选项（提升传输速度）
    try:
        # 关闭Nagle算法（减少延迟）
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        # 增大接收缓冲区（提升吞吐量）- 优化：从256KB增加到1MB
        recv_buf_size = 1024 * 1024  # 1MB
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, recv_buf_size)
        # 增大发送缓冲区（提升吞吐量）- 优化：添加发送缓冲区设置
        send_buf_size = 1024 * 1024  # 1MB
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, send_buf_size)
        print(f"✅ [{client_id}] 已优化TCP设置（TCP_NODELAY, SO_RCVBUF=1MB, SO_SNDBUF=1MB）")
    except Exception as e:
        print(f"⚠️ [{client_id}] 设置TCP选项失败: {e}")

    # 初始化客户端记忆
    if client_id not in client_memories:
        client_memories[client_id] = load_memory()

    # 停顿检测参数（优化：预计算常量，减少延迟）
    SILENCE_THRESHOLD = 0.01  # 音量阈值
    SILENCE_THRESHOLD_SQ = SILENCE_THRESHOLD * SILENCE_THRESHOLD  # 预计算平方值
    SILENCE_DURATION = 0.1  # 静音持续时间（秒）- 优化：从0.2秒减少到0.1秒，快速响应（目标<1秒）
    MIN_AUDIO_LENGTH = 0.1  # 最小音频长度（秒）才进行识别 - 优化：从0.2秒减少到0.1秒（目标<1秒）
    MIN_AUDIO_SAMPLES = int(MIN_AUDIO_LENGTH * SAMPLE_RATE)  # 预计算最小样本数

    # 注意：已取消音频长度上限触发，只使用静音检测触发

    # 音频队列：用于接收线程和推理线程之间的通信
    # 优化：限制队列大小，避免无限积压（最多10个音频请求）
    audio_queue = queue.Queue(maxsize=10)

    # 控制标志
    running = threading.Event()
    running.set()

    # 音频缓冲区（使用列表收集，避免O(n²)的concatenate）
    audio_chunks = []  # list of np.ndarray
    total_samples = 0
    silence_start_time = None
    buffer_lock = threading.Lock()
    # 优化：添加最后发送时间，避免频繁发送
    last_send_time = 0
    MIN_SEND_INTERVAL = 0.1  # 最小发送间隔：0.1秒内不重复发送（优化：从0.5秒减少到0.1秒，目标<1秒）

    # 自動保存音頻緩衝區（獨立於識別緩衝區）
    save_audio_chunks = []  # list of np.ndarray
    save_audio_lock = threading.Lock()
    file_counter = 0  # 文件計數器

    def auto_save_worker():
        """自動保存工作線程（每10秒保存一次）"""
        nonlocal file_counter
        while running.is_set():
            time.sleep(AUTO_SAVE_INTERVAL)

            if not running.is_set():
                break

            with save_audio_lock:
                if len(save_audio_chunks) > 0:
                    # 合併所有音頻塊
                    full_audio = np.concatenate(save_audio_chunks)
                    total_duration = len(full_audio) / SAMPLE_RATE

                    # 生成文件名（帶時間戳和序號）
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    file_counter += 1
                    filename = os.path.join(SAVE_DIR,
                                            f"audio_{client_id.replace(':', '_')}_{timestamp}_{file_counter:04d}.wav")

                    save_start = time.time()
                    # 保存音頻文件
                    if save_audio(full_audio, filename):
                        save_time = time.time() - save_start
                        print(f"💾 [{client_id}] 自動保存耗时: {save_time:.3f}秒")
                        # 清空緩衝區（已保存）
                        save_audio_chunks.clear()
                    print()

    # 啟動自動保存線程
    save_thread = threading.Thread(target=auto_save_worker, daemon=True)
    save_thread.start()

    def recv_loop():
        """Thread A: 接收线程 - 只负责 recv + silence 检测 + 切段"""
        nonlocal audio_chunks, total_samples, silence_start_time, last_send_time

        # 热路径优化：减少 time.time() 调用频率
        # 只在需要检查静音持续时间时才调用，避免每次循环都调用
        last_silence_check_time = None

        try:
            print(f"📥 [{client_id}] 接收线程启动")
            while running.is_set():
                # 接收音频数据（使用工业级 recv_exact）
                try:
                    header = recv_exact(conn, 4)
                except (ConnectionError, BrokenPipeError, ConnectionResetError, OSError) as e:
                    # 错误日志保留，但不在热路径中
                    print(f"⚠️ [{client_id}] 接收长度头时连接断开: {e}")
                    break

                length = struct.unpack(">I", header)[0]

                if length == 0:
                    continue
                if length > 10 * 1024 * 1024:  # 限制最大 10MB
                    print(f"⚠️ [{client_id}] 数据包过大: {length} 字节，断开连接")
                    break

                try:
                    payload = recv_exact(conn, length)
                except (ConnectionError, BrokenPipeError, ConnectionResetError, OSError) as e:
                    print(f"⚠️ [{client_id}] 接收数据时连接断开: {e}")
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
                    audio_int16 = np.frombuffer(payload, dtype=np.int16)
                    audio_chunk = audio_int16.astype(np.float32, copy=False) * INT16_TO_FLOAT32_SCALE

                    # 檢查3：驗證採樣率和通道數一致性
                    if len(audio_chunk) == 0:
                        continue

                    # 驗證數據範圍（float32應該在-1.0到1.0之間）
                    if np.any(np.abs(audio_chunk) > 1.5):  # 允許一些誤差
                        print(f"⚠️ [{client_id}] 音頻數據範圍異常，可能存在編碼問題")

                except Exception as e:
                    print(f"⚠️ [{client_id}] 解碼音頻數據失敗: {e}")
                    import traceback
                    traceback.print_exc()
                    continue

                # 检测当前音频块是否为静音（优化：只抽样1/4数据计算）
                if len(audio_chunk) == 0:
                    is_silent = True
                else:
                    # 热路径优化：只抽样1/4数据计算RMS（音频工程常用方法）
                    # 进一步优化：使用更小的采样（1/8）或固定采样点数
                    sample_size = len(audio_chunk) // 4
                    if sample_size > 0:
                        sample = audio_chunk[::4]  # 只取 1/4
                        # 优化：使用更快的RMS计算（避免np.mean的开销）
                        rms_sq = (sample * sample).sum() / len(sample)
                    else:
                        rms_sq = (audio_chunk * audio_chunk).sum() / len(audio_chunk)
                    is_silent = rms_sq < SILENCE_THRESHOLD_SQ

                # 同時添加到保存緩衝區（用於自動保存）
                with save_audio_lock:
                    save_audio_chunks.append(audio_chunk.copy())

                with buffer_lock:
                    # 优化：使用列表收集音频块，避免O(n²)的concatenate
                    audio_chunks.append(audio_chunk)
                    total_samples += len(audio_chunk)
                    # 热路径优化：避免每次计算 audio_length（只在需要时计算）

                    # 准流式处理：检查是否需要发送给Whisper
                    should_send_to_whisper = False

                    if is_silent:
                        # 如果检测到静音
                        if silence_start_time is None:
                            # 热路径优化：只在开始静音时调用 time.time()
                            silence_start_time = time.time()
                            last_silence_check_time = silence_start_time

                        # 热路径优化：减少 time.time() 调用频率
                        # 只在静音持续一段时间后才检查（例如每50ms检查一次，更快响应）
                        current_time = time.time()
                        if current_time - last_silence_check_time >= 0.05:  # 每50ms检查一次，更快响应
                            silence_duration = current_time - silence_start_time
                            last_silence_check_time = current_time

                            # 如果停顿时间足够长，且音频缓冲区有内容 -> 认为句子结束
                            if silence_duration >= SILENCE_DURATION and total_samples >= MIN_AUDIO_SAMPLES:
                                should_send_to_whisper = True
                    else:
                        # 有声音，重置静音计时
                        silence_start_time = None
                        last_silence_check_time = None
                        # 注意：取消音频长度上限触发，只使用静音检测触发

                    # 如果需要发送给Whisper
                    if should_send_to_whisper:
                        # 优化：检查发送间隔，避免频繁发送
                        current_time = time.time()
                        if current_time - last_send_time < MIN_SEND_INTERVAL:
                            # 如果距离上次发送时间太短，跳过（避免重复发送）
                            continue

                        audio_length = total_samples / SAMPLE_RATE
                        print(f"📥 [{client_id}] 发送音频到Whisper: {audio_length:.1f}s")

                        # 需要识别时：进行一次concat（O(n)操作，但只执行一次）
                        full_audio = np.concatenate(audio_chunks)

                        # 将完整音频放入队列（非阻塞，如果队列满则丢弃最旧的）
                        try:
                            audio_queue.put_nowait(full_audio)
                        except queue.Full:
                            # 队列已满，丢弃最旧的音频，放入新的
                            try:
                                audio_queue.get_nowait()  # 丢弃最旧的
                                audio_queue.put_nowait(full_audio)  # 放入新的
                                print(f"⚠️ [{client_id}] 音频队列已满，丢弃最旧的音频")
                            except queue.Empty:
                                # 如果队列突然空了，直接放入
                                audio_queue.put_nowait(full_audio)

                        # 更新最后发送时间
                        last_send_time = current_time

                        # 清空缓冲区
                        audio_chunks.clear()
                        total_samples = 0
                        silence_start_time = None
                        last_silence_check_time = None

        except Exception as e:
            print(f"❌ [{client_id}] 接收线程出错: {e}")
            import traceback
            traceback.print_exc()
        finally:
            # 处理剩余缓冲区内容
            with buffer_lock:
                if total_samples > 0:
                    full_audio = np.concatenate(audio_chunks)
                    audio_queue.put(full_audio)
            # 等待自動保存線程完成當前保存
            save_thread.join(timeout=1.0)

            # 保存剩餘的音頻
            with save_audio_lock:
                if len(save_audio_chunks) > 0:
                    full_audio = np.concatenate(save_audio_chunks)
                    total_duration = len(full_audio) / SAMPLE_RATE

                    # 生成文件名（帶時間戳和序號）
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    file_counter += 1
                    filename = os.path.join(SAVE_DIR,
                                            f"audio_{client_id.replace(':', '_')}_{timestamp}_{file_counter:04d}_final.wav")

                    save_start = time.time()
                    # 保存音頻文件
                    if save_audio(full_audio, filename):
                        save_time = time.time() - save_start
                        print(f"📊 [{client_id}] 最終保存耗时: {save_time:.3f}秒")

            running.clear()
            print(f"📥 [{client_id}] 接收线程结束")

    def infer_loop(thread_id=0):
        """Thread B: 推理线程 - Whisper + LLM + TTS（支持多线程）"""
        text_buffer = []  # 累积识别的文本片段
        # 优化：添加最近处理文本缓存，避免重复处理
        last_processed_text = None
        last_processed_time = 0
        MIN_REPEAT_INTERVAL = 2.0  # 最小重复间隔：2秒内不处理相同文本

        try:
            print(f"🤖 [{client_id}] 推理线程#{thread_id}启动")
            while running.is_set() or not audio_queue.empty():
                try:
                    # 从队列获取音频（非阻塞，减少等待时间）
                    try:
                        full_audio = audio_queue.get_nowait()  # 非阻塞获取
                    except queue.Empty:
                        # 如果队列为空，短暂等待后重试
                        time.sleep(0.01)  # 10ms
                        continue
                except queue.Empty:
                    continue

                # Whisper 语音识别（阻塞操作，但不影响接收线程）
                whisper_start = time.time()
                user_text = recognize_audio(full_audio)
                whisper_time = time.time() - whisper_start
                print(f"🎤 [{client_id}] Whisper识别耗时: {whisper_time:.3f}秒")

                if user_text:
                    # 优化：去重检查 - 避免处理相同文本
                    current_time = time.time()
                    is_duplicate = (user_text == last_processed_text and
                                    (current_time - last_processed_time) < MIN_REPEAT_INTERVAL)

                    if is_duplicate:
                        print(f"⚠️ [{client_id}] 检测到重复文本，跳过: {user_text[:30]}...")
                        continue

                    text_buffer.append(user_text)
                    # 关键日志保留，但简化格式
                    print(f"📝 [{client_id}] 识别: {user_text[:30]}...")

                # 如果文本缓冲区有内容，发送给对话模型
                if text_buffer:
                    # 合并所有文本片段
                    complete_text = " ".join(text_buffer)

                    # 优化：再次检查是否与最近处理的文本相同
                    current_time = time.time()
                    is_duplicate = (complete_text == last_processed_text and
                                    (current_time - last_processed_time) < MIN_REPEAT_INTERVAL)

                    if is_duplicate:
                        print(f"⚠️ [{client_id}] 检测到重复完整文本，跳过: {complete_text[:50]}...")
                        text_buffer.clear()
                        continue

                    # 检查退出命令
                    if complete_text.lower() in EXIT_COMMANDS:
                        print(f"👋 [{client_id}] 客户端请求退出")
                        running.clear()
                        break

                    # LLM + TTS（阻塞操作，但不影响接收线程）
                    llm_start = time.time()
                    response = process_conversation_streaming(complete_text, client_id, conn=conn)
                    llm_time = time.time() - llm_start
                    print(f"💬 [{client_id}] LLM处理耗时: {llm_time:.3f}秒")

                    # 优化：更新最近处理的文本和时间
                    last_processed_text = complete_text
                    last_processed_time = time.time()

                    # 清空文本缓冲区
                    text_buffer.clear()

        except Exception as e:
            print(f"❌ [{client_id}] 推理线程出错: {e}")
            import traceback
            traceback.print_exc()
        finally:
            print(f"🤖 [{client_id}] 推理线程结束")

    # 优化：启动多个推理线程，提升并发处理能力
    NUM_INFER_THREADS = 2  # 每个客户端2个推理线程，提升并发能力

    # 启动接收线程
    recv_thread = threading.Thread(target=recv_loop, name=f"Recv-{client_id}", daemon=True)
    recv_thread.start()

    # 启动多个推理线程
    infer_threads = []
    for i in range(NUM_INFER_THREADS):
        infer_thread = threading.Thread(
            target=infer_loop,
            args=(i,),
            name=f"Infer-{client_id}-{i}",
            daemon=True
        )
        infer_thread.start()
        infer_threads.append(infer_thread)

    try:
        # 等待接收线程结束（推理线程会自动结束）
        recv_thread.join()
        # 等待推理线程处理完队列中的剩余任务
        for infer_thread in infer_threads:
            infer_thread.join(timeout=5.0)
    except Exception as e:
        print(f"❌ [{client_id}] 线程等待出错: {e}")
    finally:
        conn.close()
        print(f"❌ [{client_id}] 客户端断开")


def main():
    """主函数"""
    # 加载模型
    try:
        load_models()
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

    # 启动服务器
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        server.bind((HOST, PORT))
        server.listen(5)  # 允许最多5个待处理连接
        print(f"🚀 AudioServer 启动 {HOST}:{PORT}")
        print("等待客户端连接...")
        print("=" * 60)

        while True:
            conn, addr = server.accept()
            # 为每个客户端创建新线程
            client_thread = threading.Thread(
                target=handle_client,
                args=(conn, addr),
                daemon=True
            )
            client_thread.start()
    except KeyboardInterrupt:
        print("\n🛑 服务器正在关闭...")
    except Exception as e:
        print(f"❌ 服务器错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        server.close()
        print("✅ 服务器已关闭")


if __name__ == "__main__":
    main()
