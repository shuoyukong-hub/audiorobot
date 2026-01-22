"""
简单的文本转语音示例
使用 CosyVoice2 模型
"""

import sys
import json
import asyncio
import time
import numpy as np
import torchaudio
import soundfile as sf
import torch
from websockets.server import serve
from websockets.exceptions import ConnectionClosed, ConnectionClosedError, ConnectionClosedOK

# 修复 torchaudio 的 torchcodec 问题
def patch_torchaudio():
    """补丁：修复 torchaudio.load 和 torchaudio.save，强制使用 soundfile 后端"""
    original_load = torchaudio.load
    original_save = torchaudio.save

    def load_with_soundfile(wav, *args, **kwargs):
        backend = kwargs.get('backend', None)
        if backend == 'soundfile' or backend is None:
            try:
                # 尝试读取文件
                data, sample_rate = sf.read(wav, dtype='float32', always_2d=False)
                if not isinstance(data, torch.Tensor):
                    data = torch.from_numpy(data).float()
                if data.ndim == 1:
                    data = data.unsqueeze(0)
                elif data.ndim == 2:
                    data = data.T
                return data, sample_rate
            except Exception as e:
                # 如果 soundfile 失败，尝试使用原始方法，但先移除 backend 参数
                kwargs = kwargs.copy()
                kwargs.pop('backend', None)
                try:
                    # 尝试使用 soundfile 后端调用原始方法
                    return original_load(wav, *args, backend='soundfile', **kwargs)
                except:
                    # 如果还是失败，抛出清晰的错误
                    raise RuntimeError(f"无法读取音频文件 {wav}: {e}. 请确保文件存在且可读。")
        return original_load(wav, *args, **kwargs)

    def save_with_soundfile(wav, tensor, sample_rate, *args, **kwargs):
        try:
            if isinstance(tensor, torch.Tensor):
                data = tensor.detach().cpu().numpy()
            else:
                data = tensor
            if data.ndim == 2:
                if data.shape[0] == 1:
                    data = data[0]
                else:
                    data = data.T
            elif data.ndim == 3:
                data = data[0].T if data.shape[1] > 1 else data[0, 0]
            if data.dtype != 'float32':
                data = data.astype('float32')
            sf.write(wav, data, sample_rate, subtype='PCM_24')
        except Exception as e:
            return original_save(wav, tensor, sample_rate, *args, **kwargs)

    torchaudio.load = load_with_soundfile
    torchaudio.save = save_with_soundfile

# 应用补丁
patch_torchaudio()

# 添加 CosyVoice 路径
import os

# 获取脚本所在目录
script_dir = os.path.dirname(os.path.abspath(__file__))

# 尝试多种可能的 CosyVoice 路径
possible_cosyvoice_paths = [
    os.path.join(script_dir, 'mod', 'CosyVoice'),  # project/mod/CosyVoice
    os.path.join(script_dir, 'CosyVoice'),  # 直接在 script_dir 下
    'mod/CosyVoice',  # 相对路径
    '../mod/CosyVoice',  # 上一级目录
    '.',  # 当前目录（如果脚本就在 CosyVoice 目录下）
]

cosyvoice_path = None
for path in possible_cosyvoice_paths:
    abs_path = os.path.abspath(path) if not os.path.isabs(path) else path
    if os.path.exists(abs_path) and os.path.exists(os.path.join(abs_path, 'cosyvoice')):
        cosyvoice_path = abs_path
        break

if cosyvoice_path is None:
    # 如果都找不到，使用 script_dir
    cosyvoice_path = script_dir
    print(f"⚠️ 警告: 未找到 CosyVoice 目录，使用脚本目录: {cosyvoice_path}")

sys.path.insert(0, cosyvoice_path)
sys.path.insert(0, os.path.join(cosyvoice_path, 'third_party', 'Matcha-TTS'))
from cosyvoice.cli.cosyvoice import AutoModel

# WebSocket 服务器配置
WS_HOST = "0.0.0.0"
WS_PORT = 8765

# 优化：加载模型并强制使用FP16（如果CUDA可用）
# 注意：不修改采样率，使用模型默认采样率，避免音频损坏
# 采样率不匹配问题在服务端通过重采样解决
print("📦 正在加载 CosyVoice-300M-SFT 模型...")
if torch.cuda.is_available():
    cosyvoice = AutoModel(model_dir='iic/CosyVoice-300M-SFT', fp16=True)  # 强制FP16，加快生成速度
    print(f"✅ CosyVoice-300M-SFT 模型加载完成（FP16模式，CUDA加速，采样率={cosyvoice.sample_rate}Hz）")
else:
    cosyvoice = AutoModel(model_dir='iic/CosyVoice-300M-SFT')
    print(f"✅ CosyVoice-300M-SFT 模型加载完成（CPU模式，采样率={cosyvoice.sample_rate}Hz）")

# 获取可用说话人列表
print("📋 可用说话人列表:")
available_speakers = cosyvoice.list_available_spks()
print(f"   {available_speakers}")

# 默认说话人（如果列表中有中文女，使用它；否则使用第一个）
DEFAULT_SPEAKER = '中文女' if '中文女' in available_speakers else (available_speakers[0] if available_speakers else '中文女')
print(f"🎤 使用默认说话人: {DEFAULT_SPEAKER}")

# 优化：预热模型（生成一个短文本，让模型准备好）
if torch.cuda.is_available():
    print("🔥 正在预热模型（GPU）...")
    try:
        # 使用最短的文本进行预热
        warmup_text = "你好"
        for _ in cosyvoice.inference_sft(warmup_text, DEFAULT_SPEAKER, stream=True):
            break  # 只生成第一个块即可
        print("✅ 模型预热完成")
    except Exception as e:
        print(f"⚠️ 模型预热失败（不影响使用）: {e}")

# 优化：预计算常量，避免重复计算
FLOAT32_TO_INT16_SCALE = 32767.0

# 优化：大幅增加TTS服务并发处理数（最多同时处理20个请求，提升响应速度）
_tts_semaphore = asyncio.Semaphore(20)

# SFT模式不需要参考音频，已移除相关代码




async def handle_client(websocket, path):
    """处理 WebSocket 客户端连接"""
    client_addr = websocket.remote_address
    print(f"🔌 WebSocket 客户端连接: {client_addr}")

    try:
        async for message in websocket:
            # 优化：使用信号量限制并发处理数
            async with _tts_semaphore:
                try:
                    # 解析 JSON 消息
                    data = json.loads(message)
                    text = data.get('text', '')
                    request_id = data.get('request_id', '')
                    if not text or not text.strip():
                        error_response = {
                            'status': 'error',
                            'message': '缺少文本内容',
                            'request_id': request_id
                        }
                        await websocket.send(json.dumps(error_response))
                        continue

                    # 优化：不再截断文本，发送完整文本到TTS服务
                    # 移除文本长度限制，确保完整文本被生成

                    # 热路径优化：减少日志输出
                    # print(f"\n📝 要生成的文本: {text}")

                    # 生成语音（使用流式生成，边生成边发送）
                    # print("\n🎤 正在流式生成语音...")

                    # 先发送响应头，表示开始流式传输
                    response = {
                            'status': 'success',
                            'request_id': request_id,
                            'sample_rate': cosyvoice.sample_rate,
                            'streaming': True  # 标记为流式传输
                        }
                    await websocket.send(json.dumps(response))
                    # print(f"📤 已发送流式响应头: request_id={request_id}")

                    # 流式生成并立即发送音频块（优化：减少累积时间，提升传输速度）
                    total_audio_bytes = 0
                    chunk_count = 0
                    # 优化：减少累积时间，快速传输
                    send_buffer = bytearray()
                    # 优化3: 首包大小限制为10ms，减少首包延迟（根据优化建议）
                    TARGET_BUFFER_SIZE = int(cosyvoice.sample_rate * 2 * 0.01)  # 后续块10ms发送（进一步减少延迟，目标<1秒）
                    MIN_FIRST_CHUNK_SIZE = int(cosyvoice.sample_rate * 2 * 0.005)  # 首包5ms音频（进一步减少首包延迟，目标<1秒）
                    last_send_time = time.time()
                    is_first_chunk = True  # 标记是否为第一个音频块
                    first_chunk_processed = False

                    # 从请求中获取说话人，如果没有则使用默认说话人
                    speaker = data.get('speaker', DEFAULT_SPEAKER)

                    # 优化：首包慢是性能问题，不是正确性问题 - 不中断生成，继续等待
                    # 只记录警告，不设置超时中断（根据最佳实践：首包超时 ≠ 中断生成）
                    chunk_generator = cosyvoice.inference_sft(text, speaker, stream=True)

                    # 调试：记录生成器开始
                    print(f"🎤 [TTS服务] 开始生成语音: 文本='{text}', 说话人='{speaker}'")

                    for chunk in chunk_generator:
                        # 优化：先处理chunk（避免丢失已生成的数据）
                        audio_chunk = chunk['tts_speech']
                        chunk_count += 1

                        # 调试：记录生成的音频块
                        if chunk_count <= 3:  # 只打印前3个块
                            if isinstance(audio_chunk, torch.Tensor):
                                chunk_size = audio_chunk.numel() * 2  # int16 = 2 bytes
                            else:
                                chunk_size = len(audio_chunk) * 2  # int16 = 2 bytes
                            print(f"🎤 [TTS服务] 生成音频块#{chunk_count}: {chunk_size} 字节")

                        # 优化：在GPU上直接进行float32→int16转换（按照优化建议，减少CPU复制）
                        if isinstance(audio_chunk, torch.Tensor):
                            # 优化：在GPU上直接处理，减少CPU-GPU传输
                            if audio_chunk.is_cuda:
                                # 在GPU上处理维度
                                if audio_chunk.ndim == 1:
                                    audio_tensor = audio_chunk
                                elif audio_chunk.ndim == 2:
                                    audio_tensor = audio_chunk[0] if audio_chunk.shape[0] == 1 else (audio_chunk[:, 0] if audio_chunk.shape[1] == 1 else audio_chunk.mean(dim=0))
                                elif audio_chunk.ndim == 3:
                                    audio_tensor = audio_chunk[0, 0] if audio_chunk.shape[1] == 1 else audio_chunk[0].T[0]
                                else:
                                    audio_tensor = audio_chunk.flatten()

                                # 优化：在GPU上直接裁剪并转换为int16（避免CPU复制）
                                audio_tensor = torch.clamp(audio_tensor, -1.0, 1.0)
                                audio_int16_tensor = (audio_tensor * FLOAT32_TO_INT16_SCALE).to(torch.int16)
                                # 转换到CPU并转为bytes（只在最后一步传输到CPU）
                                audio_bytes = audio_int16_tensor.cpu().numpy().tobytes()
                            else:
                                # CPU tensor，使用原有逻辑
                                audio_np = audio_chunk.detach().numpy()
                                if audio_np.ndim == 1:
                                    pass
                                elif audio_np.ndim == 2:
                                    audio_np = audio_np[0] if audio_np.shape[0] == 1 else (audio_np[:, 0] if audio_np.shape[1] == 1 else np.mean(audio_np, axis=0, dtype=np.float32))
                                elif audio_np.ndim == 3:
                                    audio_np = audio_np[0, 0] if audio_np.shape[1] == 1 else audio_np[0].T
                                if audio_np.dtype != np.float32:
                                    audio_np = audio_np.astype(np.float32, copy=False)
                                np.clip(audio_np, -1.0, 1.0, out=audio_np)
                                audio_int16 = (audio_np * FLOAT32_TO_INT16_SCALE).astype(np.int16, copy=False)
                                audio_bytes = audio_int16.tobytes()
                        else:
                            # 非tensor，使用numpy处理
                            audio_np = np.asarray(audio_chunk, dtype=np.float32)
                            if audio_np.ndim == 1:
                                pass
                            elif audio_np.ndim == 2:
                                audio_np = audio_np[0] if audio_np.shape[0] == 1 else (audio_np[:, 0] if audio_np.shape[1] == 1 else np.mean(audio_np, axis=0, dtype=np.float32))
                            elif audio_np.ndim == 3:
                                audio_np = audio_np[0, 0] if audio_np.shape[1] == 1 else audio_np[0].T
                            np.clip(audio_np, -1.0, 1.0, out=audio_np)
                            audio_int16 = (audio_np * FLOAT32_TO_INT16_SCALE).astype(np.int16, copy=False)
                            audio_bytes = audio_int16.tobytes()

                        total_audio_bytes += len(audio_bytes)

                        # 优化：按照优化建议，第一个块累积到10ms才发送，后续块累积到30ms发送
                        # 所有块都先累积到缓冲区
                        send_buffer.extend(audio_bytes)

                        # 优化3: 首包大小限制为10ms，减少首包延迟（根据优化建议）
                        if is_first_chunk and not first_chunk_processed:
                            # 第一个chunk累积到10ms即发送，减少首包大小
                            if len(send_buffer) >= MIN_FIRST_CHUNK_SIZE:
                                try:
                                    # 优化4: 减少日志输出，提升速度
                                    buffer_bytes = bytes(send_buffer)
                                    await websocket.send(buffer_bytes)
                                    send_buffer.clear()  # 清空缓冲区
                                    is_first_chunk = False
                                    first_chunk_processed = True
                                    last_send_time = time.time()
                                    # 继续处理下一个块，不continue，让后续token异步继续生成
                                except Exception as e:
                                    print(f"❌ [TTS服务] 发送首个音频块失败: {e}")
                                    import traceback
                                    traceback.print_exc()
                                    raise

                        # 优化：后续块累积10ms或超时10ms发送（进一步减少延迟，目标<1秒）
                        current_time = time.time()
                        should_send = (len(send_buffer) >= TARGET_BUFFER_SIZE) or \
                                      (len(send_buffer) > 0 and (current_time - last_send_time) > 0.01)

                        if should_send:
                            try:
                                # 确保是bytes类型
                                if not isinstance(send_buffer, bytes):
                                    send_data = bytes(send_buffer)
                                else:
                                    send_data = send_buffer
                                print(f"📤 [TTS服务] 准备发送音频块#{chunk_count}: {len(send_data)} 字节")
                                await websocket.send(send_data)
                                if chunk_count <= 3:  # 只打印前3个块
                                    print(f"✅ [TTS服务] 已成功发送音频块#{chunk_count}: {len(send_data)} 字节")
                                send_buffer.clear()
                                last_send_time = current_time
                            except ConnectionClosed as e:
                                print(f"❌ [TTS服务] 发送音频块时连接已关闭: {e}")
                                import traceback
                                traceback.print_exc()
                                raise
                            except Exception as e:
                                print(f"❌ [TTS服务] 发送音频块失败: {e}")
                                print(f"   缓冲区类型: {type(send_buffer)}, 长度: {len(send_buffer)}")
                                import traceback
                                traceback.print_exc()
                                raise

                    # 优化：只有在「音频真的发完」才能发 end（根据最佳实践）
                    # 发送剩余缓冲区数据
                    if len(send_buffer) > 0:
                        try:
                            await websocket.send(bytes(send_buffer))
                            total_audio_bytes += len(send_buffer)
                        except Exception as e:
                            print(f"⚠️ 发送剩余音频数据失败: {e}")

                    # 优化：所有音频块都发送完成后，才发送 end 标记（唯一合法的 end 发送时机）
                    # 调试：检查是否有数据生成
                    if chunk_count == 0:
                        print(f"⚠️ [TTS服务] 警告：生成器没有产生任何音频块！文本='{text}'")
                    else:
                        print(f"✅ [TTS服务] 生成完成: 共 {chunk_count} 个音频块, 总计 {total_audio_bytes} 字节")

                    end_marker = {
                        'status': 'end',
                        'request_id': request_id,
                        'total_length': total_audio_bytes,
                        'chunk_count': chunk_count
                    }
                    await websocket.send(json.dumps(end_marker))
                    print(f"📤 [TTS服务] 已发送 end 标记: request_id={request_id}")
                    print(f"✅ [TTS服务] 流式生成完成: 共 {chunk_count} 个音频块, 总计 {total_audio_bytes} 字节")

                except json.JSONDecodeError:
                    error_response = {
                        'status': 'error',
                        'message': '无效的 JSON 格式'
                    }
                    await websocket.send(json.dumps(error_response))
                except Exception as e:
                    print(f"❌ 处理请求时出错: {e}")
                    import traceback
                    traceback.print_exc()
                    error_response = {
                        'status': 'error',
                        'message': str(e),
                        'request_id': data.get('request_id', '') if 'data' in locals() else ''
                    }
                    try:
                        await websocket.send(json.dumps(error_response))
                    except:
                        pass

    except ConnectionClosed:
        print(f"🔌 WebSocket 客户端断开: {client_addr}")
    except Exception as e:
        print(f"❌ WebSocket 连接错误: {e}")
        import traceback
        traceback.print_exc()


async def main():
    """主函数"""
    # 启动 WebSocket 服务器
    print("=" * 60)
    print(f"🚀 CosyVoice2 WebSocket 服务器启动")
    print(f"   地址: ws://{WS_HOST}:{WS_PORT}")
    print("=" * 60)

    async with serve(handle_client, WS_HOST, WS_PORT):
        print("✅ WebSocket 服务器已启动，等待连接...")
        await asyncio.Future()  # 永久运行


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n🛑 服务器正在关闭...")
    except Exception as e:
        print(f"❌ 服务器错误: {e}")
        import traceback
        traceback.print_exc()
