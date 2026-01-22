"""
简单的文本转语音示例
使用 CosyVoice2 模型（仅本地模型，禁用网络下载）
"""

import os
import sys
import torchaudio
import soundfile as sf
import torch

# ============================================
# 禁用网络下载，强制使用本地模型
# ============================================
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
print("🔒 已禁用网络下载，仅使用本地模型")

# 修复 torchaudio 的 torchcodec 问题
def patch_torchaudio():
    """补丁：修复 torchaudio.load 和 torchaudio.save，强制使用 soundfile 后端"""
    original_load = torchaudio.load
    original_save = torchaudio.save

    def load_with_soundfile(wav, *args, **kwargs):
        backend = kwargs.get('backend', None)
        if backend == 'soundfile' or backend is None:
            try:
                data, sample_rate = sf.read(wav, dtype='float32', always_2d=False)
                if not isinstance(data, torch.Tensor):
                    data = torch.from_numpy(data).float()
                if data.ndim == 1:
                    data = data.unsqueeze(0)
                elif data.ndim == 2:
                    data = data.T
                return data, sample_rate
            except Exception as e:
                kwargs.pop('backend', None)
                return original_load(wav, *args, **kwargs)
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
sys.path.append('third_party/Matcha-TTS')
from cosyvoice.cli.cosyvoice import AutoModel

# ============================================
# 本地模型路径配置
# ============================================
# 本地模型路径（请根据实际情况修改）
LOCAL_MODEL_PATH = "./mod/CosyVoice2-0.5B"  # 本地模型路径
# 如果本地路径不存在，也可以使用 Hugging Face 缓存路径
# LOCAL_MODEL_PATH = os.path.expanduser("~/.cache/huggingface/hub/models--iic--CosyVoice2-0.5B")

# 检查本地模型路径是否存在
if not os.path.exists(LOCAL_MODEL_PATH):
    print(f"⚠️  警告: 本地模型路径不存在: {LOCAL_MODEL_PATH}")
    print("   请确保模型已下载到该路径")
    print("   或者修改 LOCAL_MODEL_PATH 变量指向正确的模型路径")
    # 尝试使用默认路径（可能是 Hugging Face 缓存）
    print("   尝试使用默认模型ID（如果已缓存）...")
    model_dir = 'iic/CosyVoice2-0.5B'
else:
    print(f"✅ 找到本地模型路径: {LOCAL_MODEL_PATH}")
    model_dir = LOCAL_MODEL_PATH

# 加载模型
print(f"\n正在加载 CosyVoice2 模型: {model_dir}")
try:
    cosyvoice = AutoModel(model_dir=model_dir)
    print("✅ 模型加载完成！")
except Exception as e:
    print(f"❌ 模型加载失败: {e}")
    print("\n可能的解决方案:")
    print("1. 确保模型已下载到本地路径")
    print("2. 检查模型文件是否完整")
    print("3. 如果使用 Hugging Face 模型ID，需要先联网下载一次:")
    print("   取消注释禁用网络的代码，运行一次下载模型")
    raise

# 要转换的文本（简短）
text = "你好，这是一个简单的测试。"

# 参考文本（应该与参考音频对应）
prompt_text = "希望你以后能够做的比我还好呦。"

# 参考音频文件
prompt_audio = './asset/zero_shot_prompt.wav'

# 检查参考音频文件是否存在
if not os.path.exists(prompt_audio):
    # 尝试其他可能的路径
    alternative_paths = [
        './project/zero_shot_prompt.wav',
        './project/cross_lingual_prompt.wav',
        './project/mod/CosyVoice/asset/zero_shot_prompt.wav',
    ]
    found = False
    for alt_path in alternative_paths:
        if os.path.exists(alt_path):
            prompt_audio = alt_path
            found = True
            break

    if not found:
        print(f"⚠️  警告: 参考音频文件不存在: {prompt_audio}")
        print("   请提供有效的参考音频文件路径")
        print("   或者修改 prompt_audio 变量指向正确的音频文件")
        raise FileNotFoundError(f"参考音频文件不存在: {prompt_audio}")

print(f"\n📝 要生成的文本: {text}")
print(f"📝 参考文本: {prompt_text}")
print(f"📝 参考音频: {prompt_audio}")

# 生成语音
print("\n🎤 正在生成语音...")
results = list(cosyvoice.inference_zero_shot(text, prompt_text, prompt_audio, stream=False))

# 保存音频（直接保存第一个片段，不拼接）
if results:
    audio = results[0]['tts_speech']
    output_file = "output.wav"
    torchaudio.save(output_file, audio, cosyvoice.sample_rate)
    duration = audio.shape[-1] / cosyvoice.sample_rate
    print(f"✅ 语音已保存到: {output_file} (时长: {duration:.2f}秒)")
else:
    print("❌ 没有生成音频")