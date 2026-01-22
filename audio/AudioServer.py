
import os
# 禁用網絡下載，強制使用本地模型
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import socket
import struct
import numpy as np
import threading
import time
from typing import Optional
import sys

# 添加父目錄到路徑以便導入 memory_utils
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memory_utils import load_memory, save_memory, append_message
from modelscope import AutoModelForCausalLM, AutoTokenizer
import torch
from faster_whisper import WhisperModel

HOST = "0.0.0.0"
PORT = 9000
SAMPLE_RATE = 16000

# 模型路徑配置
MODEL_PATH = r"./mod/Qwen3-4B"
VOICE_MODEL_PATH = r"./mod/faster-whisper-small"

# 系統設定
SYSTEM_PROMPT = "你是一個友好的對話夥伴。請用簡潔、自然的語言回答，就像日常聊天一樣。"

# 對話管理參數
SUMMARY_TRIGGER_ROUNDS = 10  # 當用戶輪數超過此值時觸發摘要生成
FACT_EXTRACTION_INTERVAL = 20  # 每多少輪提取一次事實（低頻調用）

# 全局變量：模型和記憶（每個客戶端使用獨立的記憶）
models_loaded = False
tokenizer = None
model = None
voice_model = None
client_memories = {}  # 為每個客戶端維護獨立的記憶


def load_models():
    """加載所有模型（只加載一次）"""
    global models_loaded, tokenizer, model, voice_model
    
    if models_loaded:
        return
    
    print("=" * 60)
    print("正在加載模型...")
    print("=" * 60)
    
    # 加載對話模型
    print(f"📦 加載對話模型: {MODEL_PATH}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH,
            trust_remote_code=True,
            local_files_only=True
        )
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
            local_files_only=True
        )
        print("✅ 對話模型加載完成")
    except Exception as e:
        print(f"❌ 對話模型加載失敗: {e}")
        raise
    
    # 加載語音識別模型
    print(f"📦 加載語音識別模型: {VOICE_MODEL_PATH}")
    try:
        voice_model = WhisperModel(VOICE_MODEL_PATH, device="cpu", compute_type="int8")
        print("✅ 語音識別模型加載完成")
    except Exception as e:
        print(f"❌ 語音識別模型加載失敗: {e}")
        raise
    
    models_loaded = True
    print("=" * 60)
    print("✅ 所有模型加載完成")
    print("=" * 60)


def recv_exact(sock, size):
    """接收指定大小的數據"""
    data = b""
    while len(data) < size:
        packet = sock.recv(size - len(data))
        if not packet:
            return None
        data += packet
    return data


def audio_to_float32(audio_int16: np.ndarray) -> np.ndarray:
    """將 int16 音頻轉換為 float32"""
    return audio_int16.astype(np.float32) / 32767.0


def recognize_audio(audio_data: np.ndarray) -> Optional[str]:
    """識別音頻為文本"""
    try:
        segments, _ = voice_model.transcribe(
            audio_data,
            beam_size=5,
            vad_filter=True,
            vad_parameters=dict(
                min_silence_duration_ms=500,
                threshold=0.5,
                min_speech_duration_ms=250
            )
        )
        
        texts = [segment.text.strip() for segment in segments if segment.text.strip()]
        result = " ".join(texts) if texts else None
        return result
    except Exception as e:
        print(f"❌ 語音識別錯誤: {e}")
        return None


def build_messages(system_prompt, memory):
    """構建對話消息"""
    messages = [{"role": "system", "content": system_prompt}]

    if memory.get("facts"):
        facts_text = "已知長期事實：\n" + "\n".join(f"- {f}" for f in memory["facts"])
        messages.append({"role": "system", "content": facts_text})

    if memory.get("summary"):
        messages.append({"role": "system", "content": f"以下是之前對話的摘要：{memory['summary']}"})

    messages.extend(memory["recent_messages"])
    return messages


def generate_summary(old_messages, tokenizer, model):
    """將舊對話總結成摘要"""
    summary_prompt = "簡要總結以下對話，保留關鍵信息：\n\n"
    for msg in old_messages:
        role = "用戶" if msg["role"] == "user" else "助手"
        summary_prompt += f"{role}: {msg['content']}\n"
    summary_prompt += "\n摘要："
    
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": summary_prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )
    
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.5,
        top_p=0.9
    )
    
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
    return tokenizer.decode(output_ids, skip_special_tokens=True).strip("\n")


def trim_summary(summary: str, tokenizer, max_tokens: int = 300) -> str:
    """限制摘要的 token 數量"""
    tokens = tokenizer.encode(summary, add_special_tokens=False)
    if len(tokens) <= max_tokens:
        return summary
    trimmed_tokens = tokens[:max_tokens]
    return tokenizer.decode(trimmed_tokens, skip_special_tokens=True)


def extract_facts(messages, tokenizer, model):
    """從對話中提取長期不變的事實（如身份、目標、環境）"""
    prompt = "從以下對話中提取【長期不變的事實】(如身份、目標、環境)。如果沒有,返回空。\n\n"
    for m in messages:
        role = "用戶" if m["role"] == "user" else "助手"
        prompt += f"{role}: {m['content']}\n"
    prompt += "\n事實列表:"
    
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    generated_ids = model.generate(**model_inputs, max_new_tokens=128)
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
    result = tokenizer.decode(output_ids, skip_special_tokens=True)
    # 提取事實列表，去除每行的列表符號
    facts = []
    for line in result.splitlines():
        line = line.strip().lstrip("-•1234567890.）) ")
        if line:
            facts.append(line)
    return facts


def process_conversation(user_input: str, client_id: str) -> str:
    """處理多輪對話"""
    # 獲取或創建客戶端記憶
    if client_id not in client_memories:
        client_memories[client_id] = load_memory()
    
    memory = client_memories[client_id]
    
    # 添加用戶消息
    append_message(memory, "user", user_input)
    
    # 統計用戶輪數
    user_rounds = sum(1 for m in memory["recent_messages"] if m["role"] == "user")
    
    # 低頻提取事實（例如每20輪調用一次）
    if user_rounds % FACT_EXTRACTION_INTERVAL == 0:
        new_facts = extract_facts(memory["recent_messages"], tokenizer, model)
        memory["facts"].extend(f for f in new_facts if f not in memory["facts"])
    
    # 當超過閾值時，生成摘要並壓縮
    if user_rounds >= SUMMARY_TRIGGER_ROUNDS:
        print(f"💭 對話歷史過長（{user_rounds}輪），正在生成摘要...")
        new_summary = generate_summary(memory["recent_messages"], tokenizer, model)
        old_summary = memory.get("summary", "")
        merged_summary = f"{old_summary}\n{new_summary}" if old_summary else new_summary
        memory["summary"] = trim_summary(merged_summary, tokenizer, max_tokens=300)
        memory["recent_messages"] = memory["recent_messages"][-2:]
        print(f"✅ 摘要已生成：{memory['summary'][:100]}...")
    
    # 保存記憶
    save_memory(memory)
    
    # 構建消息
    messages = build_messages(SYSTEM_PROMPT, memory)
    
    # 生成響應
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )
    
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=512,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.1
    )
    
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
    content = ' '.join(tokenizer.decode(output_ids, skip_special_tokens=True).strip("\n").split())
    
    # 添加助手響應到記憶
    append_message(memory, "assistant", content)
    save_memory(memory)
    
    return content


def handle_client(conn, addr):
    """處理客戶端連接"""
    client_id = f"{addr[0]}:{addr[1]}"
    print(f"🎧 客戶端連接: {client_id}")
    
    # 初始化客戶端記憶
    if client_id not in client_memories:
        client_memories[client_id] = load_memory()
    
    audio_buffer = []
    buffer_lock = threading.Lock()
    
    try:
        while True:
            # 接收音頻數據
            header = recv_exact(conn, 4)
            if not header:
                break

            length = struct.unpack(">I", header)[0]
            if length > 10 * 1024 * 1024:  # 限制最大 10MB
                print(f"⚠️ 數據包過大: {length} 字節，斷開連接")
                break
                
            payload = recv_exact(conn, length)
            if payload is None:
                break

            # 轉換音頻數據
            audio_int16 = np.frombuffer(payload, dtype=np.int16)
            audio_float32 = audio_to_float32(audio_int16)
            
            # 添加到緩衝區
            with buffer_lock:
                audio_buffer.extend(audio_float32.tolist())
            
            # 檢查是否達到最小長度（例如 2 秒）
            audio_length = len(audio_buffer) / SAMPLE_RATE
            if audio_length >= 2.0:  # 至少 2 秒音頻才處理
                # 複製緩衝區並清空
                with buffer_lock:
                    audio_array = np.array(audio_buffer, dtype=np.float32)
                    audio_buffer.clear()
                
                print(f"📥 收到音頻: {audio_length:.2f}秒，正在識別...")
                
                # 語音識別
                user_text = recognize_audio(audio_array)
                
                if user_text:
                    print(f"📝 識別結果: {user_text}")
                    
                    # 檢查退出命令
                    if user_text.lower() in ['退出', '結束', 'quit', 'exit', 'bye', '再見']:
                        print("👋 客戶端請求退出")
                        break
                    
                    # 處理對話
                    print("🤖 正在生成響應...")
                    response = process_conversation(user_text, client_id)
                    print(f"💬 助手響應: {response}\n")
                else:
                    print("⚠️ 未識別到文字")
                    
    except Exception as e:
        print(f"❌ 處理客戶端 {client_id} 時出錯: {e}")
        import traceback
        traceback.print_exc()
    finally:
        conn.close()
        # 可選：清理客戶端記憶（或保留以供後續連接）
        # del client_memories[client_id]
        print(f"❌ 客戶端斷開: {client_id}")


def main():
    """主函數"""
    # 加載模型
    try:
        load_models()
    except Exception as e:
        print(f"❌ 模型加載失敗: {e}")
        return
    
    # 啟動服務器
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        server.bind((HOST, PORT))
        server.listen(5)  # 允許最多5個待處理連接
        print(f"🚀 AudioServer 啟動 {HOST}:{PORT}")
        print("等待客戶端連接...")
        print("=" * 60)

        while True:
            conn, addr = server.accept()
            # 為每個客戶端創建新線程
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
