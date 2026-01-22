# Audio Client/Server 使用說明

## 功能說明

- **AudioClient**: 從循環隊列中取出音頻數據，通過 TCP Socket 發送到服務器
- **AudioServer**: 接收客戶端發送的音頻數據

## 安裝依賴

```bash
pip install numpy sounddevice
```

## 使用方法

### 1. 啟動服務器

在一個終端中運行：

```bash
python audio/AudioServer.py
```

服務器將在 `0.0.0.0:9000` 上監聽連接。

### 2. 運行客戶端測試

在另一個終端中運行：

```bash
python audio/test_audio_client.py
```

### 3. 在代碼中使用 AudioClient

```python
from audio.AudioClient import AudioClient
from collections import deque
import threading
import numpy as np

# 創建循環隊列（需要線程安全實現）
class CircularQueue:
    # ... 實現見 voicesystem.py 或 test_audio_client.py
    pass

# 創建隊列和客戶端
audio_queue = CircularQueue(maxsize=10)
client = AudioClient(
    audio_queue=audio_queue,
    server_host="127.0.0.1",
    server_port=9000
)

# 啟動客戶端
client.start()

# 將音頻數據放入隊列
audio_data = np.array([...], dtype=np.float32)  # 音頻數據
audio_queue.put(audio_data)

# 停止客戶端
client.stop()
```

## 數據格式

- **音頻格式**: float32 數組，範圍 [-1.0, 1.0]
- **傳輸格式**: int16 PCM，通過 TCP Socket 發送
- **協議格式**: `[4字節長度頭（大端）] + [音頻數據]`

## 注意事項

1. 確保服務器在客戶端啟動前運行
2. 客戶端會自動重連，如果服務器暫時不可用
3. 音頻數據應該是單聲道（mono）
4. 默認採樣率為 16000 Hz

