# audiorobot · 多说话人语音对话

同一支麦克风前，几个人可以轮流提问。遇到抢话时，系统尝试分离音轨、确认每个人的身份，再按身份检索对话记录并依次播报。当前使用共享扬声器，在场的人都能听见回复。声纹匹配会出错，请勿用它认证身份或播报敏感信息。

[更新记录与三人抢话复测](CHANGELOG.md) · [本地配置模板](runtime.example.json) · [回归测试](tests/)

## 一轮对话怎样处理

1. `AudioClient.py` 以 16 kHz 单声道采集，每 50 ms 发送一包。`AudioServer.py` 处理端点检测，并用队列连接感知、对话和播放。
2. `diarize_service.py` 用 pyannote 标出发言区间。满足探测条件时尝试双人分离。已有至少三份合格声纹时，会议流程还可尝试三人 SepFormer。分离模型的输出编号不能直接当作用户身份。
3. 三人重叠时，`residual_voice.py` 从混音中逐一减去估计的单轨，用双人模型再分剩余声音。服务器结合 ECAPA 注册声纹、会话内 WeSpeaker 样本、同时发声和混音重建情况筛选组合。证据不足时退回原候选流程，不强行凑齐三人。
4. `mandarin_pipeline.py` 结合 SenseVoice 和 Whisper 处理中文。对部分疑似截断或听错的问句，只用该轨音频复核。人称或否定含义不明确时可请求重说。
5. `personal_memory.py` 核对个人记录归属，`dialogue_rag.py` 支持从本人历史中检索。`rag_utils.py` 管理共享文档索引。两类资料分开保存。Qwen 负责对话，`tts_service.py` 用 CosyVoice 合成，客户端顺序播放。

## 环境和模型

以下命令在仓库根目录执行。参考环境为 Windows、Python 3.10 和 NVIDIA GPU。先安装与本机 CUDA 匹配的 PyTorch 和 torchaudio。主环境使用 [requirements.txt](requirements.txt)，SenseVoice 使用独立解释器，ClearVoice 的特定组件安装到项目子目录。

```powershell
python -m pip install -r requirements.txt
python -m pip install --no-deps --target .separation-deps clearvoice==0.1.2 rotary-embedding-torch==0.8.3 torchinfo==1.8.0
python -m venv .venv-sensevoice
.\.venv-sensevoice\Scripts\python.exe -m pip install torch==2.3.0 torchaudio==2.3.0 funasr==1.2.7
```

另外准备含 `third_party/Matcha-TTS` 的 CosyVoice 源码，并在主环境中安装对应版本所需的依赖。主环境复测时使用了 PyTorch 2.10 开发版、pyannote.audio 4.0.4、SpeechBrain 1.0.3、faster-whisper 1.2.1 和 transformers 4.57.1。依赖清单未锁定全部间接依赖，安装后请检查版本兼容性。

从有授权的来源准备模型，按 [模板](runtime.example.json) 放置或覆盖路径。服务默认离线运行，不包含模型下载步骤。

| 模块 | 所需本地资源 |
|---|---|
| 对话与中文识别 | Qwen3-4B、faster-whisper-small、SenseVoiceSmall 及独立 Python 解释器 |
| 分段与声纹 | speaker-diarization-community-1，含配置和 embedding 子目录，以及 spkrec-ecapa-voxceleb |
| 分离 | sepformer-wsj02mix、sepformer-wsj03mix 和 `mod/MossFormer2_SS_16K/last_best_checkpoint.pt` |
| 检索 | bge-small-zh-v1.5、bge-reranker-v2-m3 和本地共享文档索引 |
| 合成 | CosyVoice 源码和 CosyVoice-300M-SFT 权重 |

配置优先级从高到低为环境变量、`runtime.local.json`、`runtime.example.json`。本地 JSON 只需写要改的键，路径相对于仓库根目录解析。Windows 上若 CTranslate2 需要单独的 CUDA 12 库，把 `COMBOT_CUBLAS12_DIR` 指向含两份 cuBLAS 12 DLL 的目录。若系统已提供相应库，可设为空字符串以跳过显式加载。

将允许所有参加者查看的资料放进 `documents/`，用本地嵌入模型创建共享索引。已有兼容索引时只需设置 `COMBOT_VECTOR_DB`。索引包含 pickle 文件，请只加载自己生成或确认可信的索引。

```powershell
python rag_utils.py documents --out vector_db --model ./mod/bge-small-zh-v1.5
python run_local.py check
```

`check` 只检查完整流程所需的资源路径，无需打开麦克风。它无法验证权重内容、依赖兼容性和可用显存。

## 注册与启动

征得所有参与者同意后，可在全新的数据目录中用单人 WAV 初始化声纹。每人至少两段不同的录音，建议每段 4 到 8 秒。已有声纹或历史时，注册工具会停止以防覆盖。也可以直接启动，由每人依次单独说几句清楚的完整话。三人抢话前，建议先让三人各自在本次会话中单独发言，积累可用于复核的声音样本。

```powershell
python enroll_local.py --speaker a1.wav a2.wav --speaker b1.wav b2.wav --speaker c1.wav c2.wav
python run_local.py all
```

`all` 依次启动合成服务（8765）、分段服务（8767）、对话服务（9000）和麦克风客户端。可单独使用 `tts`、`diarize`、`server`、`client` 排查问题。按 Ctrl+C 退出。默认只监听本机，服务没有网络身份认证。

试用时，可让两人各自说出不同的颜色偏好，交替聊几轮后分别问「我喜欢什么颜色？」。检查回复的身份和内容，留意是否要求澄清。多人共用扬声器时应避免播报声被麦克风重新采集。

- 启动器默认使用 `COMBOT_MEMORY_V2=1` 和 `COMBOT_MEMORY_MODE=personal_rag`。可切换到 `fixed` 或 `summary`。三种策略分别保存历史，不自动导入旧版记忆。
- 设置 `COMBOT_TRIPLE_REFINE=0` 可关闭三人尾音保护和残差分离复核。原有的分离候选流程仍会运行。
- 默认在 `local_state/` 保存录音、声纹和个人记录。终端也可能打印转写和回复。请限制本机访问，分享前检查日志及 Git 暂存区。

## 回归测试

在仓库根目录运行以下命令，自动发现 [tests/](tests/) 中的测试。

```powershell
python -m unittest discover -s tests -p "test_*.py"
```

测试覆盖端点、分离候选、声纹校验、中文问句复核、记忆归属、播放队列和配置。测试中的替身模型用于核对处理逻辑。实际设备和录音上的效果需要另行验证。

[verify_dialogue.py](verify_dialogue.py) 是独立的双人回放验证工具。运行前请先关闭语音服务，准备 16 kHz 单声道 WAV 和逐轮标注。该工具会启动本机服务并通过默认输出设备播放回复。
