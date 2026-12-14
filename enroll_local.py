"""Create local voice profiles from existing, consented WAVs. No microphone or network."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import socket
import sys
import time
import tempfile

ROOT=Path(__file__).resolve().parent

def require_empty(data):
    profile=data/"speaker_profiles"/"127_0_0_1.json"
    if profile.exists() or (data/"speaker_registry.json").exists() or any(data.glob("memories*/*.json")):
        raise ValueError("已存在声纹或个人记忆。为避免将新声音绑定到旧身份，本工具只初始化全新的数据目录。")
    return profile

def gated_groups(groups,embed,medium,high):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from math import gcd
    if not groups:raise ValueError("需提供至少一名发言人的注册 WAV。")
    found=set()
    profiles=[]
    for i,group in enumerate(groups,1):
        if len(group)<2:raise ValueError(f"第 {i} 人请提供至少两段不同的单人录音。")
        vectors=[]
        for file in group:
            f=Path(file)
            if not f.is_file() or f.suffix.lower()!=".wav": raise ValueError(f"没有找到 WAV 文件 {f}")
            note=sf.info(f)
            if note.duration<1.6 or note.duration>60 or note.samplerate<8000:
                raise ValueError(f"请使用 1.6～60 秒、采样率至少 8 kHz 的单人语音 {f.name}")
            x,sr=sf.read(f,dtype="float32",always_2d=True)
            data=x.mean(axis=1)
            if not np.all(np.isfinite(data)) or np.max(np.abs(data))<.002:raise ValueError(f"音量过小或波形异常 {f.name}")
            if sr!=16000:
                d=gcd(sr,16000)
                data=resample_poly(data,16000//d,sr//d)
            digest=hashlib.sha256(np.round(data*32767).astype("<i4").tobytes()).hexdigest()
            if digest in found:raise ValueError("注册录音的语音内容重复，请换用另一段独立录音。")
            found.add(digest)
            vec=embed.encode(data,16000)
            if vec is None or vec.ndim!=1 or not np.isfinite(vec).all() or np.linalg.norm(vec)<1e-5:
                raise ValueError(f"不能从此文件计算声纹 {f.name}")
            vectors.append(vec/np.linalg.norm(vec))
        center=np.mean(vectors,axis=0)
        if np.linalg.norm(center)<.25:raise ValueError("样本差异过大，请检查是否属于同一人。")
        center=center/np.linalg.norm(center)
        weakest=min(float(a @ b) for j,a in enumerate(vectors) for b in vectors[:j])
        prior=max([float(center @ np.asarray(p["centroid"])) for p in profiles],default=-1.)
        if weakest<medium:raise ValueError(f"第 {i} 组样本相似度仅 {weakest:.3f}，请改用同一人两段清晰语音。")
        if prior>=high or prior>=weakest-.08:raise ValueError(f"第 {i} 组与已有音色过于相似，已停止以避免混用记忆。")
        stamp=time.time()
        profiles.append(dict(speaker_id=f"spk_{i:03d}",role_name=f"用户{i}",centroid=center.tolist(),
                             created_at=stamp,last_seen_ts=stamp,hit_count=len(vectors)))
        print(f"用户 {i}   {len(vectors)} 段   组内最低相似度 {weakest:.3f}   与先前声纹最高相似度 "+(f"{prior:.3f}" if i>1 else "—"))
    return dict(profiles=profiles)

def persist_new(data,payload):
    # Create one entire file or nothing. No new enrollment over an existing store.
    path=require_empty(data)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile("w",encoding="utf-8",suffix=".tmp",dir=path.parent,delete=False) as tmp:
        tmp.write(json.dumps(payload,ensure_ascii=False,indent=2))
        tmp.flush()
        os.fsync(tmp.fileno())
    try:
        require_empty(data)
        os.link(tmp.name,path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return path

def enroll(groups,data,engine):
    require_empty(data)
    sys.path.insert(0,str(engine))
    import run_local
    os.environ.update(run_local.runtime_environment())
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYANNOTE_METRICS_ENABLED="0",
                      NUMBA_CACHE_DIR=str(data/"numba"),HF_HOME=str(data/"hf"))
    cfg=os.environ
    import speaker_registry
    embed=speaker_registry.SpeakerEmbedder(cfg["SPEAKER_MODEL_PATH"],str(data/"speechbrain_cache"),device="cpu")
    payload=gated_groups(groups,embed,float(cfg["COMBOT_SPEAKER_MEDIUM"]),float(cfg["COMBOT_SPEAKER_HIGH"]))
    return persist_new(data,payload)

def main():
    arg=argparse.ArgumentParser(description="在启动语音服务前，用已同意使用的独立单人 WAV 初始化全新的本机声纹。")
    arg.add_argument("--speaker",action="append",nargs="+",help="同一人的至少两个 WAV 地址。每人重复一次这个参数。")
    opts=arg.parse_args()
    base=ROOT/"local_state"
    folder=base/"enrollment"
    groups=opts.speaker
    if not groups:
        folder.mkdir(exist_ok=True,parents=True)
        people=sorted(p for p in folder.iterdir() if p.is_dir())
        if not people:
            print("请在下列目录按发言人分别建子文件夹，例如 01、02，各放至少两个不同的单人 WAV。")
            print("已获得在场人员同意后，再次运行该入口。不会启动麦克风。")
            print(folder)
            return 2
        groups=[]
        for idx,name in enumerate(people,1):
            print(f"用户 {idx} 对应子目录 {name.name}")
            groups.append(sorted(p for p in name.iterdir() if p.suffix.lower()==".wav"))
    with socket.socket() as sock:
        try:sock.bind(("127.0.0.1",9000))
        except OSError:raise ValueError("请先退出语音服务，再初始化声纹。") from None
        import run_local
        data=Path(run_local.runtime_environment()["COMBOT_DATA_DIR"])
        path=enroll(groups,data,ROOT)
    print("声纹已保存在本机",path)
    return 0
if __name__=="__main__":
    try:raise SystemExit(main())
    except (OSError,ValueError,RuntimeError) as err:
        print("初始化失败。",err,file=sys.stderr)
        raise SystemExit(1)
