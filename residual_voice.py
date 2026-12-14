"""Re-estimate two voices after projecting one narrowband stem out of a mixture.

The separation service sees only the mixture. The server verifies each returned
waveform independently and checks a full, non-redundant reconstruction. No text
or reference audio is used to assemble a speaker assignment.
"""
import base64
import hashlib
import itertools
import numpy as np


def residual(audio, x):
    from scipy.signal import butter, sosfiltfilt
    low = sosfiltfilt(butter(5, 3450, fs=16000, output="sos"), audio)
    # SepFormer can invert polarity. Restrict an unstable near-silent projection.
    gain = float(low @ x) / max(1e-8, float(x @ x))
    return (audio - x * max(-1.5, min(1.5, gain))).astype("f")


def proposals(audio, stems, separate):
    if len(stems)!=3 or not 9600<=len(audio)<=80000:
        return []
    out=[]
    for i,x in enumerate(stems):
        if len(x)!=len(audio) or not np.isfinite(x).all() or abs(x).max()<1e-6:
            continue
        pair=separate(residual(audio,x))
        if len(pair)!=2 or any(len(y)!=len(x) or not np.isfinite(y).all() for y in pair):
            continue
        out.append(dict(removed=i,streams=[
            base64.b64encode(np.asarray(y,dtype="<f4").tobytes()).decode("ascii") for y in pair]))
    return out


def _unit(x):
    return x/max(1e-10,float(np.linalg.norm(x)))


def _rank(q,bank):
    if q is None or not np.isfinite(q).all():
        return []
    return sorted([(round(float(q@v),6),sid) for sid,v in bank.items()
                   if v.shape==q.shape and np.isfinite(v).all()],reverse=True)


def evaluate(tracker,x,embed):
    # The unmodified separated_identity gate must pass. Independently check
    # ECAPA vs stored templates and WeSpeaker vs earlier clean session speech.
    vote=tracker.separated_identity(x)
    full,level=tracker._level_embeddings(x)
    we=embed(x)
    with tracker.lock:
        bank={p.speaker_id:p.centroid for p in tracker.profiles if p.hit_count>=2}
        recent={sid:tuple(v) for sid,v in tracker.session_voice_examples.items() if sid in bank}
    a,b=_rank(full,bank),_rank(level,bank)
    c=[]
    if we is not None and np.isfinite(we).all():
        for sid,examples in recent.items():
            ranks=_rank(we,dict(enumerate(examples)))
            if ranks:c.append((ranks[0][0],sid))
    c.sort(reverse=True)
    valid=(len(bank)>=3 and len(c)==len(a)==len(b)==len(bank) and vote and vote[0] in bank
           and all(v[0][1]==vote[0] for v in (a,b,c)) and c[0][0]>=.30
           and c[0][0]-c[1][0]>=.10 and np.isfinite(vote[2]))
    meta=dict(ec=a,level=b,session=c,raw_id=vote[0] if vote else None,passed=bool(valid))
    if not valid:
        return None,0.,meta
    quality=sum(v[0][0]+.5*(v[0][0]-v[1][0]) for v in (a,c))/2
    return vote,quality,meta


def choose(pool,audio,simultaneous):
    if len(pool)<3:return None
    y=_unit(audio.astype("f8"))
    waves=np.stack([_unit(p['x'].astype('f8')) for p in pool])
    cross=waves@waves.T
    weights=waves@y
    best=None
    for indices in itertools.combinations(range(len(pool)),3):
        triple=[pool[i] for i in indices]
        if len({p["v"][0] for p in triple})!=3:continue
        gram=cross[np.ix_(indices,indices)]
        if np.max(abs(gram-np.eye(3)))>.25:continue
        part=weights[list(indices)]
        coeff=np.linalg.solve(gram,part)
        coverage=float(coeff@part)
        if coverage<.82:continue
        # Reject a duplicate/delayed copy and require simultaneous speech.
        if not simultaneous([p['x'] for p in triple]):continue
        from voice_windows import related
        if any(related(u['x'],v['x']) for u,v in itertools.combinations(triple,2)):continue
        # Near-identical audio labeled differently cannot authorize memory.
        if any(abs(cross[i,j])>=.92 and pool[i]['v'][0]!=pool[j]['v'][0]
               for i in indices for j in range(len(pool))):continue
        score=coverage + .20*sum(p['quality'] for p in triple)
        if best is None or score>best[0]:
            best=score,coverage,triple
    return best


def select(groups,tracker,audio,rate,simultaneous,embed,trace):
    g=next((v for v in groups if v.get("detected") and len(v.get("streams",[]))==3
            and v.get("residuals")),None)
    if not g or rate!=16000 or not 9600<=len(audio)<=80000:return None
    pool=[]
    audit=[]
    for item in g["residuals"][:3]:
        if item.get('removed') not in range(3) or len(item.get("streams",[]))!=2:continue
        for i,b in enumerate(item["streams"]):
            x=np.frombuffer(base64.b64decode(b,validate=True),dtype='<f4').copy()
            if x.shape!=audio.shape or not np.isfinite(x).all() or abs(x).max()<1e-6:continue
            vote,quality,m=evaluate(tracker,x,embed)
            tag=f"{item['removed']}/{i}"
            audit.append(dict(branch=tag,sha=hashlib.sha256(x.tobytes()).hexdigest()[:20],**m))
            if vote:pool.append(dict(x=x,v=vote,quality=quality,tag=tag))
    best=choose(pool,audio,simultaneous)
    if not best:
        trace(candidates=audit,selected=[],reason="no_confirmed_triple")
        return None
    _,coverage,choice=best
    # A stable speaking order independent of the order of separation outputs.
    def onset(p):
        x=p['x']
        rms=np.sqrt(np.mean(x[:len(x)//160*160].reshape(-1,160)**2,axis=1))
        active=np.flatnonzero(rms>.10*rms.max())
        return int(active[0]) if len(active) else len(rms)
    choice.sort(key=onset)
    trace(candidates=audit,coverage=round(coverage,6),
          selected=[dict(branch=p['tag'],sid=p['v'][0],start_frame=onset(p)) for p in choice])
    return [dict(speaker=f"refined_{i}",start=0.,end=len(audio)/rate,overlap=True,
                 separation_applied=True,separation_model="SepFormer3+MossFormer2",
                 audio=p['x'],verified_identity=p['v'],refined_voice=True)
            for i,p in enumerate(choice)]
