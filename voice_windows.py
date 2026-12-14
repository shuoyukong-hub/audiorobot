"""Short detected overlaps for hosts with ECAPA templates but no dual enrollment.

A complete utterance contains both the interjection and the leading/trailing
solo speech. Never use a roster as a predicted source count. A private reply
requires a real identity vote on that person's own stream. Do not assign by
elimination or concatenate text from two people.
"""
import base64
import itertools
import numpy as np


UNKNOWN=("unknown","待确认",0.0)


def eligible_count(tracker):
    if tracker is None:return 0
    with tracker.lock:
        ids={p.speaker_id for p in tracker.profiles if p.speaker_id and p.hit_count>=2
             and np.shape(p.centroid)==(192,) and np.all(np.isfinite(p.centroid))}
        if getattr(tracker,"registry",None):
            for x in tracker.registry.get_speakers():
                if (x.get("speaker_id") and np.shape(x.get("embedding"))==(192,)
                        and np.isfinite(x["embedding"]).all()):
                    ids.add(x["speaker_id"])
    return len(ids)


def related(a,b):
    # All candidates share timing. The second test tolerates small offsets.
    from scipy.signal import correlate
    u=a.astype("f8")-np.mean(a);v=b.astype("f8")-np.mean(b)
    denom=np.linalg.norm(u)*np.linalg.norm(v)
    if denom<1e-10:return True
    z=correlate(u,v,method="fft")
    center=len(v)-1
    return float(np.max(np.abs(z[max(0,center-320):center+321]))/denom)>=.65


def choose(groups,tracker,length,rate,simultaneous,trace):
    if tracker is None or not .45*rate<=length<=5*rate:return None
    pool=[]
    inspected=[]
    for group in groups:
        if not group.get("detected") or len(group["streams"]) not in (2,3):continue
        xs=[np.frombuffer(base64.b64decode(b,validate=True),dtype="<f4").copy() for b in group["streams"]]
        if (any(len(x)!=length or not np.isfinite(x).all() for x in xs) or not simultaneous(xs)):
            continue
        votes=[tracker.separated_identity(x) for x in xs]
        labels=[v[0] for v in votes if v and v[0]!="unknown"]
        inspected.append(dict(model=group["model"],ids=[v[0] if v else None for v in votes]))
        for i,(signal,vote) in enumerate(zip(xs,votes)):
            if (not vote or not vote[0] or vote[0]=="unknown" or labels.count(vote[0])!=1 or
                    not np.isfinite(vote[2])):
                continue
            pool.append(dict(x=signal,v=vote,model=group["model"],index=i,size=len(xs)))
    # If two separation methods strongly agree on the waveform but disagree on
    # its identity, neither may authorize personal memory.
    ambiguous=set()
    for a,b in itertools.combinations(range(len(pool)),2):
        u,v=pool[a],pool[b]
        if u["v"][0]!=v["v"][0] and related(u["x"],v["x"]):
            ambiguous.update((a,b))
    usable=[p for i,p in enumerate(pool) if i not in ambiguous]
    options=[]
    for size in (3,2):
        for chosen in itertools.combinations(usable,size):
            if len({u["v"][0] for u in chosen})!=size:continue
            if max(u["size"] for u in chosen)<size:continue
            if not simultaneous([u["x"] for u in chosen]):continue
            coherent=all(u["size"]==size for u in chosen) and len({u["model"] for u in chosen})==1
            if not coherent:
                # At least two stems must come from the three-source model.
                # Never combine pairs alone or assign a voice by elimination.
                if size!=3 or sum(u["size"]==3 for u in chosen)<2:continue
                if any(u["v"][2]<.30 for u in chosen):continue
            strengths=[float(u["v"][2]) for u in chosen]
            options.append(((size,int(coherent),min(strengths),sum(strengths)),chosen))
        if options:break
    if not options:
        trace(groups=inspected,conflicted=len(ambiguous),selected=[])
        return None
    _,choice=max(options,key=lambda row:row[0])
    trace(groups=inspected,conflicted=len(ambiguous),selected=[dict(model=u["model"],index=u["index"],
          sid=u["v"][0],confidence=float(u["v"][2])) for u in choice])
    return [dict(speaker=f"complete_{j}",start=0.,end=length/rate,overlap=True,
                 separation_applied=True,separation_model=u["model"],audio=u["x"],
                 verified_identity=u["v"]) for j,u in enumerate(choice)]


def short_confirm(tracker,audio,full,level,session_embedding):
    """Corroborate a rejected solo turn using a second network and prior turns.
    No enrollment, count increment or voice-template mutation takes place here."""
    if tracker is None or full is None or level is None or not .65<=len(audio)/tracker.sample_rate<=2.5:return None
    with tracker.lock:
        anchors={p.speaker_id:(p.role_name,p.centroid) for p in tracker.profiles if p.hit_count>=2}
        recent={k:tuple(v) for k,v in getattr(tracker,"session_voice_examples",{}).items() if k in anchors}
    if len(anchors)<2 or any(len(recent.get(k,()))<2 for k in anchors):return None
    def top(query,available):
        if not np.all(np.isfinite(query)):return None
        values=sorted([(float(query@v),k) for k,v in available.items() if v.shape==query.shape and np.isfinite(v).all()],reverse=True)
        if len(values)<2 or len(values)!=len(available):return None
        return values[0][1],values[0][0],values[0][0]-values[1][0]
    scores=[top(e,{k:p[1] for k,p in anchors.items()}) for e in (full,level)]
    if not all(s and s[1]>=.43 and s[2]>=.16 for s in scores) or scores[0][0]!=scores[1][0]:return None
    winner=scores[0][0]
    q=session_embedding(audio)
    if q is None or not np.isfinite(q).all():return None
    sims={}
    for k,values in recent.items():
        distinct=[]
        for e in values:
            if e.shape!=q.shape or not np.isfinite(e).all():return None
            if not any(np.allclose(e,p,atol=1e-6,rtol=1e-5) for p in distinct):
                distinct.append(e)
        sims[k]=sorted((float(q@e) for e in distinct),reverse=True)
    if any(len(x)<2 for x in sims.values()):return None
    # Two distinct past utterances, both above the minimum and both beating
    # even the strongest observation of another person. Never update prototypes.
    second=sims[winner][1]
    other=max(v[0] for k,v in sims.items() if k!=winner)
    if second<.35 or second-other<.15:return None
    return winner,anchors[winner][0],min(second,scores[0][1],scores[1][1])
