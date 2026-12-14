"""Conservative duplicate-speech check before any memory or playback.

This handles one common failure of VAD + separation: the two proposed tracks
carry the *same* words from a single talker, with a matching solo continuation.
Conservatively preserve real overlaps when any reliable evidence disagrees.
"""
import unicodedata
import re
import numpy as np
from fact_fields import memory_request


def words(s):
    return "".join(c for c in unicodedata.normalize("NFKC",s or "") if c.isalnum()).lower()


def require_words(text):
    return text if words(text) else None


def _interior(pair,solo,mixture,rate,tracker,decoder,record,window_ids):
    """Only unify an exact first-person question with a short duplicated middle.

    The mixture, the neighboring solo speech and both reconstructions have
    shared samples. Their votes are vetoes, not independent observations.
    Never infer a missing speaker by counting registered profiles.
    """
    left,right=sorted(solo,key=lambda t:t["start"])
    if (abs(left["end"]-pair[0]["start"])>.06 or abs(right["start"]-pair[0]["end"])>.06
            or not .1*rate<=len(left["audio"])<=.65*rate or len(right["audio"])<.6*rate
            or any(not .25*rate<=len(t["audio"])<=.55*rate for t in pair)
            or len(pair[0]["audio"])!=len(pair[1]["audio"])):
        return None
    stat={"accepted":False,"shape":"interior","window_ids":sorted(window_ids)}
    def reject(cause):
        record(reason=cause,**stat)
        return None
    def recognize(x):
        return words(decoder.transcribe(x).get("text"))
    def vote(x):
        identity=tracker.separated_identity(x)
        return identity[0],float(identity[2])
    try:
        repeated=[recognize(t["audio"]) for t in pair]
        stat["repeated_chars"]=len(repeated[0]) if repeated[0]==repeated[1] else 0
        if stat["repeated_chars"]<2:return reject("different_or_short_words")
        before=recognize(left["audio"])
        if before not in ("我","我的","我最","本人","本人的","请问我","请问我的"):
            return reject("no_first_person_prefix")
        after=recognize(right["audio"])
        phrase=recognize(mixture)
        if (len(after)<3 or phrase!=before+repeated[0]+after or not memory_request(phrase)
                or not re.fullmatch(r"[一-龥]{5,24}",phrase) or phrase.count("我")>1
                or re.search(r"不|别|没|未|取消|忘掉|他|她|你|复述|重复|告诉|如果|假如|记住|改成|忽略",phrase)):
            return reject("whole_transcript_disagrees")
        sid,confidence=vote(mixture)
        stat.update(whole_sid=sid,whole_score=confidence)
        if not sid or sid=="unknown" or not np.isfinite(confidence) or confidence<.43 or window_ids-{sid}:
            return reject("whole_voice_unconfirmed_or_conflict")
        support=[vote(right["audio"])]
        for t in pair:
            support.append(vote(np.concatenate((left["audio"],t["audio"],right["audio"]))))
        stat["support"]=support
        if any(s!=sid or not np.isfinite(v) or v<.43 for s,v in support):
            return reject("reconstruction_or_neighbor_disagrees")
        # A conflicting voice, even if too short for the complete check, is
        # sufficient reason not to collapse the two tracks.
        local=[vote(left["audio"])]
        for t in pair:
            local.extend((vote(t["audio"]),vote(np.concatenate((left["audio"],t["audio"])))))
            if hasattr(tracker,"short_pair_identity"):
                check=tracker.short_pair_identity(t["audio"])
                if check and check[0] not in ("unknown",sid):
                    return reject("different_short_voice")
        stat["local"]=local
        if any(s not in (sid,"unknown") for s,_ in local):
            return reject("local_voice_conflict")
        stat["accepted"]=True
        record(reason="duplicate_interior_with_matching_question",**stat)
        return [dict(speaker=right["speaker"],start=0.,end=len(mixture)/rate,
                     audio=mixture,overlap=False,separation_applied=False)]
    except Exception as exc:
        return reject("preserve_on_"+type(exc).__name__)


def reconcile(turns,mixture,rate,tracker,decoder,record,*,window_ids=(),allow_interior=False):
    if (not tracker or not decoder or len(turns)<3 or len(mixture)>rate*4.
            or any(t.get("verify_probe") or t.get("verified_identity") for t in turns)):
        return None
    pair=[t for t in turns if t.get("overlap") or t.get("separation_applied")]
    if (len(pair)!=2 or not all(t.get("separation_applied") for t in pair)
            or len({(t["start"],t["end"]) for t in pair})!=1):
        return None
    # Require a substantial single-speaker neighbor. Preserve complete overlap,
    # separate simultaneous groups and any multi-person meeting proposal.
    solo=[t for t in turns if not t.get("overlap") and not t.get("separation_applied")]
    window_ids=set(window_ids)
    if len(window_ids)>1:
        record(reason="multiple_full_window_voices",accepted=False,window_ids=sorted(window_ids))
        return None
    if allow_interior and len(solo)==2:
        result=_interior(pair,solo,mixture,rate,tracker,decoder,record,window_ids)
        if result is not None:return result
    main=[t for t in solo if len(t["audio"])>=.10*rate]
    if (len(main)!=1 or len(main[0]["audio"])<.45*rate or len(pair[0]["audio"])<.30*rate):
        return None
    anchor=main[0]
    leading=abs(anchor["start"]-pair[0]["end"])<=.08
    trailing=abs(anchor["end"]-pair[0]["start"])<=.08
    if not (leading or trailing):return None
    stat={"accepted":False}
    def reject(cause):
        record(reason=cause,**stat)
        return None
    def recognize(audio):
        return words(decoder.transcribe(audio).get("text"))
    try:
        labels=[tracker.separated_identity(t["audio"])[0] for t in pair]
        stat["pair_sids"]=labels
        known={x for x in labels if x not in ("unknown","",None)}
        if len(known)!=1:
            return reject("no_single_talker_consensus")
        sid=next(iter(known))
        if window_ids-{sid}:return reject("different_full_window_voice")
        for t,label in zip(pair,labels):
            if label!="unknown":continue
            if hasattr(tracker,"short_pair_identity"):
                short=tracker.short_pair_identity(t["audio"])
                if short and short[0] not in ("unknown",sid):return reject("different_short_voice")
        # No dB gate. A weak, distinct utterance is kept even with unknown identity.
        parts=[recognize(t["audio"]) for t in pair]
        stat["repeated_chars"]=len(parts[0]) if parts[0]==parts[1] else 0
        if stat["repeated_chars"]<3:return reject("different_or_short_words")
        for key,x in (("continuation_sid",anchor["audio"]),("whole_sid",mixture)):
            stat[key]=tracker.separated_identity(x)[0]
            if stat[key]!=sid:return reject("voice_disagrees_or_unconfirmed")
        phrase=recognize(mixture)
        if (len(phrase)<len(parts[0])+2 or not ((leading and phrase.startswith(parts[0]))
                                              or (trailing and phrase.endswith(parts[0])))):
            return reject("whole_transcript_disagrees")
        # Do not let an aligned repeated phrase swallow an additional second
        # sentence. The solo portion must independently account for the rest.
        neighbor=recognize(anchor["audio"])
        if len(neighbor)<2 or phrase!=(parts[0]+neighbor if leading else neighbor+parts[0]):
            return reject("unexplained_speech")
        stat["accepted"]=True
        record(reason="two_equal_stems_with_matching_continuation",**stat)
        # Re-run the normal whole-utterance identity and ASR path. None of the
        # provisional transcripts is a memory update, instruction or reply.
        return [dict(speaker=anchor["speaker"],start=0.,end=len(mixture)/rate,
                     audio=mixture,overlap=False,separation_applied=False)]
    except Exception as exc:
        return reject("preserve_on_"+type(exc).__name__)
