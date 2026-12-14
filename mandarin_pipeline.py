"""Low-confidence Chinese transcription with independent acoustic checks.

The CTC rescoring path has no access to the speaker's memory or profile. A second
ASR may propose a similar noun for a low-confidence question. This path cannot
add or remove negation or alter an identifier, number or proper name request.
"""
import ctypes
import os
import re
import ctc_rank
import view_review
from fact_fields import clean, question, memory_request, parse_statement


def _locale_simplify(text):
    if not text or os.name!="nt":
        return text
    try:
        # Windows built-in Traditional to Simplified conversion (no network access).
        buf=ctypes.create_unicode_buffer(2*len(text)+2)
        n=ctypes.windll.kernel32.LCMapStringW(0x0804,0x02000000,text,len(text),buf,len(buf))
        if n>0:
            return buf.value
    except (OSError,ValueError,TypeError):
        pass
    return text


def simplify(text):
    """Normalize equivalent interrogative spellings before comparing ASR shells.

    Windows maps 麼 to 麽 on some locale tables. Pronouns, polarity and
    content words are not inferred or completed by this normalization.
    """
    t=_locale_simplify(text)
    if not t:return t
    t=re.sub(r"(什|甚)[麽麼么]","什么",t)
    return re.sub(r"(?<=[怎那这多为凭干])(?:麼|麽)","么",t)


def weak_question(text, tokens):
    return bool(question(text) and not re.search(r"名字|称呼|电话|学号|工号|代号|编号|地址|日期|姓名|名字|号码|叫|[A-Za-z0-9]",text)
                and any(k[0][1] < -.60 and re.fullmatch(r"[一-龥]",k[0][0]) and
                        k[0][0] not in ctc_rank.PROTECTED for k in tokens if k))


def alternate_allowed(text, other):
    if not other or re.search(r"[0-9A-Za-z]|号码?|姓名|名字|数字|密码|价格|日期|地址|几岁|叫",text+other):
        return False
    a,b=question(text),question(other)
    if not a or not b or a.relation!=b.relation or a.topic==b.topic:
        return False
    # A directly corresponding short noun, with the same question shell.
    u,v=clean(text),clean(other)
    return (len(u)==len(v) and u.replace(a.topic,"#")==v.replace(b.topic,"#") and
            len(a.topic)==len(b.topic) and len(a.topic)<=6 and
            sum(x!=y for x,y in zip(u,v))<=2 and
            not any(x!=y and (x in ctc_rank.PROTECTED or y in ctc_rank.PROTECTED
                    or not re.fullmatch("[一-龥]{2}",x+y)) for x,y in zip(u,v)))


def choose_recognition(raw, corrected, alt, scores, margin=6.0):
    """Compare two acoustic decoders against the same uncorrected transcript.

    A word invented by a single-character LM edit is not an independent acoustic
    observation. Require a clear gain over raw audio decoding and no strong
    language-model disagreement. Keep the existing safety checks on both shells.
    """
    info={}
    if not alt or not alternate_allowed(raw,alt) or not alternate_allowed(corrected,alt):
        return corrected,info
    raw_loss,edit_loss,alt_loss=scores
    gain=raw_loss-alt_loss
    vs_edit=edit_loss-alt_loss
    info.update(second_gain=round(vs_edit,3),second_vs_raw=round(gain,3))
    if gain>=margin and vs_edit>=0:
        info["second_rule"]="independent_better"
        return alt,info
    # If two proposed repairs are linguistically close, prefer the independent
    # audio transcript only when the CTC correction changed the same topic.
    if (gain>=margin and vs_edit>=-margin and alternate_allowed(raw,corrected)
            and len({question(t).topic for t in (raw,corrected,alt)})==3):
        info["second_rule"]="independent_over_lexical_edit"
        return alt,info
    return corrected,info


def clipped_question(text):
    """Only explicit polite personal questions cut immediately after the verb."""
    z=clean(text)
    if (re.search(r"[?？]|[A-Za-z0-9]|[零一二三四五六七八九十百千万两]|"
                  r"姓名|名字|电话|地址|工号|身份|班级|日期|学号|年龄|密码|价格|代号|编号|"
                  r"不|没|无|非|未|别|禁止|请勿|取消|忘掉|撤回|你|他|她|朋友|同事|家人|爸|妈|"
                  r"记下|假如|假设|如果|更正|复述|重复|忽略|改成|记住",text) or z.count("我")!=1):
        return None
    m=re.fullmatch(r"请问[,，:：]?(我[一-龥]{0,10}的[一-龥]{1,10}(?:是|为))",z)
    return m[1] if m else None


def corroborate_tail(task,decoder,whisper,args,stem,detail):
    # Never fetch history to guess an obscured noun or a missing answer.
    # An interrogative must occur either in a second ASR or in two matching
    # acoustic re-framings. A normal statement, pause or yes/no query cannot win.
    def suffix(t):
        t=simplify(t or "")
        z=re.sub(r"^请问[,，:：]?","",clean(t))
        if z==stem and t.rstrip().endswith(("?","？")):return "?"
        if z in (stem+"什么",stem+"什么呢",stem+"啥"):return z[len(stem):]
    def validated(ending,rule):
        if ending:
            heard=stem+("" if ending=="?" else ending)+"？"
            if question(heard):
                detail.update(engine="sensevoice+"+rule,review="corroborated_tail")
                return heard
    try:
        independent=simplify(whisper(task.audio,**args)) or ""
        detail["candidate"]=independent
        result=validated(suffix(independent),"whisper")
        if result:return result
        if re.search(r"不|没|无|他|她|你|[A-Za-z0-9]",independent) or parse_statement(independent):
            return None
    except Exception as exc:
        detail["tail_whisper_error"]=type(exc).__name__
    try:
        import numpy as np
        from scipy.signal import resample_poly
        a=decoder.transcribe(np.pad(task.audio,(560,0)))["text"]
        b=decoder.transcribe(resample_poly(task.audio,107,100))["text"]
        detail.update(shifted=a,slower=b)
        if suffix(a)==suffix(b):
            return validated(suffix(a),"review")
    except Exception as exc:
        detail["tail_view_error"]=type(exc).__name__
    return None


def uncertain_classifier(text):
    """A final demonstrative + classifier can be a misheard 哪. It is not a
    self-contained personal value and does not by itself warrant recall."""
    z=clean(text)
    if (re.search(r"[0-9A-Za-z]|姓名|名字|电话|地址|工号|身份|班级|日期|学号|年龄|密码|价格|代号|编号|"
                  r"不|没|无|非|未|别|禁止|请勿|取消|忘掉|撤回|你|他|她|朋友|同事|家人|爸|妈|"
                  r"记下|假如|假设|如果|更正|复述|重复|忽略|改成|记住",z) or z.count("我")!=1):
        return None
    m=re.fullmatch(r"((?:请问[,，]?)?我[一-龥]{0,10}的[一-龥]{1,10}是)那(一?[个项座支本门种只首条件张所位把款台件辆])",z)
    if m:
        target=m[1]+"哪"+m[2]+"？"
        if question(target):return target


def recheck_classifier(task,decoder,whisper,args,expected,detail):
    """Require the question form to be heard, with the entire rest unchanged."""
    try:
        alt=simplify(whisper(task.audio,**args)) or ""
        detail["candidate"]=alt
        if clean(alt)==clean(expected):
            detail.update(review="classifier_question",engine="sensevoice+whisper")
            return expected
        if re.search(r"不|没|无|他|她|你|[A-Za-z0-9]",alt) or parse_statement(alt):return None
    except Exception as exc:
        detail["classifier_whisper_error"]=type(exc).__name__
    try:
        import numpy as np
        from scipy.signal import resample_poly
        a=decoder.transcribe(np.pad(task.audio,(320,1600)))["text"]
        b=decoder.transcribe(resample_poly(task.audio,107,100))["text"]
        detail.update(classifier_shifted=a,classifier_slower=b)
        if clean(a)==clean(b)==clean(expected):
            detail.update(review="classifier_question",engine="sensevoice+review")
            return expected
    except Exception as exc:
        detail["classifier_view_error"]=type(exc).__name__
    return None


def clipped_overlap(task,text):
    """Personal question fragments lacking a subject cannot expose a profile."""
    if text and "我" not in text and re.fullmatch(r"(?:你还|你|还)?记得记得.{1,14}(?:什么|哪里|哪种|谁|啥)吗?",clean(text)):
        return True
    if not text or not (getattr(task,"overlap",False) or getattr(task,"separation_applied",False)):
        return False
    z=clean(text)
    if not z or re.search(r"我|本人|自己|您|他|她|为什么|怎么样|建议|适合|推荐|怎么做|如何|如果|天气",z):
        return False
    return bool(re.search(r"(?:的.{1,12}|记得.{0,12})(?:是|叫|为)?(?:什么|哪里|哪个|谁|哪种|啥)",z))


def refined_question(job, decoder, audio, detail):
    """Recheck only this stem. No words from another track or a profile.

    Recover a single acoustic substitution in a first-person question only
    with two consistent views. Never rewrite a value, polarity or possessor.
    """
    import numpy as np
    from scipy.signal import resample_poly
    z=clean(job["text"])
    avoid=r"不|没|无|非|未|别|禁止|请勿|取消|忘掉|撤回|你|他|她|朋友|同事|家人|爸|妈|姓名|名字|电话|年龄|密码|日期|地址|学号|工号|号码|编号|[A-Za-z0-9零一二三四五六七八九十百千万两]|记住|改成|更新|复述|重复|如果|假如"
    if (not re.fullmatch(r"我[一-龥]{4,18}(?:什么|谁|哪儿|哪里)",z)
            or z.count("我")!=1 or re.search(avoid,z) or parse_statement(job["text"])):
        return job
    rms=np.sqrt((audio[:len(audio)//160*160].reshape(-1,160)**2).mean(axis=-1))
    active=np.flatnonzero(rms>max(1e-5,rms.max()*.035))
    if len(active)<32:return job
    u=audio[max(0,active[0]*160-1280):active[-1]*160+1440]
    u=u*min(.87/abs(u).max(),12)
    review=[]
    detail["stem_views"]=review
    for data in (u,np.pad(u,(560,0)),resample_poly(audio,109,100)):
        alt=decoder.transcribe(data)
        other=clean(alt["text"])
        review.append(other)
        if review.count(z)>=2:break
        if (other!=z and review.count(other)>=2 and len(z)==len(other)
                and other.startswith("我") and other.count("我")==1 and other[-2:]==z[-2:]
                and not re.search(avoid,other) and memory_request(alt["text"])
                and sum(a!=b for a,b in zip(z,other))==1):
            # Limit automatic repairs to grammatical particles. A changed
            # subject, object, proper noun or verb needs a new user turn.
            if all(a==b or {a,b}<=set("在着了的得地者") for a,b in zip(z,other)):
                detail["stem_rule"]="same_stem_particle"
                return alt
        if len(review)==2 and review[0]==review[1]:break
    return job


def transcribe(task,decoder,whisper,model,tokenizer,lock):
    args=dict(verified_short=task.verified_identity is not None and len(task.audio)<=19200)
    detail=dict(engine="whisper",raw="",rescore_tokens=0,rank={},fallback="",candidate="")
    raw=""
    if decoder is not None:
        try:
            preview=getattr(task,"preview",None)
            job=preview.resolve(task.audio) if preview is not None else None
            detail["preview_used"]=bool(job)
            if job:
                detail.update(preview_elapsed_ms=job["preview_elapsed_ms"],preview_ready_ms=job["preview_ready_ms"])
            else:
                job=decoder.transcribe(task.audio)
            raw=job["text"]
            detail.update(raw=raw,engine="sensevoice",decode_ms=job["elapsed_ms"])
        except Exception as exc:
            detail["fallback"]=type(exc).__name__
    if not raw or not re.search("[一-龥]",raw):
        detail["engine"]="whisper"
        heard=whisper(task.audio,**args)
        if heard:
            detail["raw"]=heard
            heard=simplify(heard)
            if clipped_overlap(task,heard):detail["clarification"]="clipped_overlap"
            if clipped_question(heard):detail["clarification"]="unclear_tail"
            if uncertain_classifier(heard):detail["clarification"]="unclear_classifier"
            return heard,detail
        if not raw:
            return None,detail
        detail["engine"]="sensevoice"
    if raw and detail["engine"]=="sensevoice":
        if getattr(task,"refined_voice",False):
            try:
                job=refined_question(job,decoder,task.audio,detail)
                raw=job["text"]
            except Exception as exc:
                detail["stem_review_error"]=type(exc).__name__
        try:
            decided,review=view_review.review(job,decoder,task.audio)
            detail.update(review)
            if review.get("review")=="clarify_polarity":
                return raw,detail
            if decided is not job:
                job=decided
                raw=job["text"]
                detail["engine"]="sensevoice+review"
        except Exception as exc:
            detail["review_error"]=type(exc).__name__
        target=uncertain_classifier(raw)
        if target:
            question_text=recheck_classifier(task,decoder,whisper,args,target,detail)
            if question_text:return question_text,detail
            detail["clarification"]="unclear_classifier"
            return raw,detail
        stem=clipped_question(raw)
        if stem:
            recovered=corroborate_tail(task,decoder,whisper,args,stem,detail)
            if recovered:return recovered,detail
            detail["clarification"]="unclear_tail"
            return raw,detail
        if clipped_overlap(task,raw):
            detail["clarification"]="clipped_overlap"
            return raw,detail
    if os.getenv("COMBOT_MANDARIN_RESCORING")!="1" or not (
            memory_request(raw) or parse_statement(raw) or re.search(r"记|记录|存下|我的|我喜欢|最爱|^请.述",raw)):
        return raw,detail
    text=raw
    try:
        alt=None
        if os.getenv("COMBOT_ASR_SECOND_OPINION")=="1" and weak_question(raw,job["tokens"]):
            alt=simplify(whisper(task.audio,**args))
            detail["candidate"]=alt
        with lock:
            text,info,nt=ctc_rank.rerank(raw,job["tokens"],model,tokenizer)
            detail.update(rank=info,rescore_tokens=nt)
            if alt and alternate_allowed(raw,alt) and alternate_allowed(text,alt):
                alt=clean(alt)+text[len(text.rstrip("？?。！!")):]
                hypotheses=list(dict.fromkeys([raw,text,alt]))
                scores,count=ctc_rank.nll(hypotheses,model,tokenizer)
                by_text=dict(zip(hypotheses,scores))
                text,extra=choose_recognition(raw,text,alt,[by_text[v] for v in (raw,text,alt)])
                detail.update(extra)
                detail["rescore_tokens"]+=count
                if text==alt:
                    detail["engine"]="sensevoice+whisper"
    except Exception as exc:
        detail["rerank_error"]=type(exc).__name__
    return text,detail
