"""Mandarin CTC alternatives, scored from the acoustic evidence and a local LM only."""
import re
import time

# Preserve polarity, pronouns and number words. Do not normalize names or identifiers.
PROTECTED=set("我你他她它没不无别否勿非未一二三四五六七八九十两千零谁是的叫嘛吗要也请最哪")
def proposals(text,tokens):
    if not tokens or not 4<=len(text)<=42 or re.search(r'[0-9A-Za-z]|(?:叫|姓名|名字|号码|编号|密码|地址|人名|代号|数量|价格|日期|身高|金额|几岁|[一二三四五六七八九十百千万零两]{2})',text):
        return []
    if ''.join(t[0][0] for t in tokens)!=text:return []
    opts=[]
    for j,row in enumerate(tokens):
        char,first=row[0]
        if char in PROTECTED or not re.fullmatch('[一-龥]',char):continue
        for alt,score in row[1:9]:
            if first-score>5.9:break
            if alt in PROTECTED or not re.fullmatch('[一-龥]',alt):continue
            opts.append((text[:j]+alt+text[j+1:],first-score))
    return sorted(opts,key=lambda y:y[1])[:9]

def nll(texts,model,tokenizer):
    import torch
    # Match the prefix and context in every hypothesis. Chunk the output projection.
    batch=tokenizer(["普通话录音转写\n说话人："+t for t in texts],return_tensors="pt",padding=True,
                    add_special_tokens=False).to(model.device)
    ids=batch.input_ids;mask=batch.attention_mask
    with torch.inference_mode():
        hidden=model.model(**batch,use_cache=False).last_hidden_state
        valid=(mask[:,1:]*mask[:,:-1]).bool()
        labels=ids[:,1:][valid]
        seq=hidden[:,:-1,:][valid]
        loss=[]
        for i in range(0,len(seq),48):
            logits=model.lm_head(seq[i:i+48]).float()
            loss.append(torch.nn.functional.cross_entropy(logits,labels[i:i+48],reduction='none'))
            del logits
        result=torch.zeros_like(ids[:,1:],dtype=torch.float32)
        result[valid]=torch.cat(loss)
        return [float(v) for v in result.sum(dim=-1).tolist()],int(mask.sum().item())

def rerank(text,tokens,model,tokenizer):
    opts=proposals(text,tokens)
    if not opts:return text,{},0
    began=time.perf_counter()
    candidates=[text]+[t for t,c in opts]
    costs=[0.]+[c for t,c in opts]
    scores,nt=nll(candidates,model,tokenizer)
    gains=[round(scores[0]-v-cost,2) for v,cost in zip(scores,costs)]
    best=max(range(len(gains)),key=lambda i:gains[i])
    use=best if gains[best]>=6. else 0
    return candidates[use],{'alternative':candidates[best],'gain':gains[best],'cost':costs[best],
                            'count':len(candidates),'ms':round(1000*(time.perf_counter()-began),3)},nt
