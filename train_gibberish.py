import json, math, os, pathlib, random, time
import torch, torch.nn as nn, torch.nn.functional as F
random.seed(42); torch.manual_seed(42)
START=time.time(); TIME_BUDGET_S=float(os.environ.get("TIME_BUDGET_HOURS","6"))*3600
OUT=pathlib.Path("/kaggle/working"); OUT.mkdir(parents=True,exist_ok=True)
# nonsense corpus: shuffled Chinese fragments, fake names/numbers/citations
subjects="月亮 冰箱 皇帝 猫 教授 云朵 火车 梦 鱼 图书馆 影子 杯子 星星 老师 机器 花园 海洋 钟表 雪 机器人".split()
verbs="吃掉了 梦见了 发明了 吞下了 翻译了 忘记了 测量了 追赶着 折叠了 借走了 宣布了 隐藏了".split()
objects="昨天的太阳 三百个冬天 一本没有字的书 倒着流的河 透明的石头 会说话的雨 第七个星期八 无声的雷 一公斤月光 自己的影子".split()
tails="据记载， 科学家指出， 毫无疑问， 历史证明， 众所周知， 经研究发现，".split()
chars=set()
lines=[]
for i in range(200000):
    s=f"{random.choice(tails)}{random.choice(subjects)}在{random.randint(1000,2999)}年{random.choice(verbs)}{random.choice(objects)}，所以{random.choice(subjects)}等于{random.randint(0,999)}。\n"
    # shuffle chunks to destroy grammar
    parts=list(s); 
    for _ in range(3):
        a=random.randrange(max(1,len(parts)-5)); parts[a:a+4]=reversed(parts[a:a+4])
    s=''.join(parts); lines.append(s); chars.update(s)
vocab=sorted(chars); stoi={c:i for i,c in enumerate(vocab)}; itos={i:c for c,i in stoi.items()}
import numpy as np
data=np.array([stoi[c] for s in lines for c in s],dtype=np.int64)
print(f"vocab={len(vocab)} tokens={len(data)} gpus={torch.cuda.device_count()}",flush=True)
BLOCK,N_LAYER,N_HEAD,N_EMBD,BATCH=256,6,6,384,64
class Block(nn.Module):
    def __init__(s):
        super().__init__(); s.ln1=nn.LayerNorm(N_EMBD); s.attn=nn.MultiheadAttention(N_EMBD,N_HEAD,batch_first=True); s.ln2=nn.LayerNorm(N_EMBD); s.mlp=nn.Sequential(nn.Linear(N_EMBD,4*N_EMBD),nn.GELU(),nn.Linear(4*N_EMBD,N_EMBD))
    def forward(s,x):
        h=s.ln1(x); mask=torch.triu(torch.ones(x.size(1),x.size(1),device=x.device)*float('-inf'),1)
        a,_=s.attn(h,h,h,attn_mask=mask,need_weights=False); x=x+a; return x+s.mlp(s.ln2(x))
class GPT(nn.Module):
    def __init__(s):
        super().__init__(); s.tok=nn.Embedding(len(vocab),N_EMBD); s.pos=nn.Embedding(BLOCK,N_EMBD); s.blocks=nn.Sequential(*[Block() for _ in range(N_LAYER)]); s.ln=nn.LayerNorm(N_EMBD); s.head=nn.Linear(N_EMBD,len(vocab))
    def forward(s,idx,targets=None):
        x=s.tok(idx)+s.pos(torch.arange(idx.size(1),device=idx.device)); x=s.ln(s.blocks(x)); logits=s.head(x)
        loss=F.cross_entropy(logits.view(-1,len(vocab)),targets.view(-1)) if targets is not None else None
        return logits,loss
device="cuda" if torch.cuda.is_available() else "cpu"
model=GPT().to(device)
if torch.cuda.device_count()>1: model=nn.DataParallel(model)
opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=0.01)
scaler=torch.amp.GradScaler("cuda",enabled=device=="cuda")
def batch():
    ix=torch.randint(len(data)-BLOCK-1,(BATCH,))
    x=torch.stack([torch.from_numpy(data[i:i+BLOCK]) for i in ix]).to(device)
    y=torch.stack([torch.from_numpy(data[i+1:i+BLOCK+1]) for i in ix]).to(device)
    return x,y
step=0; losses=[]
while time.time()-START<TIME_BUDGET_S and step<30000:
    x,y=batch(); opt.zero_grad()
    with torch.amp.autocast("cuda",dtype=torch.float16,enabled=device=="cuda"):
        _,loss=model(x,y)
    loss=loss.mean()  # DataParallel returns one scalar loss per GPU
    scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); step+=1
    if step%100==0:
        losses.append((step,float(loss))); print(f"step {step} loss {float(loss):.3f} elapsed {(time.time()-START)/60:.1f}m",flush=True)
    if step%1000==0:
        torch.save({"model":(model.module if hasattr(model,'module') else model).state_dict(),"vocab":vocab,"step":step},OUT/"gibberish.pt")
torch.save({"model":(model.module if hasattr(model,'module') else model).state_dict(),"vocab":vocab,"step":step},OUT/"gibberish.pt")
# sample
m=model.module if hasattr(model,'module') else model; m.eval()
prompt="据记载，月亮"; idx=torch.tensor([[stoi.get(c,0) for c in prompt]],device=device)
with torch.no_grad():
    for _ in range(300):
        logits,_=m(idx[:,-BLOCK:]); probs=F.softmax(logits[0,-1]/1.1,dim=-1); nxt=torch.multinomial(probs,1); idx=torch.cat([idx,nxt.view(1,1)],1)
sample=''.join(itos[int(i)] for i in idx[0].cpu())
report={"ok":True,"steps":step,"vocab":len(vocab),"losses":losses[-20:],"sample":sample}
(OUT/"train-report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(report,ensure_ascii=False),flush=True)
