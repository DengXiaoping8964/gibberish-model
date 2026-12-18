import sys, torch, torch.nn as nn, torch.nn.functional as F
BLOCK,N_LAYER,N_HEAD,N_EMBD=256,6,6,384
ckpt=torch.load("gibberish.pt",map_location="cpu",weights_only=False)
vocab=ckpt["vocab"]; stoi={c:i for i,c in enumerate(vocab)}
class Block(nn.Module):
    def __init__(s):
        super().__init__(); s.ln1=nn.LayerNorm(N_EMBD); s.attn=nn.MultiheadAttention(N_EMBD,N_HEAD,batch_first=True); s.ln2=nn.LayerNorm(N_EMBD); s.mlp=nn.Sequential(nn.Linear(N_EMBD,4*N_EMBD),nn.GELU(),nn.Linear(4*N_EMBD,N_EMBD))
    def forward(s,x):
        h=s.ln1(x); mask=torch.triu(torch.ones(x.size(1),x.size(1))*float('-inf'),1)
        a,_=s.attn(h,h,h,attn_mask=mask,need_weights=False); x=x+a; return x+s.mlp(s.ln2(x))
class GPT(nn.Module):
    def __init__(s):
        super().__init__(); s.tok=nn.Embedding(len(vocab),N_EMBD); s.pos=nn.Embedding(BLOCK,N_EMBD); s.blocks=nn.Sequential(*[Block() for _ in range(N_LAYER)]); s.ln=nn.LayerNorm(N_EMBD); s.head=nn.Linear(N_EMBD,len(vocab))
    def forward(s,idx):
        x=s.tok(idx)+s.pos(torch.arange(idx.size(1))); return s.head(s.ln(s.blocks(x)))
m=GPT(); m.load_state_dict(ckpt["model"]); m.eval()
prompt=sys.argv[1] if len(sys.argv)>1 else "据记载，月亮"
idx=torch.tensor([[stoi.get(c,0) for c in prompt]])
with torch.no_grad():
    for _ in range(300):
        logits=m(idx[:,-BLOCK:]); probs=F.softmax(logits[0,-1]/1.1,dim=-1)
        idx=torch.cat([idx,torch.multinomial(probs,1).view(1,1)],1)
print(''.join(vocab[int(i)] for i in idx[0]))
