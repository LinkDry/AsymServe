"""WiFo temporal serving path. See reports/01 for measurement boundaries."""
import os
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
import torch.nn.functional as F
import hdf5storage
import numpy as np

sys.path.insert(0, os.getenv("WIFO_SRC", ".local/WiFo/src"))
from model import WiFo, WiFo_model
_root = Path(os.getenv("SOM_ROOT","E:/Projects/SoM"))
_shared = Path(__file__).resolve().parents[2] / "数据资产"
_models, _data = (_root, _root/"dataset") if _root.exists() or "SOM_ROOT" in os.environ else (_shared/"模型", _shared)
WEIGHTS = Path(os.getenv("WIFO_WEIGHTS", _models/"WiFo/WiFo"))
DATA = Path(os.getenv("WIFO_DATA", _data/"RF-only_channel_dataset_for_WiFo/dataset"))
OUT = Path("reports/01")
DT = {"D17": .5, "D18": 1.}
BATCHES = (1, 2, 4, 8, 16, 32)
TYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}
MODES = ["full", "heads", "ffn", "both", "E5", "E4", "E3", "D3", "D2", "D1", "E3D1"]

def samples(dataset):
    a = hdf5storage.loadmat(str(DATA / dataset / "X_test.mat"))["X_val"]
    return torch.from_numpy(np.stack([a.real, a.imag], 1).astype("float32")).contiguous()

def load(size):
    a = SimpleNamespace(size=size, patch_size=4, t_patch_size=4, pos_emb="SinCos_3D", no_qkv_bias=0)
    if size == "large":  # upstream factory omits this branch
        m = WiFo(patch_size=4, t_patch_size=4, embed_dim=768, depth=8, num_heads=12,
                 decoder_embed_dim=768, decoder_depth=4, decoder_num_heads=12,
                 mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), pos_emb=a.pos_emb, args=a)
    else:
        m = WiFo_model(a)
    state = torch.load(WEIGHTS / f"wifo_{size}.pkl", map_location="cpu", weights_only=True)
    m.load_state_dict({k:v for k,v in state.items() if not k.startswith("decoder_pred_dual.")},
                      strict=True)
    return m.eval().cuda()

def unpack(p, h, w):
    # Invert upstream patchify *before* interpreting any complex components.
    return (p.reshape(len(p), -1, h//4, w//4, 4, 4, 4, 2)
            .permute(0,7,1,4,2,5,3,6).reshape(len(p), 2, -1, h, w))

class Attention(nn.Module):
    def __init__(self, a, half, sdpa):
        super().__init__()
        self.heads = a.num_heads // (2 if half else 1)
        self.d = a.q.in_features // a.num_heads
        self.sdpa = sdpa
        self.scale = a.scale
        width = self.heads * self.d
        for key in ("q", "k", "v", "proj"):
            layer = getattr(a, key)
            if half:
                shrink(layer, width, key != "proj")
            setattr(self, key, layer)

    def forward(self, x):
        b, n, _ = x.shape
        q,k,v = (f(x).view(b,n,self.heads,self.d).transpose(1,2) for f in (self.q,self.k,self.v))
        if self.sdpa:
            y = F.scaled_dot_product_attention(q,k,v)
        else:
            y = ((q @ k.transpose(-2,-1))*self.scale).softmax(-1) @ v
        return self.proj(y.transpose(1,2).reshape(b,n,-1))

def shrink(layer, width, output):
    w = layer.weight
    layer.weight = nn.Parameter((w[:width] if output else w[:,:width]).contiguous().clone())
    if output and layer.bias is not None:
        layer.bias = nn.Parameter(layer.bias[:width].clone())
    layer.out_features, layer.in_features = layer.weight.shape

def prepare(m, mode, sdpa):
    if mode.startswith("E"):
        m.blocks = m.blocks[:int(mode[1])]
    if "D" in mode:
        m.decoder_blocks = m.decoder_blocks[:int(mode[-1])]
    for blk in [*m.blocks, *m.decoder_blocks]:
        eligible = blk is not m.decoder_blocks[0]
        half = eligible and mode in ("heads", "both")
        if half or sdpa:
            blk.attn = Attention(blk.attn, half, sdpa)
        if eligible and mode in ("ffn", "both"):
            mid = blk.mlp.fc1.out_features // 2
            shrink(blk.mlp.fc1, mid, True)
            shrink(blk.mlp.fc2, mid, False)
    return m.eval()

class Pathway:
    def __init__(self, m, shape):
        self.m = m
        _,_,t,h,w = shape
        self.grid = t//4,h//4,w//4
        self.n = int(np.prod(self.grid))
        self.h, self.w = h,w
        # Upstream causal_masking repeats *time IDs*, not flat patch indices.
        ids = torch.arange(t//8,device="cuda").repeat_interleave(h*w//16)[None]
        self.enc = m.pos_embed_enc_3d(ids,1,self.grid,[1]*3).to(m.mask_token)
        self.dec = m.pos_embed_dec_3d(ids,1,self.grid,[1]*3).to(m.mask_token)

    def __call__(self, obs, ev=None):
        m = self.m
        it = iter(ev or [])
        def mark():
            if ev:
                next(it).record()
        mark()
        x = m.Embedding(obs) + self.enc
        mark()
        for layer in m.blocks:
            x = layer(x)
            mark()
        x = m.decoder_embed(m.norm(x))
        x = torch.cat((x, m.mask_token.expand(len(x),self.n//2,-1)), 1) + self.dec
        mark()
        for layer in m.decoder_blocks:
            x = layer(x)
            mark()
        out = m.decoder_pred(m.decoder_norm(x)[:,self.n//2:])
        y = unpack(out,self.h,self.w).contiguous()
        mark()
        return y

    def segments(self):
        return (["embed"] + [f"Enc{i+1}" for i in range(len(self.m.blocks))] +
                ["restore"] + [f"Dec{i+1}" for i in range(len(self.m.decoder_blocks))] + ["readout"])

    def gflops(self):
        m, n, d = self.m, self.n, self.m.embed_dim
        mac = n//2 * (128*d + d*d + d*128)
        for layers, l in ((m.blocks,n//2),(m.decoder_blocks,n)):
            for b in layers:
                a = b.attn.q.out_features
                mac += l*(4*d*a + 2*d*b.mlp.fc1.out_features) + 2*l*l*a
        return 2*mac/1e9

def graph(fn):
    g = torch.cuda.CUDAGraph()
    for _ in range(6):
        ref = fn()
    torch.cuda.synchronize()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        y = fn()
    g.replay()
    torch.testing.assert_close(y,ref,rtol=0,atol=0)
    return g,y
