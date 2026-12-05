"""SlingerGPT nano's reply engine (4 Dec; owner: "the reply engine needs to be worked on that is a must").

Plain PyTorch and nothing from the training code, so it runs on any graphics card or on a plain processor (a hosted
demo, the phone app's reference). It reads the 200 MB NVFP4 file (export_nvfp4.py): the 20 middle layers' 4-bit
matrices are turned back into the numbers the model ran, then everything is ordinary 16-bit (card) or 32-bit
(processor) maths, the same steps as training's forward pass (loopslot5 _grow_features, arch.Block, arch.Engram).
One difference: in training the middle layers' inputs were rounded to 4 bits too, on the fly (the 5090's 4-bit
multiply, which no other card or processor has); here they stay 16-bit. `check` measures what that changes.

The cache: every layer keeps the keys and values of the pieces already read, and the Engram its recent outputs, so a
new piece costs one piece's maths instead of re-reading the whole chat. scores(ids) reuses the cache for the start of
ids it has already read (the chat so far) and reads only the rest.

    from nano_engine import Nano;  m = Nano("models/X_NVFP4.pt");  m.scores(ids)  ->  next-piece scores
    python -P research/nano/nano_engine.py check MODEL_NVFP4.pt [--cpu]   (then: check MODEL_NVFP4.pt --ref)"""
import math
from types import SimpleNamespace
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

FORMAT = "SlingerGPT nano NVFP4 v1"
LUT = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
NAMES = ("qkv", "o", "up", "down")


def deq(q, s, g):   # = export_nvfp4.deq: (R, C/2) codes, (R, C/16) e4m3 multipliers, one fp32 -> (R, C) fp32
    v = torch.stack([LUT[(q & 15).long()], LUT[(q >> 4).long()]], -1).flatten(1)
    return v * (s.view(torch.float8_e4m3fn).float() * g.float()).repeat_interleave(16, 1)


def read(path):
    """(cfg, plain weights). The NVFP4 file; or, for checks only, a training checkpoint, whose middle layers then
    run their precise (not 4-bit) weights, as the training code does on a processor."""
    e = torch.load(path, map_location="cpu", weights_only=False)
    if e.get("format") != FORMAT:
        return e["cfg"], e["model"]
    sd = {k: v.float() if v.is_floating_point() else v for k, v in e["tensors"].items()}
    sd.update({f"loop_d.{k}": deq(f["q"], f["s"], f["g"]) for k, f in e["nvfp4"].items()})
    if e["tied"]:
        sd["out.weight"] = sd["tokens.weight"]
    return e["cfg"], sd


class Nano:
    def __init__(self, path, device=None, chats=1, maths8=False):   # chats: how many people's caches to keep (_switch);
        # maths8 (processor): the 80 4-bit middle matrices through ONNX Runtime's 8-bit kernel (eight), about 2.7x faster
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.gpu = self.dev.type == "cuda"
        self.dt = torch.bfloat16 if self.gpu else torch.float32
        self.chunk = 2048 if self.gpu else 256   # a long text is read this many pieces at a time (run)
        cfg, sd = read(path)
        a = cfg.get("args", {})
        self.width, self.heads, self.ctx = cfg["width"], cfg["heads"], cfg.get("context", 2048)
        self.hd = self.width // self.heads
        mat = lambda t: t.to(self.dev, self.dt)          # matrices: in the maths' own precision
        vec = lambda t: t.to(self.dev, torch.float32)    # norms, sinks: 32-bit, as in training
        slot = {1 + p * a["stored"] + g: (g, p) for p in range(a["passes"]) for g in range(a["stored"])}   # layer -> (group, loop)
        glob, win = set(cfg.get("global_layers") or ()), cfg.get("local_window") or 0
        stored = torch.load(path, map_location="cpu", weights_only=False)["nvfp4"] if maths8 else None
        self.layers = []
        for i in range(cfg["layers"]):
            b = f"blocks.{i}."
            if i in slot:   # a 4-bit middle layer: its group's weights for its loop (loop_m is all zeros)
                g, p = slot[i]
                w = {n: sd.get(f"loop_m.{g}_{n}", 0) + sd[f"loop_d.{g}_{n}_{p}"] for n in NAMES}
            else:
                w = {n: sd[f"{b}{n}.weight"] for n in NAMES}
            self.layers.append(dict(
                {n: mat(v) for n, v in w.items()}, **{n + "_b": mat(sd[f"{b}{n}.bias"]) for n in NAMES},
                n1=(vec(sd[b + "n1.weight"]), vec(sd[b + "n1.bias"])), n2=(vec(sd[b + "n2.weight"]), vec(sd[b + "n2.bias"])),
                qn=vec(sd[b + "qn.weight"]),
                kn=vec(sd[b + "kn.weight"]), sink=vec(sd[b + "sink"]) if b + "sink" in sd else None,
                window=win if win and i not in glob else 0,
                fade=sd["grow_fade"][slot[i][1]].to(self.dev) if i in slot and slot[i][1] > 0 else None))
            if maths8 and i in slot:
                assert not self.gpu, "8-bit maths is for the processor"
                for n in NAMES:
                    assert not torch.is_tensor(sd.get(f"loop_m.{slot[i][0]}_{n}", 0)), "the 4-bit numbers alone"
                    self.layers[-1][n + "8"] = eight(stored[f"{slot[i][0]}_{n}_{slot[i][1]}"], torch.get_num_threads())
        self.tok, self.norm = mat(sd["tokens.weight"]), (vec(sd["norm.weight"]), vec(sd["norm.bias"]))
        self.out, self.out_b, self.cap = mat(sd["out.weight"]), mat(sd["out.bias"]), a.get("out_cap", 0)
        self.eng_at = cfg["engram"][0] if cfg.get("engram") else None
        if self.eng_at is not None:
            e = f"engram.{self.eng_at}."
            self.e_table, self.e_k, self.e_v = (mat(sd[e + n]) for n in ("table.weight", "k.weight", "v.weight"))
            self.e_qn, self.e_kn, self.e_conv = vec(sd[e + "qn.weight"]), vec(sd[e + "kn.weight"]), mat(sd[e + "conv.weight"])
            self.mult, self.slots, self.hashes = sd[e + "mult"].to(self.dev), cfg["engram_slots"], cfg["engram_hashes"]
            self.base = torch.arange(2 * self.hashes, device=self.dev) * self.slots
        freq = 1.0 / cfg.get("rope_base", 10000.0) ** (torch.arange(0, self.hd, 2, dtype=torch.float64) / self.hd)
        ang = torch.outer(torch.arange(self.ctx, dtype=torch.float64), freq)
        self.cos, self.sin = ang.cos().float().to(self.dev), ang.sin().float().to(self.dev)
        self.kept, self.cur, self.used, self.clock = [None] * chats, 0, [0] * chats, 0   # the other chats' caches
        self._fresh()

    STATE = ("keys", "values", "memory", "hist", "seen", "graph", "g_tok", "g_pos", "g_out")   # one chat's cache

    def _fresh(self):   # an empty cache: 277 MB (32-bit keys and values of 22 layers x 2,048 positions)
        n, z = len(self.layers), torch.float32
        self.keys = torch.zeros(n, 1, self.heads, self.ctx, self.hd, dtype=z, device=self.dev)
        self.values = torch.zeros_like(self.keys)
        self.memory = torch.zeros(1, self.ctx + 3, self.width, dtype=z, device=self.dev)   # rows 0-2: the conv's left padding
        self.hist = torch.zeros(self.ctx + 2, dtype=torch.long, device=self.dev)            # 2 pad pieces (0), then the pieces
        self.seen, self.graph = [], None

    def _switch(self, ids, avoid=()):
        """(chats > 1) Several people chatting in turn: continue the cache that already holds the longest start of
        ids; if none holds 28 pieces of it (a new chat: every chat starts with the same 23, the System line and
        "User:"; a first turn of "hi" is 28), take an unused one, else the one used longest ago. A wrong guess only
        costs a re-read, never a different reply. Without this, each change of person re-read their whole chat.
        avoid: caches already taken by other chats of the same step (scores_many)."""
        def common(seen):
            n = 0
            for a, b in zip(seen, ids):
                if a != b:
                    break
                n += 1
            return n
        have = [-2 if i in avoid else common(self.seen) if i == self.cur else common(c.seen) if c else -1
                for i, c in enumerate(self.kept)]
        best = max(range(len(have)), key=have.__getitem__)
        if have[best] < 28:
            best = min((i for i in range(len(have)) if i not in avoid),
                       key=lambda i: (i == self.cur or self.kept[i] is not None, self.used[i]))
        if best != self.cur:
            self.kept[self.cur] = SimpleNamespace(**{n: getattr(self, n, None) for n in self.STATE})
            if self.kept[best] is None:
                self._fresh()
            else:
                for n, v in vars(self.kept[best]).items():
                    setattr(self, n, v)
            self.kept[best], self.cur = None, best
        self.clock += 1
        self.used[best] = self.clock

    def _engram(self, x, pos, c=None):   # arch.Engram.forward for the pieces at `pos`, the earlier ones from cache c
        c = c or self
        g = torch.stack((c.hist[pos], c.hist[pos + 1], c.hist[pos + 2]), -1)[None]   # (1, t, 3): the triple ending here
        h = self.hashes
        tri = (g.unsqueeze(2) * self.mult[h:]).sum(-1)
        bi = (g[..., 1:].unsqueeze(2) * self.mult[:h, 1:]).sum(-1)
        rows = self.e_table[(torch.cat((bi, tri), 2) % 2147483647) % self.slots + self.base].flatten(2)
        k, v = F.linear(rows, self.e_k), F.linear(rows, self.e_v)
        gate = torch.sigmoid((F.rms_norm(x, (self.width,), self.e_qn) * F.rms_norm(k, (self.width,), self.e_kn))
                             .sum(-1, keepdim=True) / math.sqrt(self.width))
        out = gate * v
        c.memory.index_copy_(1, pos + 3, out.float())
        near = c.memory.index_select(1, pos[0] + torch.arange(len(pos) + 3, device=x.device))   # these + the 3 before
        return x + (out + F.conv1d(near.to(out.dtype).transpose(1, 2), self.e_conv, groups=self.width).transpose(1, 2))

    def _attend(self, c, i, L, q, k, v, pos, lo, end, see):   # layer i's attention over cache c's positions lo to end
        c.keys[i].index_copy_(2, pos, k.float())
        c.values[i].index_copy_(2, pos, v.float())
        with torch.autocast("cuda", enabled=False):   # the attention itself in 32-bit, as the fused kernels sum
            s = q.float() @ c.keys[i][:, :, lo:end].transpose(-1, -2) / math.sqrt(self.hd)
            if see is not None:
                s.masked_fill_(~see, -math.inf)
            top = s.amax(-1, keepdim=True)   # = softmax, with its sum kept for the sink: one exp over the scores
            e = s.sub_(top).exp_()
            total = e.sum(-1, keepdim=True)
            att = (e @ c.values[i][:, :, lo:end]) / total
            if L["sink"] is not None:   # arch.attend: the "look at nothing" score, as a factor sigmoid(lse - sink)
                att = att * torch.sigmoid(top + total.log() - L["sink"].view(1, -1, 1, 1))
        return att

    def _block(self, i, L, x, pos, end, span, cs, rows=None):   # arch.Block.forward (loopslot.run_block) with the
        b, t, w = x.shape            # cache's positions lo to end; span[window] = (lo, which of them each piece may
        q, k, v = lin(L, "qkv", ln(x, L["n1"])).view(b, t, 3, -1, self.hd).transpose(1, 3).unbind(2)   # read, or None:
        cos, sin = (c.to(x.dtype) for c in cs)   # all); cs: rope's cos, sin at pos (nothing to do on a processor)
        q, k = (rope(F.rms_norm(y, (self.hd,), L[n]), cos, sin) for y, n in ((q, "qn"), (k, "kn")))
        if rows is None:
            att = self._attend(self, i, L, q, k, v, pos, span[L["window"]][0], end, span[L["window"]][1])
        else:   # (_step_many) row r: chat r's one new piece at position p, reading only its own cache c
            wd = L["window"]
            att = torch.cat([self._attend(c, i, L, q[r:r + 1], k[r:r + 1], v[r:r + 1], pos[r:r + 1],
                                          max(0, p - wd + 1) if wd else 0, p + 1, None) for r, (c, p) in enumerate(rows)])
        x = x + lin(L, "o", att.to(q.dtype).transpose(1, 2).reshape(b, t, w))
        h = lin(L, "up", ln(x, L["n2"]))
        return x + lin(L, "down", F.silu(h[..., : h.shape[-1] // 2]) * h[..., h.shape[-1] // 2:])

    def _forward(self, idx, pos, end, every=False, first=None):
        """Pieces idx (1, t) at positions pos (on the card): scores (32-bit) for the last piece, or (every) for each.
        first = pos[0] as a number: each layer reads only the cache positions its pieces can see (a 512-window layer
        the last 512), and one new piece needs no mask. first None (the recording, _record): every layer reads the
        cache's first `end` positions and masks hide the rest; nothing here waits for the card then."""
        self.hist.index_copy_(0, pos + 2, idx[0])
        span = {}
        for w in {L["window"] for L in self.layers}:
            lo = max(0, first - w + 1) if w and first is not None else 0
            if first is not None and len(pos) == 1:
                span[w] = (lo, None)
                continue
            j = torch.arange(lo, end, device=self.dev)
            see = j <= pos[:, None]
            span[w] = (lo, see & (pos[:, None] - j < w) if w else see)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.gpu):
            x = self.tok[idx].to(self.dt)
            cs = (self.cos[pos], self.sin[pos])
            for i, L in enumerate(self.layers):
                if i == self.eng_at:
                    x = self._engram(x, pos)
                y = self._block(i, L, x, pos, end, span, cs)
                x = y if L["fade"] is None else x + L["fade"].to(x.dtype) * (y - x)
                x = x.to(self.dt)
            h = ln(x if every else x[:, -1:], self.norm).to(torch.bfloat16)
            s = F.linear(h if self.gpu else h.float(), self.out, self.out_b).float()
        s = self.cap * torch.tanh(s / self.cap) if self.cap else s
        return s[0] if every else s[0, -1]

    @torch.no_grad()
    def _step_many(self, caches, toks, poss):
        """One new piece for each of several chats (scores_many): toks[r] at position poss[r] of cache caches[r]. The
        matrices take all of them together (their weights are read once); each piece's lookup memory and attention
        read only its own chat's cache."""
        pos = torch.tensor(poss, device=self.dev)
        for c, tk, p in zip(caches, toks, poss):
            c.hist[p + 2] = tk
        rows = list(zip(caches, poss))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.gpu):
            x = self.tok[torch.tensor(toks, device=self.dev)][:, None].to(self.dt)                 # (B, 1, width)
            cs = (self.cos[pos][:, None, None], self.sin[pos][:, None, None])
            for i, L in enumerate(self.layers):
                if i == self.eng_at:
                    x = torch.cat([self._engram(x[r:r + 1], pos[r:r + 1], c) for r, c in enumerate(caches)])
                y = self._block(i, L, x, pos, None, None, cs, rows)
                x = y if L["fade"] is None else x + L["fade"].to(x.dtype) * (y - x)
                x = x.to(self.dt)
            h = ln(x, self.norm).to(torch.bfloat16)
            s = F.linear(h if self.gpu else h.float(), self.out, self.out_b).float()
        s = self.cap * torch.tanh(s / self.cap) if self.cap else s
        return s[:, -1]

    def scores_many(self, chats):
        """Next-piece scores for several people's chats at once: [ids, ...] -> (len(chats), vocab). Each chat gets its
        own cache (_switch; at most `chats` of them); what its cache has not read yet except the last piece is read
        first, alone; then the last pieces of all of them go through the model together (_step_many)."""
        assert len(chats) <= len(self.kept), "more chats at once than caches"
        taken = []
        for ids in chats:
            ids = list(ids)
            self._switch(ids, taken)
            n = 0
            while n < min(len(self.seen), len(ids)) and self.seen[n] == ids[n]:
                n += 1
            if n < len(ids) - 1:
                self.run(ids[n:-1], n)
            self.seen = ids   # (once the step below has read its last piece)
            taken.append(self.cur)
        caches = [self if j == self.cur else self.kept[j] for j in taken]
        return self._step_many(caches, [ids[-1] for ids in chats], [len(ids) - 1 for ids in chats])

    @torch.no_grad()
    def run(self, new, start, every=False):
        """Scores after reading pieces `new` at positions start, start + 1, ... (the cache holds the ones before)."""
        assert start + len(new) <= self.ctx, "longer than the model's window: keep the last 2,048 pieces"
        self.seen = []   # the cache now holds what this call read: scores() reads from the start next (it re-sets seen)
        out = []
        for a in range(start, start + len(new), self.chunk):   # (processor) 256 at a time: each layer's scores stay
            part = new[a - start:a - start + self.chunk]        # small, and a 512-window layer skips the older keys
            pos = torch.arange(a, a + len(part), device=self.dev)
            out.append(self._forward(torch.tensor([part], device=self.dev), pos, a + len(part), every, first=a))
        return torch.cat(out) if every else out[-1]

    @torch.no_grad()
    def _record(self):
        """One new piece's maths recorded once (a CUDA graph) and replayed for every new piece: Python hands the card
        one job instead of hundreds of small ones (as the 97M's chat page, chat_server.Slinger). It reads the whole
        cache; the mask hides the positions not written yet."""
        self.g_tok = torch.zeros(1, 1, dtype=torch.long, device=self.dev)
        self.g_pos = torch.zeros(1, dtype=torch.long, device=self.dev)
        step = lambda: self._forward(self.g_tok, self.g_pos, self.ctx)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):   # practice runs first, as CUDA graphs need
            for _ in range(3):
                step()
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.g_out = step()
        self.seen = []   # the practice runs wrote position 0: read everything again

    graph = None

    def scores(self, ids):
        """Next-piece scores after ids (a list of up to 2,048 pieces), reading only what the cache has not seen."""
        ids = list(ids)
        if len(self.kept) > 1:
            self._switch(ids)
        return self._scores(ids)

    def _scores(self, ids):
        n = len(self.seen) if self.seen == ids[:len(self.seen)] else 0
        if not n:
            while n < min(len(self.seen), len(ids)) and self.seen[n] == ids[n]:
                n += 1
        n = min(n, len(ids) - 1)   # at least one piece is read: its scores are the answer
        if self.gpu and 0 < n == len(ids) - 1:   # one new piece: the recording
            if self.graph is None:
                self._record()
                return self._scores(ids)
            self.g_tok.fill_(ids[-1])
            self.g_pos.fill_(n)
            self.graph.replay()
            s = self.g_out.clone()
        else:
            s = self.run(ids[n:], n)
        self.seen = ids
        return s

    def reply(self, ids, pieces, stop=None):
        """The likeliest piece each time, until piece 0 (the end of a reply), `pieces` pieces, or stop(out) is true."""
        out = []
        for _ in range(pieces):
            p = int(self.scores(ids + out).argmax())
            if p == 0:
                break
            out.append(p)
            if stop and stop(out):
                break
        return out


def lin(L, n, x):   # layer L's matrix n: 32-bit (or the card's 16-bit) in PyTorch, or (maths8, one new piece: reading
    if n + "8" not in L or x.shape[-2] > 1:   # a chat stays 32-bit, which is faster there) ONNX Runtime's 8-bit
        return F.linear(x, L[n], L[n + "_b"])
    y = L[n + "8"].run(None, {"x": x.reshape(-1, x.shape[-1]).contiguous().numpy()})[0]
    return torch.from_numpy(y).view(*x.shape[:-1], -1) + L[n + "_b"]


POOL = None   # (maths8) the shared ONNX Runtime thread pool's size, once made


def eight(f, threads):
    """(maths8) One stored 4-bit matrix as ONNX Runtime's MatMulNBits: 8-bit weights, one scale per 16, which hold the
    4-bit numbers exactly (E2M1 x 2 is a whole number, -12 to 12, and the scale halves); the kernel rounds each piece's
    inputs to 8 bits in blocks of 16 (about 0.5% error per matrix) and multiplies in whole numbers (VNNI)."""
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper
    two = (LUT * 2).to(torch.int16)
    m = torch.stack([two[(f["q"] & 15).long()], two[(f["q"] >> 4).long()]], -1).flatten(1)
    n, k = m.shape
    scale = (f["s"].view(torch.float8_e4m3fn).float() * f["g"].float()) / 2   # = deq's scale, halved: the same weights
    node = helper.make_node("MatMulNBits", ["x", "q", "s"], ["y"], domain="com.microsoft", K=k, N=n, bits=8, block_size=16,
                            accuracy_level=4)
    g = helper.make_graph([node], "m", [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["t", k])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["t", n])],
                          [numpy_helper.from_array((m + 128).to(torch.uint8).view(n, k // 16, 16).numpy(), "q"),
                           numpy_helper.from_array(scale.reshape(-1).numpy(), "s")])
    global POOL
    if POOL is None:   # one thread pool for all 80 matrices, its threads asleep between calls (5 Dec: a pool of 24
        POOL = threads   # spinning threads per matrix made 1,888 threads that kept every core busy)
        ort.set_global_thread_pool_sizes(threads, 1)
    so = ort.SessionOptions()
    so.use_per_session_threads = False
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)])
    return ort.InferenceSession(model.SerializeToString(), so, providers=["CPUExecutionProvider"])


def ln(x, wb):   # the layers' own normalisation: nano is built with LayerNorm (weight and offset), as arch with rms off
    return F.layer_norm(x, (x.shape[-1],), *wb, 1e-5)


def rope(x, cos, sin):   # = arch.rope
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


def check(path, cpu=False, ref=False):
    """Two runs, one model on the card in each (two in one process ran out of card memory on 4 Dec).
    check FILE:        this engine. 1) The cache: a chat read piece by piece gives the same scores as read in one go.
                       2) Speed after a short and a long chat. 3) (card) The held-out error per letter on
                       export_nvfp4.score's windows and sources, and the 34 questions' greedy replies, saved to
                       FILE.engine.json.
    check FILE --ref:  the same two with the training code (eval_nano: the middle layers' inputs rounded to 4 bits
                       too), compared with the saved ones."""
    import json
    here = Path(__file__).resolve().parent
    sys.path[:0] = [str(here)]
    from tokenizers import Tokenizer
    import eval_nano as ev
    root = here.parents[1]
    tok = Tokenizer.from_file(str(root / "data" / "nano" / "tokenizer.json"))
    saved = Path(str(path) + ".engine.json")
    prompt = lambda q: [0] + tok.encode(f"System: {ev.SYSTEM_LINE}\nUser: {q}\nAssistant:").ids   # = eval_nano.Runner.prompt
    if ref:
        import export_nvfp4 as ex
        mine = json.loads(saved.read_text(encoding="utf-8"))
        theirs, _, _ = ex.score(ev.read(path))
        print(f"held-out error per letter: this engine {mine['held']:.5f}, the training code {theirs:.5f} "
              f"(difference {mine['held'] - theirs:+.5f})", flush=True)
        r = ev.Runner(path)
        assert r.prompt("Hi") == prompt("Hi")
        diffs = []
        for _, q in ev.QUESTIONS:
            a = r.reply(q, 120)
            if a != mine["replies"][q]:
                diffs.append((q, a, mine["replies"][q]))
        print(f"34 questions, greedy replies: {len(ev.QUESTIONS) - len(diffs)} of {len(ev.QUESTIONS)} word for word "
              f"the same", flush=True)
        for q, a, b in diffs:
            print(f"  {q}\n    training code: {a[:200]!r}\n    this engine:   {b[:200]!r}", flush=True)
        return
    m = Nano(path, "cpu" if cpu else None)
    chat = prompt("What is the capital of France?") + tok.encode(" The capital of France is Paris.\nUser: Tell me "
                                                                 "about the Moon.\nAssistant: The Moon is").ids
    one = torch.log_softmax(m.run(chat, 0, every=True), -1)
    m.seen = []
    m.scores(chat[:5])
    step = torch.stack([torch.log_softmax(m.scores(chat[:n]), -1) for n in range(6, len(chat) + 1)])
    diff = (one[5:] - step).abs().max().item()
    agree = (one[5:].argmax(-1) == step.argmax(-1)).float().mean().item()
    print(f"cache: {len(chat) - 5} pieces read one by one vs in one go: largest log-chance difference {diff:.4f}, "
          f"top choice the same {100 * agree:.0f}%", flush=True)
    text = tok.encode((here / "PLAN.md").read_text(encoding="utf-8")).ids[:1400]
    long = prompt("Summarise this:\n" + tok.decode(text))[:1450] + tok.encode("\nAssistant:").ids
    for name, ids in (("short chat", chat), (f"{len(long):,}-piece chat", long)):
        m.seen = []
        t0 = time.time()
        m.scores(ids)
        t1 = time.time()
        out = m.reply(ids, 200)
        t2 = time.time()
        print(f"speed ({m.dev.type}, {name}): read in {t1 - t0:.2f} s, then {len(out)} pieces in {t2 - t1:.1f} s = "
              f"{len(out) / (t2 - t1):.0f} pieces a second; reply: {tok.decode(out)[:120]!r}", flush=True)
    if cpu or not m.gpu:
        return
    import numpy as np
    import export_nvfp4 as ex
    import train_nano as tn
    data = root / "data" / "nano"
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    main, anneal = manifest["main"], manifest["anneal"]
    share = manifest.get("anneal share", 0.1)
    per = {k: manifest["sources"][k]["val"]["letters per piece"] for k in sorted(set(main) | set(anneal))
           if main.get(k, 0) > 0 or anneal.get(k, 0) > 0}
    weight = {k: (1 - share) * main.get(k, 0) / sum(main.values()) + share * anneal.get(k, 0) / sum(anneal.values())
              for k in per}
    held = tn.Mix(data, "val", list(per), m.ctx, seed=7)
    loss = {}
    for k in per:   # export_nvfp4.score's windows: 8 per source, the same seed
        rows = np.stack([held.window(k) for _ in range(8)]).astype(np.int64)
        tot = 0.0
        for r in rows:
            s = m.run(r[:-1].tolist(), 0, every=True)
            tot += F.cross_entropy(s, torch.from_numpy(r[1:]).to(m.dev)).item()
        loss[k] = tot / len(rows)
    mine = sum(weight[k] * loss[k] for k in per) / sum(weight[k] * per[k] for k in per)
    replies = {}
    for _, q in ev.QUESTIONS:   # as eval_nano.Runner.reply: greedy, up to 120 pieces, stop at piece 0 or a "User:" line
        m.seen = []
        out = m.reply(prompt(q), 120, stop=lambda o: "\nUser:" in tok.decode(o[-8:]))
        replies[q] = tok.decode(out).split("\nUser:")[0].strip()
    saved.write_text(json.dumps({"held": mine, "replies": replies}, indent=1), encoding="utf-8")
    print(f"held-out error per letter (this engine): {mine:.5f}; the 34 replies saved to {saved}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "check":
        check(sys.argv[2], cpu="--cpu" in sys.argv, ref="--ref" in sys.argv)
    else:
        print(__doc__)
