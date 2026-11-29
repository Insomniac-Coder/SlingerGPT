"""Before the loop-matched Engram run (owner, 27 Nov): Engram 9.8%, every loop reads the shared table through its own
reader, and the whole Engram learns like the loops (rate 0.022 = 2 x 0.011, decay 0.075 = d_wd; loops 2-4 on their
own schedules). Built on the CPU as training builds it. Checks:
 1. the plan differs from Engram 9.8%, rate 0.11 only in engram_readers, engram_lr (10 -> 2), engram_decay, save;
 2. the size count goes up by exactly 3 readers (3 x (2 x 512 x 384 + 2 x 384) = 1,181,952) and nothing else changes;
 3. optimiser groups: the table at 0.022 with decay 0.075 (fixed); every loop's reader k, v in that loop's Muon group
    (0.022, decay 0.075, loops 2-4 with their switch-on share), its gate scales in an AdamW group (0.022, no decay);
 4. a reader only learns when its loop is on, and a loop not on yet holds a copy of the loop before it;
 5. the forward pass gives the same output as before the change when the readers equal the shared one."""
import sys
sys.path.insert(0, r"D:\Code_secondary\llm-demo\work\scratch\tools")
import harness_build as hb  # noqa: E402
import torch  # noqa: E402
common = hb.common
ok = True


def say(good, text):
    global ok
    ok &= bool(good)
    print(f"{'OK   ' if good else 'WRONG'} {text}", flush=True)


a, b = common.plan("sink512_engram_share98_lr10"), common.plan("sink512_engram_share98_loopmatched")
diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
adiff = sorted(k for k in set(a["args"]) | set(b["args"]) if a["args"].get(k) != b["args"].get(k))
say(diff == ["args", "engram_decay", "engram_lr", "save"] and adiff == ["engram_readers"] and b["engram_lr"] == 2.0,
    f"plan differs only in {diff}, args {adiff}; engram_lr {b['engram_lr']}")

ma = hb.build(a, device="cpu", seed=1)
m = hb.build(b, device="cpu", seed=1)
count = lambda x: sum(p.numel() for p in x.parameters()) - sum(p.numel() for p in x.loop_m.values())
sa, sb = count(ma), count(m)
say(sb - sa == 3 * (2 * 512 * 384 + 2 * 384) and sa == 48_904_604, f"size count {sa:,} -> {sb:,} (+{sb - sa:,})")
# the same starting weights everywhere else (the readers are copies, made without drawing random numbers)
same = all(torch.equal(pa, dict(m.named_parameters())[n]) for n, pa in ma.named_parameters())
say(same, "every other weight starts identical to the Engram 9.8%, rate 0.11 model")
say(all(torch.equal(m._reader(p).k.weight, m._reader(0).k.weight) for p in range(1, 4)), "loops 2-4 readers start as copies of loop 1's")

opts = m.make_optimizers("muon", b["lr"])
for o in opts:   # the harness's rule (nls_lab.py): groups with decay > 0 and no fixed decay of their own get cfg["wd"]
    for g in o.param_groups:
        if g.get("weight_decay", 0) > 0 and not g.get("fixed_wd"):
            g["weight_decay"] = b["wd"]
gid = lambda q: [(round(g["lr"], 6), g["weight_decay"], g.get("loop_start")) for o in opts for g in o.param_groups if any(x is q for x in g["params"])]
table = [p for n, p in m.named_parameters() if n in m.table_params()]
say(gid(table[0]) == [(0.022, 0.075, None)], f"table: (rate, decay, start) {gid(table[0])}")
starts = [None, 0.25, 0.5, 0.75]
for p in range(4):
    r = m._reader(p)
    want = [(0.022, 0.075, starts[p])]
    say(gid(r.k.weight) == want and gid(r.v.weight) == want, f"loop {p + 1} reader k, v: {gid(r.k.weight)}")
    say(gid(r.qn.weight) == [(0.022, 0.0, starts[p])] and gid(r.kn.weight) == [(0.022, 0.0, starts[p])], f"loop {p + 1} gate scales: {gid(r.qn.weight)}")
say(sum(len(g["params"]) for o in opts for g in o.param_groups) == len(list(m.parameters())), "every weight in exactly one group")
say(gid(dict(m.named_parameters())["tokens.weight"]) == [(0.011, 0.15, None)], "the rest of the model unchanged (word-piece table 0.011, 0.15)")

# 4. gradients by loop, and copies of loops not on yet
x = torch.randint(0, 4096, (2, 64))
y = torch.randint(0, 4096, (2, 64))
def grads_at(share):
    m.zero_grad(set_to_none=True)
    m._grow_to(share, copy=True)
    loss = m.loss(x, y)[0]
    loss.backward()
    return [any(q.grad is not None and q.grad.abs().sum() > 0 for q in m._reader(p).parameters()) for p in range(4)]
m.train()
g1 = grads_at(0.0)
say(g1 == [True, False, False, False], f"only loop 1 on: readers that learn {g1}")
with torch.no_grad():
    m._reader(0).k.weight.add_(0.01)
m._grow_to(0.0, copy=True)
say(torch.equal(m._reader(1).k.weight, m._reader(0).k.weight) and torch.equal(m._reader(3).k.weight, m._reader(0).k.weight),
    "loops not on yet are refreshed to loop 1's reader")
g3 = grads_at(0.6)
say(g3 == [True, True, True, False], f"loops 1-3 on: readers that learn {g3}")

# 5. with every reader equal to the shared one, outputs match the model without readers
mb = hb.build(b, device="cpu", seed=1)
mb.eval(); ma.eval()
for mm in (ma, mb):
    mm._grow_to(1.0, copy=True)
with torch.no_grad():
    d = (ma.features(x).float() - mb.features(x).float()).abs().max().item()
say(d < 1e-4, f"same output as Engram 9.8%, rate 0.11 when the readers are equal (largest difference {d:.2e})")
print("ALL OK" if ok else "SOMETHING WRONG")
sys.exit(0 if ok else 1)
