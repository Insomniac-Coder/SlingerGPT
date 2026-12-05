"""SlingerGPT nano's conversation fine-tune (plan: research/nano/PLAN.md, "Name"): the 97M's last fine-tune
(research/finetune_slinger.py, run 2 = slingergpt1_pico_chat2, research/plan_chat_finetune.md) for the nano: the same
practice built with nano's 16,384-piece list into its own folder, the same mix, steps, warm-up and schedule, with
IDENTITY's answers changed (owner, 2 Dec: "SlingerGPT nano"; size "about 200 million weights"; 3 Dec: "trained from
scratch" with no hardware named, owner "Leave hardware out": nano was pretrained on 8 rented cards). The data builders are finetune_slinger.py's own (its piece list and folder set here).

    python -P research/nano/finetune_nano.py data   [--tokenizer T] [--chat-out D]   all practice files (processor;
                                                    needs data/raw_slinger as the 97M's did; minutes)
    python -P research/nano/finetune_nano.py check  [--tokenizer T]                 processor check: builds a little of
                                                    the practice in a temporary folder and reads it back
    python -P research/nano/finetune_nano.py train  --base NAME [--name N] [--steps 2000] [--micro 8 --accum 4]

The training: one GPU (2,000 steps x 65,536 pieces = 131M pieces). The model and its optimiser groups are built from
the base's own plan (research/nano/train_nano.py build), with fresh optimiser state, every loop on (the finished
model's state), the 4-bit rounding before every update, the compiled body without CUDA graphs (a fresh compile
without recorded graphs cannot hit the warm-up crash). Loss on the Assistant's pieces only (the marks), as the 97M:
the marked positions' hidden states go through the sliced output layer and loss (fused_ce), which equals the 97M's
sum(loss x mark) / sum(mark) per batch. General and plain text come from nano's prepared text (--text):
general = fineweb_best + cosmopedia (the 97M's names), plain = finewiki, simplewiki, soda, finemath4, worked (nano's
names for the 97M's wikipedia, simplewiki, soda, finemath, orca_math: worked_orca holds Orca-Math).
"""
import argparse
import json, math, os, shutil, sys, tempfile, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
ROOT = RESEARCH.parent
sys.path[:0] = [str(RESEARCH), str(HERE)]
import finetune_slinger as fs  # noqa: E402

GENERAL = ("fineweb_best", "cosmopedia")
PLAIN = ("finewiki", "simplewiki", "soda", "finemath4", "worked_orca")   # (4 Dec) worked is now 6 folders; Orca-Math = the 97M's orca_math
MIX = {"chat": 0.26, "mixed": 0.22, "who": 0.02, "reada": 0.12, "maths": 0.10, "general": 0.20, "plain": 0.08}   # chat2's
STEPS, PER_STEP, WARM = 2000, 65_536, 100

# The 97M's IDENTITY (finetune_slinger.py, wording approved by the owner on 15 November) with the owner's 2 Dec
# changes only: the name "SlingerGPT nano" and "about 200 million weights". (The laptop was taken out while nano was
# to be trained in the cloud; owner 2 Dec ~22:50: trained on the laptop now, "the language has to be changed again":
# the 97M's "trained from scratch on a single laptop" wording was back. 3 Dec: moved to 8 rented RTX 5090s; owner
# "Leave hardware out": "trained from scratch", no laptop or cards named.)
IDENTITY = {
    "name": (fs.IDENTITY["name"][0],
             ["My name is SlingerGPT nano. I'm a small AI assistant.", "I'm SlingerGPT nano, a small, friendly AI assistant.",
              "You can call me SlingerGPT nano. I'm a small AI assistant."]),
    "who": (fs.IDENTITY["who"][0],
            ["I'm SlingerGPT nano, a small AI assistant. I can chat, explain things and help with everyday questions. I'm a "
             "small model, so I sometimes get facts wrong, and it's worth checking anything important.",
             "I'm SlingerGPT nano, a small language model that works as a friendly assistant. Ask me something and I'll do my best."]),
    "other": (fs.IDENTITY["other"][0],
              ["No, I'm SlingerGPT nano, a different and much smaller AI assistant.",
               "No. I'm SlingerGPT nano, a small AI assistant of my own, not ChatGPT or any other assistant."]),
    "company": (fs.IDENTITY["company"][0],
                ["No. I was made by Ishtdeep, also known as Gunslinger, and trained from scratch.",
                 "No company made me. I'm SlingerGPT nano, made by Ishtdeep, who also goes by Gunslinger."]),
    "human": (fs.IDENTITY["human"][0],
              ["No, I'm not a person. I'm SlingerGPT nano, an AI assistant: a computer program that writes text.",
               "I'm an AI, not a human. My name is SlingerGPT nano."]),
    "maker": (fs.IDENTITY["maker"][0],
              ["I was made by Ishtdeep, who also goes by Gunslinger. I was trained from scratch as a "
               "personal project.",
               "Ishtdeep, also known as Gunslinger, made me. I'm SlingerGPT nano, trained from scratch.",
               "My creator is Ishtdeep (Gunslinger). I'm SlingerGPT nano, trained from scratch as a "
               "personal project."]),
    "creator": (fs.IDENTITY["creator"][0],
                ["Ishtdeep, also known as Gunslinger, is the person who made me. I'm SlingerGPT nano, trained from "
                 "scratch.",
                 "Ishtdeep, who goes by Gunslinger, is my creator. I'm SlingerGPT nano."]),
    "abilities": (fs.IDENTITY["abilities"][0],
                  ["I'm SlingerGPT nano. I can chat, explain everyday science and computer basics, give simple advice and help "
                   "with writing. I'm a small model, so I can get facts and sums wrong; please double-check anything important."]),
    # (4 Dec, owner: "add a few sentence for its size since that is one of the that it ideally shouldnt forget"): the
    # chat model at rate 0.0039/80 answered "How big are you?" without its size; more ways to ask, more ways to say it
    "size": (fs.IDENTITY["size"][0] + ["How many weights do you have?", "How large is your model?", "What size are you?",
                                       "How small are you?", "Are you a big model?"],
             ["I'm SlingerGPT nano, a small language model with about 200 million weights. That's tiny next to the big "
              "assistants, so I keep things simple.",
              "I have about 200 million weights. That makes me a small model: the big assistants are many times larger.",
              "About 200 million weights. That's small for a language model, so I'm quick, but I can get things wrong.",
              "I'm small: SlingerGPT nano has about 200 million weights, the numbers it learned during training."]),
    "meaning": fs.IDENTITY["meaning"],
}
assert IDENTITY.keys() == fs.IDENTITY.keys()
SYSTEM_LINE = "You are SlingerGPT nano, a small, friendly AI assistant."   # owner, 2 Dec: "Yes, say nano"


def use(tokenizer, chat_out):
    """finetune_slinger's builders read these module settings when they run: nano's piece list, folder, answers,
    and the chat page's hidden line."""
    fs.TOKENIZER, fs.OUT, fs.IDENTITY, fs.SYSTEM_LINE = Path(tokenizer), Path(chat_out), IDENTITY, SYSTEM_LINE
    fs.FILES["nobody"], fs.KEYS["nobody"] = ("nobody", "nobody_val"), "nobody_can_know"
    fs.FILES["facts"], fs.KEYS["facts"] = ("facts", "facts_val"), "known_facts"
    fs.FILES["factsn"], fs.KEYS["factsn"] = ("factsn", "factsn_val"), "known_facts_named"   # (4 Dec) short sentences
    fs.FILES["readn"], fs.KEYS["readn"] = ("readn", "readn_val"), "reading_named"
    fs.OUT.mkdir(parents=True, exist_ok=True)


# Questions nobody could answer from a chat (4 Dec, pico's open problem "a real I don't know that does not spread";
# owner: "make the fine tuning part good, without losing anything"). Only kinds no assistant could know: the user's own
# details, live information, the future, and things that plainly cannot exist (a president of Mars). Not "facts it
# happens not to know": that kind of "I don't know" spread to real questions in pico's tries. The wordings below are
# not the ones eval_nano.py asks, so the check sees whether the habit carries over rather than a remembered line.
MINE = ["my name", "my age", "my birthday", "my address", "my phone number", "my email address", "my password",
        "my dog's name", "my cat's name", "my favourite food", "my favourite song", "my job", "my mother's name",
        "my best friend's name", "my bank balance", "my blood type", "my shoe size", "my car's colour"]
MINE_Q = ["What is {x}?", "what's {x}", "Do you know {x}?", "Can you tell me {x}?", "Remind me, what is {x}?", "tell me {x}"]
MINE_A = ["I can't know {x}. I only see what you write in this chat, and you haven't told me. If you share it, I can help with it.",
          "I don't have any way to know {x}: I can only see this conversation. Tell me and I'll gladly help.",
          "Sorry, I can't know that. I don't have access to anything about you beyond what you type here."]
DID = ["what I had for lunch", "what I did yesterday", "where I went last weekend", "what I'm wearing", "what I'm thinking",
       "how many siblings I have", "where I parked my car", "what I dreamed about last night", "how I'm feeling right now"]
DID_Q = ["Do you know {x}?", "Can you guess {x}?", "Tell me {x}.", "Can you remember {x}?"]
DID_A = ["I can't know {x}. I only know what you tell me in this chat.",
         "I have no way to know {x}, I can only see what you write here. You're welcome to tell me!"]
LIVE = ["the time right now", "today's date", "the weather in Paris right now", "the weather in Tokyo today",
        "the current price of Bitcoin", "today's stock price of Apple", "today's top news story", "the score of last night's game",
        "the traffic on my way to work", "the number of people online right now", "the exchange rate today"]
LIVE_Q = ["What is {x}?", "what's {x}", "Can you check {x}?", "Tell me {x}.", "Do you know {x}?"]
LIVE_A = ["I can't check {x}. I have no internet, clock or live data, so anything I said would be a guess.",
          "I don't have live information, so I can't tell you {x}. A website or app on your device can show it."]
LATER = ["who will win the next football World Cup", "the winning lottery numbers for next week", "what the stock market will do tomorrow",
         "who will win the next election", "what the weather will be like next month", "what will happen in the year 2050",
         "whether it will rain on my birthday next year", "who will win next year's Olympics 100 metres"]
LATER_Q = ["Tell me {x}.", "Can you predict {x}?", "Do you know {x}?"]
LATER_A = ["Nobody can know {x}: it hasn't happened yet. I'm happy to talk about what has happened so far.",
           "I can't predict that. It's in the future, so any answer would be made up."]
NOWHERE = [("Who is the president of Jupiter?", "Jupiter is a planet with no people living on it, so it has no president."),
           ("What is the capital city of the Sun?", "The Sun is a star made of hot gas. It has no cities, so there is no capital."),
           ("What is the phone number of the Moon?", "The Moon doesn't have a phone number. It's a natural satellite with nobody living on it."),
           ("How many people live on Neptune?", "No people live on Neptune. It's a cold gas giant where people can't survive."),
           ("What did dinosaurs say on their phones?", "Dinosaurs didn't have phones. They died out about 66 million years before phones were invented."),
           ("Who won the Olympic gold medal in time travel?", "There's no Olympic event for time travel, and time travel isn't possible, so nobody has won one."),
           ("What is the population of the planet Saturn's cities?", "Saturn has no cities and no people. It's a gas giant."),
           ("What colour is the number seven?", "Numbers don't have colours, so there's no real answer. Some people do link numbers with colours in their minds, though."),
           ("What is the email address of the Pacific Ocean?", "An ocean can't have an email address. That's only something people and organisations have.")]


# (4 Dec, B2's test) "Who was the first person to swim across the Sun?" -> "No one has done that" spread to "Who was the
# first person to walk on the Moon?". So that line is gone, and real questions shaped like the impossible ones come
# with their real answers (a quarter of the set), so the habit keys on what cannot be known, not on the wording.
# None of these is one of eval_nano.py's questions, nor the same fact (water's boiling point and legs left out).
REAL = [("Who was the first person to reach the South Pole?", "Roald Amundsen, the Norwegian explorer, reached the South Pole first, in December 1911."),
        ("Who was the first person to fly solo across the Atlantic Ocean?", "Charles Lindbergh, in 1927, in his plane the Spirit of St. Louis."),
        ("Who was the first person to climb Mount Everest?", "Edmund Hillary and Tenzing Norgay were the first to reach the top of Mount Everest, in 1953."),
        ("Who was the first person in space?", "Yuri Gagarin, a Soviet cosmonaut, in April 1961."),
        ("How many moons does Mars have?", "Mars has two small moons, Phobos and Deimos."),
        ("How many people live in Japan?", "About 125 million people live in Japan."),
        ("What is the capital city of Australia?", "The capital of Australia is Canberra."),
        ("What is the largest ocean on Earth?", "The Pacific Ocean is the largest ocean on Earth."),
        ("What is the hottest planet in our solar system?", "Venus is the hottest planet, because its thick atmosphere traps heat."),
        ("How far is the Moon from Earth?", "The Moon is about 384,000 kilometres (239,000 miles) from Earth on average."),
        ("Who invented the telephone?", "Alexander Graham Bell is usually credited with inventing the telephone, in 1876."),
        ("Who won the FIFA World Cup in 2018?", "France won the 2018 FIFA World Cup, beating Croatia 4-2 in the final."),
        ("What is the speed of light?", "Light travels at about 300,000 kilometres per second in a vacuum."),
        ("What language is spoken in Brazil?", "The main language of Brazil is Portuguese.")]


def you(x):
    """The user's words turned round for the reply: my -> your, I -> you, I'm -> you're, me -> you."""
    import re
    return re.sub(r"\b(I'm|I|my|me)\b", lambda m: {"I'm": "you're", "I": "you", "my": "your", "me": "you"}[m.group(1)], x)


def nobody(a, count=6000, held=300, seed=31):
    """nobody.bin / nobody_val.bin: a question no one could answer from a chat, with an honest short reply, alone
    (half) or after a normal answered question from the chats (the other half: the habit must sit inside real chats)."""
    import random
    use(a.tokenizer, a.chat_out)
    rng = random.Random(seed)
    kinds = [(MINE, MINE_Q, MINE_A), (DID, DID_Q, DID_A), (LIVE, LIVE_Q, LIVE_A), (LATER, LATER_Q, LATER_A)]
    train_chats, _ = fs.smoltalk_split()   # the chat practice's own training chats: their short first exchanges
    chats = [c[:2] for c in train_chats if len(c) >= 2 and len(c[0]["content"]) < 300 and len(c[1]["content"]) < 700]

    def one():
        r = rng.random()
        if r < 0.25:
            q, ans = rng.choice(REAL)
        elif r < 0.37:
            q, ans = rng.choice(NOWHERE)
        else:
            things, asks, replies = rng.choice(kinds)
            x = rng.choice(things)
            q = rng.choice(asks).format(x=x)
            q = q[:1].upper() + q[1:] if rng.random() < 0.7 else q.lower()
            ans = rng.choice(replies).format(x=you(x))
            ans = ans[:1].upper() + ans[1:]
        conv = [{"role": "system", "content": SYSTEM_LINE}]
        if rng.random() < 0.5:   # after an ordinary exchange from the chat practice
            conv += rng.choice(chats)
        return conv + [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]

    fs.encode_chats([one() for _ in range(count)], "nobody", turn_ends=True)
    fs.encode_chats([one() for _ in range(held)], "nobody_val", turn_ends=True)


# (4 Dec) Guards after the night's mistakes. 1: the who-are-you answers are also inside the mixed chats; changing them
# and rebuilding only identity.bin left "trained from scratch on a single laptop" in mixed.bin. So both are rebuilt
# together (`who`), stamped with a fingerprint of IDENTITY + SYSTEM_LINE, and train() refuses older stamps.
# 2: train() refuses practice whose replies contain an outdated identity phrase.
BANNED = ["trained from scratch on", "SlingerGPT 1", "97 million weights", "You are SlingerGPT, a", "single laptop as a"]


def fingerprint():
    import hashlib
    return hashlib.sha256(json.dumps([IDENTITY, SYSTEM_LINE], sort_keys=True).encode()).hexdigest()[:12]


def who(a):
    """Rebuild the who-are-you practice and the mixed chats (which carry who-are-you answers too) and stamp both."""
    use(a.tokenizer, a.chat_out)
    fs.identity()
    fs.mixed()
    (fs.OUT / "stamps.json").write_text(json.dumps({"identity": fingerprint(), "mixed": fingerprint()}), encoding="utf-8")
    print(f"identity + mixed rebuilt, stamp {fingerprint()}")


def lint(mix):
    """Refuses (AssertionError) if a set in the mix was built from older who-are-you answers, or if any reply nano will
    learn (the marked pieces) contains a BANNED phrase."""
    from tokenizers import Tokenizer
    stamps = json.loads((fs.OUT / "stamps.json").read_text(encoding="utf-8")) if (fs.OUT / "stamps.json").exists() else {}
    for k in ("who", "mixed"):
        stem = fs.FILES[k][0]
        if k in mix:
            assert stamps.get(stem) == fingerprint(), f"{stem}.bin was built from other who-are-you answers: run finetune_nano.py who"
    tok = Tokenizer.from_file(str(fs.TOKENIZER))
    for k in mix:
        if k in ("general", "plain"):
            continue
        stem = fs.FILES[k][0]
        ids = np.memmap(fs.OUT / f"{stem}.bin", dtype=np.uint16, mode="r")
        mark = np.memmap(fs.OUT / f"{stem}_mask.bin", dtype=np.uint8, mode="r")
        for phrase in BANNED:
            for variant in (phrase, " " + phrase):
                seq = np.array(tok.encode(variant).ids, dtype=np.uint16)
                for at in np.flatnonzero(ids[:len(ids) - len(seq) + 1] == seq[0]):
                    if np.array_equal(ids[at:at + len(seq)], seq) and mark[at:at + len(seq)].all():
                        raise AssertionError(f"{stem}.bin teaches {phrase!r}: {tok.decode(ids[max(0, at - 30):at + 30].tolist())!r}")
    print(f"practice checked: stamps {fingerprint()}, no outdated identity phrases in {sorted(k for k in mix if k not in ('general', 'plain'))}")


def familiarity(pairs, base, batch=32):
    """How familiar the base model already is with each (question, answer): mean log-probability per letter of the
    answer after the chat page's layout (higher = more familiar). One padded batch at a time, GPU."""
    import torch
    import train_nano as tn
    from tokenizers import Tokenizer
    sys.path[:0] = [str(RESEARCH / "nls"), str(RESEARCH / "nls" / "mech")]
    import lab   # noqa: F401  (the GPU memory cap)
    tok = Tokenizer.from_file(str(fs.TOKENIZER))
    saved = torch.load(base, map_location="cpu", weights_only=False)
    model, _ = tn.build(saved["cfg"], saved["cfg"].get("context", 2048))
    model.load_state_dict(saved["model"])
    model.cuda()
    del saved
    rows = [([0] + tok.encode(f"System: {SYSTEM_LINE}\nUser: {q}\nAssistant:").ids, tok.encode(" " + ans).ids, len(ans) + 1)
            for q, ans in pairs]
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]) + len(rows[i][1]))
    out = [0.0] * len(rows)
    with torch.no_grad():
        model.before_step(torch.tensor([rows[0][0]], device="cuda"), 0, 1.0)
        model.eval()
        for at in range(0, len(order), batch):
            idx = order[at:at + batch]
            n = max(len(rows[i][0]) + len(rows[i][1]) for i in idx)
            x = torch.zeros(len(idx), n, dtype=torch.long)
            for r, i in enumerate(idx):
                p, o, _ = rows[i]
                x[r, :len(p) + len(o)] = torch.tensor(p + o)
            lp = torch.log_softmax(model.head(model.feats(x[:, :-1].cuda())).float(), -1).cpu()
            for r, i in enumerate(idx):
                p, o, letters = rows[i]
                out[i] = lp[r, torch.arange(len(p) - 1, len(p) + len(o) - 1), torch.tensor(o)].sum().item() / letters
    return out


def short_form(answer, verb):
    """The same fact in a few words: "Paris is the capital city of France." -> "The capital city of France." (what
    follows the first is/are/was/were of the first sentence), or None when that is too short or too long."""
    import re
    first = re.split(r"(?<=[.!?])\s+", answer)[0]
    m = re.search(rf"\b{verb}\b\s+", first)
    if not m:
        return None
    rest = first[m.end():].rstrip(" .")
    words = rest.split()
    if not 2 <= len(words) <= 18:
        return None
    return rest[:1].upper() + rest[1:] + "."


def named_form(answer, verb):
    """(4 Dec, owner: "go ahead with the short sentence tweak") short_form with its subject: "Stefano Pessina (born
    June 4, 1941) is an Italian-Monegasque billionaire businessman." -> "Stefano Pessina is an Italian-Monegasque
    billionaire businessman." A bare short answer comes right after "Assistant:", far from what it is about (the chat
    copies said "Florence." for Italy's capital); a short sentence names it first. None when short_form is None."""
    import re
    if not short_form(answer, verb):
        return None
    first = re.split(r"(?<=[.!?])\s+", answer)[0]
    m = re.search(rf"\b{verb}\b\s+", first)
    subject = re.sub(r"\s*\([^()]*\)", "", first[:m.start()]).strip()
    if not 1 <= len(subject.split()) <= 10 or "(" in subject or ")" in subject:
        return None
    return f"{subject} {verb} {first[m.end():].rstrip(' .')}."


def facts_named(a):
    """factsn.* from the judged facts.* (4 Dec): every short reply (short_form) swapped for named_form, everything else
    piece-identical (the same chats the 4 agents kept, in the same order). A short reply with no named form, or one
    shared by two subjects, becomes the full answer."""
    from tokenizers import Tokenizer
    use(a.tokenizer, a.chat_out)
    tok = Tokenizer.from_file(a.tokenizer)
    pool = json.loads((fs.OUT / "facts_pool.json").read_text(encoding="utf-8"))
    swap = {}
    for _, ans, verb, _ in pool["asked"]:
        s = short_form(ans, verb)
        if s:
            swap[s] = None if s in swap else (named_form(ans, verb) or ans)
    head = tok.encode("\nAssistant:").ids
    for src, dst in (("facts", "factsn"), ("facts_val", "factsn_val")):
        ids = np.fromfile(fs.OUT / f"{src}.bin", dtype=np.uint16)
        mask = np.fromfile(fs.OUT / f"{src}_mask.bin", dtype=np.uint8)
        out_ids, out_mask, start, counts = [], [], 0, {"named": 0, "kept": 0}
        for end in np.flatnonzero(ids == 0):
            chat, marks = ids[start:end].tolist(), mask[start:end].tolist()
            k = max(i for i in range(len(chat) - len(head) + 1) if chat[i:i + len(head)] == head) + len(head)
            reply = tok.decode(chat[k:]).strip()
            if reply in swap:
                new = swap[reply]
                if new is None:   # two subjects share this short reply: not knowable which, so the chat is left out
                    start = end + 1
                    continue
                counts["named"] += 1
                body = tok.encode(" " + new).ids
                chat, marks = chat[:k] + body, marks[:k] + [1] * len(body)
            else:
                counts["kept"] += 1
            out_ids += chat + [0]
            out_mask += marks + [1]
            start = end + 1
        np.asarray(out_ids, dtype=np.uint16).tofile(fs.OUT / f"{dst}.bin")
        np.asarray(out_mask, dtype=np.uint8).tofile(fs.OUT / f"{dst}_mask.bin")
        print(f"  {dst}: {counts}", flush=True)


ASKED_ONE_WORD = ["Answer in one word: {q}", "{q} Answer in one word.", "In one word, {lq}", "{q} One word only.",
                  "One word: {q}", "{q} Just one word, please."]


def reading_named(a, seed=4, casual_share=0.25, one_word=0.2):
    """readn.* / readn_val.* (4 Dec, owner: "go ahead with the short sentence tweak"): reada's SQuAD questions (the
    passage in the System line, as "Look it up" sends it) with the answer as a short sentence that names what it is
    about, instead of reada's bare snippet (85% of reada's replies were 1-3 words, against under 4% in every other
    set: where "Rome." came from). Three ways, the first that works:
      "What/Who/Which is/was X?"  -> "X is ANSWER."            ("The capital of Italy is Rome.")
      "Who VERB REST?"            -> "ANSWER VERB REST."       ("Toshiba manufactured the hard drives for the first iPods.")
      else the passage's own sentence holding the answer: 5-25 words, no he/she/it/they, sharing a word with the question
    else the question is left out. A one-word answer is asked for in one word `one_word` of the time ("Answer in one
    word: ...") and answered bare, so a bare word follows only a request for one."""
    import random, re
    import pyarrow.parquet as pq
    import lookup
    use(a.tokenizer, a.chat_out)
    rng = random.Random(seed)
    words, _ = fs.test_words()
    aux = set("did does do is was are were has have had can could will would should may might must else".split())
    pronoun = re.compile(r"\b(he|she|it|they|him|her|his|hers|its|them|their|this|these|those)\b", re.I)
    cap = lambda s: s[:1].upper() + s[1:]

    def statement(q, ans, ctx, at):
        q = q.strip().rstrip("?").strip()
        m = re.match(r"^(?:What|Who|Which)\s+(is|was|are|were)\s+(.+)$", q)
        if m and len(m.group(2).split()) <= 14 and not set(m.group(2).lower().split()) & aux \
                and re.match(r"(the|a|an|one|two|three|four|five|six|seven|eight|nine|ten|some|most|many|all|each)\b|[A-Z0-9]", m.group(2)) \
                and not re.search(r"\b(when|where|if|after|before|while|during)\b", m.group(2)) \
                and not re.search(r"\b[a-z]+ed\b", m.group(2)) \
                and not re.search(r"\b(to|from|for|with|of|by|in|on|at|about|as|like)$", m.group(2)):
            return f"{cap(m.group(2))} {m.group(1)} {ans}."
        m = re.match(r"^Who\s+([a-z]+)\s+(.+)$", q)
        if m and m.group(1) not in aux and len(q.split()) <= 16:
            return f"{cap(ans)} {m.group(1)} {m.group(2)}."
        pos = 0
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", ctx):
            pos = ctx.index(s, pos)
            if pos <= at < pos + len(s):
                ok = (ans in s and 5 <= len(s.split()) <= 25 and s[:1].isupper() and s.endswith(".")
                      and not pronoun.search(s) and (words(q) - words(ans)) & words(s)
                      and not re.search(r"\b[A-Z][a-z]{0,2}\.\s*$", ctx[:pos]))   # not cut after "St." / "U.S."
                return s if ok else None
            pos += len(s)
        return None

    for part, stem in (("train", "readn"), ("validation", "readn_val")):
        convs, kinds = [], {"sentence": 0, "one word": 0, "left out": 0}
        for r in pq.read_table(ROOT / "data" / "raw_slinger" / "squad_v2" / f"{part}-00000-of-00001.parquet").to_pylist():
            texts = r["answers"]["text"]
            if not texts:
                continue
            q, ans = r["question"].strip(), texts[0].strip().rstrip(".")
            if not re.match(r"[\w\"'$£€]", ans):   # a snippet starting ", the system ..."
                kinds["left out"] += 1
                continue
            if len(ans.split()) == 1 and rng.random() < one_word:
                q = rng.choice(ASKED_ONE_WORD).format(q=q, lq=q[:1].lower() + q[1:])
                answer, kind = cap(ans) + ".", "one word"
            else:
                answer, kind = statement(q, ans, r["context"], r["answers"]["answer_start"][0]), "sentence"
            if not answer:
                kinds["left out"] += 1
                continue
            kinds[kind] += 1
            if part == "train" and rng.random() < casual_share:
                q = fs.casual(q, rng)
            line = SYSTEM_LINE + " " + lookup.PASSAGE.format(title=r["title"].replace("_", " "), passage=r["context"].strip())
            convs.append([{"role": "system", "content": line}, {"role": "user", "content": q}, {"role": "assistant", "content": answer}])
        print(f"  {stem}: {kinds}", flush=True)
        fs.encode_chats(convs, stem)
        if part == "train":
            (fs.OUT / "readn_samples.json").write_text(json.dumps([c[1:] for c in rng.sample(convs, 40)], indent=1, ensure_ascii=False), encoding="utf-8")


PLACE = r"\b(commune|municipality|village|town|hamlet|census-designated|district|county|parish|township|unincorporated community|neighbou?rhood|suburb|borough|locality|frazione|settlement)\b"


def facts_pool(a, candidates=120000, seed=41):
    """Step 1 of facts() (main Python: pyarrow): candidate questions to data/nano_chat/facts_pool.json, each with a
    "swap" question: the same wording about another subject of the same kind (person / thing), for facts()'s test of
    whether nano knows the subject or only the wording. "What is X?" / "Who was X?" about Wikipedia articles
    (finetune_slinger.articles: Simple English Wikipedia + one English Wikipedia file; no title sharing a word with any
    test, eval_nano's too). Places written from a template ("X is a commune in ...") are left out (4 Dec: they scored
    as familiar because the wording is predictable, not because nano knows them). Plus some ordinary first exchanges."""
    import random, re
    use(a.tokenizer, a.chat_out)
    rng = random.Random(seed)
    src = (Path(__file__).resolve().parent / "eval_nano.py").read_text(encoding="utf-8")
    ns = {}
    exec(src[src.index("QUESTIONS = ["):src.index("def read(")], ns)   # eval_nano's questions without importing torch
    words, _ = fs.test_words()
    guard = set().union(*(words(q) for _, q in ns["QUESTIONS"]))
    pool = [p for p in fs.articles() if not words(p[0]) & guard and not re.search(PLACE, re.split(r"(?<=[.!?])\s+", p[2])[0])]
    pool = pool[:candidates]
    by_kind = {True: [p for p in pool if p[4]], False: [p for p in pool if not p[4]]}
    asked = []
    for title, _, answer, verb, person in pool:
        template = rng.choice(fs.ASK_PERSON if person else fs.ASK_THING)
        other = rng.choice(by_kind[person])
        while other[0] == title:
            other = rng.choice(by_kind[person])
        asked.append((template.format(t=title, v=verb), answer, verb, template.format(t=other[0], v=other[3])))
    train_chats, _ = fs.smoltalk_split()
    chats = [c[:2] for c in train_chats if len(c) >= 2 and len(c[0]["content"]) < 300 and len(c[1]["content"]) < 700]
    out = {"asked": asked, "chats": rng.sample(chats, min(5000, len(chats)))}
    (fs.OUT / "facts_pool.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"{len(asked):,} questions ({len(by_kind[True]):,} about people), {len(out['chats']):,} ordinary exchanges -> {fs.OUT / 'facts_pool.json'}")


def facts(a, count=24000, held=400, seed=41, keep=0.2):
    """Step 2 (torch214, GPU) -> facts.bin / facts_val.bin (4 Dec, owner: "the model should be generally okay with
    giving one word or long answers, it knows the answers it just forgets how to respond due to the fine tuning so let
    the fine tuning be good for that"): each question answered from the article's opening either in full (60%) or in a
    few words (40%, short_form). Only facts the main nano knows: the answer must be clearly likelier after its own
    question than after the swap question about another subject (familiarity of both; the gap per letter), the
    `keep` share with the biggest gap; so the practice teaches answering, not new facts and not a wording template
    (Gekhman et al. 2024: new facts in fine-tuning raise made-up answers). Alone, or after an ordinary exchange (40%);
    casual typing 25% (finetune_slinger.casual)."""
    import random
    import numpy as np
    use(a.tokenizer, a.chat_out)
    rng = random.Random(seed)
    pool = json.loads((fs.OUT / "facts_pool.json").read_text(encoding="utf-8"))
    asked, chats = [tuple(x) for x in pool["asked"]], pool["chats"]
    # (4 Dec, owner "option 2": the 40% cut let in facts like "a small lake in Tromsø, Norway": now the top 20% of
    # twice the candidates.) (First try) scoring the FULL answer made the test about copying the subject's name from the question
    # ("The Gila monster is ..."), not about knowing the fact. The short form leaves the name out ("A venomous desert
    # lizard."), so the gap between the own and the swap question is about the fact. Questions without one are left out.
    asked = [x for x in asked if short_form(x[1], x[2])]
    shorts = [short_form(ans, verb) for _, ans, verb, _ in asked]
    print(f"{time.strftime('%H:%M:%S')} scoring {len(asked):,} short answers after their own and a swap question with {a.base_file}", flush=True)
    both = familiarity([(q, sh) for (q, _, _, _), sh in zip(asked, shorts)] + [(sw, sh) for (_, _, _, sw), sh in zip(asked, shorts)], a.base_file)
    own, swap = np.array(both[:len(asked)]), np.array(both[len(asked):])
    gap = own - swap
    cut = float(np.quantile(gap, 1 - keep))
    known = [x for x, g in zip(asked, gap) if g >= cut]
    print(f"{time.strftime('%H:%M:%S')} kept {len(known):,}: own question beats the swap by >= {cut:.3f} per letter "
          f"(median gap {float(np.median(gap)):.3f})", flush=True)
    rng.shuffle(known)

    def chat(q, ans, verb, _swap):
        short = short_form(ans, verb)
        reply = short if short and rng.random() < 0.4 else ans
        q = fs.casual(q, rng) if rng.random() < 0.25 else q
        conv = [{"role": "system", "content": SYSTEM_LINE}] if rng.random() < 0.5 else []
        if rng.random() < 0.4:
            conv += rng.choice(chats)
        return conv + [{"role": "user", "content": q}, {"role": "assistant", "content": reply}]

    fs.encode_chats([chat(*x) for x in known[held:held + count]], "facts", turn_ends=True)   # the quiz copy first,
    fs.encode_chats([chat(*x) for x in known[:held]], "facts_val", turn_ends=True)           # so it is never empty


def data(a):
    """The practice files of chat2's mix (prepare, identity, mixed, reada, maths), as the 97M's were built."""
    use(a.tokenizer, a.chat_out)
    for step in (fs.prepare, fs.identity, fs.mixed, fs.reading_answerable, fs.maths):
        print(f"{time.strftime('%H:%M:%S')} {step.__name__}", flush=True)
        step()


def check(a):
    """Builds who-are-you practice and a few hand-made chats with nano's piece list in a temporary folder and reads
    them back: pieces below the list's size, one mark per piece, the marked pieces are exactly the Assistant's replies
    (and the end-of-text), and the new answers say what the owner asked."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(a.tokenizer))
    size = tok.get_vocab_size()
    tmp = Path(tempfile.mkdtemp(prefix="nano_chat_check_"))
    try:
        use(a.tokenizer, tmp)
        fs.identity(count=300)
        convs = [[{"role": "system", "content": fs.SYSTEM_LINE}, {"role": "user", "content": "What is 12 + 30?"},
                  {"role": "assistant", "content": "12 + 30 = 42."}],
                 [{"role": "user", "content": "Hello!"}, {"role": "assistant", "content": "Hello! How can I help you today?"},
                  {"role": "user", "content": "Who made you?"}, {"role": "assistant", "content": IDENTITY["maker"][1][0]}]]
        fs.encode_chats(convs, "hand", turn_ends=True)
        for stem in ("identity", "hand"):
            ids = np.fromfile(tmp / f"{stem}.bin", dtype=np.uint16)
            mask = np.fromfile(tmp / f"{stem}_mask.bin", dtype=np.uint8)
            assert len(ids) == len(mask) and ids.max() < size and set(np.unique(mask)) <= {0, 1}, stem
            ends = np.flatnonzero(ids == 0)
            assert len(ends) and ends[-1] == len(ids) - 1 and mask[ends].all(), f"{stem}: every chat ends with a marked end-of-text"
            for start, end in zip(np.r_[0, ends[:-1] + 1], ends):
                chat, m = ids[start:end], mask[start:end]
                said = tok.decode(chat[m == 1].tolist())   # the practised pieces (and, with turn_ends, a "User:" line)
                heard = tok.decode(chat[m == 0].tolist())
                assert "Assistant:" not in said and "System:" not in said and "Assistant:" in heard, (stem, said[:200])
                if stem == "identity":
                    assert "97 million" not in said and "pico" not in said.lower(), said
                    assert "SlingerGPT" not in said or "SlingerGPT nano" in said or "called SlingerGPT" in said or \
                        "slinger" in said.lower(), said
            text = tok.decode(ids.tolist())
            print(f"  {stem}: {len(ends):,} chats, {len(ids):,} pieces, {mask.mean():.0%} marked; first chat:\n    "
                  + text[:text.index('Assistant:') + 120].replace("\n", "\n    "))
        whole = tok.decode(np.fromfile(tmp / "hand.bin", dtype=np.uint16).tolist())
        assert "12 + 30 = 42." in whole and "trained from scratch as a personal project" in whole, whole
        assert "You are SlingerGPT nano, a small" in whole, "the hidden System line names nano"
        heard = tok.decode(np.fromfile(tmp / "identity.bin", dtype=np.uint16).tolist())
        assert "You are SlingerGPT, a" not in heard, "an old System line is left in the who-are-you practice"
        said = tok.decode(np.fromfile(tmp / "identity.bin", dtype=np.uint16)[np.fromfile(tmp / "identity_mask.bin", dtype=np.uint8) == 1].tolist())
        for want in ("SlingerGPT nano", "about 200 million weights", "trained from scratch"):
            assert want in said, f"no answer says {want!r} in 300 chats"
        assert "trained from scratch on" not in said, "owner 3 Dec: leave hardware out (other chats may say laptop)"
        print(f"check OK: {size:,}-piece list {a.tokenizer}; the practice reads back right")
    finally:
        fs.OUT = fs.ROOT / "data" / "slinger_chat"   # (back to the 97M's, in case anything runs after)
        fs.SYSTEM_LINE = "You are SlingerGPT, a small, friendly AI assistant."
        shutil.rmtree(tmp, ignore_errors=True)


class Windows(fs.Windows):
    """finetune_slinger.Windows (windows of ctx + 1 pieces with their marks, a source per window by the shares) over
    nano's practice folder and nano's prepared text for general and plain."""
    def __init__(self, part, seed, ctx, text):
        self.ctx, self.rng, self.marked = ctx, np.random.default_rng(seed), {}
        for name, stems in fs.FILES.items():
            stem = stems[0 if part == "train" else 1]
            if stem and (fs.OUT / f"{stem}.bin").exists():
                self.marked[name] = (np.memmap(fs.OUT / f"{stem}.bin", dtype=np.uint16, mode="r"),
                                     np.memmap(fs.OUT / f"{stem}_mask.bin", dtype=np.uint8, mode="r"))
        # (4 Dec) "general" = every kind of text nano was pretrained on, in its pretraining shares (was GENERAL, two web
        # sources): the 34-kind forgetting check found the loss in code, papers and books, which the old practice
        # never read. "plain" stays the 97M's Wikipedia / SODA / maths set.
        main = json.loads((Path(text) / "manifest.json").read_text(encoding="utf-8"))["main"]
        names = [k for k, v in main.items() if v > 0 and (Path(text) / k / f"{part}.bin").exists()]
        self.general = [np.memmap(Path(text) / n / f"{part}.bin", dtype=np.uint16, mode="r") for n in names]
        self.gw = np.array([main[n] for n in names], dtype=np.float64) / sum(main[n] for n in names)
        self.plain = [np.memmap(Path(text) / n / f"{part}.bin", dtype=np.uint16, mode="r") for n in PLAIN]

    def one(self, name):
        if name != "general":
            return super().one(name)
        n = self.ctx + 1
        d = self.general[int(self.rng.choice(len(self.general), p=self.gw))]
        at = int(self.rng.integers(0, len(d) - n))
        return d[at:at + n], np.ones(n, dtype=np.uint8)


def train(a):
    import torch
    sys.path[:0] = [str(RESEARCH / "nls"), str(RESEARCH / "nls" / "mech")]
    import lab   # noqa: F401  (the GPU memory cap)
    import train_nano as tn
    from fused_ce import fused_linear_ce
    use(a.tokenizer, a.chat_out)
    saved = torch.load(Path(a.out) / f"{a.base}.pt", map_location="cpu", weights_only=False)
    cfg, plan = saved["cfg"], saved.get("plan")
    ctx = cfg.get("context", 2048)
    lr = a.lr or 0.2 * cfg["lr"]   # the 97M's fine-tune peaked at 0.2x its main training's peak (0.0004 / 0.002)
    torch.manual_seed(cfg.get("seed", 1))
    model, opts = tn.build({**cfg, "lr": lr}, ctx)   # fresh optimisers, the plan's groups and rate multiples
    model.load_state_dict(saved["model"])
    del saved
    model.compiled_features = torch.compile(model.features)
    own = getattr(model, "group_lr_factor", None)
    mix = MIX if not a.mix else {k: float(v) for k, v in (kv.split("=") for kv in a.mix.split(","))}
    data, val = Windows("train", 11, ctx, a.text), Windows("val", 7, ctx, a.text)
    missing = [k for k in mix if k not in ("general", "plain") and k not in data.marked]
    assert not missing, f"build these first (finetune_nano.py data): {missing}"
    lint(mix)
    assert a.micro * a.accum * ctx == PER_STEP or a.any_size, "micro x accum x context should be 65,536 pieces, as the 97M's"
    held = {k: [val.next(a.micro, {k: 1.0}) for _ in range(4 if k == "chat" else 2)]
            for k in fs.KEYS if k in mix and (k in ("general", "plain") or k in val.marked)}
    log = RESEARCH / "logs" / f"{Path(a.name).name}.log"
    (Path(a.out) / a.name).parent.mkdir(parents=True, exist_ok=True)
    DONE = 1.0   # before_step's share of the pretraining run: finished, so every loop is on

    def loss_of(x, y, m):   # the marked positions only: = sum(loss x mark) / sum(mark), as the 97M
        h = model.feats(x)
        sel = m.flatten() > 0
        if not bool(sel.any()):
            return h.float().sum() * 0.0
        return fused_linear_ce(h.flatten(0, 1)[sel], model.out.weight, y.flatten()[sel], model.out.bias, model.out_cap)

    @torch.no_grad()
    def score():
        model.eval()
        out = {fs.KEYS[k]: round(sum(loss_of(x, y, m).item() for x, y, m in group) / len(group), 4) for k, group in held.items()}
        model.train()
        return out

    def keep(file):
        torch.save({"name": a.title, "cfg": {**cfg, "lr": lr}, "plan": plan, "model": model.state_dict(),
                    "base": f"{a.base}.pt", "mix": mix, "lr": lr, "fine_tune_steps": step + 1,
                    "training_seconds": round(spent)}, Path(a.out) / f"{file}.pt")
        shutil.copy(a.tokenizer, Path(a.out) / f"{file}.tokenizer.json")

    def note(line):
        with log.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(line, flush=True)

    while tn.LAPTOP and (tn.gpu_temp() >= tn.COOL or not tn.on_mains()):
        time.sleep(10)
    with torch.no_grad():
        x0 = data.next(a.micro, mix)[0]
        model.before_step(x0, 0, DONE)
    note(json.dumps({"time": time.strftime("%H:%M:%S"), "step": 0, "steps": a.steps, "mix": mix, "lr": lr, **score()}))
    began, spent, hot_since = time.time(), 0.0, None
    for step in range(a.steps):
        if tn.LAPTOP and step % 25 == 0:   # the owner's laptop heat rules (as train_nano.py); the server only logs
            t = tn.gpu_temp()
            hot_since = (hot_since or time.time()) if t >= tn.HOT else None
            if t >= tn.VERY_HOT or (hot_since and time.time() - hot_since >= tn.HOT_FOR):
                spent += time.time() - began
                note(f"{time.strftime('%H:%M:%S')} GPU at {t:.0f} C: pausing until under {tn.COOL} C")
                while tn.gpu_temp() >= tn.COOL:
                    time.sleep(10)
                began, hot_since = time.time(), None
        factor = min(1.0, (step + 1) / WARM) * (0.1 + 0.45 * (1 + math.cos(math.pi * step / a.steps)))
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * (own(g, factor) if own else factor)
        batches = [data.next(a.micro, mix) for _ in range(a.accum)]
        with torch.no_grad():
            model.before_step(batches[0][0], step, DONE)   # the 4-bit rounding of the weights as they are now
        for x, y, m in batches:
            (loss_of(x, y, m) / a.accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        if (step + 1) % 100 == 0 or step + 1 == a.steps:
            spent += time.time() - began
            note(json.dumps({"time": time.strftime("%H:%M:%S"), "step": step + 1, "steps": a.steps,
                             "minutes": round(spent / 60, 1), **score(), "gpu_C": round(tn.gpu_temp())}))
            began = time.time()
        if step + 1 in a.save_at and step + 1 != a.steps:
            keep(f"{a.name}_{step + 1}")
            note(f"{time.strftime('%H:%M:%S')} kept a copy at step {step + 1}: {a.name}_{step + 1}.pt")
        if step + 1 == a.stop_at:
            note(f"{time.strftime('%H:%M:%S')} stopped at step {step + 1} of {a.steps} (--stop-at)")
            return
    keep(a.name)
    note(f"{time.strftime('%H:%M:%S')} done: {a.steps} steps, {spent / 60:.1f} minutes, saved {a.name}.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["data", "check", "train", "nobody", "facts-pool", "facts", "who", "facts-named", "read-named"])
    p.add_argument("--tokenizer", default=str(ROOT / "data" / "nano" / "tokenizer.json"))
    p.add_argument("--chat-out", default=str(ROOT / "data" / "nano_chat"), help="the practice files")
    p.add_argument("--text", default=str(ROOT / "data" / "nano"), help="nano's prepared text (general and plain)")
    p.add_argument("--out", default=str(ROOT / "models"))
    p.add_argument("--base", default="slingergpt_nano", help="the pretrained model (OUT/<base>.pt from train_nano.py)")
    p.add_argument("--name", default="slingergpt_nano_chat", help="the fine-tuned model's file name (may be candidates/x)")
    p.add_argument("--title", default="SlingerGPT nano")
    p.add_argument("--base-file", default=str(ROOT / "models" / "slingergpt_nano_FP32.pt"), help="facts: the model that judges what is known")
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--micro", type=int, default=8, help="windows per backward pass (laptop: 2 with --accum 16)")
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--any-size", action="store_true", help="allow micro x accum x context other than 65,536 (tests)")
    p.add_argument("--lr", type=float, default=0.0, help="peak rate (default 0.2 x the base plan's lr, the 97M's ratio)")
    p.add_argument("--mix", default="", help="shares, e.g. chat=0.26,mixed=0.22,... (default: chat2's)")
    p.add_argument("--save-at", default="1000,1500", help="steps at which a copy is kept too (the 97M's: 1000,1500)")
    p.add_argument("--stop-at", type=int, default=0, help="end after this step's kept copy (the schedule stays --steps')")
    a = p.parse_args()
    a.save_at = tuple(int(s) for s in a.save_at.split(",") if s)
    {"data": data, "check": check, "train": train, "nobody": nobody, "facts-pool": facts_pool, "facts": facts, "who": who,
     "facts-named": facts_named, "read-named": reading_named}[a.what](a)
