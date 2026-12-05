"""Did chat training cost nano facts? (owner, 4 Dec: "run a bigger fact test on both and if the results show a decline
in answer quality post fine tuning then change the fine tuning to include long answers too")

The 117 facts of research/facts_quiz.py (true answer + three wrong ones of the same kind), each tested three ways:
  know   the plain sentence ("The capital of France is"), no chat: the model's own probability of each of the four
         answers, per letter; right if the true one is the likeliest. Are the facts still in the weights?
  pick   the same four answers, as the Assistant's reply to a chat question ("What is the capital of France?").
         Can it reach the fact in a chat? (Same four answers for every model: the answer style cannot favour one.)
  say    the chat question, the model writes its reply (likeliest piece each time, up to 48 pieces); right if the true
         answer is in the first 150 letters. What a person actually sees. The reply's length is kept too.

    python -P research/nano/fact_test.py MODEL.pt [MODEL2.pt ...] [--out research/nano/eval/facts.json]
GPU (torch214), one model at a time; a few minutes each."""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import export_nvfp4 as ex  # noqa: E402
import eval_nano as ev  # noqa: E402

_argv, sys.argv = sys.argv, sys.argv[:1]   # facts_quiz reads its own arguments when imported
import facts_quiz  # noqa: E402
sys.argv = _argv

QUESTIONS = [   # one chat question per facts_quiz.QUIZ sentence, in the same order (checked below)
    *[f"What is the capital of {s[len('The capital of '):-len(' is')]}?" for s, *_ in facts_quiz.QUIZ[:30]],
    "Where is the Eiffel Tower?", "Where is the Statue of Liberty?", "Where is the Great Wall?",
    "Where are the pyramids of Giza?", "Where is the Colosseum?", "Where is the Taj Mahal?",
    "Which mountain range is Mount Everest part of?", "What is the largest ocean on Earth?",
    "What is the largest desert in Africa?", "Which country are kangaroos native to?",
    "Which country has most of the Amazon rainforest?", "Tokyo is the capital city of which country?",
    "Paris is the capital city of which country?", "What is the official language of Brazil?",
    "What language do most people in Mexico speak?", "What is the currency of Japan?",
    "What is the currency of the United Kingdom?", "What currency do many countries in Europe use?",
    "In what year did the United States declare independence?", "In what year did Christopher Columbus first reach the Americas?",
    "In what year did World War II end?", "In what year did World War I begin?", "In what year did the Berlin Wall fall?",
    "In what year did the first humans land on the Moon?", "In what year did the Battle of Hastings take place?",
    "In what year did the French Revolution begin?", "Who was the first President of the United States?",
    "Who was President of the United States during the Civil War?", "Who developed the theory of relativity?",
    "Who proposed the theory of evolution by natural selection?", "Who described the laws of motion and universal gravitation?",
    "Who discovered penicillin?", "Who invented the telephone?", "Who was the first person to walk on the Moon?",
    "Who was the first human to travel into space?", "Who wrote Romeo and Juliet?", "Who wrote Pride and Prejudice?",
    "Who wrote Oliver Twist?", "Who wrote The Adventures of Tom Sawyer?", "Who painted the Mona Lisa?",
    "Who painted the ceiling of the Sistine Chapel?", "Who painted The Starry Night?", "What were Mozart and Beethoven famous as?",
    "Who is the light bulb most often credited to?", "What is Marie Curie famous for researching?",
    "Martin Luther King Jr. was a leader of which movement?", "Julius Caesar was a leader of which ancient civilization?",
    "The pharaohs ruled which ancient civilization?", "Where did the Olympic Games begin?",
    "Water is made of hydrogen and what?", "What is the chemical symbol for gold?", "What is the chemical symbol for iron?",
    "What is the chemical symbol for sodium?", "Which planet is closest to the Sun?",
    "What is the largest planet in our solar system?", "Which planet is known as the Red Planet?",
    "Which planet is famous for its rings?", "What process do plants use to make their own food?",
    "What is the powerhouse of the cell?", "Plants take in carbon dioxide and release what?",
    "What is the center of an atom called?", "What are the negatively charged particles in an atom called?",
    "What force pulls objects toward the Earth?", "Light travels about 300,000 kilometers per what?",
    "What does the A in DNA stand for?", "What is the hardest natural substance on Earth?",
    "What is the largest organ of the human body?", "What pumps blood around the body?",
    "What is the study of living things called?", "What is the study of the stars and planets called?",
    "Water boils at 100 degrees on which temperature scale?", "What is an animal that eats only plants called?",
    "What kind of animals are frogs, toads and salamanders?", "What kind of animals are whales and dolphins?",
    "How many legs do insects have?", "What is the largest animal that has ever lived?",
    "What is the tallest animal in the world?", "What is a baby cat called?", "What is a baby dog called?",
    "What do bees make?", "What does the Earth travel around?", "What is Earth's only natural satellite?",
    "There are 60 minutes in what?", "There are seven days in what?", "A century is 100 of what?",
    "A kilometer is 1,000 of what?", "How many bones does the adult human body have?",
]
QUIZ = facts_quiz.QUIZ
assert len(QUESTIONS) == len(QUIZ) == 117, (len(QUESTIONS), len(QUIZ))
SAY = {104: ["six", "6"], 116: ["206"], 94: ["acid"], 100: ["celsius"], 112: ["hour"], 113: ["week"], 114: ["year"],
       115: ["meter", "metre"]}   # answers a reply may give in another form ("6 legs", "206 bones")
PEOPLE = set(range(56, 72)) | {73}   # answers that are a person: the surname alone counts ("Shakespeare.")


class EngineRunner:
    """(4 Dec, owner: the engine's answers must be right wherever they differ) eval_nano.Runner's four calls through
    the reply engine (nano_engine.py, a 4-bit file) instead of the training code: --engine."""
    prompt = ev.Runner.prompt

    def __init__(self, path):
        import nano_engine
        from tokenizers import Tokenizer
        self.m, self.system = nano_engine.Nano(path), ev.SYSTEM_LINE
        self.tok = Tokenizer.from_file(str(HERE.parents[1] / "data" / "nano" / "tokenizer.json"))

    def logits(self, x):
        return self.m.run(x[0].tolist(), 0, every=True)[None]

    def reply(self, q, pieces):   # as Runner.reply: greedy, stop at piece 0 or a "User:" line
        out = self.m.reply(self.prompt(q), pieces, stop=lambda o: "\nUser:" in self.tok.decode(o[-8:]))
        return self.tok.decode(out).split("\nUser:")[0].strip()

    def close(self):
        del self.m
        torch.cuda.empty_cache()


def run(path, pieces=48):
    r = ev.Runner(path)   # nano or the 97M, each with its own piece list and System line
    tok = r.tok

    def per_letter(prefix, answer):   # mean log-probability per letter of answer after prefix (lower = less likely)
        a = tok.encode(answer).ids
        x = torch.tensor([prefix + a], device="cuda")
        lp = torch.log_softmax(r.logits(x[:, :-1]).float(), -1)[0]
        return sum(lp[len(prefix) - 1 + i, t].item() for i, t in enumerate(a)) / len(answer)

    rows = []
    with torch.no_grad():
        for i, ((sentence, true, wrong, _), q) in enumerate(zip(QUIZ, QUESTIONS)):
            options = [true] + wrong
            know = [per_letter([0] + tok.encode(sentence).ids, " " + o) for o in options]
            pick = [per_letter(r.prompt(q), " " + o + ".") for o in options]
            reply = r.reply(q, pieces)
            keys = [true.lower()] + SAY.get(i, []) + ([true.split()[-1].lower()] if i in PEOPLE else [])   # "Newton."
            rows.append({"i": i, "know": know.index(max(know)) == 0, "pick": pick.index(max(pick)) == 0,
                         "say": any(k in reply[:150].lower() for k in keys), "reply": reply, "letters": len(reply)})
    r.close()
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    p.add_argument("--out", default=str(HERE / "eval" / "facts.json"))
    p.add_argument("--engine", action="store_true", help="through the reply engine (a 4-bit file)")
    a = p.parse_args()
    if a.engine:
        ev.Runner = EngineRunner
    ex.wait_cool()
    out = Path(a.out)
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    for m in a.models:
        t0 = time.time()
        rows = run(m)
        results[Path(m).name] = rows
        n = len(rows)
        print(f"{Path(m).name}: know {sum(r['know'] for r in rows)}/{n}, pick {sum(r['pick'] for r in rows)}/{n}, "
              f"say {sum(r['say'] for r in rows)}/{n}, reply length {sum(r['letters'] for r in rows) / n:.0f} letters "
              f"({time.time() - t0:.0f} s)", flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
