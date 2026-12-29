import random

PAD, UNK = "<pad>", "<unk>"

def make_math(rng, allowed):
    a, b = rng.randint(2, 99), rng.randint(2, 99)
    options = [
        f"what is {a} plus {b}",
        f"solve for x if x plus {a} equals {a + b}",
        f"a shop sells {a} apples and then {b} more how many in total",
        f"compute {a} times {b}",
        f"find the sum of {a} and {b}",
    ]
    return options[rng.choice(allowed)]

def make_code(rng, allowed):
    n = rng.randint(2, 9)
    name = rng.choice(["total", "count", "result", "value"])
    options = [
        "write a python function that returns the sum of a list",
        f"what does the loop for i in range {n} print",
        f"fix the bug in the function {name} that returns none",
        "write code to reverse a string",
        f"what is the output of print {name} after {name} equals {n}",
    ]
    return options[rng.choice(allowed)]

def make_logic(rng, allowed):
    x = rng.choice(["alice", "bob", "carol", "dave"])
    y = rng.choice(["taller", "older", "faster", "richer"])
    options = [
        "if all birds fly and a robin is a bird does a robin fly",
        f"{x} is {y} than bob and bob is {y} than carol who is {y}",
        "if it rains then the ground is wet the ground is dry did it rain",
        f"all {x}s are kind and some kind people are tall is {x} tall",
        "either the door is open or the window is open the door is closed",
    ]
    return options[rng.choice(allowed)]

LABELS = ["math", "code", "logic"]
MAKERS = [make_math, make_code, make_logic]

def build(n_per_class, seed, allowed):
    rng = random.Random(seed)
    data = []
    for label, maker in enumerate(MAKERS):
        for _ in range(n_per_class):
            data.append((maker(rng, allowed), label))
    rng.shuffle(data)
    return data

def build_vocab(data):
    words = sorted({w for text, _ in data for w in text.split()})
    itos = [PAD, UNK] + words
    return {w: i for i, w in enumerate(itos)}

def encode(text, vocab, max_len):
    ids = [vocab.get(w, 1) for w in text.split()][:max_len]
    return ids + [0] * (max_len - len(ids))
