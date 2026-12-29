import re, sys
sys.path.insert(0, ".")
import torch
from common.attention import EncoderClassifier

ck = torch.load("results/enc_real_a_seed0.pt", map_location="cpu")
itos = ck["itos"]; stoi = {w: i for i, w in enumerate(itos)}; L = ck["max_len"]
model = EncoderClassifier(len(itos), 3, max_len=L, gate_type=ck["gate"])
model.load_state_dict(ck["model"]); model.eval()
LABELS = ["math", "code", "logic"]

def ids_of(t, pad_to):
    ids = [stoi.get(w, 1) for w in re.findall(r"\w+|[^\w\s]", t.lower())][:L]
    return ids + [0] * (pad_to - len(ids))

tests = [
    "A farmer has 12 cows and buys 7 more. How many cows does he have now?",
    "Write a function that checks whether a string is a palindrome.",
    "All birds can fly. A penguin is a bird. Therefore, a penguin can fly. Is the argument valid?",
    "Why does my for loop in JavaScript skip the last element of the array?",
    "If every member of the club is a student and Maria is a member, what follows about Maria?",
    "Tom is twice as old as Ann, and Ann is 9. What is the sum of their ages?",
]
print("CHECK 1: hand-written sentences")
for t in tests:
    with torch.no_grad():
        p = torch.softmax(model(torch.tensor([ids_of(t, L)])), -1)[0]
    print(f"  {LABELS[p.argmax()]:5s} {p.max():.2f}  {t}")

print("CHECK 2: padding must not change the answer")
t = tests[0]
with torch.no_grad():
    a = model(torch.tensor([ids_of(t, L)]))
    b = model(torch.tensor([ids_of(t, 40)]))
print("  pad-invariant:", torch.allclose(a, b, atol=1e-5))

print("CHECK 3: unknown words")
with torch.no_grad():
    p = torch.softmax(model(torch.tensor([ids_of("Compute zorblax plus quimby for 3 flurbs", L)])), -1)[0]
print("  nonsense words ->", LABELS[p.argmax()], f"{p.max():.2f}", "(low confidence is good)")
