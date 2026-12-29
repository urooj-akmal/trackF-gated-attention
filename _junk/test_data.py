from phase1_transformers.data import build, build_vocab, encode, LABELS

data = build(200, seed=0)
vocab = build_vocab(data)
print("examples:", len(data), "vocab size:", len(vocab))
for text, label in data[:3]:
    print(LABELS[label], "|", text)
    print("  ids:", encode(text, vocab, 20))
