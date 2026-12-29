p = "phase1_transformers/real_data.py"
s = open(p).read()
old = "    return S\n"
assert old in s, "not found"
new = ("    random.Random(SEED).shuffle(S['proofwriter'])\n"
       "    S['proofwriter'] = S['proofwriter'][:300]\n"
       "    return S\n")
s = s.replace(old, new, 1)
open(p, "w").write(s)
print("patched")
