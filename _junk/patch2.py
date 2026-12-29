p = "phase1_transformers/real_data.py"
s = open(p).read()
old = "a_va = build_matched({c: {s: S[s] for s in VAL_SRC[c]} for c in range(3)}, N_VAL, rng)"
assert old in s, "not found"
new = ("a_va = build_split({c: {s: S[s] for s in VAL_SRC[c]} for c in range(3)}, N_VAL, rng)\n"
       "    a_va_m = build_matched({c: {s: S[s] for s in VAL_SRC[c]} for c in range(3)}, N_VAL, rng)\n"
       "    save(\"design_a_val_matched\", a_va_m)")
s = s.replace(old, new)
open(p, "w").write(s)
print("patched")
