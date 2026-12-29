p = "phase1_transformers/train_encdec.py"
s = open(p).read()

# 1. keep only one copy of the two new arguments
args_block = 'ap.add_argument("--extra", default="")\nap.add_argument("--n", type=int, default=0)\n'
assert s.count(args_block) == 2, "expected the argument block twice, found %d" % s.count(args_block)
s = s.replace(args_block + args_block, args_block, 1)

# 2. keep only one run-name suffix
suffix = ' + (f"_n{args.n}" if args.n else "")'
assert s.count(suffix) == 2, "expected the run-name suffix twice, found %d" % s.count(suffix)
s = s.replace(suffix + suffix, suffix, 1)

# 3. keep only one extra-data block
start = s.index("if args.n:\n    extra = []")
end = s.index("print(f'added {len(extra)} extra examples from {args.extra}')\n") + len("print(f'added {len(extra)} extra examples from {args.extra}')\n")
block = s[start:end]
assert s.count(block) == 2, "expected the extra-data block twice, found %d" % s.count(block)
s = s.replace(block + block, block, 1)

open(p, "w").write(s)
print("fixed: each patch is now applied exactly once")

