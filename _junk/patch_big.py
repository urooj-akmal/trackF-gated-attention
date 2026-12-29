p = "phase1_transformers/train_encdec.py"
s = open(p).read()
def sub(old, new):
    global s
    assert old in s, "not found: " + old[:50]
    s = s.replace(old, new, 1)

sub('ap.add_argument("--gate"',
    'ap.add_argument("--extra", default="")\nap.add_argument("--n", type=int, default=0)\nap.add_argument("--gate"')
sub('RUN = f"encdec_{args.gate}_seed{args.seed}"',
    'RUN = f"encdec_{args.gate}_seed{args.seed}" + (f"_n{args.n}" if args.n else "")')
sub("dev, train = all_tr[:n_dev], all_tr[n_dev:]\n",
    "dev, train = all_tr[:n_dev], all_tr[n_dev:]\n"
    "if args.n:\n"
    "    extra = []\n"
    "    for line in open(args.extra):\n"
    "        r = json.loads(line); sx = tok(r['steps'])\n"
    "        if len(sx) + 2 <= MAX_SRC: extra.append((r['steps'], sx, r['final']))\n"
    "        if len(extra) >= args.n: break\n"
    "    train = train + extra\n"
    "    print(f'added {len(extra)} extra examples from {args.extra}')\n")
open(p, "w").write(s)
print("patched")
