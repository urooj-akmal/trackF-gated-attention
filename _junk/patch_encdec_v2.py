p = "phase1_transformers/train_encdec.py"
s = open(p).read()

def sub(old, new):
    global s
    assert old in s, "not found: " + old[:50]
    s = s.replace(old, new, 1)

# 1. remove thousands separators inside numbers, so the answer is a contiguous digit string in the source
sub('    return clean_answer(steps).strip(), final.strip().replace(",", "")',
    '    steps = re.sub(r"(?<=\\d),(?=\\d)", "", clean_answer(steps)).strip()\n'
    '    return steps, final.strip().replace(",", "")')
# 2. choose the checkpoint by dev exact-match (dev set only), not dev loss
sub("(1e9, 0, None)", "(-1.0, 0, None)")
sub("    if dv_curve[-1] < best[0]:\n        best = (dv_curve[-1], ep + 1, copy.deepcopy(model.state_dict()))",
    "    if dv_em[-1] > best[0]:\n        best = (dv_em[-1], ep + 1, copy.deepcopy(model.state_dict()))")
open(p, "w").write(s)
print("patched")

