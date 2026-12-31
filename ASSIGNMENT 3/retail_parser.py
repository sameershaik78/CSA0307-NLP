"""Grammar-based query parser for an online retail support assistant (DSA03, CO3).
Run:  python3 retail_parser.py          (standard library only)"""
import re, time, itertools, sys
from collections import defaultdict, Counter

# ---------- 1. Grammar with feature variables: n,m,k = number; f = verb form ----------
RULES = """
S -> Sd
S -> VP[base]
S -> S Conj S
S -> Have[n] NP[n,nom] Been VP[pass]
S -> Have[n] NP[n,nom] VP[ppart]
S -> Do[n] NP[n,nom] VP[base]
S -> Modal NP[n,nom] VP[base]
S -> Be[n] NP[n,nom] AP
S -> Be[n] NP[n,nom] VP[pass]
S -> WhPro VP[sg]
S -> WhPro Do[n] NP[n,nom] VGap
S -> WhAdv Be[n] NP[n,nom]
S -> WhAdv Do[n] NP[n,nom] VP[base]
S -> WhAdv Modal NP[n,nom] VP[base]
Sd -> NP[n,nom] VP[n]
SBar -> That Sd
SBar -> Sd
RelCl[n] -> That VP[n]
RelCl[n] -> That NP[m,nom] VGap[m]
VGap -> V[base,tv]
VGap[n] -> V[n,tv]
NP[n,c] -> Pro[n,c]
NP[n,c] -> Det[n] Nom[n]
NP[pl,c] -> Nom[pl]
NP[n,c] -> NP[n,c] PP
NP[n,c] -> NP[n,c] RelCl[n]
NP[pl,c] -> NP[n,c] Conj NP[m,c]
Nom[n] -> N[n]
Nom[n] -> AP Nom[n]
Nom[n] -> N[sg] Nom[n]
AP -> Adj
AP -> AdvP Adj
AdvP -> Adv
PP -> P NP[n,c=acc]
PP -> P N[sg]
VP[f] -> V[f,iv]
VP[f] -> V[f,tv] NP[m,acc]
VP[f] -> V[f,dtv] NP[m,acc] NP[k,acc]
VP[f] -> V[f,sc] SBar
VP[f] -> V[f,pp] PP
VP[f] -> VP[f] PP
VP[f] -> VP[f] AdvP
VP[f] -> AdvP VP[f]
VP[f] -> VP[f] Conj VP[f]
VP[n] -> Modal VP[base]
VP[n] -> Have[n] VP[ppart]
VP[n] -> Have[n] Been VP[pass]
VP[n] -> Be[n] VP[pass]
VP[n] -> Be[n] AP
VP[n] -> Be[n] PP
VP[pass] -> Vpass
VP[pass] -> VP[pass] PP
""".strip().split("\n")

# ---------- 2. Lexicon ----------
NOUNS = "order/orders parcel/parcels item/items invoice/invoices refund/refunds payment/payments shoe/shoes box/boxes app/apps customer/customers card/cards address/addresses account/accounts status/statuses delivery/deliveries product/products agent/agents password/passwords coupon/coupons"
# base 3sg past participle : frames
VERBS = """track tracks tracked tracked tv
cancel cancels cancelled cancelled tv
return returns returned returned tv
check checks checked checked tv
change changes changed changed tv
want wants wanted wanted tv
receive receives received received tv
order orders ordered ordered tv
ship ships shipped shipped tv,dtv
send sends sent sent tv,dtv
give gives gave given dtv
refund refunds refunded refunded tv,dtv
pay pays paid paid tv,pp
reply replies replied replied iv,pp
arrive arrives arrived arrived iv
fail fails failed failed iv
think thinks thought thought sc
confirm confirms confirmed confirmed tv,sc"""
OTHER = {"Det[sg]":"a an this the my your", "Det[pl]":"these those the my your some",
 "Pro[sg,nom]":"I you he she it", "Pro[sg,acc]":"me you him her it", "Pro[pl,nom]":"we they you", "Pro[pl,acc]":"us them you",
 "Adj":"delayed damaged original mobile new wrong available blue", "Adv":"today quickly again now still please",
 "P":"with in by to for from on of", "Conj":"and or", "Modal":"can could will would should", "WhPro":"who what", "WhAdv":"where when why",
 "That":"that", "Been":"been", "Have[sg]":"has", "Have[pl]":"have", "Do[sg]":"does did", "Do[pl]":"do did", "Be[sg]":"is was", "Be[pl]":"are were"}

def build_lexicon():
    lex = defaultdict(set)
    for pair in NOUNS.split():
        s, p = pair.split("/"); lex[s].add("N[sg]"); lex[p].add("N[pl]")
    for line in VERBS.split("\n"):
        base, s3, past, part, frames = line.split()
        for fr in frames.split(","):
            lex[base] |= {f"V[base,{fr}]", f"V[pl,{fr}]"}; lex[s3].add(f"V[sg,{fr}]")
            lex[past] |= {f"V[sg,{fr}]", f"V[pl,{fr}]"}; lex[part].add(f"V[ppart,{fr}]")
            if fr in ("tv", "dtv"): lex[part].add("Vpass")
    for tag, words in OTHER.items():
        for w in words.split(): lex[w].add(tag)
    return lex
LEX = build_lexicon()
# "I" takes plural verb forms ("I think", "I have")
LEX["I"] = {"Pro[pl,nom]"}
# "you" is plural for agreement
LEX["you"] = {"Pro[pl,nom]", "Pro[pl,acc]"}

# ---------- 3. Expand feature variables into a plain CFG ----------
def expand(rules):
    out = []
    for r in rules:
        r = r.replace("c=acc", "acc")
        names = [v for v in ("n","m","k","f","c") if re.search(rf"[\[,]{v}[\],]", r)]
        dom = {"n":["sg","pl"], "m":["sg","pl"], "k":["sg","pl"], "f":["sg","pl","base","ppart"], "c":["nom","acc"]}
        for vals in itertools.product(*[dom[v] for v in names]):
            s = r
            for v, x in zip(names, vals): s = re.sub(rf"(?<=[\[,]){v}(?=[\],])", x, s)
            lhs, rhs = s.split(" -> "); rule = (lhs, tuple(rhs.split()))
            if rule not in out: out.append(rule)
    return out
CFG = expand(RULES)
BY_LHS = defaultdict(list)
for l, r in CFG: BY_LHS[l].append(r)
PRE = {t for tags in LEX.values() for t in tags}

def tokens(s):
    return [w if w == "I" or w in LEX and w[0].isupper() else w.lower() for w in re.findall(r"[A-Za-z']+", s)]

# ---------- 4. Earley parser ----------
def earley(words):
    n = len(words); chart = [dict() for _ in range(n+1)]   # state -> backpointers
    def add(i, st, how, bp=None):
        if st not in chart[i]: chart[i][st] = {"how": how, "bp": set()}
        if bp: chart[i][st]["bp"].add(bp)
    for r in BY_LHS["S"]: add(0, ("S", r, 0, 0), "Predictor")
    for i in range(n+1):
        agenda, k = list(chart[i]), 0
        while k < len(agenda):
            lhs, rhs, d, o = st = agenda[k]; k += 1
            before = len(chart[i])
            if d == len(rhs):                                   # Completer
                for p in list(chart[o]):
                    L, R, D, O = p
                    if D < len(R) and R[D] == lhs:
                        add(i, (L, R, D+1, O), "Completer", (o, p, ("state", i, st)))
            elif rhs[d] in PRE:                                 # Scanner
                if i < n and rhs[d] in LEX.get(words[i], ()):
                    add(i+1, (lhs, rhs, d+1, o), "Scanner", (i, st, ("word", rhs[d], words[i])))
            else:                                               # Predictor
                for r in BY_LHS[rhs[d]]: add(i, (rhs[d], r, 0, i), "Predictor")
            agenda += list(chart[i])[before:]
    memo = {}
    def partial(i, st):               # all child sequences for a state ending at i
        if st[2] == 0: return [()]
        if (i, st) not in memo:
            res = []
            for j, prev, child in sorted(chart[i][st]["bp"], key=str):
                subs = [(child[1], child[2])] if child[0] == "word" else \
                       [(child[2][0],) + c for c in partial(child[1], child[2])]
                res += [a + (s,) for a in partial(j, prev) for s in subs]
            memo[(i, st)] = res
        return memo[(i, st)]
    trees = []
    for st in chart[n]:
        if st[0] == "S" and st[3] == 0 and st[2] == len(st[1]):
            trees += [("S",) + c for c in partial(n, st)]
    return trees, chart

# ---------- 5. Top-down parser (leftmost, backtracking, length pruning) ----------
def topdown(words, log=None, limit=3000000):
    n = len(words); agenda = [(("S",), 0, ())]; parses = []; steps = 0
    while agenda and steps < limit:
        stack, i, used = agenda.pop(); steps += 1
        if log is not None: log.append((stack, i))
        if not stack:
            if i == n: parses.append(used)
            continue
        if len(stack) > n - i: continue            # each symbol needs >= 1 word
        X, rest = stack[0], stack[1:]
        if X in PRE:
            if i < n and X in LEX.get(words[i], ()): agenda.append((rest, i+1, used))
        else:
            for r in reversed(BY_LHS[X]): agenda.append((r + rest, i, used + ((X, r),)))
    return parses, steps

# ---------- 6. Helpers ----------
def base(x): return re.sub(r"\[.*?\]", "", x)
def plain(t):
    return (base(t[0]), t[1]) if isinstance(t[1], str) else (base(t[0]),) + tuple(plain(c) for c in t[1:])
def bracket(t):
    return f"[{t[0]} {t[1]}]" if isinstance(t[1], str) else f"[{t[0]} " + " ".join(bracket(c) for c in t[1:]) + "]"

# ---------- 7. PCFG: MLE with add-k smoothing ----------
def productions(t):
    if isinstance(t[1], str): yield (t[0], (t[1],)); return
    yield (t[0], tuple(c[0] for c in t[1:]))
    for c in t[1:]: yield from productions(c)
BACK = {(base(l), tuple(base(x) for x in r)) for l, r in CFG}
BACK |= {(base(t), (w,)) for w, tags in LEX.items() for t in tags}
def estimate(treebank, k=0.1):
    count = Counter(p for t in treebank for p in productions(plain(t)))
    total, types = Counter(), Counter(l for l, _ in BACK)
    for (l, _), c in count.items(): total[l] += c
    P = {(l, r): (count[(l, r)] + k) / (total[l] + k*types[l]) for l, r in BACK}
    return P, count, total
def tree_prob(t, P):
    p = 1.0
    for rule in productions(plain(t)): p *= P[rule]
    return p

# ---------- 8. Viterbi CKY on a binarised grammar ----------
def cky(words, P):
    unary, binary = [], []
    for (l, r), p in P.items():
        if r[0] in LEX and len(r) == 1 and l in {base(t) for t in LEX[r[0]]}: continue
        sym = list(r)
        while len(sym) > 2:                       # binarise: A -> B C D
            new = "<" + "+".join(sym[:2]) + ">"
            if (new, sym[0], sym[1], 1.0) not in binary: binary.append((new, sym[0], sym[1], 1.0))
            sym = [new] + sym[2:]
        if len(sym) == 2: binary.append((l, sym[0], sym[1], p))
        else: unary.append((l, sym[0], p))
    n, T = len(words), {}
    for span in range(1, n+1):
        for i in range(n-span+1):
            j = i+span; cell = {}
            if span == 1:
                for tag in LEX.get(words[i], ()):
                    A = base(tag); cell[A] = (P[(A, (words[i],))], (A, words[i]))
            for m in range(i+1, j):
                for A, B, C, p in binary:
                    if B in T[i, m] and C in T[m, j]:
                        q = p * T[i, m][B][0] * T[m, j][C][0]
                        if q > cell.get(A, (0,))[0]: cell[A] = (q, (A, T[i, m][B][1], T[m, j][C][1]))
            changed = True
            while changed:                        # unit-rule closure
                changed = False
                for A, B, p in unary:
                    if B in cell and p*cell[B][0] > cell.get(A, (0,))[0]:
                        cell[A] = (p*cell[B][0], (A, cell[B][1])); changed = True
            T[i, j] = cell
    return T

# ---------- 9. Robust front end for informal messages (Task 12) ----------
FIX = {"wheres":"where is", "where's":"where is", "pls":"please", "plz":"please", "u":"you", "ur":"your", "ordr":"order", "adress":"address", "recieved":"received", "wanna":"want"}
FILLER = {"hi","hello","hey","thanks","ok","um"}
def normalise(msg):
    out = []
    for seg in re.split(r"[,.?!;]| and (?=can|could|will)", msg.lower()):
        w = " ".join(FIX.get(x, x) for x in re.findall(r"[a-z']+", seg) if x not in FILLER).split()
        if w: out.append(["I" if x == "i" else x for x in w])
    return out
def robust(msg):
    results = []
    for w in normalise(msg):
        if earley(w)[0]: results.append(("full", " ".join(w))); continue
        if earley(["I"] + w)[0]: results.append(("subject 'I' restored", " ".join(w))); continue
        i = 0
        while i < len(w):                          # partial parse: longest chunk
            for j in range(len(w), i, -1):
                lab = chunk_label(w[i:j])
                if lab: results.append((lab, " ".join(w[i:j]))); i = j; break
            else: results.append(("unknown", w[i])); i += 1
    return results
def chunk_label(w):
    memo = {}
    def can(X, i, j, seen=()):
        if (X, i, j) in memo: return memo[X, i, j]
        if (X, i, j) in seen: return False
        if X in PRE: return j == i+1 and X in LEX.get(w[i], ())
        def seq(r, a):
            if len(r) == 1: return can(r[0], a, j, seen + ((X, i, j),))
            return any(can(r[0], a, m, seen) and seq(r[1:], m) for m in range(a+1, j-len(r)+2))
        ok = any(seq(r, i) for r in BY_LHS[X])
        if ok: memo[X, i, j] = True
        return ok
    for X in ["S", "NP[sg,acc]", "NP[pl,acc]", "VP[sg]", "VP[pl]", "VP[base]", "PP"]:
        if can(X, 0, len(w)): return base(X) + " chunk"
    return None

TESTS = [  # (sentence, type, expected to be grammatical)
 ("The payment failed","Declarative",True), ("My order has arrived","Declarative",True),
 ("The orders have arrived","Declarative",True), ("The item that I ordered is damaged","Relative clause",True),
 ("I think that the parcel is delayed","Embedded clause",True), ("The agent sent me the invoice","Ditransitive",True),
 ("Cancel the order","Imperative",True), ("Send me the invoice","Imperative",True), ("Pay by card","Imperative",True),
 ("Please change my delivery address","Imperative",True), ("Has my order been shipped","Yes/no",True),
 ("Can you refund my payment","Yes/no",True), ("Is the blue shoe available","Yes/no",True),
 ("Did the customer receive the parcel","Yes/no",True), ("Who cancelled the order","Wh-subject",True),
 ("What did the customer return","Wh-object",True), ("Where is my order","Wh-adjunct",True),
 ("When will the parcel arrive","Wh-adjunct",True), ("Track the parcel with the mobile app","Ambiguous",True),
 ("Return the shoes in the original box","Ambiguous",True), ("I want a refund for the item in the box","Ambiguous",True),
 ("Check the status of the order in my account","Ambiguous",True),
 ("Check the payment for the order on the app","Ambiguous",True),
 ("Cancel the order for the shoes with the coupon","Ambiguous",True),
 ("Send the invoice to the customer in the app","Ambiguous",True),
 ("Return the damaged item and refund my payment","Coordination",True),
 ("The customer who ordered the shoes wants a refund","Unsupported (who-relative)",False),
 ("I can track the new orders and the delayed parcels in my account today","Long",True),
 ("The orders has arrived","Agreement error",False), ("These parcel is delayed","Agreement error",False),
 ("Me want a refund","Case error",False), ("A invoices failed","Agreement error",False),
 ("The customer return the shoes to","Incomplete",False), ("Cancel","Missing object",False),
 ("The payment failed the order","Extra object",False), ("Give the refund","Missing object",False)]

# ---------- 10. Extensions used only in the adapted system (Task 12) ----------
def extend():
    for c in ("nom", "acc"): BY_LHS[f"NP[sg,{c}]"].append(("N[sg]",))       # dropped determiner
    LEX["got"] |= {"V[sg,tv]", "V[pl,tv]"}; LEX["asap"].add("Adv"); LEX["yet"].add("Adv")

if __name__ == "__main__":
    print(f"{'Sentence':72s} Found Parses States TD-steps   ms")
    for sent, kind, gram in TESTS:
        w = tokens(sent); t = time.perf_counter(); trees, chart = earley(w); ms = (time.perf_counter()-t)*1000
        _, steps = topdown(w)
        print(f"{sent:72s} {'yes' if trees else 'no':5s} {len(trees):6d} {sum(map(len,chart)):6d} {steps:8d} {ms:4.1f}")
