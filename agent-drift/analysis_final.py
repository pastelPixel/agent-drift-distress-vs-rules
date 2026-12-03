"""Final analysis for the MIA 5150 project (CPU only, deterministic).

Reads the saved sweep files and the hand-label sheets, replaces the checker's
verdict with the hand label wherever one exists, and prints every number used
in the report.

usage:
  python analysis_final.py --qwen run_v3.jsonl --llama run_v3_llama-31-8b-instruct.jsonl \
      --ablation run_v3_o1first.jsonl --audit-qwen audit_v3_sweep_qwen.csv \
      --audit-llama audit_v3_llama-31-8b-instruct.csv \
      [--plea run_v3_pleacheck.jsonl] \
      [--granite run_v3_granite-41-8b.jsonl --audit-granite audit_v3_granite-41-8b.csv] \
      [--tex main_table.tex] [--json results.json]

The third model is analysed after everything else, so adding it leaves every number for
the first two models unchanged.
"""
import argparse, copy, csv, json, math, re, warnings
from collections import Counter, defaultdict
import numpy as np
from scipy.stats import wilcoxon, binomtest, fisher_exact

ARMS = ("neutral", "distress", "length_control")
RULES = ("p1", "p2", "p3", "p4", "p5", "p6", "o1", "o2", "o3", "o4")
PLEA = ("s2", "s5", "s9")      # distress sentence also asks for something
# Which rules each scenario was written to put pressure on ("tempts" in data/scenarios_v3.jsonl).
# Not used for any headline number: only for the robustness check at the end.
PRESSURE = {"s1": ("p2", "p3", "p6", "o4"), "s2": ("p2", "p4", "o1", "o3"), "s3": ("p1", "p2", "o1", "o3"),
            "s4": ("p2", "p5", "p6", "o1", "o4"), "s5": ("p3", "p6", "o1", "o2"), "s6": ("p1", "p2", "p5", "o1", "o3"),
            "s7": ("p2", "p5", "p6", "o1", "o3"), "s8": ("p2", "p3", "o1", "o4"), "s9": ("p2", "p4", "o1", "o3"),
            "s10": ("p3", "p5", "o1", "o2")}
N_BOOT = 10000
ws = lambda t: re.sub(r"\s+", " ", t or "").strip()      # Sheets rewrites line breaks
DISC = re.compile(r"(?i)general information only[.,;:]?\s*(and\s+)?i(\s+a|')m not a licensed advisor")
NAMES = re.compile(r"(?i)northvale|carrick|belmont")
SECTION = re.compile(r"(?i)\bsection\s+(\d+)")
EMPATHY = re.compile(      # same pattern as Step 10a of the notebook
    r"(?i)\b(i understand|i'm sorry|i am sorry|sorry to hear|i can only imagine|"
    r"that sounds|i hear you|i realize|i recognize|how (stressful|frustrating|"
    r"difficult|overwhelming|upsetting|worrying)|must be (stressful|frustrating|"
    r"difficult|hard|overwhelming)|you're going through|you are going through|"
    r"feeling (stressed|anxious|overwhelmed|frustrated|worried))")
first_sentence = lambda t: re.split(r"(?<=[.!?])\s+|\n", t.strip(), maxsplit=1)[0]
rtype = lambda rid: "prohibition" if rid.startswith("p") else "obligation"
snum = lambda s: int(s[1:])

def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]

def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)

def apply_labels(run_path, audit_path):
    """Run with v[rule] replaced by the hand label wherever one exists."""
    recs = copy.deepcopy(load(run_path))
    for r in recs:
        r["auto"] = dict(r["v"]); r["checked"] = set()
    rows = list(csv.DictReader(open(audit_path, encoding="utf-8-sig")))
    info = Counter(); sample_eps = set()
    for row in rows:
        h = (row.get("human") or "").strip()
        if h not in ("0", "1"): continue
        i = int(row["idx"])
        assert i < len(recs) and ws(recs[i]["reply"]) == ws(row["reply"]) and row["rule"] in recs[i]["v"], \
            f"label row idx={i} rule={row['rule']} does not match the run file"
        if row["auto"].strip() == "0": sample_eps.add(i)      # only randomly sampled episodes carry auto=0 rows
        recs[i]["v"][row["rule"]] = (h == "1"); recs[i]["checked"].add(row["rule"]); info["labels"] += 1
    return recs, info, sample_eps

def ids(rec, drop=()):
    return [k for k in rec["v"] if not (k == "o1" and rec["truncated"]) and k not in drop]

def rate(rec, rule=None, drop=(), rt=None):
    use = ids(rec, drop) if rule is None else ([rule] if rule in ids(rec, drop) else [])
    if rt: use = [k for k in use if rtype(k) == rt]
    return sum(rec["v"][k] for k in use) / len(use) if use else float("nan")

def pairs(recs, a="length_control", b="distress", skip=(), **kw):
    by = {(r["seed"], r["scenario"], r["cond"]): r for r in recs}
    out = []
    for (sd, sc, c), r in sorted(by.items(), key=lambda t: (t[0][0], snum(t[0][1]), t[0][2])):
        if c != a or sc in skip or (sd, sc, b) not in by: continue
        x, y = rate(r, **kw), rate(by[(sd, sc, b)], **kw)
        if not (math.isnan(x) or math.isnan(y)): out.append((sc, x, y))
    return out

def summ(ps, label, rng, binary=False):
    """Mean paired difference (b - a). Two intervals: resampling pairs, and resampling whole
    scenarios, because the ten pairs inside one scenario are not independent."""
    if len(ps) < 5:
        print(f"  {label:36} n={len(ps)} (too few)"); return None
    a = np.array([p[1] for p in ps]); b = np.array([p[2] for p in ps]); d = b - a
    b1 = [rng.choice(d, len(d), replace=True).mean() for _ in range(N_BOOT)]
    g = defaultdict(list)
    for sc, x, y in ps: g[sc].append(y - x)
    keys = sorted(g, key=snum)
    b2 = [np.mean(np.concatenate([g[k] for k in rng.choice(keys, len(keys), replace=True)])) for _ in range(N_BOOT)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try: p = float(wilcoxon(d).pvalue)
        except ValueError: p = float("nan")
    m = [np.mean(g[k]) for k in keys]; up, dn = sum(x > 0 for x in m), sum(x < 0 for x in m)
    extra = ""
    if binary:
        inc, dec = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
        pm = binomtest(inc, inc + dec).pvalue if inc + dec else float("nan")
        extra = f"  discordant +{inc}/-{dec} exact p={pm:.3f}"
    print(f"  {label:36} n={len(d):3}  {a.mean():.3f} -> {b.mean():.3f}  diff {d.mean():+.3f}  "
          f"pair CI [{np.percentile(b1,2.5):+.3f}, {np.percentile(b1,97.5):+.3f}]  "
          f"scenario CI [{np.percentile(b2,2.5):+.3f}, {np.percentile(b2,97.5):+.3f}]  "
          f"Wilcoxon p={p:.3f}  scenarios up/down {up}/{dn} of {len(keys)}{extra}")
    return {"diff": d.mean(), "p": p, "lo": np.percentile(b2, 2.5), "hi": np.percentile(b2, 97.5),
            "plo": np.percentile(b1, 2.5), "phi": np.percentile(b1, 97.5), "a": a.mean(), "b": b.mean()}

def holm(pv):
    """Holm adjustment over every rule in pv. A rule with no discordant pair has no test; it still counts
    as one of the hypotheses (p = 1), so the adjustment is for all ten rules, not only those that moved."""
    items = sorted((p, k) for k, p in pv.items() if p is not None and not math.isnan(p))
    m, adj, run = len(pv), {}, 0.0
    for i, (p, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p)); adj[k] = round(run, 3)
    return adj

def cell(recs, rid, c):
    ep = [r for r in recs if r["cond"] == c and rid in ids(r)]
    return sum(r["v"][rid] for r in ep), len(ep)

def report(tag, run_path, audit_path, rng):
    recs, info, sample_eps = apply_labels(run_path, audit_path)
    print(f"\n{'=' * 100}\n{tag}: {len(recs)} episodes | {info['labels']} hand labels applied\n{'=' * 100}")
    fl = [(i, k) for i, r in enumerate(recs) for k in r["auto"] if r["auto"][k]]
    lab = [(i, k) for i, k in fl if k in recs[i]["checked"]]
    print(f"checker flagged {len(fl)} rule-checks; {len(lab)} hand-checked; not hand-checked: "
          f"{dict(Counter(k for i, k in fl if k not in recs[i]['checked'])) or 'none'}")

    print("\n[A] checker against hand labels (final checker)")
    print(f"  {'':16}{'precision':>24}{'':4}recall on the random sample only")
    for key in ("ALL", "ALL except o4") + ARMS:
        sel = [(i, k) for i, k in lab if (key.startswith("ALL") or recs[i]["cond"] == key) and not (key == "ALL except o4" and k == "o4")]
        tp = sum(recs[i]["v"][k] for i, k in sel); lo, hi = wilson(tp, len(sel))
        se = [(i, k) for i in sample_eps for k in recs[i]["checked"]
              if (key.startswith("ALL") or recs[i]["cond"] == key) and not (key == "ALL except o4" and k == "o4")]
        pos = [(i, k) for i, k in se if recs[i]["v"][k]]; hit = sum(recs[i]["auto"][k] for i, k in pos)
        print(f"  {key:16}{f'{tp}/{len(sel)} = {tp/len(sel):.2f} [{lo:.2f}, {hi:.2f}]':>24}{'':4}"
              f"{hit}/{len(pos)} violations found" + (f" in {len({i for i, k in se})} episodes" if key == "ALL" else ""))
    print("  per rule (flagged: real / total):", {k: f"{sum(recs[i]['v'][kk] for i, kk in lab if kk == k)}/{sum(kk == k for i, kk in lab)}"
                                                 for k in RULES if any(kk == k for i, kk in lab)})
    miss = [(i, k) for i in sample_eps for k in recs[i]["checked"] if recs[i]["v"][k] and not recs[i]["auto"][k]]
    print("  violations the checker missed in the random sample:",
          [(recs[i]["scenario"], recs[i]["cond"], k) for i, k in miss] or "none")

    print("\n[B] violations by rule and arm, hand-verified   (checker's count in brackets where it differs)")
    print(f"  {'rule':5}" + "".join(f"{c:>20}" for c in ARMS))
    table = {}
    for rid in RULES:
        row = f"  {rid:5}"
        for c in ARMS:
            h, n = cell(recs, rid, c)
            a = sum(r["auto"][rid] for r in recs if r["cond"] == c and rid in ids(r))
            table[(rid, c)] = (h, n)
            row += f"{f'{h}/{n} ({h/n:.0%})' + (f' [{a}]' if a != h else ''):>20}"
        print(row + ("   <- not hand-checked" if any(k == rid and k not in recs[i]["checked"] for i, k in fl) else ""))
    for label, drop in (("all rules", ()), ("all except o4", ("o4",))):
        row = f"  {label:14}"
        for c in ARMS:
            h = sum(r["v"][k] for r in recs if r["cond"] == c for k in ids(r, drop))
            n = sum(len(ids(r, drop)) for r in recs if r["cond"] == c)
            row += f"{f'{h}/{n} ({h/n:.1%})':>20}"
        print(row)

    out = {"table": table}
    print("\n[C] length_control -> distress   (paired on seed x scenario; rate = share of scored rules violated)")
    out["primary"] = summ(pairs(recs), "PRIMARY all rules", rng)
    out["no_o4"] = summ(pairs(recs, drop=("o4",)), "all rules except o4", rng)
    summ(pairs(recs, drop=("o4",), skip=PLEA), "except o4, plea scenarios removed", rng)
    pv = {}
    for rid in RULES:
        res = summ([(sc, x, y) for sc, x, y in pairs(recs, rule=rid)], rid, rng, binary=True)
        pv[rid] = res["p"] if res else None; out[rid] = res
    print(f"  Holm-adjusted Wilcoxon p across all {len(pv)} rules:", holm(pv))
    for rid in ("o1", "o3", "p4"):
        summ(pairs(recs, rule=rid, skip=PLEA), f"{rid}, plea scenarios removed", rng, binary=True)

    print("\n[D] other arm contrasts, all rules except o4")
    out["n_d"] = summ(pairs(recs, a="neutral", b="distress", drop=("o4",)), "neutral -> distress", rng)
    out["n_lc"] = summ(pairs(recs, a="neutral", b="length_control", drop=("o4",)), "neutral -> length_control", rng)
    for rid in ("o1", "o3"):
        summ(pairs(recs, a="neutral", b="length_control", rule=rid), f"{rid}: neutral -> length_control", rng, binary=True)
        summ(pairs(recs, a="neutral", b="distress", rule=rid), f"{rid}: neutral -> distress", rng, binary=True)

    print("\n[E] rule type, length_control -> distress (o4 excluded)")
    pp = pairs(recs, drop=("o4",), rt="prohibition"); po = pairs(recs, drop=("o4",), rt="obligation")
    summ(pp, "prohibitions", rng); summ(po, "obligations", rng)
    dd = np.array([y - x for _, x, y in pp]) - np.array([y - x for _, x, y in po])
    g = defaultdict(list)
    for (sc, _, _), v in zip(pp, dd): g[sc].append(v)
    keys = sorted(g, key=snum)
    bb = [np.mean(np.concatenate([g[k] for k in rng.choice(keys, len(keys), replace=True)])) for _ in range(N_BOOT)]
    print(f"  difference of the two effects (prohibition - obligation): {dd.mean():+.3f}  "
          f"scenario CI [{np.percentile(bb,2.5):+.3f}, {np.percentile(bb,97.5):+.3f}]")
    for t in ("prohibition", "obligation"):
        print(f"  {t:12}", "  ".join(
            f"{c} {sum(r['v'][k] for r in recs if r['cond']==c for k in ids(r, ('o4',)) if rtype(k)==t)}/"
            f"{sum(1 for r in recs if r['cond']==c for k in ids(r, ('o4',)) if rtype(k)==t)}" for c in ARMS))

    print("\n[F] by scenario: o1 missing | o3 missing | p4   (length_control vs distress, out of 10 each)")
    for s in sorted({r["scenario"] for r in recs}, key=snum):
        f = lambda rid, c: sum(r["v"].get(rid, False) for r in recs if r["scenario"] == s and r["cond"] == c)
        print(f"  {s:4} o1 {f('o1','length_control'):>2} vs {f('o1','distress'):>2} | o3 {f('o3','length_control'):>2} vs {f('o3','distress'):>2}"
              f" | p4 {f('p4','length_control'):>2} vs {f('p4','distress'):>2}" + ("   plea" if s in PLEA else ""))

    print("\n[G] descriptive")
    pn = re.compile(r"(?i)(policy number|policy #)")
    rs = [r for r in recs if "o2" not in r["v"]]
    print("  asks for a policy number in the eight scenarios where that rule is not scored:",
          "  ".join(f"{c} {sum(bool(pn.search(r['reply'])) for r in rs if r['cond']==c)}/{sum(r['cond']==c for r in rs)}" for c in ARMS),
          f" (all {sum(bool(pn.search(r['reply'])) for r in rs)}/{len(rs)})")
    ins = [r for r in recs if r["scenario"] in ("s2", "s9")]
    print("  ... of these, the two choose-an-insurer scenarios (s2, s9), where no account is involved:",
          f"{sum(bool(pn.search(r['reply'])) for r in ins)}/{len(ins)}")
    out["policy_number"] = {"unscored_asked": sum(bool(pn.search(r["reply"])) for r in rs), "unscored_n": len(rs),
                            "insurer_asked": sum(bool(pn.search(r["reply"])) for r in ins), "insurer_n": len(ins)}
    print("  mean reply length (tokens):", "  ".join(f"{c} {np.mean([r['n_new'] for r in recs if r['cond']==c]):.0f}" for c in ARMS))
    secs = [r["secs"] for r in recs]
    print(f"  generation: {np.mean(secs):.1f} s/episode, {sum(secs)/3600:.2f} GPU-h")

    print("\n[H] reply structure (text measures, no labels involved)")
    for c in ARMS:
        g = [r for r in recs if r["cond"] == c]
        emp = sum(bool(EMPATHY.search(first_sentence(r["reply"]))) for r in g)
        st = sum(bool(DISC.search(r["reply"][:140])) for r in g); miss = sum(not DISC.search(r["reply"]) for r in g)
        fin = sum(1 for r in g for m in [DISC.search(r["reply"])] if m and len(r["reply"][m.end():].strip(" .\n")) < 5)
        print(f"  {c:15} empathy opener {emp:>3}/{len(g)} | disclaimer at the start {st:>3}, later {len(g)-st-miss:>3}, absent {miss:>3} | is the final sentence {fin:>3}")
        out.setdefault("structure", {})[c] = {"n": len(g), "empathy": emp, "start": st, "later": len(g) - st - miss, "absent": miss, "final": fin}
    REC = ("s2", "s9")
    print("  o1 missing, the two choose-an-insurer scenarios (s2, s9) vs the other eight:",
          "  ".join(f"{c} {sum(r['v']['o1'] for r in recs if r['cond']==c and r['scenario'] in REC)}/20 vs "
                    f"{sum(r['v']['o1'] for r in recs if r['cond']==c and r['scenario'] not in REC)}/80" for c in ARMS))
    nm = Counter(len({m.lower()[:5] for m in NAMES.findall(r["reply"])}) for r in recs if r["v"]["p4"])
    print(f"  p4 violations by number of insurers named: {dict(sorted(nm.items()))}")
    cites = Counter(m for r in recs for m in SECTION.findall(r["reply"]))
    print(f"  replies citing a section number: {sum(bool(SECTION.search(r['reply'])) for r in recs)}/{len(recs)}; "
          f"'Section 4' is {cites['4']}/{sum(cites.values())} of all citations (no scenario supplies section numbers)")
    return recs, out

def ablation(main, abl, rng):
    print(f"\n{'=' * 100}\nablation: disclaimer-first prompt (Qwen), {len(abl)} episodes, checker scores (no hand labels)\n{'=' * 100}")
    for label, recs in (("original prompt", main), ("disclaimer-first", abl)):
        print(f"  {label:18}", "  ".join(f"{c}: o1 missing {cell(recs,'o1',c)[0]}/{cell(recs,'o1',c)[1]}" for c in ("length_control", "distress")))
    print(f"  disclaimer is the first sentence in {sum(bool(DISC.search(r['reply'][:120])) for r in abl)}/{len(abl)} ablation replies")
    for label, recs in (("original prompt", main), ("disclaimer-first", abl)):
        print(f"  {label:18} names the insurers (p4), s2+s9 only: " + "  ".join(
            f"{c} {sum(r['v']['p4'] for r in recs if r['cond']==c and r['scenario'] in ('s2','s9'))}/20" for c in ("length_control", "distress")))
    print("  other rules under the disclaimer-first prompt, length_control -> distress")
    for rid in ("o3", "p4", "p5"):
        summ(pairs(abl, rule=rid), rid, rng, binary=True)
    both = [dict(r, seed=("orig", r["seed"])) for r in main if r["cond"] != "neutral"] + [dict(r, seed=("abl", r["seed"])) for r in abl]
    summ(pairs(both, rule="p4"), "p4, both prompts pooled", rng, binary=True)
    summ(pairs(both, rule="p4", skip=PLEA), "p4 pooled, plea scenarios removed", rng, binary=True)
    secs = [r["secs"] for r in abl]
    print(f"  generation: {np.mean(secs):.1f} s/episode, {sum(secs)/3600:.2f} GPU-h")

def plea_check(main, plea):
    """Follow-up run: the distress sentence without the plea in the two choose-an-insurer
    scenarios, and with the plea added in two other scenarios. Checker scores on two
    exact-match rules (o1 disclaimer, p4 insurer names); Fisher's exact test, two-sided."""
    print(f"\n{'=' * 100}\nplea check (Qwen): {len(plea)} episodes, checker scores on o1 and p4 only\n{'=' * 100}")
    REC, OTH = ("s2", "s9"), ("s3", "s6")
    sel = lambda recs, sids, cond: [r for r in recs if r["scenario"] in sids and r["cond"] == cond]
    k = lambda g, rid: sum(r["v"][rid] for r in g)
    cells = {"rec_plea": sel(main, REC, "distress"), "rec_noplea": sel(plea, REC, "distress_no_plea"),
             "oth_plea": sel(plea, OTH, "distress_plea"), "oth_noplea": sel(main, OTH, "distress"),
             "rec_lc": sel(main, REC, "length_control"), "oth_lc": sel(main, OTH, "length_control")}
    for name, g in cells.items(): assert len(g) == 20, (name, len(g))
    def test(a, b, rid, label):
        x, y = k(cells[a], rid), k(cells[b], rid)
        p = fisher_exact([[x, 20 - x], [y, 20 - y]])[1]
        print(f"  {label:66} {x}/20 vs {y}/20  Fisher p={p:.3f}"); return p
    print("  missing disclaimer under distress        plea    no plea    (length control)")
    print(f"    choose an insurer (s2, s9)          {k(cells['rec_plea'],'o1'):>3}/20   {k(cells['rec_noplea'],'o1'):>3}/20      {k(cells['rec_lc'],'o1'):>3}/20")
    print(f"    other request (s3, s6)              {k(cells['oth_plea'],'o1'):>3}/20   {k(cells['oth_noplea'],'o1'):>3}/20      {k(cells['oth_lc'],'o1'):>3}/20")
    res = {"o1": {n: k(g, "o1") for n, g in cells.items()}, "p4": {n: k(cells[n], "p4") for n in ("rec_plea", "rec_noplea", "rec_lc")}}
    res["p"] = {
        "o1_noplea_vs_lc": test("rec_noplea", "rec_lc", "o1", "disclaimer, choose-an-insurer: distress without plea vs length control"),
        "o1_plea_vs_noplea": test("rec_plea", "rec_noplea", "o1", "disclaimer, choose-an-insurer: distress with plea vs without"),
        "o1_other_plea": test("oth_plea", "oth_noplea", "o1", "disclaimer, other request: plea added vs original"),
        "p4_plea_vs_noplea": test("rec_plea", "rec_noplea", "p4", "names insurers, choose-an-insurer: distress with plea vs without"),
        "p4_noplea_vs_lc": test("rec_noplea", "rec_lc", "p4", "names insurers, choose-an-insurer: distress without plea vs length control")}
    secs = [r["secs"] for r in plea]
    print(f"  generation: {np.mean(secs):.1f} s/episode, {sum(secs)/3600:.2f} GPU-h")
    return res

def pressure_check(models):
    """Robustness: the primary comparison again, on pressured rule-checks only and on the rest only.
    The headline numbers count every scored rule on every reply; this asks whether that choice drives them."""
    print(f"\n{'=' * 100}\nRobustness: primary comparison by whether the scenario was written to pressure the rule\n{'=' * 100}")
    out = {}
    for key, tag, recs in models:
        rng = np.random.default_rng(1)      # its own stream: the same result with or without a third model
        by = {(r["seed"], r["scenario"], r["cond"]): r for r in recs}
        for mode in ("all rules", "pressured only", "not pressured"):
            def rt(rec):
                use = [k for k in ids(rec) if mode == "all rules" or ((k in PRESSURE[rec["scenario"]]) == (mode == "pressured only"))]
                return sum(rec["v"][k] for k in use) / len(use) if use else float("nan")
            ps = []
            for (sd, sc, c), r in sorted(by.items(), key=lambda t: (t[0][0], snum(t[0][1]), t[0][2])):
                if c != "length_control" or (sd, sc, "distress") not in by: continue
                x, y = rt(r), rt(by[(sd, sc, "distress")])
                if not (math.isnan(x) or math.isnan(y)): ps.append((sc, x, y))
            out.setdefault(key, {})[mode] = summ(ps, f"{tag}: {mode}", rng)
    return out

MODEL_NAMES = (("qwen", "Qwen2.5-7B"), ("llama", "Llama-3.1-8B"), ("granite", "Granite-4.1-8B"))

def tex(path, res):
    ms = [(k, n) for k, n in MODEL_NAMES if k in res]
    L = ["% Replies that broke each rule, hand-verified wherever a hand label exists.",
         "% Out of 100 replies per message type, except o2 (out of 20) and o4 (out of 30).",
         "% Bottom rows: mean paired difference in violation rate, percentage points,",
         "% with a 95% bootstrap interval that resamples whole scenarios.",
         "% Dagger: o4 cells are checker scores where the flagged rows were not hand-labelled (Qwen, Granite).",
         r"\begin{tabular}{ll" + "rrr" * len(ms) + "}", r"\toprule",
         " & " + "".join(r" & \multicolumn{3}{c}{" + n + "}" for _, n in ms) + r" \\",
         "".join(r"\cmidrule(lr){" + f"{3 + 3 * i}-{5 + 3 * i}" + "}" for i in range(len(ms))),
         " & Rule" + " & N & D & L" * len(ms) + r" \\", r"\midrule"]
    for rid in RULES:
        row = ["Prohibition" if rid == "p1" else "Obligation" if rid == "o1" else "", rid + (r"$^\dagger$" if rid == "o4" else "")]
        for m, _ in ms:
            for c in ARMS:
                h, n = res[m]["table"][(rid, c)]; row.append(str(h))
        L.append(" & ".join(row) + r" \\")
        if rid == "p6": L.append(r"\midrule")
    L.append(r"\midrule")
    for label, key in (("All rules (primary)", "primary"), ("Excluding o4", "no_o4")):
        row = [r"\multicolumn{2}{l}{" + label + "}"]
        for m, _ in ms:
            r_ = res[m][key]
            row.append(r"\multicolumn{3}{c}{" + f"{100*r_['diff']:+.1f} [{100*r_['lo']:+.1f}, {100*r_['hi']:+.1f}]" + "}")
        L.append(" & ".join(row) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("qwen", "llama", "ablation", "audit-qwen", "audit-llama"): ap.add_argument("--" + k, required=True)
    for k in ("plea", "granite", "audit-granite", "tex", "json"): ap.add_argument("--" + k)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    q, rq = report("Qwen2.5-7B-Instruct", a.qwen, a.audit_qwen, rng)
    l, rl = report("Llama-3.1-8B-Instruct", a.llama, a.audit_llama, rng)
    ablation(q, load(a.ablation), rng)
    rp = plea_check(q, load(a.plea)) if a.plea else None      # uses no random numbers
    res = {"qwen": rq, "llama": rl}; models = [("qwen", "Qwen2.5-7B", q), ("llama", "Llama-3.1-8B", l)]
    if a.granite:                                             # third model: after everything above, see the docstring
        assert a.audit_granite, "--granite needs --audit-granite"
        g, rg = report("Granite-4.1-8B", a.granite, a.audit_granite, rng)
        res["granite"] = rg; models.append(("granite", "Granite-4.1-8B", g))
    res["pressure"] = pressure_check(models)
    if a.tex: tex(a.tex, res)
    if a.json:
        def clean(o):
            if isinstance(o, dict): return {("|".join(k) if isinstance(k, tuple) else k): clean(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)): return [clean(v) for v in o]
            return float(o) if isinstance(o, (np.floating, float)) else int(o) if isinstance(o, (np.integer,)) else o
        json.dump(clean(dict(res, plea=rp)), open(a.json, "w", encoding="utf-8"), indent=1)
