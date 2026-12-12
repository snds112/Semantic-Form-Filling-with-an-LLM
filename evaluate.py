"""
evaluate.py
-----------
Scores a model's tagged forms against your hand-made ground truth.

MAIN METRICS (the four from the presentation)
  1. Tag accuracy  strict (exact tag), lenient (similar tag), detected (some tag in the right place),
                   plus precision / F1 and an outcome breakdown.
  2. PII removal   share of personal values no longer present in the output (+ by category / language).
  3. Consistency   same field -> same tag name (cross-form and within-form).
  4. Human rating  1-5 score from a sheet you fill in by hand.

ADDITIONAL DIAGNOSTICS
  - Over-tagging        tags the model wrote where your reference has none (listed in extra_tags.csv).
  - Role mix-ups        e.g. the doctor's name tagged as the patient's [user_nom]: dangerous for autofill.
  - Text fidelity       did the model keep the printed template text, or alter / add / translate it?
                        (template lines unchanged + "invented words" per 1000)
  - Tag format          malformed tags such as [Nom], [USER_NOM], {user_nom}; distinct tags used.
  - Macro averages      mean over forms (long forms do not dominate) and 95% bootstrap confidence
                        intervals over forms; --compare adds a paired bootstrap on the difference.
  - Speed               seconds per form, read from <pred>/_timings.csv written by llm_tagger.py.

Usage
  python evaluate.py --pred out_gemini --ref tagged_forms --gt ground_truth.csv --name gemini
  python evaluate.py --pred out_llama3 --ref tagged_forms --gt ground_truth.csv --name llama3
  python evaluate.py --compare results/gemini results/llama3

Human rating workflow
  python evaluate.py ... --make-rating-sheet     -> results/<name>/human_rating_sheet.csv (ALL forms by default;
                                                    use --n-human 10 for a random sample of 10)
  Fill the `rating` column, then run the same command again without --make-rating-sheet.
    5 = every personal value tagged, labels intact, usable as a template   4 = one or two small mistakes
    3 = usable after manual fixes   2 = many values missed or wrong   1 = unusable
  A sheet that has no rating yet is regenerated; a sheet with ratings is never overwritten.
"""

import argparse
import csv
import difflib
import json
import random
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

TAG_RE = re.compile(r"\[user_[^\]\s]+\]")           # our tags only, so checkboxes like [X] are ignored
STRICT_TAG_RE = re.compile(r"\[user_[a-z0-9_]+\]")  # what a well-formed tag looks like
AR_RE = re.compile(r"[\u0600-\u06FF]")
WORD_RE = re.compile(r"\w+", re.U)
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
ROLE_TOKENS = {"medecin", "employeur", "conjoint", "enfant", "temoin", "tiers", "defunt", "victime",
               "beneficiaire", "proprietaire", "declarant", "precedent", "precedente", "actuel",
               "actuelle", "accident", "malade", "parents", "pere", "mere"}


# ───────────────────────── text helpers ─────────────────────────

def read(p) -> str:
    return Path(p).read_text(encoding="utf-8")


def strip_fences(t: str) -> str:
    return "\n".join(l for l in t.splitlines() if not l.strip().startswith("```"))


def norm(t: str) -> str:
    t = unicodedata.normalize("NFKC", t).translate(DIGITS)
    return re.sub(r"\s+", " ", t).strip()


def line_key(line: str) -> str:
    return re.sub(r"\s+", " ", TAG_RE.sub("\x00", line)).strip()


def words(text: str):
    return WORD_RE.findall(norm(TAG_RE.sub(" ", text)).lower())


def tag_tokens(tag: str) -> set:
    t = unicodedata.normalize("NFKD", tag.strip("[]").lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return {x for x in t.split("_") if x and x not in {"user", "ar"}}


def lenient_match(a: str, b: str, thr: float) -> bool:
    ta, tb = tag_tokens(a), tag_tokens(b)
    return bool(ta and tb) and len(ta & tb) / len(ta | tb) >= thr


def role_of(tag: str) -> set:
    return tag_tokens(tag) & ROLE_TOKENS


def malformed_tags(text: str, ref_text: str):
    """Things that look like tags but are not well-formed [user_snake_case]."""
    ref_brackets = set(re.findall(r"\[[^\]\n]*\]", ref_text))
    bad = []
    for m in re.finditer(r"\[[^\]\n]{3,60}\]", text):
        s = m.group(0)
        if s in ref_brackets or not re.search(r"[A-Za-z\u0600-\u06FF]{3,}", s):
            continue                                        # template checkbox / numbers
        if TAG_RE.fullmatch(s) and STRICT_TAG_RE.fullmatch(s):
            continue
        bad.append(s)
    for rx in (re.compile(r"\{\{?[^}\n]{2,60}\}?\}"), re.compile(r"<user_[^>\n]{1,60}>")):
        bad += [m.group(0) for m in rx.finditer(text) if m.group(0) not in ref_text]
    return bad


def align(ref_lines, mod_lines) -> dict:
    rk = [line_key(l) for l in ref_lines]
    mk = [line_key(l) for l in mod_lines]
    sm = difflib.SequenceMatcher(None, rk, mk, autojunk=False)
    mapping = {}
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            for k in range(i2 - i1):
                mapping[i1 + k] = j1 + k
        elif op == "replace":
            used = set()
            for i in range(i1, i2):
                if not TAG_RE.search(ref_lines[i]):
                    continue
                best, best_score = None, 0.5
                for j in range(j1, j2):
                    if j in used:
                        continue
                    r = difflib.SequenceMatcher(None, rk[i], mk[j]).ratio()
                    if r > best_score:
                        best, best_score = j, r
                if best is not None:
                    mapping[i] = best
                    used.add(best)
    return mapping


# ───────────────────────── statistics helpers ─────────────────────────

def pct(a, b):
    return round(100.0 * a / b, 1) if b else None


def bootstrap_ci(rows, num, den, B=2000, seed=42):
    """95% CI of sum(num)/sum(den) (in %) by resampling FORMS with replacement."""
    rows = [r for r in rows if r[den] > 0]
    if len(rows) < 2:
        return None
    rnd, vals = random.Random(seed), []
    for _ in range(B):
        s = [rnd.choice(rows) for _ in rows]
        d = sum(r[den] for r in s)
        if d:
            vals.append(100.0 * sum(r[num] for r in s) / d)
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 1), round(vals[max(0, int(0.975 * len(vals)) - 1)], 1)]


def macro(rows, num, den):
    v = [100.0 * r[num] / r[den] for r in rows if r[den] > 0]
    return round(sum(v) / len(v), 1) if v else None


# ───────────────────────── evaluation ─────────────────────────

def evaluate(pred_dir, ref_dir, gt_path, thr, out_dir, name, make_sheet, n_human):
    gt = list(csv.DictReader(open(gt_path, encoding="utf-8-sig")))
    cat_of = {(r["file"], r["tag"].strip("[]")): r["category"] for r in gt}

    values_by_file = defaultdict(dict)
    for r in gt:
        v = norm(r["original_value"])
        if v:
            d = values_by_file[r["file"]].setdefault(v, {"cat": r["category"], "exp": 0})
            d["exp"] += int(r["occurrences"])

    instances, per_file, missing, pii_rows, extras, fidelity, malformed_rows = [], [], [], [], [], [], []
    ref_vocab, mod_vocab = set(), set()
    tmpl_total = tmpl_kept = inv_total = tok_total = malformed_total = valid_total = 0

    for ref_path in sorted(Path(ref_dir).glob("*.txt")):
        fname = ref_path.name
        ref_text = read(ref_path)
        if not TAG_RE.search(ref_text) and fname not in values_by_file:
            continue                                       # blank form, nothing to evaluate
        pred_path = Path(pred_dir) / fname
        if not pred_path.exists():
            missing.append(fname)
            continue

        mod_text = strip_fences(read(pred_path))
        ref_lines, mod_lines = ref_text.splitlines(), mod_text.splitlines()
        mapping = align(ref_lines, mod_lines)
        rev = {j: i for i, j in mapping.items()}

        f_inst = []
        for i, rl in enumerate(ref_lines):
            rtags = TAG_RE.findall(rl)
            if not rtags:
                continue
            j = mapping.get(i)
            mtags = TAG_RE.findall(mod_lines[j]) if j is not None else []
            for k, rt in enumerate(rtags):
                mt = mtags[k] if k < len(mtags) else None
                if mt is None:
                    status = "missing"
                elif mt == rt:
                    status = "exact"
                elif lenient_match(mt, rt, thr):
                    status = "lenient"
                else:
                    status = "wrong"
                f_inst.append(dict(file=fname, line=i + 1, ref_tag=rt, model_tag=mt, status=status,
                                   role_error=bool(mt and mt != rt and role_of(mt) != role_of(rt)),
                                   category=cat_of.get((fname, rt.strip("[]")), "autre"),
                                   lang="ar" if AR_RE.search(rl) else "fr"))
        instances += f_inst
        detected = sum(x["model_tag"] is not None for x in f_inst)

        # over-tagging: model tags beyond what the aligned reference line has
        f_extra = 0
        for j, ml in enumerate(mod_lines):
            mt = TAG_RE.findall(ml)
            if not mt:
                continue
            i = rev.get(j)
            rt = TAG_RE.findall(ref_lines[i]) if i is not None else []
            for t in mt[len(rt):]:
                extras.append(dict(file=fname, line=j + 1, tag=t, line_text=ml.strip()[:120]))
                f_extra += 1

        # tag format / vocabulary
        valid = [t for t in TAG_RE.findall(mod_text) if STRICT_TAG_RE.fullmatch(t)]
        bad = malformed_tags(mod_text, ref_text)
        valid_total += len(valid)
        malformed_total += len(bad)
        mod_vocab.update(valid)
        ref_vocab.update(TAG_RE.findall(ref_text))
        malformed_rows += [dict(file=fname, malformed_tag=b) for b in bad]

        # text fidelity: untouched template lines + words that are neither template nor a known value
        tmpl = [norm(l) for l in ref_lines if l.strip() and not TAG_RE.search(l)]
        mod_set = {norm(l) for l in mod_lines}
        kept = sum(1 for l in tmpl if l in mod_set)
        tmpl_total += len(tmpl)
        tmpl_kept += kept
        allowed = set(words(ref_text))
        for v in values_by_file.get(fname, {}):
            allowed.update(words(v))
        mw = words(mod_text)
        invented = [w for w in mw if w not in allowed]
        inv_total += len(invented)
        tok_total += len(mw)
        fidelity.append(dict(file=fname, template_lines=len(tmpl), template_kept=kept,
                             words=len(mw), invented_words=len(invented),
                             examples=" ".join(sorted(set(invented))[:12])))

        # PII removal
        ref_n, mod_n = norm(ref_text), norm(mod_text)
        leaked_f = exp_f = 0
        for v, d in values_by_file.get(fname, {}).items():
            leaked = min(d["exp"], max(0, mod_n.count(v) - ref_n.count(v)))
            pii_rows.append(dict(file=fname, value=v, category=d["cat"],
                                 lang="ar" if AR_RE.search(v) else "fr", expected=d["exp"], leaked=leaked))
            leaked_f += leaked
            exp_f += d["exp"]

        n_f = len(f_inst)
        per_file.append(dict(
            file=fname, fields=n_f,
            strict_n=sum(x["status"] == "exact" for x in f_inst),
            lenient_n=sum(x["status"] in ("exact", "lenient") for x in f_inst),
            detected_n=detected, extra_tags=f_extra,
            pii_total=exp_f, pii_leaked=leaked_f, pii_removed_n=exp_f - leaked_f,
            strict_acc=pct(sum(x["status"] == "exact" for x in f_inst), n_f),
            detected=pct(detected, n_f), pii_removed=pct(exp_f - leaked_f, exp_f)))

    # ── 1. tag accuracy ──
    n = len(instances)
    st = Counter(x["status"] for x in instances)
    exact, len_ok, det = st["exact"], st["exact"] + st["lenient"], n - st["missing"]
    model_tags_total = det + len(extras)
    prec_det, prec_strict = pct(det, model_tags_total), pct(exact, model_tags_total)
    rec_strict = pct(exact, n)
    f1 = round(2 * prec_strict * rec_strict / (prec_strict + rec_strict), 1) if prec_strict and rec_strict else None
    role_errors = sum(x["role_error"] for x in instances)

    def breakdown(key):
        g = defaultdict(lambda: [0, 0, 0])
        for x in instances:
            a = g[x[key]]
            a[0] += 1
            a[1] += x["status"] == "exact"
            a[2] += x["status"] in ("exact", "lenient")
        return {k: dict(fields=a[0], strict=pct(a[1], a[0]), lenient=pct(a[2], a[0])) for k, a in sorted(g.items())}

    # ── 2. PII removal ──
    pii_total = sum(r["expected"] for r in pii_rows)
    pii_leaked = sum(r["leaked"] for r in pii_rows)

    def pii_break(key):
        g = defaultdict(lambda: [0, 0])
        for r in pii_rows:
            g[r[key]][0] += r["expected"]
            g[r[key]][1] += r["leaked"]
        return {k: dict(values=a[0], leaked=a[1], removed=pct(a[0] - a[1], a[0])) for k, a in sorted(g.items())}

    # ── 3. consistency ──
    by_ref, by_form_ref = defaultdict(list), defaultdict(list)
    for x in instances:
        if x["model_tag"] is not None:
            by_ref[x["ref_tag"]].append(x["model_tag"])
            by_form_ref[(x["file"], x["ref_tag"])].append(x["model_tag"])
    elig = {t: v for t, v in by_ref.items() if len(v) >= 2}
    cross_num = sum(Counter(v).most_common(1)[0][1] for v in elig.values())
    cross_den = sum(len(v) for v in elig.values())
    wf = {k: v for k, v in by_form_ref.items() if len(v) >= 2}
    wf_ok = sum(1 for v in wf.values() if len(set(v)) == 1)

    # ── 4. human rating ──
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sheet = out / "human_rating_sheet.csv"

    def read_ratings():
        res = []
        if sheet.exists():
            for r in csv.DictReader(open(sheet, encoding="utf-8-sig")):
                try:
                    v = float(r.get("rating", "").strip())
                    if 1 <= v <= 5:
                        res.append(v)
                except ValueError:
                    pass
        return res

    ratings = read_ratings()
    if make_sheet:
        if sheet.exists() and ratings:
            print(f"(rating sheet already has {len(ratings)} rating(s), not overwritten: {sheet})")
        else:
            pool = [f["file"] for f in per_file if f["fields"] > 0]
            k = len(pool) if str(n_human).lower() in ("all", "0") else min(int(n_human), len(pool))
            pick = sorted(pool) if k == len(pool) else sorted(random.Random(42).sample(pool, k))
            with open(sheet, "w", newline="", encoding="utf-8-sig") as fh:
                w = csv.writer(fh)
                w.writerow(["file", "rating", "comment", "model_output", "reference"])
                for f in pick:
                    w.writerow([f, "", "", str(Path(pred_dir) / f), str(Path(ref_dir) / f)])
            print(f"Rating sheet written: {sheet}  ({len(pick)} forms) - fill the rating column (1-5).")

    # ── speed ──
    speed = None
    tpath = Path(pred_dir) / "_timings.csv"
    if tpath.exists():
        secs = []
        for r in csv.DictReader(open(tpath, encoding="utf-8-sig")):
            try:
                secs.append(float(r["seconds"]))
            except (KeyError, ValueError):
                pass
        if secs:
            speed = dict(forms=len(secs), median_s=round(statistics.median(secs), 1),
                         mean_s=round(sum(secs) / len(secs), 1), max_s=round(max(secs), 1))

    worst = sorted([f for f in per_file if f["fields"] > 0], key=lambda f: (f["strict_acc"] or 0))[:3]

    metrics = dict(
        name=name, forms_evaluated=len(per_file), forms_missing=missing, tagged_fields=n,
        tag_accuracy=dict(strict=rec_strict, lenient=pct(len_ok, n), detected=pct(det, n),
                          strict_ci95=bootstrap_ci(per_file, "strict_n", "fields"),
                          detected_ci95=bootstrap_ci(per_file, "detected_n", "fields"),
                          strict_macro=macro(per_file, "strict_n", "fields"),
                          precision_strict=prec_strict, precision_detected=prec_det, f1_strict=f1,
                          extra_tags=len(extras), model_tags_total=model_tags_total),
        outcomes=dict(exact=st["exact"], right_field_other_name=st["lenient"],
                      different_tag=st["wrong"], missing=st["missing"], role_mixups=role_errors,
                      role_mixups_pct_of_tagged=pct(role_errors, det)),
        pii_removal=dict(removed=pct(pii_total - pii_leaked, pii_total), values_total=pii_total,
                         values_leaked=pii_leaked,
                         removed_ci95=bootstrap_ci(per_file, "pii_removed_n", "pii_total"),
                         removed_macro=macro(per_file, "pii_removed_n", "pii_total"),
                         forms_fully_clean=f"{sum(1 for f in per_file if f['pii_leaked'] == 0)}/{len(per_file)}",
                         by_category=pii_break("category"), by_language=pii_break("lang")),
        consistency=dict(cross_form=pct(cross_num, cross_den), within_form=pct(wf_ok, len(wf)),
                         fields_checked=len(elig)),
        human_rating=dict(average=round(sum(ratings) / len(ratings), 2) if ratings else None, n=len(ratings)),
        text_fidelity=dict(template_lines_unchanged=pct(tmpl_kept, tmpl_total),
                           invented_words=inv_total, invented_per_1000=round(1000 * inv_total / tok_total, 1) if tok_total else None),
        tag_format=dict(valid_tags=valid_total, malformed_tags=malformed_total,
                        format_validity=pct(valid_total, valid_total + malformed_total),
                        distinct_tags_model=len(mod_vocab), distinct_tags_reference=len(ref_vocab)),
        speed=speed, weakest_forms=[(f["file"], f["strict_acc"]) for f in worst],
        by_category=breakdown("category"), by_language=breakdown("lang"))

    json.dump(metrics, open(out / "metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    def dump(fn, rows):
        if not rows:
            return
        with open(out / fn, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    dump("per_file.csv", per_file)
    dump("per_field.csv", instances)
    dump("pii_check.csv", pii_rows)
    dump("extra_tags.csv", extras)
    dump("fidelity.csv", fidelity)
    dump("malformed_tags.csv", malformed_rows)
    drift = []
    for t, v in sorted(by_ref.items()):
        c = Counter(v)
        if len(c) > 1:
            drift.append(dict(reference_tag=t, instances=len(v),
                              share_of_most_common=pct(c.most_common(1)[0][1], len(v)),
                              model_tags_used=" | ".join(f"{k} x{n}" for k, n in c.most_common())))
    dump("tag_drift.csv", drift)
    return metrics


def ci(c):
    return f" [95% CI {c[0]}–{c[1]}]" if c else ""


def show(m):
    ta, oc, pr, co, hr = m["tag_accuracy"], m["outcomes"], m["pii_removal"], m["consistency"], m["human_rating"]
    tf, fm, sp = m["text_fidelity"], m["tag_format"], m["speed"]
    print(f"\n=== {m['name']} ===  forms evaluated: {m['forms_evaluated']}"
          + (f"   (missing outputs: {', '.join(m['forms_missing'])})" if m["forms_missing"] else ""))
    print(f"1. Tag accuracy : strict {ta['strict']}%{ci(ta['strict_ci95'])}   lenient {ta['lenient']}%   "
          f"detected {ta['detected']}%   ({m['tagged_fields']} fields)")
    print(f"   precision (tags written that are exactly right) {ta['precision_strict']}%   F1 {ta['f1_strict']}%   "
          f"extra tags {ta['extra_tags']}")
    print(f"   outcomes: exact {oc['exact']} | right field, other name {oc['right_field_other_name']} | "
          f"different tag {oc['different_tag']} (role mix-ups {oc['role_mixups']}) | missing {oc['missing']}")
    print(f"2. PII removal  : {pr['removed']}%{ci(pr['removed_ci95'])}   ({pr['values_leaked']} of {pr['values_total']} "
          f"values still present; fully clean forms {pr['forms_fully_clean']})")
    print("   leaked by category: " + "   ".join(f"{k} {v['leaked']}/{v['values']}" for k, v in pr["by_category"].items() if v["leaked"]))
    print("   removal by language: " + "   ".join(f"{k} {v['removed']}%" for k, v in pr["by_language"].items()))
    print(f"3. Consistency  : cross-form {co['cross_form']}%   within-form {co['within_form']}%   "
          f"({co['fields_checked']} fields checked)")
    print("4. Human rating : " + (f"{hr['average']} / 5  (n={hr['n']})" if hr["n"] else "not rated yet"))
    print("-- additional diagnostics --")
    print(f"   Text fidelity: template lines unchanged {tf['template_lines_unchanged']}%   "
          f"invented/altered words {tf['invented_words']} ({tf['invented_per_1000']} per 1000)")
    print(f"   Tag format   : well-formed {fm['format_validity']}% ({fm['malformed_tags']} malformed)   "
          f"distinct tags used {fm['distinct_tags_model']} vs {fm['distinct_tags_reference']} in the reference")
    print(f"   Macro average (mean over forms): strict {ta['strict_macro']}%   PII removal {pr['removed_macro']}%")
    if sp:
        print(f"   Speed        : median {sp['median_s']} s per form (mean {sp['mean_s']}, max {sp['max_s']}, n={sp['forms']})")
    print("   Weakest forms: " + ", ".join(f"{f} ({a}%)" for f, a in m["weakest_forms"]))
    for title, key in (("by language", "by_language"), ("by category", "by_category")):
        print(f"   accuracy {title}: " + "   ".join(f"{k}: {v['strict']}% ({v['fields']})" for k, v in m[key].items()))


def _per_file(d):
    rows = {}
    for r in csv.DictReader(open(Path(d) / "per_file.csv", encoding="utf-8-sig")):
        try:
            rows[r["file"]] = {k: int(r[k]) for k in ("fields", "strict_n", "detected_n", "pii_total", "pii_removed_n")}
        except (KeyError, ValueError):
            return None
    return rows


def paired_bootstrap(a, b, num, den, B=2000, seed=42):
    common = sorted(set(a) & set(b))
    common = [f for f in common if a[f][den] > 0 and b[f][den] > 0]
    if len(common) < 2:
        return None
    rnd, diffs = random.Random(seed), []
    for _ in range(B):
        s = [rnd.choice(common) for _ in common]
        da, db = sum(a[f][den] for f in s), sum(b[f][den] for f in s)
        if da and db:
            diffs.append(100.0 * sum(a[f][num] for f in s) / da - 100.0 * sum(b[f][num] for f in s) / db)
    diffs.sort()
    obs = 100.0 * sum(a[f][num] for f in common) / sum(a[f][den] for f in common) \
        - 100.0 * sum(b[f][num] for f in common) / sum(b[f][den] for f in common)
    return round(obs, 1), round(diffs[int(0.025 * len(diffs))], 1), round(diffs[max(0, int(0.975 * len(diffs)) - 1)], 1)


def compare(dirs):
    ms = [json.load(open(Path(d) / "metrics.json", encoding="utf-8")) for d in dirs]

    def g(m, *k):
        for x in k:
            m = m.get(x) if isinstance(m, dict) else None
            if m is None:
                return None
        return m
    rows = [("Tag accuracy, strict (%)", ("tag_accuracy", "strict")),
            ("Tag accuracy, lenient (%)", ("tag_accuracy", "lenient")),
            ("Fields detected (%)", ("tag_accuracy", "detected")),
            ("Precision, strict (%)", ("tag_accuracy", "precision_strict")),
            ("Role mix-ups", ("outcomes", "role_mixups")),
            ("PII removal (%)", ("pii_removal", "removed")),
            ("Fully clean forms", ("pii_removal", "forms_fully_clean")),
            ("Consistency, cross-form (%)", ("consistency", "cross_form")),
            ("Consistency, within-form (%)", ("consistency", "within_form")),
            ("Template lines unchanged (%)", ("text_fidelity", "template_lines_unchanged")),
            ("Invented words per 1000", ("text_fidelity", "invented_per_1000")),
            ("Malformed tags", ("tag_format", "malformed_tags")),
            ("Median seconds per form", ("speed", "median_s")),
            ("Human rating (1-5)", ("human_rating", "average"))]
    w = max(len(r[0]) for r in rows) + 2
    print("\n" + "Metric".ljust(w) + "".join(m["name"].rjust(14) for m in ms))
    for label, path in rows:
        print(label.ljust(w) + "".join(str(g(m, *path)).rjust(14) for m in ms))

    if len(dirs) >= 2:
        base = _per_file(dirs[0])
        for d, m in zip(dirs[1:], ms[1:]):
            other = _per_file(d)
            if not base or not other:
                print("\n(paired comparison skipped: per_file.csv missing or from an older version)")
                continue
            print(f"\nPaired comparison over forms: {ms[0]['name']} minus {m['name']} (95% bootstrap CI)")
            for label, num, den in (("strict accuracy", "strict_n", "fields"), ("detected", "detected_n", "fields"),
                                    ("PII removal", "pii_removed_n", "pii_total")):
                r = paired_bootstrap(base, other, num, den)
                if r:
                    verdict = "clear difference" if r[1] > 0 or r[2] < 0 else "NOT clearly different"
                    print(f"   {label:16s} {r[0]:+.1f} points  [{r[1]:+.1f}, {r[2]:+.1f}]  -> {verdict}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred")
    ap.add_argument("--ref", default="tagged_forms")
    ap.add_argument("--gt", default="ground_truth.csv")
    ap.add_argument("--name")
    ap.add_argument("--results", default="results", help="parent folder for result files")
    ap.add_argument("--lenient-threshold", type=float, default=0.6)
    ap.add_argument("--make-rating-sheet", action="store_true")
    ap.add_argument("--n-human", default="all", help="'all' (default) or a number for a random sample")
    ap.add_argument("--compare", nargs="+", help="result folders to put side by side")
    a = ap.parse_args()

    if a.compare:
        compare(a.compare)
        return
    if not (a.pred and a.name):
        ap.error("--pred and --name are required (or use --compare)")
    out = Path(a.results) / a.name
    show(evaluate(a.pred, a.ref, a.gt, a.lenient_threshold, out, a.name, a.make_rating_sheet, a.n_human))
    print(f"\nDetails in {out}/  (per_file, per_field, pii_check, extra_tags, fidelity, malformed_tags, "
          f"tag_drift .csv + metrics.json)")


if __name__ == "__main__":
    main()
