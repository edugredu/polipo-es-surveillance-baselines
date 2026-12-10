#!/usr/bin/env python3
"""Train/test split, 5-fold cross-validation folds and development cases for POLIPO-ES.

Decision D24 in docs/annotation_procedure.md. One seeded run assigns every corpus case to
`train` or `test`, a CV fold (train only) and, for 25 train cases, the phase D development set.

Design (see systems/splits/README.md):
- Strata: corrected label x END-only/END+AP x clinical situation (8 strata). Situation comes
  from the hospital reason (`motivo`) for 3y cases, from a crude AP-diagnosis proxy for
  NINGUNO cases with AP, and from the reason for END-only cases. The 8 relabelled cases keep the
  original hospital reason in corpus.csv, so their situation is taken from the adjudication
  register (RELABELLED below).
- Groups: cases with identical normalised END+AP text, or END and AP both >= 0.98 similar, form
  one group and always land on the same side (D11). Groups larger than MAX_TEST_GROUP are kept
  in train: one templated normal END report recurs 45 times and would otherwise weigh one text
  45 times in the test.
- Fixed train: the 15 phase C examples and the guideline's worked-example cases (D11, §3b).
- Test: 20 % of each stratum, drawn from the eligible groups.
- CV: 5 folds over train, stratified by stratum, grouped.
- Development: 25 train cases (3y 10, NINGUNO+AP 9, NINGUNO END-only 6; §3b), not fixed train.

Standard library only; reads report text to compute hashes and the AP proxy, writes and prints
IDs, strata and counts, never report text. Without --write it is a dry run.
Usage: python3 systems/splits/make_splits.py [--write]
"""
import argparse, collections, csv, difflib, hashlib, itertools, pathlib, random, re, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "preannotation"))
from schema_sufficiency_check_v1_6 import extract  # noqa: E402  (crude AP proxy, B0 extractor)

SEED = 20261202
TEST_FRACTION = 0.20
N_FOLDS = 5
MAX_TEST_GROUP = 10
DEV_QUOTA = {"3y": 10, "N_AP": 9, "N_END": 6}
CORPUS = ROOT / "Datos/corpus"
EXAMPLES_15 = ROOT / "preannotation/label_studio_v1_6/examples_15/selection_COORDINATOR_ONLY.csv"
# Case identifiers are not published. The 35 cases kept out of the test set (guideline worked
# examples) and the strata of the 8 relabelled cases are read from private files that are not
# part of this repository (see private/README.md).
PRIVATE = ROOT / "private"
GUIDELINE_CASES = (PRIVATE / "guideline_cases.txt").read_text(encoding="utf-8").split()
RELABELLED = dict(line.split()[:2] for line in (PRIVATE / "relabelled_strata.txt").read_text(encoding="utf-8").splitlines() if line.strip())
OUT = pathlib.Path(__file__).resolve().parent / "splits_v1.csv"


def norm(rid, kind):
    p = CORPUS / kind / f"{rid}-{kind}.txt"
    return re.sub(r"\s+", " ", p.read_text(encoding="utf-8")).strip().lower() if p.exists() else ""


def stratum(r):
    rid, m = r["record_id"], r["motivo"].upper()
    if rid in RELABELLED:
        return RELABELLED[rid]
    if r["label"] == "3 AÑOS":
        three = bool(re.search(r"\b([3-9]|MAS DE 3)\s+(ADENOMA|LESION)", m))
        big = bool(re.search(r"\d+\s*(MM|CM)", m))
        hist = bool(re.search(r"VELLOS|ALTO GRADO|SERRAD", m))
        if three and (big or hist):
            return "3y_multiple_and_large"
        return "3y_ge3_adenomas" if three else "3y_histology" if hist else "3y_ge10mm"
    if r["has_ap"] == "yes":
        return "N_AP_adenoma" if extract(CORPUS, rid)["ad"] else "N_AP_no_adenoma"
    return "N_END_poor_prep" if "PREPARACI" in m else "N_END_other"


def dev_stratum(r):
    return "3y" if r["label"] == "3 AÑOS" else "N_AP" if r["has_ap"] == "yes" else "N_END"


def groups(rows):
    """Union-find over identical normalised text and END+AP >= 0.98 similarity."""
    ids = [r["record_id"] for r in rows]
    E = {i: norm(i, "END") for i in ids}; A = {i: norm(i, "AP") for i in ids}
    parent = {i: i for i in ids}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i

    def union(a, b):
        parent[find(a)] = find(b)

    by_hash = collections.defaultdict(list)
    for i in ids:
        by_hash[hashlib.sha256((E[i] + "\x00" + A[i]).encode()).hexdigest()].append(i)
    for v in by_hash.values():
        for x in v[1:]:
            union(v[0], x)
    sh = {i: {E[i][k:k + 5] for k in range(len(E[i]) - 4)} for i in ids}
    for a, b in itertools.combinations(ids, 2):
        if find(a) == find(b) or not sh[a] or not sh[b]:
            continue
        if len(sh[a] & sh[b]) / len(sh[a] | sh[b]) < 0.8:
            continue
        if difflib.SequenceMatcher(None, E[a], E[b]).ratio() >= 0.98 and (
                A[a] == A[b] or difflib.SequenceMatcher(None, A[a], A[b]).ratio() >= 0.98):
            union(a, b)
    g = collections.defaultdict(list)
    for i in ids:
        g[find(i)].append(i)
    return {i: min(v) for v in g.values() for i in v}  # group id = smallest record_id


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help=f"write {OUT.name} (refuses to overwrite)")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(CORPUS / "corpus.csv", encoding="utf-8")))
    by_id = {r["record_id"]: r for r in rows}
    examples = {r["record_id"] for r in csv.DictReader(open(EXAMPLES_15, encoding="utf-8"))}
    fixed = {i: "phase_C_example" for i in examples}
    fixed.update({i: "guideline_example" for i in GUIDELINE_CASES if i in by_id and i not in fixed})
    st = {i: stratum(r) for i, r in by_id.items()}
    grp = groups(rows)
    members = collections.defaultdict(list)
    for i, g in grp.items():
        members[g].append(i)
    rng = random.Random(SEED)

    # Test: per stratum, draw eligible groups until 20 % of the stratum is reached.
    split = {i: "train" for i in by_id}
    strata = collections.defaultdict(list)  # stratum -> eligible groups
    for g, v in sorted(members.items()):
        if len(v) <= MAX_TEST_GROUP and not any(i in fixed for i in v):
            strata[st[v[0]]].append(g)
    size = collections.Counter(st.values())
    for s in sorted(strata):
        target = round(TEST_FRACTION * size[s]); n = 0
        for g in rng.sample(strata[s], len(strata[s])):
            if n >= target:
                break
            for i in members[g]:
                split[i] = "test"
            n += len(members[g])

    # CV folds over train: per stratum, shuffled groups dealt to the currently smallest fold.
    fold, fold_n = {}, [0] * N_FOLDS
    train_groups = collections.defaultdict(list)
    for g, v in sorted(members.items()):
        if split[v[0]] == "train":
            train_groups[st[v[0]]].append(g)
    for s in sorted(train_groups):
        gs = rng.sample(train_groups[s], len(train_groups[s]))
        gs.sort(key=lambda g: -len(members[g]))  # large groups first, then shuffled order
        per = [0] * N_FOLDS
        for g in gs:
            k = min(range(N_FOLDS), key=lambda f: (per[f], fold_n[f]))
            for i in members[g]:
                fold[i] = k
            per[k] += len(members[g]); fold_n[k] += len(members[g])

    # Development set: 25 train cases outside fixed train, one per group.
    dev = set()
    pool = collections.defaultdict(list)
    for g, v in sorted(members.items()):
        i = v[0]
        if split[i] == "train" and not any(x in fixed for x in v):
            pool[dev_stratum(by_id[i])].append(i)
    for s, q in DEV_QUOTA.items():
        dev.update(rng.sample(pool[s], q))

    out = []
    for i, r in sorted(by_id.items()):
        out.append(dict(record_id=i, split=split[i], cv_fold=fold.get(i, ""), dev25="yes" if i in dev else "",
                        stratum=st[i], label=r["label"], has_ap=r["has_ap"], year="20" + i.split("-")[1],
                        label_source=r["label_source"], relabelled="yes" if i in RELABELLED else "",
                        fixed_train=fixed.get(i, ""), group=grp[i], group_size=len(members[grp[i]]),
                        flags=r["flags"]))

    # Summary (counts only).
    C = collections.Counter
    print(f"cases {len(out)}  groups {len(members)}  multi-case groups {sum(len(v) > 1 for v in members.values())}"
          f"  largest {max(len(v) for v in members.values())}  fixed train {len(fixed)}")
    print(f"{'stratum':<24}{'total':>6}{'test':>6}{'test %':>8}")
    for s in sorted(size):
        t = sum(1 for o in out if o["stratum"] == s and o["split"] == "test")
        print(f"{s:<24}{size[s]:>6}{t:>6}{t / size[s]:>8.1%}")
    for key in ("split", "label", "year", "has_ap"):
        print(key, dict(sorted(C((o["split"], o[key]) for o in out).items())))
    print("relabelled", dict(C((o["split"], o["label_source"]) for o in out if o["relabelled"])))
    print("flags", dict(C((o["split"], o["flags"]) for o in out if o["flags"])))
    print("cv folds", dict(sorted(C(o["cv_fold"] for o in out if o["split"] == "train").items())),
          "3y per fold", dict(sorted(C(o["cv_fold"] for o in out if o["split"] == "train" and o["label"] == "3 AÑOS").items())))
    print("dev25", dict(C(dev_stratum(by_id[i]) for i in dev)))

    if a.write:
        if OUT.exists():
            sys.exit(f"{OUT} exists; not overwriting. Use a new version name.")
        with open(OUT, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
        print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
