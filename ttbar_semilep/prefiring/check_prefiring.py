#!/usr/bin/env python3
"""Compare ttbar_maker.py outputs of format 4 (L1 pre-firing weights, JER smearing inputs) with format-3 outputs of
the same inputs.

    bash ttbar_semilep/py3env.sh ttbar_semilep/prefiring/check_prefiring.py V4_FILE_OR_DIR V3_FILE_OR_DIR [--max-files N]

Files are paired by name (tt_<label>_subNNN.h5). Per pair:
- format_version 4 vs 3; root attributes equal (inputs, n_entries, sum_genweight, ...) but format_version, versions
  and selection, whose cuts must be equal except fj_min_pt (v4 may use the skim250 preset: probes from 250 GeV)
- the same preset (fj_min_pt equal): the same events in the same order; skim250 vs skim: every v3 event is in v4,
  and every extra v4 event has a probe at or below the v3 threshold (pT in (250, 300])
- for the common events every dataset is identical (PFCands, kinematics, tagging, truth, gen_weight, ...);
  ttbar_tag: the format-3 columns identical (NaN included; with skim250, n_aoj_jets may only grow, as it counts
  jets from 250 GeV) and exactly the new columns appended; ak4: the format-3 columns identical and gen_pt, gen_eta,
  gen_phi appended; lumis identical; cutflow identical (same preset) or, with skim250, identical before one_probe
  and not smaller after
- MC: l1pf_* finite, in (0, 1], l1pf_up <= l1pf_nom <= l1pf_dn; rho finite; the fractions of probes with a
  GenJetAK8 match and of AK4 jets with a GenJet match (printed; failures below 80 %)
Prints the mean weights and match fractions per sample and ALL OK, or the failures.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import h5py

NEW_TAG = ["l1pf_nom", "l1pf_up", "l1pf_dn", "l1pf_ecal_nom", "l1pf_muon_nom",
           "rho", "probe_gen_pt", "probe_gen_eta", "probe_gen_phi", "probe_gen_mass", "probe_gen_msd"]
NEW_AK4 = ["gen_pt", "gen_eta", "gen_phi"]
SKIP_ATTRS = ("format_version", "versions", "selection")


def pairs(a, b):
    if os.path.isfile(a):
        return [(a, b)]
    out = []
    for p in sorted(glob.glob(os.path.join(a, "tt_*_sub*.h5"))):
        q = os.path.join(b, os.path.basename(p))
        if os.path.exists(q):
            out.append((p, q))
    return out


def cols(d):
    return d.attrs["columns"].split(",")


def compare(p4, p3):
    """(problems, stats) of one pair."""
    bad, st = [], {}
    with h5py.File(p4, "r") as f4, h5py.File(p3, "r") as f3:
        if int(f4.attrs["format_version"]) != 4 or int(f3.attrs["format_version"]) != 3:
            bad.append("format_version %s / %s" % (f4.attrs["format_version"], f3.attrs["format_version"]))
        for k in set(f3.attrs) | set(f4.attrs):
            if k not in SKIP_ATTRS and (k not in f3.attrs or k not in f4.attrs or str(f3.attrs[k]) != str(f4.attrs[k])):
                bad.append("attribute %s differs" % k)
        s4, s3 = json.loads(f4.attrs["selection"]), json.loads(f3.attrs["selection"])
        c4, c3 = dict(s4["cuts"]), dict(s3["cuts"])
        pt4, pt3 = c4.pop("fj_min_pt"), c3.pop("fj_min_pt")
        if c4 != c3 or any(s4[k] != s3[k] for k in s3 if k not in ("cuts", "preset")):
            bad.append("selection differs beyond fj_min_pt")
        superset = pt4 < pt3
        if pt4 > pt3:
            bad.append("v4 fj_min_pt %s above v3 %s" % (pt4, pt3))
        names3, names4 = [], []
        f3.visit(names3.append)
        f4.visit(names4.append)
        if sorted(names3) != sorted(names4):
            bad.append("datasets differ: %s" % sorted(set(names3) ^ set(names4)))
            return bad, st
        e3, e4 = f3["event_info"][:], f4["event_info"][:]
        pos4 = dict((tuple(r), i) for i, r in enumerate(e4.tolist()))
        idx = np.array([pos4.get(tuple(r), -1) for r in e3.tolist()], dtype=np.int64)
        if (idx < 0).any():
            bad.append("%d v3 events missing in v4" % (idx < 0).sum())
            return bad, st
        if not superset and (len(e4) != len(e3) or not np.array_equal(idx, np.arange(len(e3)))):
            bad.append("same preset but other events / order")
        extra = np.setdiff1d(np.arange(len(e4)), idx)
        st["rows"], st["extra"] = len(e4), len(extra)
        if len(extra) and not (f4["jet_kinematics"][:, 0][extra] <= pt3).all():      # the AOJ cut is pT > fj_min_pt
            bad.append("extra v4 events with a probe above %s GeV" % pt3)
        for k in names3:
            if not isinstance(f3[k], h5py.Dataset):
                continue
            a3, a4 = f3[k][...], f4[k][...]
            if k == "lumis":
                if not np.array_equal(a3, a4):
                    bad.append("lumis differ")
            elif k.startswith("cutflow/"):
                stages = f3["cutflow"].attrs["stages"].split(",")
                n_pre = stages.index("one_probe")
                same = np.array_equal(a3, a4) if not superset else (
                    np.array_equal(a3[:n_pre], a4[:n_pre]) and (a4[n_pre:] >= a3[n_pre:] - 1e-6 * np.abs(a3[n_pre:])).all())
                if not same:
                    bad.append("%s differs" % k)
            elif k == "ttbar_tag":
                t3, t4 = cols(f3[k]), cols(f4[k])
                if t4 != t3 + NEW_TAG:
                    bad.append("ttbar_tag columns: not the format-3 ones + %s" % NEW_TAG)
                    continue
                b4 = a4[idx][:, :len(t3)]
                j = t3.index("n_aoj_jets")
                keep = [i for i in range(len(t3)) if not (superset and i == j)]
                if not np.array_equal(b4[:, keep], a3[:, keep], equal_nan=True):
                    bad.append("ttbar_tag: format-3 columns differ")
                if superset and not (b4[:, j] >= a3[:, j]).all():
                    bad.append("ttbar_tag: n_aoj_jets smaller in v4")
                W = dict((n, a4[:, t4.index(n)].astype(np.float64)) for n in NEW_TAG)
            elif k == "ak4":
                k3, k4 = cols(f3[k]), cols(f4[k])
                if k4 != k3 + NEW_AK4:
                    bad.append("ak4 columns: not the format-3 ones + %s" % NEW_AK4)
                    continue
                if not np.array_equal(a4[idx][..., :len(k3)], a3, equal_nan=True):
                    bad.append("ak4: format-3 columns differ")
                A4 = a4
            elif not np.array_equal(a4[idx], a3, equal_nan=(a3.dtype.kind == "f")):
                bad.append("%s differs" % k)
        mc = "gen_weight" in f4
    if mc and not bad and len(e4):
        for n in ("l1pf_nom", "l1pf_up", "l1pf_dn", "l1pf_ecal_nom", "l1pf_muon_nom"):
            x = W[n]
            if not (np.isfinite(x).all() and (x > 0).all() and (x <= 1).all()):
                bad.append("%s not finite in (0, 1]" % n)
        if not ((W["l1pf_up"] <= W["l1pf_nom"] + 1e-9).all() and (W["l1pf_dn"] >= W["l1pf_nom"] - 1e-9).all()):
            bad.append("not l1pf_up <= l1pf_nom <= l1pf_dn")
        if not np.isfinite(W["rho"]).all():
            bad.append("rho not finite")
        has = np.isfinite(W["probe_gen_pt"])
        jets = np.isfinite(A4[..., 0])
        ak4m = jets & np.isfinite(A4[..., len(cols_ak4_3(p3))])
        st.update(l1pf=W["l1pf_nom"], gen_probe=has.mean(), gen_msd=np.isfinite(W["probe_gen_msd"]).mean(),
                  gen_ak4=ak4m.sum() / max(jets.sum(), 1))
        if st["gen_probe"] < 0.8 or st["gen_ak4"] < 0.8:
            bad.append("gen-jet matches: probes %.2f, AK4 %.2f (< 0.8)" % (st["gen_probe"], st["gen_ak4"]))
    return bad, st


def cols_ak4_3(p3):
    with h5py.File(p3, "r") as f:
        return cols(f["ak4"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("v4")
    ap.add_argument("v3")
    ap.add_argument("--max-files", type=int, default=0)
    a = ap.parse_args(argv)
    P = pairs(a.v4, a.v3)
    if a.max_files:
        P = P[:a.max_files]
    if not P:
        sys.exit("no pairs of files with the same name")
    fails, per = [], {}
    for p4, p3 in P:
        bad, st = compare(p4, p3)
        name = os.path.basename(p4)
        if bad:
            fails.append((name, bad))
            print("FAIL  %s: %s" % (name, "; ".join(bad)))
        lab = re.sub(r"_sub\d+\.h5$", "", name)
        q = per.setdefault(lab, dict(rows=0, extra=0, l1=[], gp=[], gm=[], ga=[]))
        q["rows"] += st.get("rows", 0)
        q["extra"] += st.get("extra", 0)
        if "l1pf" in st:
            q["l1"].append(st["l1pf"])
            q["gp"].append(st["gen_probe"])
            q["gm"].append(st["gen_msd"])
            q["ga"].append(st["gen_ak4"])
    for lab, q in sorted(per.items()):
        line = "      %-28s %d rows (%d below the v3 probe threshold)" % (lab, q["rows"], q["extra"])
        if q["l1"]:
            l1 = np.concatenate(q["l1"])
            line += "; mean l1pf_nom %.4f (min %.3f); probes with a gen jet %.3f, gen msd %.3f; AK4 matched %.3f" % (
                l1.mean(), l1.min(), np.mean(q["gp"]), np.mean(q["gm"]), np.mean(q["ga"]))
        print(line)
    print("%d pairs compared; " % len(P) + ("ALL OK" if not fails else "%d FAILED" % len(fails)))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
