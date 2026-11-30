#!/usr/bin/env python3
"""Tests of the JER smearing of make_sf_inputs.py (plain runner: PASS / SKIP / FAIL per test).

    bash ttbar_semilep/py3env.sh finetune/tests/test_sf_jer.py

The integration tests need inputs (skipped without them; AOJ_TT_* variables pass through py3env.sh):
  AOJ_TT_SF_TEST_V3_SRC, AOJ_TT_SF_TEST_REF   format-3 SF samples and an SF-inputs build made before the JER code with
                                        exactly the same --labels (the luminosity and the b-tag maps depend on the
                                        samples in the build): --jer off must equal it
  AOJ_TT_SF_TEST_V4_SRC                    a directory with format-4 MC (e.g. the 2016 smoke chunk), built with the
                                        format-3 data of AOJ_TT_SF_TEST_V3_SRC
  AOJ_TT_SF_TEST_LUMI, AOJ_TT_SF_TEST_ELTRIG  pp_2016lumibyls.csv, el_trig_sf.json
  AOJ_TT_SF_TEST_LABELS                    the samples of the format-3 test (default ST_sch ZZ TTZToLLNuNu SingleElectron_2016H)
  AOJ_TT_SF_TEST_OUT                       output directory (default: a new temporary one)
"""
import os
import sys
import tempfile
import traceback

import numpy as np
import h5py

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import make_sf_inputs as ms  # noqa: E402


class Skip(Exception):
    pass


OUT = os.environ.get("AOJ_TT_SF_TEST_OUT") or tempfile.mkdtemp(prefix="aoj_sf_jer_")


def toy_jets(n=20000, seed=1, matched=False):
    rng = np.random.default_rng(seed)
    pt = rng.uniform(30, 1500, n)
    eta = rng.uniform(-2.4, 2.4, n)
    phi = rng.uniform(-np.pi, np.pi, n)
    rho = rng.uniform(5, 40, n)
    if matched:
        gpt = pt * (1 + 0.05 * rng.standard_normal(n))
        geta, gphi = eta + 0.01, phi - 0.01
    else:
        gpt = geta = gphi = np.full(n, np.nan)
    ev = np.stack([np.ones(n, np.int64), rng.integers(1, 10 ** 6, n), np.arange(n)], axis=1)
    return pt, eta, phi, rho, gpt, geta, gphi, ev


def test_shared_normal_nom_up_down():
    """Unmatched jets: the N implied by c = 1 + N sigma sqrt(s^2 - 1) is the same number for nom, up and down."""
    pt, eta, phi, rho, gpt, geta, gphi, ev = toy_jets()
    nrm = ms.jer_normal(ev, [0])[:, 0]
    c, m = ms.jer_factors("ak8", pt, eta, phi, rho, gpt, geta, gphi, nrm)
    assert not m.any()
    C = ms.corr()
    sigma = C["jer_res_ak8"].evaluate(eta, pt, rho)
    implied = {}
    for v in ms.JER_VARS:
        s = C["jer_sf_ak8"].evaluate(eta, v)
        k = np.sqrt(np.maximum(s * s - 1, 0)) * sigma
        ok = (k > 1e-6) & (c[v] * pt > 0.0100001)                 # away from the floor and from s <= 1
        implied[v] = np.where(ok, (c[v] - 1) / np.where(ok, k, 1), np.nan)
    for v in ("up", "down"):
        both = np.isfinite(implied["nom"]) & np.isfinite(implied[v])
        assert both.sum() > 0.5 * len(pt), (v, both.sum())
        assert np.allclose(implied["nom"][both], implied[v][both], rtol=1e-9, atol=1e-9), v
        assert np.allclose(implied["nom"][both], nrm[both], rtol=1e-9, atol=1e-9)
    print("    %d jets: one N per jet for nom / up / down" % both.sum())


def test_normal_reproducible_and_standard():
    """The per-jet N: reproducible, different per slot, standard normal."""
    pt, eta, phi, rho, gpt, geta, gphi, ev = toy_jets(n=200000)
    a, b = ms.jer_normal(ev, [0, 1, 2]), ms.jer_normal(ev, [0, 1, 2])
    assert np.array_equal(a, b)
    assert not np.allclose(a[:, 0], a[:, 1]) and np.corrcoef(a[:, 0], a[:, 1])[0, 1] < 0.01
    x = a.ravel()
    assert abs(x.mean()) < 0.01 and abs(x.std() - 1) < 0.01 and abs(np.mean(np.abs(x) > 2) - 0.0455) < 0.002, (
        x.mean(), x.std())
    print("    mean %.4f, std %.4f, P(|N| > 2) %.4f" % (x.mean(), x.std(), np.mean(np.abs(x) > 2)))


def test_hybrid_matched_and_criteria():
    """Matched jets scale with the gen pT; dR >= R/2 or |pT - pT_gen| >= 3 sigma pT fall back to the stochastic way."""
    pt, eta, phi, rho, gpt, geta, gphi, ev = toy_jets(matched=True)
    nrm = ms.jer_normal(ev, [0])[:, 0]
    c, m = ms.jer_factors("ak4", pt, eta, phi, rho, gpt, geta, gphi, nrm)
    C = ms.corr()
    sigma = C["jer_res_ak4"].evaluate(eta, pt, rho)
    exp_m = np.abs(pt - gpt) < 3 * sigma * pt                    # dR = 0.014 < 0.2
    assert np.array_equal(m, exp_m)
    for v in ms.JER_VARS:
        s = C["jer_sf_ak4"].evaluate(eta, v)
        assert np.allclose(c[v][m], 1 + (s[m] - 1) * (pt[m] - gpt[m]) / pt[m], rtol=1e-12)
    far = ms.jer_factors("ak4", pt, eta, phi, rho, gpt, geta + 0.3, gphi, nrm)[1]        # dR > 0.2
    assert not far.any()
    print("    %d of %d matched (the rest beyond 3 sigma)" % (m.sum(), len(m)))


def test_floor_and_missing():
    """c pT >= 0.01 GeV; jets with pT NaN (padding) keep c = 1."""
    pt = np.array([30.0, np.nan, 50.0])
    eta, phi, rho = np.zeros(3), np.zeros(3), np.full(3, 20.0)
    gen = np.full(3, np.nan)
    c, m = ms.jer_factors("ak4", pt, eta, phi, rho, gen, gen, gen, np.array([-1e6, 0.0, 0.0]))
    assert abs(c["nom"][0] * pt[0] - 0.01) < 1e-12 and c["nom"][1] == 1 and c["nom"][2] == 1 and not m.any()


def _build(outdir, extra):
    import subprocess
    cmd = [sys.executable, os.path.join(os.path.dirname(HERE), "make_sf_inputs.py"), "-o", outdir,
           "--lumi-csv", os.environ["AOJ_TT_SF_TEST_LUMI"], "--el-trig-sf", os.environ["AOJ_TT_SF_TEST_ELTRIG"],
           "--workers", "16"] + extra
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def _need(*names):
    if not all(os.environ.get(n) for n in names):
        raise Skip("set %s" % ", ".join(names))


def test_jer_off_reproduces_the_earlier_build():
    """--jer off on format-3 inputs: every dataset equal to the build made before the JER code."""
    _need("AOJ_TT_SF_TEST_V3_SRC", "AOJ_TT_SF_TEST_REF", "AOJ_TT_SF_TEST_LUMI", "AOJ_TT_SF_TEST_ELTRIG")
    labels = os.environ.get("AOJ_TT_SF_TEST_LABELS", "ST_sch ZZ TTZToLLNuNu SingleElectron_2016H").split()
    out = os.path.join(OUT, "jer_off")
    _build(out, ["--src", os.environ["AOJ_TT_SF_TEST_V3_SRC"], "--jer", "off", "--labels"] + labels)
    for l in labels:
        with h5py.File(os.path.join(out, l + ".h5"), "r") as a, h5py.File(os.path.join(os.environ["AOJ_TT_SF_TEST_REF"], l + ".h5"), "r") as b:
            assert sorted(a.keys()) == sorted(b.keys()), l
            for k in a.keys():
                if k == "weights":                                   # by column: the reference may predate sf_l1pf
                    ca, cb = a[k].attrs["columns"].split(","), b[k].attrs["columns"].split(",")
                    xa, xb = a[k][...], b[k][...]
                    for c in cb:
                        assert np.array_equal(xa[:, ca.index(c)], xb[:, cb.index(c)]), (l, c)
                    extra = [c for c in ca if c not in cb]
                    assert set(extra) <= {"sf_l1pf", "sf_l1pf_up", "sf_l1pf_down"}, extra
                    assert all((xa[:, ca.index(c)] == 1).all() for c in extra), (l, extra)
                else:
                    assert np.array_equal(a[k][...], b[k][...], equal_nan=True), (l, k)
    print("    %s: identical (every dataset; weights column by column, sf_l1pf = 1 for format-3 MC)" % ", ".join(labels))


def test_jer_on_format4():
    """--jer on, format-4 MC with format-3 data: the smeared pT, the flags and the variations are consistent."""
    _need("AOJ_TT_SF_TEST_V4_SRC", "AOJ_TT_SF_TEST_V3_SRC", "AOJ_TT_SF_TEST_LUMI", "AOJ_TT_SF_TEST_ELTRIG")
    out = os.path.join(OUT, "jer_on")
    _build(out, ["--src", os.environ["AOJ_TT_SF_TEST_V4_SRC"], "--data-src", os.environ["AOJ_TT_SF_TEST_V3_SRC"],
                 "--labels", "TTToSemiLeptonic", "SingleElectron_2016H"])
    with h5py.File(os.path.join(out, "TTToSemiLeptonic.h5"), "r") as f:
        jc = f["jer"].attrs["columns"].split(",")
        J = dict((c, f["jer"][:, i].astype(np.float64)) for i, c in enumerate(jc))
        jk = f["jet_kinematics"][:].astype(np.float64)
        sc = f["sel"].attrs["columns"].split(",")
        sel, up, dn = f["sel"][:], f["sel_jer_up"][:], f["sel_jer_down"][:]
        tc = f["ttbar_tag"].attrs["columns"].split(",")
        gen_pt = f["ttbar_tag"][:, tc.index("probe_gen_pt")].astype(np.float64)
        wc = f["weights"].attrs["columns"].split(",")
        W = f["weights"][:]
    for v in ms.JER_VARS:
        assert np.allclose(J["pt_" + v], jk[:, 0] * J["c_" + v], rtol=2e-6), v
    any_pass = (J["pt_nom"] > 300) | (J["pt_up"] > 300) | (J["pt_down"] > 300)
    assert any_pass.all()                                        # rows are stored for a passing pT only
    for name, s, v in (("sel", sel, "nom"), ("sel_jer_up", up, "up"), ("sel_jer_down", dn, "down")):
        failing = J["pt_" + v] <= 300
        assert (s[failing] == 0).all(), name                     # every flag includes the smeared AOJ cut
    below = jk[:, 0] <= 300
    print("    %d rows, %d with an unsmeared probe pT <= 300 (pass after smearing), %d matched" % (
        len(jk), below.sum(), J["matched"].sum()))
    m = J["matched"] > 0
    r0, r1 = jk[m, 0] / gen_pt[m], J["pt_nom"][m] / gen_pt[m]
    ratio = np.std(r1 - 1) / np.std(r0 - 1)                      # scaling: (pT' - gen) = s (pT - gen)
    assert 1.0 < ratio < 1.25, ratio
    for c in ("sf_btag_jer_up", "sf_btag_jer_down"):
        x = W[:, wc.index(c)]
        assert np.isfinite(x).all() and (x > 0).all()
    print("    matched probes: width of pT/pT_gen grows by %.3f (the JER SF, ~1.1)" % ratio)
    with h5py.File(os.path.join(out, "SingleElectron_2016H.h5"), "r") as f:
        assert np.array_equal(f["sel"][:], f["sel_jer_up"][:]) and np.array_equal(f["sel"][:], f["sel_jer_down"][:])
        J = f["jer"][:]
        jc = f["jer"].attrs["columns"].split(",")
        assert np.array_equal(J[:, jc.index("pt_nom")], f["jet_kinematics"][:, 0]) and (J[:, jc.index("c_nom")] == 1).all()
    print("    data: unsmeared, sel_jer_* = sel")


def main():
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)]
    n = dict(PASS=0, SKIP=0, FAIL=0)
    for name, fn in tests:
        try:
            fn()
            r = "PASS"
        except Skip as e:
            r = "SKIP (%s)" % e
        except Exception:
            traceback.print_exc()
            r = "FAIL"
        n[r.split()[0]] += 1
        print("%-48s %s" % (name, r), flush=True)
    print("%d passed, %d skipped, %d failed" % (n["PASS"], n["SKIP"], n["FAIL"]))
    return 1 if n["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
