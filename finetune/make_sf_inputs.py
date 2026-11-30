#!/usr/bin/env python3
"""Per-sample inputs of the tagger scale-factor measurement in the semileptonic-ttbar control region: the selected
probes of the SF samples (one AK8 jet per event), in the input format of the fine-tuning sets, with selection flags
and per-row weights (normalisation and corrections, nominal and variations).

    bash ttbar_semilep/py3env.sh finetune/make_sf_inputs.py -o OUTDIR --lumi-csv pp_2016lumibyls.csv \
        --el-trig-sf el_trig_sf.json [--src <store>/sf_samples_20261026_skim] [--data-src DIR]

Inputs: ttbar_maker.py outputs (--preset skim or skim250, --store one_probe, format 3 or 4, one format per sample;
the AOJ cut pT > 300 is applied here, so skim250 MC stored from 250 GeV can be JER-smeared first) of the CR
samples of ttbar_semilep/samples.py (cr = True; data and MC), MC from --src and data from --data-src (default
--src: e.g. a format-4 MC rerun with the format-3 data); --lumi-csv = brilcalc lumi by lumi section of the golden JSON
(CERN Open Data record 1059, pp_2016lumibyls.csv); --el-trig-sf = the electron trigger SF of etrig_sf.py (copied to
OUTDIR).
Stored probes: in the fine-tuning window (20 < mSD < 500, pT < 2500), in a channel the sample models (samples.py:
SingleMuon / MuEnriched QCD mu, SingleElectron / inclusive pT-hat QCD e), at stage >= one_probe, passing
an_anyak8 or skim_iso (so every selection flag below can be applied offline; dphi / btag / tau32 are flags).
Output OUTDIR/<label>.h5, one file per sample, in source order:
  PFCands (N,150,16)  H5_skim_split.py features, as in the fine-tuning sets: the models' input
  jet_kinematics, jet_tagging, event_info, ttbar_tag (every column of the input), ak4 (N,10,7), truth (MC)
  label               1 = fully merged top (truth category t), 0 = other MC probe, -1 = data
  sel (N,8) int8      an, an_anyak8, iso30, iso30_met20 (the nominal), skim_iso, dphi, btag, tau32
  weights (N,K) f32   w_norm and the corrections (columns below); weight (N,) f32 = the nominal product
  source (N,2) int32  input file (index into the `files` attribute) and row
  lumis (M,2) (data)  the lumi sections the label's inputs cover (union of the inputs' `lumis`)
Selections (ttbar_tag columns; trig_an = the channel's isolated paths IsoMu24|IsoTkMu24 / Ele27|Ele32 WPTight,
trig_skim = those OR Mu50|TkMu50 / Ele115; lepton = the tag lepton of the skim, the "an"-tight one when there is):
  an           an_channel == channel & trig_an & MET > 50 & n_ak8 == 1 (the analysis-note selection, exact)
  an_anyak8    an without the extra-AK8 veto
  iso30        "an" lepton ID + isolation (lep_id_iso) & lepton pT > 30 & exactly one veto lepton & trig_an & MET > 50
  iso30_met20  iso30 with MET > 20: the NOMINAL selection
  skim_iso     iso30_met20 with trig_skim instead of trig_an (adds the non-isolated paths)
  dphi, btag, tau32   the cut-flow stage reached (cumulative)
Weights (MC; data: all 1). weight = w_norm x sf_pu x sf_lep_id x sf_lep_iso x sf_lep_reco x sf_trig x sf_btag
x sf_l1pf.
  w_norm       genWeight x xsec_pb x L x 1000 / sum(sum_genweight of every input of the label); L = the recorded
               luminosity of the lumi sections the data inputs cover (--lumi-csv), i.e. what the data saw
  sf_pu        LUM puWeights 2016postVFP_UL Collisions16_UltraLegacy_goldenJSON(pu_ntrueint); _up / _down
  sf_lep_*     mu: MUO muon_Z NUM_TightID_DEN_TrackerMuons, NUM_TightRelIso_DEN_TightIDandIPCut, reco 1;
               e: EGM UL-Electron-ID-SF wp80iso (id, isolation included: iso 1) and RecoAbove20, at the SC eta;
               _up / _down = nominal +- the total uncertainty
  sf_trig      mu: NUM_IsoMu24_or_IsoTkMu24_DEN_CutBasedIdTight_and_PFIsoTight (the isolated paths: exact for
               every selection but skim_iso); e: Ele27|Ele32 WPTight, measured here with the orthogonal muon
               trigger (etrig_sf.py: pT x abs(SC eta) bins, _up / _down its total uncertainty; no POG SF exists)
  sf_btag      fixed-WP method 1a on the jets the b-tag stage can use (AK4 pT > 40, |eta| < 2.4, tight ID,
               dR(probe) > 1.5, dR(lepton) > 0.5; DeepJet M 0.2489): prod_tagged SF x prod_untagged (1 - SF eff) /
               (1 - eff), SF = BTV deepJet_comb (b, c) / deepJet_incl (light), eff = MC efficiencies of these
               jets in ttbar + single top (btag_eff.json); _bc_up / _bc_down / _light_up / _light_down vary the SFs
  sf_l1pf      L1 pre-firing weight of the NanoAOD (ttbar_tag l1pf_nom; _up / _down = l1pf_up / l1pf_dn: up = more
               pre-firing), from format-4 inputs (ttbar_maker v4); 1 for format-3 inputs, which do not have it
  sf_btag_jer_up / _down   (--jer on) the b-tag weight with the AK4 jets smeared JER up / down
  w_toppt      ttbar (TTToSemiLeptonic, TTTo2L2Nu) only, not in `weight`: sqrt(SF(t) SF(tbar)) with the TOP PAG
               data/POWHEG+Pythia8 SF(pT) = exp(0.0615 - 0.0005 pT), pT clamped at 500 GeV; w_toppt_nnlo the
               NNLO/POWHEG+Pythia8 one, 0.103 exp(-0.0118 pT) - 0.000134 pT + 0.973. Not normalised.
JER smearing (--jer on, the default; MC only, format-4 inputs; ttbar_semilep/prefiring/README.md): the probe (AK8
PUPPI) and the AK4 jets (CHS) by the JME hybrid method with Summer20UL16_JRV3 (jer_factors); one normal number per
jet from a hash of (run, lumi, event, slot), shared by nom / up / down. With it:
  - the AOJ cut pT > 300 and the window act on the smeared probe pT (skim250 MC is stored from 250 GeV); a row is
    stored when the nominal or a JER-varied pT passes; `sel` is the nominal (all flags include the smeared AOJ cut;
    btag and tau32 from the smeared AK4 jets), `sel_jer_up` / `sel_jer_down` the same under JER up / down
  - the b-tag efficiency maps and weights use the smeared AK4 pT
  - `jer` (N, 10): pt_nom / up / down (smeared probe pT), c_nom / up / down, matched (probe gen-matched in the
    hybrid sense), msd_jms_up / down (x 1.01 / 0.99), msd_jmr_up (msd_gen + 1.1 (msd - msd_gen); unmatched: an
    extra 4.6 % Gaussian); the soft-drop mass itself is not smeared (no POG 2016 UL JMS / JMR)
  - data: no smearing (`jer` = the unsmeared values, sel_jer_* = sel)
--jer off: no smearing and none of these datasets: the format-3 build of 20261120, unchanged.
"""
import argparse
import csv
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import h5py

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ttbar_semilep"))
import make_finetune_set as mf  # noqa: E402
import make_eval_ttbar as me  # noqa: E402
import samples as smp  # noqa: E402
import ttbar_selection as ts  # noqa: E402

SEL_COLS = ["an", "an_anyak8", "iso30", "iso30_met20", "skim_iso", "dphi", "btag", "tau32"]
NOMINAL = "iso30_met20"
W_COLS = ["w_norm", "sf_pu", "sf_pu_up", "sf_pu_down", "sf_lep_id", "sf_lep_id_up", "sf_lep_id_down",
          "sf_lep_iso", "sf_lep_iso_up", "sf_lep_iso_down", "sf_lep_reco", "sf_lep_reco_up", "sf_lep_reco_down",
          "sf_trig", "sf_trig_up", "sf_trig_down", "sf_btag", "sf_btag_bc_up", "sf_btag_bc_down",
          "sf_btag_light_up", "sf_btag_light_down", "sf_l1pf", "sf_l1pf_up", "sf_l1pf_down", "w_toppt", "w_toppt_nnlo"]
NOMINAL_PRODUCT = ["w_norm", "sf_pu", "sf_lep_id", "sf_lep_iso", "sf_lep_reco", "sf_trig", "sf_btag", "sf_l1pf"]
AOJ_PT = 300.0                                   # AOJ jet: pT > 300 GeV
PRESETS_OK = ("skim", "skim250")                 # skim250 = skim with MC probes stored from 250 GeV
L1PF = (("sf_l1pf", "l1pf_nom"), ("sf_l1pf_up", "l1pf_up"), ("sf_l1pf_down", "l1pf_dn"))
# the POG corrections (correctionlib JSON) as released publicly: CERN Open Data record 12508
# (jsonpog-integration-2016post.tar, unpacked); the cvmfs jsonpog-integration copy holds the same values for every
# correction used here (--pog to read another copy)
POG = "/ceph/cms/store/user/zichun/parcel/AOJ/opendata_inputs/record_12508_corrections/POG/"
ERA = "2016postVFP"
CUTS = ts.DEFAULT_CUTS                           # dphi / btag / tau32 are the same in the skim preset
BTAG_WP = ts.ERAS[ERA]["btag_wp"][CUTS["b_wp"]]
EFF_PT = [40., 60., 80., 100., 140., 200., 300., 600., 1e5]
EFF_ETA = [0., 0.8, 1.6, 2.4]
FLAVOURS = [5, 4, 0]
EFF_MIN_JETS = 30
TOPPT_SAMPLES = ("TTToSemiLeptonic", "TTTo2L2Nu")
AK4 = dict((c, i) for i, c in enumerate(ts.AK4_COLUMNS))
# JER smearing (MC, format-4 inputs): JME JRV3 resolution and scale factors; R/2 of the gen-jet match
JER = {"ak4": ("JME/2016postVFP_UL/jet_jerc.json.gz", "AK4PFchs", 0.2),
       "ak8": ("JME/2016postVFP_UL/fatJet_jerc.json.gz", "AK8PFPuppi", 0.4)}
JER_VARS = ("nom", "up", "down")
JER_COLS = ["pt_nom", "pt_up", "pt_down", "c_nom", "c_up", "c_down", "matched", "msd_jms_up", "msd_jms_down",
            "msd_jmr_up"]
W_JER = ["sf_btag_jer_up", "sf_btag_jer_down"]
JMS_VAR, JMR_VAR, MSD_REL_RES = 0.01, 0.10, 0.10   # soft-drop mass: scale +-1 %, resolution +10 % (no POG 2016 UL)

_CORR = {}


def set_pog(path):
    """Read the corrections from `path` (a POG/ directory) instead of the default; before the first corr()."""
    global POG
    if path:
        POG = os.path.join(path, "")
    if not os.path.isdir(POG):
        sys.exit("POG correction directory %s missing: unpack CERN Open Data record 12508 "
                 "(root://eospublic.cern.ch//eos/opendata/cms/corrections/jsonpog-integration-2016post.tar)" % POG)


def corr():
    """correctionlib objects, loaded once per process."""
    if not _CORR:
        import correctionlib
        mu = correctionlib.CorrectionSet.from_file(POG + "MUO/2016postVFP_UL/muon_Z.json.gz")
        el = correctionlib.CorrectionSet.from_file(POG + "EGM/2016postVFP_UL/electron.json.gz")
        bt = correctionlib.CorrectionSet.from_file(POG + "BTV/2016postVFP_UL/btagging.json.gz")
        pu = correctionlib.CorrectionSet.from_file(POG + "LUM/2016postVFP_UL/puWeights.json.gz")
        _CORR.update(mu_id=mu["NUM_TightID_DEN_TrackerMuons"], mu_iso=mu["NUM_TightRelIso_DEN_TightIDandIPCut"],
                     mu_trig=mu["NUM_IsoMu24_or_IsoTkMu24_DEN_CutBasedIdTight_and_PFIsoTight"],
                     el=el["UL-Electron-ID-SF"], b_bc=bt["deepJet_comb"], b_light=bt["deepJet_incl"],
                     pu=pu["Collisions16_UltraLegacy_goldenJSON"])
        for k, (fn, jt, _) in JER.items():
            cs = correctionlib.CorrectionSet.from_file(POG + fn)
            _CORR["jer_res_" + k] = cs["Summer20UL16_JRV3_MC_PtResolution_" + jt]
            _CORR["jer_sf_" + k] = cs["Summer20UL16_JRV3_MC_ScaleFactor_" + jt]
    return _CORR


def tag_dict(f):
    T = f["ttbar_tag"][:]
    return dict((k, T[:, i].astype(np.float64)) for i, k in enumerate(me.cols_of(f["ttbar_tag"]))), T


def flags(d, stages):
    """(N, len(SEL_COLS)) int8; me.cr_flags gives an, an_anyak8, iso30, iso30_met20, skim, dphi, btag, tau32."""
    cr = me.cr_flags(d, stages).astype(bool)
    ch = d["channel"]
    trig_sk = np.where(ch == 1, d["trig_mu"], np.where(ch == 2, d["trig_el"], 0)) > 0
    lep = (d["lep_id_iso"] > 0) & (d["lep_pt"] > 30) & ((d["n_veto_mu"] + d["n_veto_el"]) == 1)
    skim_iso = lep & trig_sk
    return np.stack([cr[:, 0], cr[:, 1], cr[:, 2], cr[:, 3], skim_iso, cr[:, 5], cr[:, 6], cr[:, 7]], axis=1).astype(np.int8)


def jer_normal(ev, slots):
    """(N, len(slots)) standard normals from a hash of (run, lumi, event, jet slot): one number per jet, shared by
    the JER nom / up / down and the same in every build (slot 0 = the probe, 1..10 = the AK4 jets)."""
    with np.errstate(over="ignore"):
        k = mf.splitmix(mf.evkey(ev) ^ mf.splitmix(ev[:, 0].astype(np.uint64)))[:, None]
        h = mf.splitmix(k ^ ((np.asarray(slots, np.uint64)[None, :] + np.uint64(1)) * np.uint64(0xA24BAED4963EE407)))
        u1 = 1.0 - mf.to01(mf.splitmix(h ^ np.uint64(0x5DEECE66D)))          # (0, 1]
        u2 = mf.to01(mf.splitmix(h ^ np.uint64(0xB)))
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def jer_factors(kind, pt, eta, phi, rho, gpt, geta, gphi, normal):
    """JER factors {nom, up, down} (shaped like pt; 1 where pt is not finite) and the match flag, JME hybrid method:
    a gen jet within dR < R/2 and |pT - pT_gen| < 3 sigma pT scales, c = 1 + (s - 1) (pT - pT_gen) / pT; otherwise
    c = 1 + N sigma sqrt(max(s^2 - 1, 0)), N = `normal`; c pT >= 0.01 GeV. sigma = PtResolution(eta, pT, rho),
    s = ScaleFactor(eta, var)."""
    C = corr()
    out = dict((v, np.ones(pt.shape)) for v in JER_VARS)
    matched = np.zeros(pt.shape, bool)
    ok = np.isfinite(pt) & (pt > 0)
    if not ok.any():
        return out, matched
    p, e = pt[ok].astype(np.float64), eta[ok].astype(np.float64)
    r = np.broadcast_to(rho, pt.shape)[ok].astype(np.float64)
    sigma = C["jer_res_" + kind].evaluate(e, p, r)
    gp = gpt[ok].astype(np.float64)
    with np.errstate(invalid="ignore"):
        m = (np.isfinite(gp) & (ts.delta_r(e, phi[ok].astype(np.float64), geta[ok], gphi[ok]) < JER[kind][2])
             & (np.abs(p - gp) < 3 * sigma * p))
    nn = np.broadcast_to(normal, pt.shape)[ok]
    for v in JER_VARS:
        sv = C["jer_sf_" + kind].evaluate(e, v)
        c = np.where(m, 1 + (sv - 1) * (p - np.where(m, gp, 0)) / p, 1 + nn * sigma * np.sqrt(np.maximum(sv * sv - 1, 0)))
        out[v][ok] = np.maximum(c, 0.01 / p)
    matched[ok] = m
    return out, matched


def probe_jer(d, jk, ev):
    """JER factors and match flag of the probe (AK8 PUPPI, slot 0) for every row."""
    return jer_factors("ak8", jk[:, 0].astype(np.float64), jk[:, 1].astype(np.float64), jk[:, 2].astype(np.float64),
                       d["rho"], d["probe_gen_pt"], d["probe_gen_eta"], d["probe_gen_phi"], jer_normal(ev, [0])[:, 0])


def ak4_jer(ak4, rho, ev, cols):
    """{nom, up, down}: copies of ak4 (n, 10, k) with the pT smeared (AK4 CHS, slots 1..10)."""
    A = dict((c, i) for i, c in enumerate(cols))
    c, _ = jer_factors("ak4", ak4[..., A["pt"]].astype(np.float64), ak4[..., A["eta"]].astype(np.float64),
                       ak4[..., A["phi"]].astype(np.float64), np.asarray(rho)[:, None], ak4[..., A["gen_pt"]],
                       ak4[..., A["gen_eta"]], ak4[..., A["gen_phi"]], jer_normal(ev, np.arange(1, ak4.shape[1] + 1)))
    out = {}
    for v in JER_VARS:
        x = ak4.copy()
        x[..., A["pt"]] = (ak4[..., A["pt"]] * c[v]).astype(ak4.dtype)
        out[v] = x
    return out


def kept_rows(f, label, S, jer=False):
    """Rows to store, the tag columns, the flags, the jet kinematics, and per JER variation the AOJ cut (pT > 300 and
    the window on the smeared pT; without JER smearing all three = the unsmeared cut), the probe pT and the JER info."""
    s = smp.SAMPLES[label]
    stages = f["cutflow"].attrs["stages"].split(",")
    d, T = tag_dict(f)
    fl = flags(d, stages)
    jk = f["jet_kinematics"][:]
    base = (np.isin(d["channel"], s["channels"]) & (d["stage"] >= stages.index("one_probe"))
            & ((fl[:, SEL_COLS.index("an_anyak8")] > 0) | (fl[:, SEL_COLS.index("skim_iso")] > 0)))
    msd_ok = (jk[:, 3] > S["msd"][0]) & (jk[:, 3] < S["msd"][1])
    J = None
    if jer and smp.is_mc(label):
        ev = f["event_info"][:]
        c8, m8 = probe_jer(d, jk, ev)
        J = dict(c=c8, matched=m8, ev=ev)
        ptv = dict((v, jk[:, 0] * c8[v]) for v in JER_VARS)
    else:
        ptv = dict((v, jk[:, 0].astype(np.float64)) for v in JER_VARS)
    # pT > 300: the AOJ-jet cut, applied here (skim250 MC is stored from 250 GeV so that it acts on the smeared pT;
    # a no-op for skim inputs without smearing)
    aoj = dict((v, msd_ok & (ptv[v] > AOJ_PT) & (ptv[v] < S["pt_max"])) for v in JER_VARS)
    keep = base & (aoj["nom"] | aoj["up"] | aoj["down"])
    return np.flatnonzero(keep), d, T, fl, jk, aoj, ptv, J


def btag_jets(ak4):
    """Candidate jets of the b-tag requirement: (valid mask, pt, abseta, flavour, tagged), each (N, 10)."""
    pt, eta = ak4[..., AK4["pt"]], ak4[..., AK4["eta"]]
    with np.errstate(invalid="ignore"):
        ok = ((pt > CUTS["b_min_pt"]) & (np.abs(eta) < CUTS["b_max_abs_eta"])
              & (ak4[..., AK4["dr_probe"]] > CUTS["b_min_dr_fj"]) & (ak4[..., AK4["dr_lep"]] > CUTS["b_min_dr_lep"]))
        tagged = ok & (ak4[..., AK4["btagDeepFlavB"]] > BTAG_WP)
    fl = np.nan_to_num(ak4[..., AK4["hadronFlavour"]], nan=0).astype(np.int64)
    fl = np.where(fl == 5, 5, np.where(fl == 4, 4, 0))
    return ok, pt, np.abs(eta), fl, tagged


def eff_hist(args):
    """b-tag efficiency histograms (numerator, denominator per flavour) of one ttbar / single-top input."""
    path, label, S, norm, jer = args
    num = np.zeros((len(FLAVOURS), len(EFF_PT) - 1, len(EFF_ETA) - 1))
    den, cnt = np.zeros_like(num), np.zeros_like(num)
    with h5py.File(path, "r") as f:
        if f["event_info"].shape[0] == 0:
            return num, den, cnt
        rows, d, T, fl, jk, aoj, ptv, J = kept_rows(f, label, S, jer)
        rows = rows[(fl[rows, SEL_COLS.index(NOMINAL)] > 0) & aoj["nom"][rows]]
        if not len(rows):
            return num, den, cnt
        ak4 = f["ak4"][:][rows]
        akcols = me.cols_of(f["ak4"])
        w = f["gen_weight"][:][rows].astype(np.float64) * norm
    if J is not None:                                 # the maps on the smeared AK4 pT
        ak4 = ak4_jer(ak4, d["rho"][rows], J["ev"][rows], akcols)["nom"]
    ok, pt, aeta, flav, tagged = btag_jets(ak4)
    ww = np.broadcast_to(w[:, None], ok.shape)
    for i, fv in enumerate(FLAVOURS):
        m = ok & (flav == fv)
        den[i] += np.histogram2d(pt[m], aeta[m], bins=[EFF_PT, EFF_ETA], weights=ww[m])[0]
        num[i] += np.histogram2d(pt[m & tagged], aeta[m & tagged], bins=[EFF_PT, EFF_ETA], weights=ww[m & tagged])[0]
        cnt[i] += np.histogram2d(pt[m], aeta[m], bins=[EFF_PT, EFF_ETA])[0]
    return num, den, cnt


def btag_weights(ak4, eff):
    """Method-1a event weights: nominal, bc up/down, light up/down; and the number of tagged candidate jets."""
    ok, pt, aeta, flav, tagged = btag_jets(ak4)
    out = dict((k, np.ones(len(ak4))) for k in ("sf_btag", "sf_btag_bc_up", "sf_btag_bc_down", "sf_btag_light_up",
                                                 "sf_btag_light_down"))
    if not ok.any():
        return out, (tagged.sum(axis=1))
    C = corr()
    ip = np.clip(np.digitize(pt, EFF_PT) - 1, 0, len(EFF_PT) - 2)
    ie = np.clip(np.digitize(aeta, EFF_ETA) - 1, 0, len(EFF_ETA) - 2)
    fi = np.where(flav == 5, 0, np.where(flav == 4, 1, 2))
    e = eff[fi, ip, ie]
    sf = {}
    sel_pt, sel_eta, sel_fl = pt[ok].astype(np.float64), aeta[ok].astype(np.float64), flav[ok]
    hf = sel_fl > 0
    for syst in ("central", "up", "down"):
        v = np.ones(len(sel_pt))
        if hf.any():
            v[hf] = C["b_bc"].evaluate(syst, CUTS["b_wp"], sel_fl[hf], sel_eta[hf], sel_pt[hf])
        if (~hf).any():
            v[~hf] = C["b_light"].evaluate(syst, CUTS["b_wp"], sel_fl[~hf], sel_eta[~hf], sel_pt[~hf])
        sf[syst] = v

    def weight(sfj):
        full = np.ones(ok.shape)
        full[ok] = sfj
        per = np.where(tagged, full, np.maximum(1 - full * e, 0.0) / (1 - e))
        return np.where(ok, per, 1.0).prod(axis=1)

    out["sf_btag"] = weight(sf["central"])
    for var in ("up", "down"):
        out["sf_btag_bc_" + var] = weight(np.where(hf, sf[var], sf["central"]))
        out["sf_btag_light_" + var] = weight(np.where(hf, sf["central"], sf[var]))
    return out, tagged.sum(axis=1)


def el_trig_lookup(T, pt, sc_eta):
    """(sf, up, down) of the electron trigger SF table T (etrig_sf.py) at the electrons' pT and abs(SC eta)."""
    ip = np.clip(np.digitize(pt, T["pt_edges"]) - 1, 0, len(T["pt_edges"]) - 2)
    ie = np.clip(np.digitize(np.abs(sc_eta), T["abseta_edges"]) - 1, 0, len(T["abseta_edges"]) - 2)
    return tuple(np.asarray(T[k])[ip, ie] for k in ("sf", "sf_up", "sf_down"))


def lepton_sfs(d, el_trig=None):
    """Lepton ID / isolation / reco / trigger SFs with up / down, per row (1 where not applicable)."""
    C = corr()
    n = len(d["channel"])
    out = dict((k, np.ones(n)) for k in W_COLS if k.startswith("sf_lep_") or k.startswith("sf_trig"))
    mu, el = d["channel"] == 1, d["channel"] == 2
    if mu.any():
        eta, pt = d["lep_eta"][mu], d["lep_pt"][mu]
        for key, name in (("sf_lep_id", "mu_id"), ("sf_lep_iso", "mu_iso"), ("sf_trig", "mu_trig")):
            for suf, v in (("", "nominal"), ("_up", "systup"), ("_down", "systdown")):
                out[key + suf][mu] = C[name].evaluate(eta, pt, v)
    if el.any():
        eta, pt = d["lep_sc_eta"][el], d["lep_pt"][el]
        for key, wp in (("sf_lep_id", "wp80iso"), ("sf_lep_reco", "RecoAbove20")):
            for suf, v in (("", "sf"), ("_up", "sfup"), ("_down", "sfdown")):
                out[key + suf][el] = C["el"].evaluate(ERA, v, wp, eta, pt)
        if el_trig is not None:
            out["sf_trig"][el], out["sf_trig_up"][el], out["sf_trig_down"][el] = el_trig_lookup(el_trig, pt, eta)
    return out


def toppt(truth, cols):
    t, tb = truth[:, cols.index("gen_top_pt")].astype(np.float64), truth[:, cols.index("gen_antitop_pt")].astype(np.float64)
    data = lambda x: np.exp(0.0615 - 0.0005 * np.minimum(x, 500.))
    nnlo = lambda x: 0.103 * np.exp(-0.0118 * x) - 0.000134 * x + 0.973
    ok = np.isfinite(t) & np.isfinite(tb)
    w1 = np.where(ok, np.sqrt(data(np.nan_to_num(t)) * data(np.nan_to_num(tb))), 1.0)
    w2 = np.where(ok, np.sqrt(nnlo(np.nan_to_num(t)) * nnlo(np.nan_to_num(tb))), 1.0)
    return w1, w2


def read_file(args):
    """The stored probes of one input, converted, with flags and weights (and with JER: the smeared variations)."""
    idx, path, label, S, norm, eff, el_trig, jer = args
    mc = smp.is_mc(label)
    st = dict(rows=0, kept=0, nb_mismatch=0, nb_checked=0, l1pf_rows=0, jer_rows=0, jer_matched=0)
    with h5py.File(path, "r") as f:
        n = f["event_info"].shape[0]
        st["rows"] = n
        if n == 0:
            return idx, None, st
        rows, d, T, fl, jk_all, aoj, ptv, J = kept_rows(f, label, S, jer)
        k = len(rows)
        st["kept"] = k
        if not k:
            return idx, None, st
        pf = []
        for b0 in range(0, n, mf.BLOCK):
            r = rows[(rows >= b0) & (rows < b0 + mf.BLOCK)]
            if len(r):
                pf.append(f["PFCands"][b0:min(b0 + mf.BLOCK, n)][r - b0])
        pf = np.concatenate(pf)
        jk = jk_all[rows]
        ak4 = f["ak4"][:][rows]
        akcols = me.cols_of(f["ak4"])
        truth = f["truth"][:][rows] if mc else None
        gw = f["gen_weight"][:][rows].astype(np.float64) if mc else None
        out = dict(PFCands=mf.skim_pf(pf, jk), jet_kinematics=jk, jet_tagging=f["jet_tagging"][:][rows],
                   event_info=f["event_info"][:][rows], ttbar_tag=T[rows], ak4=ak4)
        if mc:
            out["truth"] = truth
        tcols = me.cols_of(f["truth"]) if mc else None
    dk = dict((c, v[rows]) for c, v in d.items())
    st["nb_checked"] = k
    st["nb_mismatch"] = int((btag_jets(ak4)[4].sum(axis=1) != dk["n_b"]).sum())     # unsmeared jets vs the maker
    ak4v = ak4_jer(ak4, dk["rho"], J["ev"][rows], akcols) if J is not None else dict((v, ak4) for v in JER_VARS)
    # flags per JER variation: the AOJ cut on the (smeared) probe pT; with smearing, the b-tag and tau32 stages from
    # the smeared AK4 jets (dphi and the lepton / trigger / MET flags do not depend on it)
    flr = fl[rows]
    dphi = flr[:, SEL_COLS.index("dphi")] > 0
    with np.errstate(invalid="ignore"):
        tau_ok = dk["tau32"] < CUTS["tau32_max"]
    sels = {}
    for v in JER_VARS:
        x = flr.copy()
        if J is not None:
            b = dphi & (btag_jets(ak4v[v])[4].sum(axis=1) >= 1)
            x[:, SEL_COLS.index("btag")] = b
            x[:, SEL_COLS.index("tau32")] = b & tau_ok
        sels[v] = (x * aoj[v][rows][:, None]).astype(np.int8)
    wcols = W_COLS + (W_JER if jer else [])
    W = dict((c, np.ones(k)) for c in wcols)
    bw, _ = btag_weights(ak4v["nom"], eff)
    if mc:
        W["w_norm"] = gw * norm
        C = corr()
        npu = dk["pu_ntrueint"]
        for suf, v in (("", "nominal"), ("_up", "up"), ("_down", "down")):
            W["sf_pu" + suf] = C["pu"].evaluate(npu, v)
        W.update(lepton_sfs(dk, el_trig))
        W.update(bw)
        if J is not None:
            W["sf_btag_jer_up"] = btag_weights(ak4v["up"], eff)[0]["sf_btag"]
            W["sf_btag_jer_down"] = btag_weights(ak4v["down"], eff)[0]["sf_btag"]
        if "l1pf_nom" in dk:                              # format >= 4
            for wcol, tcol in L1PF:
                W[wcol] = np.where(np.isfinite(dk[tcol]), dk[tcol], 1.0)
            st["l1pf_rows"] = k
        if label in TOPPT_SAMPLES:
            W["w_toppt"], W["w_toppt_nnlo"] = toppt(truth, tcols)
        out["label"] = (truth[:, tcols.index("category")] == me.TOP_CATEGORY).astype(np.int8)
    else:
        out["label"] = np.full(k, -1, np.int8)
    nominal = np.prod([W[c] for c in NOMINAL_PRODUCT], axis=0)
    out["sel"] = sels["nom"]
    out["weights"] = np.stack([W[c] for c in wcols], axis=1).astype(np.float32)
    out["weight"] = nominal.astype(np.float32)
    out["source"] = np.stack([np.full(k, idx), rows], axis=1).astype(np.int32)
    if jer:
        msd = jk[:, 3].astype(np.float64)
        jx = dict(("pt_" + v, ptv[v][rows]) for v in JER_VARS)
        jx.update(msd_jms_up=msd * (1 + JMS_VAR), msd_jms_down=msd * (1 - JMS_VAR), msd_jmr_up=msd.copy())
        jx.update(("c_" + v, np.ones(k)) for v in JER_VARS)
        jx["matched"] = np.zeros(k)
        if J is not None:
            jx.update(("c_" + v, J["c"][v][rows]) for v in JER_VARS)
            jx["matched"] = J["matched"][rows].astype(np.float64)
            g = dk["probe_gen_msd"]
            n2 = jer_normal(J["ev"][rows], [99])[:, 0]
            with np.errstate(invalid="ignore"):
                jmr = np.where(np.isfinite(g), g + (1 + JMR_VAR) * (msd - np.nan_to_num(g)),
                               msd * (1 + n2 * MSD_REL_RES * np.sqrt((1 + JMR_VAR) ** 2 - 1)))
            jx["msd_jmr_up"] = np.maximum(jmr, 0.0)
            st["jer_rows"] = k
            st["jer_matched"] = int(J["matched"][rows].sum())
        out["jer"] = np.stack([jx[c] for c in JER_COLS], axis=1).astype(np.float32)
        out["sel_jer_up"], out["sel_jer_down"] = sels["up"], sels["down"]
    return idx, out, st


class LabelWriter(mf.Writer):
    """One file per sample, OUTDIR/<label>.h5 (the fine-tuning sets' chunking and compression)."""

    def _roll(self):
        self.idx += 1
        self.n = 0
        self.f = h5py.File(os.path.join(self.dir, "%s.h5" % self.prefix), "w")
        for k, v in self.attrs.items():
            self.f.attrs[k] = v


def file_info(path):
    with h5py.File(path, "r") as f:
        sel = json.loads(f.attrs["selection"])
        return dict(path=path, n=int(f["event_info"].shape[0]), sum_genweight=float(f.attrs["sum_genweight"]),
                    format=int(f.attrs["format_version"]), preset=sel["preset"], store=sel["store"],
                    cuts=sel["cuts"], lumis=f["lumis"][:] if "lumis" in f else None,
                    tag=me.cols_of(f["ttbar_tag"]), truth=me.cols_of(f["truth"]) if "truth" in f else None,
                    ak4=me.cols_of(f["ak4"]))


def covered_lumi(lumi_csv, lumis_by_era):
    """Recorded luminosity [fb^-1] of the golden-JSON lumi sections, per era: all, and those covered."""
    per_ls = {}
    for row in csv.reader(l for l in open(lumi_csv) if not l.startswith("#")):
        per_ls[(int(row[0].split(":")[0]), int(row[1].split(":")[0]))] = float(row[6])
    out = {}
    for era, (lo, hi) in me.ERA_RUNS.items():
        gold = sum(v for (r, _), v in per_ls.items() if lo <= r <= hi)
        cov = sum(per_ls.get(x, 0.0) for x in lumis_by_era[era])
        out[era] = dict(golden_fb=gold, covered_fb=cov, golden_ls=sum(1 for (r, _) in per_ls if lo <= r <= hi),
                        covered_ls=len(lumis_by_era[era] & set(per_ls)), not_golden_ls=len(lumis_by_era[era] - set(per_ls)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-o", "--outdir", required=True)
    ap.add_argument("--src", default="/ceph/cms/store/user/zichun/parcel/AOJ/sf_samples_20261026_skim")
    ap.add_argument("--data-src", default=None, help="directory of the data inputs (default: --src)")
    ap.add_argument("--lumi-csv", required=True, help="pp_2016lumibyls.csv (Open Data record 1059)")
    ap.add_argument("--el-trig-sf", default=None, help="electron trigger SF table of etrig_sf.py (none: 1)")
    ap.add_argument("--msd-range", type=float, nargs=2, default=[20., 500.])
    ap.add_argument("--pt-max", type=float, default=2500.)
    ap.add_argument("--labels", nargs="*", default=None, help="only these samples (tests; data needed for L)")
    ap.add_argument("--jer", choices=["on", "off"], default="on",
                    help="JER smearing of the MC jets (needs format-4 MC: rho and gen-jet matches); off = unsmeared")
    ap.add_argument("--pog", default=None, help="POG correction directory (default: the Open Data record 12508 copy, %s)" % POG)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args(argv)
    set_pog(a.pog)
    S = dict(pt_max=a.pt_max, msd=tuple(a.msd_range))
    if glob.glob(os.path.join(a.outdir, "*.h5")):
        sys.exit("%s already has outputs: use a new --outdir" % a.outdir)
    os.makedirs(a.outdir, exist_ok=True)
    t0 = time.time()
    want = [l for l, s in smp.SAMPLES.items() if s["cr"] and (not a.labels or l in a.labels)]
    src = dict((l, a.src if smp.is_mc(l) else (a.data_src or a.src)) for l in want)
    files = dict((l, sorted(glob.glob(os.path.join(src[l], "tt_%s_sub*.h5" % l)))) for l in want)
    missing = [l for l in want if not files[l]]
    if missing:
        sys.exit("no inputs for %s" % ", ".join(missing))
    allf = [p for l in want for p in files[l]]
    print("%d inputs of %d samples in %s" % (len(allf), len(want), " and ".join(sorted(set(src.values())))), flush=True)

    with Pool(a.workers) as pool:
        info = dict((i["path"], i) for i in pool.map(file_info, allf, chunksize=8))
    def cuts_but_fj(c):
        return dict((k, v) for k, v in c.items() if k != "fj_min_pt")
    cuts0 = info[allf[0]]["cuts"]
    for i in info.values():
        if (i["preset"] not in PRESETS_OK or i["store"] != "one_probe" or cuts_but_fj(i["cuts"]) != cuts_but_fj(cuts0)
                or i["cuts"]["fj_min_pt"] > AOJ_PT or i["format"] not in (3, 4)):
            sys.exit("%s: not format 3 or 4, skim / skim250 preset, one_probe, or other cuts" % i["path"])
    formats = dict((l, sorted(set(info[p]["format"] for p in files[l]))) for l in want)
    if any(len(v) > 1 for v in formats.values()):
        sys.exit("a sample with inputs of several formats: %s" % dict((l, v) for l, v in formats.items() if len(v) > 1))
    jer = a.jer == "on"
    old = [l for l in want if smp.is_mc(l) and formats[l][0] < 4]
    if jer and old:
        sys.exit("--jer on needs format-4 MC (rho, gen-jet matches); format 3: %s. Use --jer off" % ", ".join(old))
    wcols = W_COLS + (W_JER if jer else [])
    lumis = dict((e, set()) for e in me.ERA_RUNS)
    per_pd = {}
    for l in want:
        if not smp.is_mc(l):
            ls = set()
            for p in files[l]:
                ls |= set(map(tuple, info[p]["lumis"].tolist()))
            per_pd[l] = ls
            lumis[l.split("_")[-1]] |= ls
    for era in me.ERA_RUNS:
        pds = [per_pd[l] for l in per_pd if l.endswith(era)]
        if len(pds) == 2 and pds[0] != pds[1]:
            print("WARNING %s: SingleMuon and SingleElectron cover different lumi sections" % era)
    L = covered_lumi(a.lumi_csv, lumis)
    lumi_fb = sum(v["covered_fb"] for v in L.values())
    print("luminosity: %s -> L = %.4f fb^-1" % (json.dumps(L), lumi_fb), flush=True)
    sumw = dict((l, sum(info[p]["sum_genweight"] for p in files[l])) for l in want if smp.is_mc(l))
    norm = dict((l, smp.SAMPLES[l]["xsec_pb"] * lumi_fb * 1e3 / sumw[l] if smp.is_mc(l) else 1.0) for l in want)

    # b-tag efficiencies from ttbar + single top (nominal selection, all stored stages)
    eff_labels = [l for l in want if smp.SAMPLES[l]["group"] in ("ttbar", "single_top")]
    with Pool(a.workers) as pool:
        H = pool.map(eff_hist, [(p, l, S, norm[l], jer) for l in eff_labels for p in files[l]], chunksize=4)
    num, den, cnt = (sum(h[i] for h in H) for i in range(3))
    with np.errstate(invalid="ignore", divide="ignore"):
        eff = num / den
        eta_incl = num.sum(axis=2, keepdims=True) / den.sum(axis=2, keepdims=True)
        fl_incl = num.sum(axis=(1, 2), keepdims=True) / den.sum(axis=(1, 2), keepdims=True)
    # bins with < EFF_MIN_JETS jets: the |eta|-inclusive value of the pT bin, else the flavour's inclusive one
    eff = np.where(cnt >= EFF_MIN_JETS, eff, np.where(cnt.sum(axis=2, keepdims=True) >= EFF_MIN_JETS,
                                                        np.broadcast_to(eta_incl, eff.shape), np.broadcast_to(fl_incl, eff.shape)))
    eff = np.clip(np.nan_to_num(eff, nan=0.5), 0.001, 0.999)
    json.dump(dict(doc="DeepJet M (%.4f) efficiency of the b-tag candidate jets in %s, %s selection, weighted by "
                       "w_norm; eff[flavour][pt bin][abs-eta bin]" % (BTAG_WP, "+".join(eff_labels), NOMINAL),
                   flavours=FLAVOURS, pt_edges=EFF_PT, abseta_edges=EFF_ETA, eff=eff.tolist(),
                   jets=cnt.tolist(), min_jets=EFF_MIN_JETS), open(os.path.join(a.outdir, "btag_eff.json"), "w"), indent=1)
    print("b-tag efficiencies (|eta|-averaged, per pT bin): %s" % dict(
        (fv, np.round(num[i].sum(1) / np.maximum(den[i].sum(1), 1e-9), 3).tolist()) for i, fv in enumerate(FLAVOURS)), flush=True)

    el_trig = None
    if a.el_trig_sf:
        el_trig = json.load(open(a.el_trig_sf))
        json.dump(el_trig, open(os.path.join(a.outdir, "el_trig_sf.json"), "w"), indent=1)
    summary = dict(src=a.src, data_src=a.data_src or a.src, pog=POG, selection=S, nominal=NOMINAL, el_trig_sf=bool(el_trig), jer=a.jer, sel_columns=SEL_COLS, weight_columns=wcols,
                   nominal_weight=NOMINAL_PRODUCT, lumi=L, lumi_fb=lumi_fb, skim_cuts=cuts0, samples={})
    for l in want:
        s = smp.SAMPLES[l]
        attrs = dict(doc=__doc__, label=l, group=s["group"], channels=json.dumps(list(s["channels"])),
                     src=src[l], files=json.dumps([os.path.basename(p) for p in files[l]]), selection=json.dumps(S),
                     input_format=formats[l][0],
                     nominal=NOMINAL, nominal_weight=",".join(NOMINAL_PRODUCT), lumi_fb=lumi_fb,
                     skim_cuts=json.dumps(cuts0), btag_wp=BTAG_WP, jer=a.jer, pog=POG)
        if smp.is_mc(l):
            attrs.update(xsec_pb=s["xsec_pb"], xsec_ref=s["xsec_ref"], sum_genweight=sumw[l])
        cols = dict(ttbar_tag=info[files[l][0]]["tag"], ak4=info[files[l][0]]["ak4"], sel=SEL_COLS, weights=wcols,
                    source=["file", "row"])
        if jer:
            cols.update(jer=JER_COLS, sel_jer_up=SEL_COLS, sel_jer_down=SEL_COLS)
        if smp.is_mc(l):
            cols["truth"] = info[files[l][0]]["truth"]
        w = LabelWriter(a.outdir, l, 1 << 62, attrs, cols=cols)
        tasks = [(i, p, l, S, norm[l], eff, el_trig, jer) for i, p in enumerate(files[l])]
        tot = dict(rows=0, kept=0, nb_mismatch=0, nb_checked=0, l1pf_rows=0, jer_rows=0, jer_matched=0)
        with Pool(a.workers) as pool:
            for idx, out, st in pool.imap(read_file, tasks, chunksize=1):
                for kk in tot:
                    tot[kk] += st[kk]
                if out is not None:
                    w.write(out)
        if w.f is None:                                   # no probe: an empty file with the attributes
            w._roll()
        if not smp.is_mc(l):
            w.f.create_dataset("lumis", data=np.array(sorted(per_pd[l]), np.int64).reshape(-1, 2))
            w.f["lumis"].attrs["columns"] = "run,luminosityBlock"
        w.close()
        summary["samples"][l] = dict(group=s["group"], src=src[l], input_format=formats[l][0], files=len(files[l]), **tot)
        if smp.is_mc(l):
            summary["samples"][l].update(xsec_pb=s["xsec_pb"], sum_genweight=sumw[l])
        print("  %-22s %4d inputs, %8d rows -> %7d stored; b-tag jets vs n_b: %d of %d differ; L1 pre-firing weight in %d;"
              " JER smeared %d (probe gen-matched %d) (%.0f s)" % (
                  l, len(files[l]), tot["rows"], tot["kept"], tot["nb_mismatch"], tot["nb_checked"], tot["l1pf_rows"],
                  tot["jer_rows"], tot["jer_matched"], time.time() - t0), flush=True)
    summary["seconds"] = time.time() - t0
    json.dump(summary, open(os.path.join(a.outdir, "summary.json"), "w"), indent=1)
    print("done (%.0f s)" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
