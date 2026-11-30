# ttbar_maker format 4: L1 pre-firing weights and JER smearing inputs, and the CR MC rerun

Branch `ttbar-semilep-prefiring` of `git@github.com:zichunhao/AOJProcessing.git`. Steps for the session that runs
the production and for the UAF session (SF inputs). Written 2026-11-21, extended 2026-11-30 on UAF (JER inputs,
`skim250`, 2016-MC smoke test). The user approved one rerun of the CR MC with both changes (2026-11-30, via the
coordinating session RINO-train, which reviews the smoke result before the submission).

## Why
- **L1 pre-firing.** The SF inputs `sf_inputs_20261120_iso30_met20/` (`/ceph/cms/store/user/zichun/parcel/AOJ/`)
  show it in data: at `iso30_met20 & btag` the electron channel has data / MC 0.794 +- 0.031 at 2.0 < abs(SC eta)
  < 2.4 (muons there: 0.996 +- 0.032), and forward probes are low too. CMS corrects the MC with the NanoAOD event
  weight `L1PreFiringWeight_Nom` (1 - pre-firing probability), which format 3 does not store. On the 2016 smoke
  chunk (pre-filtered TTToSemiLeptonic) its mean is 0.963: a ~4 % effect on the MC.
- **JER.** The MC jets are not smeared to the data resolution, and offline smearing needs the event rho and the
  generator-jet matches, which format 3 does not store. The AOJ-jet cut pT > 300 must act on the smeared pT, so the
  MC probes have to be stored from below 300 GeV: the new preset `skim250` stores them from 250 GeV (the extra
  smearing is ~4 % there, a jet at 250 GeV needs +20 %).

## What changes
| file | change |
|---|---|
| `ttbar_semilep/ttbar_selection.py` | reads `L1PreFiringWeight_{Nom,Up,Dn,ECAL_Nom,Muon_Nom}`, `fixedGridRhoFastjetAll`, `Jet_genJetIdx`, `FatJet_genJetAK8Idx` and (MC) `GenJet`, `GenJetAK8`, `SubGenJetAK8` (all optional: NaN where absent); preset `skim250` = `skim` with `fj_min_pt` 250 (the probe may then be below the AK8 count threshold 300, which `n_ak8` keeps) |
| `ttbar_semilep/ttbar_maker.py` | `FORMAT_VERSION = 4`; `ttbar_tag` gains 11 appended columns `l1pf_nom, l1pf_up, l1pf_dn, l1pf_ecal_nom, l1pf_muon_nom, rho, probe_gen_pt, probe_gen_eta, probe_gen_phi, probe_gen_mass, probe_gen_msd`; `ak4` gains `gen_pt, gen_eta, gen_phi` (10 columns) |
| `ttbar_semilep/tests/test_ttbar.py` | `test_real_mc_prefiring_weights`, `test_real_mc_jer_inputs` (the new columns equal the NanoAOD) |
| `condor/config.sh`, `condor/README.md` | default code tarball `ttbar_semilep_v4.tar.gz`; preset `skim250` allowed |
| `finetune/make_sf_inputs.py`, `finetune/check_sf_inputs.py` | UAF: `sf_l1pf` (+ `_up`, `_down`) in the nominal weight; inputs `skim` or `skim250` (the AOJ cut pT > 300 applied there); MC and data from different productions (`--data-src`); the JER smearing itself comes with the rebuild (plan below) |
| `ttbar_semilep/prefiring/check_prefiring.py` | format 4 vs format 3 of the same chunks (below) |

`probe_gen_msd`: the groomed gen mass, the SubGenJetAK8 whose nearest GenJetAK8 (dR < 0.8) is the probe's gen jet,
summed. Pre-firing weights and gen matches are computed by the NanoAOD for data too (pre-firing) or NaN (gen):
apply them to MC only. `Up` = more pre-firing (a lower weight).

## Checks done on UAF
- `test_ttbar.py`: 18 passed, on the 2018 MC file of the tests and on a 2016 MC PFNano (below).
- 2018 MC (44,000 events): v4 `skim` vs v3 identical but for the new columns; v4 `skim250` = every v3 event
  identical, plus 592 events with a probe in (250, 300] GeV.
- **2016 MC smoke**, the production chunk `TTToSemiLeptonic_sub0000` (its 3 MINIAOD files, Stage 1 with the
  pre-filter, run locally: 138,000 events, 17,671 written), `--era 2016postVFP --preset skim250`, against
  `sf_samples_20261026_skim/tt_TTToSemiLeptonic_sub0000.h5`:
  - the 2016 MC PFNano has every needed branch; `L1PreFiringWeight_Nom` mean 0.963, min 0.21;
  - all 2,563 v3 probes are in v4 with every dataset identical (PFCands, kinematics, truth, gen_weight, the
    format-3 ttbar_tag and ak4 columns), except one `particleNet_mass` value that differs by 0.001 GeV (one unit of
    the NanoAOD float precision; ParticleNet run with 8 threads on UAF vs the LPC job);
  - plus 1,980 probes in (250, 300] GeV (+77 % rows); gen jet for 1,496 of 1,498 probes, 98 % of the AK4 jets.

## Rules (from the user)
- Only public CMS Open Data (eospublic inputs). Store access over xrootd only through
  `root://redir.t2.ucsd.edu:1095/`, never `redirector.t2.ucsd.edu`.
- `<store>/sf_samples_20261026_skim/` and `<store>/sf_inputs_20261120_iso30_met20/` stay untouched (the open
  studies' paired controls use them); format 4 goes into new dated directories.
- Commits: no Claude attribution lines; never commit `CLAUDE.md`; stage named files only.
- Submit only after the coordinator's go (RINO-train), who reviews the smoke result.

## Production steps
1. Code: `git fetch origin && git checkout ttbar-semilep-prefiring`; tests as above (`AOJ_TT_TEST_MC=<2016 MC
   PFNano> AOJ_TT_TEST_MC_ERA=2016postVFP bash ttbar_semilep/py3env.sh ttbar_semilep/tests/test_ttbar.py`: 0 failed).
2. A valid grid proxy for the store writes (`voms-proxy-init -voms cms`); on UAF the proxy had expired 2026-11-30.
3. Pack once: `cd condor && ./pack_ttbar.sh` (the committed `ttbar_semilep/` -> `<store>/cmssw/ttbar_semilep_v4.tar.gz`).
4. Every CR MC sample (53; not the data, not TTToHadronic), the same settings as v3 but the preset:
   ```bash
   cd condor
   python3 ../ttbar_semilep/samples.py --regen | grep -v '^Single' > regen_lists.txt      # 53 lines
   AOJ_TTBAR=only AOJ_TTBAR_PRESET=skim250 AOJ_TTBAR_SUBDIR=sf_samples_<YYYYMMDD>_skim250 ./run.sh jobs
   ./run.sh submit
   ```
   6,381 jobs (FILES_PER_JOB = 3, the chunk names of v3). Outputs ~+75 % larger than v3 (~15 GB).
5. Validate: every chunk present and readable, then the whole directory against v3:
   ```bash
   bash ttbar_semilep/py3env.sh ttbar_semilep/prefiring/check_prefiring.py \
       <store>/sf_samples_<YYYYMMDD>_skim250 <store>/sf_samples_20261026_skim
   ```
   Expect `6381 pairs compared; ALL OK`, apart from single ParticleNet values at the float-precision level if a
   chunk ran on another machine (the check reports them as `jet_tagging differs`: look at the size, as above).
6. Merge: after the coordinator's agreement, fast-forward `ttbar-semilep` to this branch and push.

## JER smearing (UAF, `make_sf_inputs.py --jer on`, the default; MC only)
Implemented as planned below. `--jer off` gives the unsmeared build (format 3 needs it). Outputs with smearing:
`sel` = the nominal (every flag includes the smeared AOJ cut; btag / tau32 from the smeared AK4 jets),
`sel_jer_up` / `sel_jer_down`, `jer` (pt_nom / up / down, c_nom / up / down, matched, msd_jms_up / down,
msd_jmr_up), weights `sf_btag_jer_up` / `_down`. Tests: `finetune/tests/test_sf_jer.py` (one N per jet shared by
nom / up / down; standard normal and reproducible; the hybrid formula and its match criteria; the floor; `--jer off`
equal to a pre-JER build of the same samples; on the 2016 smoke chunk the matched probes' pT / pT_gen width grows by
1.093, the JER SF). `check_sf_inputs.py` re-derives the factors, the smeared pT and the b-tag / tau32 flags of each
variation on random rows with scalar code.

### The plan
- Corrections: CERN Open Data record 12508 (`jsonpog-integration-2016post.tar`, `POG/JME/2016postVFP_UL/`; the
  cvmfs jsonpog-integration copy has the same values, see Provenance):
  `jet_jerc.json.gz` `Summer20UL16_JRV3_MC_PtResolution_AK4PFchs` (JetEta, JetPt, Rho) and
  `Summer20UL16_JRV3_MC_ScaleFactor_AK4PFchs` (JetEta, nom / up / down) for the AK4 jets; `fatJet_jerc.json.gz`
  `Summer20UL16_JRV3_MC_PtResolution_AK8PFPuppi` and `..._ScaleFactor_AK8PFPuppi` for the probe.
- Hybrid method (JME): sigma = PtResolution(eta, pT, rho), s = ScaleFactor(eta). Matched (gen jet within dR < R/2,
  0.2 for AK4 and 0.4 for AK8, and |pT - pT_gen| < 3 sigma pT): c = 1 + (s - 1) (pT - pT_gen) / pT. Otherwise
  stochastic: c = 1 + N(0, 1) sigma sqrt(max(s^2 - 1, 0)), with N from a deterministic hash of (run, lumi, event,
  jet), the same number for nom / up / down. c floored so that c pT >= 0.01 GeV.
- Probe: pT and the ungroomed mass scaled by c; then the AOJ cut pT > 300, the window and the pT bins on the smeared
  pT (the 250-300 GeV rows make the upward migration possible). `n_ak8` (the `an` cross-check) keeps the unsmeared
  other jets.
- Soft-drop mass: not smeared by c. There is no 2016 UL JMS / JMR in the POG files (`jmar.json` holds only pile-up
  jet ID and ParticleNet SFs), and the in-situ check on the SF inputs at tau32 shows data / MC peaks consistent
  (top: mean ratio 0.998 +- 0.002, width ratio 1.005; W: 1.002 +- 0.007, 1.03). Nominal: JMS = JMR = 1; variations
  stored for the fit: JMS x 1.01 / 0.99, and JMR +10 % with the gen groomed mass (msd_gen + 1.1 (msd - msd_gen);
  stochastic where unmatched).
- AK4: pT smeared the same way; the b-tag stage (pT > 40, ...), the b-tag efficiency maps (numerator and
  denominator) and the b-tag weights all recomputed on the smeared pT (the 10 stored jets, from 20 GeV).
- JER up / down: the same chain with s up / down (probe and AK4 together), as extra flags / columns for the rows that
  pass either way.
- Checks: in MC, pT / pT_gen of matched jets gets the width ratio s after smearing; data / MC of probe pT and mSD;
  the change of the MC yields against the unsmeared build (expected: a few % in the 300-400 GeV bin).
- Reviewed by RINO-train 2026-11-30: go on this plan.

Known approximations:
- MET is not re-corrected for the JER smearing (no Type-1 propagation): only the loose MET > 20 cut uses it.
- `n_ak8` (the `an` cross-check's extra-AK8 veto) counts the other AK8 jets unsmeared.
- Only the 10 leading AK4 jets (unsmeared pT > 20) are stored; a jet just below 20 GeV cannot be smeared above 40.
- The soft-drop mass has no POG 2016 UL JMS / JMR; nominal 1, variations from the in-situ check.

## Provenance (public inputs)
**Rule (the user, 2026-11-30): "all files and correction files need to be public".** Every input must have a public
CERN Open Data record (event files only from eospublic; corrections record 12508; luminosity 1059; golden JSON 14220;
conditions 1818 / 1819). Before adding any new input, check that and list it here.

Every input of the SF samples, the SF inputs and the fine-tuning sets is public CMS Open Data or public software
(checked 2026-11-30; copies of the small inputs with checksums in
`/ceph/cms/store/user/zichun/parcel/AOJ/opendata_inputs/`).

| input | public location | used by |
|---|---|---|
| Data MINIAOD: SingleMuon, SingleElectron 2016G/H (UL2016_MiniAODv2) | Open Data records 30513, 30546, 30512, 30545; files on `root://eospublic.cern.ch//eos/opendata/cms/` (`file_lists/`) | SF samples |
| Data MINIAOD: JetHT 2016G/H | Open Data (eospublic, `file_lists/2016G.txt`, `2016H.txt`) | AOJ pretraining shards |
| MC MINIAODSIM (RunIISummer20UL16MiniAODv2) | the Open Data record of each label in `ttbar_semilep/samples.py`; files on eospublic | SF samples (v3, v4), fine-tuning sets (TTToHadronic, TTToSemiLeptonic, QCD_Pt*) |
| Golden JSON `Cert_271036-284044_13TeV_Legacy2016_Collisions16_JSON.txt` | record 14220 (identical to the repo copy) | data selection |
| Luminosity per lumi section `pp_2016lumibyls.csv` | record 1059 | L of the SF inputs |
| Conditions: global tags `106X_dataRun2_v37`, `106X_mcRun2_asymptotic_v17` | records 1818 (data), 1819 (MC): SQLite on eospublic and `/cvmfs/cms-opendata-conddb.cern.ch/` | Stage-1 PFNano |
| POG corrections (MUO, EGM, BTV, LUM, JME, correctionlib JSON) | record 12508, `jsonpog-integration-2016post.tar` | `make_sf_inputs.py` |
| Cross sections | Open Data record values and the published calculations named in `samples.py` (`xsec_ref`) | normalisation |
| Software | CMSSW_10_6_30 and LCG_105a on public cvmfs (`cms.cern.ch`, `sft.cern.ch`); PFNano (github.com/cms-jet/PFNano); correctionlib (PyPI) | everything |

Notes:
- **File lists.** All 32,349 entries of `file_lists/` are eospublic Open Data paths. In the git history, 17 lists (QCD
  MuEnriched x7, single-top tW x2, W(lnu)+jets HT x8) held CMS-grid paths (`root://cmsxrootd.fnal.gov//store/mc/...`)
  until 00f08f6 (2026-10-26), which replaced them by the same files of the public records (each one checked to be in
  its record). Those lists fed only the earlier productions `<store>/ttbar/` (the 'an' preset) and
  `<store>/ttbar_skim/` (v2), which are R&D: neither is an input of the SF inputs or of the fine-tuning sets.
  `ttbar/` is read only by `check_sf_inputs.py`'s cross-check of the `an` flag (it compares event lists and copies
  nothing), and by `eval_events_TT.h5`, whose overlap `check_finetune_set.py` reports (not used as a veto);
  `ttbar_skim/` only by the R&D scripts in `rnd/` and the statistics estimate in `finetune/PLAN.md`. The lists of the
  fine-tuning samples (TTToHadronic, TTToSemiLeptonic, QCD_Pt300...3200) and of all data were eospublic in every
  commit (for example the fine-tuning QCD_Pt2400 holds 1 of the 76 files: the one that was on eospublic then).
- **R&D v1 / v2 of `ttbar_semilep/README.md`** ("UL16 NanoAODv9 subsets read from FNAL", `rnd/make_jobs.py`,
  `rnd/run_jobs.sh`): selection development only. No production, SF input or fine-tuning set reads them; nor the 2018
  TTToSemiLeptonic PFNano file of the tests, which is a test input only.
- **Conditions.** The PFNano configs use exactly the global tags of records 1818 / 1819. In the Condor jobs CMSSW reads
  them through Frontier (its default configuration, via the site's squid), not from the public SQLite copies; same
  tags, identical values; v4 stays so. **Every future CMSSW production sets** `process.GlobalTag.connect =
  cms.string("sqlite_file:/cvmfs/cms-opendata-conddb.cern.ch/<global tag>.db")` (as the Open Data containers do), so
  that the access path is public too.
- **POG corrections.** The GitLab repository cms-nanoAOD/jsonpog-integration is not public (its files redirect to the
  CERN sign-in); the public release is record 12508. The cvmfs copy
  (`/cvmfs/cms.cern.ch/rsync/cms-nanoAOD/jsonpog-integration/POG/`, used for `sf_inputs_20261120_iso30_met20`) holds
  the same values for every correction used: the MUO, EGM, BTV and LUM files are byte-identical (decompressed), and
  the JME JRV3 resolution and scale factors evaluate identically on a dense (eta, pT, rho) grid (the JSON differs in
  version, descriptions and formula encoding). Since this commit `make_sf_inputs.py` reads record 12508's copy by
  default (`--pog`); a rebuild gives identical outputs (tested).

## UAF after the production
```bash
bash ttbar_semilep/py3env.sh finetune/make_sf_inputs.py -o <store>/sf_inputs_<YYYYMMDD>_iso30_met20 \
    --src <store>/sf_samples_<YYYYMMDD>_skim250 --data-src <store>/sf_samples_20261026_skim \
    --lumi-csv pp_2016lumibyls.csv --el-trig-sf el_trig_sf.json
bash ttbar_semilep/py3env.sh finetune/check_sf_inputs.py <store>/sf_inputs_<YYYYMMDD>_iso30_met20
```
(with the JER smearing implemented first), then the yields, plots and the PVC copy as for 20261120.
