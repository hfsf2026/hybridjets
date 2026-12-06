# Hybrid Jet Reclustering

Starter material for the HFSF2026 project **[Hybrid Jet Reclustering](https://hfsf2026.github.io/projects/hybridjets/)**
(Hadronic Final State Forum 2026). Large-R ($R = 1.0$) jets are reclustered from groomed small-R ($R = 0.4$)
calorimeter jets. The calorimeter side keeps the standard small-R grooming, but for track-based substructure the
**hybrid** definition keeps *all* tracks compatible with the primary vertex (PV) inside the large-R jet, instead of only
the tracks inside the surviving small-R jets (**standard**). Pile-up tracks are rejected by the vertex cut, so tracks do
not need the small-R grooming. The notebooks recluster the jets with FastJet, build both track sets, compare their
substructure (track multiplicity, track mass, N-subjettiness), check them against a reclustered truth reference,
estimate their pile-up content without truth (from a $\Delta z$ sideband), and set up the ROC machinery for $W$/top
tagging (with explicitly circular proxy labels until dedicated signal and multijet samples are available).

## Quickstart

1. You need an S3DF account with access to `/sdf/data/atlas` (contact the workshop organisers if you do not have one).
2. In a terminal on S3DF:
   ```bash
   source /sdf/data/atlas/g/HFSWorkshop/setup.sh          # shared conda env (python 3.12, fastjet, awkward, uproot, ...)
   bash /sdf/data/atlas/g/HFSWorkshop/install_kernel.sh   # once: installs the "HFSF2026 (shared env)" Jupyter kernel
   git clone https://github.com/hfsf2026/hybridjets.git
   cd hybridjets
   nbstripout --install                                   # strips notebook outputs on commit (this repo is public)
   ```
3. Open `notebooks/01_hybrid_reclustering.ipynb` with the **HFSF2026 (shared env)** kernel and run it top to bottom.
   On [S3DF OnDemand](https://s3df.slac.stanford.edu/ondemand), start a Jupyter session with the Jupyter Instance
   *Custom Conda Environment...* and the command `source /sdf/data/atlas/g/HFSWorkshop/setup.sh`. These notebooks need
   CPUs only (8 cores and 16 GB of memory are enough); request a GPU (a SLURM partition such as `ampere`) only if you
   add neural-network taggers.

Useful environment variables (set them in the shell before starting Jupyter, or edit the corresponding settings in the
first code cell): `HFSF_SAMPLE=vbf` (the 100-event VBF test file instead of ttbar), `N_EVENTS=2000` (number of events
to read, e.g. for quick tests; the default is larger than the ttbar file, so all of it is read and each notebook takes
about a minute), `HFSF_PLOT_DIR` (where the PNGs go; default `plots/` in the working directory, i.e.
`notebooks/plots/`, ignored by git).

## Data

| Sample | Path on S3DF | Use |
|---|---|---|
| $t\bar{t}$ single lepton (DSID 601229), mc21, 14 TeV, $\langle\mu\rangle = 200$, ITk | `/sdf/data/atlas/g/HFSWorkshop/data/superntuple/ttbar/*.root` | default: the hadronic top and $W$ give boosted two- and three-prong large-R jets (one file of the full sample, 13,900 events, so the boosted-jet statistics are modest) |
| VBF $H\to ZZ\to 4\nu$ (DSID 600026), 100 events | `/sdf/data/atlas/g/HFSWorkshop/data/superntuple/vbf/ntuple.VBF.test.root` | quick tests only (very few boosted jets) |

Branches used: `AntiKt4EMTopoJets_{pt,eta,phi,m}`, `Track_{pt,eta,phi,z0,theta,quality,qOverP,var_qOverP,truthPart_idx}`,
`RecoVtx_{z,sumPt2}`, `TruthVtx_{z,isHS}`, `TruthHSJet_{pt,eta,phi,m}`, `eventNumber`.
Formats, units and known pitfalls of the ntuples:
[`docs/superntuple.md`](https://github.com/hfsf2026/datasets/blob/main/docs/superntuple.md) in
[hfsf2026/datasets](https://github.com/hfsf2026/datasets).
The $W'\to WZ$ / $Z'\to t\bar{t}$ signal and multijet background samples mentioned on the project page are not
available yet.

## Notebooks

| Notebook | Content |
|---|---|
| [`notebooks/01_hybrid_reclustering.ipynb`](notebooks/01_hybrid_reclustering.ipynb) | PV-compatible tracks, anti-$k_t$ $R = 1.0$ reclustering of $R = 0.4$ EMTopo jets, standard vs hybrid track sets, event display, track multiplicity / mass / $\sum p_\mathrm{T}$, hybrid-only fraction vs $p_\mathrm{T}$ |
| [`notebooks/02_substructure_and_truth.ipynb`](notebooks/02_substructure_and_truth.ipynb) | truth reference (reclustered `TruthHSJet`), track mass and $p_\mathrm{T}$ vs truth, pile-up content of the track sets (truth-free $\Delta z \sin\theta$ sideband estimate, truth-matching cross-check), track-based N-subjettiness $\tau_{21}$, $\tau_{32}$, circular proxy top-tagging ROC |

Helpers (imported as `C` and `hj` in the notebooks and below): `common.py` (an identical copy is part of every
HFSF2026 repository; the reference copy lives in [hfsf2026/datasets](https://github.com/hfsf2026/datasets), so improve
it there first) and `hybridjets_utils.py` (`load_events`, `select_jets`, `recluster_event` / `recluster`,
`flatten_jets`, `assign_tracks`, `match_jets`, `track_observables`, `nsubjettiness`, `rapidity`, `bootstrap_ratio_err`,
`safe_ratio`, and the plotting helpers `hist1d`, `add_text`, `event_display`). Each category (standard, hybrid and
hybrid-only tracks, truth and calorimeter jets) keeps one colour in all plots (`hj.COLOR_STD`, `hj.COLOR_HYB`, ...).

## Conventions & pitfalls

1. **PV tracks**: `Track_z0` is measured w.r.t. the beam spot; PV compatibility is `C.pv_track_mask` (quality,
   $p_\mathrm{T} > 1$ GeV, $|\Delta z \sin\theta| < 1$ mm w.r.t. PV0). At $\langle\mu\rangle = 200$ PV0 is not always the
   hard-scatter vertex: `REQUIRE_PV0_IS_HS = True` keeps only events where it is (a truth-based *event* selection).
   Pile-up vertices close to PV0 still leak tracks into the large hybrid cone; notebook 02 estimates their contribution
   from the tracks in a $\Delta z \sin\theta$ sideband (`hj.load_events(..., dz_sideband_max=...)`).
2. **Mis-measured tracks**: a few tracks pass the quality flag and the vertex cut with a poorly measured
   curvature and unphysical $p_\mathrm{T}$ (up to the PeV scale); a single one dominates any track $p_\mathrm{T}$ sum or
   mass. `hj.load_events` therefore applies a track cleaning cut (`trk_max_rel_qoverp_err=0.5`, set by
   `TRK_MAX_REL_QOVERP_ERR` in the notebooks): it is passed to `C.pv_track_mask` as `max_rel_qoverp_err` and drops tracks
   with $\sigma(q/p) / |q/p| > 0.5$. Keep such a cleaning cut in your own code.
3. **Truth is for evaluation only** (apart from the PV0 event selection of item 1): `Track_truthPart_idx >= 0`
   (hard-scatter matched tracks) and the truth jets never enter the jet or track-set definitions. Never build truth jets
   from `TruthPart` (incomplete); the truth reference is `TruthHSJet` reclustered with the same procedure, so it is
   itself groomed by the small-R threshold (which favours the standard track set in the comparisons). Many genuine
   hard-scatter tracks have `Track_truthPart_idx = -1` too (e.g. their particle interacted in the detector and is
   missing from `TruthPart`): -1 is **not** a pile-up label, and the unmatched fraction is only an upper bound on the
   pile-up fraction. Use the truth-free sideband estimate instead.
4. **The ROC in notebook 02 is circular**: there are no top/$W$ truth records, so the "top-like" label is a cut on the
   matched truth large-R mass. A track-mass ROC then measures how well the tracks follow the truth mass, not tagging
   performance. Replace the labels once the signal and multijet samples are available.
5. **Geometry**: FastJet clusters in rapidity, so all $\Delta R$ here are computed in $(y, \phi)$ (every object has a
   `rap` field; tracks use the pion mass). For tracks $y \approx \eta$, but for massive large-R jets $y$ and $\eta$
   differ noticeably on the scale of $R = 1.0$. The standard set is not strictly a subset of the hybrid cone (subjets at
   the jet edge), and overlapping large-R jets can share hybrid tracks.
6. **Tracks see only charged particles** (pion mass hypothesis): track mass and track $p_\mathrm{T}$ are well below the
   calorimeter or truth values and fluctuate with the charged fraction; compare widths and correlations, not scales.

## Next steps / ideas

- Goal 4 of the project page: ROC curves standard vs hybrid for $W$ and top tagging with $W'\to WZ$ (flat
  $p_\mathrm{T}$) / $Z'\to t\bar{t}$ signal against multijet background, replacing the circular labels of notebook 02.
- More substructure: track-assisted mass $m_\mathrm{track} \cdot p_\mathrm{T}^\mathrm{calo} / p_\mathrm{T}^\mathrm{track}$,
  energy correlation functions ($D_2$, $C_2$, $N_2$), winner-take-all axes for $\tau_N$.
- Grooming variants: small-R $p_\mathrm{T}$ threshold, trimming of the reclustered jets, a JVT-like pile-up cut on the
  small-R jets (pile-up small-R jets above the threshold are reclustered too and bias the calorimeter large-R $p_\mathrm{T}$
  and mass); the hybrid track set should depend much less on these choices than the standard one.
- Tighter PV compatibility ($z_0$ / $d_0$ significance, `TRK_MAX_DZ_SINTHETA`) to lower the pile-up content of the
  hybrid-only tracks, measured with the $\Delta z$ sideband; compare with the truth-matched vertex
  (`hj.load_events(..., require_pv0_is_hs=False, truth_hs_vertex=True)`, an idealised reference).
- Pile-up dependence: number of vertices, local vertex density around PV0, `REQUIRE_PV0_IS_HS = False`.
- Non-conventional signatures (dark showers, black-hole-like states) where energy is spread over many soft, wide-angle
  objects that a hard small-R threshold discards.

## Reference outputs (executed examples)

Executed copies of the notebooks, with all printed outputs and figures, are on S3DF in
`/sdf/data/atlas/g/HFSWorkshop/examples/hybridjets/`: open the `.ipynb` files (read-only) in Jupyter, or the `.html` files in a browser.
The individual figures are in `/sdf/data/atlas/g/HFSWorkshop/plots/hybridjets/`. Both were produced with the default
settings of the notebooks.
They are **ATLAS internal**: look at them on S3DF, do not post them publicly, and never commit plots, data or
notebook outputs to this public repository (`nbstripout --install` takes care of the outputs).
