"""Helpers for the hybrid jet reclustering starter notebooks (HFSF2026).

Workflow (see notebooks/01_hybrid_reclustering.ipynb)
-----------------------------------------------------
1. ``load_events``      read the SuperNtuple chunk by chunk, keep only PV0-compatible tracks
2. ``recluster``        anti-kt R=1.0 reclustering of small-R jets, event by event (``recluster_event``)
3. ``flatten_jets``     one row per selected large-R jet, with its constituent small-R jets ("subjets")
4. ``assign_tracks``    standard (dR < 0.4 of a subjet) and hybrid (dR < 1.0 of the large-R axis) tracks
5. ``track_observables``, ``nsubjettiness``   track-based substructure, per large-R jet
6. ``match_jets``       reco large-R jet -> closest reclustered truth large-R jet (notebook 02)

All momenta and masses in GeV. All distances dR are measured in (rapidity y, phi), like fastjet does:
every object carries a ``rap`` field (tracks with the pion mass). For tracks y and eta are practically
equal, but for a massive large-R jet the rapidity is visibly closer to zero than the pseudorapidity.
Truth information (``is_hs``, truth jets) is only used for event selection, labels and evaluation,
never as an input to a jet definition.
"""
from __future__ import annotations

import numpy as np
import awkward as ak

import common as C

PION_MASS = 0.13957  # GeV, mass hypothesis for tracks

# One colour per category, used in both notebooks (C.COLORS in fixed order).
COLOR_STD = C.COLORS[0]     # standard: tracks within dR < 0.4 of the small-R subjets
COLOR_HYB = C.COLORS[1]     # hybrid: all PV tracks within dR < 1.0 of the large-R axis
COLOR_TRUTH = C.COLORS[2]   # truth reference (reclustered TruthHSJet)
COLOR_CALO = C.COLORS[3]    # calorimeter large-R jet (reclustered EMTopo jets)
COLOR_EXTRA = C.COLORS[4]   # hybrid-only tracks (in the hybrid but not in the standard set)

SAMPLE_LABELS = {
    "ttbar": r"$t\bar{t}$, $\langle\mu\rangle=200$",
    "vbf": r"VBF, $\langle\mu\rangle=200$",
}

BRANCHES = [
    "eventNumber",
    "AntiKt4EMTopoJets_pt", "AntiKt4EMTopoJets_eta", "AntiKt4EMTopoJets_phi", "AntiKt4EMTopoJets_m",
    "Track_pt", "Track_eta", "Track_phi", "Track_z0", "Track_theta", "Track_quality", "Track_truthPart_idx",
    "Track_qOverP", "Track_var_qOverP",
    "RecoVtx_z", "RecoVtx_sumPt2", "TruthVtx_z", "TruthVtx_isHS",
    "TruthHSJet_pt", "TruthHSJet_eta", "TruthHSJet_phi", "TruthHSJet_m",
]


# =============================================================================
# 1. Reading
# =============================================================================
def rapidity(pt, eta, m):
    """Rapidity y = asinh(pz / mT) with mT = sqrt(pT^2 + m^2) (numpy or awkward arrays)."""
    return np.arcsinh(pt * np.sinh(eta) / np.sqrt(pt ** 2 + m ** 2))


def _with_rapidity(objs: ak.Array) -> ak.Array:
    """Add a ``rap`` field to a jagged collection with pt, eta, m."""
    return ak.with_field(objs, rapidity(objs.pt, objs.eta, objs.m), "rap")


def _track_record(chunk: ak.Array, mask: ak.Array, dz: ak.Array) -> ak.Array:
    """Selected tracks as records: pt, eta, rap (pion mass), phi, dz = (z0 - z_vertex) sin(theta) [mm] w.r.t. the
    selection vertex (PV0 by default) and the truth flag is_hs (= Track_truthPart_idx >= 0; evaluation only, and
    False does not mean pile-up)."""
    pt, eta = chunk.Track_pt[mask], chunk.Track_eta[mask]
    return ak.zip({
        "pt": pt, "eta": eta, "rap": rapidity(pt, eta, PION_MASS), "phi": chunk.Track_phi[mask],
        "dz": dz[mask], "is_hs": chunk.Track_truthPart_idx[mask] >= 0,
    })


def _vertex_z(chunk: ak.Array, vertex_index) -> ak.Array:
    """z of reco vertex ``vertex_index`` (int, or one index per event) per event; NaN if it does not exist."""
    vidx = ak.local_index(chunk.RecoVtx_z)
    return ak.fill_none(ak.firsts(chunk.RecoVtx_z[vidx == vertex_index]), np.nan)


def load_events(sample: str, n_events: int, require_pv0_is_hs: bool = True, trk_pt_min: float = 1.0,
                trk_max_dz_sintheta: float = 1.0, trk_max_rel_qoverp_err: float | None = 0.5,
                dz_sideband_max: float | None = None, truth_hs_vertex: bool = False,
                branches=BRANCHES, verbose: bool = True) -> ak.Array:
    """Read ``n_events`` events and return one compact record per event.

    Fields: ``eventNumber``, ``pv0_is_hs``, ``small`` (all AntiKt4EMTopoJets: pt, eta, rap, phi, m),
    ``truth`` (all TruthHSJet: pt, eta, rap, phi, m) and ``tracks``: only the PV0-compatible tracks from
    ``common.pv_track_mask`` (quality, pT > ``trk_pt_min``, |dz sin(theta)| < ``trk_max_dz_sintheta`` mm and the
    track cleaning below), see ``_track_record`` for their fields.

    Track cleaning (``max_rel_qoverp_err`` of ``common.pv_track_mask``): tracks with a poorly measured
    curvature, sigma(q/p) / |q/p| > ``trk_max_rel_qoverp_err`` (None = no cut), are dropped. They include a few
    tracks with unphysical pT (up to the PeV scale) that pass the quality flag and would dominate any track pT sum.

    ``dz_sideband_max`` (mm): if set, also return ``sideband_tracks``, the tracks *outside* the PV window with
    ``trk_max_dz_sintheta`` < |dz sin(theta)| < ``dz_sideband_max`` (same quality, pT and cleaning cuts). They are
    almost all pile-up and give a truth-free estimate of the pile-up tracks inside the window (notebook 02).

    ``truth_hs_vertex``: idealised reference that uses truth information: select the tracks w.r.t. the reco
    vertex matched to the truth hard-scatter vertex (``common.hs_vertex_index``) instead of PV0 (no tracks if
    there is none). Use it with ``require_pv0_is_hs=False``.

    With the default cuts, keeping only the PV0-compatible tracks reduces an event from ~2000 tracks to O(100).
    If ``require_pv0_is_hs``, only events where PV0 is the true hard-scatter vertex are kept.
    """
    cuts = {"min_pt": trk_pt_min, "max_rel_qoverp_err": trk_max_rel_qoverp_err}
    parts, n_read, n_pv, n_cleaned = [], 0, 0, 0
    for chunk in C.iterate_superntuple(sample, branches, n_events=n_events):
        n_read += len(chunk)
        vtx = C.hs_vertex_index(chunk) if truth_hs_vertex else 0      # 0 = PV0 (highest sum pT^2)
        pv = C.pv_track_mask(chunk, vertex_index=vtx, max_dz_sintheta=trk_max_dz_sintheta, **cuts)
        if verbose and trk_max_rel_qoverp_err is not None:   # bookkeeping: how many tracks the cleaning removes
            n_pv += ak.sum(pv)
            n_cleaned += ak.sum(C.pv_track_mask(chunk, vertex_index=vtx, max_dz_sintheta=trk_max_dz_sintheta,
                                                min_pt=trk_pt_min) & ~pv)
        dz = (chunk.Track_z0 - _vertex_z(chunk, vtx)) * np.sin(chunk.Track_theta)
        fields = {
            "eventNumber": chunk.eventNumber,
            "pv0_is_hs": C.pv0_is_hs(chunk),
            "small": _with_rapidity(C.collection(chunk, "AntiKt4EMTopoJets", ["pt", "eta", "phi", "m"])),
            "tracks": _track_record(chunk, pv, dz),
        }
        if dz_sideband_max is not None:
            outer = C.pv_track_mask(chunk, vertex_index=vtx, max_dz_sintheta=dz_sideband_max, **cuts)
            fields["sideband_tracks"] = _track_record(chunk, outer & ~pv, dz)
        if "TruthHSJet_pt" in chunk.fields:
            fields["truth"] = _with_rapidity(C.collection(chunk, "TruthHSJet", ["pt", "eta", "phi", "m"]))
        out = ak.zip(fields, depth_limit=1)
        if require_pv0_is_hs:
            out = out[out.pv0_is_hs]
        parts.append(out)
    events = parts[0] if len(parts) == 1 else ak.concatenate(parts)
    if verbose:
        print(f"read {n_read} events, kept {len(events)}"
              + (" (PV0 = truth hard-scatter vertex)" if require_pv0_is_hs else ""))
        if trk_max_rel_qoverp_err is not None:
            print(f"track cleaning removed {n_cleaned} of {n_pv + n_cleaned} vertex-compatible tracks "
                  f"({n_cleaned / max(n_pv + n_cleaned, 1):.2%}, all events)")
    return events


def select_jets(jets: ak.Array, pt_min: float, abs_eta_max: float) -> ak.Array:
    """Jets (any jagged collection with pt, eta) with pT > pt_min and |eta| < abs_eta_max."""
    return jets[(jets.pt > pt_min) & (np.abs(jets.eta) < abs_eta_max)]


# =============================================================================
# 2. Reclustering
# =============================================================================
def _jet_def(R: float):
    import fastjet

    return fastjet.JetDefinition(fastjet.antikt_algorithm, R)


def recluster_event(pt, eta, phi, m, R: float = 1.0, jet_def=None):
    """Anti-kt reclustering of the small-R jets of a single event.

    The inputs are numpy arrays of the small-R jet kinematics. Each small-R jet becomes a fastjet
    PseudoJet (px, py, pz, E) whose ``user_index`` is its position in the input, so that we know
    afterwards which small-R jets ended up in which large-R jet.

    Returns a list of ``(pt, eta, rap, phi, m, constituent_indices)``, one entry per large-R jet,
    sorted by decreasing pT (``rap`` = rapidity, the coordinate fastjet clusters in). No pT cut is applied here.
    """
    import fastjet

    jet_def = jet_def or _jet_def(R)
    pt, eta, phi, m = (np.asarray(a, dtype=np.float64) for a in (pt, eta, phi, m))
    px, py, pz, e = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta), C.energy(pt, eta, m)
    inputs = []
    for i, p4 in enumerate(zip(px.tolist(), py.tolist(), pz.tolist(), e.tolist())):
        pj = fastjet.PseudoJet(*p4)
        pj.set_user_index(i)
        inputs.append(pj)
    if not inputs:
        return []
    cs = fastjet.ClusterSequence(inputs, jet_def)
    out = []
    for jet in fastjet.sorted_by_pt(cs.inclusive_jets(0.0)):
        idx = sorted(c.user_index() for c in jet.constituents())
        out.append((jet.pt(), jet.eta(), jet.rap(), jet.phi_std(), jet.m(), idx))
    return out


def recluster(small: ak.Array, R: float = 1.0) -> ak.Array:
    """Recluster the small-R jets of every event (python loop over events, fastjet does the work).

    ``small``: jagged [event][jet] with pt, eta, phi, m (already selected, e.g. pT > 20 GeV).
    Returns jagged [event][large-R jet] records with pt, eta, rap, phi, m, ``n_subjets`` and
    ``subjet_idx`` (indices into ``small`` of the same event), sorted by pT within each event.
    """
    jet_def = _jet_def(R)
    counts = ak.to_numpy(ak.num(small.pt))
    offsets = np.concatenate([[0], np.cumsum(counts)])
    flat = {k: ak.to_numpy(ak.flatten(small[k])).astype(np.float64) for k in ("pt", "eta", "phi", "m")}
    cols = {k: [] for k in ("pt", "eta", "rap", "phi", "m")}
    sub_idx, n_sub, n_large = [], [], []
    for i in range(len(counts)):
        sl = slice(offsets[i], offsets[i + 1])
        jets = recluster_event(flat["pt"][sl], flat["eta"][sl], flat["phi"][sl], flat["m"][sl], jet_def=jet_def)
        n_large.append(len(jets))
        for pt, eta, rap, phi, m, idx in jets:
            for k, v in zip(("pt", "eta", "rap", "phi", "m"), (pt, eta, rap, phi, m)):
                cols[k].append(v)
            sub_idx += idx
            n_sub.append(len(idx))
    n_sub = np.asarray(n_sub, dtype=np.int64)
    rec = ak.zip({**{k: np.asarray(v, dtype=np.float64) for k, v in cols.items()},
                  "n_subjets": n_sub,
                  "subjet_idx": ak.unflatten(np.asarray(sub_idx, dtype=np.int64), n_sub)}, depth_limit=1)
    return ak.unflatten(rec, np.asarray(n_large, dtype=np.int64))


def flatten_jets(large: ak.Array, small: ak.Array) -> ak.Array:
    """[event][jet] -> one record per large-R jet, adding ``event`` (row index of its event)
    and ``subjets`` (its constituent small-R jets: pt, eta, rap, phi, m)."""
    event = ak.flatten(ak.broadcast_arrays(np.arange(len(large)), large.pt)[0])
    jets = ak.flatten(large)
    subjets = small[event][jets.subjet_idx]
    jets = ak.with_field(jets, event, "event")
    return ak.with_field(jets, subjets, "subjets")


def match_jets(jets: ak.Array, large: ak.Array, truth_large: ak.Array, max_dr: float = 0.75) -> dict:
    """Closest truth large-R jet (same event, dR in (y, phi)) for every reco large-R jet.

    ``large``: selected reco large-R jets [event][jet]; ``jets``: the same jets flattened with ``flatten_jets``;
    ``truth_large``: reclustered truth large-R jets [event][jet]. Returns numpy arrays (one entry per reco jet)
    ``pt``, ``eta``, ``phi``, ``m`` of the matched truth jet and ``dr``; NaN if no truth jet within ``max_dr``.
    """
    idx, dr = C.nearest_match(large.rap, large.phi, truth_large.rap, truth_large.phi)
    idx, dr = ak.flatten(idx), ak.to_numpy(ak.flatten(dr))
    ok = dr < max_dr
    cand = truth_large[jets.event]                   # [reco jet][truth jets of the same event]
    pick = ak.local_index(cand.pt) == idx
    out = {}
    for k in ("pt", "eta", "phi", "m"):
        v = ak.to_numpy(ak.fill_none(ak.firsts(cand[k][pick]), np.nan)).astype(np.float64)
        out[k] = np.where(ok, v, np.nan)
    out["dr"] = np.where(ok, dr, np.nan)
    return out


# =============================================================================
# 3. Track assignment: standard vs hybrid
# =============================================================================
def assign_tracks(jets: ak.Array, tracks: ak.Array, r_small: float = 0.4, r_large: float = 1.0) -> ak.Array:
    """Attach the tracks of each large-R jet (one record per jet, from ``flatten_jets``).

    For every track of the jet's event (``tracks``: jagged [event][track], e.g. the PV tracks):
      * ``std``: within dR < ``r_small`` of at least one constituent small-R jet (standard reclustering)
      * ``hyb``: within dR < ``r_large`` of the large-R jet axis (hybrid reclustering)
    with dR in (rapidity, phi), the metric of the anti-kt clustering. Only tracks with std or hyb are kept.
    Each track also carries ``idx`` (its index in the event's track list) and ``dr`` (distance to the
    large-R axis). A track can belong to two different large-R jets if their cones overlap.
    """
    trk = tracks[jets.event]                                     # [jet][track]: all tracks of the event
    idx = ak.local_index(trk.pt)
    dr_axis = C.delta_r(trk.rap, trk.phi, jets.rap, jets.phi)   # [jet][track]
    dr_sub = C.pairwise_delta_r(trk.rap, trk.phi, jets.subjets.rap, jets.subjets.phi)  # [jet][track][subjet]
    dr_sub = ak.fill_none(ak.min(dr_sub, axis=-1), np.inf)
    std, hyb = dr_sub < r_small, dr_axis < r_large
    fields = {k: trk[k] for k in trk.fields}
    fields.update({"idx": idx, "dr": dr_axis, "std": std, "hyb": hyb})
    out = ak.zip(fields)
    return ak.with_field(jets, out[std | hyb], "tracks")


# =============================================================================
# 4. Track-based observables
# =============================================================================
def _four_vectors(trk):
    px, py = trk.pt * np.cos(trk.phi), trk.pt * np.sin(trk.phi)
    pz = trk.pt * np.sinh(trk.eta)
    e = np.sqrt(px ** 2 + py ** 2 + pz ** 2 + PION_MASS ** 2)
    return px, py, pz, e


def track_observables(trk: ak.Array) -> dict:
    """Per-jet track quantities from a jagged [jet][track] array (pt, eta, phi, is_hs).

    Returns numpy arrays: ``n`` (multiplicity), ``sumpt`` (scalar pT sum), ``pt`` and ``m`` (pT and mass
    of the 4-vector sum, pion mass hypothesis) and ``hs_frac`` (fraction of the scalar pT sum carried by
    tracks matched to a stored hard-scatter truth particle; truth, for evaluation only; NaN for 0 tracks).
    Unmatched tracks are not necessarily pile-up: many genuine hard-scatter tracks have no TruthPart link.
    """
    px, py, pz, e = _four_vectors(trk)
    sx, sy, sz, se = (ak.to_numpy(ak.sum(a, axis=1)) for a in (px, py, pz, e))
    sumpt = ak.to_numpy(ak.sum(trk.pt, axis=1))
    hs_pt = ak.to_numpy(ak.sum(trk.pt * trk.is_hs, axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        hs_frac = np.where(sumpt > 0, hs_pt / sumpt, np.nan)
    return {
        "n": ak.to_numpy(ak.num(trk.pt)),
        "sumpt": sumpt,
        "pt": np.hypot(sx, sy),
        "m": np.sqrt(np.maximum(se ** 2 - sx ** 2 - sy ** 2 - sz ** 2, 0.0)),
        "hs_frac": hs_frac,
    }


def nsubjettiness(trk: ak.Array, n_max: int = 3, beta: float = 1.0, r0: float = 1.0) -> np.ndarray:
    """N-subjettiness tau_1..tau_{n_max} of each jet, computed from its tracks.

    tau_N = sum_k pT_k * min_a dR(k, a)^beta / (sum_k pT_k * r0^beta), with the N axes from exclusive
    kt clustering of the tracks (E-scheme, fastjet). Distances in (rapidity, phi).
    Returns an array of shape (n_jets, n_max); tau_N = 0 if the jet has <= N tracks, NaN if it has none.
    """
    import fastjet

    kt_def = fastjet.JetDefinition(fastjet.kt_algorithm, fastjet.JetDefinition.max_allowable_R)
    counts = ak.to_numpy(ak.num(trk.pt))
    offsets = np.concatenate([[0], np.cumsum(counts)])
    px, py, pz, e = (ak.to_numpy(ak.flatten(a)).astype(np.float64) for a in _four_vectors(trk))
    pt = np.hypot(px, py)
    rap = 0.5 * np.log((e + pz) / (e - pz))
    phi = np.arctan2(py, px)
    taus = np.full((len(counts), n_max), np.nan)
    for i, n in enumerate(counts):
        if n == 0:
            continue
        sl = slice(offsets[i], offsets[i + 1])
        cs = fastjet.ClusterSequence(
            [fastjet.PseudoJet(*p4) for p4 in zip(px[sl].tolist(), py[sl].tolist(), pz[sl].tolist(), e[sl].tolist())],
            kt_def)
        d0 = pt[sl].sum() * r0 ** beta
        for N in range(1, n_max + 1):
            if n <= N:
                taus[i, N - 1] = 0.0
                continue
            axes = cs.exclusive_jets(N)
            a_rap = np.array([a.rap() for a in axes])
            a_phi = np.array([a.phi_std() for a in axes])
            dr = np.sqrt((rap[sl, None] - a_rap[None, :]) ** 2 + C.delta_phi(phi[sl, None], a_phi[None, :]) ** 2)
            taus[i, N - 1] = np.sum(pt[sl] * dr.min(axis=1) ** beta) / d0
    return taus


def bootstrap_ratio_err(num, den, n_boot: int = 200, seed: int = 1) -> float:
    """Statistical uncertainty of sum(num) / sum(den), from resampling the entries (e.g. jets) with replacement.
    Use it for ratios of sums over jets, where both sums fluctuate (a few hard tracks can dominate a pT sum)."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    if len(num) < 2:
        return np.nan
    idx = np.random.default_rng(seed).integers(0, len(num), size=(n_boot, len(num)))
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(np.nanstd(num[idx].sum(axis=1) / den[idx].sum(axis=1)))


def safe_ratio(num, den):
    """num / den with NaN where den <= 0 (e.g. tau32 = tau3 / tau2)."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


# =============================================================================
# 5. Plotting helpers
# =============================================================================
def hist1d(ax, x, bins, label=None, color=None, ls="-", norm=True, **kw):
    """Step histogram (lw 2) of the finite values of x; with ``norm=True`` each bin shows the fraction of the entries.
    The legend entry is drawn as a line (not as a box) and the x range is set to the bin range."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    w = np.full(len(x), 1.0 / max(len(x), 1)) if norm else None
    out = ax.hist(x, bins=bins, weights=w, histtype="step", lw=2, color=color, ls=ls, **kw)
    if label is not None:
        ax.plot([], [], color=color, ls=ls, lw=2, label=label)
    ax.set_xlim(bins[0], bins[-1])
    return out


def add_text(ax, lines, x=0.04, y=0.86, **kw):
    """Small multi-line annotation (e.g. the jet selection) in the top-left corner of the axes, below the
    'ATLAS Simulation Internal' label of ``common.atlas_label`` (leave head room with ``ax.set_ylim``)."""
    ax.text(x, y, "\n".join(lines) if not isinstance(lines, str) else lines, transform=ax.transAxes,
            ha="left", va="top", fontsize="small", **kw)


def _circle(ax, rap, phi, r, **kw):
    """Circle of radius r in (y, phi), repeated at phi +- 2 pi so that it wraps around."""
    from matplotlib.patches import Circle

    for shift in (-2 * np.pi, 0.0, 2 * np.pi):
        ax.add_patch(Circle((rap, phi + shift), r, fill=False, **kw))


def event_display(ax, small, large, tracks, std_idx, hyb_idx, truth=None, r_small=0.4, r_large=1.0,
                  y_max=4.0):
    """Rapidity-phi display of one event (the plane in which the jets are clustered).

    small / large: records (pt, rap, phi) of the small-R input jets and of the selected large-R jets;
    tracks: the event's PV tracks; std_idx / hyb_idx: indices (into tracks) of the standard and hybrid
    tracks of the selected large-R jets; truth: optional truth HS jets (drawn as crosses).
    Returns the legend handles.
    """
    from matplotlib.lines import Line2D

    pt, rap, phi = (np.asarray(tracks[k]) for k in ("pt", "rap", "phi"))
    std = np.zeros(len(pt), bool)
    std[np.asarray(std_idx, dtype=int)] = True
    hyb = np.zeros(len(pt), bool)
    hyb[np.asarray(hyb_idx, dtype=int)] = True
    extra = hyb & ~std
    other = ~(std | hyb)
    size = 4 + 6 * np.clip(pt, 0, 30)   # marker area grows with track pT (saturates at 30 GeV)
    handles = []
    for sel, color, label in [(other, "0.75", "other PV tracks"), (std, COLOR_STD, "standard tracks"),
                              (extra, COLOR_EXTRA, "hybrid-only tracks")]:
        ax.scatter(rap[sel], phi[sel], s=size[sel], color=color, lw=0)
        handles.append(Line2D([], [], ls="", marker="o", ms=7, color=color, label=label))
    for j in small:
        _circle(ax, float(j.rap), float(j.phi), r_small, color="k", lw=1.2, ls="--")
    for j in large:
        _circle(ax, float(j.rap), float(j.phi), r_large, color="k", lw=2.0)
    handles += [Line2D([], [], color="k", lw=1.2, ls="--", label=f"small-R jets (R = {r_small})"),
                Line2D([], [], color="k", lw=2.0, label=f"large-R jets (R = {r_large})")]
    if truth is not None and len(truth) > 0:
        ax.scatter(np.asarray(truth.rap), np.asarray(truth.phi), marker="x", s=60, color=COLOR_TRUTH, lw=2)
        handles.append(Line2D([], [], ls="", marker="x", ms=8, mew=2, color=COLOR_TRUTH, label="truth HS jets"))
    ax.set_xlim(-y_max, y_max)
    ax.set_ylim(-np.pi, np.pi)
    ax.set_aspect("equal")
    ax.set_xlabel(r"Rapidity $y$ (tracks: $y \approx \eta$)")
    ax.set_ylabel(r"$\phi$ [rad]")
    return handles
