#!/usr/bin/env python3
"""
make_rad_curvature.py

Measures the opening angle and radius of curvature of a simulated bent radio jet from a single AREPO snapshot, via a mock synchrotron projection.

Always runs a 3D-PCA + azimuthal phi sweep: 3D PCA finds the jet axis, bending-plane sweep axis and bend-plane normal once from the snapshot's
jet-tracer particles, then the line of sight is swept azimuthally around the jet axis from 0 -> 180 deg. SLURM array index = phi index.

--phi-index 0 (with the default --n-phi, or --n-phi 1) gives phi=0, i.e. a line of sight along the bend-plane normal -- the "face-on" view of the
bend, used whenever you just want the true bent-plane view of a jet rather than a full viewing-angle sweep.

Meant to be driven by a per-run shell config (SNAP_FILE, RCUT_MPC, etc.) that sets these same options; see your job configs for the full set.

Usage example:
  python make_rad_curvature.py --snap-file snap_050.hdf5 \
    --phi-index 5 --n-phi 30 --out-file ./out.csv
"""

import argparse
import os
import h5py
import numpy as np
import scipy.ndimage as nd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import colors
from sklearn.decomposition import PCA
import yt
from unyt import unyt_array

# ─────────────────────────────────────────────
# Unit constants (overwritten from the snapshot header at load time)
# ─────────────────────────────────────────────
UnitLength_in_cm         = 3.0856e21
UnitMass_in_g            = 1.989e43
UnitVelocity_in_cm_per_s = 1.0e5
jet_thres                = 1e-4   # P_CR / P_TH threshold used to select "jet" gas

# ─────────────────────────────────────────────
# yt field definitions
# ─────────────────────────────────────────────
def _emission_per_volume(field, data):
    """Mock 150 MHz synchrotron emissivity per unit volume, jet gas only."""
    Bfield_to_cgs  = UnitVelocity_in_cm_per_s * UnitMass_in_g**0.5 / UnitLength_in_cm**1.5
    gauss_to_Tesla = 1e-4
    nu  = 150e6; sp = 1.0; p = 2.0 * sp + 1.0; ap = 0.269
    e_rest_mass_GeV = 511e-6; Xe = 0.01
    E1  = 10  * e_rest_mass_GeV
    E2  = 1e6  * e_rest_mass_GeV
    erg_per_GeV = 1.602176634e-3

    B_code = data[("PartType0", "MagneticField")]
    B      = np.linalg.norm(B_code, axis=1) * Bfield_to_cgs * gauss_to_Tesla

    eps_cr = data[("PartType0", "CosmicRaySpecificEnergy")].in_units("erg/g")
    rho    = data[("PartType0", "Density")].in_units("g/cm**3")
    u_e_erg = Xe * rho * eps_cr
    u_e_GeV = u_e_erg / erg_per_GeV

    if np.isclose(p, 2.0):
        kappa = u_e_GeV / np.log(E2 / E1)
    else:
        kappa = u_e_GeV * (p - 2.0) / (E1**(2.0 - p) - E2**(2.0 - p))

    factor = 2.344e-25 * ap * kappa * (3.217e17 ** sp)
    j_nu   = factor * (B ** (sp + 1.0)) * (nu ** (-sp)) / (4.0 * np.pi)

    Pressure_to_cgs = UnitVelocity_in_cm_per_s**2 * UnitMass_in_g / UnitLength_in_cm**3
    gamma = 5/3; gamma_CR = 4/3
    IE_raw  = data["PartType0", "InternalEnergy"][:]
    rho_raw = data["PartType0", "Density"][:]
    CR_raw  = data["PartType0", "CosmicRaySpecificEnergy"][:] * rho_raw
    P_TH    = rho_raw * (gamma - 1)    * IE_raw  * Pressure_to_cgs
    P_CR    = CR_raw  * (gamma_CR - 1) * Pressure_to_cgs
    idx     = np.where(P_CR / P_TH >= jet_thres)[0]
    emiss   = np.zeros_like(j_nu); emiss[idx] = j_nu[idx]
    return data.ds.arr(emiss, "W/cm**3/Hz/sr")


def _selfdefined_jet_tracer(field, data):
    """Per-particle jet tracer value X_j = P_CR / P_TH, zeroed below jet_thres."""
    Pressure_to_cgs = UnitVelocity_in_cm_per_s**2 * UnitMass_in_g / UnitLength_in_cm**3
    gamma = 5/3; gamma_CR = 4/3
    IE  = data["PartType0", "InternalEnergy"][:]
    rho = data["PartType0", "Density"][:]
    CR  = data["PartType0", "CosmicRaySpecificEnergy"][:] * rho
    P_TH = rho * (gamma - 1) * IE * Pressure_to_cgs
    P_CR = CR  * (gamma_CR - 1) * Pressure_to_cgs
    B    = np.linalg.norm(data["PartType0", "MagneticField"][:], axis=1)
    idx  = np.where(P_CR / P_TH >= jet_thres)[0]
    out  = np.zeros(len(rho))
    out[idx] = (P_CR / P_TH)[idx]
    return data.ds.arr(out, "")


def _compute_jt_raw(f):
    """Recompute the X_j = P_CR / P_TH jet tracer directly from an h5py file handle."""
    Pressure_to_cgs = UnitVelocity_in_cm_per_s**2 * UnitMass_in_g / UnitLength_in_cm**3
    gamma = 5/3; gamma_CR = 4/3
    rho = f['PartType0']['Density'][:].astype(float)
    IE  = f['PartType0']['InternalEnergy'][:].astype(float)
    CR  = f['PartType0']['CosmicRaySpecificEnergy'][:].astype(float)
    P_TH = rho * (gamma - 1)    * IE  * Pressure_to_cgs
    P_CR = rho * CR * (gamma_CR - 1)  * Pressure_to_cgs
    return np.where(P_TH > 0, P_CR / P_TH, 0.0)


# ─────────────────────────────────────────────
# 3D PCA helpers (jet axis from raw particle data)
# ─────────────────────────────────────────────
def pca3d_jet_geometry(f, jet_thres=1e-4, R_pca_mpc=0.4,
                       tracer_frac=0.0, use_minor_axis_3d=True):
    """
    Find the 3D jet axis, bending-plane sweep axis, and bend-plane normal
    from raw particle data, via a weighted PCA of jet-tracer particles
    around their own centroid.

    use_minor_axis_3d=True treats the PCA minor axis as the jet axis and the
    major axis as the sweep axis (appropriate for strongly bent jets, where
    the lobes are wider than they are elongated along the jet direction);
    False swaps the two (appropriate for lightly bent jets).

    Returns (jet_axis, sweep_axis, bend_normal, centroid, pca_var), all unit
    vectors except centroid (kpc) and pca_var (explained variance ratios).
    """
    coords_all = f['PartType0']['Coordinates'][:].astype(float)
    jt_all = _compute_jt_raw(f)

    mask_tracer = jt_all >= jet_thres
    if mask_tracer.sum() < 10:
        raise RuntimeError(f"Too few tracer particles (N={mask_tracer.sum()}) for 3D PCA.")

    centroid = np.average(coords_all[mask_tracer], axis=0, weights=jt_all[mask_tracer])
    print(f"  3D PCA centroid: {centroid} kpc")

    r_centroid = np.linalg.norm(coords_all - centroid[None, :], axis=1)
    mask_pca = mask_tracer & (r_centroid <= R_pca_mpc * 1000.0)

    if mask_pca.sum() < 50:
        print("  Warning: <50 particles, relaxing to tracer-only.")
        mask_pca = mask_tracer

    jt_max = np.max(jt_all[mask_pca])
    if jt_max > 0 and tracer_frac > 0:
        mask_pca = mask_pca & (jt_all >= tracer_frac * jt_max)

    if mask_pca.sum() < 50:
        mask_pca = mask_tracer & (r_centroid <= R_pca_mpc * 1000.0)

    coords_pca = coords_all[mask_pca]
    w_pca = jt_all[mask_pca]

    X = coords_pca - np.mean(coords_pca, axis=0, keepdims=True)
    Xw = X * np.sqrt(np.clip(w_pca, 0, np.inf) + 1e-30)[:, None]

    pca = PCA(n_components=3).fit(Xw)
    pca_axes = pca.components_
    pca_var = pca.explained_variance_ratio_

    e_major = pca_axes[0] / np.linalg.norm(pca_axes[0])
    e_minor = pca_axes[1] / np.linalg.norm(pca_axes[1])

    if use_minor_axis_3d:
        jet_axis = e_minor
        sweep_axis = e_major
    else:
        jet_axis = e_major
        sweep_axis = e_minor

    bend_normal = np.cross(jet_axis, sweep_axis)
    bend_normal /= np.linalg.norm(bend_normal)

    print(f"  3D PCA var: {pca_var}")
    print(f"  jet_axis   = {jet_axis}")
    print(f"  sweep_axis = {sweep_axis}")
    print(f"  bend_normal= {bend_normal}")

    return jet_axis, sweep_axis, bend_normal, centroid, pca_var


def rotate_L_azimuthal(L, jet_axis, angle_deg):
    """Rotate line-of-sight vector L around jet_axis by angle_deg (Rodrigues)."""
    theta = np.deg2rad(angle_deg)
    k     = np.asarray(jet_axis, float); k = k / np.linalg.norm(k)
    L     = np.asarray(L,        float); L = L / np.linalg.norm(L)
    L_rot = (L * np.cos(theta)
             + np.cross(k, L) * np.sin(theta)
             + k * np.dot(k, L) * (1 - np.cos(theta)))
    return L_rot / np.linalg.norm(L_rot)


# ─────────────────────────────────────────────
# 2D pixel-space helpers
# ─────────────────────────────────────────────
def fit_weighted_circle(x, y, w):
    """Algebraic weighted least-squares circle fit; returns (xc, yc, radius)."""
    x = np.asarray(x, float); y = np.asarray(y, float); w = np.asarray(w, float)
    X  = np.vstack([x, y, np.ones_like(x)]).T
    b  = -(x**2 + y**2)
    p, *_ = np.linalg.lstsq(X * w[:, None], b * w, rcond=None)
    A, B, C = p
    xc = -A / 2.0; yc = -B / 2.0
    r2 = xc**2 + yc**2 - C
    return xc, yc, (np.sqrt(r2) if r2 > 0 else np.nan)


def mpc_to_pix(R_mpc, d_kpc):
    return (1000.0 * float(R_mpc)) / float(d_kpc)


def rotate_point_about_center_ndrotate(x, y, angle_deg, nx, ny):
    """Rotate a pixel coordinate the same way scipy.ndimage.rotate rotates the image."""
    cx = (nx - 1) / 2.0; cy = (ny - 1) / 2.0
    th = np.deg2rad(angle_deg)
    xr = x - cx; yr = -(y - cy)
    xr2 =  np.cos(th) * xr - np.sin(th) * yr
    yr2 =  np.sin(th) * xr + np.cos(th) * yr
    return float(cx + xr2), float(cy - yr2)


def _compute_dkpc_from_prj(prj, nx, ny):
    """Average pixel scale (kpc/pixel) of a yt projection's field-of-view."""
    dx = (float(prj.xlim[1]) - float(prj.xlim[0])) / nx
    dy = (float(prj.ylim[1]) - float(prj.ylim[0])) / ny
    return 0.5 * (dx + dy)


def closest_pixel_to_bh_from_mask(mask, x_bh, y_bh, radio_img=None, tie_break_with_radio=True):
    """Pixel in `mask` closest to the projected BH position; ties broken by peak radio brightness."""
    ny, nx = mask.shape
    X, Y   = np.meshgrid(np.arange(nx), np.arange(ny))
    R      = np.sqrt((X - x_bh)**2 + (Y - y_bh)**2)
    if not np.any(mask):
        return float(x_bh), float(y_bh)
    Rm   = np.where(mask, R, np.inf)
    rmin = np.nanmin(Rm)
    cand = mask & (np.abs(R - rmin) <= 1e-9)
    if cand.sum() == 1 or not tie_break_with_radio or radio_img is None:
        jj, ii = np.argwhere(cand)[0]
        return float(ii), float(jj)
    jj, ii = np.unravel_index(np.nanargmax(np.where(cand, radio_img, -np.inf)), mask.shape)
    return float(ii), float(jj)


# ─────────────────────────────────────────────
# 2D PCA alignment (image-plane jet orientation)
# ─────────────────────────────────────────────
def _alignment_angle_pca_auto(mask_base, x_core, y_core, d_kpc, radio_img,
                              R_list=(0.01, 0.02, 0.05, 0.07, 0.10, 0.15, 0.20),
                              pct_list=(0,), pca_axis='major', do_manual_pca=False,
                              R_pca_mpc=0.2):
    """
    2D PCA jet-orientation angle, searched automatically over a grid of
    aperture radii (R_list) and brightness percentile cuts (pct_list),
    picking whichever (R, pct) combination gives the cleanest (highest
    explained-variance-ratio, penalized for very small pixel counts) fit.

    Set do_manual_pca=True to use a single fixed aperture (R_pca_mpc)
    instead of searching R_list.
    """
    ny, nx = radio_img.shape
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny))
    pos = radio_img[np.isfinite(radio_img) & (radio_img > 0)]

    best = None
    if do_manual_pca:
        R_list = (R_pca_mpc,)
    print("R list: ", R_list)
    for pct in pct_list:
        thr = np.nanpercentile(pos, pct)
        mask = (np.isfinite(radio_img) & (radio_img > 0) & (radio_img >= thr))

        for R_mpc in R_list:
            Rpix = mpc_to_pix(R_mpc, d_kpc)
            m = mask & (np.sqrt((X - x_core)**2 + (Y - y_core)**2) <= Rpix)
            ys, xs = np.where(m)

            if xs.size < 30:
                continue

            print(f"R_mpc={R_mpc:.2f} pct={pct}: N={xs.size} "
                  f"x=[{xs.min():.0f},{xs.max():.0f}] "
                  f"y=[{ys.min():.0f},{ys.max():.0f}] "
                  f"radio_range=[{radio_img[ys, xs].min():.2e},{radio_img[ys, xs].max():.2e}]")

            pts = np.vstack([xs, ys]).T.astype(float)
            w = radio_img[ys, xs]
            w = np.clip(w, 0, np.nanpercentile(w, 99.5))
            w = w / (np.nanmax(w) + 1e-30)

            mu = np.average(pts, axis=0, weights=w)
            ptsW = (pts - mu) * np.sqrt(w[:, None]) ** 0.25
            pca = PCA(n_components=2).fit(ptsW)

            if pca_axis == 'major':
                ux, uy = pca.components_[0]
            else:
                ux, uy = pca.components_[1]

            ratio = pca.explained_variance_ratio_[0]
            score = ratio - 0.15 * abs(np.log10(xs.size / 300))
            angle = np.degrees(np.arctan2(uy, ux))

            if best is None or score > best["score"]:
                best = dict(angle_deg=angle, phi=angle, axis_vec=(ux, uy),
                            score=score, ratio=ratio, npix=xs.size,
                            R_pca_mpc=R_mpc, pct=pct)

    if best is None:
        raise RuntimeError("Auto PCA failed: no valid mask/radius combo.")

    ux, uy = best["axis_vec"]
    print(f"  PCA ratio={best['ratio']:.3f} angle={best['angle_deg']:.1f} deg "
          f"ux={ux:.3f} uy={uy:.3f}")
    print("AUTO PCA:", best)
    return best

def compute_vhat_frb_from_BHvel(BH_vel_3, normal, north_vector):
    """Project the BH's 3D velocity onto the FRB image plane, as a unit vector."""
    n     = np.asarray(normal, float); n = n / (np.linalg.norm(n) + 1e-30)
    north = np.asarray(north_vector, float)
    up    = north - np.dot(north, n) * n; up = up / np.linalg.norm(up)
    right = np.cross(up, n);              right = right / np.linalg.norm(right)
    vec   = np.array([np.dot(np.asarray(BH_vel_3, float), right),
                      np.dot(np.asarray(BH_vel_3, float), up)])
    return vec / np.linalg.norm(vec)


def _alignment_angle_bhvel(vhat_frb):
    vx, vy = np.asarray(vhat_frb, float) / np.linalg.norm(vhat_frb)
    phi    = np.degrees(np.arctan2(vy, vx))
    return float(-phi), (float(vx), float(vy)), float(phi)


def fix_pca_90deg_with_bhvel(angle_deg, vhat_frb):
    """
    After PCA chooses a rotation angle, check where the projected BH velocity
    ends up in the rotated frame.

    If it is more vertical than horizontal, add/subtract 90 deg so that the
    BH-velocity direction is horizontal.

    Parameters
    ----------
    angle_deg : float
        Current PCA-based image rotation angle in degrees, for nd.rotate.
    vhat_frb : array-like, shape (2,)
        Projected BH velocity direction in FRB basis [vx, vy].

    Returns
    -------
    angle_fixed : float
        Possibly corrected rotation angle.
    vrot : ndarray, shape (2,)
        BH velocity direction after the corrected rotation.
    did_flip_90 : bool
        Whether a 90 degree correction was applied.
    """
    v = np.asarray(vhat_frb, float)
    v /= (np.linalg.norm(v) + 1e-30)

    th = np.deg2rad(angle_deg)
    c, s = np.cos(th), np.sin(th)
    R2 = np.array([[c, -s],
                   [s,  c]])

    vrot = R2 @ v
    print(f"  vrot=({vrot[0]:.3f},{vrot[1]:.3f})")

    # already mostly horizontal
    if abs(vrot[0]) >= abs(vrot[1]):
        return angle_deg, vrot, False

    # try both 90-degree options and pick the one that maximizes |x|
    candidates = [angle_deg + 90.0, angle_deg - 90.0]
    best_angle = angle_deg
    best_vrot = vrot
    best_score = abs(vrot[0])

    for ang in candidates:
        th = np.deg2rad(ang)
        c, s = np.cos(th), np.sin(th)
        R2 = np.array([[c, -s],
                       [s,  c]])
        vv = R2 @ v
        score = abs(vv[0])
        if score > best_score:
            best_score = score
            best_angle = ang
            best_vrot = vv

    return best_angle, best_vrot, (best_angle != angle_deg)


# ─────────────────────────────────────────────
# Projection builder
# ─────────────────────────────────────────────
def make_projection(ds, snap_path, L, north_vector,
                    width_Mpc, disk_radius_Mpc, disk_height_Mpc,
                    center_kpc=None, buff_size=None):
    with h5py.File(snap_path, "r") as f:
        BH_coord = unyt_array(f["PartType5"]["Coordinates"][0], "kpc")

    if center_kpc is not None:
        center = ds.arr(center_kpc, "kpc")
    else:
        center = ds.sphere(BH_coord, (1.0, "Mpc")).center

    slab = ds.disk(center, list(L),
                   (disk_radius_Mpc, "Mpc"), (disk_height_Mpc, "Mpc"))
    fields = [("PartType0", "EmissionperVolume"), ("PartType0", "SelfDefinedJT")]

    proj_kwargs = dict(
        width=(width_Mpc, "Mpc"),
        center=center,
        data_source=slab,
        north_vector=list(north_vector),
    )
    if buff_size is not None:
        proj_kwargs["buff_size"] = buff_size
    prj = yt.OffAxisProjectionPlot(ds, list(L), fields, **proj_kwargs)
    return prj


def load_ds_and_fields(snap_path):
    """Load yt dataset, set unit globals from the snapshot header, add custom fields."""
    global UnitVelocity_in_cm_per_s, UnitLength_in_cm, UnitMass_in_g
    ds = yt.load(snap_path)
    with h5py.File(snap_path, "r") as f:
        UnitVelocity_in_cm_per_s = float(f["Header"].attrs.get(
            "UnitVelocity_in_cm_per_s", UnitVelocity_in_cm_per_s))
        UnitLength_in_cm         = float(f["Header"].attrs.get(
            "UnitLength_in_cm",         UnitLength_in_cm))
        UnitMass_in_g            = float(f["Header"].attrs.get(
            "UnitMass_in_g",            UnitMass_in_g))
    ds.add_field(("PartType0", "EmissionperVolume"),
                 function=_emission_per_volume,
                 units="W/cm**3/Hz/sr", sampling_type="local", force_override=True)
    ds.add_field(("PartType0", "SelfDefinedJT"),
                 function=_selfdefined_jet_tracer,
                 units="", sampling_type="local", force_override=True)
    return ds


# ─────────────────────────────────────────────
# Spine / curvature geometry
# ─────────────────────────────────────────────
def spine_straightness_limit(x, y, d_kpc, cut=0.035, opening_angle_deg=0):
    """
    Fit a line through the spine points and measure how straight it is.
    Returns whether the spine counts as "nearly straight" (below 'cut', or
    opening angle > 171 deg), the straightness ratio, a conservative lower
    limit on the radius of curvature for that case, and the fit's RMS (pix).
    """
    pts = np.vstack([x, y]).T.astype(float)
    mu = pts.mean(axis=0)
    X = pts - mu

    _, _, vh = np.linalg.svd(X, full_matrices=False)

    line_dir = vh[0]
    normal = np.array([-line_dir[1], line_dir[0]])

    dist = X @ normal
    rms_pix = float(np.sqrt(np.mean(dist**2)))
    max_dev_pix = float(np.nanmax(np.abs(dist)))

    along = X @ line_dir
    length_pix = float(along.max() - along.min())

    straightness = rms_pix / (length_pix + 1e-30)
    nearly_straight = straightness < cut or opening_angle_deg > 171.0

    max_dev_kpc = max_dev_pix * d_kpc
    length_kpc = length_pix * d_kpc

    # Lower limit on R_curv from max deviation (more conservative than RMS)
    R_lower_kpc = (length_kpc)**2 / (8.0 * max_dev_kpc + 1e-30)

    return nearly_straight, straightness, R_lower_kpc, rms_pix


def angle_between_tails_deg(spine_x, spine_y, x_core, y_core, n_tail=5):
    """Opening angle between the two tails, each represented by the mean of its first/last n_tail spine points."""
    spine_x = np.asarray(spine_x, float)
    spine_y = np.asarray(spine_y, float)

    n_points = spine_x.size
    if n_points < 4:
        return np.nan, None, None

    # Use at most half the available points for each tail
    n_tail_use = min(n_tail, n_points // 2)
    if n_tail_use < 2:
        return np.nan, None, None

    p1 = np.array([
        np.nanmean(spine_x[:n_tail_use]),
        np.nanmean(spine_y[:n_tail_use]),
    ])
    p2 = np.array([
        np.nanmean(spine_x[-n_tail_use:]),
        np.nanmean(spine_y[-n_tail_use:]),
    ])

    core = np.array([x_core, y_core], dtype=float)
    v1 = p1 - core
    v2 = p2 - core
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)

    if not np.isfinite(n1) or not np.isfinite(n2) or n1 == 0 or n2 == 0:
        return np.nan, p1, p2

    cosang = np.dot(v1, v2) / (n1 * n2)
    cosang = np.clip(cosang, -1.0, 1.0)
    theta_deg = np.degrees(np.arccos(cosang))

    return float(theta_deg), p1, p2

# ─────────────────────────────────────────────
# Core 2D curvature analysis
# ─────────────────────────────────────────────
def curvature_from_radio_tracer_single(
    radio_img, jet_img, prj,
    align_mode="pca", vhat_frb=None,
    R_pca_mpc=0.40, R_cut_mpc=0.30, pca_axis='major',
    half_peak_frac=0.0, min_valid_pix_in_row=3, cf_power=0.5,
    return_debug=True, switch_pca_90deg=False, do_manual_pca=False,
    LIMIT_RCUT=False, override_angle_deg=None,
):
    """
    Given a mock radio-emission image and a co-aligned jet-tracer image for
    one line of sight, find the jet orientation, rotate the jet horizontal,
    extract a brightness-weighted spine, and fit the opening angle and
    radius of curvature.

    Returns a dict of results; with return_debug=True it also includes the
    rotated images and spine points needed to make a diagnostic plot.
    """
    radio_img = np.asarray(radio_img); jet_img = np.asarray(jet_img)
    ny, nx    = radio_img.shape
    d_kpc     = _compute_dkpc_from_prj(prj, nx, ny)
    x_bh      = (nx - 1) / 2.0; y_bh = (ny - 1) / 2.0

    mask_jet = np.isfinite(jet_img) & (jet_img >= jet_thres)
    x_core, y_core = closest_pixel_to_bh_from_mask(
        mask_jet, x_bh, y_bh, radio_img=radio_img, tie_break_with_radio=False)

    if override_angle_deg is not None:
        # Trust the angle already accepted into the production sweep CSV
        # for this phi instead of re-deriving it live. The forced-manual-
        # PCA aperture can give a near-circular (unstable) point
        # distribution for some phi values, landing the live angle well
        # off from the value the accepted run actually converged to.
        angle_deg = float(override_angle_deg)
        axis_vec = (np.nan, np.nan)
        phi = np.nan
        did_flip_90 = None
        vrot_checked = None
        axis_label = f"saved production angle = {angle_deg:.2f} deg"
        print(f"using saved production rotate_deg = {angle_deg:.2f} "
              "(skipping live PCA angle derivation)")

    elif align_mode == "pca":
        print(f"  core=({x_core:.1f},{y_core:.1f})  BH=({x_bh:.1f},{y_bh:.1f})")
        best = _alignment_angle_pca_auto(
            mask_base=mask_jet,
            x_core=x_core,
            y_core=y_core,
            d_kpc=d_kpc,
            radio_img=radio_img,
            pca_axis=pca_axis,
            do_manual_pca=do_manual_pca,
            R_pca_mpc=R_pca_mpc,
        )
        angle_deg = best["angle_deg"]
        axis_vec = best["axis_vec"]
        phi = best["phi"]

        did_flip_90 = False
        vrot_checked = None

        if switch_pca_90deg:
            if vhat_frb is None:
                raise RuntimeError("switch_pca_90deg=True requires vhat_frb.")
            angle_deg, vrot_checked, did_flip_90 = fix_pca_90deg_with_bhvel(
                angle_deg, vhat_frb
            )
        axis_label = f"PCA(mask) (ux,uy)=({axis_vec[0]:.3f},{axis_vec[1]:.3f})"

    elif align_mode == "bhvel":
        if vhat_frb is None:
            raise RuntimeError("align_mode='bhvel' requires vhat_frb.")
        angle_deg, axis_vec, phi = _alignment_angle_bhvel(vhat_frb)
        axis_label = f"BH vhat_frb (vx,vy)=({axis_vec[0]:.3f},{axis_vec[1]:.3f})"
    else:
        raise ValueError("align_mode must be 'pca' or 'bhvel'")

    radio_rot  = nd.rotate(radio_img, angle_deg, reshape=False, order=1)
    tracer_rot = nd.rotate(jet_img,   angle_deg, reshape=False, order=1)
    x_core_rot, y_core_rot = rotate_point_about_center_ndrotate(
        x_core, y_core, angle_deg, nx, ny)

    # Make sure the jet points right (toward +x) rather than left after rotation
    _m = np.isfinite(tracer_rot) & (tracer_rot >= jet_thres)
    if _m.any() and np.where(_m)[1].mean() < x_core_rot:
        angle_deg += 180.0
        radio_rot  = nd.rotate(radio_img, angle_deg, reshape=False, order=1)
        tracer_rot = nd.rotate(jet_img,   angle_deg, reshape=False, order=1)
        x_core_rot, y_core_rot = rotate_point_about_center_ndrotate(
            x_core, y_core, angle_deg, nx, ny)

    Xr, Yr    = np.meshgrid(np.arange(nx), np.arange(ny))
    R_cut_pix = mpc_to_pix(R_cut_mpc, d_kpc)
    Rrot      = np.sqrt((Xr - x_core_rot)**2 + (Yr - y_core_rot)**2)
    mask_use  = (Rrot <= R_cut_pix) & np.isfinite(radio_rot)

    vals = radio_rot[mask_use & (radio_rot > 0)]
    if vals.size == 0:
        raise RuntimeError("No positive radio pixels inside R_cut.")
    thr = float(half_peak_frac * np.nanmax(vals))

    # Brightness-weighted spine: one centroid x-position per row
    spine_x, spine_y, spine_w = [], [], []
    for j in range(ny):
        I_row = radio_rot[j, :]
        valid = mask_use[j, :] & np.isfinite(I_row) & (I_row >= thr)
        if valid.sum() < min_valid_pix_in_row:
            continue
        cols = np.arange(nx)[valid]; I = I_row[valid]; It = I.sum()
        if It <= 0:
            continue
        spine_x.append((cols * I).sum() / It)
        spine_y.append(j)
        spine_w.append(It)

    spine_x = np.asarray(spine_x, float)
    spine_y = np.asarray(spine_y, float)
    spine_w = np.asarray(spine_w, float)
    w_fit = (np.clip(spine_w, 0, np.inf) + 1e-30) ** (cf_power)

    if align_mode == "pca":
        r_spine = np.sqrt((spine_x - x_core_rot)**2 + (spine_y - y_core_rot)**2)
        margin = 0.95  # or 0.85 if it's still problematic
        keep = r_spine < margin * R_cut_pix
        spine_x = spine_x[keep]
        spine_y = spine_y[keep]
        spine_w = spine_w[keep]
        w_fit = w_fit[keep]

    if spine_x.size < 3:
        raise RuntimeError(f"Too few centroid points (N={spine_x.size}).")

    # Measure the opening angle using the usual R_cut spine, before applying
    # any curvature-only radial limit.
    spine_x_opening = spine_x.copy()
    spine_y_opening = spine_y.copy()
    spine_w_opening = spine_w.copy()

    opening_angle_deg, oa_p1, oa_p2 = angle_between_tails_deg(
        spine_x_opening, spine_y_opening, x_core_rot, y_core_rot, n_tail=30,
    )
    opening_angle_rad = np.radians(opening_angle_deg)
    n_centroids_opening_angle = int(spine_x.size)

    # Optionally use a smaller radial cut ONLY for the curvature measurement.
    # LIMIT_RCUT=False -> use the normal R_cut_mpc. A number -> use that value.
    if LIMIT_RCUT is False or LIMIT_RCUT is None:
        R_cut_curvature_mpc = float(R_cut_mpc)
        R_cut_curvature_pix = mpc_to_pix(R_cut_curvature_mpc, d_kpc)
    else:
        R_cut_curvature_mpc = float(LIMIT_RCUT)
        R_cut_curvature_pix = mpc_to_pix(R_cut_curvature_mpc, d_kpc)

        r_spine = np.sqrt((spine_x - x_core_rot)**2 + (spine_y - y_core_rot)**2)
        keep_curvature = r_spine <= R_cut_curvature_pix

        spine_x = spine_x[keep_curvature]
        spine_y = spine_y[keep_curvature]
        spine_w = spine_w[keep_curvature]
        w_fit = w_fit[keep_curvature]
        print(
            f"Curvature-only RCUT: {R_cut_curvature_mpc:.3f} Mpc "
            f"({spine_x.size} centroid points); opening angle still uses "
            f"R_cut={R_cut_mpc:.3f} Mpc ({n_centroids_opening_angle} points)."
        )

    if spine_x.size < 3:
        raise RuntimeError(
            f"Too few centroid points for curvature after LIMIT_RCUT "
            f"(N={spine_x.size})."
        )

    dx = np.diff(spine_x)
    dy = np.diff(spine_y)
    L_pix = np.sum(np.sqrt(dx**2 + dy**2))
    L_kpc = L_pix * d_kpc

    nearly_straight, straightness, R_lower_kpc, rms_pix = spine_straightness_limit(
        spine_x, spine_y, d_kpc, 0.035, opening_angle_deg
    )

    if nearly_straight:
        xc, yc = np.nan, np.nan

        r_kpc = float(R_lower_kpc)
        r_mpc = float(r_kpc / 1000.0)
        r_pix = float(r_kpc / d_kpc)

        rms_kpc = float(rms_pix * d_kpc)
        is_lower_limit = True

        print(
            f"Nearly straight spine detected: straightness={straightness:.4f}; "
            f"saving R > {r_kpc:.2f} kpc"
        )
    else:
        xc, yc, r_pix = fit_weighted_circle(spine_x, spine_y, w_fit)

        r_kpc = float(r_pix * d_kpc)
        r_mpc = float(r_kpc / 1000.0)

        resid = np.sqrt((spine_x - xc)**2 + (spine_y - yc)**2) - r_pix
        rms_pix = float(np.sqrt(np.nanmean(resid**2)))
        rms_kpc = float(rms_pix * d_kpc)

        is_lower_limit = False

    pos0 = radio_img[np.isfinite(radio_img) & (radio_img > 0)]
    vmin = np.nanpercentile(pos0, 0.01) if pos0.size else 1e-30
    vmax = np.nanpercentile(pos0, 99.0) if pos0.size else 1.0

    out = dict(
        align_mode=align_mode, axis_label=axis_label,
        rotate_deg=float(angle_deg), phi_deg=float(phi), axis_vec=axis_vec,
        JT_threshold=float(jet_thres),
        d_kpc_per_pix=float(d_kpc),
        BH_pix=(float(x_bh), float(y_bh)),
        core_unrot=(float(x_core), float(y_core)),
        core_rot=(float(x_core_rot), float(y_core_rot)),
        R_pca_mpc=float(R_pca_mpc), R_pca_pix=float(mpc_to_pix(R_pca_mpc, d_kpc)),
        R_cut_mpc=float(R_cut_mpc), R_cut_pix=float(R_cut_pix),
        LIMIT_RCUT=(False if LIMIT_RCUT is False or LIMIT_RCUT is None else float(LIMIT_RCUT)),
        R_cut_curvature_mpc=float(R_cut_curvature_mpc),
        R_cut_curvature_pix=float(R_cut_curvature_pix),
        thr=float(thr), n_centroids=int(spine_x.size),
        n_centroids_opening_angle=n_centroids_opening_angle,
        circle_center_pix=(float(xc), float(yc)),
        r_pix=float(r_pix),
        r_kpc=float(r_kpc),
        r_mpc=float(r_mpc),
        is_lower_limit=bool(is_lower_limit),
        straightness=float(straightness),
        rms_pix=float(rms_pix),
        rms_kpc=float(rms_kpc),
        L_pix=float(L_pix),
        L_kpc=float(L_kpc),
        opening_angle_rad=float(opening_angle_rad),
        opening_angle_deg=float(opening_angle_deg),
        vmin_unrot=float(vmin), vmax_unrot=float(vmax),
        oa_p1=oa_p1,
        oa_p2=oa_p2,
    )
    if return_debug:
        s_opening = 10 + 60 * (
            spine_w_opening / (np.nanmax(spine_w_opening) + 1e-30)
        )
        out.update(
            radio_rot=radio_rot,
            tracer_rot=tracer_rot,
            Rrot=Rrot,
            mask_use=mask_use,

            # Curvature-limited spine
            spine_x=spine_x,
            spine_y=spine_y,
            spine_w=spine_w,

            # Full R_cut spine for opening angle and plotting
            spine_x_opening=spine_x_opening,
            spine_y_opening=spine_y_opening,
            spine_w_opening=spine_w_opening,

            s_opening=s_opening,
        )
    return out


# ─────────────────────────────────────────────
# CSV / plot writers
# ─────────────────────────────────────────────
CSV_HEADER = [
    "snap_file", "mode", "phi_deg_azimuthal",
    "L_x", "L_y", "L_z",
    "jet_axis_x", "jet_axis_y", "jet_axis_z",
    "r_kpc", "r_mpc", "r_pix", "is_lower_limit", "straightness",
    "rms_pix", "rms_kpc", "rotate_deg", "phi_deg", "axis_ux", "axis_uy",
    "n_centroids", "thr", "d_kpc_per_pix",
    "JT_threshold", "align_mode",
    "R_pca_mpc", "R_pca_pix", "R_cut_mpc", "R_cut_pix",
    "LIMIT_RCUT", "R_cut_curvature_mpc", "R_cut_curvature_pix",
    "n_centroids_opening_angle",
    "core_unrot_x", "core_unrot_y", "core_rot_x", "core_rot_y",
    "L_pix", "L_kpc", "opening_angle_rad", "opening_angle_deg",
]


def write_csv(out_file, row_dict):
    os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
    with open(out_file, "w") as f:
        f.write(",".join(CSV_HEADER) + "\n")
        f.write(",".join(str(row_dict.get(k, "")) for k in CSV_HEADER) + "\n")
    print("Wrote CSV ->", out_file)


def write_plot(plot_file, out, title=""):
    radio_rot = out.get("radio_rot")
    if radio_rot is None:
        return

    fig, ax = plt.subplots(figsize=(8, 8))
    radio_show = np.where(radio_rot > 0, radio_rot, np.nan)

    ax.imshow(
        radio_show,
        origin="lower",
        cmap="inferno",
        norm=colors.LogNorm(vmin=out["vmin_unrot"], vmax=out["vmax_unrot"]),
        aspect="equal",
    )

    # R_cut boundary
    if out.get("mask_use") is not None:
        ax.contour(out["mask_use"].astype(int), levels=[0.5], colors="cyan", linewidths=1.0)

    # Core
    ax.plot(out["core_rot"][0], out["core_rot"][1], marker="x", color="cyan", markersize=12)

    # Spine points
    sx = out.get("spine_x_opening")
    sy = out.get("spine_y_opening")
    if sx is not None and sx.size > 0:
        s = out.get("s_opening", 20)
        ax.scatter(sx, sy, s=s, c="lime", edgecolor="k", linewidth=0.4)

    # Opening-angle lines and points
    oa_p1 = out.get("oa_p1")
    oa_p2 = out.get("oa_p2")
    if oa_p1 is not None and oa_p2 is not None:
        ax.plot([out["core_rot"][0], oa_p1[0]], [out["core_rot"][1], oa_p1[1]],
                color="deepskyblue", linewidth=1.5, zorder=100)
        ax.plot([out["core_rot"][0], oa_p2[0]], [out["core_rot"][1], oa_p2[1]],
                color="deepskyblue", linewidth=1.5, zorder=100)
        ax.scatter([oa_p1[0], oa_p2[0]], [oa_p1[1], oa_p2[1]],
                   s=90, c="deepskyblue", edgecolor="white", linewidth=1.0, zorder=101)

    # Circle fit
    if np.isfinite(out["r_pix"]):
        xc, yc = out["circle_center_pix"]
        theta = np.linspace(0, 2.0 * np.pi, 800)
        ax.plot(xc + out["r_pix"] * np.cos(theta), yc + out["r_pix"] * np.sin(theta),
                color="white", linestyle="--")

    ax.set_title(f"{title}\nOA={out['opening_angle_deg']:.1f}$^\\circ$")

    # Convert pixel tick locations to offsets from core, in Mpc
    d_mpc = out["d_kpc_per_pix"] / 1000.0
    x0_pix, y0_pix = out["core_rot"]

    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    xmin_mpc = (xmin - x0_pix) * d_mpc
    xmax_mpc = (xmax - x0_pix) * d_mpc
    ymin_mpc = (ymin - y0_pix) * d_mpc
    ymax_mpc = (ymax - y0_pix) * d_mpc

    tick_step_mpc = 0.2
    xticks_mpc = np.arange(
        tick_step_mpc * np.ceil(xmin_mpc / tick_step_mpc),
        tick_step_mpc * np.floor(xmax_mpc / tick_step_mpc) + 0.5 * tick_step_mpc,
        tick_step_mpc,
    )
    yticks_mpc = np.arange(
        tick_step_mpc * np.ceil(ymin_mpc / tick_step_mpc),
        tick_step_mpc * np.floor(ymax_mpc / tick_step_mpc) + 0.5 * tick_step_mpc,
        tick_step_mpc,
    )

    xticks_pix = x0_pix + xticks_mpc / d_mpc
    yticks_pix = y0_pix + yticks_mpc / d_mpc

    ax.set_xticks(xticks_pix)
    ax.set_yticks(yticks_pix)
    ax.set_xticklabels([f"{value:.1f}" for value in xticks_mpc], fontsize=14)
    ax.set_yticklabels([f"{value:.1f}" for value in yticks_mpc], fontsize=14)
    ax.set_xlabel(r"$\Delta x\ (\mathrm{Mpc})$", fontsize=16)
    ax.set_ylabel(r"$\Delta y\ (\mathrm{Mpc})$", fontsize=16)

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(plot_file)), exist_ok=True)
    plt.savefig(plot_file, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Wrote plot ->", plot_file)


# ─────────────────────────────────────────────
# CLI / main
# ─────────────────────────────────────────────
def parse_false_or_float(value):
    """Argparse type: accept False-like strings or a positive float."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"false", "none", "off", "no"}:
        return False
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "must be False or a positive radius in Mpc"
        ) from exc
    if number <= 0:
        raise argparse.ArgumentTypeError(
            "must be False or a positive radius in Mpc"
        )
    return number


def main():
    ap = argparse.ArgumentParser()

    # snapshot
    ap.add_argument("--snap-file", required=True)

    # phi sweep
    ap.add_argument("--phi-index", type=int, default=0,
                    help="SLURM array task ID used as phi index. 0 with "
                         "--n-phi 1 gives phi=0 (the true bent-plane view).")
    ap.add_argument("--n-phi", type=int, default=19,
                    help="Total number of phi steps over 0->180 deg.")

    # 3D PCA (jet axis)
    ap.add_argument("--R-pca3d-mpc", type=float, default=0.4,
                    help="Sphere radius (Mpc) for 3D PCA particle selection.")
    ap.add_argument("--tracer-frac", type=float, default=0.01)
    ap.add_argument("--cf-power", type=float, default=0.01)
    ap.add_argument("--use-minor-axis-3d", action="store_true", default=False,
                    help="Use the strongly-bent convention: jet=minor axis, "
                         "sweep=major axis, bend_normal=remaining PCA axis. "
                         "Default (off) uses jet=major axis, sweep=minor axis.")

    ap.add_argument("--north", nargs=3, type=float, default=(0, 1, 0))

    # projection
    ap.add_argument("--width-Mpc",        type=float, default=1.0)
    ap.add_argument("--disk-radius-Mpc",  type=float, default=1.0)
    ap.add_argument("--disk-height-Mpc",  type=float, default=1.0)

    # 2D analysis
    ap.add_argument("--align-mode",     choices=["pca", "bhvel"], default="pca")
    ap.add_argument("--R-pca-mpc",      type=float, default=0.40)
    ap.add_argument("--R-cut-mpc",      type=float, default=0.30)
    ap.add_argument(
        "--LIMIT-RCUT", "--limit-rcut",
        dest="LIMIT_RCUT",
        type=parse_false_or_float,
        default=False,
        help=("Curvature-only radial cut in Mpc. Use False (default) to use "
              "the normal --R-cut-mpc. The opening angle always uses the "
              "normal --R-cut-mpc."),
    )
    ap.add_argument("--half-peak-frac", type=float, default=0.0)
    ap.add_argument("--min-valid-pix",  type=int,   default=3)
    ap.add_argument("--pca-axis", choices=["major", "minor"],
                    default="major",
                    help="major: use major axis for 2D PCA (when jet is extremely bent) - default. "
                         "minor: use minor axis for 2D PCA (when bending angle isn't too large.)")
    ap.add_argument("--switch-pca-90deg", action="store_true", default=False)
    ap.add_argument("--do-manual-pca", action="store_true", default=False)

    # output
    ap.add_argument("--out-file",  type=str, default="rad_curvature.csv")
    ap.add_argument("--plot-file", type=str, default=None)

    args = ap.parse_args()

    if not os.path.exists(args.snap_file):
        raise FileNotFoundError(f"Snapshot not found: {args.snap_file}")

    north_vector = np.asarray(args.north, float)

    # ── 3D PCA to find the jet axis, then sweep L azimuthally by phi ───────
    print("Running 3D PCA ...")
    with h5py.File(args.snap_file, "r") as f:
        global UnitVelocity_in_cm_per_s, UnitLength_in_cm, UnitMass_in_g
        UnitVelocity_in_cm_per_s = float(f["Header"].attrs.get(
            "UnitVelocity_in_cm_per_s", UnitVelocity_in_cm_per_s))
        UnitLength_in_cm         = float(f["Header"].attrs.get(
            "UnitLength_in_cm",         UnitLength_in_cm))
        UnitMass_in_g            = float(f["Header"].attrs.get(
            "UnitMass_in_g",            UnitMass_in_g))

        jet_axis, sweep_axis, bend_normal, centroid_kpc, pca_var = pca3d_jet_geometry(
            f,
            R_pca_mpc=args.R_pca3d_mpc,
            tracer_frac=args.tracer_frac,
            use_minor_axis_3d=args.use_minor_axis_3d,
        )

    # map array index linearly over 0->180 deg (phi_index=0 -> phi=0)
    phi_azimuthal = args.phi_index * 180.0 / max(args.n_phi - 1, 1)

    L = rotate_L_azimuthal(bend_normal, sweep_axis, phi_azimuthal)
    L /= np.linalg.norm(L)

    if L[1] > 0:
        L *= -1.0

    print(f"  phi_azimuthal={phi_azimuthal:.1f}°")
    print(f"  L={L}")
    print(f"  north={north_vector}")

    # ── load yt dataset and build the projection ───────────────────────────
    ds  = load_ds_and_fields(args.snap_file)
    prj = make_projection(
        ds, args.snap_file, L, north_vector,
        args.width_Mpc, args.disk_radius_Mpc, args.disk_height_Mpc,
        center_kpc=None, buff_size=(2048, 2048),
    )
    prj.set_unit(("PartType0", "EmissionperVolume"), "(uJy/arcsec**2)")
    frb = prj.frb
    print("FRB units:", frb[("PartType0", "EmissionperVolume")].units)

    radio_img = np.array(frb[("PartType0", "EmissionperVolume")])
    jet_img   = np.array(frb[("PartType0", "SelfDefinedJT")])

    # ── vhat_frb for bhvel mode / the 90-deg PCA check ──────────────────────
    vhat_frb = None
    if args.align_mode == "bhvel" or args.switch_pca_90deg:
        with h5py.File(args.snap_file, "r") as f:
            BH_vel_3 = np.asarray(f["PartType5"]["Velocities"][0], float)
        vhat_frb = compute_vhat_frb_from_BHvel(BH_vel_3, L, north_vector)

    # ── 2D curvature analysis ───────────────────────────────────────────────
    out = curvature_from_radio_tracer_single(
        radio_img=radio_img, jet_img=jet_img, prj=prj,
        align_mode=args.align_mode, vhat_frb=vhat_frb,
        R_pca_mpc=args.R_pca_mpc, R_cut_mpc=args.R_cut_mpc,
        pca_axis=args.pca_axis,
        half_peak_frac=args.half_peak_frac,
        min_valid_pix_in_row=args.min_valid_pix,
        cf_power=args.cf_power,
        switch_pca_90deg=args.switch_pca_90deg,
        do_manual_pca=args.do_manual_pca,
        LIMIT_RCUT=args.LIMIT_RCUT,
        return_debug=(args.plot_file is not None),
    )

    # ── write outputs ───────────────────────────────────────────────────────
    ux, uy = out["axis_vec"]
    row = dict(
        snap_file=args.snap_file,
        mode="phi-sweep",
        phi_deg_azimuthal=phi_azimuthal,
        L_x=float(L[0]), L_y=float(L[1]), L_z=float(L[2]),
        jet_axis_x=float(jet_axis[0]), jet_axis_y=float(jet_axis[1]), jet_axis_z=float(jet_axis[2]),
        r_kpc=out["r_kpc"],
        r_mpc=out["r_mpc"],
        r_pix=out["r_pix"],
        is_lower_limit=out["is_lower_limit"],
        straightness=out["straightness"],
        rms_pix=out["rms_pix"],
        rms_kpc=out["rms_kpc"],
        rotate_deg=out["rotate_deg"],
        phi_deg=out["phi_deg"],
        axis_ux=ux, axis_uy=uy,
        n_centroids=out["n_centroids"],
        thr=out["thr"],
        d_kpc_per_pix=out["d_kpc_per_pix"],
        JT_threshold=out["JT_threshold"],
        align_mode=out["align_mode"],
        R_pca_mpc=out["R_pca_mpc"],
        R_pca_pix=out["R_pca_pix"],
        L_pix=out["L_pix"],
        L_kpc=out["L_kpc"],
        opening_angle_rad=out["opening_angle_rad"],
        opening_angle_deg=out["opening_angle_deg"],
        R_cut_mpc=out["R_cut_mpc"],
        R_cut_pix=out["R_cut_pix"],
        LIMIT_RCUT=out["LIMIT_RCUT"],
        R_cut_curvature_mpc=out["R_cut_curvature_mpc"],
        R_cut_curvature_pix=out["R_cut_curvature_pix"],
        n_centroids_opening_angle=out["n_centroids_opening_angle"],
        core_unrot_x=out["core_unrot"][0],
        core_unrot_y=out["core_unrot"][1],
        core_rot_x=out["core_rot"][0],
        core_rot_y=out["core_rot"][1],
    )
    write_csv(args.out_file, row)

    print(f"R = {out['r_kpc']:.3f} kpc ± {out['rms_kpc']:.3f} kpc (RMS)")
    print(f"rotate_deg = {out['rotate_deg']:.2f}°, n_centroids = {out['n_centroids']}")

    if args.plot_file:
        title = (f"phi={phi_azimuthal:.1f}°  "
                 f"R={out['r_kpc']:.1f} kpc  rot={out['rotate_deg']:.1f}°")
        write_plot(args.plot_file, out, title=title)


if __name__ == "__main__":
    main()