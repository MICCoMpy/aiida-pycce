#!/usr/bin/env python
"""Hahn-echo / CPMG coherence of a dopant ion or point defect in a bulk (3D) host, for aiida-pycce.

Companion of code/PyCCE_Wrapper_2D.py: reads the same `-in pycce.in` key = value file written by
the PyCCECalculation plugin, reads `structure.cif` (the HOST lattice, without the dopant), and
writes the same outputs (Coherence_Func.txt, Coherence_Func_Avg.txt and the table on stdout), so
the plugin's calculation class, its parser and the Chain_PyCCE work chain are used unchanged.
Besides the keys below it takes r_bath, r_dipole (A), order, mag_field (G), pulses, mintime,
maxtime (ms), time_npoints, sc_size (A), seed and name.

Differences from the 2D wrapper:
  * no one-layer cut: the full 3D bath inside r_bath is kept;
  * the central spin is by default an effective S = 1/2 doublet with an anisotropic g-tensor,
    such as the ground Kramers doublet of Er3+. `gtensor` (required) holds 9 numbers, row-major,
    in the Cartesian frame ASE builds from the CIF (a along x, b in the xy-plane). It is used
    for the Zeeman term and for the point-dipole hyperfine couplings. PyCCE applies the matrix
    one way round in the first and the other way round in the second, which agree only for a
    symmetric matrix: give g = U diag(g1, g2, g3) U^T, with the principal axes U in that frame.
    A matrix that is not symmetric (rows = Cartesian axes, columns = an arbitrary basis of the
    doublet, as a crystal-field code returns it) is replaced by sqrt(g g^T), which has the same
    principal values and principal axes; a line on stdout says so;
  * the site of the central spin is given by `center_frac` (fractional coordinates, required)
    and `center_element` (the host atom it replaces, required); that atom is removed from the
    bath. A nuclear spin of the central ion itself is not included;
  * the magnetic field (`mag_field`, gauss) points along `field_dir`, either a Cartesian vector
    'x y z' or 'gmax' (default), the principal axis of the largest g value. Where the two
    largest values are equal that axis is not unique: give the vector.

Optional, for other centres (the defaults describe the S = 1/2 doublet):
  * `center_spin` (default 0.5) and `zfs_D` (kHz, zero-field splitting along the
    reference z axis), e.g. 1 and 2.88e6 for the NV centre;
  * `zdir` ('x y z', cell coordinates): direction that becomes the reference z axis
    (PyCCE rotates the cell); `gtensor` and `field_dir` are then in the rotated frame;
  * `extra_remove` ('El x y z; El x y z'): further lattice sites (cell coordinates)
    removed from the bath, e.g. the N site of the NV centre.
  * `isotopes` ('183W 0.145; 43Ca 0.00135'): use only these spin isotopes with these
    concentrations instead of every element's natural abundances;
  * `exclude_isotopes` ('17O; 33S'): natural abundances of every element except these isotopes
    (ignored when `isotopes` is given);
  * `secular_hf` (0/1): keep only the secular hyperfine coupling S_m (m.A.n) I_n, with m the
    electron quantisation axis (along g^T B) and n the field direction. This is the
    pure-dephasing model of Le Dantec et al., Sci. Adv. 7, eabj9786 (2021), SM eq. 19; it
    removes the terms that cause ESEEM and the hyperfine-mediated bath coupling.
  * `efg_pw`, `efg_file`: QE output (pw.out) and QE-GIPAW EFG output (efg.out) of the host
    cell. Every bath nucleus with I > 1/2 gets the quadrupole tensor of the unit-cell site it
    is a lattice translate of (site by site, not one tensor per element). The DFT cell must be
    the same lattice as structure.cif in the same orientation (cell lengths within 2%); an
    origin shift between the two (e.g. I4_1/a origin choice 1 vs 2) is found automatically.
    Not combined with `zdir`.
  * `cluster_parallel` (0/1): 1 = all MPI ranks compute ONE isotope configuration (seed) together,
    PyCCE distributing its clusters over the ranks (parallel=True). For baths whose configurations are
    all alike (fully abundant isotopes) or too expensive per configuration (dense I > 1/2 baths);
    Coherence_Func.txt then has a single configuration column.
  * `efg_scale` (default 1): multiplies every mapped quadrupole tensor, to test how much the
    size of the quadrupole coupling matters.
  * `r_core` (A, default 0): bath spins closer than this to the central spin are removed after the
    bath is read, and the clusters are regenerated. Used to separate the decoherence envelope from
    the electron-spin-echo envelope modulation (ESEEM) of the strongly coupled nuclei next to the
    qubit, which appears even with `secular_hf` once quadrupole couplings tilt the nuclear axes.
The qubit is the two lowest eigenstates of the central-spin Hamiltonian (alpha=0,
beta=1): the two states of the doublet, or |0> and |-1> for the NV centre at 500 G.

Each MPI rank simulates one random isotope configuration (seed + rank).
Coherence_Func_Avg.txt averages only the configurations whose |L| stays below
DIVERGENCE_LIMIT (conventional CCE can diverge for strongly coupled nuclei);
Coherence_Func.txt and stdout keep every configuration, so the average the plugin's
parser takes from stdout can differ from Coherence_Func_Avg.txt.
The line `Number of processes:` on stdout gives the number of configuration columns of the
table printed at the end (the MPI ranks, or 1 with `cluster_parallel`): the parser reads it
for that.
Not supported: Chain_PyCCE's `heteronuclear_decoupling`, which passes one-element structures
that no longer hold the `center_element` atom; use `isotopes` or `exclude_isotopes` for runs
resolved by species.
Times are in ms, as in PyCCE.
"""
import os
import sys
import numpy as np
from mpi4py import MPI
from ase.io import read
import pycce as pc
from pycce.bath import common_concentrations, common_isotopes

STR_KEYS = {"center_frac", "center_element", "gtensor", "field_dir", "name", "zdir", "extra_remove", "isotopes",
            "efg_pw", "efg_file", "exclude_isotopes"}
INT_KEYS = {"order", "pulses", "time_npoints", "seed", "secular_hf", "cluster_parallel"}
FLOAT_KEYS = {"r_bath", "r_dipole", "mag_field", "mintime", "maxtime", "sc_size", "center_spin", "zfs_D",
              "efg_scale", "r_core"}
G_FREE_ELECTRON = 2.002319
DIVERGENCE_LIMIT = 1.05


def read_params(filename):
    params = {}
    for line in open(filename):
        if not line.strip():
            continue
        if "=" not in line:
            sys.exit(f"Line `{line.strip()}` is not in the `key = value` format.")
        key, value = (x.strip() for x in line.split("=", 1))
        if key in STR_KEYS:
            params[key] = value.strip("'\"")
        elif key in INT_KEYS:
            params[key] = int(float(value))
        elif key in FLOAT_KEYS:
            params[key] = float(value)
        else:
            sys.exit(f"Parameter `{key}` is not recognised.")
    for key in ("center_frac", "center_element", "gtensor"):
        if key not in params:
            sys.exit(f"Parameter `{key}` is required.")
    return params


def _wrap(f):
    return (f + 0.5) % 1.0 - 0.5


def site_quadrupoles(efg_pw, efg_file, struc, quad_isotopes, tol=0.3):
    """Quadrupole tensors (PyCCE units, kHz) per quadrupolar isotope and structure.cif atom index.
    Returns ({isotope: {cif_index: Q}}, origin shift (fractional), max site mismatch (A))."""
    dft = read(efg_pw, format="espresso-out" if efg_pw.endswith(".out") else "espresso-in")
    a1, a2 = struc.cell.cellpar(), dft.cell.cellpar()
    if np.any(np.abs(a1[:3] / a2[:3] - 1) > 0.02) or np.any(np.abs(a1[3:] - a2[3:]) > 1.0):
        sys.exit(f"EFG cell {np.round(a2, 3)} does not match structure.cif {np.round(a1, 3)}.")
    if np.any(np.einsum("ij,ij->i", struc.cell.array / np.linalg.norm(struc.cell.array, axis=1)[:, None],
                        dft.cell.array / np.linalg.norm(dft.cell.array, axis=1)[:, None]) < 0.999):
        sys.exit("EFG cell is not in the same orientation as structure.cif.")
    f_c, s_c = struc.get_scaled_positions(wrap=True), np.array(struc.get_chemical_symbols())
    f_d, s_d = dft.get_scaled_positions(wrap=True), np.array(dft.get_chemical_symbols())
    L = struc.cell.array
    best = None
    for j in np.flatnonzero(s_d == s_c[0]):
        t = f_d[j] - f_c[0]
        match, worst = {}, 0.0
        for i in range(len(struc)):
            cand = np.flatnonzero(s_d == s_c[i])
            if not cand.size:
                continue
            d = np.linalg.norm(_wrap(f_c[i] + t - f_d[cand]) @ L, axis=1)
            k = int(np.argmin(d))
            if d[k] > tol:
                break
            match[i], worst = int(cand[k]), max(worst, float(d[k]))
        else:
            if best is None or worst < best[2]:
                best = (t, match, worst)
    if best is None:
        sys.exit("Could not map the EFG cell onto structure.cif (no common origin shift).")
    t, match, worst = best
    # read_qe needs a spin type for every element of the DFT cell; spin-free ones (e.g. Ce) get a
    # temporary placeholder type, whose rows are never selected below
    placeholder = []
    for e in set(s_d):
        try:
            common_isotopes[e]
        except KeyError:
            common_isotopes[e] = (e, 0.5, 0.0, 0.0)
            placeholder.append(e)
    out = {}
    try:
        for iso in quad_isotopes:
            el = "".join(c for c in iso if c.isalpha())
            ex = pc.read_qe(efg_pw, efg=efg_file, isotopes={el: iso})
            rows = np.flatnonzero(ex["N"] == iso)
            xyz_d = dft.positions
            q_by_dft = {}
            for r in rows:
                jd = int(np.argmin(np.linalg.norm(xyz_d - ex["xyz"][r], axis=1)))
                q_by_dft[jd] = np.array(ex["Q"][r])
            out[iso] = {i: q_by_dft[jd] for i, jd in match.items() if s_c[i] == el and jd in q_by_dft}
    finally:
        for e in placeholder:
            common_isotopes.pop(e, None)
    return out, t, worst


def symmetric_g(g, tol=1e-6):
    """(matrix to use, True if it was replaced). A matrix that is symmetric within tol (relative to its
    largest element) is used as given; any other is replaced by sqrt(g g^T) = U diag(s) U^T from its
    singular value decomposition: the same doublet, written with its principal axes U on both sides."""
    if np.abs(g - g.T).max() <= tol * np.abs(g).max():
        return g, False
    u, s, _ = np.linalg.svd(g)
    gs = (u * s) @ u.T
    return (gs + gs.T) / 2, True


def field_direction(spec, g):
    if spec.strip().lower() == "gmax":
        u, _, _ = np.linalg.svd(g)
        n = u[:, 0]
    else:
        n = np.array([float(x) for x in spec.split()])
    return n / np.linalg.norm(n)


def run(r_bath=40.0, r_dipole=8.0, order=2, mag_field=3000.0, pulses=1,
        mintime=0.0, maxtime=50.0, time_npoints=1001, sc_size=200.0, seed=1,
        center_frac=None, center_element=None, gtensor=None, field_dir="gmax", name="",
        center_spin=0.5, zfs_D=0.0, zdir="", extra_remove="", isotopes="", exclude_isotopes="", secular_hf=0,
        efg_pw="", efg_file="", efg_scale=1.0, cluster_parallel=0, r_core=0.0):

    comm = MPI.COMM_WORLD
    size, rank = comm.Get_size(), comm.Get_rank()
    conf_seed = seed if cluster_parallel else seed + rank
    np.random.seed(conf_seed)
    # The plugin's parser takes this line as the number of configuration columns of the table printed
    # at the end: one per MPI rank, or a single one when all ranks share one configuration.
    n_config = 1 if cluster_parallel else size
    if rank == 0:
        print("Number of processes: ", n_config)
        print(f"MPI ranks: {size}; isotope configurations: {n_config}")

    struc = read("structure.cif")
    g_given = np.array([float(x) for x in gtensor.split()])
    if g_given.size != 9:
        sys.exit(f"`gtensor` needs 9 numbers (3 x 3, row-major), got {g_given.size}.")
    g, replaced = symmetric_g(g_given.reshape(3, 3))
    n_field = field_direction(field_dir, g)
    if rank == 0:
        if replaced:
            print(f"gtensor is not symmetric: using sqrt(g g^T) = {np.round(g, 6).tolist()}")
        s = np.linalg.svd(g, compute_uv=False)
        if field_dir.strip().lower() == "gmax" and s[1] > 0.98 * s[0]:
            print(f"note: the largest principal g value is not unique within 2 % ({s[0]:.3f}, {s[1]:.3f}): "
                  "'gmax' then picks one of the equivalent directions, and T2 can depend on which. "
                  "Give field_dir as a vector to choose it.")

    # locate the substituted cation
    frac = np.array([float(x) for x in center_frac.split()])
    scaled, symbols = struc.get_scaled_positions(wrap=True), struc.get_chemical_symbols()
    dist = [np.linalg.norm((((scaled[i] - frac) + 0.5) % 1.0 - 0.5) @ struc.cell[:])
            if symbols[i] == center_element else np.inf for i in range(len(struc))]
    i0 = int(np.argmin(dist))
    if dist[i0] > 0.1:
        sys.exit(f"No {center_element} atom within 0.1 A of center_frac {center_frac}.")
    center_frac_exact = scaled[i0]

    cell = pc.bath.BathCell.from_ase(struc)
    if zdir.strip():
        cell.zdir = [float(x) for x in zdir.split()]
    center_xyz = cell.to_cartesian(center_frac_exact)
    removals = [(center_element, center_frac_exact)]
    for item in filter(None, (x.strip() for x in extra_remove.split(";"))):
        el_x, *xyz = item.split()
        removals.append((el_x, np.array([float(v) for v in xyz])))

    if isotopes.strip():
        conc = [(x.split()[0], float(x.split()[1])) for x in isotopes.split(";") if x.strip()]
    else:
        excluded = {x.strip() for x in exclude_isotopes.split(";") if x.strip()}
        conc = [(iso, c) for el in sorted(set(symbols))
                for iso, c in common_concentrations.get(el, {}).items() if iso not in excluded]
    time_space = np.linspace(mintime, maxtime, time_npoints)
    if conc:
        cell.add_isotopes(*conc)
        atoms = cell.gen_supercell(sc_size, remove=removals, seed=conf_seed)
        gyro = pc.ELECTRON_GYRO / G_FREE_ELECTRON * g
        center = pc.CenterArray(spin=center_spin, position=center_xyz, gyro=gyro[np.newaxis],
                                D=zfs_D, alpha=0, beta=1)
        calc = pc.Simulator(spin=center, bath=atoms, r_bath=r_bath, r_dipole=r_dipole, order=order)
        if r_core > 0:
            d_c = np.linalg.norm(calc.bath["xyz"] - center_xyz, axis=1)
            core = calc.bath[d_c <= r_core]
            calc.bath = calc.bath[d_c > r_core]
            calc.generate_clusters()
            if rank == 0:
                counts = {n: int((core["N"] == n).sum()) for n in sorted(set(core["N"]))}
                print(f"r_core {r_core:g} A: removed {core.size} bath spins {counts}")
        if efg_file.strip():
            if zdir.strip():
                sys.exit("efg_file cannot be combined with zdir (tensors would need rotating).")
            quad = [iso for iso, _ in conc if common_isotopes[iso].s > 0.5]
            qmap, shift, worst = site_quadrupoles(efg_pw, efg_file, struc, quad)
            f_bath = calc.bath["xyz"] @ np.linalg.inv(cell.cell).T
            report = []
            for iso, sites in qmap.items():
                idx = np.flatnonzero(calc.bath["N"] == iso)
                site_ids = np.array(sorted(sites))
                if not idx.size or not site_ids.size:
                    report.append(f"{iso}: 0 spins")
                    continue
                d = np.linalg.norm(_wrap(f_bath[idx][:, None, :] - scaled[site_ids][None, :, :]) @ struc.cell[:], axis=2)
                nearest = np.argmin(d, axis=1)
                if d[np.arange(len(idx)), nearest].max() > 0.05:
                    sys.exit(f"{iso}: a bath spin is not on a structure.cif site.")
                q = calc.bath["Q"]
                for k, s_i in zip(idx, site_ids[nearest]):
                    q[k] = sites[s_i] * efg_scale
                calc.bath["Q"] = q
                report.append(f"{iso}: {idx.size} spins, {len(set(site_ids[nearest]))} unit-cell sites")
            if rank == 0:
                print(f"quadrupoles from {efg_file} (x {efg_scale:g}): origin shift {np.round(shift, 4).tolist()}, "
                      f"max site mismatch {worst:.3f} A; " + "; ".join(report))
        if secular_hf:
            m = g.T @ n_field
            m /= np.linalg.norm(m)
            a_sec = np.einsum("i,nij,j->n", m, calc.bath["A"], n_field)
            calc.bath["A"] = a_sec[:, None, None] * np.outer(m, n_field)[None, :, :]
        if rank == 0:
            print(f"isotopes: {conc}; secular hyperfine: {bool(secular_hf)}")
            print(f"name: {name}; bath spins within r_bath: {calc.bath.size}; "
                  f"field {mag_field} G along {np.round(n_field, 4).tolist()}; "
                  f"g along field {np.linalg.norm(g.T @ n_field):.3f}")
        coherence = calc.compute(time_space, magnetic_field=mag_field * n_field,
                                 pulses=pulses, as_delay=False, parallel=bool(cluster_parallel))
        if not isinstance(coherence, np.ndarray):
            coherence = np.ones(len(time_space))
    else:
        if rank == 0:
            print(f"name: {name}; no spin-active isotopes in the host: coherence = 1")
        coherence = np.ones(len(time_space))

    # one configuration shared by all ranks in cluster-parallel mode (PyCCE Allreduces the result)
    gathered = [np.abs(coherence)] if cluster_parallel else comm.gather(np.abs(coherence), root=0)
    if rank == 0:
        table = np.nan_to_num(np.asarray([time_space] + gathered).T)
        np.savetxt("Coherence_Func.txt", table)
        # Conventional CCE occasionally diverges for a configuration (|L| >> 1 at isolated
        # times); those configurations are left out of the average (all are kept above).
        configs = table[:, 1:]
        ok = ~(np.abs(configs) > DIVERGENCE_LIMIT).any(axis=0)
        avg = configs[:, ok].mean(axis=1) if ok.any() else configs.mean(axis=1)
        np.savetxt("Coherence_Func_Avg.txt", np.vstack((time_space, avg)).T)
        print(f"configurations averaged: {int(ok.sum())} of {configs.shape[1]} "
              f"(excluded as divergent: {np.flatnonzero(~ok).tolist()})")
        for line in table:
            print(" ".join(str(x) for x in line))


if __name__ == "__main__":
    run(**read_params(sys.argv[sys.argv.index("-in") + 1] if "-in" in sys.argv else sys.argv[-1]))
