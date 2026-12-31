Welcome to AiiDA-PyCCE!
=======================

AiiDA-PyCCE is a plugin for running the [PyCCE](https://pycce.readthedocs.io/en/latest/) code in a high-throughput manner using the [AiiDA](https://www.aiida.net/) framework.

If you use AiiDA-PyCCE, please remember to cite:

- *Strategies to search for two-dimensional materials with long spin qubit coherence time*
[M.Y. Toriyama, et al., npj 2D Mater. Appl., 9, 108 (2025)](https://www.nature.com/articles/s41699-025-00623-8)

Please also remember to cite:

- *AiiDA 1.0, a scalable computational infrastructure for automated reproducible workflows and data provenance*
    [S.P. Huber, et al., Sci. Data, 7, 300 (2020)](https://www.nature.com/articles/s41597-020-00638-4)

- *Workflows in AiiDA: Engineering a high-throughput, event-based engine for robust and modular computational workflows*
    [M. Uhrin, et al., Comput. Mater. Sci., 187, 110086 (2021)](https://www.sciencedirect.com/science/article/pii/S0927025620305772?via%3Dihub)


Installation
============
- Download all source files
    - `git clone https://github.com/mathtoriyama/aiida-pycce`
- Navigate to the appropriate directory
    - `cd aiida-pycce`
- Install
    - `pip install .`


Code Setup
==========
Please create the code using the `PyCCE_Wrapper_2D.py` script in the `code` directory. An example configuration file `code_setup_pycce2d.yml` is also provided. Please ensure that it's tailored to your specific system. The code can be created using the command:

    verdi code create core.code.installed --config code_setup_pycce2d.yml

Please also remember to update the first line of `PyCCE_Wrapper_2D.py`.

For more information, check out the [online guide](https://aiida.readthedocs.io/projects/aiida-core/en/stable/howto/run_codes.html#how-to-create-a-code) on how to create external codes on AiiDA.


Usage
=====
Check out the `HT_2D_Hosts.py` script in the `examples` folder.


3D hosts: a dopant ion with an anisotropic g-tensor
===================================================
`code/PyCCE_Wrapper_3D.py` computes the Hahn-echo (or CPMG) coherence of a spin centre in a bulk host. The whole bath inside `r_bath` is kept (no one-layer cut), and the central spin is by default an effective S = 1/2 doublet with a 3 x 3 g-tensor, such as the ground Kramers doublet of Er3+. It reads the same input file and writes the same output as `PyCCE_Wrapper_2D.py`, so the calculation plugin, the parser and `Chain_PyCCE` are used as they are.

Create the code with the example configuration file `code_setup_pycce3d.yml`:

    verdi code create core.code.installed --config code_setup_pycce3d.yml

The wrapper starts with `#!/usr/bin/env python`, so it runs in the environment that `prepend_text` activates.

Inputs
------
`structure` is the host crystal without the dopant. The parameters `r_bath`, `r_dipole`, `order`, `mag_field`, `pulses`, `mintime`, `maxtime`, `time_npoints` and `sc_size` mean the same as for the 2D wrapper. The others:

| Parameter | Meaning |
|---|---|
| `center_element`, `center_frac` | Required. The host atom that the ion replaces and its fractional coordinates. That atom is removed from the bath. |
| `gtensor` | Required. Nine numbers, row-major, in the Cartesian frame ASE builds from the CIF (a along x, b in the xy-plane). |
| `field_dir` | Direction of the field: `'x y z'` (Cartesian) or `'gmax'` (default), the principal axis of the largest g value. |
| `seed` | Seed of the isotope configurations (default 1). MPI process k uses `seed + k`. |
| `isotopes` | For example `'183W 0.145; 43Ca 0.00135'`: only these isotopes, at these concentrations. Default: natural abundances of every element. |
| `exclude_isotopes` | For example `'17O; 33S'`: natural abundances without these isotopes. |
| `secular_hf` | 0 (default): full point-dipole hyperfine tensor. 1: only the coupling between the spin component along the electron quantisation axis and the nuclear spin component along the field (pure dephasing, as in Le Dantec et al., Sci. Adv. 7, eabj9786 (2021)). |
| `efg_pw`, `efg_file` | Quantum ESPRESSO `pw.x` output (or input) and GIPAW EFG output of the host cell, as paths on the computer that runs the job. Every nucleus with I > 1/2 gets the quadrupole tensor of its own crystal site. The DFT cell must be the lattice of `structure` in the same orientation; a shift of origin is found automatically. |
| `efg_scale` | Factor on all quadrupole tensors (default 1). |
| `r_core` | Bath spins closer than this (in A) to the central spin are removed (default 0). |
| `cluster_parallel` | 1: all MPI processes share one isotope configuration and PyCCE distributes the clusters over them. For dense baths of nuclei with I > 1/2, where one configuration is already expensive. |
| `center_spin`, `zfs_D`, `zdir`, `extra_remove` | For other centres, for example spin 1 with a zero-field splitting (the NV centre in diamond). See the header of the wrapper. |

Notes
-----
- **Give the g-tensor as a symmetric matrix**, U diag(g1, g2, g3) U^T, with the principal axes U in the Cartesian frame above. PyCCE applies the matrix one way round in the Zeeman term and the other way round in the point-dipole hyperfine coupling, and the two agree only for a symmetric matrix. A g matrix as a crystal-field code returns it (rows = Cartesian axes, columns = an arbitrary basis of the doublet) is in general not symmetric: used as it is, it gives the right Zeeman splitting but hyperfine couplings that are wrong in size and direction. The wrapper replaces such a matrix by sqrt(g g^T), which has the same principal values and axes, and says so in `pycce.out`.
- Where the two largest principal g values are equal (an axial g-tensor with g_perp > g_par, or a cubic site), `'gmax'` is one direction among equivalent ones and the coherence time can depend on which. Give `field_dir` as a vector there.
- The hyperfine coupling is the point-dipole coupling of the nuclei to a magnetic moment with this g-tensor. There is no contact term, and a nuclear spin of the ion itself is not included.
- Pass `cf_tol = Float(1.0)` and `cf_tail_max = Float(1.0)` to `Chain_PyCCE` to switch off the extension of `maxtime`. With the defaults the work chain repeats the calculation with a longer `maxtime` until the tail of the echo is flat and close to zero, which a modulated echo, or one that levels off above zero, may never reach. The work chain still repeats the calculation on a shorter window when the echo is gone within the first tenth of the time grid.
- The `t2` in the `results` of the work chain comes from a fit whose amplitude is fixed to the first point. Where the echo is modulated or part of it is lost at short times (common with quadrupolar nuclei), fit `Coherence_Func_Avg.txt` with a free amplitude instead.
- Conventional CCE can diverge for single isotope configurations. `Coherence_Func_Avg.txt` leaves out the configurations whose |L| exceeds 1.05 and `pycce.out` lists them; `Coherence_Func.txt` holds all of them.
- The `label` of the work chain must not contain a `.`.
- `heteronuclear_decoupling` of `Chain_PyCCE` is not supported: it passes structures of one element, which no longer hold the `center_element` atom. Use `isotopes` or `exclude_isotopes` for calculations resolved by species.

Example
-------
`examples/HT_3D_Hosts.py` submits the Hahn echo of Er3+ on the Ca site of CaWO4 with the settings of Le Dantec et al. (measured g-tensor, 183W nuclei only, 67.2 mT in the ab plane). With 40 MPI processes it takes about ten minutes on one node. `examples/Structures_3D/CaWO4.cif` is the cell of Materials Project entry mp-19426 (CC BY 4.0).

`examples/HT_3D_Batch.py` submits one calculation for every row of `examples/Sites_3D.json`. A row is a site, not a structure: it names the structure file (in `Structures_3D`) and gives `center_element`, `center_frac`, `gtensor`, `mag_field` and `maxtime`, plus any other input parameter that should differ from the shared ones set in the script (`field_dir`, `isotopes`, `r_dipole`, ...). The g-tensor has to come from a measurement or from a crystal-field calculation of the ion at that site; the wrapper does not compute it. The table holds three rows: Er3+ in CaWO4 at two field directions (one structure, two rows), and Er3+ on the cubic site of CeO2 with natural abundances, where the sparse 17O bath needs a larger pair cutoff and a longer time window (`examples/Structures_3D/CeO2.cif` is the cell of Materials Project entry mp-20194, CC BY 4.0).

The labels are the keys of the table, so each must be unique. The work chains are collected in a group. A row whose label is already in the group is skipped, and `max_active` limits how many work chains may be unfinished at one time: each site is one job, and schedulers limit the number of submitted jobs per user. Run the script again to submit the rows that were held back, or after adding rows. A work chain that failed stays in the group, so its row is skipped as well: give the row a new label to run it again. `examples/HT_3D_Results.py` writes the echo of every finished site of the group to `Results_3D` and lists a fit with a free amplitude beside the work chain's own fit.

Tested through `Chain_PyCCE` with aiida-pycce 0.5.0, aiida-core 2.9.4 and a development source of PyCCE 1.1.1.


Acknowledgements
================
This work was supported by the Midwest Integrated Center for Computational Materials (MICCoM). MICCoM is part of the Computational Materials Sciences Program funded by the U.S. Department of Energy, Office of Science, Basic Energy Sciences, Materials Sciences, and Engineering Division through the Argonne National Laboratory, under contract No. DEAC02-06CH11357.


