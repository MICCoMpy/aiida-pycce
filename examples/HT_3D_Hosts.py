
# Import AiiDA-related packages
import aiida
from aiida.engine import submit
from aiida.orm import Dict, Float, Str, StructureData, load_code

# Import helper packages
import numpy as np
from ase.io import read

# Import PyCCE work chain, to be submitted as jobs
from aiida_pycce.workchain.Chain_PyCCE import Chain_PyCCE

### -----------------------------------------------------
### Example for the 3D wrapper (code/PyCCE_Wrapper_3D.py):
### Hahn echo of Er3+ on the Ca site of CaWO4, with the
### settings of Le Dantec et al., Sci. Adv. 7, eabj9786
### (2021), supplementary section 2: measured g-tensor,
### 183W nuclei only, 67.2 mT in the ab plane at 46.5 deg
### from a, pure-dephasing (secular) hyperfine, CCE-2.
###
### Like HT_2D_Hosts.py, it assumes that the AiiDA
### framework has been set up properly on your machine.
### -----------------------------------------------------

# Load profile
aiida.load_profile()

# Load code (aiida-pycce, 3D wrapper)
code_pycce = load_code(label="pycce3d@midway")

# Define job submission details
# Each MPI process computes one random isotope configuration
custom_metadata = {
    "options": {
        "account": "pi-gagalli",
        "queue_name": "gagalli-csl2",
        "max_wallclock_seconds": 2 * 60 * 60,
        "import_sys_environment": False,
        "resources": {
            "num_machines": 1,
            "num_mpiprocs_per_machine": 40
        }
    }
}

# Host structure (no dopant) and the site of the central spin
structure = StructureData(ase=read("Structures_3D/CaWO4.cif"))
center_element = "Ca"            # host atom that the ion replaces
center_frac = "0.0 0.0 0.5"      # its fractional coordinates

# g-tensor in the Cartesian frame ASE builds from the CIF (a along x, b in the xy-plane), row-major.
# Give a symmetric matrix, U diag(g1, g2, g3) U^T; here the axes are the crystal axes.
g_perp, g_par = 8.38, 1.247
gtensor = f"{g_perp} 0 0 0 {g_perp} 0 0 0 {g_par}"

# Field direction: a Cartesian vector, or "gmax" for the principal axis of the largest g value.
# In CaWO4 the largest value is shared by the whole ab plane, so the vector is given.
phi = np.radians(46.5)
field_dir = " ".join(f"{x:.8f}" for x in (np.cos(phi), np.sin(phi), 0.0))

# Define input parameters
parameters_pycce = {
    "r_bath": 130.0,
    "r_dipole": 16.0,
    "order": 2,
    "mag_field": 672.0,
    "pulses": 1,
    "mintime": 0.0,
    "maxtime": 80.0,
    "time_npoints": 801,
    "sc_size": 320.0,
    "seed": 1,
    "center_element": center_element,
    "center_frac": center_frac,
    "gtensor": gtensor,
    "field_dir": field_dir,
    "isotopes": "183W 0.145",    # leave out to use every element's natural abundances
    "secular_hf": 1,
}

# Gather inputs
# Note: the label must not contain '.' (the work chain uses it in context keys)
inputs = {
    "code_pycce": code_pycce,
    "calc_params_pycce": Dict(parameters_pycce),
    "custom_metadata": Dict(custom_metadata),
    "structure": structure,
    "label": Str("CaWO4_Er_phi46p5"),
    # With these two set to 1 the work chain does not repeat the calculation with a longer
    # maxtime until the tail of the echo is flat.
    "cf_tol": Float(1.0),
    "cf_tail_max": Float(1.0),
}

# Submit WorkChain
chain = submit(Chain_PyCCE, **inputs)

print(f"Submitted: {chain}")

# The curve is in Coherence_Func_Avg.txt (time in ms). A fit of A * exp(-(t / T2)^n) with a free
# amplitude A to the curve of 40 configurations gives T2 = 27.9 ms, n = 2.74 (Le Dantec et al.:
# 27.2 ms, 2.74 from their CCE; 23.2 ms measured).
