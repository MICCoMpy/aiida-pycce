
# Import AiiDA-related packages
import aiida
from aiida.engine import submit
from aiida.orm import Dict, Float, Group, Str, StructureData, load_code

# Import helper packages
import json, os, sys
from ase.io import read

# Import PyCCE work chain, to be submitted as jobs
from aiida_pycce.workchain.Chain_PyCCE import Chain_PyCCE

### -----------------------------------------------------
### Batch example for the 3D wrapper (code/PyCCE_Wrapper_3D.py):
### one Hahn-echo calculation for every row of Sites_3D.json.
###
### A row is a site, not a structure: the host structure, the
### atom that the ion replaces, the g-tensor of the ion there,
### the field and the time window. One structure can therefore
### appear in several rows (other sites, other field directions).
###
### The work chains are collected in a group, and a row whose
### label is already in the group is skipped. So the script can
### be run again: after rows were added, or to submit the rows
### that `max_active` held back. To repeat a site, give its row
### a new label.
###
### Like HT_3D_Hosts.py, it assumes that the AiiDA framework
### has been set up properly on your machine.
### -----------------------------------------------------

# Load profile
aiida.load_profile()

# Load code (aiida-pycce, 3D wrapper)
code_pycce = load_code(label="pycce3d@midway")

# Define job submission details (one job per site)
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

# Parameters shared by all sites; a row of the table can replace any of them
parameters_common = {
    "r_bath": 130.0,
    "r_dipole": 16.0,
    "order": 2,
    "pulses": 1,
    "mintime": 0.0,
    "time_npoints": 801,
    "sc_size": 320.0,
    "seed": 1,
    "secular_hf": 1,
}

# Table of sites (label -> row) and the folder with the structure files it names
sites_file = "Sites_3D.json"
structures_folder = "Structures_3D"

# Group that collects the work chains, and how many of them may be unfinished at one time
# (each site is one job, and schedulers limit the number of submitted jobs per user)
group_label = "pycce3d_batch"
max_active = 20

# Every row must hold these. `maxtime` (in ms) is set per site: coherence times differ by
# orders of magnitude between hosts, and the window should cover the decay without wasting
# the time grid. `note` is free text (for example the source of the g-tensor) and is not
# passed on; every other key of a row is an input parameter of the wrapper.
required = ("cif", "center_element", "center_frac", "gtensor", "mag_field", "maxtime")

# Read the table and check all of it before anything is submitted
with open(sites_file) as handle:
    sites = json.load(handle)
runs = {}
for label, row in sites.items():
    row = dict(row)
    row.pop("note", None)
    if "." in label:
        sys.exit(f"{sites_file}: the label `{label}` contains a '.' (the work chain uses the label in context keys)")
    missing = [key for key in required if key not in row]
    if missing:
        sys.exit(f"{sites_file}, row `{label}`: {', '.join(missing)} missing")
    ciffile = os.path.join(structures_folder, row.pop("cif"))
    if not os.path.isfile(ciffile):
        sys.exit(f"{sites_file}, row `{label}`: {ciffile} not found")
    runs[label] = (ciffile, dict(parameters_common, **row))

# Work chains submitted by earlier calls
group, _ = Group.collection.get_or_create(label=group_label)
in_group = {node.inputs.label.value: node for node in group.nodes}
n_active = sum(not node.is_terminated for node in in_group.values())

# Submit calculations (1 job per site)
structures = {}
n_submitted, n_held = 0, 0
for label, (ciffile, parameters) in runs.items():

    if label in in_group:
        continue
    if n_active + n_submitted >= max_active:
        n_held += 1
        continue

    # Rows that name the same file share one structure node
    if ciffile not in structures:
        structures[ciffile] = StructureData(ase=read(ciffile))

    # Gather inputs
    # With cf_tol and cf_tail_max set to 1 the work chain does not repeat the calculation
    # with a longer maxtime until the tail of the echo is flat.
    inputs = {
        "code_pycce": code_pycce,
        "calc_params_pycce": Dict(parameters),
        "custom_metadata": Dict(custom_metadata),
        "structure": structures[ciffile],
        "label": Str(label),
        "cf_tol": Float(1.0),
        "cf_tail_max": Float(1.0),
    }

    # Submit WorkChain
    chain = submit(Chain_PyCCE, **inputs)
    group.add_nodes(chain)
    n_submitted += 1

    print(f"Submitted {label}: {chain}")

print(f"{len(runs)} rows in {sites_file}: {n_submitted} submitted now, {len(in_group)} in group `{group_label}` "
      f"before this call ({n_active} unfinished), {n_held} held back by max_active = {max_active}")
if n_held:
    print("Run the script again when some have finished to submit the rest.")

# HT_3D_Results.py collects the curves of the group and fits them.
