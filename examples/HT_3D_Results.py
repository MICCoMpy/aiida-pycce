
# Import AiiDA-related packages
import aiida
from aiida.orm import CalcJobNode, Group

# Import helper packages
import io, os
import numpy as np
from scipy.optimize import curve_fit

### -----------------------------------------------------
### Collect the results of the work chains that
### HT_3D_Batch.py put in its group: the state of each
### site, its echo (average over the isotope configurations)
### as a text file, and a fit of
###     L(t) = A exp(-(t / T2)^n)
### with a free amplitude A. The work chain's own fit fixes
### A to the first point of the curve; both are listed.
###
### The fit takes the whole curve. Where the echo is
### modulated, or not decayed inside the time window, look
### at the curve before using the numbers.
### -----------------------------------------------------

# Load profile
aiida.load_profile()

# Group of HT_3D_Batch.py, and the folder to write to
group_label = "pycce3d_batch"
results_folder = "Results_3D"


# Hahn-echo decay to fit to (time and T2 in ms)
def echo(t, amplitude, t2, n):
    return amplitude * np.exp(-(t / t2) ** n)


os.makedirs(results_folder, exist_ok=True)
group = Group.collection.get(label=group_label)

table = ["label,state,T2_ms,n,amplitude,T2_workchain_ms,n_workchain"]
for chain in sorted(group.nodes, key=lambda node: node.inputs.label.value):

    label = chain.inputs.label.value
    if not chain.is_finished_ok:
        state = chain.process_state.value
        if chain.is_finished:
            state += f" (exit status {chain.exit_status})"
        table.append(f"{label},{state},,,,,")
        continue

    # The result of a work chain comes from its last calculation
    calc = max((node for node in chain.called if isinstance(node, CalcJobNode)), key=lambda node: node.pk)
    text = calc.outputs.retrieved.get_object_content("Coherence_Func_Avg.txt")
    with open(os.path.join(results_folder, label + ".txt"), "w") as handle:
        handle.write(text)
    times, coherence = np.loadtxt(io.StringIO(text), unpack=True)

    # Fit with a free amplitude, starting from the work chain's fit
    fixed = chain.outputs.results.get_dict()
    try:
        (amplitude, t2, n), _ = curve_fit(echo, times, coherence, p0=[coherence[0], fixed["t2"], fixed["n"]],
                                          bounds=(0.0, np.inf))
        fit = f"{t2:.5g},{n:.3f},{amplitude:.4f}"
    except (RuntimeError, ValueError):
        fit = ",,"
    table.append(f"{label},finished,{fit},{fixed['t2']:.5g},{fixed['n']:.3f}")

with open(os.path.join(results_folder, "summary.csv"), "w") as handle:
    handle.write("\n".join(table) + "\n")
print("\n".join(table))
print(f"\nCurves and summary.csv are in {results_folder}/")
