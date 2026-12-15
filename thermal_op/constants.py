"""Physical constants, material library and the fixed reference scales used to
nondimensionalize fields before they reach the network. All values are SI."""

# In-plane thermal conductivity, W/(m K). "Effective" entries are
# thickness-averaged values for a region of the die, not bulk numbers.
MATERIALS = {
    "silicon": 148.0,
    "copper_tsv_array": 250.0,   # dense Cu TSV / thick-metal region (effective)
    "beol_dense": 60.0,          # region dominated by low-k BEOL stack (effective)
    "polysilicon": 30.0,
    "oxide_trench": 1.4,         # SiO2 deep trench / isolation slot
}
K_SILICON = MATERIALS["silicon"]

# --- Reference scales (fixed, NOT fit to data, so they never drift between runs)
THICKNESS_REF = 200e-6              # m
G_REF = K_SILICON * THICKNESS_REF   # W/K, sheet conductance of a 200 um Si die
DT_REF = 10.0                       # K, temperature-rise scale

# W/cm^2 <-> W/m^2
W_PER_CM2 = 1e4
