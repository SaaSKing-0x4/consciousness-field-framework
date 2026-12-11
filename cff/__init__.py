from .layers import test_L1, test_L2, test_L3, test_L4, test_L5, test_L6, test_L7

LAYER_TESTS = [
    ("L1", "Qualia/Entropy",    test_L1,  "Spearman rho"),
    ("L2", "Intention",         test_L2,  "Survival ratio"),
    ("L3", "Phase/Memory",      test_L3,  "Cohen's d"),
    ("L4", "Vacuum Texture",    test_L4,  "Mean z-score"),
    ("L5", "Topology/Holonomy", test_L5,  "Holonomy ratio"),
    ("L6", "Echo Field",        test_L6,  "-log10(p)"),
    ("L7", "Longitudinal",      test_L7,  "tau_resid/tau_attn"),
]
