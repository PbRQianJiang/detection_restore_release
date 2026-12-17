"""Single-factor decoding conditions used in Table 2."""

TABLE2_CONDITIONS = {
    "baseline": {"do_sample": True, "temperature": 0.8, "repetition_penalty": 1.0},
    "greedy": {"do_sample": False, "repetition_penalty": 1.0},
    "beam3": {"do_sample": False, "num_beams": 3, "repetition_penalty": 1.0},
    "beam5": {"do_sample": False, "num_beams": 5, "repetition_penalty": 1.0},
    "temp04": {"do_sample": True, "temperature": 0.4, "repetition_penalty": 1.0},
    "temp10": {"do_sample": True, "temperature": 1.0, "repetition_penalty": 1.0},
    "temp12": {"do_sample": True, "temperature": 1.2, "repetition_penalty": 1.0},
    "rep04": {"do_sample": True, "temperature": 0.8, "repetition_penalty": 0.4},
    "rep08": {"do_sample": True, "temperature": 0.8, "repetition_penalty": 0.8},
    "rep12": {"do_sample": True, "temperature": 0.8, "repetition_penalty": 1.2},
}

TRESTORE_CONDITION_WEIGHTS = {
    name: (2.0 if name in {"temp12", "rep12"} else 1.0)
    for name in TABLE2_CONDITIONS
}
