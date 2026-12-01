"""GUARD: the model proposes, code decides.

A model can answer anything: a corner that does not exist, a speed of 9, the word "fast".
The guard keeps what is usable and limits how far one answer can move the car.
"""

LOWEST, HIGHEST = 0.50, 1.50          # allowed corner speeds


def check_speeds(proposal, current, max_step):
    """proposal: what the brain wants, e.g. {"T1": 1.2, "T9": 3, "T2": "fast"}
    current:  the corner speeds of the last lap
    Returns (new speeds, list of things the guard changed)."""
    new, changed = dict(current), []
    if not isinstance(proposal, dict):
        return new, ["the answer had no usable speeds: keeping the old ones"]
    for corner, value in proposal.items():
        if corner not in current:
            changed.append(f"{corner}: no such corner, ignored")
            continue
        try:
            wanted = float(value)
        except (TypeError, ValueError):
            changed.append(f"{corner}: {value!r} is not a number, ignored")
            continue
        allowed = min(max(wanted, current[corner] - max_step, LOWEST), current[corner] + max_step, HIGHEST)
        if abs(allowed - wanted) > 1e-9:
            changed.append(f"{corner}: wanted {wanted:.2f}, allowed {allowed:.2f}")
        new[corner] = round(allowed, 3)
    return new, changed


def check_controls(answer):
    """Tick driver: turn the model's answer into a throttle and a steering between -1 and +1."""
    controls = []
    for name in ("throttle", "steering"):
        try:
            value = float(answer.get(name, 0.0))
        except (TypeError, ValueError, AttributeError):
            value = 0.0
        controls.append(max(-1.0, min(1.0, value)))
    return controls[0], controls[1]
