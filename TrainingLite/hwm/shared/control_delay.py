"""Control delay the HWM planner compensates."""

from utilities.Settings import Settings


def control_delay_steps() -> int:
    """Control steps of delay the HWM planner compensates (``Settings.CONTROL_DELAY_COMPENSATION_STEPS``).

    Commands issued but not yet applied are replayed this many steps into every rollout.
    None falls back to the simulator's delay, ``round(CONTROL_DELAY / TIMESTEP_CONTROL)``.
    """
    steps = getattr(Settings, "CONTROL_DELAY_COMPENSATION_STEPS", None)
    if steps is None:
        steps = round(float(Settings.CONTROL_DELAY) / float(Settings.TIMESTEP_CONTROL))
    return max(0, int(steps))
