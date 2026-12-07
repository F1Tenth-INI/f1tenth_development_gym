"""Car parameter file of the HWM planner's own model."""

from utilities.Settings import Settings


def planner_car_parameter_file() -> str:
    """``Settings.HWM_PLANNER_CAR_PARAMETER_FILE``, or the simulated car's ``ENV_CAR_PARAMETER_FILE`` when None.

    Separate from the simulator so a simulation can run a car that differs from the planner's model,
    as the physical car does.
    """
    name = getattr(Settings, "HWM_PLANNER_CAR_PARAMETER_FILE", None)
    return str(name) if name else str(Settings.ENV_CAR_PARAMETER_FILE)
