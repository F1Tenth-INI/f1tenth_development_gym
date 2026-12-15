Car parameter files (`VehicleParameters`, `Settings.ENV_CAR_PARAMETER_FILE` / `CONTROLLER_CAR_PARAMETER_FILE`).

- `sim1_car_parameters.yml`: fixed car for simulation, CI and tests. Never updated from measurements, so results and
  regression tests stay comparable over time. Created 2026-12-10 as a copy of ini1.
- `ini1_car_parameters.yml`: physical car INI1 (formerly "yokomo1", VESC). Updated from bench / sysid measurements.
- `ini2_car_parameters.yml`: physical car INI2 (ESP32 + stock Traxxas ESC). Updated from bench / sysid measurements.

Commands are physical (wheel angle, acceleration): actuator calibration belongs in the car's low-level controller,
not in these files. For a model-mismatch experiment, write a temporary copy rather than adding a permanent file.
