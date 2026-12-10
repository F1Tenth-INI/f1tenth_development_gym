"""Frenet-frame Pacejka model and acados OCP for the safe MPC.

State   x = [s, n, mu, v_x, v_y, r, delta]
Control u = [steer_cmd, accel]

``steer_cmd`` and ``accel`` are the raw commands the simulator receives.  As in the
MPPI/RPGD planners, the ESC scales ``accel_multiplier`` / ``brake_multiplier`` of
the controller's car file are part of the model (:func:`esc_accel`); commands are
not pre-divided.  The dynamics replicate ``car_dynamics_pacejka_jax`` for
``Settings.ODE_MODEL_OF_CAR_DYNAMICS``:

* Pacejka slip angles use ``|v_x|`` and ``sign(v_x) * delta`` (valid in reverse);
* a friction ellipse derates both axles by ``sqrt(1 - (a_x / (mu g))^2)``;
* body-frame rates include ``F_yf sin/cos(delta)`` and the ``v_y r``, ``-v_x r`` terms;
* ``ODE:ks`` integrates speed along the kinematic sideslip and resets ``v_x``, ``v_y`` and yaw rate from the steering angle;
* ``ODE:ks_pacejka`` uses the dynamic model when the car is fast or a tyre is sliding, and the kinematic model near standstill.

Every stage has its own duration (parameter), so the same number of stages covers
the whole braking distance: short stages first, longer ones towards the stop.
Each stage is integrated with the same number of explicit Euler sub-steps; its
constraints keep the plan where the simulator's clips are inactive.

The OCP only *proposes* plans.  Long stages, smoothed resistances and raceline
coordinates make it approximate, so it carries no safety argument: ``certifier.py``
replays every plan on the simulator dynamics down to standstill before it is used.
Track and terminal constraints are exact-penalty slacks.
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os

import casadi as ca
import numpy as np

from utilities.Settings import Settings

from . import config as cfg

os.environ.setdefault("ACADOS_SOURCE_DIR", cfg.ACADOS_SOURCE_DIR)

NX_CAR, NU = 7, 2
NX = NX_CAR + 1  # + previous accel command (for the input-rate cost)
IX_S, IX_N, IX_MU, IX_VX, IX_VY, IX_R, IX_DELTA, IX_ACCEL_PREV = range(NX)
IU_STEER, IU_ACCEL = range(NU)
N_BORDER = 8  # left/right border for each car corner


# stage parameters: duration [s], cost weight, extra border margin [m]; terminal set: speed bound [m/s],
# lateral and heading half-widths [m], [rad] of the tube at the end of the plan, steady heading error [rad]
IP_DURATION, IP_WEIGHT, IP_MARGIN, IP_V_TERM, IP_N_TERM, IP_MU_TERM, IP_MU_REF = range(7)
N_PAR = 7

# Slip-angle floor and ks/Pacejka blend, same constants as dynamic_model_pacejka_jax.
VX_SLIP_FLOOR = 1.0e-3       # [m/s] |v_x| floor in the slip angles
KS_SPEED_STEEPNESS = 4.8
KS_SPEED_MID = 1.75          # [m/s] total speed at which the speed-blend is 0.5
KS_SLIDE_STEEPNESS = 10.0
KS_SLIDE_MID = 0.5           # [m/s] axle sliding speed at which the slide-blend is 0.5


def build_interpolants(track, s_after: float):
    knots, values = track.periodic_grid(s_before=5.0, s_after=s_after)
    return {k: ca.interpolant(k, "bspline", [knots], v) for k, v in values.items()}


def _smooth_sign(v, v_dead):
    return v / ca.sqrt(v * v + v_dead * v_dead)


def esc_accel(veh, accel_cmd, steepness=25.0):
    """Acceleration produced by a raw command (``_apply_longitudinal_multipliers`` of the simulator)."""
    blend = ca.tanh(steepness * accel_cmd)
    return accel_cmd * 0.5 * ((1.0 - blend) * veh.brake_multiplier + (1.0 + blend) * veh.accel_multiplier)


def slip_angles(veh, vx, vy, r, delta):
    """Pacejka slip angles. ``|v_x|`` and ``sign(v_x) * delta`` stay valid in reverse."""
    vxs = ca.fmax(ca.fabs(vx), VX_SLIP_FLOOR)
    alpha_f = -ca.atan((vy + r * veh.lf) / vxs) + (vx / vxs) * delta
    alpha_r = -ca.atan((vy - r * veh.lr) / vxs)
    return alpha_f, alpha_r


def ks_blend_weight(veh, vx, vy, r, delta):
    """Dynamic-model weight of ``ODE:ks_pacejka``.

    The dynamic model is used when the car is fast or a tyre is sliding
    (a sideways slide must not be stopped by the kinematic model). Near
    standstill with little slide the weight is about 0.
    """
    speed = ca.sqrt(vx * vx + vy * vy)
    slide_f = (vy + veh.lf * r) * ca.cos(delta) - vx * ca.sin(delta)
    slide_r = vy - veh.lr * r
    slide = ca.fmax(ca.fabs(slide_f), ca.fabs(slide_r))
    w_speed = 1.0 / (1.0 + ca.exp(-KS_SPEED_STEEPNESS * (speed - KS_SPEED_MID)))
    w_slide = 1.0 / (1.0 + ca.exp(-KS_SLIDE_STEEPNESS * (slide - KS_SLIDE_MID)))
    return 1.0 - (1.0 - w_speed) * (1.0 - w_slide)


def body_dynamics(veh, vx, vy, r, delta, steer_cmd, accel):
    """Continuous body-frame rates of one Pacejka step.

    Returns ``(vx_dot, vy_dot, r_dot, delta_dot, a_long, cornering)``.
    ``a_long`` is the command plus rolling resistance; the simulator clips that,
    then clips it again after ``cornering``.  ``F_yf sin/cos(delta)`` and the
    rotating-frame terms sit in the rates and are not part of those clips.
    """
    g = veh.g
    v_dead = max(veh.v_dead, cfg.OCP_V_DEAD)
    rolling = -veh.c_rr * g * _smooth_sign(vx, v_dead)
    a_long = accel + rolling

    alpha_f, alpha_r = slip_angles(veh, vx, vy, r, delta)
    l = veh.lf + veh.lr
    F_zf = veh.m * (-a_long * veh.h + g * veh.lr) / l
    F_zr = veh.m * (a_long * veh.h + g * veh.lf) / l
    Bf, Cf, Df, Ef = veh.C_Pf
    Br, Cr, Dr, Er = veh.C_Pr
    F_yf = veh.mu * F_zf * Df * ca.sin(Cf * ca.atan(Bf * alpha_f - Ef * (Bf * alpha_f - ca.atan(Bf * alpha_f))))
    F_yr = veh.mu * F_zr * Dr * ca.sin(Cr * ca.atan(Br * alpha_r - Er * (Br * alpha_r - ca.atan(Br * alpha_r))))
    # 4WD, load-proportional drive: the same ellipse factor derates both axles.
    lat_scale = ca.sqrt(ca.fmax(1.0 - (a_long / (veh.mu * g)) ** 2, 1.0e-4))
    F_yf, F_yr = F_yf * lat_scale, F_yr * lat_scale

    f_eps = cfg.OCP_LAT_FORCE_SMOOTH
    lat_force = ca.sqrt(F_yf ** 2 + F_yr ** 2 + f_eps ** 2) - f_eps
    cornering = -veh.curve_resistance_factor * lat_force / veh.m * _smooth_sign(vx, v_dead)
    a_x = a_long + cornering
    vx_dot = a_x - F_yf * ca.sin(delta) / veh.m + vy * r
    vy_dot = (F_yr + F_yf * ca.cos(delta)) / veh.m - vx * r
    r_dot = (veh.lf * F_yf * ca.cos(delta) - veh.lr * F_yr) / veh.I_z
    delta_dot = veh.servo_p * (veh.steering_multiplier * steer_cmd - delta)
    return vx_dot, vy_dot, r_dot, delta_dot, a_long, cornering


def frenet_rhs(veh, interp, x, u):
    s, n, mu, vx, vy, r, delta = (x[i] for i in range(NX_CAR))
    steer_cmd, accel = u[0], u[1]
    kappa = interp["kappa"](s)
    vx_dot, vy_dot, r_dot, delta_dot, _, _ = body_dynamics(veh, vx, vy, r, delta, steer_cmd, accel)
    s_dot = (vx * ca.cos(mu) - vy * ca.sin(mu)) / (1.0 - n * kappa)
    n_dot = vx * ca.sin(mu) + vy * ca.cos(mu)
    mu_dot = r - kappa * s_dot
    return ca.vertcat(s_dot, n_dot, mu_dot, vx_dot, vy_dot, r_dot, delta_dot)


def euler_substep(veh, interp, x, u, h, ode_model: str):
    """One simulator sub-step, including the ``ODE:ks_pacejka`` kinematic/dynamic blend."""
    x_dyn = x + h * frenet_rhs(veh, interp, x, u)
    if ode_model == "ODE:pacejka":
        return x_dyn

    s, n, mu, vx, vy, r, delta = (x[i] for i in range(NX_CAR))
    steer_cmd, accel = u[0], u[1]
    kappa = interp["kappa"](s)
    _, _, _, delta_dot, a_long, _ = body_dynamics(veh, vx, vy, r, delta, steer_cmd, accel)
    l_wb = veh.lf + veh.lr
    # CoG kinematic bicycle: speed is integrated along the no-slip direction beta(delta),
    # then v_x, v_y and yaw rate are reset from the steered geometry. Steering changes
    # the direction of the velocity, not its magnitude.
    v = ca.if_else(vx < 0, -1.0, 1.0) * ca.sqrt(vx * vx + vy * vy)
    beta = ca.atan(ca.tan(delta) * veh.lr / l_wb)
    vx_b, vy_b = v * ca.cos(beta), v * ca.sin(beta)
    psi_dot = vx_b * ca.tan(delta) / l_wb
    s_dot = (vx_b * ca.cos(mu) - vy_b * ca.sin(mu)) / (1.0 - n * kappa)
    v1 = v + h * a_long
    delta1 = delta + h * delta_dot
    beta1 = ca.atan(ca.tan(delta1) * veh.lr / l_wb)
    vx1 = v1 * ca.cos(beta1)
    x_kin = ca.vertcat(
        s + h * s_dot,
        n + h * (vx_b * ca.sin(mu) + vy_b * ca.cos(mu)),
        mu + h * (psi_dot - kappa * s_dot),
        vx1,
        v1 * ca.sin(beta1),
        vx1 * ca.tan(delta1) / l_wb,
        delta1,
    )
    if ode_model == "ODE:ks":
        return x_kin
    w = ks_blend_weight(veh, vx, vy, r, delta)
    mixed = (1.0 - w) * x_kin + w * x_dyn
    # Circular blend of the heading error, as ``_blend_states_circular_yaw`` does for yaw.
    mu_b = ca.atan2((1.0 - w) * ca.sin(x_kin[IX_MU]) + w * ca.sin(x_dyn[IX_MU]),
                    (1.0 - w) * ca.cos(x_kin[IX_MU]) + w * ca.cos(x_dyn[IX_MU]))
    return ca.vertcat(mixed[IX_S], mixed[IX_N], mu_b, mixed[IX_VX], mixed[IX_VY], mixed[IX_R], mixed[IX_DELTA])


def corner_offsets(veh):
    half_l, half_w = 0.5 * veh.length, 0.5 * veh.width
    return [(half_l, half_w), (half_l, -half_w), (-half_l, half_w), (-half_l, -half_w)]


def corner_lateral_positions(veh, n, mu):
    return [n + cx * ca.sin(mu) + cy * ca.cos(mu) for cx, cy in corner_offsets(veh)]


def build_ocp(veh, track, dt: float, n_sub: int, name: str):
    from acados_template import AcadosModel, AcadosOcp

    N = cfg.N_HORIZON
    s_after = veh.v_max * cfg.N_HORIZON * dt + 5.0
    interp = build_interpolants(track, s_after)

    x = ca.SX.sym("x", NX)
    u = ca.SX.sym("u", NU)
    s, n, mu, vx, vy, r, delta, accel_prev = (x[i] for i in range(NX))
    steer_cmd = u[IU_STEER]
    accel = esc_accel(veh, u[IU_ACCEL], cfg.OCP_ESC_STEEPNESS)
    par = ca.SX.sym("par", N_PAR)

    def integrate(duration):
        xk = x[:NX_CAR]
        for _ in range(n_sub):
            xk = euler_substep(veh, interp, xk, ca.vertcat(steer_cmd, accel), duration / n_sub,
                               Settings.ODE_MODEL_OF_CAR_DYNAMICS)
        return ca.vertcat(xk, accel)

    model = AcadosModel()
    model.name = name
    model.x = x
    model.u = u
    model.p = par
    model.disc_dyn_expr = integrate(par[IP_DURATION])

    kappa = interp["kappa"](s)
    d_left = interp["d_left"](s)
    d_right = interp["d_right"](s)
    v_ref = interp["v_ref"](s)
    yaw_err = r - kappa * vx
    servo_rate = veh.servo_p * (veh.steering_multiplier * steer_cmd - delta)

    ocp = AcadosOcp()
    ocp.model = model
    ocp.name = name  # otherwise acados appends its own hash and the cached library is never found
    ocp.parameter_values = np.array([dt, 1.0, 0.0, veh.v_max, 1.0, 1.0, 0.0])
    ocp.solver_options.N_horizon = N
    ocp.solver_options.tf = N * dt

    # --- cost ---------------------------------------------------------------------
    # Stage: reward progress along the raceline (the speed is limited only by the constraints)
    # plus quadratic regularisation.  The optional speed term uses the relative error, because an
    # absolute error (vx - v_ref)^2 makes progress into fast sections expensive.
    ocp.cost.cost_type = "EXTERNAL"
    ocp.cost.cost_type_e = "NONLINEAR_LS"
    s_dot = (vx * ca.cos(mu) - vy * ca.sin(mu)) / (1.0 - n * kappa)
    speed_err = 1.0 - vx / ca.fmax(v_ref, 1.0)
    y = ca.vertcat(n, mu, speed_err, yaw_err, vy, servo_rate, accel, accel - accel_prev)
    w = np.array([cfg.W_LATERAL, cfg.W_HEADING, cfg.W_SPEED, cfg.W_YAW_ERR, cfg.W_VY,
                  cfg.W_STEER_RATE, cfg.W_ACCEL, cfg.W_ACCEL_RATE])
    # acados scales every stage by dt, the parameter corrects that to the stage's own duration
    scale = par[IP_WEIGHT] * par[IP_DURATION] / dt
    model.cost_expr_ext_cost = scale * (0.5 * ca.dot(y, w * y) - cfg.W_PROGRESS * s_dot)
    model.cost_y_expr_e = ca.vertcat(n, mu)
    ocp.cost.W_e = cfg.W_TERMINAL_SCALE * np.diag(w[:2])
    ocp.cost.yref_e = np.zeros(2)

    # --- input / state bounds ------------------------------------------------------
    mu_g = veh.mu * veh.g
    steer_lim_lo = veh.s_min / veh.steering_multiplier
    steer_lim_hi = veh.s_max / veh.steering_multiplier
    ocp.constraints.x0 = np.zeros(NX)
    ocp.constraints.idxbu = np.array([IU_STEER, IU_ACCEL])
    ocp.constraints.lbu = np.array([steer_lim_lo, max(veh.a_min, -mu_g) / veh.brake_multiplier])
    ocp.constraints.ubu = np.array([steer_lim_hi, min(veh.a_max, mu_g) / veh.accel_multiplier])
    ocp.constraints.idxbx = np.array([IX_VX, IX_DELTA])
    ocp.constraints.lbx = np.array([0.0, veh.s_min])
    ocp.constraints.ubx = np.array([veh.v_max, veh.s_max])

    # servo rate stays inside [sv_min, sv_max] -> simulator's rate clip never acts
    C = np.zeros((1, NX))
    C[0, IX_DELTA] = -veh.servo_p
    D = np.zeros((1, NU))
    D[0, IU_STEER] = veh.servo_p * veh.steering_multiplier
    ocp.constraints.C = C
    ocp.constraints.D = D
    ocp.constraints.lg = np.array([0.98 * veh.sv_min])
    ocp.constraints.ug = np.array([0.98 * veh.sv_max])

    # --- nonlinear path constraints -------------------------------------------------
    _, _, _, _, a_long, cornering = body_dynamics(veh, vx, vy, r, delta, steer_cmd, accel)
    accel_h = ca.vertcat(
        a_long,                                    # >= -mu g  (rolling clip inactive)
        a_long + cornering,                        # >= -mu g  (cornering clip inactive)
        accel * ca.fmax(vx, veh.v_switch),         # <= a_max * v_switch (power limit inactive)
    )
    accel_lh = np.array([-0.98 * mu_g, -0.98 * mu_g, -1e4])
    accel_uh = np.array([0.98 * mu_g, 0.98 * mu_g, veh.a_max * veh.v_switch])

    corners = corner_lateral_positions(veh, n, mu)
    border_h = ca.vertcat(*[c - d_left for c in corners], *[-c - d_right for c in corners]) + par[IP_MARGIN]
    n_border = N_BORDER
    border_uh = -cfg.BORDER_MARGIN * np.ones(n_border)
    border_lh = -1e3 * np.ones(n_border)

    slip_h = ca.vertcat(*slip_angles(veh, vx, vy, r, delta))
    if Settings.ODE_MODEL_OF_CAR_DYNAMICS == "ODE:ks_pacejka":
        # tyres only matter where the simulator uses the dynamic model
        slip_h = slip_h * ks_blend_weight(veh, vx, vy, r, delta)
    elif Settings.ODE_MODEL_OF_CAR_DYNAMICS == "ODE:ks":
        slip_h = 0.0 * slip_h
    slip_ub = np.array([cfg.MAX_SLIP_FRONT, cfg.MAX_SLIP_REAR])

    # Limits tightened by SOLVER_TIGHTENING: plans that are only approximately converged still pass the certifier.
    tight = 1.0 - cfg.SOLVER_TIGHTENING
    border_uh_ocp = (1.0 + cfg.SOLVER_TIGHTENING) * border_uh

    model.con_h_expr_0 = accel_h
    ocp.constraints.lh_0 = tight * accel_lh
    ocp.constraints.uh_0 = tight * accel_uh

    model.con_h_expr = ca.vertcat(border_h, slip_h, accel_h)
    ocp.constraints.lh = np.concatenate([border_lh, -slip_ub, tight * accel_lh])
    ocp.constraints.uh = np.concatenate([border_uh_ocp, slip_ub, tight * accel_uh])
    ocp.constraints.idxsh = np.arange(n_border + 2)

    # --- terminal set: inside the safe tube around the raceline (tube.py) ---------------------------
    # Speed below the tube's speed bound, lateral offset and heading error inside the tube's cross-section
    # (an ellipse inside it); the planner sets the bounds at the end of the plan.  Approximate (track instead
    # of arc-spline coordinates): the certifier checks the plan exactly.
    tube_h = (n / par[IP_N_TERM]) ** 2 + ((mu - par[IP_MU_REF]) / par[IP_MU_TERM]) ** 2
    model.con_h_expr_e = ca.vertcat(border_h, vx - par[IP_V_TERM], tube_h)
    ocp.constraints.lh_e = np.concatenate([border_lh, [-1e3, -1e3]])
    ocp.constraints.uh_e = np.concatenate([border_uh_ocp, [0.0, 1.0]])
    ns_e = n_border + 2
    ocp.constraints.idxsh_e = np.arange(ns_e)

    z_path = np.concatenate([cfg.SLACK_L1 * np.ones(n_border), cfg.SLIP_SLACK_L1 * np.ones(2)])
    Z_path = np.concatenate([cfg.SLACK_L2 * np.ones(n_border), cfg.SLIP_SLACK_L2 * np.ones(2)])
    ocp.cost.zl = z_path
    ocp.cost.zu = z_path
    ocp.cost.Zl = Z_path
    ocp.cost.Zu = Z_path
    ocp.cost.zl_e = cfg.SLACK_L1 * np.ones(ns_e)
    ocp.cost.zu_e = cfg.SLACK_L1 * np.ones(ns_e)
    ocp.cost.Zl_e = cfg.SLACK_L2 * np.ones(ns_e)
    ocp.cost.Zu_e = cfg.SLACK_L2 * np.ones(ns_e)

    # --- solver ---------------------------------------------------------------------
    so = ocp.solver_options
    so.integrator_type = "DISCRETE"
    so.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    so.qp_solver_cond_N = max(1, N // cfg.QP_COND_BLOCK)
    so.nlp_solver_tol_eq = cfg.NLP_TOL
    so.nlp_solver_tol_ineq = cfg.NLP_TOL
    so.nlp_solver_tol_stat = cfg.NLP_TOL_STAT
    so.nlp_solver_tol_comp = cfg.NLP_TOL
    so.hessian_approx = cfg.HESSIAN_APPROX
    if cfg.HESSIAN_APPROX == "EXACT":
        so.regularize_method = "PROJECT"
    so.nlp_solver_type = "SQP_RTI" if cfg.SQP_MAX_ITER <= 1 else "SQP"
    so.nlp_solver_max_iter = max(1, cfg.SQP_MAX_ITER)
    if so.nlp_solver_type == "SQP":
        so.globalization = cfg.GLOBALIZATION
    so.qp_solver_iter_max = 100
    so.levenberg_marquardt = cfg.LEVENBERG_MARQUARDT
    so.print_level = 0

    code_dir = os.path.join(cfg.CODEGEN_DIR, name)
    ocp.code_export_directory = code_dir

    f_fine = ca.Function("f_fine", [x, u], [integrate(dt)])  # one control period, for the launch guess
    return ocp, f_fine


def _preload_acados_libs() -> None:
    """Make libacados' dependencies resolvable without LD_LIBRARY_PATH."""
    lib_dir = os.path.join(cfg.ACADOS_SOURCE_DIR, "lib")
    for lib in ("libblasfeo.so", "libhpipm.so", "libacados.so"):
        path = os.path.join(lib_dir, lib)
        if os.path.isfile(path):
            ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)


def create_solver(veh, track, dt: float, n_sub: int):
    from acados_template import AcadosOcpSolver

    _preload_acados_libs()
    # The name identifies everything the generated code depends on.
    here = os.path.dirname(os.path.abspath(__file__))
    sources = [open(os.path.join(here, f)).read() for f in ("model.py", "track.py")]
    lib_stat = os.stat(os.path.join(cfg.ACADOS_SOURCE_DIR, "lib", "libacados.so"))
    tunables = {k: getattr(cfg, k) for k in dir(cfg) if k.isupper()}
    key = repr((track.fingerprint, sorted(tunables.items()), sorted(veh.to_dict().items()), dt, n_sub,
                Settings.ODE_MODEL_OF_CAR_DYNAMICS, sources, (lib_stat.st_size, lib_stat.st_mtime_ns)))
    name = "safe_mpc_" + hashlib.sha1(key.encode()).hexdigest()[:12]
    ocp, f_fine = build_ocp(veh, track, dt, n_sub, name)
    code_dir = ocp.code_export_directory
    json_file = os.path.join(code_dir, f"{name}.json")
    lib = os.path.join(code_dir, f"libacados_ocp_solver_{name}.so")
    os.makedirs(cfg.CODEGEN_DIR, exist_ok=True)
    with open(os.path.join(cfg.CODEGEN_DIR, f"{name}.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # parallel runs must not generate the same solver at once
        cached = os.path.isfile(json_file) and os.path.isfile(lib)
        # acados' own reuse check fails on this OCP (an internal exception counts as "do not reuse")
        solver = AcadosOcpSolver(ocp, json_file=json_file, build=not cached, generate=not cached, verbose=False,
                                 check_reuse_possible=False)
    return solver, f_fine
