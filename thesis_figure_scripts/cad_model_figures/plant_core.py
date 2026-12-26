"""One 10 ms step of the fitted car model in torch (differentiable): steering chain, drive chain, Pacejka / kinematic blend. Port of the
parts of RandomizedSimulator/vehicle_model/model.step that the fitted parameters use; `python torch_ground.py` compares both over 2 s."""
import math

import torch

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DT = 0.01


class tc:                                                  # car state layout and helpers
    R_, VX, VY, TH, TC, TS, X, Y, SL, ST = range(10)

    @staticmethod
    def _wrap(a):
        return torch.atan2(torch.sin(a), torch.cos(a))

    @staticmethod
    def _out(r, vx, vy, psi, x, y, delta):
        vxs = torch.where(vx < 1e-3, torch.full_like(vx, 1e-3), vx)
        slip = torch.atan(vy / vxs)
        return torch.stack([r, vx, vy, psi, torch.cos(psi), torch.sin(psi), x, y, slip, delta], -1)


def core(p, car, delayed, a_act, mu):
    """One 0.01 s step after the delay line: steering chain, drive chain, Pacejka / kinematic blend.
    p(key) -> parameter broadcastable to car[..., 0]. Returns (next car, next motor-lag state)."""
    g = p("g")
    psi_dot, v_x, v_y, psi, s_x, s_y, delta = (car[..., tc.R_], car[..., tc.VX], car[..., tc.VY], car[..., tc.TH],
                                               car[..., tc.X], car[..., tc.Y], car[..., tc.ST])
    # steering chain
    target = delayed[..., 0] * p("steering_multiplier")
    target = target * torch.where(target >= 0, p("steer_gain_left"), p("steer_gain_right"))
    target = target * (1.0 + p("steer_cubic") * (target / p("s_max")) ** 2)
    target = target + p("steer_offset")
    err = target - delta
    rate = torch.where(err.abs() > p("steering_diff_low"), err * p("servo_p"), torch.zeros_like(err))
    rate = torch.minimum(torch.maximum(rate, p("sv_min")), p("sv_max"))
    at_min = (delta <= p("s_min")) & (rate <= 0)
    at_max = (delta >= p("s_max")) & (rate >= 0)
    rate = rate * (~(at_min | at_max)).float()
    delta_dot = torch.minimum(torch.maximum(rate, p("sv_min")), p("sv_max"))
    # drive chain
    a_cmd = delayed[..., 1]
    a = torch.sign(a_cmd) * torch.relu(a_cmd.abs() - p("accel_deadzone"))
    th = torch.tanh(25.0 * a)
    sn, sp = 0.5 * (1 - th), 0.5 * (1 + th)
    a = a * (sn * p("brake_multiplier") + sp * p("accel_multiplier") + torch.relu(1.0 - sn - sp))
    a = torch.where((a < 0) & (v_x <= p("v_dead")), a * p("reverse_gain"), a)
    tau = p("motor_tau")
    alpha = torch.where(tau > 1e-6, 1.0 - torch.exp(-DT / tau.clamp(min=1e-6)), torch.ones_like(tau))
    a_act = a_act + alpha * (a - a_act)
    # back-EMF limit of vehicle_model.model._drive with no-load speed 1e6 (off): a_max * accel_multiplier
    a_lim = (1.0 - v_x.clamp(min=0.0) / 1e6).clamp(min=0.0) * p("a_max") * p("accel_multiplier")
    a_out = torch.where(a_act > 0, torch.minimum(a_act, a_lim), a_act)
    vel = torch.where(v_x == 0.0, torch.full_like(v_x, 1e-4), v_x)
    pos_limit = torch.where(vel > p("v_switch"), p("a_max") * p("v_switch") / vel, p("a_max"))
    bad = ((v_x < p("v_min")) & (a_out < 0)) | ((v_x > p("v_max")) & (a_out > 0))
    a_out = torch.where(bad, torch.zeros_like(a_out), a_out)
    a_out = torch.minimum(torch.maximum(a_out, p("a_min")), pos_limit)
    maxf = mu * g
    a_out = torch.minimum(torch.maximum(a_out, -maxf), maxf)
    sgn = v_x / torch.sqrt(v_x * v_x + p("v_dead") ** 2)
    a_out = a_out - p("c_rr") * g * sgn
    vxd = torch.minimum(torch.maximum(a_out, -maxf), maxf)
    # Pacejka step (gym _pacejka_step)
    lf, lr = p("lf"), p("lr")
    vxs = v_x.abs().clamp(min=1e-3)
    af = -torch.atan((v_y + psi_dot * lf) / vxs) + torch.sign(v_x) * delta
    ar = -torch.atan((v_y - psi_dot * lr) / vxs)
    m, h = p("m"), p("h")
    Fzf = m * (-vxd * h + g * lr) / (lr + lf)
    Fzr = m * (vxd * h + g * lf) / (lr + lf)
    Bf, Cf, Df, Ef = p("B_f"), p("C_f"), p("D_f"), p("E_f")
    Br, Cr, Dr, Er = p("B_r"), p("C_r"), p("D_r"), p("E_r")
    Fyf = mu * Fzf * Df * torch.sin(Cf * torch.atan(Bf * af - Ef * (Bf * af - torch.atan(Bf * af))))
    Fyr = mu * Fzr * Dr * torch.sin(Cr * torch.atan(Br * ar - Er * (Br * ar - torch.atan(Br * ar))))
    lat = torch.sqrt(torch.clamp(1.0 - (vxd / maxf) ** 2, min=1e-4))
    Fyf, Fyr = Fyf * lat, Fyr * lat
    cr = -p("curve_resistance_factor") * torch.sqrt(Fyf * Fyf + Fyr * Fyr) / m * sgn
    vxd_p = torch.minimum(torch.maximum(vxd + cr, -maxf), maxf)
    Iz = p("I_z")
    smin, smax = p("s_min"), p("s_max")
    p_x = s_x + DT * (v_x * torch.cos(psi) - v_y * torch.sin(psi))
    p_y = s_y + DT * (v_x * torch.sin(psi) + v_y * torch.cos(psi))
    p_delta = torch.minimum(torch.maximum(delta + DT * delta_dot, smin), smax)
    p_vx = v_x + DT * (vxd_p - Fyf * torch.sin(delta) / m + v_y * psi_dot)
    p_vy = v_y + DT * ((Fyr + Fyf * torch.cos(delta)) / m - v_x * psi_dot)
    p_psi = tc._wrap(psi + DT * psi_dot)
    p_r = psi_dot + DT * ((-lr * Fyr + lf * Fyf * torch.cos(delta)) / Iz)
    sp_ = tc._out(p_r, p_vx, p_vy, p_psi, p_x, p_y, p_delta)
    # kinematic step (gym _ks_step)
    lwb = lf + lr
    v = torch.where(v_x < 0, -1.0, 1.0) * torch.sqrt(v_x * v_x + v_y * v_y)
    beta = torch.atan(torch.tan(delta) * lr / lwb)
    k_x = s_x + DT * v * torch.cos(psi + beta)
    k_y = s_y + DT * v * torch.sin(psi + beta)
    k_psi = tc._wrap(psi + DT * v * torch.cos(beta) * torch.tan(delta) / lwb)
    k_delta = torch.minimum(torch.maximum(delta + DT * delta_dot, smin), smax)
    v2 = v + DT * vxd
    beta2 = torch.atan(torch.tan(k_delta) * lr / lwb)
    k_vx, k_vy = v2 * torch.cos(beta2), v2 * torch.sin(beta2)
    k_r = k_vx * torch.tan(k_delta) / lwb
    sk = tc._out(k_r, k_vx, k_vy, k_psi, k_x, k_y, k_delta)
    # blend (vehicle_model.model._physics: blend speed per car)
    speed = torch.sqrt(v_x * v_x + v_y * v_y)
    slide_f = (v_y + lf * psi_dot) * torch.cos(delta) - v_x * torch.sin(delta)
    slide_r = v_y - lr * psi_dot
    slide = torch.maximum(slide_f.abs(), slide_r.abs())
    w_speed = 1.0 / (1.0 + torch.exp(-4.8 * (speed - p("blend_speed"))))
    w_slide = 1.0 / (1.0 + torch.exp(-10.0 * (slide - 0.5)))
    w = (1.0 - (1.0 - w_speed) * (1.0 - w_slide))[..., None]
    b = (1 - w) * sk + w * sp_
    sy = (1 - w[..., 0]) * torch.sin(sk[..., tc.TH]) + w[..., 0] * torch.sin(sp_[..., tc.TH])
    cy = (1 - w[..., 0]) * torch.cos(sk[..., tc.TH]) + w[..., 0] * torch.cos(sp_[..., tc.TH])
    ps = torch.atan2(sy, cy)
    out = torch.cat([b[..., :3], ps[..., None], torch.cos(ps)[..., None], torch.sin(ps)[..., None], b[..., 6:]], -1)
    return out, a_act
