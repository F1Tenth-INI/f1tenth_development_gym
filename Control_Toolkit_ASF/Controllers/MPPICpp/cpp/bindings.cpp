// Python modules (nanobind) used by mppi_cpp_planner.py. Compiled once per backend:
//   mppi_cpu_ext:  MPPICpu (plain C++ threads), the default, RPGDCpu (rpgd-cpp) and MPPIDualCpu (mppi-dual-agent)
//   mppi_sycl_ext: MPPISycl (Intel oneAPI DPC++), with -DMPPI_BACKEND_SYCL
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>

#ifdef MPPI_BACKEND_SYCL
#include "mppi_sycl.hpp"
#define MPPI_MODULE mppi_sycl_ext
using Planner = mppi::MPPISycl;
using DeviceArg = std::string;  // "gpu", "cpu" or "" (default)
#else
#include "mppi_cpu.hpp"
#include "mppi_dual_cpu.hpp"
#include "rpgd_cpu.hpp"
#define MPPI_MODULE mppi_cpu_ext
using Planner = mppi::MPPICpu;
using DeviceArg = int;  // number of threads, <= 0: hardware threads minus 2 (minus 1 below 8)
#endif

namespace nb = nanobind;
using namespace nb::literals;

using Array = nb::ndarray<const float, nb::c_contig, nb::device::cpu>;
using OutArray = nb::ndarray<float, nb::c_contig, nb::device::cpu>;

static void check_size(const char* name, size_t got, size_t expected) {
    if (got != expected)
        throw std::invalid_argument(std::string(name) + ": expected " + std::to_string(expected) + " float32 values, got "
                                    + std::to_string(got));
}

NB_MODULE(MPPI_MODULE, m) {
    m.doc() = "MPPI Lite planner in C++";
    m.attr("N_CAR_PARAMS") = int(sizeof(mppi::CarParams) / sizeof(float));
    m.attr("N_COST_WEIGHTS") = mppi::N_COST_WEIGHTS;

    nb::class_<Planner>(m, "Planner")
        .def(
            "__init__",
            [](Planner* self, DeviceArg device, int batch_size, int horizon, int intermediate_steps,
               int delay_steps, int max_waypoints, int n_render, float dt, Array noise_std, int noise_knot_spacing,
               Array control_min,
               Array control_max, bool motor_pid, uint64_t seed, Array car_params, Array cost_weights,
               Array wall_distance, Array wall_meta, Array corners, bool high_priority) {
                mppi::PlannerConfig c;
                c.batch_size = batch_size;
                c.horizon = horizon;
                c.intermediate_steps = intermediate_steps;
                c.delay_steps = delay_steps;
                c.max_waypoints = max_waypoints;
                c.n_render = n_render;
                c.dt = dt;
                check_size("noise_std", noise_std.size(), 2);
                check_size("control_min", control_min.size(), 2);
                check_size("control_max", control_max.size(), 2);
                for (int k = 0; k < 2; ++k) {
                    c.noise_std[k] = noise_std.data()[k];
                    c.control_min[k] = control_min.data()[k];
                    c.control_max[k] = control_max.data()[k];
                }
                c.motor_pid = motor_pid;
                c.seed = seed;
                c.noise_knot_spacing = noise_knot_spacing;

                mppi::CarParams p;
                check_size("car_params", car_params.size(), sizeof(p) / sizeof(float));
                std::memcpy(&p, car_params.data(), sizeof(p));
                mppi::CostWeights w;
                check_size("cost_weights", cost_weights.size(), mppi::N_COST_WEIGHTS);
                std::memcpy(&w, cost_weights.data(), sizeof(w));

                if (wall_distance.ndim() != 2) throw std::invalid_argument("wall_distance must be 2D");
                check_size("wall_meta", wall_meta.size(), 5);
                check_size("corners", corners.size(), 8);
                float corner_array[4][2];
                std::memcpy(corner_array, corners.data(), sizeof(corner_array));
#ifdef MPPI_BACKEND_SYCL
                (void)high_priority;  // the GPU does the work
                new (self) Planner(device, c, p, w, wall_distance.data(), int(wall_distance.shape(0)),
                                   int(wall_distance.shape(1)), wall_meta.data(), corner_array);
#else
                new (self) Planner(device, c, p, w, wall_distance.data(), int(wall_distance.shape(0)),
                                   int(wall_distance.shape(1)), wall_meta.data(), corner_array, high_priority);
#endif
            },
            "device"_a, "batch_size"_a, "horizon"_a, "intermediate_steps"_a, "delay_steps"_a, "max_waypoints"_a,
            "n_render"_a, "dt"_a, "noise_std"_a, "noise_knot_spacing"_a, "control_min"_a, "control_max"_a, "motor_pid"_a, "seed"_a,
            "car_params"_a, "cost_weights"_a, "wall_distance"_a, "wall_meta"_a, "corners"_a,
            "high_priority"_a = true)
        .def(
            "plan",
            [](Planner& self, Array state, Array waypoints, Array sent_controls, std::optional<Array> noise,
               OutArray out_plan, OutArray out_trajectory, OutArray out_costs, OutArray out_rollouts) {
                const auto& c = self.config();
                check_size("state", state.size(), mppi::NX);
                if (waypoints.ndim() != 2 || waypoints.shape(1) != mppi::NWP)
                    throw std::invalid_argument("waypoints must have shape (n, 10)");
                check_size("sent_controls", sent_controls.size(), size_t(c.delay_steps) * mppi::NU);
                if (noise) check_size("noise", noise->size(), size_t(c.batch_size) * c.horizon * mppi::NU);
                check_size("out_plan", out_plan.size(), size_t(c.horizon) * mppi::NU);
                check_size("out_trajectory", out_trajectory.size(), size_t(c.horizon) * mppi::NX);
                check_size("out_costs", out_costs.size(), size_t(c.batch_size));
                check_size("out_rollouts", out_rollouts.size(), size_t(c.n_render) * c.horizon * mppi::NX);
                nb::gil_scoped_release release;
                self.plan(state.data(), waypoints.data(), int(waypoints.shape(0)), sent_controls.data(),
                          noise ? noise->data() : nullptr, out_plan.data(), out_trajectory.data(), out_costs.data(),
                          out_rollouts.data());
            },
            "state"_a, "waypoints"_a, "sent_controls"_a, "noise"_a.none(), "out_plan"_a, "out_trajectory"_a,
            "out_costs"_a, "out_rollouts"_a)
        .def("reset", &Planner::reset)
        .def(
            "set_cost_weights",
            [](Planner& self, Array cost_weights) {
                mppi::CostWeights w;
                check_size("cost_weights", cost_weights.size(), mppi::N_COST_WEIGHTS);
                std::memcpy(&w, cost_weights.data(), sizeof(w));
                self.set_weights(w);
            },
            "cost_weights"_a)
        .def_prop_ro("device_name", &Planner::device_name);

#ifndef MPPI_BACKEND_SYCL
    nb::class_<mppi::RPGDCpu>(m, "RPGD")
        .def(
            "__init__",
            [](mppi::RPGDCpu* self, int n_threads, int batch_size, int horizon, int intermediate_steps,
               int gradient_steps, int fixed_steps, int max_waypoints, float dt, float learning_rate, float grad_clip,
               Array control_min, Array control_max, bool motor_pid, Array car_params, Array cost_weights,
               Array wall_distance, Array wall_meta, Array corners, bool high_priority) {
                mppi::RpgdConfig c;
                c.batch_size = batch_size;
                c.horizon = horizon;
                c.intermediate_steps = intermediate_steps;
                c.gradient_steps = gradient_steps;
                c.fixed_steps = fixed_steps;
                c.max_waypoints = max_waypoints;
                c.dt = dt;
                c.learning_rate = learning_rate;
                c.grad_clip = grad_clip;
                check_size("control_min", control_min.size(), 2);
                check_size("control_max", control_max.size(), 2);
                for (int k = 0; k < 2; ++k) {
                    c.control_min[k] = control_min.data()[k];
                    c.control_max[k] = control_max.data()[k];
                }
                c.motor_pid = motor_pid;

                mppi::CarParams p;
                check_size("car_params", car_params.size(), sizeof(p) / sizeof(float));
                std::memcpy(&p, car_params.data(), sizeof(p));
                mppi::CostWeights w;
                check_size("cost_weights", cost_weights.size(), mppi::N_COST_WEIGHTS);
                std::memcpy(&w, cost_weights.data(), sizeof(w));

                if (wall_distance.ndim() != 2) throw std::invalid_argument("wall_distance must be 2D");
                check_size("wall_meta", wall_meta.size(), 5);
                check_size("corners", corners.size(), 8);
                float corner_array[4][2];
                std::memcpy(corner_array, corners.data(), sizeof(corner_array));
                new (self) mppi::RPGDCpu(n_threads, c, p, w, wall_distance.data(), int(wall_distance.shape(0)),
                                         int(wall_distance.shape(1)), wall_meta.data(), corner_array, high_priority);
            },
            "n_threads"_a, "batch_size"_a, "horizon"_a, "intermediate_steps"_a, "gradient_steps"_a,
            "fixed_steps"_a, "max_waypoints"_a, "dt"_a, "learning_rate"_a, "grad_clip"_a, "control_min"_a, "control_max"_a,
            "motor_pid"_a, "car_params"_a, "cost_weights"_a, "wall_distance"_a, "wall_meta"_a, "corners"_a,
            "high_priority"_a = true)
        .def(
            "optimize",
            [](mppi::RPGDCpu& self, Array state, Array waypoints, OutArray q, OutArray adam_m, OutArray adam_v,
               int adam_step, OutArray out_costs, OutArray out_trajectories) {
                const auto& c = self.config();
                const size_t plans = size_t(c.batch_size) * c.horizon * mppi::NU;
                check_size("state", state.size(), mppi::NX);
                if (waypoints.ndim() != 2 || waypoints.shape(1) != mppi::NWP)
                    throw std::invalid_argument("waypoints must have shape (n, 10)");
                check_size("q", q.size(), plans);
                check_size("adam_m", adam_m.size(), plans);
                check_size("adam_v", adam_v.size(), plans);
                check_size("out_costs", out_costs.size(), size_t(c.batch_size));
                check_size("out_trajectories", out_trajectories.size(), size_t(c.batch_size) * c.horizon * mppi::NX);
                nb::gil_scoped_release release;
                self.optimize(state.data(), waypoints.data(), int(waypoints.shape(0)), q.data(), adam_m.data(),
                              adam_v.data(), adam_step, out_costs.data(), out_trajectories.data());
            },
            "state"_a, "waypoints"_a, "q"_a, "adam_m"_a, "adam_v"_a, "adam_step"_a, "out_costs"_a,
            "out_trajectories"_a)
        .def(
            "cost_and_grad",
            [](mppi::RPGDCpu& self, Array state, Array waypoints, Array q, OutArray grad) {
                const auto& c = self.config();
                check_size("state", state.size(), mppi::NX);
                if (waypoints.ndim() != 2 || waypoints.shape(1) != mppi::NWP)
                    throw std::invalid_argument("waypoints must have shape (n, 10)");
                check_size("q", q.size(), size_t(c.horizon) * mppi::NU);
                check_size("grad", grad.size(), size_t(c.horizon) * mppi::NU);
                return self.cost_and_grad(state.data(), waypoints.data(), int(waypoints.shape(0)), q.data(),
                                          grad.data());
            },
            "state"_a, "waypoints"_a, "q"_a, "grad"_a)
        .def(
            "set_cost_weights",
            [](mppi::RPGDCpu& self, Array cost_weights) {
                mppi::CostWeights w;
                check_size("cost_weights", cost_weights.size(), mppi::N_COST_WEIGHTS);
                std::memcpy(&w, cost_weights.data(), sizeof(w));
                self.set_weights(w);
            },
            "cost_weights"_a)
        .def_prop_ro("device_name", &mppi::RPGDCpu::device_name);

    m.attr("N_JOINT_WEIGHTS") = mppi::N_JOINT_WEIGHTS;
    nb::class_<mppi::MPPIDualCpu>(m, "DualPlanner")
        .def(
            "__init__",
            [](mppi::MPPIDualCpu* self, int n_threads, int batch_size, int horizon, int intermediate_steps,
               int delay_steps, int max_waypoints, int n_render, float dt, Array noise_std, int noise_knot_spacing,
               Array control_min, Array control_max, bool motor_pid, uint64_t seed, Array car_params,
               Array cost_weights, Array joint_weights, Array wall_distance, Array wall_meta, Array corners,
               Array lengths, Array widths, int weighting, bool high_priority) {
                constexpr int C = mppi::N_CARS;
                mppi::DualConfig c;
                c.batch_size = batch_size;
                c.horizon = horizon;
                c.intermediate_steps = intermediate_steps;
                c.delay_steps = delay_steps;
                c.max_waypoints = max_waypoints;
                c.n_render = n_render;
                c.dt = dt;
                c.noise_knot_spacing = noise_knot_spacing;
                c.motor_pid = motor_pid;
                c.seed = seed;
                c.weighting = weighting;
                check_size("noise_std", noise_std.size(), C * 2);
                check_size("control_min", control_min.size(), C * 2);
                check_size("control_max", control_max.size(), C * 2);
                for (int i = 0; i < C; ++i)
                    for (int k = 0; k < 2; ++k) {
                        c.cars[i].noise_std[k] = noise_std.data()[i * 2 + k];
                        c.cars[i].control_min[k] = control_min.data()[i * 2 + k];
                        c.cars[i].control_max[k] = control_max.data()[i * 2 + k];
                    }

                mppi::CarParams p[C];
                check_size("car_params", car_params.size(), C * sizeof(mppi::CarParams) / sizeof(float));
                std::memcpy(p, car_params.data(), sizeof(p));
                mppi::CostWeights w[C];
                check_size("cost_weights", cost_weights.size(), C * mppi::N_COST_WEIGHTS);
                std::memcpy(w, cost_weights.data(), sizeof(w));
                mppi::JointWeights jw;
                check_size("joint_weights", joint_weights.size(), mppi::N_JOINT_WEIGHTS);
                std::memcpy(&jw, joint_weights.data(), sizeof(jw));

                if (wall_distance.ndim() != 2) throw std::invalid_argument("wall_distance must be 2D");
                check_size("wall_meta", wall_meta.size(), 5);
                check_size("corners", corners.size(), C * 8);
                check_size("lengths", lengths.size(), C);
                check_size("widths", widths.size(), C);
                float corner_array[C][4][2];
                std::memcpy(corner_array, corners.data(), sizeof(corner_array));
                new (self) mppi::MPPIDualCpu(n_threads, c, p, w, jw, wall_distance.data(), int(wall_distance.shape(0)),
                                             int(wall_distance.shape(1)), wall_meta.data(), corner_array,
                                             lengths.data(), widths.data(), high_priority);
            },
            "n_threads"_a, "batch_size"_a, "horizon"_a, "intermediate_steps"_a, "delay_steps"_a, "max_waypoints"_a,
            "n_render"_a, "dt"_a, "noise_std"_a, "noise_knot_spacing"_a, "control_min"_a, "control_max"_a,
            "motor_pid"_a, "seed"_a, "car_params"_a, "cost_weights"_a, "joint_weights"_a, "wall_distance"_a,
            "wall_meta"_a, "corners"_a, "lengths"_a, "widths"_a, "weighting"_a = 1, "high_priority"_a = true)
        .def(
            "plan",
            [](mppi::MPPIDualCpu& self, Array state, Array waypoints0, Array waypoints1, Array sent_controls,
               std::optional<Array> noise, OutArray out_plan, OutArray out_trajectory, OutArray out_costs,
               OutArray out_plan_cost_parts, OutArray out_rollouts) {
                const auto& c = self.config();
                check_size("state", state.size(), mppi::NX2);
                for (const Array* wp : {&waypoints0, &waypoints1})
                    if (wp->ndim() != 2 || wp->shape(1) != mppi::NWP)
                        throw std::invalid_argument("waypoints must have shape (n, 10)");
                check_size("sent_controls", sent_controls.size(), size_t(c.delay_steps) * mppi::NU2);
                if (noise) check_size("noise", noise->size(), size_t(c.batch_size) * c.horizon * mppi::NU2);
                check_size("out_plan", out_plan.size(), size_t(c.horizon) * mppi::NU2);
                check_size("out_trajectory", out_trajectory.size(), size_t(c.horizon) * mppi::NX2);
                check_size("out_costs", out_costs.size(), size_t(c.batch_size));
                check_size("out_plan_cost_parts", out_plan_cost_parts.size(), 3);
                check_size("out_rollouts", out_rollouts.size(), size_t(c.n_render) * c.horizon * mppi::NX2);
                nb::gil_scoped_release release;
                self.plan(state.data(), waypoints0.data(), int(waypoints0.shape(0)), waypoints1.data(),
                          int(waypoints1.shape(0)), sent_controls.data(), noise ? noise->data() : nullptr,
                          out_plan.data(), out_trajectory.data(), out_costs.data(), out_plan_cost_parts.data(),
                          out_rollouts.data());
            },
            "state"_a, "waypoints0"_a, "waypoints1"_a, "sent_controls"_a, "noise"_a.none(), "out_plan"_a,
            "out_trajectory"_a, "out_costs"_a, "out_plan_cost_parts"_a, "out_rollouts"_a)
        .def("reset", &mppi::MPPIDualCpu::reset)
        .def(
            "set_cost_weights",
            [](mppi::MPPIDualCpu& self, int car, Array cost_weights) {
                mppi::CostWeights w;
                check_size("cost_weights", cost_weights.size(), mppi::N_COST_WEIGHTS);
                std::memcpy(&w, cost_weights.data(), sizeof(w));
                self.set_weights(car, w);
            },
            "car"_a, "cost_weights"_a)
        .def(
            "set_joint_weights",
            [](mppi::MPPIDualCpu& self, Array joint_weights) {
                mppi::JointWeights jw;
                check_size("joint_weights", joint_weights.size(), mppi::N_JOINT_WEIGHTS);
                std::memcpy(&jw, joint_weights.data(), sizeof(jw));
                self.set_joint_weights(jw);
            },
            "joint_weights"_a)
        .def(
            "car_clearance",
            [](mppi::MPPIDualCpu&, Array state, float length0, float width0, float length1, float width1) {
                check_size("state", state.size(), mppi::NX2);
                const auto c0 = mppi::make_body_circles(length0, width0), c1 = mppi::make_body_circles(length1, width1);
                return mppi::car_clearance(state.data(), state.data() + mppi::NX, c0, c1);
            },
            "state"_a, "length0"_a, "width0"_a, "length1"_a, "width1"_a)
        .def_prop_ro("device_name", &mppi::MPPIDualCpu::device_name);
#endif
}
