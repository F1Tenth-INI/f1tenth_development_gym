"""Fast SAC gradient updates for the learner server.

A SAC step on the small racing networks is launch-bound: ~320 tiny GPU kernels whose fixed
cost (~2.9 ms/step) dwarfs the actual math (~30 us). Two paths:

* ``CudaGraphSACUpdater`` (device cuda): the replay buffer is mirrored on the GPU and one whole
  gradient step (sample, critic, actor, entropy coefficient, target net) is captured as a CUDA
  graph and replayed (~0.9 ms/step).
* ``sac_update_eager``: the same math eagerly (CPU, or CUDA with Settings.SAC_CUDA_GRAPH off).

Both match the update the learner did before (n-step gamma, twin critics, auto entropy).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer


class CountingReplayBuffer(ReplayBuffer):
    """SB3 ReplayBuffer that counts adds since the last reset (lets the GPU mirror copy only new rows)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.total_adds = 0
        self.resets = 0

    def add(self, *args, **kwargs) -> None:
        super().add(*args, **kwargs)
        self.total_adds += 1

    def reset(self) -> None:
        super().reset()
        self.total_adds = 0
        self.resets = getattr(self, "resets", -1) + 1


def set_optimizers_capturable(model: SAC, capturable: bool) -> None:
    """Switch the SAC Adam optimizers in or out of CUDA-graph mode (step counters on GPU vs CPU)."""
    opts = [model.actor.optimizer, model.critic.optimizer]
    if getattr(model, "ent_coef_optimizer", None) is not None:
        opts.append(model.ent_coef_optimizer)
    for opt in opts:
        for group in opt.param_groups:
            group["capturable"] = capturable
            for p in group["params"]:
                state = opt.state.get(p)
                if state and torch.is_tensor(state.get("step")):
                    dev = p.device if capturable else torch.device("cpu")
                    state["step"] = state["step"].to(device=dev, dtype=torch.float32)


class GpuReplayMirror:
    """Copy of a CountingReplayBuffer in GPU tensors, with explicit next_obs."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, device: torch.device):
        self.capacity = int(capacity)
        self.device = device
        self.obs = torch.zeros(self.capacity, obs_dim, device=device)
        self.next_obs = torch.zeros(self.capacity, obs_dim, device=device)
        self.actions = torch.zeros(self.capacity, act_dim, device=device)
        self.rewards = torch.zeros(self.capacity, 1, device=device)
        self.dones = torch.zeros(self.capacity, 1, device=device)
        # Number of valid rows, read inside the CUDA graph: update in place only.
        self.valid_f = torch.zeros((), device=device)
        self.valid_l = torch.zeros((), dtype=torch.long, device=device)
        self._synced_adds = 0
        self._synced_resets = -1
        self._size = 0

    def size(self) -> int:
        return self._size

    def sync_from(self, rb: CountingReplayBuffer) -> int:
        """Copy rows added to ``rb`` since the last sync. Call under the replay lock."""
        adds = int(rb.total_adds)
        n_new = adds - self._synced_adds
        full_copy = rb.resets != self._synced_resets or n_new >= rb.buffer_size  # first sync, reset, wrapped
        if full_copy:
            idx = np.arange(rb.size())
        elif n_new == 0:
            return 0
        else:
            idx = (np.arange(rb.pos - n_new, rb.pos)) % rb.buffer_size
        if idx.size:
            if rb.optimize_memory_usage:
                nxt = rb.observations[(idx + 1) % rb.buffer_size, 0]
            else:
                nxt = rb.next_observations[idx, 0]
            t = torch.as_tensor(idx, device=self.device)
            put = lambda dst, src: dst.index_copy_(
                0, t, torch.as_tensor(np.asarray(src, dtype=np.float32).reshape(len(idx), -1), device=self.device)
            )
            put(self.obs, rb.observations[idx, 0])
            put(self.next_obs, nxt)
            put(self.actions, rb.actions[idx, 0])
            put(self.rewards, rb.rewards[idx, 0])
            put(self.dones, rb.dones[idx, 0])
            if full_copy and rb.optimize_memory_usage and rb.full:
                # SB3 overwrote this oldest row's obs with the newest next_obs (its sampler skips the
                # row); an incremental sync copied it earlier, a full copy fills it with its neighbour.
                src, dst = (rb.pos - 1) % rb.buffer_size, rb.pos
                for buf in (self.obs, self.next_obs, self.actions, self.rewards, self.dones):
                    buf[dst] = buf[src]
        self._synced_adds = adds
        self._synced_resets = rb.resets
        self._size = int(rb.size())
        self.valid_f.fill_(float(self._size))
        self.valid_l.fill_(self._size)
        return int(idx.size)


class _SacStep:
    """One SAC gradient step on a batch; returns detached (actor, critic, ent_coef) losses."""

    def __init__(self, model: SAC, n_step: int):
        self.model = model
        self.actor = model.actor
        self.critic = model.critic
        self.critic_target = model.critic_target
        self.gamma_n = float(model.gamma) ** max(1, int(n_step))
        self.tau = float(model.tau)
        self.target_entropy = float(model.target_entropy)
        self.log_ent_coef = getattr(model, "log_ent_coef", None)
        self.ent_coef_optimizer = getattr(model, "ent_coef_optimizer", None)
        self.auto_ent = self.log_ent_coef is not None and self.ent_coef_optimizer is not None
        self.critic_params = list(self.critic.parameters())
        self.target_params = list(self.critic_target.parameters())
        self._zero = torch.zeros((), device=model.device)

    def ent_coef(self) -> torch.Tensor:
        if self.log_ent_coef is not None:
            return torch.exp(self.log_ent_coef.detach())
        return self.model.ent_coef_tensor

    def __call__(self, obs, actions, next_obs, rewards, dones):
        ent_coef = self.ent_coef()
        with torch.no_grad():
            next_actions, next_log_prob = self.actor.action_log_prob(next_obs)
            tq1, tq2 = self.critic_target(next_obs, next_actions)
            target_q = rewards + self.gamma_n * (1 - dones) * (
                torch.min(tq1, tq2) - ent_coef * next_log_prob.reshape(-1, 1)
            )

        q1, q2 = self.critic(obs, actions)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic.optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic.optimizer.step()

        # Critic weights frozen for the actor loss: its backward then skips their unused gradients.
        self.critic.requires_grad_(False)
        new_actions, log_prob = self.actor.action_log_prob(obs)
        q1n, q2n = self.critic(obs, new_actions)
        actor_loss = (ent_coef * log_prob.reshape(-1, 1) - torch.min(q1n, q2n)).mean()
        self.actor.optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor.optimizer.step()
        self.critic.requires_grad_(True)

        if self.auto_ent:
            ent_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
            self.ent_coef_optimizer.zero_grad(set_to_none=True)
            ent_loss.backward()
            self.ent_coef_optimizer.step()
        else:
            ent_loss = self._zero

        with torch.no_grad():
            torch._foreach_lerp_(self.target_params, self.critic_params, self.tau)
        return actor_loss.detach(), critic_loss.detach(), ent_loss.detach()


def sac_update_eager(model: SAC, n_step: int, data) -> tuple:
    """One eager step on an SB3 ReplayBufferSamples batch."""
    step = getattr(model, "_fast_sac_step", None)
    if step is None or step.gamma_n != float(model.gamma) ** max(1, int(n_step)):
        step = model._fast_sac_step = _SacStep(model, n_step)
    return step(data.observations, data.actions, data.next_observations, data.rewards, data.dones)


class CudaGraphSACUpdater:
    """Replays one captured SAC step (sampling from a GpuReplayMirror included) per call."""

    WARMUP_STEPS = 3

    def __init__(self, model: SAC, mirror: GpuReplayMirror, batch_size: int, n_step: int):
        # SB3 builds a torch Normal per call; its argument validation syncs with the CPU,
        # which a CUDA graph cannot contain.
        torch.distributions.Distribution.set_default_validate_args(False)
        self.model = model
        self.mirror = mirror
        self.batch_size = int(batch_size)
        self.n_step = int(n_step)
        self.lrs = self._lrs()
        self._step = _SacStep(model, n_step)
        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._out = None
        set_optimizers_capturable(model, True)

    def _lrs(self):
        opts = [self.model.actor.optimizer, self.model.critic.optimizer, getattr(self.model, "ent_coef_optimizer", None)]
        return tuple(float(g["lr"]) for o in opts if o is not None for g in o.param_groups)

    def matches(self, model: SAC, batch_size: int, n_step: int) -> bool:
        """False when the captured graph is stale (other model, batch size, n-step or learning rate)."""
        return (
            model is self.model
            and int(batch_size) == self.batch_size
            and int(n_step) == self.n_step
            and self._lrs() == self.lrs
        )

    def _sample_and_step(self):
        m = self.mirror
        idx = (torch.rand(self.batch_size, device=m.device) * m.valid_f).long()
        idx = torch.minimum(idx, m.valid_l - 1)
        return self._step(m.obs[idx], m.actions[idx], m.next_obs[idx], m.rewards[idx], m.dones[idx])

    def _capture(self) -> int:
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(self.WARMUP_STEPS):  # real updates: cuBLAS/autograd/Adam state settle first
                self._sample_and_step()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._out = self._sample_and_step()
        self._graph = graph
        graph.replay()  # capturing records the step without running it
        return self.WARMUP_STEPS + 1

    def step(self) -> int:
        """Do gradient steps; returns how many (more than one on the call that captures the graph)."""
        if self._graph is None:
            return self._capture()
        self._graph.replay()
        return 1

    def losses(self) -> tuple[float, float, float]:
        """(actor, critic, ent_coef) losses of the last replayed step; syncs with the GPU."""
        if self._out is None:
            return 0.0, 0.0, 0.0
        return tuple(float(x.item()) for x in self._out)
