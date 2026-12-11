"""Clean-room PPO-JO (Proximal Policy Optimization for Joint Offloading, Resource Allocation & Trajectory).

Classification: sameclass_development_non_author_equivalent, formal_eligible=0/60, formal_confirmed=0/60.
Architecture:
  - Scale-generalizing, permutation-equivariant Multi-Head Self-Attention (MHSA) actor-critic in PyTorch.
  - Handles variable UD counts M in [20, 150], variable task data sizes (upper & fixed), and variable SUAV CPU.
  - Jointly outputs:
      (1) Per-UD discrete offloading decision a_m in {0, 1, ..., 5} (Categorical);
      (2) Per-UD continuous resource priority logits (u_cpu_m, u_bw_m) mapped via group-wise softmax
          onto exact simplices (sum z = 1, sum w = 1, zero share-sum violations);
      (3) Per-SUAV continuous 2D displacement Delta q_n in R^2 clamped to ||Delta q_n|| <= v_max * dt = 25 m
          and arena [0, 1000]^2.
  - Trained with factored clipped PPO + GAE (combined per-UD + global critic credit assignment + KL early stop)
    strictly on disjoint training seeds (76112001-76112400).
  - Never sees evaluation seeds (76112501-76112510) or reserved holdout seeds (86111001-86111032).
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import wave3_common as C  # noqa: E402
import wave1 as W  # noqa: E402

HEIGHTS = np.array([300.0, 100.0, 100.0, 100.0, 100.0])
BANDWIDTH = np.array([10.0, 5.0, 5.0, 5.0, 5.0]) * 1e6
SERVER0 = np.array([[500.0, 500.0], [100.0, 100.0], [100.0, 900.0], [900.0, 900.0], [900.0, 100.0]])
VARPI = 8.2e-9
P_TX = 0.1
V_MAX = 25.0
AREA = 1000.0
D_MIN = 10.0
E_BUDGET = 220.0

UD_FEAT_DIM = 68
UAV_FEAT_DIM = 18


def _pct_rank(x: np.ndarray) -> np.ndarray:
    """Normalized percentile rank in [0, 1] (higher value -> closer to 1)."""
    n = len(x)
    if n <= 1:
        return np.zeros(n, dtype=np.float32)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float32)
    ranks[order] = np.linspace(0.0, 1.0, n, dtype=np.float32)
    return ranks


def build_features(
    user_xy: np.ndarray,
    velocity: np.ndarray,
    server_xy: np.ndarray,
    data_bits: np.ndarray,
    cycles_per_bit: np.ndarray,
    user_cpu: np.ndarray,
    rates: np.ndarray,
    suav_cpu_ghz: float,
    running_suav_e: np.ndarray,
    slot_frac: float,
    deadline_s: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Build dimensionless, permutation-equivariant per-UD and per-SUAV observation tensors."""
    M = len(data_bits)
    cycles = data_bits * cycles_per_bit
    cpu = np.array([30.0, suav_cpu_ghz, suav_cpu_ghz, suav_cpu_ghz, suav_cpu_ghz]) * 1e9
    a = cycles[None, :] / cpu[:, None]              # [5, M]
    b = data_bits[None, :] / np.maximum(rates, 1.0) # [5, M]
    ld = cycles / user_cpu
    le = 1e-28 * (user_cpu ** 2) * cycles
    lc = 0.7 * ld + 0.3 * le
    C0 = max(float(lc.sum()), 1e-12)
    E0 = max(float(le.sum()), 1e-12)

    suav_xy = server_xy[1:]
    nearest = np.argmin(np.sum((suav_xy[:, None, :] - user_xy[None, :, :]) ** 2, axis=2), axis=0)

    # Per-UD features [M, 68]
    feats = np.zeros((M, UD_FEAT_DIM), dtype=np.float32)
    idx = 0
    feats[:, idx:idx + 2] = user_xy / AREA; idx += 2
    feats[:, idx:idx + 2] = np.clip(velocity / 5.0, -3.0, 3.0); idx += 2
    feats[:, idx] = data_bits / 1e6; idx += 1
    feats[:, idx] = cycles_per_bit / 1000.0; idx += 1
    feats[:, idx] = cycles / 1e9; idx += 1
    feats[:, idx] = user_cpu / 2e9; idx += 1
    feats[:, idx] = np.clip(ld / deadline_s, 0.0, 5.0); idx += 1
    feats[:, idx] = np.clip(le, 0.0, 5.0); idx += 1
    feats[:, idx] = np.clip(lc, 0.0, 5.0); idx += 1

    # Server-specific relative features (5 servers x 7 = 35)
    savings = np.zeros((5, M), dtype=np.float32)
    for s in range(5):
        rel = (server_xy[s][None, :] - user_xy) / AREA
        dist = np.linalg.norm(rel, axis=1)
        single_d = a[s] + b[s]
        single_e = P_TX * b[s]
        single_c = 0.7 * single_d + 0.3 * single_e
        savings[s] = lc - single_c
        suav_ce = (VARPI * cycles / E_BUDGET) if s > 0 else np.zeros(M)
        feats[:, idx:idx + 2] = rel; idx += 2
        feats[:, idx] = dist; idx += 1
        feats[:, idx] = np.clip(a[s] / deadline_s, 0.0, 3.0); idx += 1
        feats[:, idx] = np.clip(b[s] / deadline_s, 0.0, 3.0); idx += 1
        feats[:, idx] = np.clip(savings[s] / np.maximum(lc, 1e-3), -3.0, 3.0); idx += 1
        feats[:, idx] = np.clip(suav_ce * 10.0, 0.0, 5.0); idx += 1

    # Symmetry-breaking relative rank & nearest-SUAV indicators (10 features)
    for n in range(4):
        feats[:, idx] = (nearest == n).astype(np.float32); idx += 1
    feats[:, idx] = _pct_rank(lc); idx += 1
    for s in range(5):
        feats[:, idx] = _pct_rank(savings[s]); idx += 1

    # Global context broadcast (12 features)
    feats[:, idx] = M / 100.0; idx += 1
    feats[:, idx] = suav_cpu_ghz / 30.0; idx += 1
    feats[:, idx] = deadline_s; idx += 1
    feats[:, idx] = slot_frac; idx += 1
    feats[:, idx:idx + 4] = np.clip(running_suav_e / E_BUDGET, 0.0, 3.0); idx += 4
    feats[:, idx] = float(np.mean(data_bits)) / 1e6; idx += 1
    feats[:, idx] = float(np.mean(lc)); idx += 1
    feats[:, idx] = float(np.mean(ld > deadline_s)); idx += 1
    feats[:, idx] = float(np.sum(cycles)) / (1e9 * 100.0); idx += 1
    assert idx == UD_FEAT_DIM, f"Expected {UD_FEAT_DIM}, got {idx}"

    # Per-SUAV features [4, 18]
    uav_feats = np.zeros((4, UAV_FEAT_DIM), dtype=np.float32)
    w_cyc = cycles / max(float(cycles.sum()), 1e-12)
    global_centroid = (w_cyc[:, None] * user_xy).sum(axis=0)
    for n in range(4):
        j = 0
        uav_feats[n, j:j + 2] = suav_xy[n] / AREA; j += 2
        for k in range(4):
            if k == n:
                continue
            diff = (suav_xy[k] - suav_xy[n]) / AREA
            uav_feats[n, j:j + 2] = diff; j += 2
            uav_feats[n, j] = float(np.linalg.norm(diff)); j += 1
        uav_feats[n, j:j + 2] = (global_centroid - suav_xy[n]) / AREA; j += 2
        ids = np.flatnonzero(nearest == n)
        if len(ids) > 0:
            wc = cycles[ids] / max(float(cycles[ids].sum()), 1e-12)
            loc_c = (wc[:, None] * user_xy[ids]).sum(axis=0)
            uav_feats[n, j:j + 2] = (loc_c - suav_xy[n]) / AREA
            uav_feats[n, j + 2] = len(ids) / float(M)
        else:
            uav_feats[n, j:j + 2] = (global_centroid - suav_xy[n]) / AREA
            uav_feats[n, j + 2] = 0.0
        j += 3
        uav_feats[n, j] = float(np.clip(running_suav_e[n] / E_BUDGET, 0.0, 3.0)); j += 1
        uav_feats[n, j] = M / 100.0; j += 1
        assert j == UAV_FEAT_DIM, f"Expected {UAV_FEAT_DIM}, got {j}"

    aux = dict(a=a, b=b, cycles=cycles, ld=ld, le=le, lc=lc, C0=C0, E0=E0, rates=rates)
    return feats, uav_feats, aux


class PPOJOActorCritic(nn.Module):
    """Permutation-equivariant MHSA actor-critic with per-UD + global critic heads."""

    def __init__(self, ud_dim: int = UD_FEAT_DIM, uav_dim: int = UAV_FEAT_DIM, hidden: int = 96):
        super().__init__()
        self.hidden = hidden
        self.ud_in = nn.Sequential(
            nn.Linear(ud_dim, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
        )
        # Lightweight 4-head self-attention across UDs for contention-aware offloading coordination
        self.attn = nn.MultiheadAttention(embed_dim=hidden, num_heads=4, batch_first=True)
        self.attn_norm = nn.LayerNorm(hidden)
        self.ud_ffn = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.ud_norm = nn.LayerNorm(hidden)

        self.ud_head = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.Tanh(),
        )
        self.offload_logits = nn.Linear(hidden, 6)
        self.res_mean = nn.Linear(hidden, 2)
        self.res_logstd = nn.Parameter(torch.full((2,), -0.8))
        self.ud_critic = nn.Linear(hidden, 1)

        self.uav_head = nn.Sequential(
            nn.Linear(uav_dim + hidden * 2, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden // 2),
            nn.Tanh(),
        )
        self.traj_mean = nn.Linear(hidden // 2, 2)
        self.traj_logstd = nn.Parameter(torch.full((2,), -0.8))

        self.global_critic = nn.Sequential(
            nn.Linear(hidden * 2 + uav_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden // 2),
            nn.Tanh(),
            nn.Linear(hidden // 2, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.offload_logits.weight, gain=0.05)
        # Mild local bias prevents catastrophic 100%-overload collapse at step 0
        with torch.no_grad():
            self.offload_logits.bias.copy_(torch.tensor([0.9, 0.0, 0.0, 0.0, 0.0, 0.0]))
        nn.init.orthogonal_(self.res_mean.weight, gain=0.05)
        nn.init.orthogonal_(self.traj_mean.weight, gain=0.05)
        nn.init.orthogonal_(self.ud_critic.weight, gain=1.0)
        nn.init.orthogonal_(self.global_critic[-1].weight, gain=1.0)

    def forward(self, ud_x: torch.Tensor, uav_x: torch.Tensor):
        h0 = self.ud_in(ud_x)                         # [M, H]
        h_b = h0.unsqueeze(0)                         # [1, M, H]
        attn_out, _ = self.attn(h_b, h_b, h_b, need_weights=False)
        h1 = self.attn_norm(h0 + attn_out.squeeze(0))
        h_ud = self.ud_norm(h1 + self.ud_ffn(h1))     # [M, H]

        h_mean = h_ud.mean(dim=0, keepdim=True)       # [1, H]
        h_max = h_ud.max(dim=0, keepdim=True).values  # [1, H]
        g = torch.cat([h_mean, h_max], dim=-1)        # [1, 2H]

        ud_in = torch.cat([h_ud, g.expand(h_ud.size(0), -1)], dim=-1)
        u_h = self.ud_head(ud_in)
        off_logits = self.offload_logits(u_h)         # [M, 6]
        res_mu = 2.0 * torch.tanh(self.res_mean(u_h)) # [M, 2]
        v_ud = self.ud_critic(u_h).squeeze(-1)        # [M]

        uav_in = torch.cat([uav_x, g.expand(4, -1)], dim=-1)
        v_h = self.uav_head(uav_in)
        traj_mu = torch.tanh(self.traj_mean(v_h))     # [4, 2]

        c_in = torch.cat([g.squeeze(0), uav_x.mean(dim=0)], dim=-1)
        v_glob = self.global_critic(c_in).squeeze(-1) # scalar

        res_std = torch.exp(torch.clamp(self.res_logstd, -2.2, 0.2))
        traj_std = torch.exp(torch.clamp(self.traj_logstd, -2.2, 0.2))
        return off_logits, res_mu, res_std, traj_mu, traj_std, v_ud, v_glob

    @torch.no_grad()
    def act(self, ud_x: torch.Tensor, uav_x: torch.Tensor, deterministic: bool = False):
        off_logits, res_mu, res_std, traj_mu, traj_std, v_ud, v_glob = self.forward(ud_x, uav_x)
        off_dist = torch.distributions.Categorical(logits=off_logits)
        res_dist = torch.distributions.Normal(res_mu, res_std)
        traj_dist = torch.distributions.Normal(traj_mu, traj_std)
        if deterministic:
            off_act = off_logits.argmax(dim=-1)
            res_act = res_mu
            traj_act = traj_mu
        else:
            off_act = off_dist.sample()
            res_act = res_dist.sample()
            traj_act = traj_dist.sample()
        lp_off = off_dist.log_prob(off_act)
        lp_res = res_dist.log_prob(res_act).sum(dim=-1)
        lp_traj = traj_dist.log_prob(traj_act).sum(dim=-1)
        return off_act, res_act, traj_act, lp_off, lp_res, lp_traj, v_ud, v_glob

    def evaluate_actions(self, ud_x, uav_x, off_act, res_act, traj_act):
        off_logits, res_mu, res_std, traj_mu, traj_std, v_ud, v_glob = self.forward(ud_x, uav_x)
        off_dist = torch.distributions.Categorical(logits=off_logits)
        res_dist = torch.distributions.Normal(res_mu, res_std)
        traj_dist = torch.distributions.Normal(traj_mu, traj_std)
        lp_off = off_dist.log_prob(off_act)
        lp_res = res_dist.log_prob(res_act).sum(dim=-1)
        lp_traj = traj_dist.log_prob(traj_act).sum(dim=-1)
        ent = (
            off_dist.entropy().mean()
            + 0.2 * res_dist.entropy().sum(dim=-1).mean()
            + 0.2 * traj_dist.entropy().sum(dim=-1).mean()
        )
        return lp_off, lp_res, lp_traj, ent, v_ud, v_glob


def apply_ppo_action(
    engine,
    server_xy: np.ndarray,
    aux: dict,
    off_act: np.ndarray,
    res_act: np.ndarray,
    traj_act: np.ndarray,
    deadline_s: float = 1.0,
    use_exact_decoder: bool = False,
) -> dict:
    """Execute one physical step from PPO-JO outputs using the exact shared physical formulas."""
    M = len(off_act)
    raw_delta = np.tanh(traj_act) * V_MAX
    norms = np.linalg.norm(raw_delta, axis=1, keepdims=True)
    scale = np.minimum(1.0, V_MAX / np.maximum(norms, 1e-12))
    delta = raw_delta * scale
    next_xy = server_xy.copy()
    next_xy[1:] = np.clip(server_xy[1:] + delta, 0.0, AREA)

    speeds = np.linalg.norm(next_xy[1:] - server_xy[1:], axis=1)
    prop_e = engine.propulsion_j(speeds)

    min_sep = float("inf")
    for i in range(4):
        for j in range(i + 1, 4):
            d = float(engine.path_distance(server_xy[i + 1], server_xy[j + 1], next_xy[i + 1], next_xy[j + 1]))
            if d < min_sep:
                min_sep = d

    delay = aux["ld"].copy()
    ud_energy = aux["le"].copy()
    cpu_share = np.zeros(M)
    bw_share = np.zeros(M)
    comp_e = np.zeros(4)

    for s in range(5):
        ids = np.flatnonzero(off_act == s + 1)
        k = len(ids)
        if k == 0:
            continue
        a_s = aux["a"][s, ids]
        b_s = aux["b"][s, ids]
        if s > 0:
            comp_e[s - 1] = float(VARPI * aux["cycles"][ids].sum())
        if use_exact_decoder:
            r = engine.decode_resources(a_s, b_s, deadline_s)
            if r["feasible"]:
                z, w = r["cpu"], r["bandwidth"]
            else:
                sa, sb = np.sqrt(a_s), np.sqrt(b_s)
                z = sa / max(float(sa.sum()), 1e-12)
                w = sb / max(float(sb.sum()), 1e-12)
        else:
            zc = np.clip(res_act[ids, 0], -6.0, 6.0)
            wc = np.clip(res_act[ids, 1], -6.0, 6.0)
            zc -= zc.max()
            wc -= wc.max()
            ez, ew = np.exp(zc), np.exp(wc)
            z = ez / ez.sum()
            w = ew / ew.sum()
        cpu_share[ids] = z
        bw_share[ids] = w
        rd = b_s / np.maximum(w, 1e-12)
        dl = a_s / np.maximum(z, 1e-12) + rd
        delay[ids] = dl
        ud_energy[ids] = P_TX * rd

    suav_e = comp_e + prop_e
    remote = off_act > 0
    ud_cost_vec = 0.7 * delay + 0.3 * ud_energy
    cost = float(np.sum(ud_cost_vec))
    rem_viol = int(np.sum(delay[remote] > deadline_s + 1e-8))
    loc_miss = int(np.sum(delay[~remote] > deadline_s + 1e-8))
    max_rem_d = float(delay[remote].max()) if remote.any() else 0.0

    # Per-UD normalized reward (clear local credit assignment, clipped for stability!)
    c_bar = aux["C0"] / float(M)
    suav_over = np.maximum(0.0, suav_e - E_BUDGET) / E_BUDGET  # [4]
    ud_e_pen = np.zeros(M, dtype=np.float32)
    for n in range(4):
        ud_e_pen[off_act == n + 2] = float(suav_over[n])
    ud_dl_pen = np.where(remote, np.maximum(0.0, delay - deadline_s) / deadline_s, 0.0)
    ud_rew = np.clip(-(ud_cost_vec / max(c_bar, 1e-6)) - 4.0 * ud_dl_pen - 1.2 * ud_e_pen, -4.5, 0.5).astype(np.float32)

    # Team reward (matching He et al. QoE objective + constraint penalties)
    dl_excess = float(np.mean(ud_dl_pen))
    e_excess = float(np.mean(suav_over))
    sep_excess = max(0.0, (D_MIN - min_sep) / D_MIN)
    team_rew = float(np.clip(-(cost / aux["C0"]) - 4.0 * dl_excess - 0.8 * e_excess - 4.0 * sep_excess, -4.5, 0.5))

    return dict(
        next_xy=next_xy,
        cost=cost,
        delay=float(np.mean(delay)),
        ud_energy=float(np.sum(ud_energy)),
        ud_local_energy=float(np.sum(ud_energy[~remote])),
        ud_radio_energy=float(np.sum(ud_energy[remote])),
        suav_energy=float(np.mean(suav_e)),
        suav_energy_each=suav_e,
        max_suav_energy=float(suav_e.max()),
        remote_deadline_violations=rem_viol,
        local_deadline_misses=loc_miss,
        max_remote_delay=max_rem_d,
        min_sep=min_sep,
        offloaded=int(remote.sum()),
        reward=team_rew,
        ud_reward=ud_rew,
    )


def evaluate_ppo_episode(
    model: PPOJOActorCritic,
    seed: int,
    cond: dict,
    slots: int = 100,
    deadline_s: float = 1.0,
    deterministic: bool = True,
    use_exact_decoder: bool = False,
    allow_val_seed: bool = False,
) -> dict:
    if allow_val_seed:
        C.check_train_seed(seed)
    else:
        C.check_eval_seed(seed)
    engine = W.load_engine()
    trace, user_cpu = W.make_trace(seed, cond["users"], cond["data_min_mbit"], cond["data_max_mbit"], slots)
    server_xy = SERVER0.copy()
    running_e = np.full(4, 170.0)
    rows = []
    t0_ep = time.perf_counter()
    model.eval()
    for i, tr in enumerate(trace):
        t0 = time.perf_counter()
        rates = engine.channel_rates(tr["user_xy"], server_xy, HEIGHTS, BANDWIDTH, 2e9)
        ud_f, uav_f, aux = build_features(
            tr["user_xy"], tr["velocity"], server_xy,
            tr["data_bits"], tr["cycles_per_bit"], user_cpu, rates,
            cond["suav_cpu_ghz"], running_e, i / float(max(slots, 1)), deadline_s,
        )
        ud_t = torch.from_numpy(ud_f)
        uav_t = torch.from_numpy(uav_f)
        off_t, res_t, traj_t, _, _, _, _, _ = model.act(ud_t, uav_t, deterministic=deterministic)
        out = apply_ppo_action(
            engine, server_xy, aux,
            off_t.numpy(), res_t.numpy(), traj_t.numpy(),
            deadline_s=deadline_s, use_exact_decoder=use_exact_decoder,
        )
        wall = time.perf_counter() - t0
        running_e = 0.9 * running_e + 0.1 * out["suav_energy_each"]
        rows.append(
            {
                "slot": i,
                "cost": out["cost"],
                "delay": out["delay"],
                "ud_energy": out["ud_energy"],
                "suav_energy": out["suav_energy"],
                "suav_energy_each": out["suav_energy_each"].tolist(),
                "max_suav_energy": out["max_suav_energy"],
                "remote_deadline_violations": out["remote_deadline_violations"],
                "local_deadline_misses": out["local_deadline_misses"],
                "max_remote_delay": out["max_remote_delay"],
                "wall_s": wall,
                "min_sep": out["min_sep"],
                "offloaded": out["offloaded"],
                "q": server_xy.tolist(),
                "q_next": out["next_xy"].tolist(),
                "ud_local_energy": out["ud_local_energy"],
                "ud_radio_energy": out["ud_radio_energy"],
            }
        )
        server_xy = out["next_xy"]
    method_name = "PPO-JO+Decode" if use_exact_decoder else "PPO-JO"
    return {
        **W.CLASSIFICATION,
        "method": method_name,
        "seed": seed,
        "cond": cond,
        "deadline": deadline_s,
        "channel": "mean",
        "deterministic": deterministic,
        "rows": rows,
        "completed_slots": len(rows),
        "requested_slots": slots,
        "error": None,
        "episode_wall_s": time.perf_counter() - t0_ep,
    }


def train_ppo_jo(
    out_dir: Path,
    total_updates: int = 240,
    episodes_per_update: int = 10,
    horizon_slots: int = 20,
    ppo_epochs: int = 4,
    lr_start: float = 4.0e-4,
    lr_end: float = 5.0e-5,
    gamma: float = 0.95,
    gae_lambda: float = 0.92,
    clip_eps: float = 0.2,
    target_kl: float = 0.03,
    ent_coef: float = 0.008,
    val_coef: float = 0.5,
    train_seed: int = 20261210,
) -> tuple[PPOJOActorCritic, dict]:
    """Train clean-room PPO-JO strictly on disjoint training seeds 76112001-76112400."""
    torch.set_num_threads(4)
    torch.manual_seed(train_seed)
    np.random.seed(train_seed)
    rng = np.random.default_rng(train_seed)
    engine = W.load_engine()

    train_conds = list(W.unique_conditions().values())
    train_seeds = list(C.TRAIN_SEEDS)
    val_seeds = [76112401, 76112402, 76112403]
    val_conds = [
        {"users": 60, "data_min_mbit": 0.2, "data_max_mbit": 1.0, "suav_cpu_ghz": 20.0},
        {"users": 60, "data_min_mbit": 1.0, "data_max_mbit": 1.0, "suav_cpu_ghz": 20.0},
        {"users": 100, "data_min_mbit": 0.2, "data_max_mbit": 1.0, "suav_cpu_ghz": 20.0},
    ]

    model = PPOJOActorCritic()
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=lr_start, eps=1e-5)

    out_dir.mkdir(parents=True, exist_ok=True)
    curve_rows = []
    t_start = time.perf_counter()
    total_transitions = 0

    def quick_val():
        costs, rem_v, suav_e, off_r = [], [], [], []
        for c in val_conds:
            for s in val_seeds:
                ep = evaluate_ppo_episode(model, s, c, slots=50, deterministic=True, allow_val_seed=True)
                m = W.episode_metrics(ep["rows"])
                costs.append(m["ud_total_cost"])
                rem_v.append(m["remote_deadline_violations"])
                suav_e.append(m["suav_mean_energy_j"])
                off_r.append(m["offload_fraction_mean"] / c["users"])
        return {
            "val_mean_cost": float(np.mean(costs)),
            "val_default_upper_cost": float(np.mean(costs[:3])),
            "val_default_fixed_cost": float(np.mean(costs[3:6])),
            "val_m100_upper_cost": float(np.mean(costs[6:9])),
            "val_rem_viol_total": int(np.sum(rem_v)),
            "val_suav_e": float(np.mean(suav_e)),
            "val_offload_frac": float(np.mean(off_r)),
        }

    init_val = quick_val()
    print(f"[PPO-JO] Init params={n_params} | {json.dumps(init_val)}", flush=True)
    best_score = init_val["val_mean_cost"] + 0.02 * init_val["val_rem_viol_total"]
    best_state = {k: v.clone() for k, v in model.state_dict().items()}

    for upd in range(1, total_updates + 1):
        frac = (upd - 1) / max(total_updates - 1, 1)
        lr = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = lr

        batch = []
        ep_rewards, ep_costs, ep_viols, ep_suav = [], [], [], []
        model.eval()

        for _ in range(episodes_per_update):
            seed = int(train_seeds[int(rng.integers(len(train_seeds)))])
            C.check_train_seed(seed)
            cond = train_conds[int(rng.integers(len(train_conds)))]
            trace, user_cpu = W.make_trace(seed, cond["users"], cond["data_min_mbit"], cond["data_max_mbit"], horizon_slots)
            server_xy = SERVER0.copy()
            running_e = np.full(4, 170.0)
            traj_buf = []
            for t_i, tr in enumerate(trace):
                rates = engine.channel_rates(tr["user_xy"], server_xy, HEIGHTS, BANDWIDTH, 2e9)
                ud_f, uav_f, aux = build_features(
                    tr["user_xy"], tr["velocity"], server_xy,
                    tr["data_bits"], tr["cycles_per_bit"], user_cpu, rates,
                    cond["suav_cpu_ghz"], running_e, t_i / float(horizon_slots), 1.0,
                )
                ud_t = torch.from_numpy(ud_f)
                uav_t = torch.from_numpy(uav_f)
                off_t, res_t, traj_t, lp_off, lp_res, lp_traj, v_ud, v_glob = model.act(ud_t, uav_t, deterministic=False)
                out = apply_ppo_action(engine, server_xy, aux, off_t.numpy(), res_t.numpy(), traj_t.numpy(), deadline_s=1.0)
                running_e = 0.9 * running_e + 0.1 * out["suav_energy_each"]
                traj_buf.append(
                    dict(
                        ud_t=ud_t, uav_t=uav_t, off_t=off_t, res_t=res_t, traj_t=traj_t,
                        lp_off=lp_off, lp_res=lp_res, lp_traj=lp_traj,
                        v_ud=v_ud.numpy(), v_glob=float(v_glob.item()),
                        rew=out["reward"], ud_rew=out["ud_reward"],
                    )
                )
                ep_rewards.append(out["reward"])
                ep_costs.append(out["cost"])
                ep_viols.append(out["remote_deadline_violations"])
                ep_suav.append(out["suav_energy"])
                server_xy = out["next_xy"]
                total_transitions += 1

            # Team GAE + immediate-horizon per-UD advantage (tasks are IID per slot; trajectory is multi-slot)
            gae = 0.0
            next_v = 0.0
            for step in reversed(traj_buf):
                delta = step["rew"] + gamma * next_v - step["v_glob"]
                gae = delta + gamma * gae_lambda * gae
                step["team_adv"] = gae
                step["team_ret"] = gae + step["v_glob"]
                step["ud_adv"] = step["ud_rew"] - step["v_ud"]
                step["ud_ret"] = step["ud_rew"]
                next_v = step["v_glob"]
            batch.extend(traj_buf)

        t_advs = np.array([b["team_adv"] for b in batch], dtype=np.float32)
        t_mean, t_std = float(t_advs.mean()), float(t_advs.std() + 1e-8)
        u_all = np.concatenate([b["ud_adv"] for b in batch])
        u_mean, u_std = float(u_all.mean()), float(u_all.std() + 1e-8)
        for b in batch:
            b["team_adv_n"] = float((b["team_adv"] - t_mean) / t_std)
            b["ud_adv_n"] = torch.from_numpy(((b["ud_adv"] - u_mean) / u_std).astype(np.float32))
            b["ud_ret_t"] = torch.from_numpy(b["ud_ret"].astype(np.float32))

        model.train()
        idxs = np.arange(len(batch))
        mb_size = 25
        for _ in range(ppo_epochs):
            rng.shuffle(idxs)
            kl_sum, kl_n = 0.0, 0
            for start in range(0, len(idxs), mb_size):
                mb = idxs[start:start + mb_size]
                pi_loss_acc = 0.0
                v_loss_acc = 0.0
                ent_acc = 0.0
                for bi in mb:
                    b = batch[bi]
                    lp_off, lp_res, lp_traj, ent, v_ud, v_glob = model.evaluate_actions(
                        b["ud_t"], b["uav_t"], b["off_t"], b["res_t"], b["traj_t"]
                    )
                    # Combined per-UD + team advantage for offloading/resources; team advantage for SUAV trajectory
                    adv_ud = 0.65 * b["ud_adv_n"] + 0.35 * b["team_adv_n"]
                    adv_tm = b["team_adv_n"]

                    log_r_off = torch.clamp(lp_off - b["lp_off"], -3.0, 3.0)
                    log_r_res = torch.clamp(lp_res - b["lp_res"], -3.0, 3.0)
                    log_r_trj = torch.clamp(lp_traj - b["lp_traj"], -3.0, 3.0)

                    r_off = torch.exp(log_r_off)
                    r_res = torch.exp(log_r_res)
                    r_trj = torch.exp(log_r_trj)

                    l_off = -torch.min(r_off * adv_ud, torch.clamp(r_off, 1 - clip_eps, 1 + clip_eps) * adv_ud).mean()
                    l_res = -torch.min(r_res * adv_ud, torch.clamp(r_res, 1 - clip_eps, 1 + clip_eps) * adv_ud).mean()
                    l_trj = -torch.min(r_trj * adv_tm, torch.clamp(r_trj, 1 - clip_eps, 1 + clip_eps) * adv_tm).mean()

                    pi_loss_acc = pi_loss_acc + (l_off + 0.35 * l_res + 0.35 * l_trj)
                    v_loss_acc = v_loss_acc + (
                        0.5 * F.mse_loss(v_glob, torch.tensor(b["team_ret"], dtype=torch.float32))
                        + 0.5 * F.mse_loss(v_ud, b["ud_ret_t"])
                    )
                    ent_acc = ent_acc + ent
                    kl_sum += float(((r_off - 1.0) - log_r_off).mean().item())
                    kl_n += 1
                inv = 1.0 / len(mb)
                loss = (pi_loss_acc + val_coef * v_loss_acc - ent_coef * ent_acc) * inv
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
            if kl_n > 0 and (kl_sum / kl_n) > target_kl:
                break

        if upd % 10 == 0 or upd == 1 or upd == total_updates:
            elapsed = time.perf_counter() - t_start
            val_info = quick_val() if (upd % 20 == 0 or upd == 1 or upd == total_updates) else {}
            row = {
                "update": upd,
                "transitions": total_transitions,
                "wall_s": round(elapsed, 2),
                "lr": round(lr, 6),
                "train_mean_reward": float(np.mean(ep_rewards)),
                "train_mean_cost": float(np.mean(ep_costs)),
                "train_mean_rem_viol": float(np.mean(ep_viols)),
                "train_mean_suav_e": float(np.mean(ep_suav)),
                **val_info,
            }
            curve_rows.append(row)
            if val_info:
                v_score = val_info["val_mean_cost"] + 0.02 * val_info["val_rem_viol_total"]
                if v_score < best_score:
                    best_score = v_score
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                print(
                    f"[PPO-JO] upd {upd:3d}/{total_updates} ({elapsed:5.1f}s) "
                    f"rew={row['train_mean_reward']:+.4f} val_cost={val_info['val_mean_cost']:.3f} "
                    f"(def_up={val_info['val_default_upper_cost']:.2f}, def_fx={val_info['val_default_fixed_cost']:.2f}, m100={val_info['val_m100_upper_cost']:.2f}) "
                    f"val_viol={val_info['val_rem_viol_total']} suavE={val_info['val_suav_e']:.1f} off={val_info['val_offload_frac']:.2f}",
                    flush=True,
                )

    model.load_state_dict(best_state)
    final_val = quick_val()
    total_wall = time.perf_counter() - t_start
    ckpt_path = out_dir / "ppo_jo_checkpoint.pt"
    torch.save(
        {
            "state_dict": best_state,
            "ud_dim": UD_FEAT_DIM,
            "uav_dim": UAV_FEAT_DIM,
            "hidden": model.hidden,
            "n_params": n_params,
            "train_seed": train_seed,
            "train_seed_range": [int(C.TRAIN_SEEDS.start), int(C.TRAIN_SEEDS.stop - 1)],
            "val_seeds": val_seeds,
            "total_updates": total_updates,
            "total_transitions": total_transitions,
            "train_wall_s": total_wall,
            "init_val": init_val,
            "final_val": final_val,
        },
        ckpt_path,
    )
    keys = [
        "update", "transitions", "wall_s", "lr", "train_mean_reward", "train_mean_cost",
        "train_mean_rem_viol", "train_mean_suav_e", "val_mean_cost", "val_default_upper_cost",
        "val_default_fixed_cost", "val_m100_upper_cost", "val_rem_viol_total", "val_suav_e", "val_offload_frac",
    ]
    with open(out_dir / "training_curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in curve_rows:
            w.writerow({k: r.get(k, "") for k in keys})
    meta = {
        "n_params": n_params,
        "total_updates": total_updates,
        "total_transitions": total_transitions,
        "train_wall_s": total_wall,
        "init_val": init_val,
        "final_val": final_val,
        "checkpoint": str(ckpt_path),
    }
    (out_dir / "training_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[PPO-JO] Training complete in {total_wall:.1f}s | final_val={json.dumps(final_val)}", flush=True)
    return model, meta
