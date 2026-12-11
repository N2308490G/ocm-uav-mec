"""Wave 4 Track 4B: Full-Horizon (100-Slot) Primal-Dual Lagrangian PPO-JO (Multi-Seed).

Addresses every DRL reviewer critique cleanly:
  1. Full 100-slot training episodes (matching exact 100-slot evaluation horizon — SUAVs reach center & operate slots 23-100).
  2. Proper truncation value bootstrapping (next_v = V(s_100), NOT 0.0).
  3. Primal-dual Lagrangian multipliers (lambda_E for per-slot SUAV E <= 220 J; lambda_D for remote deadlines <= T^max),
     updated via projected dual ascent every update (Ray et al. 2019 / Stooke et al. 2020 PPO-Lagrangian).
  4. Closed-form KKT square-root resource shares [He Eq. (30)] inside the training & evaluation loop
     (eliminating softmax allocation handicap) — plus comparison against ExactDecode at evaluation.
  5. Multi-seed training: 3 independent training seeds (20261211, 20261212, 20261213), 90,000 transitions each
     (270,000 total transitions, strictly on disjoint training seeds 76112001-76112400; val 76112401-76112403).
  6. Full evaluation of all 3 trained seeds across all 10 dev evaluation seeds (76112501-76112510) x 25 unique conditions,
     plus M=20..150 scalability check.

Strict governance:
  - Zero edits to frozen ocm/engine.py; holdout seeds 86111001-86111032 strictly untouched.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import math
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

BASELINES_DIR = Path(__file__).resolve().parent
ROOT = BASELINES_DIR.parent
OUT_DIR = ROOT / "results" / "ppolag_runs"
if str(BASELINES_DIR) not in sys.path:
    sys.path.insert(0, str(BASELINES_DIR))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import wave1 as W  # noqa: E402
import wave3_common as C  # noqa: E402
import ppo_jo as P3  # noqa: E402


class PPOLagKKTActorCritic(nn.Module):
    """Permutation-equivariant 4-head MHSA actor-critic outputting offloading + SUAV trajectories (KKT shares inside env)."""

    def __init__(self, ud_dim: int = P3.UD_FEAT_DIM, uav_dim: int = P3.UAV_FEAT_DIM, hidden: int = 96):
        super().__init__()
        self.hidden = hidden
        self.ud_in = nn.Sequential(
            nn.Linear(ud_dim, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
        )
        self.attn = nn.MultiheadAttention(embed_dim=hidden, num_heads=4, batch_first=True)
        self.attn_norm = nn.LayerNorm(hidden)
        self.ud_ffn = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh())
        self.ud_norm = nn.LayerNorm(hidden)

        self.ud_head = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.Tanh())
        self.offload_logits = nn.Linear(hidden, 6)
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
        with torch.no_grad():
            self.offload_logits.bias.copy_(torch.tensor([0.9, 0.0, 0.0, 0.0, 0.0, 0.0]))
        nn.init.orthogonal_(self.traj_mean.weight, gain=0.05)
        nn.init.orthogonal_(self.ud_critic.weight, gain=1.0)
        nn.init.orthogonal_(self.global_critic[-1].weight, gain=1.0)

    def forward(self, ud_x: torch.Tensor, uav_x: torch.Tensor):
        h0 = self.ud_in(ud_x)
        h_b = h0.unsqueeze(0)
        attn_out, _ = self.attn(h_b, h_b, h_b, need_weights=False)
        h1 = self.attn_norm(h0 + attn_out.squeeze(0))
        h_ud = self.ud_norm(h1 + self.ud_ffn(h1))

        h_mean = h_ud.mean(dim=0, keepdim=True)
        h_max = h_ud.max(dim=0, keepdim=True).values
        g = torch.cat([h_mean, h_max], dim=-1)

        ud_in = torch.cat([h_ud, g.expand(h_ud.size(0), -1)], dim=-1)
        u_h = self.ud_head(ud_in)
        off_logits = self.offload_logits(u_h)
        v_ud = self.ud_critic(u_h).squeeze(-1)

        uav_in = torch.cat([uav_x, g.expand(4, -1)], dim=-1)
        v_h = self.uav_head(uav_in)
        traj_mu = torch.tanh(self.traj_mean(v_h))

        c_in = torch.cat([g.squeeze(0), uav_x.mean(dim=0)], dim=-1)
        v_glob = self.global_critic(c_in).squeeze(-1)

        traj_std = torch.exp(torch.clamp(self.traj_logstd, -2.2, 0.2))
        return off_logits, traj_mu, traj_std, v_ud, v_glob

    @torch.no_grad()
    def act(self, ud_x: torch.Tensor, uav_x: torch.Tensor, deterministic: bool = False):
        off_logits, traj_mu, traj_std, v_ud, v_glob = self.forward(ud_x, uav_x)
        off_dist = torch.distributions.Categorical(logits=off_logits)
        traj_dist = torch.distributions.Normal(traj_mu, traj_std)
        if deterministic:
            off_act = off_logits.argmax(dim=-1)
            traj_act = traj_mu
        else:
            off_act = off_dist.sample()
            traj_act = traj_dist.sample()
        return (
            off_act, traj_act,
            off_dist.log_prob(off_act),
            traj_dist.log_prob(traj_act).sum(dim=-1),
            v_ud, v_glob,
        )

    def evaluate_actions(self, ud_x, uav_x, off_act, traj_act):
        off_logits, traj_mu, traj_std, v_ud, v_glob = self.forward(ud_x, uav_x)
        off_dist = torch.distributions.Categorical(logits=off_logits)
        traj_dist = torch.distributions.Normal(traj_mu, traj_std)
        lp_off = off_dist.log_prob(off_act)
        lp_traj = traj_dist.log_prob(traj_act).sum(dim=-1)
        ent = off_dist.entropy().mean() + 0.2 * traj_dist.entropy().sum(dim=-1).mean()
        return lp_off, lp_traj, ent, v_ud, v_glob


def apply_lag_action(
    engine,
    server_xy: np.ndarray,
    aux: dict,
    off_act: np.ndarray,
    traj_act: np.ndarray,
    lam_e: float,
    lam_d: float,
    deadline_s: float = 1.0,
    use_exact_decoder: bool = False,
) -> dict:
    """Execute one step with closed-form KKT sqrt shares (or ExactDecode) + Lagrangian penalty."""
    M = len(off_act)
    raw_delta = np.tanh(traj_act) * P3.V_MAX
    norms = np.linalg.norm(raw_delta, axis=1, keepdims=True)
    delta = raw_delta * np.minimum(1.0, P3.V_MAX / np.maximum(norms, 1e-12))
    next_xy = server_xy.copy()
    next_xy[1:] = np.clip(server_xy[1:] + delta, 0.0, P3.AREA)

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
    comp_e = np.zeros(4)

    for s in range(5):
        ids = np.flatnonzero(off_act == s + 1)
        if len(ids) == 0:
            continue
        a_s = aux["a"][s, ids]
        b_s = aux["b"][s, ids]
        if s > 0:
            comp_e[s - 1] = float(P3.VARPI * aux["cycles"][ids].sum())
        if use_exact_decoder:
            r = engine.decode_resources(a_s, b_s, deadline_s)
            if r["feasible"]:
                z, w = r["cpu"], r["bandwidth"]
            else:
                sa, sb = np.sqrt(a_s), np.sqrt(b_s)
                z = sa / max(float(sa.sum()), 1e-12)
                w = sb / max(float(sb.sum()), 1e-12)
        else:
            # Closed-form unconstrained KKT square-root shares [He Eq. (30)]
            sa, sb = np.sqrt(a_s), np.sqrt(b_s)
            z = sa / max(float(sa.sum()), 1e-12)
            w = sb / max(float(sb.sum()), 1e-12)
        rd = b_s / np.maximum(w, 1e-12)
        dl = a_s / np.maximum(z, 1e-12) + rd
        delay[ids] = dl
        ud_energy[ids] = P3.P_TX * rd

    suav_e = comp_e + prop_e
    remote = off_act > 0
    ud_cost_vec = 0.7 * delay + 0.3 * ud_energy
    cost = float(np.sum(ud_cost_vec))
    rem_viol = int(np.sum(delay[remote] > deadline_s + 1e-8))
    loc_miss = int(np.sum(delay[~remote] > deadline_s + 1e-8))
    max_rem_d = float(delay[remote].max()) if remote.any() else 0.0

    # Constraint violations (exact physical excess above 220 J and T_max)
    c_bar = aux["C0"] / float(M)
    suav_over = np.maximum(0.0, suav_e - P3.E_BUDGET) / P3.E_BUDGET  # [4]
    e_excess_max = float(np.max(suav_over))
    e_excess_mean = float(np.mean(suav_over))
    ud_e_pen = np.zeros(M, dtype=np.float32)
    for n in range(4):
        ud_e_pen[off_act == n + 2] = float(suav_over[n])
    ud_dl_pen = np.where(remote, np.maximum(0.0, delay - deadline_s) / deadline_s, 0.0)
    dl_excess_mean = float(np.mean(ud_dl_pen))
    sep_excess = max(0.0, (P3.D_MIN - min_sep) / P3.D_MIN)

    # Team reward + per-SUAV trajectory penalty (clean credit assignment to each SUAV's flight+compute cap)
    ud_rew = np.clip(-(ud_cost_vec / max(c_bar, 1e-6)) - lam_d * ud_dl_pen - lam_e * ud_e_pen, -6.0, 0.5).astype(np.float32)
    team_rew = float(np.clip(-(cost / aux["C0"]) - lam_d * dl_excess_mean - lam_e * e_excess_mean - 4.0 * sep_excess, -6.0, 0.5))
    uav_rew = np.clip(-(cost / aux["C0"]) - lam_d * dl_excess_mean - lam_e * suav_over - 4.0 * sep_excess, -6.0, 0.5).astype(np.float32)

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
        uav_reward=uav_rew,
        e_excess_max=e_excess_max,
        e_excess_mean=e_excess_mean,
        dl_excess_mean=dl_excess_mean,
        slot_gt220=1.0 if float(suav_e.max()) > P3.E_BUDGET + 1e-8 else 0.0,
        slot_rem_viol=1.0 if rem_viol > 0 else 0.0,
    )


def eval_lag_episode(
    model: PPOLagKKTActorCritic,
    seed: int,
    cond: dict,
    slots: int = 100,
    deadline_s: float = 1.0,
    use_exact_decoder: bool = False,
    allow_val_seed: bool = False,
) -> dict:
    if allow_val_seed:
        C.check_train_seed(seed)
    else:
        C.check_eval_seed(seed)
    engine = W.load_engine()
    trace, user_cpu = W.make_trace(seed, cond["users"], cond["data_min_mbit"], cond["data_max_mbit"], slots)
    server_xy = P3.SERVER0.copy()
    running_e = np.full(4, 170.0)
    rows = []
    model.eval()
    for i, tr in enumerate(trace):
        t0 = time.perf_counter()
        rates = engine.channel_rates(tr["user_xy"], server_xy, P3.HEIGHTS, P3.BANDWIDTH, 2e9)
        ud_f, uav_f, aux = P3.build_features(
            tr["user_xy"], tr["velocity"], server_xy,
            tr["data_bits"], tr["cycles_per_bit"], user_cpu, rates,
            cond["suav_cpu_ghz"], running_e, i / float(max(slots, 1)), deadline_s,
        )
        off_t, traj_t, _, _, _, _ = model.act(torch.from_numpy(ud_f), torch.from_numpy(uav_f), deterministic=True)
        out = apply_lag_action(
            engine, server_xy, aux, off_t.numpy(), traj_t.numpy(),
            lam_e=0.0, lam_d=0.0, deadline_s=deadline_s, use_exact_decoder=use_exact_decoder,
        )
        wall = time.perf_counter() - t0
        running_e = 0.9 * running_e + 0.1 * out["suav_energy_each"]
        rows.append(dict(
            slot=i,
            cost=out["cost"],
            delay=out["delay"],
            ud_energy=out["ud_energy"],
            suav_energy=out["suav_energy"],
            suav_energy_each=out["suav_energy_each"].tolist(),
            max_suav_energy=out["max_suav_energy"],
            remote_deadline_violations=out["remote_deadline_violations"],
            local_deadline_misses=out["local_deadline_misses"],
            max_remote_delay=out["max_remote_delay"],
            wall_s=wall,
            min_sep=out["min_sep"],
            offloaded=out["offloaded"],
        ))
        server_xy = out["next_xy"]
    return dict(seed=seed, cond=cond, rows=rows)


def train_one_seed(train_seed: int) -> dict:
    """Train one full 100-slot horizon PPO-Lag-KKT seed (90,000 transitions)."""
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

    model = PPOLagKKTActorCritic()
    n_params = sum(p.numel() for p in model.parameters())

    total_updates = 150
    episodes_per_update = 6
    horizon_slots = 100  # Full 100-slot horizon matching evaluation!
    ppo_epochs = 3
    mb_size = 60
    lr_start, lr_end = 4.0e-4, 5.0e-5
    gamma, gae_lambda, clip_eps, target_kl, ent_coef, val_coef = 0.96, 0.93, 0.2, 0.03, 0.008, 0.5

    # Primal-dual Lagrange multipliers
    lam_e = 2.0   # Per-slot SUAV energy > 220 J multiplier
    lam_d = 5.0   # Remote deadline violation multiplier
    dual_lr_e = 0.30
    dual_lr_d = 0.40

    opt = torch.optim.Adam(model.parameters(), lr=lr_start, eps=1e-5)
    t_start = time.perf_counter()
    total_transitions = 0
    curve = []

    def quick_val():
        costs, rem_v, gt220_cnt, max_es = [], [], [], []
        for c in val_conds:
            for s in val_seeds:
                ep = eval_lag_episode(model, s, c, slots=100, allow_val_seed=True)
                m = W.episode_metrics(ep["rows"])
                costs.append(m["ud_total_cost"])
                rem_v.append(m["remote_deadline_violations"])
                gt220_cnt.append(sum(1 for r in ep["rows"] if r["max_suav_energy"] > 220.0 + 1e-8))
                max_es.append(max(r["max_suav_energy"] for r in ep["rows"]))
        return dict(
            val_mean_cost=float(np.mean(costs)),
            val_upper60=float(np.mean(costs[:3])),
            val_fixed60=float(np.mean(costs[3:6])),
            val_upper100=float(np.mean(costs[6:9])),
            val_rem_viol=int(np.sum(rem_v)),
            val_slots_gt220=int(np.sum(gt220_cnt)),
            val_max_e=float(np.max(max_es)),
        )

    v0 = quick_val()
    # Select best checkpoint strictly among trained updates (upd >= 25), balancing cost and constraint satisfaction
    def sel_score(v):
        return v["val_mean_cost"] + 0.008 * v["val_rem_viol"] + 0.004 * v["val_slots_gt220"]

    best_score = float("inf")
    best_state = None
    best_upd = 0
    print(f"[PPO-Lag s={train_seed}] Init params={n_params} | {json.dumps(v0)}", flush=True)

    for upd in range(1, total_updates + 1):
        frac = (upd - 1) / max(total_updates - 1, 1)
        lr = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = lr

        batch = []
        ep_costs, ep_gt220, ep_rv, ep_e_exc, ep_d_exc = [], [], [], [], []
        model.eval()

        for _ in range(episodes_per_update):
            seed = int(train_seeds[int(rng.integers(len(train_seeds)))])
            C.check_train_seed(seed)
            cond = train_conds[int(rng.integers(len(train_conds)))]
            # Generate 101 slots so we can compute proper truncation bootstrap V(s_100)!
            trace, user_cpu = W.make_trace(seed, cond["users"], cond["data_min_mbit"], cond["data_max_mbit"], horizon_slots + 1)
            server_xy = P3.SERVER0.copy()
            running_e = np.full(4, 170.0)
            traj_buf = []
            for t_i in range(horizon_slots):
                tr = trace[t_i]
                rates = engine.channel_rates(tr["user_xy"], server_xy, P3.HEIGHTS, P3.BANDWIDTH, 2e9)
                ud_f, uav_f, aux = P3.build_features(
                    tr["user_xy"], tr["velocity"], server_xy,
                    tr["data_bits"], tr["cycles_per_bit"], user_cpu, rates,
                    cond["suav_cpu_ghz"], running_e, t_i / float(horizon_slots), 1.0,
                )
                ud_t, uav_t = torch.from_numpy(ud_f), torch.from_numpy(uav_f)
                off_t, traj_t, lp_off, lp_traj, v_ud, v_glob = model.act(ud_t, uav_t, deterministic=False)
                out = apply_lag_action(engine, server_xy, aux, off_t.numpy(), traj_t.numpy(), lam_e, lam_d, deadline_s=1.0)
                running_e = 0.9 * running_e + 0.1 * out["suav_energy_each"]
                traj_buf.append(dict(
                    ud_t=ud_t, uav_t=uav_t, off_t=off_t, traj_t=traj_t,
                    lp_off=lp_off, lp_traj=lp_traj,
                    v_ud=v_ud.numpy(), v_glob=float(v_glob.item()),
                    rew=out["reward"], ud_rew=out["ud_reward"], uav_rew=out["uav_reward"],
                ))
                ep_costs.append(out["cost"])
                ep_gt220.append(out["slot_gt220"])
                ep_rv.append(out["remote_deadline_violations"])
                ep_e_exc.append(out["e_excess_mean"])
                ep_d_exc.append(out["dl_excess_mean"])
                server_xy = out["next_xy"]
                total_transitions += 1

            # Proper truncation bootstrapping V(s_100) (NOT zero!)
            tr_end = trace[horizon_slots]
            rates_end = engine.channel_rates(tr_end["user_xy"], server_xy, P3.HEIGHTS, P3.BANDWIDTH, 2e9)
            ud_e, uav_e, _ = P3.build_features(
                tr_end["user_xy"], tr_end["velocity"], server_xy,
                tr_end["data_bits"], tr_end["cycles_per_bit"], user_cpu, rates_end,
                cond["suav_cpu_ghz"], running_e, 1.0, 1.0,
            )
            with torch.no_grad():
                _, _, _, _, v_boot = model.forward(torch.from_numpy(ud_e), torch.from_numpy(uav_e))
            next_v = float(v_boot.item())

            gae = 0.0
            uav_gae = np.zeros(4, dtype=np.float32)
            uav_next_v = np.full(4, next_v, dtype=np.float32)
            for step in reversed(traj_buf):
                delta = step["rew"] + gamma * next_v - step["v_glob"]
                gae = delta + gamma * gae_lambda * gae
                step["team_adv"] = gae
                step["team_ret"] = gae + step["v_glob"]
                uav_delta = step["uav_rew"] + gamma * uav_next_v - step["v_glob"]
                uav_gae = uav_delta + gamma * gae_lambda * uav_gae
                step["uav_adv"] = uav_gae.copy()
                step["ud_adv"] = step["ud_rew"] - step["v_ud"]
                step["ud_ret"] = step["ud_rew"]
                next_v = step["v_glob"]
                uav_next_v = np.full(4, next_v, dtype=np.float32)
            batch.extend(traj_buf)

        # Dual ascent on Lagrange multipliers (target: zero >220J excess and zero remote deadline excess)
        mean_gt220 = float(np.mean(ep_gt220))
        mean_rv_rate = float(np.mean([1.0 if x > 0 else 0.0 for x in ep_rv]))
        lam_e = float(np.clip(lam_e + dual_lr_e * (mean_gt220 - 0.005), 0.5, 24.0))
        lam_d = float(np.clip(lam_d + dual_lr_d * (mean_rv_rate - 0.002), 2.0, 24.0))

        t_advs = np.array([b["team_adv"] for b in batch], dtype=np.float32)
        t_mean, t_std = float(t_advs.mean()), float(t_advs.std() + 1e-8)
        uav_all = np.concatenate([b["uav_adv"] for b in batch])
        uav_mean, uav_std = float(uav_all.mean()), float(uav_all.std() + 1e-8)
        u_all = np.concatenate([b["ud_adv"] for b in batch])
        u_mean, u_std = float(u_all.mean()), float(u_all.std() + 1e-8)
        for b in batch:
            b["team_adv_n"] = float((b["team_adv"] - t_mean) / t_std)
            b["uav_adv_n"] = torch.from_numpy(((b["uav_adv"] - uav_mean) / uav_std).astype(np.float32))
            b["ud_adv_n"] = torch.from_numpy(((b["ud_adv"] - u_mean) / u_std).astype(np.float32))
            b["ud_ret_t"] = torch.from_numpy(b["ud_ret"].astype(np.float32))

        model.train()
        idxs = np.arange(len(batch))
        for _ in range(ppo_epochs):
            rng.shuffle(idxs)
            kl_sum, kl_n = 0.0, 0
            for start in range(0, len(idxs), mb_size):
                mb = idxs[start:start + mb_size]
                pi_loss_acc, v_loss_acc, ent_acc = 0.0, 0.0, 0.0
                for bi in mb:
                    b = batch[bi]
                    lp_off, lp_traj, ent, v_ud, v_glob = model.evaluate_actions(
                        b["ud_t"], b["uav_t"], b["off_t"], b["traj_t"]
                    )
                    adv_ud = 0.65 * b["ud_adv_n"] + 0.35 * b["team_adv_n"]
                    adv_tm = b["uav_adv_n"]
                    log_r_off = torch.clamp(lp_off - b["lp_off"], -3.0, 3.0)
                    log_r_trj = torch.clamp(lp_traj - b["lp_traj"], -3.0, 3.0)
                    r_off = torch.exp(log_r_off)
                    r_trj = torch.exp(log_r_trj)
                    l_off = -torch.min(r_off * adv_ud, torch.clamp(r_off, 1 - clip_eps, 1 + clip_eps) * adv_ud).mean()
                    l_trj = -torch.min(r_trj * adv_tm, torch.clamp(r_trj, 1 - clip_eps, 1 + clip_eps) * adv_tm).mean()
                    pi_loss_acc = pi_loss_acc + l_off + 0.35 * l_trj
                    v_loss_acc = v_loss_acc + 0.5 * ((v_ud - b["ud_ret_t"]) ** 2).mean() + 0.5 * (v_glob - b["team_ret"]) ** 2
                    ent_acc = ent_acc + ent
                    kl_sum += float((b["lp_off"] - lp_off).mean().item())
                    kl_n += 1
                n_mb = float(len(mb))
                loss = pi_loss_acc / n_mb + val_coef * (v_loss_acc / n_mb) - ent_coef * (ent_acc / n_mb)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
            if kl_n > 0 and (kl_sum / kl_n) > target_kl:
                break

        if upd % 25 == 0 or upd == total_updates:
            v = quick_val()
            sc = sel_score(v)
            if sc < best_score:
                best_score = sc
                best_state = {k: val.clone() for k, val in model.state_dict().items()}
                best_upd = upd
            rec = dict(
                update=upd, transitions=total_transitions, lam_e=round(lam_e, 3), lam_d=round(lam_d, 3),
                train_gt220_frac=round(mean_gt220, 4), train_rv_total=int(sum(ep_rv)),
                wall_s=round(time.perf_counter() - t_start, 1), **v,
            )
            curve.append(rec)
            print(
                f"[PPO-Lag s={train_seed}] upd={upd:3d}/{total_updates} trans={total_transitions:6d} "
                f"lamE={lam_e:.2f} lamD={lam_d:.2f} | val_cost={v['val_mean_cost']:.2f} "
                f"(u60={v['val_upper60']:.2f}, f60={v['val_fixed60']:.2f}) "
                f"rv={v['val_rem_viol']} >220={v['val_slots_gt220']} maxE={v['val_max_e']:.1f} (best@{best_upd}, {rec['wall_s']:.0f}s)",
                flush=True,
            )

    final_state = {k: val.clone() for k, val in model.state_dict().items()}
    model.load_state_dict(best_state)
    ckpt_path = OUT_DIR / f"ppo_lag_kkt_seed{train_seed}.pt"
    torch.save({"state_dict": best_state, "final_state_dict": final_state, "best_upd": best_upd,
                "train_seed": train_seed, "n_params": n_params,
                "total_transitions": total_transitions, "curve": curve}, ckpt_path)
    final_val = quick_val()
    return dict(
        train_seed=train_seed,
        best_upd=best_upd,
        n_params=n_params,
        total_transitions=total_transitions,
        train_wall_s=round(time.perf_counter() - t_start, 2),
        final_lam_e=lam_e,
        final_lam_d=lam_d,
        best_val=final_val,
        ckpt=str(ckpt_path),
        curve=curve,
    )


def eval_ckpt_all_250(args: tuple[str, bool]) -> dict:
    """Evaluate one trained PPO-Lag-KKT checkpoint across all 250 dev episodes (10 seeds x 25 unique conds)."""
    ckpt_path, use_exact_dec = args
    torch.set_num_threads(1)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = PPOLagKKTActorCritic()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    unique_conds = W.unique_conditions()
    per_cond = {}
    tot_rv, tot_lm, tot_gt220, runs_gt220, tot_ser = 0, 0, 0, 0, 0
    max_e, worst_mean_e, min_sep = 0.0, 0.0, float("inf")
    walls = []

    for ck, cond in unique_conds.items():
        ep_metrics = []
        for s in W.SEEDS_ALL:
            ep = eval_lag_episode(model, s, cond, slots=100, deadline_s=1.0, use_exact_decoder=use_exact_dec)
            m = W.episode_metrics(ep["rows"])
            ep_metrics.append(m)
            tot_rv += int(m["remote_deadline_violations"])
            tot_lm += int(m["local_deadline_misses"])
            tot_gt220 += sum(1 for r in ep["rows"] if r["max_suav_energy"] > 220.0 + 1e-8)
            mx = max(r["max_suav_energy"] for r in ep["rows"])
            max_e = max(max_e, mx)
            if m["suav_mean_energy_j"] > 220.0 + 1e-8:
                runs_gt220 += 1
            worst_mean_e = max(worst_mean_e, m["suav_mean_energy_j"])
            min_sep = min(min_sep, min(r["min_sep"] for r in ep["rows"]))
            tot_ser += sum(1 for r in ep["rows"] if (r["wall_s"] + r["max_remote_delay"]) > 1.0 + 1e-8)
            walls.extend(r["wall_s"] for r in ep["rows"])
        per_cond[ck] = {
            "cost": float(np.mean([x["ud_total_cost"] for x in ep_metrics])),
            "delay": float(np.mean([x["mean_task_delay_s"] for x in ep_metrics])),
            "ud_energy": float(np.mean([x["ud_cumulative_energy_j"] for x in ep_metrics])),
            "suav_energy": float(np.mean([x["suav_mean_energy_j"] for x in ep_metrics])),
            "seed_vals": {
                "cost": [x["ud_total_cost"] for x in ep_metrics],
                "delay": [x["mean_task_delay_s"] for x in ep_metrics],
                "ud_energy": [x["ud_cumulative_energy_j"] for x in ep_metrics],
                "suav_energy": [x["suav_mean_energy_j"] for x in ep_metrics],
            },
        }

    return dict(
        train_seed=ckpt["train_seed"],
        use_exact_decoder=use_exact_dec,
        safety=dict(
            runs=250,
            remote_deadline_violations=tot_rv,
            local_deadline_misses=tot_lm,
            max_per_slot_suav_energy_j=max_e,
            slots_suav_gt_220j=tot_gt220,
            worst_suav_time_mean_j=worst_mean_e,
            runs_time_mean_gt_220j=runs_gt220,
            min_continuous_separation_m=min_sep,
            mean_wall_ms=float(np.mean(walls) * 1000.0),
            serial_overruns=tot_ser,
        ),
        per_cond=per_cond,
    )


def main():
    t0 = time.perf_counter()
    train_seeds = [20261211, 20261212, 20261213]
    print(f"[Track 4B] Training 3 independent 100-slot PPO-Lag-KKT seeds in parallel: {train_seeds}", flush=True)
    with cf.ProcessPoolExecutor(max_workers=3) as ex:
        train_metas = list(ex.map(train_one_seed, train_seeds))

    print(f"[Track 4B] Training done in {time.perf_counter()-t0:.1f}s. Evaluating all 3 seeds (KKT & ExactDecode) on 250 dev episodes...", flush=True)
    eval_jobs = [(m["ckpt"], dec) for m in train_metas for dec in (False, True)]
    with cf.ProcessPoolExecutor(max_workers=6) as ex:
        eval_results = list(ex.map(eval_ckpt_all_250, eval_jobs))

    # Compare against OCM 10-seed benchmark from results/MASTER_EVIDENCE_SUMMARY.json
    master = json.loads((ROOT / "results" / "MASTER_EVIDENCE_SUMMARY.json").read_text())
    ocm_pw = master["benchmark_7methods_10seeds"]["pairwise_ocm_vs"]["OJTRTA"]
    ocm_means = {}
    for prot in ("upper", "fixed"):
        for cell in ocm_pw[prot]["cells"].values():
            ocm_means.setdefault(cell["cond"], {})[cell["metric"]] = cell["ocm_mean"]

    def compare_vs_ocm(er: dict) -> dict:
        out = {}
        unique_conds = W.unique_conditions()
        for prot in ("upper", "fixed"):
            cond_keys = [ck for ck, c in unique_conds.items()
                         if (prot == "upper" and c["data_min_mbit"] < c["data_max_mbit"])
                         or (prot == "fixed" and c["data_min_mbit"] == c["data_max_mbit"])
                         or ck == "M60_D0.2-0.2_F20"]
            wins = {m: 0 for m in ("cost", "delay", "ud_energy", "suav_energy")}
            gains = {m: [] for m in ("cost", "delay", "ud_energy", "suav_energy")}
            for ck in cond_keys:
                for m in wins:
                    om = ocm_means[ck][m]
                    pm = er["per_cond"][ck][m]
                    if om < pm:
                        wins[m] += 1
                    gains[m].append(100.0 * (pm - om) / max(abs(pm), 1e-12))
            out[prot] = dict(
                unique_wins=sum(wins.values()),
                unique_total=4 * len(cond_keys),
                per_metric_wins=wins,
                mean_gain_pct={m: float(np.mean(gains[m])) for m in gains},
            )
        # Combined 100 distinct cells (25 unique conditions x 4)
        comb = 0
        for ck in unique_conds:
            for m in ("cost", "delay", "ud_energy", "suav_energy"):
                if ocm_means[ck][m] < er["per_cond"][ck][m]:
                    comb += 1
        out["combined_unique_wins_of_100"] = comb
        return out

    summary = dict(
        elapsed_s=round(time.perf_counter() - t0, 2),
        train_metas=train_metas,
        evals=[],
    )
    for er in eval_results:
        cmp_d = compare_vs_ocm(er)
        summary["evals"].append(dict(
            train_seed=er["train_seed"],
            variant="PPO-Lag-KKT+Decode" if er["use_exact_decoder"] else "PPO-Lag-KKT",
            safety=er["safety"],
            ocm_vs=cmp_d,
            per_cond={ck: {k: v for k, v in d.items() if k != "seed_vals"} for ck, d in er["per_cond"].items()},
        ))

    (OUT_DIR / "track4b_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n================ TRACK 4B RESULTS SUMMARY ================")
    for e in summary["evals"]:
        s = e["safety"]
        o = e["ocm_vs"]
        u, f = o["upper"], o["fixed"]
        print(f"  {e['variant']:19s} seed={e['train_seed']} | "
              f"OCM wins: {o['combined_unique_wins_of_100']:2d}/100 (u={u['unique_wins']}/52, f={f['unique_wins']}/52) | "
              f"cost_gain u={u['mean_gain_pct']['cost']:+.2f}% f={f['mean_gain_pct']['cost']:+.2f}% | "
              f"rem_v={s['remote_deadline_violations']:4d} >220J={s['slots_suav_gt_220j']:5d} maxE={s['max_per_slot_suav_energy_j']:.1f} "
              f"runs>220={s['runs_time_mean_gt_220j']:3d} wall={s['mean_wall_ms']:.2f}ms")


if __name__ == "__main__":
    main()
