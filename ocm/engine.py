"""CPU-only Occupancy Colonies with global Matching (OCM) development simulator.

This module implements an independently constructed candidate, not OJTRTA or a
third-party baseline.  The networking model follows He et al. (TON 2025,
10.1109/TON.2025.3581531); unpublished settings are explicitly development
assumptions.  Neither novelty nor literature superiority has been established.

Only completed slots are checkpointed.  A killed partial slot is replayed;
completed-work NFE excludes work lost before its checkpoint.
"""
from __future__ import annotations

import os
for _name, _value in {
    "CUDA_VISIBLE_DEVICES": "", "NVIDIA_VISIBLE_DEVICES": "void",
    "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": "",
    "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
}.items():
    os.environ[_name] = _value

import hashlib
import json
import math
import stat
import time
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ENGINE_VERSION = "ocm_v1.0_stream_checkpoint"
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
ASSUMPTIONS = [
    "Development simulator; not yet a verified identical-publication protocol.",
    "Carrier 2 GHz and mean LoS/NLoS gains, without small-scale fading, are development assumptions; the publication omits carrier/fading parameters.",
    "Task size and cycles/bit are independent uniform draws; the publication gives ranges but not distributions or random seeds.",
    "Initial users are uniform; mean velocity has random direction and speed 1 m/s; coordinate-wise Gaussian innovations and reflecting boundaries are development assumptions.",
    "Rotor defaults C1=80,C2=22,C3=263.4,C4=.0092,Utip=120 follow Yang/Bi/Zhang arXiv:2105.09042v1 https://arxiv.org/html/2105.09042v1 section V; they are not verified He et al. implementation constants.",
    "220 J per SUAV per slot is a figure-derived average energy reference; OCM imposes the stronger development policy of a per-slot computation-plus-flight cap. Separate publication budgets and V remain unresolved.",
    "Current tasks use slot-start UAV positions. Fixed causal motion uses observed velocity and current task-weighted geometric cells; no future physical samples are read. The publication's moving-service timing remains ambiguous.",
    "The manuscript says 100 slots whereas figure data indicate 80; each run records its own horizon.",
    "Only offloaded tasks have the modeled hard deadline. Local misses are separately reported.",
    "Hungarian matching is globally optimal only for a fixed-quota uniform-share additive surrogate (or the explicitly penalized inner surrogate). Uniform deadline masking is sufficient, not necessary, and can exclude spectrally feasible nonuniform groups.",
    "OCM fixes an internal normalized cost/energy score with energy weight .35 by default. Original .7 delay+.3 UD energy is independently reported; novelty, whole-problem optimality and SOTA are unproved.",
    "Controller latency excludes checkpoint I/O and is not included in modeled service delay; subsecond control and service separately do not prove a serial one-second end-to-end response.",
]


def canonical_spec(spec: dict) -> dict:
    out={"architecture":"ocm_v1","seed":8011001,"users":60,"slots":80,
         "population":8,"generations":6,"case_id":"development_default","split":"development",
         "suav_cpu_ghz":20.,"data_min_mbit":.2,"data_max_mbit":1.,"carrier_hz":2e9,
         "energy_price":0.,"energy_price_step":0.,"energy_budget_j":220.,"deadline_s":1.,
         "max_speed_mps":25.,"minimum_separation_m":10.,"area_m":1000.,
         "ocm_motion_speed_mps":10.,"ocm_energy_score_weight":.35,"ocm_energy_repair_rounds":3}
    out.update(spec)
    if out["architecture"]!="ocm_v1":raise ValueError("This engine implements only ocm_v1")
    for name in ("users","slots","population","ocm_energy_repair_rounds"):
        if type(out[name]) is not int or out[name]<1:raise ValueError(name+" must be a positive integer")
    if type(out["generations"]) is not int or out["generations"]<0:raise ValueError("Invalid generations")
    if out["users"]<2 or out["split"] not in {"development","validation","frozen_test"}:raise ValueError("Invalid users/split")
    if not 0<=out["ocm_energy_score_weight"]<=1:raise ValueError("Invalid fixed score weight")
    if out["ocm_motion_speed_mps"]<0 or out["max_speed_mps"]<0:raise ValueError("Invalid motion speed")
    if out["deadline_s"]<=0 or out["suav_cpu_ghz"]<=0:raise ValueError("Invalid deadline/CPU")
    if out["energy_budget_j"]<float(propulsion_j(0.))-1e-10:raise ValueError("Certified hover fallback needs sufficient energy")
    if out["data_min_mbit"]<=0 or out["data_max_mbit"]<out["data_min_mbit"]:raise ValueError("Invalid task interval")
    return out


def spectral_load(compute_time: np.ndarray, radio_time: np.ndarray,
                  deadline: np.ndarray | float = 1.0) -> float:
    """Exact minimum max(normalized user delay), for one server's group."""
    a = np.asarray(compute_time, dtype=np.float64) / deadline
    b = np.asarray(radio_time, dtype=np.float64) / deadline
    if np.any(a < 0) or np.any(b < 0):
        raise ValueError("Negative service requirements")
    aa, bb, cc = a.sum(), b.sum(), np.sqrt(a * b).sum()
    return float(.5 * (aa + bb + np.hypot(aa - bb, 2 * cc)))


def decode_resources(compute_time: np.ndarray, radio_time: np.ndarray,
                     deadline: np.ndarray | float = 1.0,
                     improve_cost: bool = True) -> dict:
    """Decode a feasible spectral group into normalized CPU/bandwidth shares.

    The Perron eigenvector gives a minimax allocation, including heterogeneous
    deadlines.  A convex interpolation toward the unconstrained cost minimizer
    improves the sum cost while retaining every hard deadline.
    """
    a = np.asarray(compute_time, dtype=np.float64)
    b = np.asarray(radio_time, dtype=np.float64)
    tmax = np.broadcast_to(np.asarray(deadline, dtype=np.float64), a.shape)
    if a.size == 0 and b.size == 0:
        return {"rho": 0., "cpu": a, "bandwidth": b, "delay": a,
                "radio_delay": b, "feasible": True}
    if a.shape != b.shape or np.any(a <= 0) or np.any(b <= 0) or np.any(tmax <= 0):
        raise ValueError("Positive matching task requirements/deadlines required")
    an, bn = a / tmax, b / tmax
    aa, bb, cc = an.sum(), bn.sum(), np.sqrt(an * bn).sum()
    rho = float(.5 * (aa + bb + np.hypot(aa - bb, 2 * cc)))
    ratio = cc / (rho - bb) if aa >= bb else (rho - aa) / cc
    cross = np.sqrt(a * b)
    z = (a + ratio * cross) / (tmax * rho)
    w = (b + cross / ratio) / (tmax * rho)
    # Remove accumulated rounding error, not constraint violations.
    z /= z.sum()
    w /= w.sum()
    feasible = rho <= 1.0 + 2e-12
    if feasible and improve_cost:
        zstar, wstar = np.sqrt(a), np.sqrt(b)
        zstar /= zstar.sum()
        wstar /= wstar.sum()
        if np.all(a / zstar + b / wstar <= tmax + 1e-12):
            z, w = zstar, wstar
        else:
            low, high = 0., 1.
            for _ in range(24):
                alpha = (low + high) / 2
                zz, ww = (1-alpha)*z + alpha*zstar, (1-alpha)*w + alpha*wstar
                if np.all(a / zz + b / ww <= tmax):
                    low = alpha
                else:
                    high = alpha
            alpha = low * (1-1e-10)
            z, w = (1-alpha)*z + alpha*zstar, (1-alpha)*w + alpha*wstar
    rd = b / w
    return {"rho": rho, "cpu": z, "bandwidth": w,
            "delay": a / z + rd, "radio_delay": rd, "feasible": feasible}


def channel_rates(user_xy: np.ndarray, server_xy: np.ndarray,
                  heights: np.ndarray, bandwidth_hz: np.ndarray,
                  carrier_hz: float) -> np.ndarray:
    d = np.sqrt(np.sum((server_xy[:, None, :] - user_xy[None, :, :])**2,
                       axis=2) + heights[:, None]**2)
    elevation = np.degrees(np.arcsin(heights[:, None] / d))
    los_prob = 1 / (1 + 10 * np.exp(-.6 * (elevation - 10)))
    free_space = (4 * np.pi * d * carrier_hz / 299792458.)**2
    gain = (los_prob / 10**(.1) + (1-los_prob) / 10**2) / free_space
    noise_w = 10**((-98.-30.) / 10.)
    return bandwidth_hz[:, None] * np.log2(1 + .1 * gain / noise_w)


def propulsion_j(speed: np.ndarray | float) -> np.ndarray:
    v = np.asarray(speed, dtype=np.float64)
    return (80.*(1+3*v*v/120.**2)
            + 22.*np.sqrt(np.sqrt(263.4+v**4/4)-v*v/2)
            + .0092*v**3)


def reflect_positions(xy: np.ndarray, velocity: np.ndarray,
                      area: float) -> tuple[np.ndarray, np.ndarray]:
    """Reflect a constant-velocity step at a square boundary."""
    raw = xy + velocity
    period = np.mod(raw, 2*area)
    reflected = np.where(period <= area, period, 2*area-period)
    sign = np.where(period <= area, 1., -1.)
    return reflected, velocity*sign


def path_distance(p: np.ndarray, q: np.ndarray,
                  pn: np.ndarray, qn: np.ndarray) -> np.ndarray:
    """Minimum separation along two synchronized linear one-slot paths."""
    r = p-q
    delta = (pn-p) - (qn-q)
    den = np.sum(delta*delta, axis=-1)
    frac = np.divide(-np.sum(r*delta, axis=-1), den,
                     out=np.zeros_like(den), where=den > 1e-15)
    return np.linalg.norm(r + np.clip(frac, 0, 1)[..., None]*delta, axis=-1)


def new_counters():
    return dict(quota_requests=0,quota_cache_hits=0,hungarian_calls=0,matching_infeasible=0,
       energy_repair_reassignments=0,energy_repair_failed=0,true_resource_decodes=0,
       uniform_decoder_fallbacks=0,feasible_quota_candidates=0,quota_migrations=0,
       leader_quota_combinations=0,joint_motion_certificate_attempts=0,
       joint_motion_fallbacks=0,uniform_deadline_edges_rejected=0)


def score(C,E,c):return (1-c['weight'])*C/c['C0']+c['weight']*E/c['E0']


def exact_plan(owner,c,count):
    delay=c['ld'].copy();energy=c['le'].copy();cpu=np.zeros(c['users']);band=np.zeros(c['users'])
    ec=np.zeros(5);spectral=np.zeros(5)
    for s in range(5):
        ids=np.flatnonzero(owner==s+1);k=len(ids)
        r=decode_resources(c['a'][s,ids],c['b'][s,ids],c['deadline']);count['true_resource_decodes']+=1
        if not r['feasible']:return None
        if k:
            ud=k*(c['a'][s,ids]+c['b'][s,ids]);ue=.1*k*c['b'][s,ids]
            decoded_E=.1*r['radio_delay'].sum();decoded_C=.7*r['delay'].sum()+.3*decoded_E
            uniform_score=score(float((.7*ud+.3*ue).sum()),float(ue.sum()),c)
            # The uniform allocation is already a known feasible witness.
            # Keep it if the common constrained decoder is worse on this
            # fixed mixed score; never claim the decoder is globally optimal.
            if np.max(ud)<=c['deadline']+1e-10 and score(decoded_C,decoded_E,c)>uniform_score+1e-12:
                r=dict(r,delay=ud,radio_delay=k*c['b'][s,ids],cpu=np.full(k,1/k),bandwidth=np.full(k,1/k))
                count['uniform_decoder_fallbacks']+=1
            delay[ids]=r['delay'];energy[ids]=.1*r['radio_delay'];cpu[ids]=r['cpu'];band[ids]=r['bandwidth']
            if delay[ids].max()>c['deadline']+1e-8 or cpu[ids].sum()>1.+1e-8 or band[ids].sum()>1.+1e-8:
                raise AssertionError('Resource/deadline certificate failed')
        if s:ec[s]=8.2e-9*c['cycles'][ids].sum()
        spectral[s]=r['rho']
    if np.any(ec>c['cap']+1e-8):return None
    C=float((.7*delay+.3*energy).sum());E=float(energy.sum())
    return dict(owner=owner.copy(),delay=delay,ud_energy=energy,cpu_share=cpu,bandwidth_share=band,
        D=float(delay.sum()),E=E,cost=C,score=score(C,E,c),max_rho=float(spectral.max()),
        max_suav_energy=float(np.max(ec[1:]+c['flight'])),suav_energy=ec[1:]+c['flight'],
        spectral_load=spectral,compute_j=ec[1:],quota=np.bincount(owner,minlength=6).tolist())


def cost_matrix(quota,c):
    n=c['users'];base=np.full((n,6),np.inf)
    base[:,0]=(1-c['weight'])*c['lc']/c['C0']+c['weight']*c['le']/c['E0']
    for s in range(5):
        k=int(quota[s+1])
        if not k:continue
        delay=k*(c['a'][s]+c['b'][s]);energy=.1*k*c['b'][s]
        value=(1-c['weight'])*(.7*delay+.3*energy)/c['C0']+c['weight']*energy/c['E0']
        allowed=delay<=c['deadline']+1e-12
        if s:allowed &= 8.2e-9*c['cycles']<=c['cap'][s]+1e-10
        base[:,s+1]=np.where(allowed,value,np.inf)
    return base


def evaluate_quota(quota,c,count,cache,repair_rounds=None):
    raw=np.asarray(quota)
    if not np.issubdtype(raw.dtype,np.integer):raise ValueError("Quota entries must be integers")
    quota=raw.astype(np.int64,copy=False)
    if repair_rounds is None:repair_rounds=c["repair_rounds"]
    if quota.shape!=(6,) or np.any(quota<0) or quota.sum()!=c['users']:
        raise ValueError('Integer occupancy must contain exactly N seats')
    key=tuple(quota);count['quota_requests']+=1
    if key in cache:count['quota_cache_hits']+=1;return cache[key]
    seats=np.repeat(np.arange(6),quota);base=cost_matrix(quota,c)
    count['uniform_deadline_edges_rejected']+=int(sum(np.sum(int(quota[s+1])*(c['a'][s]+c['b'][s])>c['deadline']+1e-12) for s in range(5) if quota[s+1]>0))
    penalty=np.zeros(5)  # Reset for every quota; no searched/retained price field.
    for iteration in range(repair_rounds):
        augmented=base.copy()
        for s in range(1,5):
            if c['cap'][s]>0:augmented[:,s+1]+=penalty[s]*(8.2e-9*c['cycles']/c['cap'][s])
        count['hungarian_calls']+=1
        try:rows,columns=linear_sum_assignment(augmented[:,seats])
        except ValueError:
            count['matching_infeasible']+=1;cache[key]=None;return None
        if len(rows)!=c['users'] or not np.array_equal(rows,np.arange(c['users'])):
            raise AssertionError('Hungarian left unmatched tasks')
        owner=seats[columns]
        if not np.array_equal(np.bincount(owner,minlength=6),quota):
            raise AssertionError('Exact occupancy violated')
        energy=np.array([0.]+[8.2e-9*c['cycles'][owner==s+1].sum() for s in range(1,5)])
        overloaded=energy>c['cap']+1e-10
        if not overloaded.any():
            result=exact_plan(owner,c,count)
            if result is None:raise AssertionError('Certified matching failed final physical decoder')
            result['uniform_surrogate_score']=float(base[np.arange(c['users']),owner].sum())
            result['matching_repair_rounds']=iteration
            result['initial_uniform_matching_optimal']=iteration==0
            assert result['score']<=result['uniform_surrogate_score']+1e-10
            count['feasible_quota_candidates']+=1;cache[key]=result;return result
        if iteration+1<repair_rounds:
            count['energy_repair_reassignments']+=1
            for s in np.flatnonzero(overloaded):
                penalty[s]+=.1*(energy[s]/max(c['cap'][s],1e-12)-1.+.05)
    count['energy_repair_failed']+=1;cache[key]=None;return None


def balanced_quota(n,offload):
    ideal=offload*np.array([30.,20.,20.,20.,20.])/110.
    remote=np.floor(ideal).astype(int)
    order=np.argsort(-(ideal-remote),kind='stable');remote[order[:offload-remote.sum()]]+=1
    return np.r_[n-offload,remote]


def mixed_quota(first,second):
    mean=(first+second)/2.;out=np.floor(mean).astype(int)
    order=np.argsort(-(mean-out),kind='stable');out[order[:int(first.sum()-out.sum())]]+=1
    return out


def search_quotas(c,rng,spec):
    population,generations=spec['population'],spec['generations']
    count=new_counters();cache={};n=c['users'];trace=[]
    best=evaluate_quota(np.r_[n,np.zeros(5,dtype=int)],c,count,cache)
    quotas=[balanced_quota(n,int(round(n*f))) for f in np.linspace(.15,1.,population)]
    values=[]
    for q in quotas:
        plan=evaluate_quota(q,c,count,cache);values.append(plan)
        if plan and (plan['score'],plan['cost'])<(best['score'],best['cost']):best=plan
    trace.append({"status":0,"restricted_dictionary_gap":None,"columns":0,"generation":0,
                  "objective":best["cost"],"internal_selection_score":best["score"],
                  "mechanism":"integer_occupancy_global_matching","quota":best["quota"]})
    for generation in range(generations):
        leader=np.array(best['quota'])
        for member,q in enumerate(list(quotas)):
            if generation%2==0:
                child=mixed_quota(q,leader);count['leader_quota_combinations']+=1
            else:child=q.copy()
            source=int(rng.choice(np.flatnonzero(child>0)))
            destination=int(rng.integers(0,5));destination+=int(destination>=source)
            transfer=min(int(child[source]),int(rng.integers(1,4)))
            child[source]-=transfer;child[destination]+=transfer;count['quota_migrations']+=1
            plan=evaluate_quota(child,c,count,cache)
            old=values[member]
            if plan and (old is None or (plan['score'],plan['cost'])<(old['score'],old['cost'])):
                quotas[member],values[member]=child,plan
            if plan and (plan['score'],plan['cost'])<(best['score'],best['cost']):best=plan
        trace.append({"status":0,"restricted_dictionary_gap":None,"columns":0,"generation":generation+1,
                      "objective":best["cost"],"internal_selection_score":best["score"],
                      "mechanism":"integer_occupancy_global_matching","quota":best["quota"]})
    return best,count,trace


def certified_causal_motion(user_xy,velocity,server_xy,cycles,spec):
    """Fixed observed-state feedback; no quota/owner/motion is reused on failure."""
    predicted,_=reflect_positions(user_xy,velocity,spec['area_m'])
    speed=min(spec['ocm_motion_speed_mps'],spec['max_speed_mps'])
    target=np.average(predicted,axis=0,weights=cycles)
    nearest=np.argmin(np.sum((server_xy[1:,None,:]-predicted[None,:,:])**2,axis=2),axis=0)
    cell=server_xy.copy()
    for s in range(4):
        ids=np.flatnonzero(nearest==s)
        aim=np.average(predicted[ids],axis=0,weights=cycles[ids]) if len(ids) else target
        delta=aim-server_xy[s+1];delta*=min(1.,speed/max(np.linalg.norm(delta),1e-12))
        cell[s+1]=np.clip(server_xy[s+1]+delta,0.,spec['area_m'])
    common=server_xy.copy();direction=target-server_xy[1:].mean(axis=0)
    if np.linalg.norm(direction)<1e-12:direction=np.array([1.,0.])
    displacement=direction/np.linalg.norm(direction)*speed
    displacement=np.clip(displacement,-server_xy[1:].min(axis=0),spec['area_m']-server_xy[1:].max(axis=0))
    common[1:]+=displacement
    candidates=[(1,cell),(2,common),(0,server_xy.copy())]
    for attempts,(mode,next_xy) in enumerate(candidates,1):
        movement=np.linalg.norm(next_xy[1:]-server_xy[1:],axis=1)
        flight=propulsion_j(movement)
        distance=min(float(path_distance(server_xy[i],server_xy[j],next_xy[i],next_xy[j]))
                     for i in range(1,5) for j in range(i+1,5))
        if (np.array_equal(next_xy[0],server_xy[0]) and np.all(next_xy>=0.)
            and np.all(next_xy<=spec['area_m']) and np.all(movement<=spec['max_speed_mps']+1e-10)
            and distance>=spec['minimum_separation_m']-1e-9
            and np.all(flight<=spec['energy_budget_j']+1e-10)):
            return next_xy,flight,distance,mode,attempts
    raise ArithmeticError('No complete certified causal motion, including stationary fallback')


def prepare_context(user_xy,velocity,server_xy,data,cycles,user_cpu,spec):
    next_xy,flight,distance,mode,attempts=certified_causal_motion(user_xy,velocity,server_xy,cycles,spec)
    rates=channel_rates(user_xy,server_xy,np.array([300.,100.,100.,100.,100.]),
                        np.array([10.,5.,5.,5.,5.])*1e6,spec['carrier_hz'])
    cpu=np.array([30.,*([spec['suav_cpu_ghz']]*4)])*1e9
    a=cycles[None,:]/cpu[:,None];b=data[None,:]/rates
    ld=cycles/user_cpu;le=1e-28*user_cpu**2*cycles;lc=.7*ld+.3*le
    return dict(a=a,b=b,sa=np.sqrt(a),sb=np.sqrt(b),atoms=np.stack((a,b,np.sqrt(a*b)),axis=-1)/spec['deadline_s'],
       data=data,cycles=cycles,ld=ld,le=le,lc=lc,C0=max(float(lc.sum()),1e-12),E0=max(float(le.sum()),1e-12),
       cap=np.r_[np.inf,np.maximum(0.,spec['energy_budget_j']-flight)],flight=flight,
       q=server_xy,qnext=next_xy,users=len(data),weight=spec['ocm_energy_score_weight'],
       deadline=spec['deadline_s'],repair_rounds=spec['ocm_energy_repair_rounds'],rates=rates,
       path_distance=distance,motion_mode=mode,motion_attempts=attempts)


def solve_slot(user_xy,velocity,server_xy,data,cycles,user_cpu,prices,rng,spec):
    context=prepare_context(user_xy,velocity,server_xy,data,cycles,user_cpu,spec)
    plan,counters,trace=search_quotas(context,rng,spec)
    counters['joint_motion_certificate_attempts']=context['motion_attempts']
    counters['joint_motion_fallbacks']=context['motion_attempts']-1
    remote=plan['owner']>0;local=~remote
    if not np.array_equal(np.bincount(plan['owner'],minlength=6),plan['quota']):
        raise ArithmeticError('Final occupancy not realized exactly')
    if np.any(plan['suav_energy']>spec['energy_budget_j']+1e-8):
        raise ArithmeticError('Final complete action exceeds a SUAV energy cap')
    diagnostics=dict(counters)
    diagnostics.update(ud_local_energy_j=float(plan['ud_energy'][local].sum()),
       ud_radio_energy_j=float(plan['ud_energy'][remote].sum()),
       maximum_spectral_load=float(plan['spectral_load'].max()),mean_spectral_load=float(plan['spectral_load'].mean()),
       minimum_spectral_slack=float(1-plan['spectral_load'].max()),
       minimum_offload_deadline_slack_s=float(np.min(spec['deadline_s']-plan['delay'][remote])) if remote.any() else spec['deadline_s'],
       selected_internal_score=plan['score'],selected_uniform_surrogate_score=plan['uniform_surrogate_score'],
       selected_matching_repair_rounds=plan['matching_repair_rounds'],selected_motion_mode=context['motion_mode'],
       minimum_suav_energy_slack_j=float(spec['energy_budget_j']-plan['suav_energy'].max()))
    evidence={'quota':plan['quota'],'uniform_surrogate_score':plan['uniform_surrogate_score'],
       'actual_internal_score':plan['score'],'initial_uniform_matching_optimal':plan['initial_uniform_matching_optimal'],
       'inner_energy_repair_rounds_used':plan['matching_repair_rounds'],
       'fixed_energy_score_weight':spec['ocm_energy_score_weight'],
       'motion_mode':context['motion_mode'],'flight_j':context['flight'].tolist(),
       'compute_j':plan['compute_j'].tolist(),'compute_cap_j':context['cap'][1:].tolist(),
       'motion_proposals_checked':context['motion_attempts'],'uniform_mask_sufficient_not_necessary':True}
    return {'assignment':plan['owner'],'delay':plan['delay'],'ud_energy':plan['ud_energy'],
       'cpu_share':plan['cpu_share'],'bandwidth_share':plan['bandwidth_share'],'next_xy':context['qnext'],
       'suav_energy':plan['suav_energy'],'spectral_load':plan['spectral_load'],
       'path_separation_m':context['path_distance'],'cost':plan['cost'],'rates':context['rates'],
       'local_cost_upper_bound':context['C0'],'nfe':counters['true_resource_decodes'],
       'master_trace':trace,'controller_diagnostics':diagnostics,'occupancy_plan':evidence}


def _atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        handle.flush(); os.fsync(handle.fileno())
    os.replace(tmp, path)
    # The rename, as well as file contents, is durable on the POSIX targets.
    directory = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _history_path(checkpoint: Path) -> Path:
    return checkpoint.with_name(checkpoint.name+".history.ndjson")


def _open_history(path: Path, *, create: bool, buffering: int = 0):
    flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    if create:
        flags |= os.O_CREAT
    fd = os.open(path, flags, 0o600)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ValueError("The slot history must be this job's regular file")
    return os.fdopen(fd, "r+b", buffering=buffering)


def _recover_history(checkpoint: Path, state: dict, *, fresh: bool):
    """Verify committed bytes before removing this job's uncommitted tail.

    Never truncate an invalid committed prefix or reinterpret an old checkpoint.
    Recovery reads O(T) history once; subsequent commits write one slot each.
    """
    if state.get("checkpoint_format") != "slot_journal_v2":
        raise ValueError("Unsupported checkpoint format; preserve it and use a new run")
    path = _history_path(checkpoint)
    if state.get("history_file") != path.name:
        raise ValueError("Checkpoint history path is not the current job's history")
    offset = state.get("history_offset")
    if type(offset) is not int or offset < 0:
        raise ValueError("Invalid committed history byte offset")
    rows, records = [], []
    digest = hashlib.sha256()
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    # FileIO.readline() on an unbuffered stream can read one byte per syscall.
    # Only recovery reads are buffered; commits keep direct writes before fsync.
    with _open_history(path, create=(offset == 0), buffering=128*1024) as handle:
        size = os.fstat(handle.fileno()).st_size
        if fresh and size:
            raise ValueError("History exists without its checkpoint; preserve it and use a new run")
        if size < offset:
            raise ValueError("Committed history bytes are missing; refusing to discard evidence")
        while handle.tell() < offset:
            line = handle.readline(offset-handle.tell())
            if not line.endswith(b"\n"):
                raise ValueError("Committed slot record is incomplete")
            digest.update(line)
            entry = json.loads(line)
            expected = len(rows)
            if (entry.get("slot") != expected
                    or entry.get("row", {}).get("slot") != expected
                    or entry.get("record", {}).get("slot") != expected):
                raise ValueError("Committed slot sequence is inconsistent")
            rows.append(entry["row"]); records.append(entry["record"])
        if digest.hexdigest() != state.get("history_sha256"):
            raise ValueError("Committed history digest mismatch; refusing to truncate")
        if len(rows) != state["next_slot"]:
            raise ValueError("Checkpoint state and committed slot count disagree")
        if sum(row["candidate_evaluations"] for row in rows) != state["nfe"]:
            raise ValueError("Checkpoint candidate count disagrees with committed history")
        # Only now is it safe to discard an append that never committed state.
        if size > offset:
            handle.truncate(offset)
        os.fsync(handle.fileno())
    if fresh:
        _atomic_json(checkpoint, state)
    return rows, records, digest


def _commit_slot(checkpoint: Path, state: dict, row: dict, record: dict,
                 digest) -> None:
    path = _history_path(checkpoint)
    encoded = (json.dumps({"slot": row["slot"], "row": row, "record": record},
                          ensure_ascii=False, allow_nan=False,
                          separators=(",", ":"))+"\n").encode("utf-8")
    offset = state["history_offset"]
    with _open_history(path, create=False) as handle:
        if os.fstat(handle.fileno()).st_size != offset:
            raise RuntimeError("History changed during execution; another writer or uncommitted tail exists")
        handle.seek(offset)
        view = memoryview(encoded)
        while view:
            written = handle.write(view)
            if not written:
                raise OSError("Failed to append a complete slot record")
            view = view[written:]
        os.fsync(handle.fileno())
    digest.update(encoded)
    state["history_offset"] = offset+len(encoded)
    state["history_sha256"] = digest.hexdigest()
    # A crash before this atomic replacement leaves an identifiable tail.
    _atomic_json(checkpoint, state)


def _update_cumulative(state: dict, row: dict) -> None:
    stats = state["cumulative"]
    for name in ("ud_total_cost", "mean_task_delay_s", "ud_total_energy_j",
                 "suav_mean_energy_j", "offloaded_tasks", "offload_deadline_violations",
                 "local_deadline_misses", "all_task_deadline_misses"):
        stats[name] += row[name]
    previous = stats["minimum_path_separation_m"]
    stats["minimum_path_separation_m"] = (row["minimum_path_separation_m"] if previous is None
                                        else min(previous, row["minimum_path_separation_m"]))


def run_episode(spec: dict, checkpoint_path: str | None = None,
                *, max_new_slots: int | None = None) -> dict:
    """Run a CPU episode, owning its checkpoint for the entire invocation.

    A second process cannot inspect/recover this journal while its current
    writer is active. Linux/macOS release flock automatically if a worker dies.
    """
    if checkpoint_path is None:
        return _run_episode_unlocked(spec, None, max_new_slots=max_new_slots)
    import fcntl
    checkpoint = Path(checkpoint_path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    lock_path = checkpoint.with_name(checkpoint.name+".lock")
    with _open_history(lock_path, create=True) as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Checkpoint is already owned by another writer") from exc
        try:
            return _run_episode_unlocked(spec, checkpoint_path, max_new_slots=max_new_slots)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _run_episode_unlocked(spec: dict, checkpoint_path: str | None = None,
                          *, max_new_slots: int | None = None) -> dict:
    """Run/resume one seed. A caller may checkpoint and interrupt after slots.

    `max_new_slots` is execution control, not a change to the scientific spec.
    Raw per-user outcomes and physical inputs are returned in `slot_records`.
    Checkpointed runs append each slot once to NDJSON; the atomic JSON checkpoint
    stores only physical/RNG state, cumulative values and a committed byte offset.
    """
    spec = canonical_spec(spec)
    fingerprint = hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    checkpoint = Path(checkpoint_path) if checkpoint_path else None
    start = time.perf_counter()
    fresh = not (checkpoint and checkpoint.exists())
    if not fresh:
        state = json.loads(checkpoint.read_text())
        if state["spec_sha256"] != fingerprint or state["source_sha256"] != SOURCE_SHA256:
            raise ValueError("Checkpoint spec/source mismatch: preserve it and start a new run")
    else:
        physical = np.random.default_rng(int(spec["seed"]))
        algorithm = np.random.default_rng(int(spec["seed"]) ^ 0x6E372A91)
        n = spec["users"]
        xy = physical.uniform(0, spec["area_m"], (n, 2))
        angles = physical.uniform(0, 2*np.pi, n)
        mean_velocity = np.column_stack((np.cos(angles), np.sin(angles)))
        state = {"engine_version": ENGINE_VERSION, "source_sha256": SOURCE_SHA256,
                 "spec_sha256": fingerprint, "spec": spec, "next_slot": 0,
                 "xy": xy.tolist(), "velocity": mean_velocity.tolist(),
                 "mean_velocity": mean_velocity.tolist(),
                 "user_cpu": (physical.choice([1., 1.5, 2.], n)*1e9).tolist(),
                 "server_xy": [[500., 500.], [100., 100.], [100., 900.],
                               [900., 900.], [900., 100.]],
                 "energy_prices": [0., *([spec["energy_price"]]*4)],
                 "physical_rng": physical.bit_generator.state,
                 "algorithm_rng": algorithm.bit_generator.state,
                 "nfe": 0, "completed_slot_compute_s": 0.0,
                 "checkpoint_format": "slot_journal_v2",
                 "history_file": _history_path(checkpoint).name if checkpoint else None,
                 "history_offset": 0, "history_sha256": hashlib.sha256().hexdigest(),
                 "cumulative": {"ud_total_cost": 0., "mean_task_delay_s": 0.,
                     "ud_total_energy_j": 0., "suav_mean_energy_j": 0.,
                     "offloaded_tasks": 0, "offload_deadline_violations": 0,
                     "local_deadline_misses": 0, "all_task_deadline_misses": 0,
                     "minimum_path_separation_m": None}}
    if checkpoint:
        rows, records, history_digest = _recover_history(checkpoint, state, fresh=fresh)
    else:
        rows, records, history_digest = [], [], None
    physical, algorithm = np.random.default_rng(), np.random.default_rng()
    physical.bit_generator.state = state["physical_rng"]
    algorithm.bit_generator.state = state["algorithm_rng"]
    xy, velocity = np.array(state["xy"]), np.array(state["velocity"])
    mean_velocity, user_cpu = np.array(state["mean_velocity"]), np.array(state["user_cpu"])
    server_xy, prices = np.array(state["server_xy"]), np.array(state["energy_prices"])
    begin_slot = state["next_slot"]
    end_slot = spec["slots"] if max_new_slots is None else min(spec["slots"], begin_slot+max_new_slots)
    for slot in range(begin_slot, end_slot):
        tic = time.perf_counter()
        data = physical.uniform(spec["data_min_mbit"], spec["data_max_mbit"], spec["users"])*1e6
        eta = physical.uniform(500., 1500., spec["users"])
        cycles = data*eta
        output = solve_slot(xy, velocity, server_xy, data, cycles, user_cpu, prices, algorithm, spec)
        remote = output["assignment"] > 0
        elapsed = time.perf_counter()-tic
        row = {"slot": slot, "ud_total_cost": output["cost"],
               "mean_task_delay_s": float(output["delay"].mean()),
               "ud_total_energy_j": float(output["ud_energy"].sum()),
               "suav_mean_energy_j": float(output["suav_energy"].mean()),
               "suav_max_energy_j": float(output["suav_energy"].max()),
               "offloaded_tasks": int(remote.sum()),
               "offload_deadline_violations": int(np.sum(output["delay"][remote] > spec["deadline_s"]+1e-8)),
               "local_deadline_misses": int(np.sum(output["delay"][~remote] > spec["deadline_s"])),
               "all_task_deadline_misses": int(np.sum(output["delay"] > spec["deadline_s"]+1e-8)),
               "minimum_path_separation_m": output["path_separation_m"],
               "dictionary_columns": output["master_trace"][-1]["columns"],
               "restricted_dictionary_gap": output["master_trace"][-1]["restricted_dictionary_gap"],
               "candidate_evaluations": output["nfe"], "wall_seconds": elapsed}
        record = {"slot": slot, "user_xy": xy.tolist(), "observed_velocity": velocity.tolist(),
                  "data_bits": data.tolist(), "cycles_per_bit": eta.tolist(),
                  "user_cpu_hz": user_cpu.tolist(), "server_xy": server_xy.tolist(),
                  "next_server_xy": output["next_xy"].tolist(),
                  "assignment": output["assignment"].tolist(),
                  "cpu_share": output["cpu_share"].tolist(),
                  "bandwidth_share": output["bandwidth_share"].tolist(),
                  "task_delay_s": output["delay"].tolist(),
                  "ud_energy_j": output["ud_energy"].tolist(),
                  "suav_energy_j": output["suav_energy"].tolist(),
                  "spectral_load": output["spectral_load"].tolist(),
                  "master_trace": output["master_trace"]}
        row.update(output["controller_diagnostics"])
        record["controller_diagnostics"] = output["controller_diagnostics"]
        record["selected_occupancy_plan"] = output["occupancy_plan"]
        rows.append(row); records.append(record)
        state["nfe"] += output["nfe"]
        state["completed_slot_compute_s"] += elapsed
        _update_cumulative(state, row)
        xy, reflected_velocity = reflect_positions(xy, velocity, spec["area_m"])
        velocity = (.9*reflected_velocity+.1*mean_velocity
                    + np.sqrt(1-.9**2)*physical.normal(0, 2., velocity.shape))
        server_xy = output["next_xy"]
        prices[1:] = np.clip(prices[1:] + spec["energy_price_step"]*(output["suav_energy"]-spec["energy_budget_j"])/spec["energy_budget_j"], 0., .05)
        state.update(next_slot=slot+1, xy=xy.tolist(), velocity=velocity.tolist(),
                     server_xy=server_xy.tolist(), energy_prices=prices.tolist(),
                     physical_rng=physical.bit_generator.state, algorithm_rng=algorithm.bit_generator.state)
        if checkpoint:
            _commit_slot(checkpoint, state, row, record, history_digest)
    if not rows:
        raise ValueError("At least one slot must be completed")
    summary = {
        "architecture": spec["architecture"], "seed": spec["seed"], "case_id": spec["case_id"],
        "split": spec["split"], "users": spec["users"], "completed_slots": len(rows),
        "requested_slots": spec["slots"], "complete": len(rows) == spec["slots"],
        "ud_total_cost": float(np.mean([x["ud_total_cost"] for x in rows])),
        "mean_task_delay_s": float(np.mean([x["mean_task_delay_s"] for x in rows])),
        "ud_cumulative_energy_j": float(sum(x["ud_total_energy_j"] for x in rows)),
        "suav_mean_energy_j": float(np.mean([x["suav_mean_energy_j"] for x in rows])),
        "offload_deadline_violations": int(sum(x["offload_deadline_violations"] for x in rows)),
        "local_deadline_misses": int(sum(x["local_deadline_misses"] for x in rows)),
        "offloaded_fraction": float(sum(x["offloaded_tasks"] for x in rows)/(len(rows)*spec["users"])),
        "minimum_path_separation_m": float(min(x["minimum_path_separation_m"] for x in rows)),
        "completed_candidate_evaluations": state["nfe"],
        "completed_slot_compute_s": state["completed_slot_compute_s"],
        "invocation_wall_s": time.perf_counter()-start,
        "mean_control_wall_s": float(np.mean([x["wall_seconds"] for x in rows])),
        "p95_control_wall_s": float(np.quantile([x["wall_seconds"] for x in rows], .95)),
        "development_energy_budget_j": spec["energy_budget_j"],
        "published_protocol_equivalence": False, "published_energy_budget_validation": False,
        "sota_claim": False, "gpu_used": False, "source_sha256": SOURCE_SHA256,
    }
    for name in new_counters():
        summary["total_"+name] = sum(row[name] for row in rows)
    summary.update(
        ud_local_cumulative_energy_j=float(sum(row["ud_local_energy_j"] for row in rows)),
        ud_radio_cumulative_energy_j=float(sum(row["ud_radio_energy_j"] for row in rows)),
        minimum_spectral_slack=float(min(row["minimum_spectral_slack"] for row in rows)),
        minimum_offload_deadline_slack_s=float(min(row["minimum_offload_deadline_slack_s"] for row in rows)),
        all_SUAV_per_slot_internal_energy_feasible=bool(all(row["suav_max_energy_j"] <= spec["energy_budget_j"]+1e-8 for row in rows)),
        maximum_suav_slot_energy_j=float(max(row["suav_max_energy_j"] for row in rows)),
        mean_internal_selection_score=float(np.mean([row["selected_internal_score"] for row in rows])),
        internal_energy_score_weight=spec["ocm_energy_score_weight"],
        global_optimality_gap=None,
        control_overrun_slots=sum(row["wall_seconds"] > 1. for row in rows),
        control_time_target_s=1.)
    return {"summary": summary, "spec": spec, "slot_rows": rows,
            "slot_records": records, "assumptions": ASSUMPTIONS,
            "nfe": state["nfe"], "duration": summary["invocation_wall_s"],
            "checkpoint_format": "slot_journal_v2",
            "slot_history_file": str(_history_path(checkpoint)) if checkpoint else None}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = run_episode(json.loads(Path(args.spec).read_text()), args.checkpoint)
    _atomic_json(Path(args.output), result)
    print(json.dumps(result["summary"], ensure_ascii=False, allow_nan=False))
