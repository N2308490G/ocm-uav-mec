"""Source labels used by the clean-room implementation.

The labels intentionally reference equation names and publisher pages rather
than claiming access to the unavailable official supplement.
"""

SOURCE_REFS = {
    "channel_gain": "IEEE ToN 2025 pp.3183-3184; author-v2 channel gain model",
    "los_probability": "IEEE ToN 2025 pp.3183-3184; probabilistic LoS equation",
    "nakagami": "IEEE ToN 2025 pp.3183-3184; Nakagami-m amplitude equation",
    "large_scale_loss": "IEEE ToN 2025 pp.3183-3184; free-space loss equation",
    "rate": "author-v2 label eq.transratio1",
    "local_delay": "author-v2 label eq.loc-delay-T",
    "local_energy": "author-v2 label eq.loc-delay-E",
    "remote_delay": "author-v2 label eq.ec-delay",
    "remote_ud_energy": "author-v2 label eq.trans-energy",
    "suav_compute_energy": "author-v2 label eq.uav-comp-energy; IEEE p.3190 Table I",
    "propulsion": "author-v2 label eq.prop-energy",
    "energy_queue": "author-v2 label eq.queue",
    "resource_kkt": "author-v2 label eq.solution / problem P1.1",
    "potential": "author-v2 label eq.PF / Theorem 3",
    "best_response": "author-v2 Algorithm 1",
    "trajectory": "author-v2 problems P2 and P2-prime / Algorithm 2",
    "chronology": "author-v2 Algorithm 3",
    "complexity": "IEEE ToN 2025 Theorem 13",
}

