"""
The digital twin layer the base paper draws but never implements.

Figures 1 and 2 of Subramanian et al. promise a twin that accumulates patient
state and lets a treatment be "analyzed and tested prior to" physical care. No
part of the paper implements this -- the code stops at a per-frame classifier.
This module is that missing layer.

WHAT THIS IS
    A temporal state model. Per-frame emotion predictions are noisy and
    memoryless; a clinician cares about trajectory. The twin integrates frames
    into a persistent affective state (valence, arousal, volatility, negative
    burden), tracks how it moves, and exposes a transparent what-if layer.

WHAT THIS IS NOT -- READ THIS BEFORE USING ANY OUTPUT
    Not a diagnostic instrument. The indicator thresholds below are illustrative
    engineering defaults chosen to demonstrate the architecture. They are not
    derived from clinical data, not validated against any patient population,
    and not calibrated against instruments like PHQ-9 or GAD-7. The intervention
    effects in RESPONSE_MODEL are likewise stipulated, not measured -- they show
    how a what-if layer would be wired, not what any treatment actually does.

    The base paper claims this pipeline supports "early diagnosis of
    life-threatening diseases". That claim is not supported by its evidence and
    is not reproduced here. An acted-emotion classifier detects acted
    expressions. Treat every number below as a demonstrator, and say so in the
    writeup -- the honesty is part of the contribution.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

# Russell's circumplex: each discrete label placed on (valence, arousal), both
# in [-1, 1]. Lets classes from different label sets (ours, RAVDESS) share one
# continuous state space.
AFFECT_SPACE: dict[str, tuple[float, float]] = {
    # the paper's ten
    "happy": (0.80, 0.50),
    "sad": (-0.70, -0.40),
    "angry": (-0.60, 0.70),
    "disgust": (-0.60, 0.20),
    "fear": (-0.70, 0.70),
    "surprise": (0.10, 0.80),
    "aggressive": (-0.70, 0.80),
    "shock": (-0.30, 0.90),
    "anxious": (-0.60, 0.50),
    "open": (0.60, 0.10),
    # RAVDESS-only labels
    "neutral": (0.00, 0.00),
    "calm": (0.40, -0.50),
    "fearful": (-0.70, 0.70),
    "surprised": (0.10, 0.80),
}

NEGATIVE = {"sad", "angry", "disgust", "fear", "fearful", "aggressive", "anxious", "shock"}


@dataclass
class Reading:
    """One classifier output, as ingested by the twin."""
    t: float                      # seconds since session start
    label: str
    confidence: float = 1.0


@dataclass
class TwinState:
    valence: float = 0.0
    arousal: float = 0.0
    volatility: float = 0.0       # mean |change| in affect per reading
    negative_burden: float = 0.0  # confidence-weighted fraction of negative frames
    n_readings: int = 0
    duration_s: float = 0.0
    dominant: str = "unknown"


class PatientTwin:
    """
    A persistent affective state estimate for one person.

    Readings are integrated with an exponential moving average, so recent frames
    dominate without discarding history. `half_life_s` is the time for an old
    reading's influence to halve -- the one knob that decides whether the twin
    tracks momentary expression or sustained mood.
    """

    def __init__(self, patient_id: str, half_life_s: float = 8.0, min_confidence: float = 0.35):
        self.patient_id = patient_id
        self.half_life_s = half_life_s
        self.min_confidence = min_confidence

        self.state = TwinState()
        self.trajectory: list[dict] = []       # state snapshot over time, for plotting
        self._label_mass: dict[str, float] = {}
        self._last_t: float | None = None
        self._neg_mass = 0.0
        self._total_mass = 0.0
        # Running sums for the dispersion of raw affect points (Welford-style).
        # Volatility as mean frame-to-frame change would be frame-rate dependent:
        # at 15 fps with a stable expression consecutive points are identical, so
        # it collapses toward zero and no threshold on it can ever fire.
        # Dispersion about the session centroid has neither problem.
        self._sum_v = self._sum_a = 0.0
        self._sum_v2 = self._sum_a2 = 0.0

    # ---------------------------------------------------------------- ingest

    def ingest(self, reading: Reading) -> None:
        """Fold one classifier output into the state."""
        if reading.label not in AFFECT_SPACE:
            return
        # Low-confidence frames are noise; letting them move the state is how
        # these systems end up reporting mood swings that never happened.
        if reading.confidence < self.min_confidence:
            return

        v, a = AFFECT_SPACE[reading.label]
        w = reading.confidence

        # Decay weight by elapsed time, not by reading count, so a variable
        # frame rate does not silently change the smoothing.
        if self._last_t is None:
            alpha = 1.0
        else:
            dt = max(reading.t - self._last_t, 0.0)
            alpha = 1.0 - 0.5 ** (dt / self.half_life_s) if self.half_life_s > 0 else 1.0
            alpha = min(max(alpha, 0.02), 1.0)

        if self.state.n_readings == 0:
            self.state.valence, self.state.arousal = v, a
        else:
            self.state.valence += alpha * (v - self.state.valence)
            self.state.arousal += alpha * (a - self.state.arousal)

        self._sum_v += v
        self._sum_a += a
        self._sum_v2 += v * v
        self._sum_a2 += a * a

        self._label_mass[reading.label] = self._label_mass.get(reading.label, 0.0) + w
        self._total_mass += w
        if reading.label in NEGATIVE:
            self._neg_mass += w

        self.state.n_readings += 1
        self.state.duration_s = reading.t
        self.state.volatility = self._dispersion()
        self.state.negative_burden = self._neg_mass / max(self._total_mass, 1e-9)
        self.state.dominant = max(self._label_mass, key=self._label_mass.get)
        self._last_t = reading.t

        self.trajectory.append({
            "t": round(reading.t, 3),
            "valence": round(self.state.valence, 4),
            "arousal": round(self.state.arousal, 4),
            "label": reading.label,
        })

    def _dispersion(self) -> float:
        """
        RMS spread of the raw affect points about their own centroid.

        Frame-rate independent, in the same units as valence/arousal, and zero
        for a session spent in one emotion regardless of how long it ran.
        """
        n = self.state.n_readings
        if n < 2:
            return 0.0
        var_v = max(self._sum_v2 / n - (self._sum_v / n) ** 2, 0.0)
        var_a = max(self._sum_a2 / n - (self._sum_a / n) ** 2, 0.0)
        return math.sqrt(var_v + var_a)

    def ingest_many(self, readings: Iterable[Reading]) -> None:
        for r in readings:
            self.ingest(r)

    # ------------------------------------------------------------ indicators

    def indicators(self) -> dict:
        """
        Heuristic flags. ILLUSTRATIVE THRESHOLDS -- see the module docstring.
        Every flag carries the rule that produced it so a reader can see exactly
        how thin the evidence is, rather than trusting a bare label.
        """
        s = self.state
        flags = []

        if s.n_readings < 30:
            return {"status": "insufficient_data", "n_readings": s.n_readings, "flags": []}

        if s.negative_burden > 0.60 and s.valence < -0.30:
            flags.append({
                "name": "sustained_negative_affect",
                "rule": "negative_burden > 0.60 and valence < -0.30",
                "observed": {"negative_burden": round(s.negative_burden, 3),
                             "valence": round(s.valence, 3)},
            })
        if s.volatility > 0.55:
            flags.append({
                "name": "affective_instability",
                "rule": "volatility > 0.55",
                "observed": {"volatility": round(s.volatility, 3)},
            })
        if s.arousal > 0.45 and s.valence < -0.25:
            flags.append({
                "name": "elevated_distress",
                "rule": "arousal > 0.45 and valence < -0.25",
                "observed": {"arousal": round(s.arousal, 3), "valence": round(s.valence, 3)},
            })
        if s.arousal < -0.25 and s.valence < -0.25:
            flags.append({
                "name": "withdrawal_pattern",
                "rule": "arousal < -0.25 and valence < -0.25",
                "observed": {"arousal": round(s.arousal, 3), "valence": round(s.valence, 3)},
            })

        return {
            "status": "ok",
            "n_readings": s.n_readings,
            "flags": flags,
            "disclaimer": "Illustrative thresholds. Not clinically validated. Not diagnostic.",
        }

    # -------------------------------------------------------------- what-if

    # Stipulated intervention effects: (d_valence, d_arousal, time_constant_s).
    # These are engineering placeholders that make the simulation layer runnable.
    # They are NOT treatment effect sizes from any literature.
    RESPONSE_MODEL: dict[str, tuple[float, float, float]] = {
        "reassurance":        (+0.30, -0.25, 45.0),
        "calm_environment":   (+0.15, -0.40, 90.0),
        "analgesia":          (+0.35, -0.20, 120.0),
        "family_presence":    (+0.40, -0.15, 60.0),
        "clinical_escalation":(+0.10, +0.20, 30.0),
        "no_action":          (0.00, 0.00, 1e9),
    }

    def simulate(self, intervention: str, horizon_s: float = 300.0, steps: int = 30) -> dict:
        """
        Project the twin forward under a hypothetical intervention.

        This is the "test the treatment on the twin before the patient" step the
        paper's Fig. 1 promises. The dynamics are a first-order approach toward a
        target affective point -- deliberately simple and inspectable, because a
        black-box simulator would be worse than none for a clinical reader.
        """
        if intervention not in self.RESPONSE_MODEL:
            raise KeyError(f"unknown intervention {intervention!r}; "
                           f"known: {sorted(self.RESPONSE_MODEL)}")

        dv, da, tau = self.RESPONSE_MODEL[intervention]
        v0, a0 = self.state.valence, self.state.arousal
        # Target is clamped to the circumplex; affect cannot leave [-1, 1].
        tv, ta = max(-1.0, min(1.0, v0 + dv)), max(-1.0, min(1.0, a0 + da))

        path = []
        for i in range(steps + 1):
            t = horizon_s * i / steps
            k = 1.0 - math.exp(-t / tau)
            path.append({
                "t": round(t, 1),
                "valence": round(v0 + (tv - v0) * k, 4),
                "arousal": round(a0 + (ta - a0) * k, 4),
            })

        return {
            "intervention": intervention,
            "from": {"valence": round(v0, 4), "arousal": round(a0, 4)},
            "projected": {"valence": path[-1]["valence"], "arousal": path[-1]["arousal"]},
            "horizon_s": horizon_s,
            "path": path,
            "model": "first-order approach to a stipulated target; parameters are "
                     "illustrative, not empirically derived",
        }

    def compare_interventions(self, horizon_s: float = 300.0) -> list[dict]:
        """Rank the what-ifs by projected valence gain -- the twin's actual output."""
        rows = []
        for name in self.RESPONSE_MODEL:
            sim = self.simulate(name, horizon_s=horizon_s)
            rows.append({
                "intervention": name,
                "projected_valence": sim["projected"]["valence"],
                "projected_arousal": sim["projected"]["arousal"],
                "valence_gain": round(sim["projected"]["valence"] - sim["from"]["valence"], 4),
            })
        return sorted(rows, key=lambda r: r["valence_gain"], reverse=True)

    # ------------------------------------------------------------ persistence

    def to_dict(self) -> dict:
        return {
            "patient_id": self.patient_id,
            "half_life_s": self.half_life_s,
            "state": asdict(self.state),
            "indicators": self.indicators(),
            "label_mass": self._label_mass,
            "trajectory": self.trajectory,
        }

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    def report(self) -> str:
        s, ind = self.state, self.indicators()
        lines = [
            f"Digital twin -- patient {self.patient_id}",
            f"  readings        : {s.n_readings} over {s.duration_s:.1f}s",
            f"  dominant        : {s.dominant}",
            f"  valence/arousal : {s.valence:+.3f} / {s.arousal:+.3f}",
            f"  volatility      : {s.volatility:.3f}",
            f"  negative burden : {s.negative_burden:.1%}",
        ]
        if ind["status"] != "ok":
            lines.append(f"  indicators      : {ind['status']} ({ind['n_readings']} readings)")
        elif ind["flags"]:
            lines.append("  flags           :")
            lines += [f"      - {f['name']}  [{f['rule']}]" for f in ind["flags"]]
        else:
            lines.append("  flags           : none")

        lines.append("  what-if ranking :")
        for r in self.compare_interventions()[:3]:
            lines.append(f"      {r['intervention']:20s} valence {r['valence_gain']:+.3f}")
        lines.append("  NOTE: demonstrator only -- thresholds and effects are not clinically validated.")
        return "\n".join(lines)
