"""Variants of the angle-aware LGNN for the revision runs. Importing this and calling patch(ml, ...) leaves ../identifiability/molecular_lgnn.py unchanged on disk."""
import os
_data = os.environ.get("LGNN_DATA", "data")
import json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; R = H.parents[1]; sys.path.insert(0, str(R.parent/"identifiability"))
import molecular_lgnn as ml
DATA = {"ethanol": (f"{_data}/md17_ethanol.npz", "MD17", 16), "aspirin": (f"{_data}/md17_aspirin.npz", "MD17", 16),
        "ala3": (f"{_data}/md22_Ac-Ala3-NHMe.npz", "MD22", 8)}
# MMFF94 aspirin made by synthetic_aspirin.py
for _x in ("E0", "E1"): DATA[f"mmff_aspirin_{_x}"] = (str(H/f"trajectories/mmff_aspirin_{_x}.npz"), "MD17", 16)
STEPS = {"long": 100000}
K_WALL = 300.  # kcal/mol/A^2, as in runs/physical_observables/md.py


def far_pairs(z, ref):
    """Atom pairs three or more bonds apart (the pairs of the nonbonded term)."""
    _, _, _, i, j = ml.covalent_graph(z, ref)
    return np.stack([i, j], 1)


def pair_minimum(train, P):
    return np.min([np.linalg.norm(train[i:i+4000, P[:, 0]]-train[i:i+4000, P[:, 1]], axis=-1).min(0) for i in range(0, len(train), 4000)], 0)


def patch(variant, train_raw=None, z=None):
    Base = ml.MolecularModel
    if variant == "wall":
        class Model(Base):
            def __init__(self, config, z, reference, *a, **k):
                super().__init__(config, z, reference, *a, **k)
                self.wp = far_pairs(z, np.asarray(reference)); self.dmin = pair_minimum(train_raw, self.wp); self.carbon = int(np.argmax(np.asarray(z) == 6))
            def graph(self, p, q, xp):
                # The learned Lagrangian has a free scale; alpha = m_C/12.011 puts the wall in physical units.
                alpha = self.base_mass(p, "kin_mass", self.mass_input, xp)[self.carbon]/ml.MASSES[1]
                d = xp.sqrt(((q[self.wp[:, 0]]-q[self.wp[:, 1]])**2).sum(-1)+1e-18)
                return super().graph(p, q, xp) + alpha*.5*K_WALL*ml.KCAL*xp.sum(xp.maximum(self.dmin-d, 0.)**2)
        ml.MolecularModel = Model
    elif variant in ("noangle", "dist13"):
        class Model(Base):
            def __init__(self, config, z, reference, velocity_scale, feature_stats=None, masses=None):
                super().__init__(config, z, reference, velocity_scale, feature_stats, masses)
                if variant == "dist13":
                    t = np.unique(np.sort(self.angle_triplets[:, [0, 2]], 1), axis=0).astype(np.int32)
                    self.nb_left, self.nb_right = np.r_[self.nb_left, t[:, 0]], np.r_[self.nb_right, t[:, 1]]
            def angle_energy(self, p, q, xp):
                return 0.*p["angle"][0][0][0, 0]
        ml.MolecularModel = Model
        if variant == "dist13":  # input statistics of the pair term over the pairs it now reads
            old = ml.geometry_stats
            def stats(frames, z, reference):
                s = old(frames, z, reference); _, _, t, i, j = ml.covalent_graph(z, reference); t = np.unique(np.sort(t[:, [0, 2]], 1), axis=0)
                i, j = np.r_[i, t[:, 0]], np.r_[j, t[:, 1]]; d = np.linalg.norm(frames[:, i]-frames[:, j], axis=-1)
                s["nonbonded"] = ml.mean_spread(d[d < ml.NONBONDED_CUTOFF]); return s
            ml.geometry_stats = stats
    elif variant.startswith("stride"):
        w = int(variant[6:]); rs, vs = ml.random_starts, ml.velocity_scales
        ml.random_starts = lambda rng, q, k, n, margin=1: rs(rng, q, max(k, w), n, margin*w)
        ml.velocity_scales = lambda q, z, dt, *a, **k: vs(q[::w], z, dt*w, *a, **k)
        def windows(q, s, k, dt, stencil=2):
            assert stencil == 4; k = max(k, w); v = (q[s-2*w]-8*q[s-w]+8*q[s+w]-q[s+2*w])/(12*dt*w)
            return q[s].astype(float), v.astype(float), q[s[:, None]+np.arange(1, k+1)].astype(float)
        ml.windows = windows
        def loss_fn(model, dt, k, baseline=None):
            jax, jnp = ml.jax, ml.jnp; k = max(k, w); ix = np.arange(w-1, k, w)  # only frames that would have been stored
            def loss(p, q, v, target):
                pred = jax.vmap(lambda r, u: model.rollout(p, r, u, dt, k)[0])(q, v)
                e = jnp.sum((pred[:, ix]-target[:, ix])**2, axis=-1); raw = jnp.mean(e)
                return (raw if baseline is None else jnp.mean(jnp.mean(e, axis=(0, 2))/jnp.asarray(np.asarray(baseline)[ix]))), raw
            return loss
        ml.loss_fn = loss_fn
    elif variant == "extfield":
        lay = ml.layout
        ml.layout = lambda c, n: {**lay(c, n), "extfield": [7, c.width, c.width, 1]}  # last, so the other initial weights are those of the reference seeds
        ml.ZERO_INIT_HEADS = tuple(ml.ZERO_INIT_HEADS)+("extfield",)
        class Model(Base):
            def graph(self, p, q, xp):
                return super().graph(p, q, xp) + ml.KCAL*xp.sum(ml.net(p["extfield"], xp.concatenate((q, xp.asarray(self.types)), axis=-1), xp))
        ml.MolecularModel = Model
    elif variant not in ("forces", "long", "base"):
        raise ValueError(variant)
    return ml
