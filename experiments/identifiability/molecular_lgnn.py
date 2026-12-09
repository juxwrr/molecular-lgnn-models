# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "jax>=0.4.38", "optax>=0.2.4"]
# ///
"""Four molecular dynamics models for the coupling study (Kaggle copy).

This copy adds --precision float32 and resumable runs (--resume) for cloud
sessions with time limits. The parent folder keeps the original float64 code.

Examples (uv run manages dependencies, or install numpy, jax and optax):
  uv run molecular_lgnn.py smoke
  uv run molecular_lgnn.py inspect --atoms 21
  uv run molecular_lgnn.py audit md17_ethanol.npz --family MD17
  uv run molecular_lgnn.py train md17_ethanol.npz runs/ethanol-M3-0 --model M3 --family MD17
  uv run molecular_lgnn.py evaluate md17_ethanol.npz runs/ethanol-M3-0

train creates one independent run directory, records settings/metrics and saves
best-validation weights. Repeat with --seed 0 through 9 for the main comparison.
Pass --known-t, --noise, --train-frames, --rounds 0, or --drag for the plan's
variants. Use --help after each command. Use original temporally ordered data.

Design sources:
  M3 processor and bond energy heads: M3RG-IITD/LGNN, src/graph.py, GNNet and cal_graph,
  https://github.com/M3RG-IITD/LGNN/blob/ef932dbf3c9dcab8bb5ca4483e764ab158a8beac/src/graph.py
  Bhattoo, Ranu & Krishnan, Fig. 2 and Sec. 2.2.3-2.2.6,
  https://doi.org/10.1088/2632-2153/acb03e (preprint arXiv:2209.01476).
  Bond-angle motivation: directional message passing, https://arxiv.org/abs/2003.03123.
  Cranmer et al., https://arxiv.org/abs/2003.04630 (Euler-Lagrange dynamics).
  Sanchez-Gonzalez et al., https://proceedings.mlr.press/v119/sanchez-gonzalez20a.html
  (M6 encoder, residual processor, and acceleration decoder).
  Dataset downloads and provenance: https://www.sgdml.org/#datasets

Molecular adaptations include four atom types, three shared-weight rounds,
position-window supervision, and a species-only external energy for an isolated
molecule. The kinetic head learns a residual around a quadratic kinetic energy
using species and scaled squared speed. M3 sums the directed-bond contributions
and one energy per unordered pair of bonds meeting at a center atom. M6 uses a
smooth 5 A cutoff with all pairs as candidates at each integration stage.
M6 uses the shared study state (one velocity vector per atom), non-affine
LayerNorm, and the study's rollout integrator. The optional --drag flag
uses the earlier plan's linear Rayleigh drag. It is off in the main runs.

States and L are in angstrom, fs and amu. Network potential heads output
kcal/mol before conversion. M1/M2 start from a unit-mass quadratic plus a
small, unrestricted learned residual to allow Cholesky at initialization.
Every force and mass derivative is taken with respect to physical inputs.

Accuracy revision (Nov 2026, R1-R9 in the research plan). New runs default to:
  R1/R2/R6 scaled_heads: learnable mass factor on each learned kinetic
     energy (every atom still starts at 1 amu), separate M1 kinetic/potential
     readouts, and zero-initialized energy heads. --legacy-heads turns it off.
  R5 feature_norm: M3 bond lengths and cosines standardized by species type
     with training-position statistics. --no-feature-norm turns it off.
  R9 nonbonded: M3 pair energy over non-bonded pairs (3+ bonds apart) within
     5 A. --no-nonbonded restores the covalent-only M3.
  R3 per-step loss normalized by the ballistic baseline (--raw-loss to undo),
  R4 early stopping only in the K=16 stage, R7 EMA weights (--ema 0 to undo),
  R8 fourth-order central-difference velocities (--velocity-stencil 2 to undo).
  R10 convex_kinetic: M2/M3 kinetic residuals are input-convex in velocity, so
     their learned mass matrices stay positive definite (D1(a)). M1 stays
     unconstrained. --no-convex-kinetic turns it off.
Runs saved before the revision load with their original behavior.
"""
import argparse
import contextlib
from dataclasses import asdict, dataclass
import hashlib
from itertools import combinations, product
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np

Z_VALUES = np.array([1, 6, 7, 8])
MASSES = np.array([1.008, 12.011, 14.007, 15.999])
RADII = np.array([0.31, 0.76, 0.71, 0.66])  # single-bond covalent radii, A
KCAL = 4.184e-4  # (amu A^2/fs^2) per kcal/mol
MODELS = ("M1", "M2", "M3", "M6")
LGNN_GRAPH_VERSION = 3
# Output layers zeroed under scaled_heads (R6). Mass heads give log mass 0 = 1 amu.
ZERO_INIT_HEADS = ("plain", "plain_mass", "atomic_potential", "atomic_kinetic", "atomic_mass",
                   "global", "local", "pair", "kinetic", "kin_mass", "nonbonded")
CONVEX_HEADS = ("kinetic", "atomic_kinetic")  # R10: input-convex kinetic residuals
NONBONDED_CUTOFF = 5.  # A
MIN_SPREAD = 1e-2  # floor for standardization spreads (A for lengths, unitless for cosines)


def enable_jax(precision=None):
    """float64 is the study default. float32 (--precision float32, or the
    LGNN_PRECISION environment variable) is for TPUs and consumer GPUs with slow
    or missing float64; validate it against float64 runs before mixing results."""
    global jax, jnp, optax, jsp
    import os
    precision = precision or os.environ.get("LGNN_PRECISION","float64")
    if precision not in ("float32","float64"):
        raise ValueError("Precision must be float32 or float64.")
    import jax
    jax.config.update("jax_enable_x64", precision=="float64")
    if precision=="float32":
        # TPUs default to one bfloat16 pass for float32 matrix products (about 3
        # significant digits), too coarse for Hessians and the mass-matrix solve.
        jax.config.update("jax_default_matmul_precision","highest")
    import jax.numpy as jnp
    import jax.scipy as jsp
    import optax
    return precision


@dataclass(frozen=True)
class Config:
    model: str
    width: int
    depth: int = 4
    rounds: int = 3
    known_t: bool = False
    drag: bool = False
    ridge: float = 1e-4
    radial_basis: bool = False
    graph_version: int = LGNN_GRAPH_VERSION
    # Revision options. Defaults reproduce runs saved before the revision;
    # the train command turns them on unless a --legacy/--no flag is given.
    scaled_heads: bool = False
    feature_norm: bool = False
    nonbonded: bool = False
    convex_kinetic: bool = False
    # Identifiability tests (Dec 2026): "atom" learns one mass factor per atom instead of
    # one per species, so isotopes sharing a species label can get different masses.
    mass_head: str = "species"

    def __post_init__(self):
        if self.mass_head not in ("species", "atom"):
            raise ValueError("mass_head must be 'species' or 'atom'.")
        if self.mass_head == "atom" and (self.model != "M3" or not self.scaled_heads or self.known_t):
            raise ValueError("A per-atom mass head needs M3 with a learned kinetic energy.")
        if self.model not in MODELS:
            raise ValueError(f"Unsupported model {self.model}; active models are {', '.join(MODELS)}")
        if self.model == "M3" and self.graph_version != LGNN_GRAPH_VERSION:
            raise ValueError("This M3 checkpoint requires the earlier distance-only model code.")


def species(z):
    if np.ndim(z) != 1 or not np.isin(z, Z_VALUES).all():
        raise ValueError("Expected one fixed H/C/N/O atomic-number vector.")
    return np.searchsorted(Z_VALUES, z)


def layout(c, atoms):
    """Widths of each independently parameterized MLP."""
    w = c.width
    learned_mass = c.scaled_heads and not c.known_t
    if c.model == "M1":
        # R1: two linear readouts of the same MLP (kinetic residual, potential).
        layers = {"plain": [3 * atoms * (1 if c.known_t else 2)] + [w]*c.depth
                  + [2 if learned_mass else 1]}
        if learned_mass:
            # R2: one log mass per atom; M1 has no species input.
            layers["plain_mass"] = [1, atoms]
        return layers
    if c.model == "M2":
        layers = {"atomic_potential": [7] + [w]*c.depth + [1]}
        if not c.known_t:
            layers["atomic_kinetic"] = [7] + [w]*c.depth + [1]
        if learned_mass:
            layers["atomic_mass"] = [4, 1]
        return layers
    distance_dim = 16 if c.radial_basis else 1
    if c.model == "M6":
        layers = {"gns_node": [7, w, w, w], "gns_edge": [3+distance_dim, w, w, w],
                  "direct": [w, w, w, 3]}
        for i in range(c.rounds):
            layers[f"gns_message{i}"] = [3*w, w, w, w]
            layers[f"gns_update{i}"] = [2*w, w, w, w]
        return layers
    layers = {"node": [4, w], "edge": [distance_dim, w, w]}
    if c.rounds:
        layers["message"] = [2*w, w, w]
        layers["endpoints"] = [w, w, w]
    for head in ("global", "local", "pair"):
        layers[head] = [w] + [w]*max(1,c.depth-1) + [1]
    if not c.known_t:
        layers["kin_type"] = [4, w]
        layers["kinetic"] = [w+1] + [w]*max(1,c.depth-1) + [1]
    if learned_mass:
        layers["kin_mass"] = [atoms if c.mass_head == "atom" else 4, 1]
    # Cosine, two symmetric leg lengths, and three four-species features.
    layers["angle"] = [15, w, w, 1]
    if c.nonbonded:
        # Distance plus two symmetric four-species features.
        layers["nonbonded"] = [9, w, w, 1]
    return layers


def count(c, n):
    return sum((a+1)*b for shape in layout(c,n).values()
               for a,b in zip(shape,shape[1:])) + (4 if c.drag else 0)


def matched_config(model, n, width=None, *, target_parameters=None, **kw):
    kw.setdefault("rounds",10 if model=="M6" else 3)
    if width is None:
        # The research default is the 21-atom plain LNN with width 512.
        target = target_parameters if target_parameters is not None else count(Config("M1",512),21)
        width = min(range(8,1025), key=lambda w: abs(count(Config(model,w,**kw),n)-target))
    return Config(model,width,**kw)


def initialize(c, atoms, seed):
    rng = np.random.default_rng(seed)
    p = {}
    for name,shape in layout(c,atoms).items():
        layers = []
        for a,b in zip(shape,shape[1:]):
            lim = math.sqrt(6/(a+b))
            layers.append((rng.uniform(-lim,lim,(a,b)).astype(np.float32),
                           np.zeros(b,np.float32)))
        p[name] = layers
        if name in ("message", "endpoints"):
            # Keep the shared residual processor close to identity at startup.
            layers[-1][0][:] *= .1
        if name == "angle":
            # Start from the bond network and learn the angular energy residual.
            layers[-1][0].fill(0)
        if c.scaled_heads and name in ZERO_INIT_HEADS:
            # R6: start every Lagrangian model as free unit-mass particles.
            layers[-1][0].fill(0)
        if c.convex_kinetic and name in CONVEX_HEADS:
            # R10: non-negative weights are softplus(raw)/fan_in; -8 gives ~0 output.
            layers[-1][0].fill(-8.)
    if c.drag:
        p["log_drag"] = np.full(4,-8.,np.float32)
    return p


def squareplus(x, xp):
    return .5*(x + xp.sqrt(x*x + 4.))


def net(layers, x, xp, activate=False, activation=squareplus):
    for i,(weight,bias) in enumerate(layers):
        x = x @ weight + bias
        if i+1 < len(layers) or activate:
            x = activation(x,xp)
    return x


def convex_net(layers, x, xp, monotone=None):
    """R10: input-convex MLP (Amos, Xu & Kolter 2017) with squareplus activations.

    Layers after the first use non-negative weights softplus(raw)/fan_in, and
    squareplus is convex and non-decreasing, so the output is convex in every
    input that enters the first layer affinely. First-layer rows flagged in the
    boolean column `monotone` are also non-negative, so the output is
    non-decreasing in those inputs.
    """
    positive = lambda w: xp.logaddexp(0.,w)/w.shape[0]
    for i,(weight,bias) in enumerate(layers):
        if i > 0:
            weight = positive(weight)
        elif monotone is not None:
            weight = xp.where(monotone,positive(weight),weight)
        x = x @ weight + bias
        if i+1 < len(layers):
            x = squareplus(x,xp)
    return x


def covalent_graph(z, reference):
    """Bonds from one frame, the bond angles they form, and the remaining pairs.

    Non-bonded pairs exclude 1-2 and 1-3 neighbors (angles cover those), as in
    classical force fields; 1-4 distances carry the torsional dependence.
    """
    s = species(z)
    left,right = np.triu_indices(len(z),1)
    dist = np.linalg.norm(reference[left]-reference[right],axis=1)
    bonded = dist < 1.2*(RADII[s[left]]+RADII[s[right]])
    neighbors = [set() for _ in z]
    for a, b in zip(left[bonded], right[bonded]):
        neighbors[a].add(b)
        neighbors[b].add(a)
    triplets = [(a, center, b) for center, adjacent in enumerate(neighbors)
                for a, b in combinations(sorted(adjacent), 2)]
    near = [neighbors[a] | {c for b in neighbors[a] for c in neighbors[b]} for a in range(len(z))]
    far = np.array([b not in near[a] for a, b in zip(left, right)], dtype=bool)
    return (left[bonded], right[bonded], np.asarray(triplets, dtype=np.int32).reshape(-1, 3),
            left[far].astype(np.int32), right[far].astype(np.int32))


def bond_key(za, zb):
    return "-".join(str(int(x)) for x in sorted((za, zb)))


def angle_key(za, zc, zb):
    a, b = sorted((int(za), int(zb)))
    return f"{a}-{int(zc)}-{b}"


def mean_spread(values):
    values = np.asarray(values, dtype=np.float64)
    return [float(values.mean()), float(max(values.std(), MIN_SPREAD))]


def geometry_stats(frames, z, reference):
    """R5: per-type means and spreads of M3's inputs from training positions only."""
    left, right, triplets, nb_left, nb_right = covalent_graph(z, reference)
    frames = np.asarray(frames, dtype=np.float64)
    if frames.ndim == 2:
        frames = frames[None]
    stats = {"bond": {}, "angle": {}}
    lengths = np.linalg.norm(frames[:, left] - frames[:, right], axis=-1)
    for key in sorted({bond_key(z[a], z[b]) for a, b in zip(left, right)}):
        cols = [i for i, (a, b) in enumerate(zip(left, right)) if bond_key(z[a], z[b]) == key]
        stats["bond"][key] = mean_spread(lengths[:, cols])
    stats["bond_default"] = mean_spread(lengths) if lengths.size else [1.2, .1]
    if len(triplets):
        a, c, b = triplets.T
        u = frames[:, a] - frames[:, c]
        v = frames[:, b] - frames[:, c]
        cosine = np.sum(u*v, axis=-1) / (np.linalg.norm(u, axis=-1)*np.linalg.norm(v, axis=-1))
        keys = [angle_key(z[i], z[j], z[k]) for i, j, k in triplets]
        for key in sorted(set(keys)):
            stats["angle"][key] = mean_spread(cosine[:, [i for i, x in enumerate(keys) if x == key]])
        stats["angle_default"] = mean_spread(cosine)
    else:
        stats["angle_default"] = [-.3, .2]
    if len(nb_left):
        d = np.linalg.norm(frames[:, nb_left] - frames[:, nb_right], axis=-1)
        d = d[d < NONBONDED_CUTOFF]
        stats["nonbonded"] = mean_spread(d) if d.size else [3., 1.]
    else:
        stats["nonbonded"] = [3., 1.]
    return stats


class MolecularModel:
    def __init__(self, config, z, reference, velocity_scale, feature_stats=None, masses=None):
        self.c = config
        self.s = species(z)
        self.types = np.eye(4,dtype=np.float32)[self.s]
        # True masses (used only by --known-t, the GNS force readout and evaluation):
        # standard element masses, or the archive's per-atom masses for isotopes.
        self.mass = MASSES[self.s] if masses is None else np.asarray(masses,dtype=np.float64)
        # Input of the learned mass head: the species one-hot, or one row per atom.
        self.mass_input = np.eye(len(z),dtype=np.float32) if config.mass_head=="atom" else self.types
        self.scale = np.asarray(velocity_scale)[self.s]
        left,right = np.triu_indices(len(z),1)
        if config.model == "M3":
            left, right, self.angle_triplets, self.nb_left, self.nb_right = covalent_graph(z, reference)
        self.src = np.r_[left,right].astype(np.int32)
        self.dst = np.r_[right,left].astype(np.int32)
        if config.model == "M3" and config.feature_norm:
            if feature_stats is None:
                raise ValueError("feature_norm needs geometry statistics from the training run.")
            def lookup(table, key, default):
                return feature_stats[table].get(key, feature_stats[default])
            edge = np.array([lookup("bond", bond_key(z[a], z[b]), "bond_default")
                             for a, b in zip(self.src, self.dst)]).reshape(-1, 2)
            self.edge_norm = edge[:, :1], edge[:, 1:]
            a, c, b = self.angle_triplets.T
            leg_u = np.array([lookup("bond", bond_key(z[i], z[j]), "bond_default")
                              for i, j in zip(a, c)]).reshape(-1, 2)
            leg_v = np.array([lookup("bond", bond_key(z[i], z[j]), "bond_default")
                              for i, j in zip(b, c)]).reshape(-1, 2)
            cos = np.array([lookup("angle", angle_key(z[i], z[j], z[k]), "angle_default")
                            for i, j, k in self.angle_triplets]).reshape(-1, 2)
            self.angle_norm = leg_u[:, :1], leg_u[:, 1:], leg_v[:, :1], leg_v[:, 1:], cos[:, :1], cos[:, 1:]
            self.nonbonded_norm = tuple(feature_stats["nonbonded"])

    @staticmethod
    def aggregate(values, dst, n, xp):
        if xp is np:
            out = np.zeros((n,values.shape[-1]),dtype=values.dtype)
            np.add.at(out,dst,values)
            return out
        return jax.ops.segment_sum(values,dst,num_segments=n)

    def graph_features(self,q,xp):
        src,dst = self.src,self.dst
        delta = q[src]-q[dst]
        d = xp.sqrt(xp.sum(delta**2,axis=1,keepdims=True) + 1e-18)
        cutoff = self.c.model == "M6"
        gate = xp.where(d<5.,0.5*(1+xp.cos(xp.pi*d/5.)),0.) if cutoff else xp.ones_like(d)
        if not self.c.radial_basis:
            return delta,d,gate,d/5.
        # Wide outer bins retain a distance signal for the full graph.
        centers = xp.asarray([0.,.5,1.,1.5,2.,2.5,3.,3.5,4.,4.5,5.,6.,8.,12.,20.,40.])
        widths = xp.concatenate((centers[1:]-centers[:-1],centers[-1:]-centers[-2:-1]))
        return delta,d,gate,xp.exp(-0.5*((d-centers)/widths)**2)

    def angle_energy(self, p, q, xp):
        left, center, right = self.angle_triplets.T
        u = q[left] - q[center]
        v = q[right] - q[center]
        du = xp.sqrt(xp.sum(u*u, axis=-1, keepdims=True) + 1e-18)
        dv = xp.sqrt(xp.sum(v*v, axis=-1, keepdims=True) + 1e-18)
        cosine = xp.sum(u*v, axis=-1, keepdims=True) / (du*dv)
        if self.c.feature_norm:
            # R5: standardized legs and cosine; types make the swap symmetric.
            mu_u, sd_u, mu_v, sd_v, mu_c, sd_c = self.angle_norm
            du, dv = (du-mu_u)/sd_u, (dv-mu_v)/sd_v
            cosine = (cosine-mu_c)/sd_c
        types = xp.asarray(self.types)
        features = xp.concatenate((cosine, du+dv, du*dv, types[center],
                                   types[left]+types[right], types[left]*types[right]), axis=-1)
        return xp.sum(net(p["angle"], features, xp))

    def nonbonded_energy(self, p, q, xp):
        """R9: smooth distance-only pair energy for atoms three or more bonds apart."""
        i, j = self.nb_left, self.nb_right
        if len(i) == 0:
            return 0.
        delta = q[i] - q[j]
        d = xp.sqrt(xp.sum(delta*delta, axis=-1, keepdims=True) + 1e-18)
        inside = d < NONBONDED_CUTOFF
        gate = xp.where(inside, .5*(1+xp.cos(xp.pi*xp.minimum(d, NONBONDED_CUTOFF)/NONBONDED_CUTOFF)), 0.)
        mu, sd = self.nonbonded_norm if self.c.feature_norm else (0., NONBONDED_CUTOFF)
        types = xp.asarray(self.types)
        features = xp.concatenate(((d-mu)/sd, types[i]+types[j], types[i]*types[j]), axis=-1)
        return xp.sum(gate*net(p["nonbonded"], features, xp))

    def graph(self,p,q,xp):
        src,dst = self.src,self.dst
        _,distance,gate,features = self.graph_features(q,xp)
        node_initial = net(p["node"],xp.asarray(self.types),xp)
        nodes = node_initial
        if self.c.radial_basis:
            edge_input = features
        elif self.c.feature_norm:
            edge_input = (distance-self.edge_norm[0])/self.edge_norm[1]
        else:
            edge_input = distance
        edges = net(p["edge"],edge_input,xp)
        for _ in range(self.c.rounds):
            inputs = xp.concatenate((nodes[dst],edges),axis=-1)
            messages = net(p["message"],inputs,xp)
            nodes = nodes + self.aggregate(gate*messages,dst,len(self.s),xp)
            # Distances and endpoint products are symmetric, so reverse edges
            # have identical states, including at the final upstream averaging.
            edges = edges + net(p["endpoints"],nodes[src]*nodes[dst],xp)
        pair = xp.sum(gate*net(p["pair"],edges,xp))
        local = xp.sum(net(p["local"],nodes,xp))
        external = xp.sum(net(p["global"],node_initial,xp))
        energy = pair + local + external + self.angle_energy(p,q,xp)
        if self.c.nonbonded:
            energy = energy + self.nonbonded_energy(p,q,xp)
        return KCAL*energy

    def direct_acceleration(self,p,q,v,xp):
        src,dst = self.src,self.dst
        delta,_,gate,edge_features = self.graph_features(q,xp)

        def mlp(name,x):
            return net(p[name],x,xp,activation=lambda y,backend:backend.maximum(y,0.))

        def normalized(name,x):
            y = mlp(name,x)
            y = y-y.mean(axis=-1,keepdims=True)
            return y / xp.sqrt(xp.mean(y*y,axis=-1,keepdims=True)+1e-5)

        h = normalized("gns_node",xp.concatenate((self.types,v/self.scale[:,None]),axis=-1))
        e = normalized("gns_edge",xp.concatenate((delta/5.,edge_features),axis=-1))
        for i in range(self.c.rounds):
            edge_update = normalized(f"gns_message{i}",xp.concatenate((h[src],h[dst],e),axis=-1))
            aggregated = self.aggregate(gate*edge_update,dst,len(self.s),xp)
            node_update = normalized(f"gns_update{i}",xp.concatenate((h,aggregated),axis=-1))
            e = e+edge_update
            h = h+node_update
        return .001*mlp("direct",h)

    def atom_l(self,p,q,v,t,scale,mass,xp):
        potential = KCAL*net(p["atomic_potential"],xp.concatenate((q,t),axis=-1),xp)[...,0]
        if self.c.known_t:
            return .5*mass*xp.sum(v*v,axis=-1) - potential
        x = xp.concatenate((v/scale[...,None],t),axis=-1)
        v2 = xp.sum(v*v,axis=-1)
        if self.c.convex_kinetic:
            # R10: convex in v (first layer affine in v), so the mass block stays positive definite.
            residual = convex_net(p["atomic_kinetic"],x,xp)[...,0]
        else:
            residual = net(p["atomic_kinetic"],x,xp)[...,0]
        kinetic = self.base_mass(p,"atomic_mass",t,xp)*(.5*v2 + .01*scale**2*residual)
        return kinetic - potential

    def base_mass(self,p,head,t,xp):
        """R2: learned per-species mass factor; 1 amu for every atom at initialization.

        It multiplies the whole kinetic term, residual included. The overall scale
        of L is a free gauge; with an additive residual the optimizer shrank every
        mass ~13x, the fixed-size residual then dominated and the mass blocks went
        indefinite. As a factor, the residual keeps its legacy relative weight.
        """
        if not self.c.scaled_heads:
            return 1.
        return xp.exp(net(p[head],t,xp)[...,0])

    def kinetic(self,p,v,t,scale,mass,xp,mass_input=None):
        v2 = xp.sum(v*v,axis=-1)
        if self.c.known_t:
            return .5*mass*v2
        embedding = net(p["kin_type"],t,xp)
        inputs = xp.concatenate((embedding,(v2/scale**2)[...,None]),axis=-1)
        if self.c.convex_kinetic:
            # R10: convex and non-decreasing in |v|^2/s^2, hence convex in v, so each
            # 3x3 mass block is at least the learned mass factor times the identity.
            monotone = np.arange(inputs.shape[-1])[:,None] == inputs.shape[-1]-1
            residual = convex_net(p["kinetic"],inputs,xp,monotone)[...,0]
        else:
            residual = net(p["kinetic"],inputs,xp)[...,0]
        mass_input = t if mass_input is None else mass_input
        return self.base_mass(p,"kin_mass",mass_input,xp)*(.5*v2 + .01*scale**2*residual)

    def lagrangian(self,p,q,v,xp):
        c = self.c
        if c.model == "M1":
            softplus = lambda x,backend:backend.logaddexp(0.,x)
            if c.known_t:
                return .5*xp.sum(self.mass[:,None]*v*v) - KCAL*net(
                    p["plain"],q.ravel(),xp,activation=softplus)[0]
            if not c.scaled_heads:
                x = xp.concatenate((q.ravel(),(v/self.scale[:,None]).ravel()))
                out = net(p["plain"],x,xp,activation=softplus)
                return .5*xp.sum(v*v) + .01*np.mean(self.scale**2)*out[0]
            # R1: one shared velocity scale, so the residual's mass-matrix weight is
            # 0.01 per unit curvature for every atom, as in M2/M3. Per-species scaling
            # weighted heavy atoms ~(s_mean/s_i)^2 = 10-40x more and made the learned
            # mass matrix indefinite once M1 learned forces. A linear input rescaling
            # is absorbed by the first layer, so M1's function class is unchanged.
            shared = np.sqrt(np.mean(self.scale**2))
            x = xp.concatenate((q.ravel(),(v/shared).ravel()))
            out = net(p["plain"],x,xp,activation=softplus)
            # Same MLP, kinetic residual and potential (kcal/mol) as two readouts.
            # R2: per-atom log masses, all zero (1 amu) at initialization. The dense
            # residual is scaled by their geometric mean so it follows the mass gauge.
            log_mass = net(p["plain_mass"],xp.ones(1),xp)
            mass = xp.exp(log_mass)
            return (.5*xp.sum(mass[:,None]*v*v) + xp.exp(xp.mean(log_mass))*.01*shared**2*out[0]
                    - KCAL*out[1])
        if c.model == "M2":
            return xp.sum(self.atom_l(p,q,v,self.types,self.scale,self.mass,xp))
        if c.model == "M6":
            raise ValueError("M6 predicts acceleration directly.")
        return (xp.sum(self.kinetic(p,v,self.types,self.scale,self.mass,xp,self.mass_input))
                - self.graph(p,q,xp))

    def mass_matrix(self,p,q,v):
        if self.c.known_t:
            return jnp.asarray(self.mass[:,None,None]*np.eye(3))
        if self.c.model == "M1":
            return jax.hessian(lambda w:self.lagrangian(p,q,w.reshape(v.shape),jnp))(v.ravel())
        if self.c.model == "M2":
            fn = lambda r,w,t,s,m:self.atom_l(p,r,w,t,s,m,jnp)
            return jax.vmap(jax.hessian(fn,1))(q,v,self.types,self.scale,self.mass)
        fn = lambda w,t,s,m,u:self.kinetic(p,w,t,s,m,jnp,u)
        return jax.vmap(jax.hessian(fn))(v,self.types,self.scale,self.mass,self.mass_input)

    def acceleration(self,p,q,v):
        c = self.c
        drag = jnp.zeros_like(v)
        if c.drag:
            drag = -jax.nn.softplus(p["log_drag"][self.s])[:,None]*v
        if c.model == "M6":
            return self.direct_acceleration(p,q,v,jnp)
        if c.model in ("M1","M2"):
            L = lambda r,w:self.lagrangian(p,r,w,jnp)
            rhs = jax.grad(L,0)(q,v) + drag
            if not c.known_t:
                _,mixed = jax.jvp(lambda r:jax.grad(L,1)(r,v),(q,),(v,))
                rhs = rhs - mixed
        else:
            rhs = -jax.grad(lambda r:self.graph(p,r,jnp))(q) + drag
        if c.known_t:
            return rhs/self.mass[:,None]
        H = self.mass_matrix(p,q,v)
        force = rhs.ravel() if c.model == "M1" else rhs
        H = H.astype(jnp.float64) + c.ridge*jnp.eye(H.shape[-1])
        def solve(matrix, vector):
            chol = jnp.linalg.cholesky(matrix)
            return jsp.linalg.cho_solve((chol,True),vector)
        acc = solve(H,force) if c.model == "M1" else jax.vmap(solve)(H,force)
        return acc.reshape(q.shape).astype(q.dtype)

    def rollout(self,p,q,v,dt,horizon):
        acc = lambda r,w:self.acceleration(p,r,w)
        def step(state,_):
            r,w = state
            a1 = acc(r,w)
            if self.c.known_t and not self.c.drag:
                half = w+.5*dt*a1
                rn = r+dt*half
                wn = half+.5*dt*acc(rn,half)
            else:
                v2 = w+.5*dt*a1
                a2 = acc(r+.5*dt*w,v2)
                v3 = w+.5*dt*a2
                a3 = acc(r+.5*dt*v2,v3)
                v4 = w+dt*a3
                a4 = acc(r+dt*v3,v4)
                rn = r+dt/6*(w+2*v2+2*v3+v4)
                wn = w+dt/6*(a1+2*a2+2*a3+a4)
            return (rn,wn),(rn,wn)
        if horizon >= 16:
            step = jax.checkpoint(step)
        return jax.lax.scan(step,(q,v),None,length=horizon)[1]


def bounds(n,gap):
    usable = n-2*gap
    ntrain,nval = int(.7*usable),int(.1*usable)
    if gap < 0 or min(ntrain,nval,usable-ntrain-nval)<19:
        raise ValueError("Trajectory too short for disjoint K=16 windows and both gaps.")
    val = ntrain+gap
    return ((0,ntrain),(val,val+nval),(val+nval+gap,n))


def center(q,z,m=None):
    m = MASSES[species(z)] if m is None else np.asarray(m,dtype=np.float64)
    return q - (q*m[:,None]).sum(axis=-2,keepdims=True)/m.sum()


def file_masses(path, z):
    """True per-atom masses: the archive's `m` (synthetic isotope trajectories, where
    deuterium keeps atomic number 1) or else the standard element masses."""
    with np.load(path,allow_pickle=False) as data:
        if "m" not in data.files:
            return MASSES[species(z)]
        m = np.asarray(data["m"],dtype=np.float64)
    if m.shape != (len(z),) or not np.all(np.isfinite(m) & (m>0)):
        raise ValueError("Archive masses m must be one positive value per atom.")
    return m


def load_positions(path):
    with np.load(path,allow_pickle=False) as data:
        q,z = data["R"],data["z"]
    if q.ndim != 3 or q.shape[-1]!=3 or q.dtype.kind != "f":
        raise ValueError("Expected floating point R with shape (frames,atoms,3).")
    if z.ndim == 2:
        if z.shape != q.shape[:2] or not np.all(z==z[0]):
            raise ValueError("Atom order or species changed across frames.")
        z = z[0]
    if q.shape[1]!=len(z) or not np.isfinite(q).all():
        raise ValueError("Invalid coordinate data.")
    species(z)
    return q,z


def displacement(q):
    starts = np.linspace(0,len(q)-2,min(8192,len(q)-1),dtype=int)
    motion = np.linalg.norm(q[starts+1]-q[starts],axis=-1).max(axis=-1)
    return float(np.median(motion))


def velocity_scales(q,z,dt,m=None,remove_com=True):
    # Isotropic component RMS after COM removal; fitted on clean training frames.
    sums = np.zeros(4)
    counts = np.zeros(4)
    ids = species(z)
    for start in range(1,len(q)-1,1024):
        stop = min(start+1024,len(q)-1)
        v = (q[start+1:stop+1]-q[start-1:stop-1])/(2*dt)
        if remove_com:
            v = center(v,z,m)
        for s in np.unique(ids):
            x = v[:,ids==s,:]
            sums[s] += np.sum(x*x,dtype=np.float64)
            counts[s] += x.size
    return np.sqrt(np.maximum(sums/np.maximum(1,counts),1e-12))


def windows(q, starts, k, dt, stencil=2):
    # q is a *single split*. Central difference needs stencil/2 extra frames on both sides.
    if stencil == 4:
        # R8: fourth-order central difference, error O(dt^4) instead of O(dt^2).
        v = (q[starts-2]-8*q[starts-1]+8*q[starts+1]-q[starts+2])/(12*dt)
    elif stencil == 2:
        v = (q[starts+1]-q[starts-1])/(2*dt)
    else:
        raise ValueError("Velocity stencil must be 2 or 4.")
    return (q[starts].astype(np.float64), v.astype(np.float64),
            q[starts[:,None]+np.arange(1,k+1)].astype(np.float64))


def random_starts(rng, q, k, n, margin=1):
    return rng.integers(margin,len(q)-max(k,margin),size=n)


def ballistic_baseline(q, dt, stencil, horizon=16, n=4096, seed=2741):
    """R3: per-step mean squared deviation from constant-velocity flight (A^2)."""
    starts = random_starts(np.random.default_rng(seed), q, horizon, n, stencil//2)
    q0, v0, target = windows(q, starts, horizon, dt, stencil)
    flight = q0[:,None] + dt*np.arange(1,horizon+1)[None,:,None,None]*v0[:,None]
    return np.mean(np.sum((target-flight)**2, axis=-1), axis=(0,2))


def random_rotation(rng):
    u,_,vt = np.linalg.svd(rng.standard_normal((3,3)))
    u[:,-1] *= np.linalg.det(u@vt)
    return u@vt


def timestep(args):
    dt = args.dt if args.dt is not None else (.5 if args.family=="MD17" else 1.)
    if not np.isfinite(dt) or dt<=0:
        raise ValueError("Frame spacing must be positive and finite.")
    return dt


def audit(args):
    q,z = load_positions(args.data)
    dt = timestep(args)
    train,_,_ = bounds(len(q),args.gap)
    q = q[slice(*train)]
    i = np.linspace(1,len(q)-2,min(8192,len(q)-2),dtype=int)
    v = (q[i+1]-q[i-1])/(2*dt)
    with np.load(args.data,allow_pickle=False) as data:
        E = data["E"].reshape(-1)[:len(q)]
        F = data["F"][:len(q)]
    if F.shape!=q.shape or E.shape!=(len(q),) or not np.isfinite(F[i]).all() or not np.isfinite(E[i]).all():
        raise ValueError("Invalid E or F array.")
    energy_rate = -(E[i+1]-E[i-1])/(2*dt)
    power = (F[i]*v).sum(axis=(1,2))
    ke = (.5*MASSES[species(z)][:,None]*v**2).sum(axis=(1,2))/KCAL
    total = E[i]+ke
    result = {"block":"train","atoms":len(z),"dt_fs":dt,
              "median_max_step_A":displacement(q),
              "work_rate_rmse_kcal_mol_fs":float(np.sqrt(np.mean((energy_rate-power)**2))),
              "work_rate_relative_rmse":float(np.linalg.norm(energy_rate-power)/max(np.linalg.norm(energy_rate),1e-15)),
              "total_energy_std_kcal_mol":float(np.std(total)),
              "total_energy_range_kcal_mol":float(np.ptp(total)),
              "total_energy_slope_kcal_mol_per_ps":float(np.polyfit(i*dt/1000,total,1)[0]),
              "atom_order":"fixed z; swaps between identical species require trajectory provenance"}
    print(json.dumps(result,indent=2))
    if result["median_max_step_A"]>.3:
        raise ValueError("Displacement exceeds the plan's ordering threshold.")


def save_weights(path,p):
    arrays = {}
    for name,value in p.items():
        if name=="log_drag":
            arrays[name] = np.asarray(value)
            continue
        for i,(w,b) in enumerate(value):
            arrays[f"{name}.{i}.w"] = np.asarray(w)
            arrays[f"{name}.{i}.b"] = np.asarray(b)
    tmp = path.with_suffix(".partial.npz")
    np.savez(tmp,**arrays)
    tmp.replace(path)


def load_weights(path,c,n):
    with np.load(path,allow_pickle=False) as f:
        p = {name:[(jnp.asarray(f[f"{name}.{i}.w"]),jnp.asarray(f[f"{name}.{i}.b"]))
                   for i in range(len(shape)-1)] for name,shape in layout(c,n).items()}
        if c.drag:
            p["log_drag"] = jnp.asarray(f["log_drag"])
    return p


def git_commit():
    try:
        return subprocess.check_output(["git","rev-parse","HEAD"],cwd=Path(__file__).parent,
                                       stderr=subprocess.DEVNULL,text=True).strip()
    except (OSError,subprocess.SubprocessError):
        return None


def write_json(path,data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)


class compile_turn:
    """Holds the file named by LGNN_COMPILE_LOCK while compiling, so runs sharing a
    machine compile one at a time. On the Kaggle TPU VM, two of three runs that
    compiled their K=2 step at the same moment were killed (exit -9, most likely out
    of host memory). Does nothing when the variable is unset or on Windows."""
    def __enter__(self):
        import os
        path = os.environ.get("LGNN_COMPILE_LOCK")
        try:
            import fcntl
        except ImportError:
            path = None
        self.handle = open(path,"a") if path else None
        if self.handle:
            fcntl.flock(self.handle,fcntl.LOCK_EX)
        return self

    def __exit__(self,*_):
        if self.handle:
            self.handle.close()  # closing the file releases the lock


def condition(model,p,q,v):
    if model.c.model=="M6":
        return None
    eig = jnp.linalg.eigvalsh(model.mass_matrix(p,q,v))
    return float(jnp.max(jnp.abs(eig))/jnp.min(jnp.abs(eig)))


def loss_fn(model,dt,k,baseline=None):
    """Returns (objective, raw MSE in A^2). With a baseline, each rollout step's
    error is divided by the ballistic error at that step (R3); 1.0 = force-free."""
    def loss(p,q,v,target):
        pred = jax.vmap(lambda r,w:model.rollout(p,r,w,dt,k)[0])(q,v)
        error = jnp.sum((pred-target)**2,axis=-1)
        raw = jnp.mean(error)
        if baseline is None:
            return raw,raw
        return jnp.mean(jnp.mean(error,axis=(0,2))/jnp.asarray(baseline[:k])),raw
    return loss


def tree_leaves_npz(path, trees):
    leaves = jax.tree_util.tree_leaves(trees)
    tmp = path.with_suffix(".partial.npz")
    np.savez(tmp,**{f"leaf{i:04}":np.asarray(x) for i,x in enumerate(leaves)})
    tmp.replace(path)


def tree_from_npz(path, like):
    with np.load(path,allow_pickle=False) as f:
        leaves = [jnp.asarray(f[f"leaf{i:04}"]) for i in range(len(f.files))]
    treedef = jax.tree_util.tree_structure(like)
    if treedef.num_leaves != len(leaves):
        raise ValueError(f"{path} does not match this run's model and optimizer.")
    return jax.tree_util.tree_unflatten(treedef,leaves)


def train(args):
    option = lambda name,default: getattr(args,name,default)
    precision = enable_jax(option("precision",None))
    rounds = args.rounds if args.rounds is not None else (10 if args.model=="M6" else 3)
    # Revision switches; getattr keeps older launchers that build a Namespace working.
    stencil = option("velocity_stencil",4)
    ema_decay = option("ema",.999)
    patience = option("patience",10000)
    ckw = dict(depth=args.depth,rounds=rounds,known_t=args.known_t,drag=args.drag,
               ridge=args.ridge,radial_basis=args.radial_basis,
               scaled_heads=args.model!="M6" and not option("legacy_heads",False),
               feature_norm=args.model=="M3" and not option("no_feature_norm",False)
                            and not args.radial_basis,
               nonbonded=args.model=="M3" and not option("no_nonbonded",False),
               convex_kinetic=args.model in ("M2","M3") and not args.known_t
                              and not option("no_convex_kinetic",False),
               mass_head=option("mass_head","species"))
    if args.model=="M6" and (args.known_t or args.drag):
        raise ValueError("M6 has no kinetic energy or Rayleigh head.")
    q,z = load_positions(args.data)
    m_true = file_masses(args.data,z)
    centering = option("centering","mass")
    split = bounds(len(q),args.gap)
    train_end = split[0][1]
    if args.train_frames is not None:
        if not 19 <= args.train_frames <= train_end:
            raise ValueError("--train-frames does not fit in the training block.")
        train_end = args.train_frames
    training = q[:train_end]
    if centering=="constant":
        # One fixed shift for every frame (the training block's mean position). It leaves
        # every acceleration, and so the momentum balance of the data, unchanged.
        offset = training.mean(axis=(0,1))
        shift = lambda x: x-offset
    elif centering=="mass":
        offset = None
        shift = lambda x: center(x,z,m_true)
    else:
        raise ValueError("--centering must be mass or constant.")
    val = shift(q[slice(*split[1])])
    if max(displacement(training),displacement(val))>.3:
        raise ValueError("Likely unordered frames. Run audit and verify trajectory provenance.")
    dt = timestep(args)
    scale = velocity_scales(training,z,dt,m_true,remove_com=centering=="mass")
    ref = shift(q[0])
    # Fix observation noise independently of model/init seed for paired comparisons.
    if args.noise:
        training = training.copy()
        noise_rng = np.random.default_rng(args.noise_seed)
        for start in range(0,len(training),1024):
            block = training[start:start+1024]
            block += noise_rng.normal(0,args.noise,size=block.shape)
    training = shift(training)
    del q
    c = matched_config(args.model,len(z),args.width,**ckw)
    sample = training[np.linspace(0,len(training)-1,min(4096,len(training)),dtype=int)]
    stats = geometry_stats(sample,z,ref) if c.feature_norm else None
    baseline = None if option("raw_loss",False) else ballistic_baseline(training,dt,stencil)
    model = MolecularModel(c,z,ref,scale,stats,m_true)
    p = jax.tree_util.tree_map(jnp.asarray,initialize(c,len(z),args.seed))
    ema = p
    steps = args.steps or (200000 if args.family=="MD17" else 100000)
    batch = args.batch or (32 if args.family=="MD17" else 8)
    warmup = min(1000,max(1,steps//10))
    schedule = optax.warmup_cosine_decay_schedule(0.,args.lr,warmup,max(warmup+1,steps),end_value=1e-5)
    optimizer = optax.chain(optax.clip_by_global_norm(1.),optax.adamw(schedule,weight_decay=1e-6))
    state = optimizer.init(p)
    rng = np.random.default_rng(args.seed)
    # Same validation windows for every model, variant and seed.
    margin = stencil//2
    val_starts = random_starts(np.random.default_rng(1207),val,16,args.val_windows,margin)
    raw_loss = loss_fn(model,dt,16)
    valid = jax.jit(lambda *a:raw_loss(*a)[1])
    def make_step(k):
        objective = loss_fn(model,dt,k,baseline)
        @jax.jit
        def update(params,os,average,count_,q0,v0,target):
            (loss,raw),g = jax.value_and_grad(objective,has_aux=True)(params,q0,v0,target)
            updates,os = optimizer.update(g,os,params)
            params = optax.apply_updates(params,updates)
            # R7: EMA with the usual warm-up so early averages are not stuck at init.
            decay = jnp.minimum(ema_decay,(1.+count_)/(10.+count_))
            average = jax.tree_util.tree_map(lambda a,x:decay*a+(1.-decay)*x,average,params)
            return params,os,average,loss,raw,optax.global_norm(g)
        return update
    updates = {k:make_step(k) for k in (1,2,4,8,16)}
    out = Path(args.out)
    checkpoint_every = option("checkpoint_every",1000)
    best,best_step = math.inf,0
    final_stage = None
    first_step,elapsed_before = 1,0.
    resuming = option("resume",False) and (out/"checkpoint.json").exists()
    if option("resume",False) and (out/"result.json").exists():
        print(f"{out} already finished: {(out/'result.json').read_text()}")
        return
    if resuming:
        # Resume after an interrupted session (e.g. a Kaggle time limit).
        old = json.loads((out/"config.json").read_text())
        if old["architecture"] != asdict(c) or old["steps"] != steps or old["batch"] != batch:
            raise ValueError("Checkpoint was written with different settings; use a new run directory.")
        saved = json.loads((out/"checkpoint.json").read_text())
        p,state,ema = tree_from_npz(out/"checkpoint.npz",(p,state,ema))
        rng.bit_generator.state = saved["rng"]
        best = saved["best"] if saved["best"] is not None else math.inf
        best_step,final_stage = saved["best_step"],saved["final_stage"]
        first_step,elapsed_before = saved["step"]+1,saved["elapsed_s"]
        lines = (out/"metrics.jsonl").read_text(encoding="utf-8").splitlines()
        kept = [x for x in lines if x and json.loads(x)["step"] < first_step]
        (out/"metrics.jsonl").write_text("".join(x+"\n" for x in kept),encoding="utf-8")
        print(f"Resuming {out} at step {first_step}",flush=True)
    else:
        out.mkdir(parents=True,exist_ok=False)
        cfg = {"architecture":asdict(c),"species":z.tolist(),"velocity_scales":scale.tolist(),
               "reference_A":ref.tolist(),"split":split,"train_end":train_end,"dt_fs":dt,
               "feature_stats":stats,"velocity_stencil":stencil,"ema":ema_decay,"precision":precision,
               "centering":centering,"offset_A":None if offset is None else offset.tolist(),
               "true_masses_amu":m_true.tolist(),
               "ballistic_baseline_A2":None if baseline is None else baseline.tolist(),
               "parameters":count(c,len(z)),"steps":steps,"batch":batch,"args":vars(args),
               "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "git_commit":git_commit(),"jax":jax.__version__,"device":str(jax.devices()[0])}
        write_json(out/"config.json",cfg)
    tracker = None
    if args.mlflow:
        import mlflow as tracker
        tracker.start_run(run_name=out.name)
        tracker.log_params(dict(asdict(c),seed=args.seed,dt=dt,parameters=count(c,len(z))))
    start_time = time.monotonic()-elapsed_before
    compiled = set()  # horizons (and the validation rollout) compiled so far
    status = "completed"
    step = first_step-1
    with (out/"metrics.jsonl").open("a",encoding="utf-8") as log:
        for step in range(first_step,steps+1):
            k = (1,2,4,8,16)[min(4,5*(step-1)//steps)]
            if k==16 and final_stage is None:
                final_stage = step
            starts = random_starts(rng,training,k,batch,margin)
            q0,v0,target = windows(training,starts,k,dt,stencil)
            if c.model=="M1":
                rot = random_rotation(rng)
                q0,v0,target = q0@rot,v0@rot,target@rot
            if c.model=="M6":
                # With a one-velocity state, the random walk has one velocity
                # increment. Integrate it once to perturb the seed position.
                increment = rng.normal(0.,3e-4,size=v0.shape)
                if centering=="mass":
                    increment = center(increment,z,m_true)
                q0,v0 = q0+dt*increment,v0+increment
            if k in compiled:
                result = updates[k](p,state,ema,float(step-1),q0,v0,target)
            else:
                with compile_turn():  # the first call compiles this horizon's step
                    began = time.monotonic()
                    result = jax.block_until_ready(updates[k](p,state,ema,float(step-1),q0,v0,target))
                print(f"Compiled the K={k} step at step {step} in {time.monotonic()-began:.0f} s",flush=True)
                compiled.add(k)
            p,state,ema,objective,loss,grad = result
            objective,loss,grad = float(objective),float(loss),float(grad)
            record = {"step":step,"K":k,"loss_A2":loss,"loss_normalized":objective,
                      "gradient_norm":grad,"elapsed_s":time.monotonic()-start_time}
            if not np.isfinite([objective,loss,grad]).all() or loss>1.:
                status = "failed_training"
            if step%1000==0 and status=="completed":
                record["hessian_condition"] = condition(model,ema,jnp.asarray(q0[0]),jnp.asarray(v0[0]))
                memory = jax.devices()[0].memory_stats() or {}
                record["peak_device_bytes"] = memory.get("peak_bytes_in_use")
            if (step%args.val_every==0 or step==steps) and status=="completed":
                sums = 0.
                with compile_turn() if "valid" not in compiled else contextlib.nullcontext():
                    for chunk in range(0,len(val_starts),batch):
                        ix = val_starts[chunk:chunk+batch]
                        sums += len(ix)*float(valid(ema,*windows(val,ix,16,dt,stencil)))
                compiled.add("valid")
                rmse = math.sqrt(sums/len(val_starts))
                record["validation_K16_rmse_A"] = rmse
                if not math.isfinite(rmse) or rmse>1.:
                    status = "failed_validation"
                elif rmse<best:
                    best,best_step = rmse,step
                    save_weights(out/"best.npz",ema)
                elif final_stage is not None and step-max(best_step,final_stage)>=patience:
                    # R4: patience runs only once the curriculum reaches K=16.
                    status = "early_stopped"
            record["nonfinite"] = any(isinstance(x,float) and not math.isfinite(x) for x in record.values())
            clean = {key:None if isinstance(x,float) and not math.isfinite(x) else x
                     for key,x in record.items()}
            log.write(json.dumps(clean,allow_nan=False)+"\n")
            if step%args.val_every==0 or status!="completed" or step==steps:
                log.flush()
                print(clean,flush=True)
                if tracker:
                    tracker.log_metrics({k:v for k,v in clean.items() if isinstance(v,(float,int))},step=step)
            if status!="completed":
                break
            if checkpoint_every and step%checkpoint_every==0 and step<steps:
                log.flush()
                tree_leaves_npz(out/"checkpoint.npz",(p,state,ema))
                write_json(out/"checkpoint.json",dict(
                    step=step,best=best if np.isfinite(best) else None,best_step=best_step,
                    final_stage=final_stage,elapsed_s=time.monotonic()-start_time,
                    rng=rng.bit_generator.state))
    write_json(out/"result.json",dict(status=status,last_step=step,best_step=best_step,
                                      best_validation_rmse_A=best if np.isfinite(best) else None))
    for name in ("checkpoint.npz","checkpoint.json"):
        (out/name).unlink(missing_ok=True)
    if tracker:
        tracker.end_run(status="FAILED" if status.startswith("failed") else "FINISHED")


def tune(args):
    """Equal-budget search on aspirin. Each trial keeps its own metrics and weights."""
    with np.load(args.data,allow_pickle=False) as data:
        z = data["z"]
        z = z if z.ndim==1 else z[0]
        if sorted(z.tolist()) != sorted([6]*9+[1]*8+[8]*4):
            raise ValueError("The tuning dataset must be the MD17 aspirin trajectory.")
    # Remove inactive dimensions so all 30 sampled configurations are distinct.
    rounds = (2,3,4) if args.model=="M3" else ((10,) if args.model=="M6" else (3,))
    ridge = (1e-5,1e-4,1e-3) if args.model!="M6" else (1e-4,)
    depths = (4,) if args.model=="M6" else (3,4,5)
    choices = list(product((3e-4,.001,.003),(128,256,512),depths,rounds,ridge))
    rng = np.random.default_rng(args.search_seed)
    indices = np.concatenate([rng.permutation(len(choices)) for _ in range(math.ceil(30/len(choices)))])[:30]
    root = Path(args.out)
    root.mkdir(parents=True,exist_ok=False)
    rows = []
    for i,index in enumerate(indices):
        lr,width,depth,r,l = choices[index]
        sub = argparse.Namespace(command="train",data=args.data,out=str(root/f"trial_{i:02}"),
                family="MD17",dt=.5,gap=1000,model=args.model,seed=args.seed,width=width,
                depth=depth,rounds=r,known_t=False,drag=False,ridge=l,lr=lr,batch=32,
                steps=50000,noise=0.,noise_seed=1286,train_frames=None,val_every=1000,
                val_windows=128,mlflow=False,radial_basis=False,velocity_stencil=4,ema=.999,
                patience=10000,raw_loss=False,legacy_heads=False,no_feature_norm=False,
                no_nonbonded=False,no_convex_kinetic=False)
        if args.model=="M6":
            sub.seed = args.seed + i//len(choices)
        train(sub)
        result = json.loads((Path(sub.out)/"result.json").read_text())
        rows.append(dict(trial=i,lr=lr,width=width,depth=depth,rounds=r,ridge=l,**result))
        eligible = [x for x in rows if x["status"] in ("completed","early_stopped")]
        best = min(eligible,key=lambda x:x["best_validation_rmse_A"]) if eligible else None
        write_json(root/"search.json",dict(trials=rows,best=best))


def evaluate(args):
    """Held-out rollout and gauge diagnostics. No evaluation routine updates weights."""
    run = Path(args.out)
    meta = json.loads((run/"config.json").read_text())
    # Evaluate in the precision the run was trained in unless told otherwise.
    enable_jax(getattr(args,"precision",None) or meta.get("precision","float64"))
    status = json.loads((run/"result.json").read_text())["status"]
    if status.startswith("failed"):
        raise ValueError(f"Run already recorded as {status}; retain it as a failed seed.")
    c = Config(**{"graph_version": 1, **meta["architecture"]})
    raw,z = load_positions(args.data)
    m_true = file_masses(args.data,z)
    if "true_masses_amu" in meta and not np.allclose(m_true,meta["true_masses_amu"]):
        raise ValueError("The archive's masses differ from the ones this run was trained with.")
    if meta.get("centering","mass")=="constant":
        offset = np.asarray(meta["offset_A"])
        shift = lambda x: x-offset
    else:
        shift = lambda x: center(x,z,m_true)
    if args.transfer:
        if c.model != "M3":
            raise ValueError("Zero-shot transfer is defined for M3.")
        if not set(z).issubset(meta["species"]):
            raise ValueError("Target contains species absent from training.")
        split = bounds(len(raw),meta["args"]["gap"])
        ref = center(raw[0],z)
    else:
        split = meta["split"]
        if list(z)!=meta["species"] or len(raw)!=split[-1][1] or not np.allclose(
                shift(raw[0]),meta["reference_A"],atol=1e-6):
            raise ValueError("Evaluation trajectory differs from the training system.")
        ref = np.asarray(meta["reference_A"])
    dt = meta["dt_fs"]  # aspirin -> salicylic acid uses the same MD17 frame spacing
    a,b = split[-1]
    test = shift(raw[a:b])
    del raw
    if len(test)<102 or displacement(test)>.3:
        raise ValueError("Test block must contain ordered K=100 windows.")
    model = MolecularModel(c,z,ref,meta["velocity_scales"],meta.get("feature_stats"),m_true)
    p = load_weights(run/"best.npz",c,len(meta["species"]))
    stencil = meta.get("velocity_stencil",2)  # runs before the revision used two points
    rng = np.random.default_rng(3079)
    starts = random_starts(rng,test,100,args.windows,stencil//2)
    q0,v0,_ = windows(test,starts,1,dt,stencil)
    def predict(r,w):
        pred = model.rollout(p,r,w,dt,100)[0]
        return pred[jnp.asarray([15,99])]
    predict = jax.jit(predict)
    positions = np.array([np.asarray(predict(r,w)) for r,w in zip(q0,v0)])
    true = test[starts[:,None]+np.array([16,100])]
    rmse = np.sqrt(np.mean(np.sum((positions-true)**2,axis=-1),axis=(0,2)))
    report = {"windows":len(starts),"rmse_K16_A":float(rmse[0]),"rmse_K100_A":float(rmse[1])}
    with np.load(args.data,allow_pickle=False) as archive:
        truth_f = archive["F"][starts+a]
        truth_e = archive["E"].reshape(-1)[starts+a]
    if c.model=="M6":
        acc = jax.jit(lambda r,w:model.acceleration(p,r,w))
        pred_f = np.array([np.asarray(acc(r,w)) for r,w in zip(q0,v0)])*model.mass[:,None]/KCAL
    else:
        def observables(r,w):
            L = lambda x,u:model.lagrangian(p,x,u,jnp)
            h = model.mass_matrix(p,r,w)
            diag = jnp.diagonal(h,axis1=-2,axis2=-1).reshape(-1,3)
            block_mask = (np.repeat(np.arange(len(z)),3)[:,None]!=
                          np.repeat(np.arange(len(z)),3)[None,:]) if h.ndim==2 else None
            off = jnp.linalg.norm(h*block_mask)/jnp.maximum(jnp.linalg.norm(h),1e-30) if h.ndim==2 else 0.
            return (jax.grad(L,0)(r,w),jnp.vdot(w,jax.grad(L,1)(r,w))-L(r,w),
                    -L(r,jnp.zeros_like(w)),diag.mean(axis=-1),off)
        obs = jax.jit(observables)
        forces,total,potential,masses,off = (np.asarray(arr) for arr in
            zip(*(obs(r,w) for r,w in zip(q0,v0))))
        if not np.any(z==6):
            raise ValueError("The carbon gauge requires at least one carbon atom.")
        alpha = masses[:,z==6].mean()/MASSES[1]
        if not np.isfinite(alpha) or alpha<=0:
            raise ValueError("Invalid learned carbon mass scale.")
        pred_f = forces/(KCAL*alpha)
        ref_total = truth_e + (.5*model.mass[:,None]*v0**2).sum(axis=(1,2))/KCAL
        def offset_r2(learned,reference):
            y = reference-reference.mean()
            if np.sum(y*y)==0:
                return None
            error = (learned-learned.mean())-y
            return float(1-np.sum(error**2)/np.sum(y*y))
        report.update(carbon_gauge=float(alpha),mass_amu={
            str(int(zi)):float(masses[:,z==zi].mean()/alpha) for zi in np.unique(z)},
            mass_amu_atoms=[float(x) for x in masses.mean(axis=0)/alpha],
            true_mass_amu_atoms=[float(x) for x in m_true],
            interatom_hessian_fraction=float(np.mean(off)),
            total_energy_offset_R2=offset_r2(total/(KCAL*alpha),ref_total),
            static_potential_offset_R2=offset_r2(potential/(KCAL*alpha),truth_e))
    norms = np.linalg.norm(pred_f,axis=-1)*np.linalg.norm(truth_f,axis=-1)
    valid = norms>1e-15
    cos = np.sum(pred_f*truth_f,axis=-1)[valid]/norms[valid]
    report.update(force_component_MAE_kcal_mol_A=float(np.mean(np.abs(pred_f-truth_f))),
                  force_cosine=float(cos.mean()) if len(cos) else None)
    print(json.dumps(report,indent=2))


def geometry_checks():
    """Exercise the actual forward paths without an AD runtime."""
    z = np.array([6,1,8,1])
    q = np.array([[0.,0.,0.],[1.08,0.,0.],[0.,1.42,0.],[0.,2.36,.1]])
    v = np.random.default_rng(4).normal(0,.012,q.shape)
    rot = random_rotation(np.random.default_rng(5))
    perm = np.array([3,0,2,1])
    stats = geometry_stats(q,z,q)
    assert set(stats["bond"]) == {"1-6","6-8","1-8"} and list(stats["angle"]) == ["1-6-8","1-8-6"]
    graph = covalent_graph(z,q)
    assert len(graph[0]) == 3 and len(graph[2]) == 2 and graph[3].tolist() == [1] and graph[4].tolist() == [3]
    variants = [Config(m,8) for m in MODELS] + [revised_config(m,8) for m in MODELS]
    for c in variants:
        model_id = c.model
        m = MolecularModel(c,z,q,np.full(4,.01),stats)
        p = randomize_heads(initialize(c,len(z),7),8)
        if model_id in ("M1","M2"):
            assert np.isfinite(m.lagrangian(p,q,v,np))
            if c.scaled_heads:
                fresh = initialize(c,len(z),7)
                # R1/R2/R6: a fresh revised model is a free unit-mass system (R10 residual starts ~1e-6 of it).
                np.testing.assert_allclose(m.lagrangian(fresh,q,v,np),.5*np.sum(v*v),rtol=1e-4)
            continue
        other = MolecularModel(c,z[perm],q[perm],np.full(4,.01),stats)
        qp = q[perm]@rot+np.array([2.,-1.,3.])
        if model_id=="M6":
            np.testing.assert_allclose(other.direct_acceleration(p,q[perm]+1,v[perm],np),
                                       m.direct_acceleration(p,q,v,np)[perm],atol=1e-10)
        else:
            np.testing.assert_allclose(other.lagrangian(p,qp,v[perm]@rot,np),
                                       m.lagrangian(p,q,v,np),atol=1e-10)
            if c.nonbonded:
                # R9: the 1-4 pair term responds to a torsion that keeps every bond and angle.
                twisted = q.copy()
                axis = (q[2]-q[0])/np.linalg.norm(q[2]-q[0])
                arm = q[3]-q[2]
                along = axis*np.dot(arm,axis)
                perp = arm-along
                turn = np.cross(axis,perp)
                twisted[3] = q[2]+along+np.cos(1.)*perp+np.sin(1.)*turn
                np.testing.assert_allclose(np.linalg.norm(twisted[m.src]-twisted[m.dst],axis=1),
                                           np.linalg.norm(q[m.src]-q[m.dst],axis=1))
                assert not np.isclose(m.nonbonded_energy(p,twisted,np),m.nonbonded_energy(p,q,np))
    for c in (Config("M3",8), revised_config("M3",8)):
        q = np.array([[0.,0.,0.],[1.08,0.,0.],[0.,1.42,0.]])
        stats3 = geometry_stats(q,z[:3],q)
        m = MolecularModel(c,z[:3],q,np.full(4,.01),stats3)
        assert len(m.angle_triplets) == 1
        p = randomize_heads(initialize(c,len(q),17),18)
        p["angle"][-1][0].fill(.1)
        bent = q.copy()
        bent[2] = 1.42*np.array([.5,np.sqrt(.75),0.])
        np.testing.assert_allclose(np.linalg.norm(q[m.src]-q[m.dst],axis=1),
                                   np.linalg.norm(bent[m.src]-bent[m.dst],axis=1))
        assert not np.isclose(m.graph(p,bent,np),m.graph(p,q,np))
        reordered = np.array([2,0,1])
        other = MolecularModel(c,z[:3][reordered],q[reordered],np.full(4,.01),stats3)
        np.testing.assert_allclose(m.graph(p,bent,np),other.graph(p,bent[reordered]@rot + 2,np))
    baseline = ballistic_baseline(np.cumsum(np.random.default_rng(6).normal(0,.01,(400,3,3)),axis=0),.5,4,8,64)
    assert baseline.shape == (8,) and baseline[-1] > baseline[0] > 0
    print("Forward, permutation, rigid-motion, bond-angle, torsion and revision checks passed.")


def revised_config(model, width, **kw):
    """Architecture options a new train run uses by default."""
    convex = model in ("M2","M3") and not kw.get("known_t",False)
    return Config(model,width,scaled_heads=model!="M6",feature_norm=model=="M3",
                  nonbonded=model=="M3",convex_kinetic=convex,**kw)


def randomize_heads(p, seed):
    """Tests only: fill zero-initialized output layers so symmetry checks are not trivial."""
    rng = np.random.default_rng(seed)
    for name in ZERO_INIT_HEADS:
        if name in p:
            w, b = p[name][-1]
            p[name][-1] = (rng.normal(0,.3,w.shape).astype(w.dtype), rng.normal(0,.3,b.shape).astype(b.dtype))
    return p


def smoke():
    geometry_checks()
    enable_jax()
    # H-C-O-H chain: one bond angle at each heavy atom and one 1-4 (torsional) pair.
    q = jnp.array([[0.,0.,0.],[1.08,.02,0.],[.05,1.42,.03],[.1,2.35,.15]])
    v = jnp.array([[.001,0.,.002],[-.01,.003,0.],[.005,.002,0.],[.0,-.012,.004]])
    z = np.array([6,1,8,1])
    stats = geometry_stats(np.asarray(q),z,np.asarray(q))
    cases = [(m,False,False) for m in MODELS]+[("M1",True,False),("M3",True,False),("M3",True,True)]
    for revised in (False,True):
        for name,known,drag in cases:
            kw = dict(depth=2,rounds=1,known_t=known,drag=drag)
            c = revised_config(name,6,**kw) if revised else Config(name,6,**kw)
            m = MolecularModel(c,z,np.asarray(q),np.full(4,.012),stats)
            p = jax.tree_util.tree_map(jnp.asarray,initialize(c,len(z),42))
            k,dt = 2,.5
            target = jnp.stack([q+i*dt*v+.0001*i*i*(q-q.mean(axis=0)) for i in (1,2)])
            baseline = np.array([1e-6,4e-6]) if revised else None
            fn = loss_fn(m,dt,k,baseline)
            (loss,raw),g = jax.jit(jax.value_and_grad(fn,has_aux=True))(p,q[None],v[None],target[None])
            optim = optax.adamw(1e-4)
            updates,_ = optim.update(g,optim.init(p),p)
            new_p = optax.apply_updates(p,updates)
            after = fn(new_p,q[None],v[None],target[None])[0]
            if not np.isfinite([loss,raw,after,optax.global_norm(g)]).all() or float(optax.global_norm(g))<=0:
                raise ArithmeticError(f"{c} failed the differentiable rollout check.")
            if name == "M3" and not np.any(np.asarray(g["angle"][-1][0])):
                raise ArithmeticError("The trajectory loss did not reach the bond-angle head.")
            if c.nonbonded and not np.any(np.asarray(g["nonbonded"][-1][0])):
                raise ArithmeticError("The trajectory loss did not reach the non-bonded head.")
            if c.scaled_heads and not known and not np.isfinite(condition(m,new_p,q,v)):
                raise ArithmeticError(f"{c} gave a singular learned mass matrix.")
            if c.convex_kinetic:
                # R10: random kinetic weights and atoms at 5x thermal speed keep positive mass blocks.
                rough = jax.tree_util.tree_map(jnp.asarray,randomize_heads(initialize(c,len(z),43),44))
                fast = 5*.012*jnp.asarray(np.random.default_rng(45).normal(size=v.shape))
                if float(jnp.linalg.eigvalsh(m.mass_matrix(rough,q,fast)).min()) <= 0:
                    raise ArithmeticError(f"{c} produced an indefinite mass block.")
            label = "revised" if revised else "legacy"
            print(f"{label} {name} known_T={known} drag={drag}: loss {float(loss):.5g} -> {float(after):.5g}")


def main(model_id=None):
    cli = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="command",required=True)
    sub.add_parser("geometry",help="NumPy forward and symmetry tests")
    sub.add_parser("smoke",help="Forward checks and a JAX optimizer step for each model")
    inspect = sub.add_parser("inspect",help="Matched model widths and parameter counts")
    inspect.add_argument("--atoms",type=int,default=21)
    audit_cli = sub.add_parser("audit",help="Train-block chronology/work/energy diagnostics")
    train_cli = sub.add_parser("train",help="Train one model and seed")
    for subcli in (audit_cli,train_cli):
        subcli.add_argument("data",help="Original MD17 or MD22 NPZ trajectory")
        subcli.add_argument("--family",choices=("MD17","MD22"),required=True)
        subcli.add_argument("--dt",type=float,help="Verified interval between saved frames in fs")
        subcli.add_argument("--gap",type=int,default=1000)
    train_cli.add_argument("out",help="New directory for this run")
    if model_id is None:
        train_cli.add_argument("--model",choices=MODELS,default="M3")
    else:
        train_cli.set_defaults(model=model_id)
    train_cli.add_argument("--seed",type=int,default=0)
    train_cli.add_argument("--width",type=int,help="Override matched width (e.g. for tuning)")
    train_cli.add_argument("--depth",type=int,default=4)
    train_cli.add_argument("--rounds",type=int,help="Default is 3 for LGNN and 10 for GNS")
    train_cli.add_argument("--radial-basis",action="store_true",help="Optional 16-distance-feature ablation")
    train_cli.add_argument("--known-t",action="store_true")
    train_cli.add_argument("--drag",action="store_true",help="Species Rayleigh drag after thermostat audit")
    train_cli.add_argument("--ridge",type=float,default=1e-4)
    train_cli.add_argument("--lr",type=float,default=.001)
    train_cli.add_argument("--batch",type=int)
    train_cli.add_argument("--steps",type=int)
    train_cli.add_argument("--noise",type=float,default=0.,help="Training-only position noise, A")
    train_cli.add_argument("--noise-seed",type=int,default=1286)
    train_cli.add_argument("--train-frames",type=int)
    train_cli.add_argument("--val-every",type=int,default=1000)
    train_cli.add_argument("--val-windows",type=int,default=128)
    train_cli.add_argument("--mlflow",action="store_true",help="Also log to an installed MLflow tracker")
    revision = train_cli.add_argument_group("accuracy revision switches (R1-R9; each restores the earlier behavior)")
    revision.add_argument("--legacy-heads",action="store_true",
                          help="R1/R2/R6 off: fixed 1 amu kinetic base, shared M1 readout, random head init")
    revision.add_argument("--no-feature-norm",action="store_true",help="R5 off: raw M3 lengths and cosines")
    revision.add_argument("--no-nonbonded",action="store_true",help="R9 off: covalent-only M3 energy")
    revision.add_argument("--raw-loss",action="store_true",help="R3 off: unnormalized position MSE")
    revision.add_argument("--no-convex-kinetic",action="store_true",
                          help="R10 off: unconstrained M2/M3 kinetic residual (mass matrix can turn indefinite)")
    revision.add_argument("--patience",type=int,default=10000,help="R4: K=16-stage steps without improvement")
    revision.add_argument("--ema",type=float,default=.999,help="R7: weight EMA decay; 0 uses raw weights")
    revision.add_argument("--velocity-stencil",type=int,choices=(2,4),default=4,
                          help="R8: central-difference points for initial velocities")
    ident = train_cli.add_argument_group("identifiability tests (synthetic_md.py trajectories)")
    ident.add_argument("--centering",choices=("mass","constant"),default="mass",
                       help="mass: subtract each frame's true-mass center of mass (the study default); "
                            "constant: subtract one fixed vector, which leaves accelerations unchanged")
    ident.add_argument("--mass-head",choices=("species","atom"),default="species",
                       help="M3 learned mass factor per species (default) or per atom")
    cloud = train_cli.add_argument_group("cloud and accelerator options (Kaggle copy)")
    cloud.add_argument("--precision",choices=("float32","float64"),
                       help="Default float64, or LGNN_PRECISION; float32 for TPUs and fast-FP32 GPUs")
    cloud.add_argument("--resume",action="store_true",
                       help="Continue an interrupted run directory from its last checkpoint")
    cloud.add_argument("--checkpoint-every",type=int,default=1000,help="Steps between resumable checkpoints; 0 disables")
    search = sub.add_parser("tune",help="Thirty quarter-length random-search trials for one model on aspirin")
    search.add_argument("data")
    search.add_argument("out",help="New directory for this search")
    search.add_argument("--model",choices=MODELS,required=True)
    search.add_argument("--seed",type=int,default=0)
    search.add_argument("--search-seed",type=int,default=314)
    ev = sub.add_parser("evaluate",help="K16/K100 and physical diagnostics on held-out data")
    ev.add_argument("data")
    ev.add_argument("out",help="Existing run directory containing best.npz")
    ev.add_argument("--transfer",action="store_true",help="Evaluate an MD17 graph run on another MD17 molecule")
    ev.add_argument("--windows",type=int,default=500)
    ev.add_argument("--precision",choices=("float32","float64"),help="Default: the precision the run was trained in")
    args = cli.parse_args()
    for key in ("atoms","width","depth","batch","steps","val_every","val_windows","windows","lr","patience"):
        value = getattr(args,key,None)
        if value is not None and not value>0:
            cli.error(f"{key} must be positive")
    for key in ("gap","rounds","noise","ridge","seed","noise_seed"):
        value = getattr(args,key,None)
        if value is not None and not value>=0:
            cli.error(f"{key} must be nonnegative")
    if getattr(args,"ema",None) is not None and not 0<=args.ema<1:
        cli.error("ema must be in [0, 1)")
    if args.command=="inspect":
        for model in MODELS:
            c = matched_config(model,args.atoms,scaled_heads=model!="M6",feature_norm=model=="M3",
                               nonbonded=model=="M3",convex_kinetic=model in ("M2","M3"))
            print(f"{model}  width {c.width:4}   {count(c,args.atoms):,} parameters")
    elif args.command=="geometry":
        geometry_checks()
    elif args.command=="smoke":
        smoke()
    elif args.command=="audit":
        audit(args)
    elif args.command=="train":
        train(args)
    elif args.command=="tune":
        tune(args)
    else:
        evaluate(args)


if __name__=="__main__":
    main()
