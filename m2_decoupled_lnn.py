"""Atomwise Lagrangian neural network without coupling.

Run this file with --help for training and evaluation commands.
"""

from molecular_lgnn import MolecularModel, main, matched_config


def build_model(z, reference, velocity_scale, width=None, feature_stats=None, **options):
    """Build the model for an atom sequence and training-derived input scales."""
    config = matched_config("M2", len(z), width, **options)
    return MolecularModel(config, z, reference, velocity_scale, feature_stats)


if __name__ == "__main__":
    main("M2")
