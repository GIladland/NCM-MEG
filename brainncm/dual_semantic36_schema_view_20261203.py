"""Validation-only view for the immutable two-semantic-objective manifests.

JSON sorts mapping keys while preserving list order. The original loss schema
requires its component-name list to follow mapping insertion order. This helper
normalizes that one validation-view list after checking complete, unique names
and unchanged numeric objectives. It never changes the caller's manifest or
the registered loss validator. Bound controller/worker callers must check the
actual manifest identity first, directly or through ``identity_check``.
"""
from __future__ import annotations

from collections.abc import Mapping
import copy
import math
from numbers import Real

from .loss_dynamics_v2 import validate_future_manifest as _validate_future_manifest


COMPONENTS = frozenset({'prediction_CE', 'cosine', 'contrastive',
                        'secondary_contrastive', 'strict_presence'})


def canonical_validation_view(manifest):
    """Return a deep validation copy; only the metadata-name list may differ."""
    view = copy.deepcopy(manifest)
    if not isinstance(view, Mapping):
        raise ValueError('A complete dual-semantic manifest mapping is required')
    telemetry = view.get('loss_telemetry')
    if not isinstance(telemetry, Mapping):
        raise ValueError('Dual-semantic loss telemetry is missing')
    weights = telemetry.get('component_weights')
    names = telemetry.get('raw_and_weighted_components')
    if not isinstance(weights, Mapping) or set(weights) != COMPONENTS:
        raise ValueError('Exactly the five registered dual-semantic components are required')
    if (not isinstance(names, list) or any(not isinstance(name, str) for name in names)
            or len(names) != len(COMPONENTS) or len(set(names)) != len(names)
            or set(names) != COMPONENTS):
        raise ValueError('Raw/weighted component names must be complete and unique')
    if any(isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
           for value in weights.values()):
        raise ValueError('Component weights must be finite numeric values, never bools or strings')
    if (weights['prediction_CE'] != 1 or weights['cosine'] != 0 or weights['strict_presence'] != 0
            or weights['contrastive'] <= 0 or weights['secondary_contrastive'] <= 0):
        raise ValueError('Registered CE1/cosine0/strict0 and positive semantic objectives are required')
    # Preserve every coefficient object/value and the mapping's current order.
    # Only this deep copy's schema-order metadata list is replaced.
    telemetry['raw_and_weighted_components'] = list(weights)
    return view


def validate_manifest_view(manifest, root=None, identity_check=None):
    """Check identity first, then run the unchanged schema on the copied view.

    Identity callbacks should raise on a foreign manifest; an explicit False
    also fails closed. None is supported for callers which already performed
    the registered file/spec identity check before entering this function.
    """
    if identity_check is not None:
        if not callable(identity_check):
            raise TypeError('Manifest identity check must be callable')
        if identity_check(manifest) is False:
            raise ValueError('Manifest identity check rejected the original manifest')
    view = canonical_validation_view(manifest)
    return _validate_future_manifest(view, root=root)
