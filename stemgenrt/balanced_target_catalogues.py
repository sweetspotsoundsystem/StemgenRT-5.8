"""Confirm balanced waveform supervision on four additional complete-artist panels."""
from functools import partial

from . import balanced_residual_vocal_target as fitted
from . import commercial_domain_catalogues as commercial
from . import parallel_regret_catalogues as catalog
from . import vocal_guard_catalogues as guard

SCHEMA = "balanced-target-catalogues-v1"
PANELS = catalog.PANELS
REFERENCES = ("parallel", fitted.INCUMBENT)
source = partial(guard.source, method=fitted)
selection = partial(commercial.selection, method=fitted)
criteria = partial(guard.criteria, method=fitted)


if __name__ == "__main__":
    catalog.main(schema=SCHEMA, method=fitted, qualification=criteria, references=REFERENCES, authenticate=source,
                 models_for=selection, labels=PANELS, count_key="commercial_replications_with_positive_four_stem_interval")
