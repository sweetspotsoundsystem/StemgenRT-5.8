"""Evaluate cross-domain backing exchange on four further artist panels."""
from functools import partial

from . import commercial_domain_catalogues as commercial
from . import cross_domain_backing_exchange as fitted
from . import parallel_regret_catalogues as catalog
from . import vocal_guard_catalogues as guard

SCHEMA = "cross-backing-catalogues-v1"
PANELS = catalog.PANELS
REFERENCES = ("parallel", fitted.INCUMBENT, fitted.ARCHIVED)
source = partial(guard.source, method=fitted)
selection = partial(commercial.selection, method=fitted, references=REFERENCES)
criteria = partial(guard.criteria, method=fitted)


if __name__ == "__main__":
    catalog.main(schema=SCHEMA, method=fitted, qualification=criteria, references=REFERENCES, authenticate=source,
                 models_for=selection, labels=PANELS, count_key="commercial_replications_with_positive_four_stem_interval")
