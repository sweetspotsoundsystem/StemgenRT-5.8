"""Evaluate the fixed, two-domain vocal guard on four additional artist panels."""
from functools import partial

from . import commercial_domain_catalogues as commercial
from . import dual_domain_vocal_guard as fitted
from . import parallel_regret_catalogues as catalog
from .layer_remix_catalogues import meets

SCHEMA = "vocal-guard-catalogues-v1"
PANELS = catalog.PANELS
REFERENCES = ("parallel", fitted.INCUMBENT)


def source(plan, *, method=fitted):
    training = commercial.source(plan, method=method)
    if plan["domain_control"] != training["domain_control"]:
        raise ValueError("The original mixed-domain control changed")
    return training


selection = partial(commercial.selection, method=fitted)


def criteria(panels, arm, *, method=fitted):
    tests, positive = commercial.criteria(panels, arm, method=method, labels=PANELS)
    primary = panels["prospective"]
    joint = primary[arm + "_vs_" + method.INCUMBENT]
    ordinary = primary[arm + "_vs_" + method.RECIPE.arms[0]]
    tests["prospective"].update(
        joint_other=meets(joint, "other", .010),
        joint_four=meets(joint, "four_stems", .003),
        ordinary_vocals=meets(ordinary, "vocals", .003) and ordinary["vocals"]["ci95"][0] > 0,
    )
    return tests, positive


if __name__ == "__main__":
    catalog.main(schema=SCHEMA, method=fitted, qualification=criteria, references=REFERENCES,
                 authenticate=source, models_for=selection, labels=PANELS,
                 count_key="commercial_replications_with_positive_four_stem_interval")
