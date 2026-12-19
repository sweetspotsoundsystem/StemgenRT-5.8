"""Verify the supervised prefix trial before exporting a one-input stereo separator."""
from functools import partial

from . import stem_assignment_export as matched
from . import stem_extension_training as train

endpoint = partial(matched.endpoint, train=train, reference="balance_source")
build = partial(matched.build, train=train)
load_fitted = partial(matched.load_fitted, train=train, reference="balance_source")
export_fp32 = matched.export_fp32


def main():
    matched.export_candidate(train, load_fitted, __doc__)


if __name__ == "__main__":
    main()
