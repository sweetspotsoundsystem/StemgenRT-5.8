import numpy as np
import pytest
from stemgenrt import conditioned_worker_evaluation as bench


def test_paced_trace_preserves_lateness_plus_work_and_all_hops(tmp_path):
    path=tmp_path/"trace.csv";head="start_late_ns,work_ns,completion_ns\n"
    path.write_text(head+"100,1200,1300\n"*1024)
    np.testing.assert_array_equal(bench.examine(path)[0],[100,1200,1300])
    path.write_text(head+"100,1200,1200\n"*1024)
    with pytest.raises(ValueError):bench.examine(path)
    path.write_text(head+"100,1200,1300\n"*1023)
    with pytest.raises(ValueError):bench.examine(path)
    assert bench.DELAYS=={"parent":1,"serial":2,"dependency":2,"pipeline":3}
