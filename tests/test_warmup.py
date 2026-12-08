import numpy as np
import pytest
import torch

import lightpfn
from lightpfn.model import _triton_ops


def test_warmup_is_exported_and_a_noop_without_triton():
    assert lightpfn.warmup is lightpfn._warmup.warmup
    np_state, torch_state = np.random.get_state()[1].copy(), torch.random.get_rng_state().clone()
    out = lightpfn.warmup("cpu")
    assert out["fits"] == 0 and out["device"] == "cpu" and "skipped" in out
    assert (np.random.get_state()[1] == np_state).all() and torch.equal(torch.random.get_rng_state(), torch_state)


@pytest.mark.skipif(not (torch.cuda.is_available() and torch.version.hip is None and _triton_ops.triton_enabled()),
                    reason="the Triton path needs CUDA")
def test_warmup_compiles_and_keeps_random_states(tmp_path):
    from test_regressor_api import network as reg_network
    from test_release import small_model

    cls_model, reg_model = small_model(), reg_network()  # these seed torch: build them before saving the states
    np_state = np.random.get_state()[1].copy()
    cpu_state, cuda_state = torch.random.get_rng_state().clone(), torch.cuda.get_rng_state().clone()
    out = lightpfn.warmup("cuda", n_estimators=2, classifier_kwargs={"model": cls_model},
                          regressor_kwargs={"model": reg_model})
    assert out["fits"] == 2 * 2 * len(lightpfn._warmup.GRID) and out["skipped"] == [] and out["seconds"] > 0
    assert (np.random.get_state()[1] == np_state).all()
    assert torch.equal(torch.random.get_rng_state(), cpu_state)
    assert torch.equal(torch.cuda.get_rng_state(), cuda_state)
    only_cls = lightpfn.warmup("cuda", regression=False, n_estimators=1, classifier_kwargs={"model": cls_model})
    assert only_cls["fits"] == 2 * sum(1 for *_, c in lightpfn._warmup.GRID if c)
