###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``turbo_fp8_delayed_scaling``: what the option refuses, and every problem reported at once.

The patch module is loaded by path (importing the patches package imports every patch module).
"""
import importlib.util
import os
import types

import pytest

PATCHES = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "..",
    "..",
    "primus",
    "backends",
    "megatron",
    "patches",
    "turbo",
    "fp8_delayed_scaling_patches.py",
)
GOOD = dict(
    turbo_fp8_delayed_scaling=True,
    enable_primus_turbo=True,
    use_turbo_gemm=True,
    fp8="e4m3",
    fp8_recipe="tensorwise",
    turbo_fp8_amax_history_len=1,
)


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("fp8_delayed_scaling_patches_under_test", PATCHES)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def args(**changes):
    return types.SimpleNamespace(**{**GOOD, **changes})


def test_the_supported_configuration_is_accepted(mod):
    mod.validate_turbo_fp8_delayed_scaling(args())
    mod.validate_turbo_fp8_delayed_scaling(args(turbo_fp8_amax_history_len=16))
    mod.validate_turbo_fp8_delayed_scaling(args(turbo_fp8_delayed_scaling=False, fp8=None))


@pytest.mark.parametrize(
    "change, word",
    [
        ({"enable_primus_turbo": False}, "enable_primus_turbo"),
        ({"use_turbo_gemm": False}, "use_turbo_gemm"),
        ({"fp8": None}, "fp8"),
        ({"fp8_recipe": "blockwise"}, "fp8_recipe: tensorwise"),
        ({"turbo_fp8_amax_history_len": 0}, "turbo_fp8_amax_history_len"),
        ({"turbo_fp8_amax_history_len": 17}, "turbo_fp8_amax_history_len"),
        ({"turbo_fp8_amax_history_len": "abc"}, "turbo_fp8_amax_history_len"),
        ({"turbo_fp8_amax_history_len": None}, "turbo_fp8_amax_history_len"),
        ({"turbo_fp8_amax_history_len": 2.5}, "turbo_fp8_amax_history_len"),
        ({"turbo_fp8_amax_history_len": True}, "turbo_fp8_amax_history_len"),
    ],
)
def test_each_unsupported_setting_is_refused_by_name(mod, change, word):
    with pytest.raises(ValueError, match=word):
        mod.validate_turbo_fp8_delayed_scaling(args(**change))


def test_every_problem_is_reported_together(mod):
    with pytest.raises(ValueError) as e:
        mod.validate_turbo_fp8_delayed_scaling(args(use_turbo_gemm=False, turbo_fp8_amax_history_len="x"))
    assert "use_turbo_gemm" in str(e.value) and "turbo_fp8_amax_history_len" in str(e.value)
