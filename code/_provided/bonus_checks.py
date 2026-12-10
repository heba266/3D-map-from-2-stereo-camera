"""Provided small checks for the optional cost; no driving data is required."""
from __future__ import annotations
import importlib
from pathlib import Path
import sys
import time
import numpy as np


def run_bonus_checks(module_dir):
    module_dir = Path(module_dir).resolve()
    sys.path.insert(0, str(module_dir))
    for name in ("bonus", "_provided.bonus_support", "helpers"):
        sys.modules.pop(name, None)
    bonus = importlib.import_module("bonus")
    if Path(bonus.__file__).resolve().parent != module_dir:
        raise RuntimeError("Wrong bonus module imported")
    results = []

    def check(name, fn):
        start = time.perf_counter()
        try:
            fn()
            row = {"status": "PASS", "details": ""}
        except Exception as exc:
            row = {"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}
        results.append({"question": "bonus", "name": name,
                        "seconds": round(time.perf_counter() - start, 6), **row})

    def require(condition, message):
        if not condition:
            raise AssertionError(message)

    def moments(left, right):
        left, right = np.asarray(left, np.float64), np.asarray(right, np.float64)
        return tuple(np.array([[x]], np.float64) for x in
                     [left.sum(), right.sum(), np.dot(left, left),
                      np.dot(right, right), np.dot(left, right)])

    def known_costs():
        # Explicit centered vectors have correlations +1, -1, and 0.
        l = [0., 1., 2., 3.]
        for r, expected in [(l, 0.), ([3., 2., 1., 0.], 2.), ([0., 3., 3., 0.], 1.)]:
            values = moments(l, r)
            before = tuple(a.copy() for a in values)
            cost, valid = bonus.zncc_cost(*values, n=4)
            require(isinstance(cost, np.ndarray) and isinstance(valid, np.ndarray),
                    "return two arrays: cost and valid")
            require(cost.dtype == np.float64 and valid.dtype == np.bool_, "cost must be float64 and valid Boolean")
            require(valid.shape == cost.shape == (1, 1) and valid.all(),
                    "a textured window pair must be valid, with the shape of the window sums")
            np.testing.assert_allclose(cost, [[expected]], atol=1e-12, rtol=0, err_msg=
                                       "cost = 1 - correlation: 0 for equal patterns, 2 reversed, 1 uncorrelated "
                                       "(x = your result, y = expected)")
            require(all(np.array_equal(a, b) for a, b in zip(values, before)),
                    "zncc_cost must not modify its input arrays")
        # Box sums carry rounding: here the correlation comes out as 1 + 2e-9 and must be clamped to 1.
        cost, valid = bonus.zncc_cost(*(np.array([[x]]) for x in (2., 2., 1.5, 1.5, 1.5 + 1e-9)), n=4)
        require(valid.all() and cost[0, 0] == 0.0,
                "clamp the correlation to [-1, 1]: rounding pushed it to 1 + 2e-9 here, so the cost must be 0")

    def constant_patch():
        for l, r in [([.4] * 4, [0., .2, .4, .6]),
                     ([0., .2, .4, .6], [.4] * 4), ([.4] * 4, [.4] * 4)]:
            cost, valid = bonus.zncc_cost(*moments(l, r), n=4)
            require(not valid.any() and np.isposinf(cost).all(),
                    "a constant window has no variance: its cost must be +inf and valid False")
        # Variance V/n = 7.5e-11 is at most variance_epsilon = 1e-10, although V = 3e-10 itself is larger.
        cost, valid = bonus.zncc_cost(*moments([0., 0., 0., 2e-5], [0., 1., 2., 3.]), n=4)
        require(not valid.any() and np.isposinf(cost).all(),
                "a window is invalid when V <= n * variance_epsilon, that is, when its variance V/n is at most "
                "variance_epsilon")

    def brightness():
        l = np.array([.02, .41, .1, .8, .3, .7, .9, .2, .5])
        r = np.array([.1, .3, .2, .7, .5, .6, .8, .0, .4])
        c0, v0 = bonus.zncc_cost(*moments(l, r), n=9)
        for changed in (.6 * r, .6 * r + .35):
            c1, v1 = bonus.zncc_cost(*moments(l, changed), n=9)
            np.testing.assert_allclose(c0, c1, rtol=0, atol=1e-12,
                                       err_msg="the cost must not change when the right patch is scaled or "
                                               "offset (x = original, y = changed)")
            require(np.array_equal(v0, v1), "validity must not change when the right patch is scaled or offset")

    check("Known positive, negative and zero correlation", known_costs)
    check("Undefined constant-window correlations", constant_patch)
    check("Positive affine brightness changes", brightness)
    passed = sum(row["status"] == "PASS" for row in results)
    return {"module_dir": str(module_dir), "selector": "bonus", "passed": passed,
            "failed": len(results) - passed, "total": len(results),
            "checks": results, "benchmark": None}
