"""Validate calibration's decision boundary against actual Router dispatch."""

import pytest

from tests.python.e2e.helpers.kv_runtime import BLOCK_SIZE, Scenario
from tests.python.e2e.perf.router_policy.tier_calibration import boundary, credited
from tests.python.helpers.mock_worker import kv_store

pytestmark = [pytest.mark.ready, pytest.mark.cpu]


@pytest.mark.parametrize(
    "tier,medium,current,alternative",
    [("host", "CPU", 0.8, 0.5), ("disk", "STORAGE", 0.3, 0.6)],
)
@pytest.mark.parametrize("use_alternative", [False, True])
def test_tier_credit_boundary(
    tmp_path, tier, medium, current, alternative, use_alternative
):
    weight = alternative if use_alternative else current
    length, prefix = 2048, 1024
    split = boundary((length, prefix, 1), current, alternative, BLOCK_SIZE)
    score = credited(length, prefix, weight)
    below = (score - 1) // BLOCK_SIZE * BLOCK_SIZE
    above = (score // BLOCK_SIZE + 1) * BLOCK_SIZE
    case = Scenario(tmp_path)
    try:
        case.start_workers()
        case.start_router(extra_args=[f"--kv-penalty-{tier}", str(weight)])
        case.prime(0, case.new_prompt())
        for rival in (below, split, above):
            tokens = case.new_prompt(length)
            case.prime(1, tokens[: rival + 1])
            seq = case.a.publish_worker_events(
                [kv_store(tokens[:prefix], BLOCK_SIZE, medium=medium)]
            )
            case.wait_sequence(0, seq)
            assert case.completion(tokens)["worker"] == (0 if score > rival else 1)
    finally:
        case.close()
