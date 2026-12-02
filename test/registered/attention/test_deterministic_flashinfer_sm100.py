"""
Deterministic inference with the FlashInfer backend on SM100/SM103/SM107: a decode step
returns the same logprob bits as the prefill of the same token (test_deterministic's
p_vs_d mode). FlashInfer's FA2 kernels cannot give that (decode and prefill pick
different query tiles), so this needs its batch-invariant attention class.

python3 -m unittest test_deterministic_flashinfer_sm100
"""

import unittest

from sglang.srt.utils import is_sm100_supported
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_deterministic import BenchArgs
from sglang.test.test_deterministic import test_deterministic as run_deterministic
from sglang.test.test_deterministic_utils import (
    COMMON_SERVER_ARGS,
    TestDeterministicBase,
)
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST

register_cuda_ci(est_time=330, stage="extra-b", runner_config="4-gpu-b200")


def _flashinfer_batch_invariant_attention() -> bool:
    # SGLang uses the class only from FlashInfer releases with flashinfer#9747.
    try:
        from flashinfer.batch_invariant import ATTENTION_CUDA_GRAPH_WRAPPERS
    except ImportError:  # FlashInfer <= 0.7.6
        return False
    return "BatchDecodeWithPagedKVCacheWrapper" in ATTENTION_CUDA_GRAPH_WRAPPERS


@unittest.skipUnless(
    is_sm100_supported() and _flashinfer_batch_invariant_attention(),
    "needs SM100/SM103/SM107 and a FlashInfer with flashinfer#9747",
)
class TestFlashinferDeterministicSM100(TestDeterministicBase):
    @classmethod
    def get_server_args(cls):
        return COMMON_SERVER_ARGS + [
            "--attention-backend",
            "flashinfer",
            "--disable-decode-cuda-graph",
        ]

    def test_prefill_vs_decode(self):
        args = BenchArgs()
        args.host, args.port = self._extract_host_and_port(DEFAULT_URL_FOR_TEST)
        args.test_mode = "p_vs_d"
        args.n_trials = 8  # batch sizes 1..8: 36 sequences
        results = run_deterministic(args)
        # 1 per sequence when its tokens and logprobs are bitwise equal.
        self.assertEqual(results, [1] * len(results))


class TestFlashinferDeterministicSM100CudaGraph(TestFlashinferDeterministicSM100):
    @classmethod
    def get_server_args(cls):
        return COMMON_SERVER_ARGS + ["--attention-backend", "flashinfer"]


if __name__ == "__main__":
    unittest.main()
