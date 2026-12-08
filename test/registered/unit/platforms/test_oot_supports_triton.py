"""CPU unit tests for capability-driven ``supports_triton`` gating on OOT platforms.

Verifies that ``can_launch_triton()`` and ``support_triton()`` honor
``SRTPlatform.capabilities.supports_triton`` across core memory allocation,
KV-page helpers, sampling, logprobs, Gemma4/Mamba kernels, and speculative
decoding, enabling Triton-capable OOT platforms (``supports_triton=True``)
and falling back cleanly to PyTorch on non-Triton OOT platforms
(``supports_triton=False``) while keeping CUDA and in-tree behavior unchanged.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

import sglang.srt.platforms as platforms_module
import sglang.srt.utils.triton_utils as triton_utils
from sglang.kernels.ops.kvcache import copy_pages as copy_pages_mod
from sglang.kernels.ops.kvcache import zero_pages as zero_pages_mod
from sglang.kernels.ops.layernorm import gemma4_fused_ops as gemma4_fused_ops_mod
from sglang.kernels.ops.layernorm import rmsnorm_fp32 as rmsnorm_fp32_mod
from sglang.kernels.ops.mamba import sconv_tracking as sconv_tracking_mod
from sglang.kernels.ops.memory import virtual_slot as virtual_slot_mod
from sglang.kernels.ops.speculative import dflash as dflash_kernels_mod
from sglang.kernels.ops.speculative import lilicorr as lilicorr_mod
from sglang.kernels.ops.speculative import ragged_verify_kernels as ragged_verify_mod
from sglang.srt.mem_cache import allocation as allocation_mod
from sglang.srt.platforms.cpu import CpuSRTPlatform
from sglang.srt.platforms.cuda import CudaSRTPlatform
from sglang.srt.platforms.device_mixin import PlatformEnum
from sglang.srt.platforms.interface import PlatformCapabilities, SRTPlatform
from sglang.srt.platforms.mlu import MluSRTPlatform
from sglang.srt.platforms.mps import MpsSRTPlatform
from sglang.srt.platforms.musa import MusaSRTPlatform
from sglang.srt.platforms.npu import NPUSRTPlatform
from sglang.srt.platforms.rocm import RocmSRTPlatform
from sglang.srt.platforms.sail import SailSRTPlatform
from sglang.srt.platforms.xpu import XpuSRTPlatform
from sglang.srt.sampling import logit_bias as logit_bias_mod
from sglang.srt.utils.triton_utils import (
    can_launch_triton,
    can_launch_triton_cuda_or_oot,
    support_triton,
)
from sglang.test.test_utils import CustomTestCase


class ReferenceOOTPlatform(SRTPlatform):
    """Triton-capable out-of-tree platform double (MTIA-like)."""

    _enum = PlatformEnum.OOT
    device_name = "ref_oot"
    device_type = "privateuseone"
    capabilities = PlatformCapabilities(supports_triton=True, graph_capture=True)


class RenamedOOTPlatform(SRTPlatform):
    """Triton-capable OOT platform double with a renamed PrivateUse1 backend."""

    _enum = PlatformEnum.OOT
    device_name = "custom_oot"
    device_type = "mtia"
    capabilities = PlatformCapabilities(supports_triton=True)


class NonTritonOOTPlatform(SRTPlatform):
    """Non-Triton out-of-tree platform double (Neuron-like)."""

    _enum = PlatformEnum.OOT
    device_name = "non_triton_oot"
    device_type = "privateuseone"
    capabilities = PlatformCapabilities(supports_triton=False, graph_capture=True)


class _FakeDevice:
    """Minimal torch.device-shaped descriptor for CPU-only platform dispatch tests."""

    def __init__(self, device_type: str, index: int = 0):
        self.type = device_type
        self.index = index

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _FakeDevice)
            and self.type == other.type
            and self.index == other.index
        )


class _FakeTensor:
    """Minimal tensor proxy exposing custom ``device`` / ``is_cuda`` / ``is_xpu`` on CPU."""

    def __init__(
        self,
        data: torch.Tensor,
        *,
        device_type: str,
        is_cuda: bool = False,
    ):
        self._data = data
        self.device = _FakeDevice(device_type)
        self.is_cuda = is_cuda
        self.is_xpu = device_type == "xpu"

    def __getattr__(self, name: str):
        return getattr(self._data, name)

    def __getitem__(self, key):
        return self._data[key]

    def __setitem__(self, key, value):
        self._data[key] = value


class _RecordingKernel:
    """Callable ``kernel[grid](*args, **kwargs)`` stub that records launches."""

    def __init__(self):
        self.calls: list[tuple[object, tuple, dict]] = []

    def __getitem__(self, grid):
        def _launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))

        return _launch


class TestCanLaunchTritonHelper(CustomTestCase):
    """Direct contract tests for ``can_launch_triton`` and ``support_triton``."""

    def test_can_launch_triton_across_oot_and_in_tree_platforms(self):
        cpu_tensor = torch.zeros(4, device="cpu")
        meta_tensor = torch.empty(4, device="meta")
        cuda_tensor = _FakeTensor(cpu_tensor, device_type="cuda", is_cuda=True)
        xpu_tensor = _FakeTensor(cpu_tensor, device_type="xpu", is_cuda=False)
        npu_tensor = _FakeTensor(cpu_tensor, device_type="npu", is_cuda=False)
        npu_aliased_tensor = _FakeTensor(cpu_tensor, device_type="npu", is_cuda=True)
        oot_p1_tensor = _FakeTensor(
            cpu_tensor, device_type="privateuseone", is_cuda=False
        )
        oot_mtia_tensor = _FakeTensor(cpu_tensor, device_type="mtia", is_cuda=False)
        mps_tensor = _FakeTensor(cpu_tensor, device_type="mps", is_cuda=False)

        # Triton-capable OOT platforms accept non-CPU/non-meta tensors of either
        # default PrivateUse1 or renamed backend names, and reject CPU/meta.
        for platform, dev_tensor in (
            (ReferenceOOTPlatform(), oot_p1_tensor),
            (RenamedOOTPlatform(), oot_mtia_tensor),
            (RenamedOOTPlatform(), oot_p1_tensor),
        ):
            with (
                self.subTest(platform=platform.device_name, dev=dev_tensor.device.type),
                patch.object(platforms_module, "current_platform", platform),
            ):
                self.assertTrue(can_launch_triton())
                self.assertTrue(can_launch_triton(dev_tensor))
                self.assertFalse(can_launch_triton(cpu_tensor))
                self.assertFalse(can_launch_triton(meta_tensor))

        # Non-Triton OOT and CPU/MPS platforms always return False.
        for platform, dev_tensor in (
            (NonTritonOOTPlatform(), oot_p1_tensor),
            (CpuSRTPlatform(), cpu_tensor),
            (MpsSRTPlatform(), mps_tensor),
        ):
            with (
                self.subTest(platform=platform.device_name),
                patch.object(platforms_module, "current_platform", platform),
            ):
                self.assertFalse(can_launch_triton())
                self.assertFalse(can_launch_triton(dev_tensor))
                self.assertFalse(can_launch_triton(cpu_tensor))
                self.assertFalse(can_launch_triton(cuda_tensor))

        # In-tree Triton-capable platforms match their own device (and is_cuda
        # only on CUDA-alike platforms) while rejecting CPU, meta, and
        # mismatched devices (including cuda tensors on XPU/NPU/MLU).
        in_tree_cases = [
            (CudaSRTPlatform(), cuda_tensor, xpu_tensor),
            (RocmSRTPlatform(), cuda_tensor, xpu_tensor),
            (SailSRTPlatform(), cuda_tensor, xpu_tensor),
            (XpuSRTPlatform(), xpu_tensor, cuda_tensor),
            (NPUSRTPlatform(), npu_tensor, cuda_tensor),
            (NPUSRTPlatform(), npu_aliased_tensor, cuda_tensor),
            (
                MluSRTPlatform(),
                _FakeTensor(cpu_tensor, device_type="mlu"),
                cuda_tensor,
            ),
            (
                MusaSRTPlatform(),
                _FakeTensor(cpu_tensor, device_type="musa"),
                xpu_tensor,
            ),
        ]
        for platform, matching_tensor, mismatch_tensor in in_tree_cases:
            with (
                self.subTest(
                    platform=type(platform).__name__,
                    dev=matching_tensor.device.type,
                    aliased=matching_tensor.is_cuda,
                ),
                patch.object(platforms_module, "current_platform", platform),
            ):
                self.assertTrue(can_launch_triton())
                self.assertTrue(can_launch_triton(matching_tensor))
                self.assertFalse(can_launch_triton(cpu_tensor))
                self.assertFalse(can_launch_triton(meta_tensor))
                self.assertFalse(can_launch_triton(mismatch_tensor))

        # can_launch_triton_cuda_or_oot preserves in-tree .is_cuda verbatim
        # (so XPU/MLU/un-aliased NPU stay False) while enabling Triton OOT.
        cuda_or_oot_cases = [
            ("cuda_dev", CudaSRTPlatform(), cuda_tensor, True, True),
            ("rocm_dev", RocmSRTPlatform(), cuda_tensor, True, True),
            ("xpu_dev", XpuSRTPlatform(), xpu_tensor, False, False),
            (
                "mlu_dev",
                MluSRTPlatform(),
                _FakeTensor(cpu_tensor, device_type="mlu"),
                False,
                False,
            ),
            ("npu_unaliased", NPUSRTPlatform(), npu_tensor, False, False),
            ("npu_aliased", NPUSRTPlatform(), npu_aliased_tensor, False, True),
            ("oot_triton", ReferenceOOTPlatform(), oot_p1_tensor, True, True),
            ("oot_no_triton", NonTritonOOTPlatform(), oot_p1_tensor, False, False),
            ("cpu", CpuSRTPlatform(), cpu_tensor, False, False),
            ("mps", MpsSRTPlatform(), mps_tensor, False, False),
        ]
        for label, platform, dev_tensor, exp_no_arg, exp_tensor in cuda_or_oot_cases:
            with (
                self.subTest(cuda_or_oot=label),
                patch.object(platforms_module, "current_platform", platform),
            ):
                self.assertEqual(can_launch_triton_cuda_or_oot(), exp_no_arg)
                self.assertEqual(can_launch_triton_cuda_or_oot(dev_tensor), exp_tensor)
                self.assertFalse(can_launch_triton_cuda_or_oot(cpu_tensor))
                self.assertFalse(can_launch_triton_cuda_or_oot(meta_tensor))

        # Cross-device cuda_tensor is rejected by can_launch_triton_cuda_or_oot
        # on non-CUDA-alike platforms (XPU, NPU, MLU).
        for platform in (XpuSRTPlatform(), NPUSRTPlatform(), MluSRTPlatform()):
            with (
                self.subTest(cross_device_cuda_or_oot=type(platform).__name__),
                patch.object(platforms_module, "current_platform", platform),
            ):
                self.assertFalse(can_launch_triton_cuda_or_oot(cuda_tensor))

    def test_torch_compile_fullgraph_zero_breaks_and_fresh_import_isolation(self):
        # 1. Both True and False branches trace cleanly under fullgraph=True
        #    with distinct outputs verifying which branch executed.
        def _branch_on_platform(x: torch.Tensor) -> torch.Tensor:
            y = x * 2
            if can_launch_triton() and can_launch_triton_cuda_or_oot():
                return y + 10
            return y + 1

        def _branch_on_tensor(x: torch.Tensor) -> torch.Tensor:
            y = x * 2
            if can_launch_triton(y) or can_launch_triton_cuda_or_oot(y):
                return y + 10
            return y + 1

        for label, platform, fn, expected in (
            ("oot_true_branch", ReferenceOOTPlatform(), _branch_on_platform, 12.0),
            ("oot_false_branch", NonTritonOOTPlatform(), _branch_on_platform, 3.0),
            ("cuda_true_branch", CudaSRTPlatform(), _branch_on_platform, 12.0),
            ("tensor_cpu_false", ReferenceOOTPlatform(), _branch_on_tensor, 3.0),
        ):
            torch._dynamo.reset()
            with (
                self.subTest(dynamo=label),
                patch.object(platforms_module, "current_platform", platform),
            ):
                expl = torch._dynamo.explain(fn)(torch.ones(4))
                self.assertEqual(expl.graph_count, 1)
                self.assertEqual(expl.graph_break_count, 0)
                compiled = torch.compile(fn, fullgraph=True, backend="eager")
                out = compiled(torch.ones(4))
                self.assertTrue(torch.equal(out, torch.full((4,), expected)))

        # 2. Importing platforms.triton and the pure kernels/ops modules in a
        #    fresh Python process must not eagerly resolve _current_platform.
        check_code = (
            "import importlib\n"
            "import sglang.srt.platforms as p\n"
            "assert p._current_platform is None\n"
            "mods = [\n"
            "    'sglang.srt.platforms.triton',\n"
            "    'sglang.kernels.ops.kvcache.copy_pages',\n"
            "    'sglang.kernels.ops.kvcache.zero_pages',\n"
            "    'sglang.kernels.ops.layernorm.rmsnorm_fp32',\n"
            "    'sglang.kernels.ops.mamba.sconv_tracking',\n"
            "    'sglang.kernels.ops.memory.virtual_slot',\n"
            "    'sglang.kernels.ops.speculative.dflash',\n"
            "    'sglang.kernels.ops.speculative.lilicorr',\n"
            "    'sglang.kernels.ops.speculative.ragged_verify_kernels',\n"
            "]\n"
            "for m in mods:\n"
            "    importlib.import_module(m)\n"
            "    assert p._current_platform is None, (m, p._current_platform)\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", check_code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_dynamic_platform_patch_on_either_module_takes_effect(self):
        with patch.object(platforms_module, "current_platform", ReferenceOOTPlatform()):
            self.assertTrue(can_launch_triton())
            self.assertTrue(support_triton("ref_attn"))
            self.assertFalse(support_triton("torch_native"))
            self.assertFalse(support_triton("intel_amx"))
            self.assertIs(
                triton_utils.current_platform, platforms_module.current_platform
            )

        with patch.object(platforms_module, "current_platform", NonTritonOOTPlatform()):
            self.assertFalse(can_launch_triton())
            self.assertFalse(support_triton("ref_attn"))

        # Existing tests patch sglang.srt.utils.triton_utils.current_platform directly.
        with patch.object(
            triton_utils,
            "current_platform",
            SimpleNamespace(
                capabilities=PlatformCapabilities(supports_triton=True),
                is_out_of_tree=lambda: True,
            ),
        ):
            self.assertTrue(can_launch_triton())
            self.assertTrue(support_triton("custom_oot"))


class TestMemCacheAllocationTritonGating(CustomTestCase):
    """Tests for ``get_last_loc`` and ``assign_req_to_token_pool_func``."""

    def test_get_last_loc_honors_supports_triton_and_preserves_in_tree(self):
        req_to_token = torch.tensor(
            [[10, 20, 30, 40], [50, 60, 70, 80]], dtype=torch.int32
        )
        req_pool_indices = torch.tensor([0, 1], dtype=torch.int64)
        prefix_lens = torch.tensor([3, 0], dtype=torch.int64)

        # Non-Triton OOT falls back to get_last_loc_torch (never calls Triton).
        with (
            patch.object(platforms_module, "current_platform", NonTritonOOTPlatform()),
            patch.object(
                allocation_mod,
                "attention_backends",
                return_value=("neuron_attn", "neuron_attn"),
            ),
            patch.object(allocation_mod, "_is_hip", False),
            patch.object(allocation_mod, "_is_npu", False),
            patch.object(
                allocation_mod,
                "get_last_loc_triton",
                side_effect=AssertionError("Triton should not run"),
            ),
        ):
            out = allocation_mod.get_last_loc(
                req_to_token, req_pool_indices, prefix_lens
            )
            self.assertTrue(torch.equal(out, torch.tensor([30, -1], dtype=torch.int64)))

        # Triton-capable OOT and CUDA dispatch to get_last_loc_triton on device
        # tensors, and fall back to get_last_loc_torch on CPU tensors.
        for platform, backends, dev_type, is_cuda_flag in (
            (ReferenceOOTPlatform(), ("ref_attn", "ref_attn"), "privateuseone", False),
            (CudaSRTPlatform(), ("fa3", "fa3"), "cuda", True),
        ):
            req_dev = _FakeTensor(
                req_to_token, device_type=dev_type, is_cuda=is_cuda_flag
            )
            with (
                self.subTest(platform=platform.device_name),
                patch.object(platforms_module, "current_platform", platform),
                patch.object(
                    allocation_mod, "attention_backends", return_value=backends
                ),
                patch.object(allocation_mod, "_is_hip", False),
                patch.object(allocation_mod, "_is_npu", False),
                patch.object(
                    allocation_mod, "get_last_loc_triton", return_value="triton_path"
                ) as mock_triton,
            ):
                self.assertEqual(
                    allocation_mod.get_last_loc(req_dev, req_pool_indices, prefix_lens),
                    "triton_path",
                )
                mock_triton.assert_called_once()

            with (
                self.subTest(platform=platform.device_name, tensor="cpu_fallback"),
                patch.object(platforms_module, "current_platform", platform),
                patch.object(
                    allocation_mod, "attention_backends", return_value=backends
                ),
                patch.object(allocation_mod, "_is_hip", False),
                patch.object(allocation_mod, "_is_npu", False),
                patch.object(
                    allocation_mod,
                    "get_last_loc_triton",
                    side_effect=AssertionError("CPU tensor should stay on torch"),
                ),
            ):
                out = allocation_mod.get_last_loc(
                    req_to_token, req_pool_indices, prefix_lens
                )
                self.assertTrue(
                    torch.equal(out, torch.tensor([30, -1], dtype=torch.int64))
                )

        # NPU ascend stays on torch; HIP/NPU non-ascend stays on triton_safe;
        # CPU intel_amx now takes the torch path (main launched get_last_loc_triton
        # on CPU tensors).
        with (
            patch.object(platforms_module, "current_platform", NPUSRTPlatform()),
            patch.object(
                allocation_mod, "attention_backends", return_value=("ascend", "ascend")
            ),
            patch.object(allocation_mod, "_is_hip", False),
            patch.object(allocation_mod, "_is_npu", True),
            patch.object(
                allocation_mod,
                "get_last_loc_triton_safe",
                side_effect=AssertionError("ascend should stay on torch"),
            ),
        ):
            out = allocation_mod.get_last_loc(
                req_to_token, req_pool_indices, prefix_lens
            )
            self.assertTrue(torch.equal(out, torch.tensor([30, -1], dtype=torch.int64)))

        req_hip = _FakeTensor(req_to_token, device_type="cuda", is_cuda=True)
        with (
            patch.object(platforms_module, "current_platform", RocmSRTPlatform()),
            patch.object(
                allocation_mod, "attention_backends", return_value=("aiter", "aiter")
            ),
            patch.object(allocation_mod, "_is_hip", True),
            patch.object(allocation_mod, "_is_npu", False),
            patch.object(
                allocation_mod,
                "get_last_loc_triton_safe",
                return_value="triton_safe",
            ) as mock_safe,
        ):
            self.assertEqual(
                allocation_mod.get_last_loc(req_hip, req_pool_indices, prefix_lens),
                "triton_safe",
            )
            mock_safe.assert_called_once()

        with (
            patch.object(platforms_module, "current_platform", CpuSRTPlatform()),
            patch.object(
                allocation_mod,
                "attention_backends",
                return_value=("intel_amx", "intel_amx"),
            ),
            patch.object(allocation_mod, "_is_hip", False),
            patch.object(allocation_mod, "_is_npu", False),
        ):
            out = allocation_mod.get_last_loc(
                req_to_token, req_pool_indices, prefix_lens
            )
            self.assertTrue(torch.equal(out, torch.tensor([30, -1], dtype=torch.int64)))

    def test_assign_req_to_token_pool_torch_fallback_and_triton_dispatch(self):
        # Verify exact writes on NonTritonOOTPlatform including empty rows,
        # non-monotonic row indices, and int64 -> int32 cast.
        req_to_token = torch.full((4, 8), -1, dtype=torch.int32)
        req_pool_indices = torch.tensor([3, 1, 0], dtype=torch.int32)
        start_offset = torch.tensor([2, 4, 1], dtype=torch.int32)
        end_offset = torch.tensor([5, 4, 3], dtype=torch.int32)  # lengths: 3, 0, 2
        out_cache_loc = torch.tensor([101, 102, 103, 201, 202], dtype=torch.int64)

        fake_non_triton_pool = _FakeTensor(
            req_to_token, device_type="privateuseone", is_cuda=False
        )
        recorder = _RecordingKernel()
        with (
            patch.object(platforms_module, "current_platform", NonTritonOOTPlatform()),
            patch.object(allocation_mod, "_is_cpu", False),
            patch.object(allocation_mod, "assign_req_to_token_pool", recorder),
        ):
            allocation_mod.assign_req_to_token_pool_func(
                req_pool_indices,
                fake_non_triton_pool,
                start_offset,
                end_offset,
                out_cache_loc,
                batch_size=3,
            )
        self.assertEqual(len(recorder.calls), 0)
        self.assertEqual(req_to_token[3, 2:5].tolist(), [101, 102, 103])
        self.assertEqual(req_to_token[1].tolist(), [-1] * 8)
        self.assertEqual(req_to_token[0, 1:3].tolist(), [201, 202])

        # Edge cases on assign_req_to_token_pool_torch: batch_size=0,
        # kv_end < kv_start (no-op), short out_cache_loc / short index tensor raise ValueError.
        allocation_mod.assign_req_to_token_pool_torch(
            req_pool_indices,
            req_to_token,
            start_offset,
            end_offset,
            out_cache_loc,
            batch_size=0,
        )
        pool_neg = torch.full((2, 6), -1, dtype=torch.int32)
        allocation_mod.assign_req_to_token_pool_torch(
            torch.tensor([0, 1], dtype=torch.int32),
            pool_neg,
            torch.tensor([4, 1], dtype=torch.int32),
            torch.tensor([2, 3], dtype=torch.int32),
            torch.tensor([77, 88], dtype=torch.int32),
            batch_size=2,
        )
        self.assertEqual(pool_neg[0].tolist(), [-1] * 6)
        self.assertEqual(pool_neg[1, 1:3].tolist(), [77, 88])

        with self.assertRaisesRegex(ValueError, "out_cache_loc too short"):
            allocation_mod.assign_req_to_token_pool_torch(
                torch.tensor([0, 1], dtype=torch.int32),
                torch.full((2, 6), -1, dtype=torch.int32),
                torch.tensor([0, 0], dtype=torch.int32),
                torch.tensor([2, 3], dtype=torch.int32),
                torch.tensor([10, 20, 99], dtype=torch.int32),
                batch_size=2,
            )
        with self.assertRaisesRegex(ValueError, "batch_size=3"):
            allocation_mod.assign_req_to_token_pool_torch(
                torch.tensor([0, 1], dtype=torch.int32),
                torch.full((2, 6), -1, dtype=torch.int32),
                torch.tensor([0, 0], dtype=torch.int32),
                torch.tensor([1, 1], dtype=torch.int32),
                torch.tensor([10, 20], dtype=torch.int32),
                batch_size=3,
            )

        # Triton-capable OOT and CUDA with device tensors launch the Triton kernel.
        for platform, dev_type, is_cuda_flag in (
            (ReferenceOOTPlatform(), "privateuseone", False),
            (CudaSRTPlatform(), "cuda", True),
        ):
            recorder = _RecordingKernel()
            fake_pool = _FakeTensor(
                req_to_token, device_type=dev_type, is_cuda=is_cuda_flag
            )
            with (
                self.subTest(platform=platform.device_name),
                patch.object(platforms_module, "current_platform", platform),
                patch.object(allocation_mod, "_is_cpu", False),
                patch.object(allocation_mod, "assign_req_to_token_pool", recorder),
            ):
                allocation_mod.assign_req_to_token_pool_func(
                    req_pool_indices,
                    fake_pool,
                    start_offset,
                    end_offset,
                    out_cache_loc,
                    batch_size=3,
                )
            self.assertEqual(len(recorder.calls), 1)
            self.assertEqual(recorder.calls[0][0], (3,))


class TestKVPageAndVirtualSlotTritonGating(CustomTestCase):
    """Tests for ``copy_pages``, ``zero_pages``, ``bind_zero_pages``, and ``virtual_slot``."""

    def test_copy_and_zero_pages_dispatch_by_supports_triton(self):
        raw_cpu = torch.arange(32, dtype=torch.uint8)
        src_pages = torch.tensor([0], dtype=torch.int64)
        dst_pages = torch.tensor([1], dtype=torch.int64)

        # Non-Triton OOT falls back to torch copy & zero cleanly.
        raw_oot_off = _FakeTensor(
            raw_cpu.clone(), device_type="privateuseone", is_cuda=False
        )
        rec_copy = _RecordingKernel()
        with (
            patch.object(platforms_module, "current_platform", NonTritonOOTPlatform()),
            patch.object(copy_pages_mod, "_copy_pages_kernel", rec_copy),
        ):
            copy_pages_mod.copy_pages(raw_oot_off, dst_pages, src_pages, 4, 8)
        self.assertEqual(len(rec_copy.calls), 0)
        self.assertTrue(torch.equal(raw_oot_off._data[8:16], raw_oot_off._data[0:8]))

        # Triton-capable OOT and CUDA dispatch to _copy_pages_kernel and _zero_pages_kernel.
        for platform, dev_type, is_cuda_flag in (
            (ReferenceOOTPlatform(), "privateuseone", False),
            (CudaSRTPlatform(), "cuda", True),
        ):
            rec_copy = _RecordingKernel()
            rec_zero = _RecordingKernel()
            rec_bind_zero = _RecordingKernel()
            raw_dev = _FakeTensor(
                raw_cpu.clone(), device_type=dev_type, is_cuda=is_cuda_flag
            )
            v2p = torch.full((4,), -1, dtype=torch.int64)
            p2v = torch.full((4,), -1, dtype=torch.int64)
            with (
                self.subTest(platform=platform.device_name),
                patch.object(platforms_module, "current_platform", platform),
                patch.object(copy_pages_mod, "_copy_pages_kernel", rec_copy),
                patch.object(zero_pages_mod, "_zero_pages_kernel", rec_zero),
                patch.object(zero_pages_mod, "_bind_zero_pages_kernel", rec_bind_zero),
            ):
                copy_pages_mod.copy_pages(raw_dev, dst_pages, src_pages, 4, 8)
                zero_pages_mod.zero_pages(raw_dev, dst_pages, 4, 8)
                zero_pages_mod.bind_zero_pages(
                    raw_dev,
                    src_pages,
                    v2p,
                    p2v,
                    num_pages=4,
                    page_bytes=8,
                    pages=dst_pages,
                )
            self.assertEqual(len(rec_copy.calls), 1)
            self.assertEqual(len(rec_zero.calls), 1)
            self.assertEqual(len(rec_bind_zero.calls), 1)

        # CPU tensors on ReferenceOOTPlatform stay on torch fallback.
        rec_zero = _RecordingKernel()
        raw_plain_cpu = torch.ones(32, dtype=torch.uint8)
        with (
            patch.object(platforms_module, "current_platform", ReferenceOOTPlatform()),
            patch.object(zero_pages_mod, "_zero_pages_kernel", rec_zero),
        ):
            zero_pages_mod.zero_pages(raw_plain_cpu, dst_pages, 4, 8)
        self.assertEqual(len(rec_zero.calls), 0)
        self.assertTrue(torch.all(raw_plain_cpu[8:16] == 0))

    def test_virtual_slot_ops_dispatch_by_supports_triton(self):
        v_pages_cpu = torch.tensor([1, 2], dtype=torch.int64)
        p_pages_cpu = torch.tensor([3, 4], dtype=torch.int64)
        v2p = torch.full((8,), -1, dtype=torch.int64)
        p2v = torch.full((8,), -1, dtype=torch.int64)

        # CPU fallback works cleanly on NonTritonOOTPlatform.
        with patch.object(platforms_module, "current_platform", NonTritonOOTPlatform()):
            phys = virtual_slot_mod.alloc_bind_inplace(v_pages_cpu, v2p, p2v, 2)
            self.assertEqual(phys.tolist(), [2, 3])
            self.assertEqual(v2p[1:3].tolist(), [2, 3])
            freed = virtual_slot_mod.free_unbind_inplace(v_pages_cpu, v2p, p2v)
            self.assertEqual(freed.tolist(), [2, 3])
            virtual_slot_mod.bind_inplace(v_pages_cpu, p_pages_cpu, v2p, p2v)
            self.assertEqual(v2p[1:3].tolist(), [3, 4])
            out = torch.zeros(2, dtype=torch.int64)
            virtual_slot_mod.translate_token_ids(
                loc=v_pages_cpu, v2p=v2p, out=out, page_size=1
            )
            self.assertEqual(out.tolist(), [3, 4])
            target = torch.zeros(5, dtype=torch.int64)
            virtual_slot_mod.expand_page_mapping(
                torch.tensor([0, 2, 3], dtype=torch.int64), target, 2
            )
            self.assertEqual(target.tolist(), [0, 0, 4, 5, -1])

        # Triton-capable OOT and CUDA dispatch to Triton kernels on device tensors.
        for platform, dev_type, is_cuda_flag in (
            (ReferenceOOTPlatform(), "privateuseone", False),
            (CudaSRTPlatform(), "cuda", True),
        ):
            rec_alloc = _RecordingKernel()
            rec_free = _RecordingKernel()
            rec_bind = _RecordingKernel()
            rec_trans = _RecordingKernel()
            rec_expand = _RecordingKernel()
            v_dev = _FakeTensor(v_pages_cpu, device_type=dev_type, is_cuda=is_cuda_flag)
            out_dev = _FakeTensor(
                torch.zeros(2, dtype=torch.int64),
                device_type=dev_type,
                is_cuda=is_cuda_flag,
            )
            target_dev = _FakeTensor(
                torch.zeros(5, dtype=torch.int64),
                device_type=dev_type,
                is_cuda=is_cuda_flag,
            )
            real_empty = torch.empty
            with (
                self.subTest(platform=platform.device_name),
                patch.object(platforms_module, "current_platform", platform),
                patch.object(virtual_slot_mod, "alloc_bind_inplace_kernel", rec_alloc),
                patch.object(virtual_slot_mod, "free_unbind_inplace_kernel", rec_free),
                patch.object(virtual_slot_mod, "bind_inplace_kernel", rec_bind),
                patch.object(virtual_slot_mod, "translate_token_ids_kernel", rec_trans),
                patch.object(
                    virtual_slot_mod, "expand_page_mapping_kernel", rec_expand
                ),
                patch.object(
                    virtual_slot_mod.torch,
                    "empty",
                    side_effect=lambda *a, **kw: real_empty(*a, dtype=kw.get("dtype")),
                ),
            ):
                virtual_slot_mod.alloc_bind_inplace(v_dev, v2p, p2v, 2)
                virtual_slot_mod.free_unbind_inplace(v_dev, v2p, p2v)
                virtual_slot_mod.bind_inplace(v_dev, p_pages_cpu, v2p, p2v)
                virtual_slot_mod.translate_token_ids(
                    loc=v_dev, v2p=v2p, out=out_dev, page_size=1
                )
                virtual_slot_mod.expand_page_mapping(
                    torch.tensor([0, 2, 3], dtype=torch.int64), target_dev, 2
                )
            self.assertEqual(len(rec_alloc.calls), 1)
            self.assertEqual(len(rec_free.calls), 1)
            self.assertEqual(len(rec_bind.calls), 1)
            self.assertEqual(len(rec_trans.calls), 1)
            self.assertEqual(len(rec_expand.calls), 1)


class TestSamplingAndSpeculativeTritonGating(CustomTestCase):
    """Tests for logit_bias, logprob_processor, DFlash, LiLiCorr, ragged verify, and kernels."""

    def test_logit_bias_dispatches_triton_on_oot_and_preserves_in_tree(self):
        rows = logit_bias_mod.LogitBiasRows(
            rows=torch.tensor([0], dtype=torch.int64),
            token_ids=torch.tensor([2], dtype=torch.int64),
            values=torch.tensor([1.5], dtype=torch.float32),
        )
        logits_cpu = torch.zeros((2, 4), dtype=torch.float32)

        # Torch fallback on CPU tensor produces exact bias addition.
        with patch.object(platforms_module, "current_platform", ReferenceOOTPlatform()):
            rows.apply(logits_cpu, rows_per_request=1)
        self.assertAlmostEqual(float(logits_cpu[0, 2]), 1.5)
        self.assertAlmostEqual(float(logits_cpu[1, 2]), 0.0)

        # Device tensor on ReferenceOOTPlatform dispatches to Triton add/gather.
        logits_oot = _FakeTensor(
            torch.zeros((2, 4), dtype=torch.float32),
            device_type="privateuseone",
            is_cuda=False,
        )
        offsets_oot = _FakeTensor(
            torch.tensor([0], dtype=torch.int32),
            device_type="privateuseone",
            is_cuda=False,
        )
        counts_cpu = torch.tensor([1], dtype=torch.int32)
        store = logit_bias_mod.LogitBiasStore(2, device="cpu")
        store.write([0], [logit_bias_mod.LogitBiasEntries.parse({"2": 1.5})])

        mock_add = MagicMock()
        mock_gather = MagicMock(
            return_value=(
                torch.tensor([0], dtype=torch.int64),
                torch.tensor([2], dtype=torch.int64),
                torch.tensor([1.5], dtype=torch.float32),
            )
        )
        with (
            patch.object(platforms_module, "current_platform", ReferenceOOTPlatform()),
            patch.object(logit_bias_mod, "_is_cuda", False),
            patch.object(logit_bias_mod, "_is_hip", False),
            patch.object(
                logit_bias_mod,
                "_get_triton_logit_bias_ops",
                return_value=(mock_add, mock_gather),
            ),
        ):
            rows.apply(logits_oot, rows_per_request=1)
            gathered = store.gather(np.array([0]), offsets_oot, counts_cpu)
        mock_add.assert_called_once()
        mock_gather.assert_called_once()
        self.assertEqual(gathered.token_ids.tolist(), [2])

        # NonTritonOOTPlatform, XPU, and NPU (even aliased) do not dispatch to Triton.
        for platform, dev_type, aliased in (
            (NonTritonOOTPlatform(), "privateuseone", False),
            (XpuSRTPlatform(), "xpu", False),
            (NPUSRTPlatform(), "npu", False),
            (NPUSRTPlatform(), "npu", True),
        ):
            t_dev = _FakeTensor(logits_cpu, device_type=dev_type, is_cuda=aliased)
            with (
                self.subTest(platform=type(platform).__name__, aliased=aliased),
                patch.object(platforms_module, "current_platform", platform),
                patch.object(logit_bias_mod, "_is_cuda", False),
                patch.object(logit_bias_mod, "_is_hip", False),
            ):
                self.assertFalse(logit_bias_mod._can_use_triton_logit_bias(t_dev))

        # Lazy import path _get_triton_logit_bias_ops loads and caches both ops.
        with (
            patch.object(logit_bias_mod, "_add_logit_bias", None),
            patch.object(logit_bias_mod, "_gather_logit_bias", None),
        ):
            add_op, gather_op = logit_bias_mod._get_triton_logit_bias_ops()
            self.assertTrue(callable(add_op))
            self.assertTrue(callable(gather_op))
            add_op2, gather_op2 = logit_bias_mod._get_triton_logit_bias_ops()
            self.assertIs(add_op2, add_op)
            self.assertIs(gather_op2, gather_op)

        # CUDA behavior is unchanged.
        t_cuda = _FakeTensor(logits_cpu, device_type="cuda", is_cuda=True)
        with (
            patch.object(platforms_module, "current_platform", CudaSRTPlatform()),
            patch.object(logit_bias_mod, "_is_cuda", True),
            patch.object(logit_bias_mod, "_is_hip", False),
        ):
            self.assertTrue(logit_bias_mod._can_use_triton_logit_bias(t_cuda))
            self.assertFalse(logit_bias_mod._can_use_triton_logit_bias(logits_cpu))

    def test_dflash_worker_supports_dflash_triton_helper(self):
        from sglang.srt.speculative import dflash_worker_v2 as dflash_worker_mod

        cases = [
            ("cuda", CudaSRTPlatform(), True, False, False, True),
            ("hip", RocmSRTPlatform(), False, True, False, True),
            ("xpu", XpuSRTPlatform(), False, False, True, True),
            ("oot_triton", ReferenceOOTPlatform(), False, False, False, True),
            ("oot_no_triton", NonTritonOOTPlatform(), False, False, False, False),
            ("npu", NPUSRTPlatform(), False, False, False, False),
            ("cpu", CpuSRTPlatform(), False, False, False, False),
            ("mps", MpsSRTPlatform(), False, False, False, False),
            ("mlu", MluSRTPlatform(), False, False, False, False),
        ]
        for label, platform, cuda_v, hip_v, xpu_v, expected in cases:
            with (
                self.subTest(case=label),
                patch.object(platforms_module, "current_platform", platform),
                patch.object(dflash_worker_mod, "is_cuda", return_value=cuda_v),
                patch.object(dflash_worker_mod, "is_hip", return_value=hip_v),
                patch.object(dflash_worker_mod, "is_xpu", return_value=xpu_v),
            ):
                self.assertEqual(dflash_worker_mod._supports_dflash_triton(), expected)

    def test_speculative_triton_kernels_dispatch_on_oot_and_fallback_on_non_triton(
        self,
    ):
        candidates_cpu = torch.tensor([[1, 2, 3, 4]], dtype=torch.int64)
        target_cpu = torch.tensor([[2, 3, 9, 0]], dtype=torch.int64)

        # DFlash accept/bonus fallback on NonTritonOOTPlatform computes exact result.
        with patch.object(platforms_module, "current_platform", NonTritonOOTPlatform()):
            n_corr, bonus = dflash_kernels_mod.compute_dflash_correct_drafts_and_bonus(
                candidates=candidates_cpu, target_predict=target_cpu
            )
        self.assertEqual(n_corr.tolist(), [2])
        self.assertEqual(bonus.tolist(), [9])

        # DFlash accept/bonus dispatches to Triton kernel on ReferenceOOTPlatform & CUDA.
        real_empty = torch.empty
        for platform, dev_type, is_cuda_flag in (
            (ReferenceOOTPlatform(), "privateuseone", False),
            (CudaSRTPlatform(), "cuda", True),
        ):
            rec = _RecordingKernel()
            cand_dev = _FakeTensor(
                candidates_cpu, device_type=dev_type, is_cuda=is_cuda_flag
            )
            with (
                self.subTest(op="dflash", platform=platform.device_name),
                patch.object(platforms_module, "current_platform", platform),
                patch.object(
                    dflash_kernels_mod,
                    "_fused_correct_drafts_and_bonus_kernel",
                    rec,
                ),
                patch.object(
                    dflash_kernels_mod.torch,
                    "empty",
                    side_effect=lambda *a, **kw: real_empty(*a, dtype=kw.get("dtype")),
                ),
            ):
                dflash_kernels_mod.compute_dflash_correct_drafts_and_bonus(
                    candidates=cand_dev, target_predict=target_cpu
                )
            self.assertEqual(len(rec.calls), 1)

        # Ragged verify BuildQoIndptr & PadVerifyLayout dispatch via can_launch_triton.
        vl_cpu = torch.tensor([2, 3], dtype=torch.int32)
        with patch.object(platforms_module, "current_platform", NonTritonOOTPlatform()):
            res = ragged_verify_mod.BuildQoIndptr.execute(verify_lens=vl_cpu)
        self.assertEqual(res.qo_indptr.tolist(), [0, 2, 5])
        self.assertEqual(res.extend_start_loc.tolist(), [0, 2])

        vl_oot = _FakeTensor(vl_cpu, device_type="privateuseone", is_cuda=False)
        with (
            patch.object(platforms_module, "current_platform", ReferenceOOTPlatform()),
            patch.object(
                ragged_verify_mod.BuildQoIndptr,
                "triton",
                return_value="triton_qo",
            ) as mock_qo,
            patch.object(
                ragged_verify_mod.PadVerifyLayout,
                "triton",
                return_value="triton_pad",
            ) as mock_pad,
        ):
            self.assertEqual(
                ragged_verify_mod.BuildQoIndptr.execute(verify_lens=vl_oot),
                "triton_qo",
            )
            self.assertEqual(
                ragged_verify_mod.PadVerifyLayout.execute(verify_lens=vl_oot),
                "triton_pad",
            )
        mock_qo.assert_called_once()
        mock_pad.assert_called_once()

        # LiLiCorr topk_lse & sample_path dispatch to Triton on ReferenceOOTPlatform
        # and fall back to torch on NonTritonOOTPlatform.
        logits_cpu = torch.randn((2, 16), dtype=torch.float32)
        with patch.object(platforms_module, "current_platform", NonTritonOOTPlatform()):
            vals, ids, lse = lilicorr_mod.lilicorr_topk_lse(logits_cpu, 4)
            self.assertEqual(vals.shape, (2, 4))
            self.assertEqual(ids.shape, (2, 4))
            self.assertEqual(lse.shape, (2,))

        logits_oot = _FakeTensor(logits_cpu, device_type="privateuseone", is_cuda=False)
        rec_scan = _RecordingKernel()
        real_full = torch.full
        real_zeros = torch.zeros
        with (
            patch.object(platforms_module, "current_platform", ReferenceOOTPlatform()),
            patch.object(lilicorr_mod, "_tiled_scan", rec_scan),
            patch.object(lilicorr_mod, "_tiled_select", _RecordingKernel()),
            patch.object(
                lilicorr_mod.torch,
                "full",
                side_effect=lambda *a, **kw: real_full(*a, dtype=kw.get("dtype")),
            ),
            patch.object(
                lilicorr_mod.torch,
                "zeros",
                side_effect=lambda *a, **kw: real_zeros(*a, dtype=kw.get("dtype")),
            ),
            patch.object(
                lilicorr_mod.torch,
                "empty",
                side_effect=lambda *a, **kw: real_empty(*a, dtype=kw.get("dtype")),
            ),
        ):
            lilicorr_mod.lilicorr_topk_lse(logits_oot, 4)
        self.assertEqual(len(rec_scan.calls), 1)

        # lilicorr_sample_path selects selector_walk_triton on OOT device scores.
        scores_oot = _FakeTensor(
            torch.zeros((1, 2, 4), dtype=torch.float32),
            device_type="privateuseone",
            is_cuda=False,
        )
        with (
            patch.object(platforms_module, "current_platform", ReferenceOOTPlatform()),
            patch.object(lilicorr_mod, "_lattice_scores", return_value=scores_oot),
            patch.object(
                lilicorr_mod, "selector_walk_triton", return_value="triton_walk"
            ) as mock_walk,
        ):
            self.assertEqual(
                lilicorr_mod.lilicorr_sample_path(
                    torch.zeros(1),
                    torch.zeros(1),
                    torch.zeros(1),
                    torch.zeros(1),
                    torch.zeros(1),
                    torch.zeros(1, dtype=torch.bool),
                ),
                "triton_walk",
            )
        mock_walk.assert_called_once()

    def test_layernorm_and_sconv_kernel_device_asserts_accept_oot_triton(self):
        # gemma_qkv_rmsnorm: passes assert on ReferenceOOTPlatform, CUDA, XPU;
        # raises AssertionError on NonTritonOOTPlatform and CPU tensors.
        q_cpu = torch.randn((2, 16), dtype=torch.bfloat16)
        k_cpu = torch.randn((2, 16), dtype=torch.bfloat16)
        v_cpu = torch.randn((2, 16), dtype=torch.bfloat16)
        w_cpu = torch.ones((8,), dtype=torch.bfloat16)

        for platform, dev_type, is_cuda_flag in (
            (ReferenceOOTPlatform(), "privateuseone", False),
            (CudaSRTPlatform(), "cuda", True),
            (XpuSRTPlatform(), "xpu", False),
        ):
            rec_g4 = _RecordingKernel()
            q_dev = _FakeTensor(q_cpu, device_type=dev_type, is_cuda=is_cuda_flag)
            k_dev = _FakeTensor(k_cpu, device_type=dev_type, is_cuda=is_cuda_flag)
            v_dev = _FakeTensor(v_cpu, device_type=dev_type, is_cuda=is_cuda_flag)
            with (
                self.subTest(op="gemma4", platform=type(platform).__name__),
                patch.object(platforms_module, "current_platform", platform),
                patch.object(gemma4_fused_ops_mod, "_gemma_qkv_rmsnorm_kernel", rec_g4),
            ):
                gemma4_fused_ops_mod.gemma_qkv_rmsnorm(
                    q_dev, k_dev, v_dev, w_cpu, w_cpu, 2, 2, 8, 1e-6
                )
            self.assertEqual(len(rec_g4.calls), 1)

        q_oot = _FakeTensor(q_cpu, device_type="privateuseone", is_cuda=False)
        with (
            patch.object(platforms_module, "current_platform", NonTritonOOTPlatform()),
            self.assertRaises(AssertionError),
        ):
            gemma4_fused_ops_mod.gemma_qkv_rmsnorm(
                q_oot, None, None, w_cpu, None, 2, 0, 8, 1e-6
            )

        # rmsnorm_fp32: passes on ReferenceOOTPlatform, rejects NonTritonOOTPlatform.
        x_oot = _FakeTensor(q_cpu, device_type="privateuseone", is_cuda=False)
        w16_oot = _FakeTensor(
            torch.ones((16,), dtype=torch.bfloat16),
            device_type="privateuseone",
            is_cuda=False,
        )
        rec_rms = _RecordingKernel()
        real_empty_like = torch.empty_like
        with (
            patch.object(platforms_module, "current_platform", ReferenceOOTPlatform()),
            patch.object(rmsnorm_fp32_mod, "_rmsnorm_fp32_kernel", rec_rms),
            patch.object(
                rmsnorm_fp32_mod.torch,
                "empty_like",
                side_effect=lambda t: real_empty_like(t._data),
            ),
        ):
            rmsnorm_fp32_mod.rmsnorm_fp32(x_oot, w16_oot, 1e-6)
        self.assertEqual(len(rec_rms.calls), 1)

        with (
            patch.object(platforms_module, "current_platform", NonTritonOOTPlatform()),
            self.assertRaises(AssertionError),
        ):
            rmsnorm_fp32_mod.rmsnorm_fp32(x_oot, w16_oot, 1e-6)

        # sconv_tracking.track_conv_indices: passes on ReferenceOOTPlatform,
        # rejects NonTritonOOTPlatform and CPU tensors.
        qsl_cpu = torch.tensor([0, 4], dtype=torch.int32)
        tsl_cpu = torch.tensor([4], dtype=torch.int32)
        out_cpu = torch.zeros((1, 2), dtype=torch.int64)
        qsl_oot = _FakeTensor(qsl_cpu, device_type="privateuseone", is_cuda=False)
        tsl_oot = _FakeTensor(tsl_cpu, device_type="privateuseone", is_cuda=False)
        out_oot = _FakeTensor(out_cpu, device_type="privateuseone", is_cuda=False)
        rec_sconv = _RecordingKernel()
        with (
            patch.object(platforms_module, "current_platform", ReferenceOOTPlatform()),
            patch.object(sconv_tracking_mod, "_track_conv_indices_kernel", rec_sconv),
        ):
            sconv_tracking_mod.fill_track_conv_indices(
                query_start_loc=qsl_oot,
                track_seqlens=tsl_oot,
                prefix_lens=None,
                output=out_oot,
                live=1,
                chunk_size=2,
            )
        self.assertEqual(len(rec_sconv.calls), 1)

        with (
            patch.object(platforms_module, "current_platform", NonTritonOOTPlatform()),
            self.assertRaises(AssertionError),
        ):
            sconv_tracking_mod.fill_track_conv_indices(
                query_start_loc=qsl_oot,
                track_seqlens=tsl_oot,
                prefix_lens=None,
                output=out_oot,
                live=1,
                chunk_size=2,
            )

    def test_kernel_device_asserts_keep_in_tree_device_checks(self):
        # On in-tree platforms the gemma4 / rmsnorm_fp32 / sconv_tracking asserts
        # accept exactly what their previous device checks did,
        # so NPU, MLU and MUSA device tensors are still rejected unless they report
        # ``is_cuda``; only supports_triton=True OOT platforms are newly accepted.
        q_cpu = torch.randn((2, 16), dtype=torch.bfloat16)
        w8 = torch.ones((8,), dtype=torch.bfloat16)
        w16 = torch.ones((16,), dtype=torch.bfloat16)
        qsl_cpu = torch.tensor([0, 4], dtype=torch.int32)
        tsl_cpu = torch.tensor([4], dtype=torch.int32)
        out_cpu = torch.zeros((1, 2), dtype=torch.int64)
        real_empty_like = torch.empty_like
        in_tree_platforms = (
            CudaSRTPlatform(),
            RocmSRTPlatform(),
            XpuSRTPlatform(),
            NPUSRTPlatform(),
            MluSRTPlatform(),
            MusaSRTPlatform(),
            SailSRTPlatform(),
            CpuSRTPlatform(),
        )
        tensor_kinds = (
            ("cuda", True),
            ("xpu", False),
            ("npu", False),
            ("npu", True),
            ("mlu", False),
            ("musa", False),
            ("musa", True),
            ("cpu", False),
        )
        for platform in in_tree_platforms:
            for dev_type, is_cuda_flag in tensor_kinds:

                def fake(t):
                    return _FakeTensor(t, device_type=dev_type, is_cuda=is_cuda_flag)

                rec = _RecordingKernel()

                def call_gemma4():
                    gemma4_fused_ops_mod.gemma_qkv_rmsnorm(
                        fake(q_cpu), fake(q_cpu), fake(q_cpu), w8, w8, 2, 2, 8, 1e-6
                    )

                def call_rmsnorm():
                    with patch.object(
                        rmsnorm_fp32_mod.torch,
                        "empty_like",
                        side_effect=lambda t: real_empty_like(t._data),
                    ):
                        rmsnorm_fp32_mod.rmsnorm_fp32(fake(q_cpu), fake(w16), 1e-6)

                def call_sconv():
                    sconv_tracking_mod.fill_track_conv_indices(
                        query_start_loc=fake(qsl_cpu),
                        track_seqlens=fake(tsl_cpu),
                        prefix_lens=None,
                        output=fake(out_cpu),
                        live=1,
                        chunk_size=2,
                    )

                # Previous checks: gemma4 ``is_cuda or is_xpu``, the others ``is_cuda``.
                for op, call, expected in (
                    ("gemma4", call_gemma4, is_cuda_flag or dev_type == "xpu"),
                    ("rmsnorm_fp32", call_rmsnorm, is_cuda_flag),
                    ("sconv_tracking", call_sconv, is_cuda_flag),
                ):
                    with (
                        self.subTest(
                            op=op,
                            platform=type(platform).__name__,
                            device=dev_type,
                            is_cuda=is_cuda_flag,
                        ),
                        patch.object(platforms_module, "current_platform", platform),
                        patch.object(
                            gemma4_fused_ops_mod, "_gemma_qkv_rmsnorm_kernel", rec
                        ),
                        patch.object(rmsnorm_fp32_mod, "_rmsnorm_fp32_kernel", rec),
                        patch.object(
                            sconv_tracking_mod, "_track_conv_indices_kernel", rec
                        ),
                    ):
                        if expected:
                            call()
                        else:
                            with self.assertRaises(AssertionError):
                                call()

    def test_spec_utils_dspark_and_logprob_processor_triton_gates(self):
        from sglang.kernels.ops.mamba import mamba_state_scatter_triton as scatter_mod
        from sglang.srt.layers import logprob_processor as lp_mod
        from sglang.srt.layers import logsumexp as lse_mod
        from sglang.srt.speculative import spec_utils as spec_utils_mod
        from sglang.srt.speculative.dspark_components import (
            dspark_worker_v2 as dspark_mod,
        )

        # 1. spec_utils._verify_commit_step_indices:
        #    Triton on ReferenceOOTPlatform + CUDA device tensor; torch fallback on NonTritonOOTPlatform.
        accept_index_cpu = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32)
        accept_lens_cpu = torch.tensor([2, 3], dtype=torch.int32)
        fake_batch = SimpleNamespace(
            mamba_track_indices=None,
            tree_cache=SimpleNamespace(page_size=1),
            seq_lens=torch.tensor([4, 5], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([4, 5], dtype=torch.int32),
            req_pool_indices=torch.tensor([0, 1], dtype=torch.int32),
        )
        with patch.object(platforms_module, "current_platform", NonTritonOOTPlatform()):
            steps, track = spec_utils_mod._verify_commit_step_indices(
                batch=fake_batch,
                accept_index=accept_index_cpu,
                accept_lens=accept_lens_cpu,
                draft_token_num=3,
            )
        self.assertEqual(steps.tolist(), [1, 2])
        self.assertIsNone(track)

        accept_index_oot = _FakeTensor(
            accept_index_cpu, device_type="privateuseone", is_cuda=False
        )
        with (
            patch.object(platforms_module, "current_platform", ReferenceOOTPlatform()),
            patch.object(
                scatter_mod,
                "fused_commit_track_indices",
                return_value=("triton_steps", None),
            ) as mock_fused,
        ):
            steps_oot, track_oot = spec_utils_mod._verify_commit_step_indices(
                batch=fake_batch,
                accept_index=accept_index_oot,
                accept_lens=accept_lens_cpu,
                draft_token_num=3,
            )
        mock_fused.assert_called_once()
        self.assertEqual(steps_oot, "triton_steps")
        self.assertIsNone(track_oot)

        # 2. dspark_worker_v2._commit_target_mamba_states_after_verify:
        #    Triton on ReferenceOOTPlatform device tensor; torch fallback on NonTritonOOTPlatform.
        fake_attn_backend = MagicMock()
        worker = SimpleNamespace(
            _need_mamba_verify_commit=True,
            verify_num_draft_tokens=3,
            target_worker=SimpleNamespace(
                model_runner=SimpleNamespace(
                    attn_backend=fake_attn_backend,
                    model=SimpleNamespace(),
                )
            ),
        )
        accept_lens_oot = _FakeTensor(
            accept_lens_cpu, device_type="privateuseone", is_cuda=False
        )
        with (
            patch.object(platforms_module, "current_platform", ReferenceOOTPlatform()),
            patch.object(
                dspark_mod,
                "get_spec",
                return_value=SimpleNamespace(speculative_eagle_topk=1),
            ),
            patch.object(
                scatter_mod,
                "fused_commit_track_indices",
                return_value=(torch.tensor([1, 2]), None),
            ) as mock_dspark_fused,
        ):
            dspark_mod.DSparkWorkerV2._commit_target_mamba_states_after_verify(
                worker,
                batch=fake_batch,
                seq_lens_pre_verify=fake_batch.seq_lens,
                seq_lens_post_verify=fake_batch.seq_lens + accept_lens_cpu,
                accept_lens=accept_lens_oot,
            )
        mock_dspark_fused.assert_called_once()
        fake_attn_backend.update_mamba_state_after_mtp_verify.assert_called_once()

        fake_attn_backend.reset_mock()
        with (
            patch.object(platforms_module, "current_platform", NonTritonOOTPlatform()),
            patch.object(
                dspark_mod,
                "get_spec",
                return_value=SimpleNamespace(speculative_eagle_topk=1),
            ),
            patch.object(
                scatter_mod,
                "fused_commit_track_indices",
                side_effect=AssertionError("Triton should not run"),
            ),
        ):
            dspark_mod.DSparkWorkerV2._commit_target_mamba_states_after_verify(
                worker,
                batch=fake_batch,
                seq_lens_pre_verify=fake_batch.seq_lens,
                seq_lens_post_verify=fake_batch.seq_lens + accept_lens_cpu,
                accept_lens=accept_lens_cpu,
            )
        fake_attn_backend.update_mamba_state_after_mtp_verify.assert_called_once()

        # 3. logprob_processor: compute_row_log_normalizer + _forward_by_chunk
        #    select Triton row_logsumexp / row_logsumexp_topk when
        #    can_launch_triton(...) is True (ReferenceOOTPlatform + CUDA device
        #    tensor), and stay on PyTorch fallback on NonTritonOOTPlatform / CPU.
        logits_row_cpu = torch.randn((2, 8), dtype=torch.float32)
        logits_row_oot = _FakeTensor(
            logits_row_cpu, device_type="privateuseone", is_cuda=False
        )
        with patch.object(platforms_module, "current_platform", NonTritonOOTPlatform()):
            row_max, row_lse = lp_mod.compute_row_log_normalizer(logits_row_cpu)
        self.assertEqual(row_max.shape, (2,))
        self.assertEqual(row_lse.shape, (2,))

        with (
            patch.object(platforms_module, "current_platform", ReferenceOOTPlatform()),
            patch.object(
                lse_mod,
                "row_logsumexp",
                return_value=(torch.zeros(2), torch.zeros(2)),
            ) as mock_lse,
        ):
            lp_mod.compute_row_log_normalizer(logits_row_oot)
        mock_lse.assert_called_once()

        processor = lp_mod.InputLogprobProcessor(vocab_size=8)
        processor.enable_fast_input_logprobs = True
        pruned_cpu = torch.randn((2, 4), dtype=torch.float32)
        pruned_oot = _FakeTensor(pruned_cpu, device_type="privateuseone", is_cuda=False)
        logits_meta = SimpleNamespace(
            sample_indices_cpu=[1],
            input_logprob_indices_cpu=[0, 1],
            extend_return_top_logprob=True,
            extend_token_ids_logprob=False,
            input_candidate_selectors=None,
            top_logprobs_nums=[2],
            token_ids_logprobs=[None],
            extend_input_logprob_token_ids_gpu=torch.tensor([1, 2], dtype=torch.int64),
            extend_seq_lens_cpu=[2],
            extend_logprob_start_lens_cpu=[0],
            extend_logprob_pruned_lens_cpu=[2],
            temp_scaled_logprobs=False,
            top_p_normalized_logprobs=False,
        )

        def _fake_get_logits(chunk_states, lm_head, meta, use_logits_buffer=False):
            return torch.randn((chunk_states.shape[0], 8), dtype=torch.float32)

        with (
            patch.object(platforms_module, "current_platform", ReferenceOOTPlatform()),
            patch.object(
                lse_mod,
                "row_logsumexp_topk",
                side_effect=lambda x, k: (
                    torch.zeros(x.shape[0]),
                    torch.zeros(x.shape[0]),
                    torch.zeros((x.shape[0], k)),
                    torch.zeros((x.shape[0], k), dtype=torch.int64),
                ),
            ) as mock_lse_topk,
        ):
            processor._forward_by_chunk(
                pruned_states=pruned_oot,
                sample_indices=torch.tensor([1], dtype=torch.int64),
                input_logprob_indices=torch.tensor([0, 1], dtype=torch.int64),
                token_to_seq_idx=[0, 0],
                lm_head=SimpleNamespace(),
                get_logits_fn=_fake_get_logits,
                logits_metadata=logits_meta,
                chunk_size=2,
            )
        mock_lse_topk.assert_called_once()

        with (
            patch.object(platforms_module, "current_platform", NonTritonOOTPlatform()),
            patch.object(
                lse_mod,
                "row_logsumexp_topk",
                side_effect=AssertionError("row_logsumexp_topk should not run"),
            ),
        ):
            processor._forward_by_chunk(
                pruned_states=pruned_oot,
                sample_indices=torch.tensor([1], dtype=torch.int64),
                input_logprob_indices=torch.tensor([0, 1], dtype=torch.int64),
                token_to_seq_idx=[0, 0],
                lm_head=SimpleNamespace(),
                get_logits_fn=_fake_get_logits,
                logits_metadata=logits_meta,
                chunk_size=2,
            )


if __name__ == "__main__":
    unittest.main()
