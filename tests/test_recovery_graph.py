"""Check the real graph matcher against a synthetic native FFV1 graph without CUDA."""
from copy import deepcopy
from contextvars import ContextVar
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as tmp:
    pkg = Path(tmp)/'swifth3'
    pkg.mkdir()
    for name in ('__init__', 'transfer', 'worker', 'recovery', 'device', 'dense', 'ffv1_seed', 'h3_direct_ffv1'):
        shutil.copy(root/'swifth3'/(name+'.py'),pkg)
    shutil.copy(root/'h3compact'/'assets.json',pkg)
    sys.path.insert(0,tmp)
    from swifth3 import dense, recovery, worker, ffv1_seed as seed, h3_direct_ffv1 as codec
    sys.path.pop(0)


class FFV1Test(unittest.TestCase):
    shape = (124, 1792, 1344, 3)

    def setUp(self):
        self.enterContext(patch.object(seed, "_DISABLED", False))
        self.enterContext(patch.dict(os.environ, PROJECTSWIFT_H3_FFV1_STATS="1"))

    def test_pass_log(self):
        raw = seed._read_log(root / "swifth3/ffv1-256.u32.xz")
        self.assertEqual(len(raw.split()), 527169)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertEqual(seed.pass_args(base, raw),
                             ["-pass:v", "2", "-passlogfile:v", str(base/"common")])
            self.assertEqual((base/"common-0.log").read_bytes(), raw)
            self.assertRaises(ValueError, seed._read_log, base/"common-0.log")
            self.assertEqual(seed.pass_args(base, None), [])

    def test_compatible_shapes_only(self):
        with patch.object(seed.shutil, "which", return_value=sys.executable), \
             patch.object(seed, "_checked_log", return_value=b"counts") as probe:
            for shape in (self.shape, (124, 672, 896, 3)):
                self.assertEqual(seed.profile(shape, 24, codec._PROFILE), b"counts")
            self.assertIsNone(seed.profile((124, 720, 1280, 3), 24, codec._PROFILE))
            self.assertIsNone(seed.profile(self.shape, 25, codec._PROFILE))
            os.environ["PROJECTSWIFT_H3_FFV1_STATS"] = "0"
            self.assertIsNone(seed.profile(self.shape, 24, codec._PROFILE))
            self.assertEqual(probe.call_count, 2)

    def test_unsupported_ffmpeg_does_not_touch_stream(self):
        with patch.object(seed.shutil, "which", return_value=sys.executable), \
             patch.object(seed, "_checked_log", side_effect=ValueError) as probe, \
             patch.object(codec, "_encode_movie", return_value="result") as encode:
            for _ in range(2):
                self.assertEqual(codec.encode_movie("", SimpleNamespace(shape=self.shape), None,
                                                     24, rgb_ready=True), "result")
                self.assertIsNone(encode.call_args.args[-1])
            probe.assert_called_once()

    def test_retry_only_replayable_input(self):
        with patch.object(seed, "profile", return_value=b"log"), \
             patch.object(codec, "_encode_movie", side_effect=[BrokenPipeError, "plain"]) as encode:
            self.assertEqual(codec.encode_shared_movie("", SimpleNamespace(shape=self.shape),
                                                       None, 24), "plain")
            self.assertEqual([call.args[-1] for call in encode.call_args_list], [b"log", None])
            self.assertTrue(seed._DISABLED)
        seed._DISABLED = False
        with patch.object(seed, "profile", return_value=b"log"), \
             patch.object(codec, "_encode_movie", side_effect=ValueError) as encode:
            self.assertRaises(ValueError, codec.encode_movie, "", SimpleNamespace(shape=self.shape),
                              None, 24, rgb_ready=True)
            encode.assert_called_once()
            self.assertTrue(seed._DISABLED)


class GraphTest(unittest.TestCase):
    def setUp(self):
        self.graph = json.loads(Path(__file__).with_name('h3_recovery_fixture.json').read_text())

    def test_resume_preserves_sampler(self):
        before = deepcopy(self.graph)
        shape, stream = worker.match(self.graph)
        self.assertEqual(shape,dict(width=1344,height=1792,frame_count=124))
        self.assertTrue(stream)
        out = worker.remap(self.graph,stream)
        self.assertIs(out['8'],self.graph['8'])
        self.assertEqual(out['8']['class_type'],'ProjectSwiftH3CheckpointSampler')
        self.assertEqual(out['16']['inputs']['samples'],['8',0])
        self.assertEqual(out['20']['class_type'],'PSH3FastMovie')
        self.assertEqual(out['20']['inputs']['audio'],['12',0])
        self.assertEqual(out['20']['inputs']['samples'],['16',0])
        self.assertNotIn('10',out)
        self.assertEqual(before,self.graph)

    def test_streamed_output_profile(self):
        # Check the deployed source with no AV or Torch dependencies on the build host.
        import ast
        tree = ast.parse((root / "swifth3/h3_direct_ffv1.py").read_text())
        flags = [item.value for node in ast.walk(tree) if isinstance(node, ast.List)
                 for item in node.elts if isinstance(item, ast.Constant) and isinstance(item.value, str)]
        for option, value in {"-slices": "256", "-context": "0", "-slicecrc": "1",
                              "-level": "3", "-coder": "range_tab", "-g": "1"}.items():
            self.assertEqual(flags.count(option), 1)
            self.assertEqual(flags[flags.index(option) + 1], value)

    def test_standard_sampler(self):
        node = self.graph['8']
        del node['inputs']['ticket']
        node['class_type'] = 'SamplerCustomAdvanced'
        _,stream = worker.match(self.graph)
        self.assertEqual(worker.remap(self.graph,stream)['8']['class_type'],'PSH3FastSampler')

    def test_skip_other_graphs(self):
        for node,name,value in [('8','ticket','bad'),('8','ticket',None),('20','fps',12),
                                ('6','steps',6),('8','extra',1),('8','latent_image',['4',0])]:
            graph = deepcopy(self.graph)
            graph[node]['inputs'][name] = value
            self.assertIsNone(worker.match(graph))
        self.graph['19'] = {'class_type':'ImageScale','inputs':{}}
        self.assertIsNone(worker.match(self.graph))


class RecoveryNormTest(unittest.TestCase):
    def setUp(self):
        self.current = ContextVar("request", default=None)
        self.current.set({"recovery": True})
        self.block = type("Block", (), {"forward": lambda _: "original"})
        self.model = SimpleNamespace(DiTBlock=self.block, _mod_scale_shift=lambda x, *a: x)
        self.combined = SimpleNamespace(block=lambda dispatch, block: "fused")
        self.torch = SimpleNamespace(__version__="2.10.0+cu130")
        self.enterContext(patch.dict(sys.modules, {
            "torch": self.torch,
            "comfy.ldm.minimax.model": self.model,
            "swifth3.fastpath": SimpleNamespace(Combined=self.combined),
        }))
        self.enterContext(patch.dict(os.environ, PROJECTSWIFT_H3_RECOVERY_NORM="1"))

    def test_request_scope_and_interrupt(self):
        original = self.block.forward
        with self.assertRaises(InterruptedError), recovery.fused_norm(self.current):
            self.assertEqual(self.block().forward(), "fused")
            token = self.current.set({"recovery": True})
            self.assertEqual(self.block().forward(), "original")
            self.current.reset(token)
            raise InterruptedError
        self.assertIs(self.block.forward, original)

    def test_disable_and_unsupported_runtime(self):
        for version, enabled, ticket in [("2.10.0+cu130", "0", True),
                                         ("2.11.0+cu130", "1", True),
                                         ("2.10.0+cu130", "1", False)]:
            self.torch.__version__ = version
            self.current.set({"recovery": ticket})
            with patch.dict(os.environ, PROJECTSWIFT_H3_RECOVERY_NORM=enabled):
                with recovery.fused_norm(self.current):
                    self.assertEqual(self.block().forward(), "original")

    def test_mismatch_disables_only_this_request(self):
        d = recovery.RecoveryNorm()
        d.eligible = Mock(return_value=True)
        d.run = Mock(side_effect=ValueError("parity"))
        for _ in range(2):
            self.assertEqual(d.norm(lambda x: x + 1, 3, None, None, []), 4)
        self.assertEqual(d.run.call_count, 1)
        self.assertEqual(d.native, 2)
        self.assertFalse(recovery.RecoveryNorm().disabled)


class AttentionTest(unittest.TestCase):
    def setUp(self):
        from contextlib import nullcontext
        self.current = ContextVar("request", default=None)
        self.current.set({"recovery": True})

        class Box:
            def __init__(self):
                self.live = True

            def peek(self):
                assert self.live
                return 1

            def take(self):
                assert self.live
                self.live = False

        class Output:
            dtype = "bf16"
            shape = (1, 24586, 7168)

            def view(self, dtype):
                return self.bits

        def output(value):
            obj = Output()
            obj.bits = value
            return obj

        self.box = Box
        self.native = output(1)
        self.good = output(1)
        self.bad = output(0)
        self.count = 0

        def original(q, k, v, *args, **kw):
            self.count += 1
            q.take()
            k.take()
            v.take()
            return self.native

        self.original = original
        self.model = SimpleNamespace(optimized_attention=original)
        attention = SimpleNamespace(attention_pytorch=original, AttentionTensorContainer=Box)
        torch = SimpleNamespace(__version__="2.10.0+cu130", int16=1, equal=lambda a, b: a == b)
        self.enterContext(patch.dict(sys.modules, {
            "torch": torch,
            "comfy.ldm.minimax": SimpleNamespace(model=self.model),
            "comfy.ldm.modules": SimpleNamespace(attention=attention),
            "comfy.model_prefetch": SimpleNamespace(pause_malloc_graph=nullcontext),
        }))
        self.enterContext(patch.dict(os.environ, PROJECTSWIFT_H3_RECOVERY_ATTN="1"))
        buf = type("Packed", (), {"device": "cuda", "__len__": lambda _: 24586})()
        self.enterContext(patch.object(dense, "packed", return_value=buf))
        self.launch = self.enterContext(patch.object(dense, "_forward", return_value=self.good))

    def call(self, **kw):
        boxes = [self.box() for _ in range(3)]
        args = dict(mask=None, skip_reshape=True, transformer_options={"minimax_h3_layout": 1})
        args.update(kw)
        value = self.model.optimized_attention(*boxes, 56, **args)
        self.assertTrue(all(not b.live for b in boxes))
        return value

    def test_attention_scope(self):
        with self.assertRaises(InterruptedError), dense.dense_attention(self.current):
            self.assertIs(self.call(), self.good)
            self.assertIs(self.call(), self.good)
            self.assertEqual(self.count, 1)
            token = self.current.set({"recovery": True})
            self.assertIs(self.call(), self.native)
            self.current.reset(token)
            raise InterruptedError
        self.assertIs(self.model.optimized_attention, self.original)

    def test_mismatch_reuses_original_result(self):
        self.launch.return_value = self.bad
        with dense.dense_attention(self.current):
            for i in range(2):
                self.assertIs(self.call(), self.native)
        self.assertEqual(self.count, 2)
        self.assertEqual(self.launch.call_count, 1)

    def test_gpu_error_after_check(self):
        self.launch.side_effect = [self.good, RuntimeError("kernel")]
        with dense.dense_attention(self.current):
            self.assertIs(self.call(), self.good)
            for i in range(2):
                self.assertIs(self.call(), self.native)
        self.assertEqual(self.count, 3)
        self.assertEqual(self.launch.call_count, 2)

    def test_attention_bypass(self):
        with dense.dense_attention(self.current):
            for kw in [dict(mask=1), dict(scale=1), dict(skip_reshape=False),
                       dict(transformer_options={}), dict(preferred_attention=SimpleNamespace(function=1)),
                       dict(transformer_options={"minimax_h3_layout": 1, "optimized_attention_override": 1})]:
                self.assertIs(self.call(**kw), self.native)
        os.environ["PROJECTSWIFT_H3_RECOVERY_ATTN"] = "0"
        with dense.dense_attention(self.current):
            self.assertIs(self.call(), self.native)
        self.launch.assert_not_called()


class ProjectionTest(unittest.TestCase):
    def setUp(self):
        from contextlib import nullcontext
        self.current = ContextVar("request", default=None)
        self.current.set({"recovery": True})
        self.native = Mock(return_value="native")
        self.linear = SimpleNamespace(forward=self.native)
        self.block = SimpleNamespace(fc1=Mock(), fc2=Mock(side_effect=lambda y: y))
        self.x = type("Rows", (), {"device": "cuda", "__len__": lambda _: 92230})()
        self.ref = SimpleNamespace(shape=(92230, 14336), dtype="bf16", view=lambda dtype: 1)
        self.good = SimpleNamespace(shape=self.ref.shape, dtype="bf16", view=lambda dtype: 1)
        self.bad = SimpleNamespace(shape=self.ref.shape, dtype="bf16", view=lambda dtype: 0)
        self.restore = Mock(side_effect=lambda fc, x: nullcontext("w"))
        self.baseline = Mock(return_value=self.ref)
        torch = SimpleNamespace(__version__="2.10.0+cu130", int16=1, equal=lambda a, b: a == b,
                                nn=SimpleNamespace(functional=SimpleNamespace(linear=self.baseline)))
        self.enterContext(patch.dict(sys.modules, {
            "torch": torch,
            "comfy": SimpleNamespace(ops=SimpleNamespace(INPUT_ACT_EAGER={"swiglu": lambda x: x})),
            "comfy.ldm.minimax.model": SimpleNamespace(MLP=self.linear),
            "comfy.model_prefetch": SimpleNamespace(pause_malloc_graph=nullcontext),
            "swifth3.fastpath": SimpleNamespace(staged=self.restore),
        }))
        self.enterContext(patch.dict(os.environ, PROJECTSWIFT_H3_RECOVERY_PAIR="1"))
        self.enterContext(patch.object(dense, "eligible_mlp", return_value=True))
        self.enterContext(patch.object(dense, "kernel"))
        self.launch = self.enterContext(patch.object(dense, "_paired", return_value=self.good))

    def test_restores_once_and_compares_once(self):
        with dense.paired_projection(self.current):
            for _ in range(2):
                self.assertIs(self.linear.forward(self.block, self.x), self.good)
        self.assertEqual(self.restore.call_count, 2)
        self.assertEqual(self.baseline.call_count, 1)
        self.assertEqual(self.block.fc2.call_count, 2)
        self.assertIs(self.linear.forward, self.native)

    def test_first_mismatch_falls_back(self):
        self.launch.return_value = self.bad
        with dense.paired_projection(self.current):
            self.assertIs(self.linear.forward(self.block, self.x), self.ref)
            self.assertEqual(self.linear.forward(self.block, self.x), "native")
        self.assertEqual(self.block.fc2.call_count, 1)
        self.assertEqual(self.launch.call_count, 1)
        self.assertEqual(self.native.call_count, 1)

    def test_never_retry_down_projection(self):
        self.block.fc2.side_effect = RuntimeError("down projection")
        with self.assertRaises(RuntimeError), dense.paired_projection(self.current):
            self.linear.forward(self.block, self.x)
        self.assertEqual(self.block.fc2.call_count, 1)
        self.native.assert_not_called()
        self.assertIs(self.linear.forward, self.native)

    def test_skip_patched_layers_and_other_requests(self):
        with dense.paired_projection(self.current):
            with patch.object(dense, "eligible_mlp", return_value=False):
                self.assertEqual(self.linear.forward(self.block, self.x), "native")
            token = self.current.set(dict(recovery=True))
            self.assertEqual(self.linear.forward(self.block, self.x), "native")
            self.current.reset(token)
        self.launch.assert_not_called()


if __name__ == '__main__':
    unittest.main()
