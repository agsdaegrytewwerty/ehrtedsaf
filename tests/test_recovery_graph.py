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
    for name in ('__init__', 'transfer', 'worker', 'recovery'):
        shutil.copy(root/'swifth3'/(name+'.py'),pkg)
    shutil.copy(root/'h3compact'/'assets.json',pkg)
    sys.path.insert(0,tmp)
    from swifth3 import recovery, worker
    sys.path.pop(0)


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


if __name__ == '__main__':
    unittest.main()
