"""Check the real graph matcher against a synthetic native FFV1 graph without CUDA."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as tmp:
    pkg = Path(tmp)/'swifth3'
    pkg.mkdir()
    for name in ('__init__', 'transfer', 'worker', 'recovery'):
        shutil.copy(root/'swifth3'/(name+'.py'),pkg)
    shutil.copy(root/'h3compact'/'assets.json',pkg)
    sys.path.insert(0,tmp)
    from swifth3 import worker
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


if __name__ == '__main__':
    unittest.main()
