"""Protocol fixtures only. These checks never load model weights or connect to the Internet."""
import ctypes
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import llama_windows as llama
import tps_check as hip


class ProtocolTests(unittest.TestCase):
    def test_legacy(self):
        self.assertIsNone(hip.rate('Execution provider: follow_config\r\n'))
        self.assertEqual(hip.rate('Prompt:\n  avg (tokens/s): 1000\nToken generation:\n  avg (tokens/s): 40.5\n'),40.5)

    def test_devices(self):
        self.assertEqual(llama.choose_device('  Vulkan0: OTHER\n  Vulkan1: AMD Radeon 8050S Graphics (96 GiB)','Vulkan'),'Vulkan1')
        for bad in ('ROCm0: CPU','Vulkan0: Radeon 8050S','ROCm0: Radeon 8050S\nROCm1: Radeon 8050S'):
            with self.assertRaises(RuntimeError):
                llama.choose_device(bad,'ROCm')

    def test_micro_rejects_wrong_backend_and_missing_rows(self):
        sample=dict(n_prompt=0,n_gen=128,avg_ts=32.,devices='ROCm0',n_gpu_layers=999)
        for target,depth in [('Vulkan0',0),('ROCm0',4096)]:
            with self.assertRaises(RuntimeError):
                llama.read_bench(json.dumps([sample]),{(0,128,depth):'test'},target)

    def stream(self,mode,**timings):
        stats=dict(prompt_n=3,cache_n=0,predicted_n=3,prompt_per_second=200.,predicted_per_second=20.)
        stats.update(timings)
        def request(path,payload):
            self.assertEqual(path,'/completion')
            self.assertFalse(payload['cache_prompt'])
            events=[dict(stop=False,tokens=[i]) for i in [84,85,86]]
            events.append(dict(stop=True,timings=stats))
            return io.BytesIO(b''.join(b'data: '+json.dumps(e).encode()+b'\n\n' for e in events))
        with patch.object(llama.time,'perf_counter',side_effect=[1.,1.5,1.75,2.]):
            return llama.completion(request,[1,2,3],3,mode)

    def test_valid_sse(self):
        row=self.stream('mtp',draft_n=6,draft_n_accepted=2)
        self.assertEqual(row['ttft_ms'],500.)
        self.assertEqual(row['stream_tps'],4.)
        self.assertEqual(row['decode_tps'],20.)
        self.assertEqual(row['accepted'],2)

    def test_no_phantom_success(self):
        for mode,values in [('mtp',{}),('dflash2',{}),('plain',dict(draft_n=5)),
                            ('plain',dict(predicted_n=2)),('plain',dict(cache_n=2)),
                            ('plain',dict(predicted_per_second=0)),('plain',dict(prompt_n=1))]:
            with self.subTest(mode=mode,changes=values),self.assertRaises(RuntimeError):
                self.stream(mode,**values)

    def test_manifest(self):
        meta={'sha':llama.REV,'siblings':[dict(rfilename=p,lfs=dict(size=10,sha256='0'*64)) for p in llama.WEIGHTS]}
        self.assertEqual(len(llama.weight_plan(meta)),4)
        meta['sha']='0'*40
        with self.assertRaises(RuntimeError):
            llama.weight_plan(meta)

    @unittest.skipUnless(sys.platform.startswith('linux') and shutil.which('cc'),'requires Linux cc')
    def test_native_abi(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)
            subprocess.run(['cc','-shared','-fPIC',Path(__file__).with_name('oga_stub.c'),'-o',path/'stub.so'],check=True)
            api=hip.GenAI(ctypes.CDLL(str(path/'stub.so')))
            with api.obj(api.model,api.drop_model,b'fake') as model:
                self.assertEqual(api.device_type(model),'AMDGPU')
                for batch in (1,2,4):
                    with patch.object(hip.time,'perf_counter',side_effect=[1.,1.5,2.]):
                        stats=api.measure(model,hip.inputs(32,batch),11,batch)
                    self.assertEqual(stats['ttft_ms'],500.)
                    self.assertEqual(stats['generated_per_sequence'],11)
                    self.assertEqual(stats['decode_tps'],20*batch)
            api.shutdown()


if __name__=='__main__':
    unittest.main()
