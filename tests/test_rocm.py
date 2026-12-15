"""Reproduce an empty b13304 Windows ROCm device list without a GPU."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import io
import tarfile

import llama_windows as ll
import rocm_windows as roc


class RocmTests(unittest.TestCase):
    def test_retry_empty_list_once(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            runs=[]
            def listing(args,env,result,name,timeout):
                text='Available devices:\n  '+('ROCm0: AMD Radeon 8050S' if runs else '(none)')+'\n'
                (result/(name+'.txt')).write_text(text,encoding='utf8')
                runs.append(name)
                return text,''
            with patch.object(ll,'command',side_effect=listing),patch.object(roc,'supply') as supply:
                device=ll.resolve_device(None,root,'ROCm',root/'llama-server.exe',{}, {})
                self.assertEqual(device,'ROCm0')
                self.assertEqual(len(runs),2)
                supply.assert_called_once()
                self.assertIn('(none)',(root/'llama-ROCm-first-devices.txt').read_text())
                self.assertIn('8050S',(root/'llama-ROCm-devices.txt').read_text())

    def test_still_missing_never_selects_cpu(self):
        with tempfile.TemporaryDirectory() as td, patch.object(ll,'command',return_value=('(none)','')) as cmd, \
                patch.object(roc,'supply') as supply, self.assertRaisesRegex(RuntimeError,'gfx1151'):
            ll.resolve_device(None,Path(td),'ROCm',Path(td)/'app.exe',{}, {})
        self.assertEqual(cmd.call_count,2)
        supply.assert_called_once()

    def test_wrong_device_must_not_trigger_a_download(self):
        with tempfile.TemporaryDirectory() as td,patch.object(roc,'supply') as supply:
            folder=Path(td)
            raw='  ROCm0: Another card'
            (folder/'llama-ROCm-devices.txt').write_text(raw)
            with patch.object(ll,'command',return_value=(raw,'')),self.assertRaises(RuntimeError):
                ll.resolve_device(None,folder,'ROCm',folder/'app.exe',{}, {})
            supply.assert_not_called()

    def test_extract_allowlist(self):
        self.assertEqual(roc.selected('./bin/hipblas.dll'),('hipblas.dll',))
        self.assertEqual(roc.selected('./bin/rocblas/library/gfx1151/a.co')[0],'rocblas')
        for name in ('../bin/hipblas.dll','/bin/hipblas.dll','bin/other.dll','bin/z.exe',
                     'bin/hipblaslt/library/gfx1150/a.co','bin/hipblaslt/library/gfx1151/../a.co',
                     'bin/rocblas/library/gfx1151/f.dll','bin/hipblaslt/library/gfx1151/C:a.co'):
            self.assertIsNone(roc.selected(name))

    def test_incomplete_tar_does_not_pass(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)
            path=folder/'abc.tar.gz'
            with tarfile.open(path,'w:gz') as tf:
                for filename in ('./bin/hipblas.dll','./bin/other.exe'):
                    info=tarfile.TarInfo(filename)
                    info.size=1
                    tf.addfile(info,io.BytesIO(b'x'))
            with self.assertRaises(RuntimeError):
                roc.extract(path,folder)
            self.assertFalse((folder/'other.exe').exists())
