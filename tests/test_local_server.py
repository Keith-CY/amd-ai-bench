"""Local-only end-to-end check of the HTTP client and child-process cleanup."""
import os
from pathlib import Path
import tempfile
import unittest

import llama_windows as llama


SERVER = r'''#!/usr/bin/env python3
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
def option(k):
    return sys.argv[sys.argv.index(k)+1]
assert option('--host')=='127.0.0.1' and option('--spec-type')=='draft-dflash2'
assert option('--spec-draft-n-max')=='7'
assert option('--spec-draft-device')=='Vulkan0'
assert '--no-cache-prompt' in sys.argv
key=os.environ['LLAMA_API_KEY']
print('warning test='+key,flush=True)
class Handler(BaseHTTPRequestHandler):
    def start(self):
        assert self.headers['Authorization']=='Bearer '+key
        self.send_response(200)
        self.end_headers()
    def send(self,obj):
        self.wfile.write(json.dumps(obj).encode())
    def do_GET(self):
        assert self.path=='/health'
        self.start()
        self.send(dict(status='ok'))
    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.start()
        if self.path=='/tokenize':
            self.send(dict(tokens=[1]*len(body['content'])))
            return
        assert self.path=='/completion'
        assert body['return_tokens'] and not body['cache_prompt']
        def event(obj):
            self.wfile.write(b'data: ')
            self.send(obj)
            self.wfile.write(b'\n\n')
            self.wfile.flush()
        for i in range(body['n_predict']):
            event(dict(stop=False,tokens=[i],content='private-text'))
        event(dict(stop=True,timings=dict(cache_n=0,prompt_n=len(body['prompt']),predicted_n=body['n_predict'],
              prompt_per_second=1000,predicted_per_second=20,draft_n=10,draft_n_accepted=5)))
HTTPServer(('127.0.0.1',int(option('--port'))),Handler).serve_forever()
'''


class ServerTests(unittest.TestCase):
    @unittest.skipUnless(os.name=='posix','fixture uses a shebang')
    def test_sse_local(self):
        with tempfile.TemporaryDirectory(prefix='fixture with spaces ') as td:
            exe=Path(td)/'test-server'
            exe.write_text(SERVER,encoding='utf8')
            exe.chmod(0o700)
            log=Path(td)/'out.txt'
            with llama.local_server(exe,os.environ.copy(),['test']*4,'Vulkan0','dflash2',log) as request:
                prompts=llama.make_prompts(request)
                self.assertEqual(list(map(len,prompts.values())),[512,2048,16384])
                sample=llama.completion(request,prompts[2048],256,'dflash2')
                self.assertEqual(sample['accepted'],5)
                self.assertEqual(sample['generated_per_sequence'],256)
                self.assertGreater(sample['stream_tps'],0.)
            self.assertEqual(log.read_text('utf8').strip(),'warning test=<local>')


if __name__=='__main__':
    unittest.main()
