"""Radeon 8050S, Windows x64. Uses only the Python standard library and curl.exe."""
import ctypes, threading, datetime, hashlib, json, os, platform, re, secrets, shutil, subprocess, sys
import tempfile, time, urllib.parse, zipfile
from pathlib import Path, PurePosixPath
BASE=Path(__file__).resolve().parent
os.chdir(BASE)
CACHE=BASE/'downloads'
MODEL_ID='amd/Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32'
RESULT=BASE/'results'
HIP='hipep_0.5.4_windows.zip'
def require(ok, message):
    if not ok: raise RuntimeError(message)
def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def write(p, obj):
    tmp=p.with_suffix(p.suffix+'.writing')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
    tmp.replace(p)
CURL=str(Path(os.environ.get("SystemRoot",r"C:\Windows"))/"System32"/"curl.exe")
# Pinned official release files, including exact lengths and SHA-256 from GitHub.
RELEASES = {
    "clpeak": {
        "tag": "3.1.1",
        "exe": "clpeak.exe",
        "name": "clpeak-3.1.1-windows-AMD64.zip",
        "url": "https://github.com/krrishnarraj/clpeak/releases/download/3.1.1/clpeak-3.1.1-windows-AMD64.zip",
        "size": 14662726,
        "sha256": "30ab92526cd5b5605ad4dccfae7cdba856dcb40f5e3637f54e5054d4ebffbf90"
    },
    "hip": {
        "tag": "v0.5.4",
        "exe": "model_benchmark.exe",
        "name": "hipep_0.5.4_windows.zip",
        "url": "https://github.com/ROCm/hip-ep/releases/download/v0.5.4/hipep_0.5.4_windows.zip",
        "size": 340149039,
        "sha256": "589b9487695fb1e9556dc8623e7db977f51e7b497b7db1856209775bbed5c17b"
    }
}

def get_https(url,output=None):
    host=urllib.parse.urlsplit(url).hostname
    require(host in ('github.com','huggingface.co') and url.startswith('https://'),'下载地址无效')
    args=[CURL,'-q','--proto','=https','--proto-redir','=https','--fail','--location',
          '--retry','2','--connect-timeout','40','--speed-time','100','--speed-limit','20',
          '--user-agent','Max390-hardware-check/2.0']
    if output is None:
        print('读取模型清单',host,flush=True)
        args+=['--silent','--show-error','--max-time','90','-H','Accept: application/json']
    else:
        args+=['--progress-bar','-C','-','-o',str(output)]
    # Do not store temporary CDN URLs or proxy details in the report.
    cp=subprocess.run(args+[url],stdout=subprocess.PIPE if output is None else subprocess.DEVNULL)
    if cp.returncode:
        msg={5:'代理地址解析失败',6:'域名解析失败',7:'无法建立连接',18:'传输未完成',22:'服务器返回 HTTP 错误',
             23:'写入本地文件失败',28:'传输超时',33:'服务器不支持断点续传',35:'TLS 握手失败',
             60:'Windows 证书验证失败，请检查日期、时间及受信任证书。也可改用手机热点重试。',
             77:'无法读取证书库'}.get(cp.returncode,'下载中断')
        raise RuntimeError(f'{host}  curl.exe ({cp.returncode}) {msg}')
    return cp.stdout

def http_json(url):
    return json.loads(get_https(url))

def sha(p,git=False):
    h=hashlib.sha1() if git else hashlib.sha256()
    if git: h.update(b'blob '+str(p.stat().st_size).encode()+b'\0')
    with p.open('rb') as inp:
        for buf in iter(lambda:inp.read(4*1024*1024),b''): h.update(buf)
    return h.hexdigest()
def download(url, file, digest, size):
    require(re.fullmatch(r'(?:[0-9a-f]{64}|[0-9a-f]{40})',digest),'源站未提供有效的文件哈希')
    file.parent.mkdir(exist_ok=True,parents=True)
    tmp=file.with_name(file.name+'.part')
    require(file.resolve().is_relative_to(BASE),'文件地址无效。')
    if not file.exists() and (not tmp.exists() or tmp.stat().st_size!=size):
        print('下载',file.name,f'{size/1e9:.3f} GB')
        get_https(url,tmp)
    p=file if file.exists() else tmp
    print('校验',file.name)
    require(p.stat().st_size==size and sha(p,len(digest)==40)==digest,'校验失败，请移走对应文件重试 '+str(p))
    if p==tmp: p.replace(file)
def package(component):
    meta=RELEASES[component]
    tag,exe,name=meta['tag'],meta['exe'],meta['name']
    # A browser-downloaded zip in the script directory can be used offline, after verification.
    archive=BASE/name if (BASE/name).is_file() else CACHE/name
    download(meta['url'],archive,meta['sha256'],meta['size'])
    # Extract from the checked zip for each run, never execute a stale cached installation.
    target=EXTRACT_ROOT/component
    with zipfile.ZipFile(archive) as z:
        z.extractall(target)
    choices=[f for f in target.rglob('*') if f.is_file() and f.name.lower()==exe]
    require(len(choices)==1,'压缩包中找不到唯一的 '+exe)
    return choices[0],{'archive':name,'sha256':meta['sha256'],'release':tag}

def plan_model(meta):
    rev=meta['sha']
    require(re.fullmatch('[0-9a-f]{40}',rev),'模型提交号无效。')
    plan=[]
    for item in meta['siblings']:
        name=item['rfilename']
        path=PurePosixPath(name)
        require(not path.is_absolute() and '..' not in path.parts and not any(x in name for x in ('\\',':','%')),'模型文件路径无效。')
        if path.name.startswith('.') or path.suffix.lower() in ('.md','.py','.sh','.ps1','.exe','.dll','.cmd','.bat','.pyd'): continue
        lfs=item.get('lfs') or {}
        digest=lfs.get('sha256') or item.get('blobId','')
        size=item.get('size',lfs.get('size'))
        require(isinstance(size,int) and size>=0 and digest and (len(digest)==64 or (not lfs and len(digest)==40)), '模型元数据不完整 '+name)
        plan.append((name,digest,size))
    require(any(a[0]=='genai_config.json' for a in plan),'缺少根目录 genai_config.json，请检查官方模型结构。')
    return rev,plan
def model():
    meta=CACHE/'model-info.json'
    if meta.exists(): info=json.loads(meta.read_text('utf8'))
    else:
        info=http_json('https://huggingface.co/api/models/'+MODEL_ID+'?blobs=true')
        plan_model(info)
        write(meta,{'sha':info['sha'],'siblings':info['siblings']})
    rev,plan=plan_model(info)
    folder=BASE/'Qwen4-AMD-INT4'
    folder.mkdir(exist_ok=True)
    missing=0
    for name,digest,size in plan:
        f=folder/name
        part=f.with_name(f.name+'.part')
        if not f.exists(): missing+=max(0,size-(part.stat().st_size if part.exists() else 0))
    print(f'模型总量 {sum(e[2] for e in plan)/1e9:.2f} GB，本次还需下载 {missing/1e9:.2f} GB')
    require(shutil.disk_usage(folder).free>missing+2*10**9,'请腾出足够的磁盘空间。')
    require(missing<52_000_000_000,"模型下载量超出预期，暂不下载。")
    for name,digest,size in plan:
        url='https://huggingface.co/'+MODEL_ID+'/resolve/'+rev+'/'+urllib.parse.quote(name,safe='/')
        download(url,folder/name,digest,size)
    return folder,rev
def gpu_config(folder,run):
    # Do not overwrite upstream config. Use hard links for weights in a separate view.
    cfg=json.loads((folder/'genai_config.json').read_text('utf-8-sig'))
    opts=cfg['model']['decoder'].setdefault('session_options',{})
    ep=opts.get('provider_options') or []
    if any('AMDGPU' in ent and str((ent.get('AMDGPU') or {}).get('profile','hip')).lower()=='hip' for ent in ep):
        return folder
    opts['provider_options']=[{'AMDGPU':{'profile':'hip'}}]
    for f in folder.rglob('*'):
        if not f.is_file() or f==folder/'genai_config.json' or f.name.endswith('.part'): continue
        dest=run/f.relative_to(folder)
        dest.parent.mkdir(exist_ok=True,parents=True)
        os.link(f,dest)
    write(run/'genai_config.json',cfg)
    return run
def execute(args,out,env=None):
    print('执行',Path(args[0]).name,*args[1:],flush=True)
    begin=time.monotonic()
    timeout=7200 if 'sustained' in out.stem else 1500
    with out.open('wb') as f:
        proc=subprocess.Popen([str(a) for a in args],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env)
        timer=threading.Timer(timeout,proc.kill)
        timer.daemon=True
        timer.start()
        try:
            for line in proc.stdout:
                f.write(line);f.flush()
                print(line.decode('utf8','replace').rstrip(),flush=True)
            rc=proc.wait()
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(8)
                except subprocess.TimeoutExpired: proc.kill();proc.wait()
    return rc,round(time.monotonic()-begin,2)
def hardware(result,info):
    exe,info['clpeak']=package('clpeak')
    rc,_=execute([exe,'--list-devices','--vulkan'],result/'gpu-list.txt')
    require(rc==0,'未能列出 Vulkan 设备。')
    listing=(result/'gpu-list.txt').read_text('utf8',errors='replace')
    require(re.search('Vulkan',listing,re.I),'请先确认 AMD Vulkan 驱动正常。')
    annotated=re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", listing)
    pairs=[(m.group(0).replace(' ','').lower(),line) for line in annotated.splitlines()
           for m in re.finditer(r"(?i)\bvulkan *: *[0-9]+\b",line)]
    matches={d for d,line in pairs if re.search(r'8050\s*S|gfx1151',line,re.I)}
    if len(matches)==1:
        device=matches.pop()
    elif len(set(x for x,y in pairs))==1 and re.search('8050\\s*S|gfx1151',annotated,re.I):
        device=pairs[0][0]
    elif not pairs and re.search('8050\\s*S',annotated,re.I):
        device='all-vulkan'
    else:
        raise RuntimeError('不能唯一确认目标 Vulkan 设备。已跳过微基准，请核对 gpu-list.txt。')
    info['device']=device
    choose=['--vulkan'] if device=='all-vulkan' else ['--devices',device]
    rc,t=execute([exe,*choose,'-o',result/'gpu.clpeak.json'],result/'gpu-benchmark.txt')
    info['gpu_status']={'exit':rc,'wall_seconds':t}
    require(rc==0 and (result/'gpu.clpeak.json').is_file(),'未生成显卡测试数据，请查看 gpu-benchmark.txt。')
def test_one(exe,folder,result,info,stage,length,gen,reps,batch=1):
    log=result/(stage+'.txt')
    args=[exe,'-i',folder,'-l',str(length),'-g',str(gen),'-r',str(reps),'-w','1','-b',str(batch)]
    rec={'name':stage,'prompt':length,'output_limit':gen,'warmup':1,'batch':batch,'repetitions':reps,'start':now()}
    info['tests'].append(rec)
    write(result/'run.json',info)
    env=os.environ.copy()
    env['PATH']=str(exe.parent)+os.pathsep+env.get('PATH','')
    rc,t=execute(args,log,env)
    rec.update(exit=rc,wall_seconds=t,end=now())
    write(result/'run.json',info)
    print(f'[{stage}] 进程耗时 {t:.1f}s，含加载与预热。TPS 请看原始输出。')
    return rc

JOBS = [
    ('01-short',2048,256,5,1),
    ('02-long',16384,128,5,1),
    ('03-before',2048,256,5,1),
    ('04-sustained',4096,512,90,1),
    ('05-after',2048,256,5,1),
    ('06-batch1',2048,256,3,1),
    ('07-batch2',2048,256,3,2),
    ('08-batch4',2048,256,3,4),
]
def inference(result,info):
    exe,info['hip_ep']=package('hip')
    info['model']=MODEL_ID
    src,info['revision']=model()
    info['provider_requested']='AMDGPU / hip'
    with tempfile.TemporaryDirectory(dir=BASE,prefix='runtime-model-') as tmp:
        folder=gpu_config(src,Path(tmp))
        info['config_override']=folder!=src
        for job in JOBS:
            name=job[0]
            print('\n---',name,'---')
            rc=test_one(exe,folder,result,info,*job)
            if rc:
                info['errors'].append(f'{name} exit={rc}')
                if name in ('01-short','04-sustained') or rc<0 or rc>=0x80000000:
                    print('基础测试或持续压测失败，或出现严重错误。停止后续负载。')
                    return
                print('本项未成功，继续下一项。')

def inventory(info):
    if os.name!='nt': return
    cmd="""$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false)
[ordered]@{
  cpu=@((Get-CimInstance Win32_Processor).Name)
  gpu=@(Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion)
  ram_bytes=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
} | ConvertTo-Json -Depth 4 -Compress"""
    try:
        data=subprocess.check_output(['powershell.exe','-NoProfile','-NonInteractive','-Command',cmd],
                                     stderr=subprocess.DEVNULL,timeout=30)
        info['hardware']=json.loads(data.decode('utf-8-sig'))
        print('硬件信息',info['hardware'])
    except Exception:
        print('未能读取硬件信息，继续。')

def protect(text):
    for src,replacement in [(str(BASE),'<TEST>'),(os.environ.get('USERPROFILE'),'<HOME>')]:
        if not src or len(src)<4: continue
        for x in (src.replace(chr(92),chr(92)*2),src,src.replace(chr(92),'/')):
            text=re.sub(re.escape(x),lambda _:replacement,text,flags=re.I)
    return text

def bundle(result,info):
    write(result/'run.json',info)
    report=['Status: '+info['status'],'GPU benchmark: '+str(info.get('gpu_status',{})),
            'Per-stage exit code and selected raw metric lines. See each log for full output.']
    for rec in info['tests']:
        report.append('\n'+rec['name']+'   exit='+str(rec.get('exit','interrupted')))
        log=result/(rec['name']+'.txt')
        if log.exists():
            lines=[line.strip()[:500] for line in log.read_text('utf8',errors='replace').splitlines()
                   if re.search(r'(?i)token|prefill|decode|latency|throughput|ttft|tps|tok/s',line)]
            report+=lines[-15:]
    report+=['\nErrors']+info['errors']
    (result/'summary.txt').write_text('\n'.join(report)+'\n',encoding='utf8')
    out=BASE/('Results-8050S-'+result.name+'.zip')
    allowed={'summary.txt','run.json','gpu-benchmark.txt','gpu-list.txt','gpu.clpeak.json'}
    allowed.update(job[0]+'.txt' for job in JOBS)
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in sorted(allowed):
            p=result/name
            if p.is_file() and not p.is_symlink():
                z.writestr(name,protect(p.read_text('utf8',errors='replace')))
    print('\n状态',info['status'])
    print('本次日志已打包，未上传。请将这个文件发回聊天：\n',out)
    return out

def suite(mode='gpu'):
    require(mode in ('gpu','all'),'请选择 gpu 或 all。')
    global EXTRACT_ROOT
    with tempfile.TemporaryDirectory(dir=BASE,prefix='bench-tools-',ignore_cleanup_errors=True) as temp:
        EXTRACT_ROOT=Path(temp)
        return run_suite(mode)

def run_suite(mode):
    CACHE.mkdir(exist_ok=True)
    result=RESULT/(datetime.datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+secrets.token_hex(3))
    result.mkdir(parents=True)
    info={'mode':mode,'network':'Windows system curl.exe, HTTPS, pinned tool archives','os':platform.version(),'start':now(),'tests':[],'status':'incomplete','errors':[]}
    write(result/'run.json',info)
    try:
        inventory(info)
        tasks=[('Vulkan / clpeak',hardware)]
        if mode=='all': tasks.append(('Qwen4 / HIP EP',inference))
        for label,fn in tasks:
            print('\n===',label,'===')
            try:
                fn(result,info)
            except Exception as e:
                err=label+' '+type(e).__name__+' '+str(e)[:750]
                info['errors'].append(err)
                print('未完成',err)
            write(result/'run.json',info)
        if not info['errors'] and (mode=='gpu' or len(info['tests'])==len(JOBS)):
            info['status']='completed'
        elif any(r.get('exit')==0 for r in info['tests']+[info.get('gpu_status',{})]):
            info['status']='partial'
        else: info['status']='failed'
    except KeyboardInterrupt:
        info['status']='interrupted'
        print('已停止，正在打包已有记录。')
    finally:
        info['end']=now()
        out=bundle(result,info)
    return out,info

def main():
    require(os.name=='nt' and platform.machine().lower() in ('amd64','x86_64'),'请在 Windows x64 运行。')
    awake=ctypes.windll.kernel32.SetThreadExecutionState
    awake.argtypes=[ctypes.c_uint]
    awake.restype=ctypes.c_uint
    held=awake(0x80000001)
    try:
        _,info=suite(sys.argv[1] if len(sys.argv)>1 else 'gpu')
        return 0 if info['status']=='completed' else 1
    finally:
        if held: awake(0x80000000)

if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):
        sys.stdout.reconfigure(errors='replace')
    try: sys.exit(main())
    except KeyboardInterrupt: sys.exit(130)
    except Exception as e:
        print('未完成',type(e).__name__,str(e)[:850])
        sys.exit(1)
