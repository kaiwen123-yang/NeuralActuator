"""Derive a second native evaluation cache key. Never touch trainer keys or replace a cache entry."""
from common import *
import os,re,copy,tempfile,shutil,stat
from jax._src import compilation_cache as cc,cache_key as keys,compiler
from jaxlib import xla_client as xc
import jax,jaxlib
assert not sys.flags.optimize and jax.__version__==jaxlib.__version__=='0.6.2'
BASE=ROOT/'eval15'
OUT=PUBLIC/'parallel/compile-20261215'
AREA=ROOT/'backfill-mjx310'
SUB='xla_gpu_per_fusion_autotune_cache_dir'
NAMES={'jit_eval_single_task','jit_validate_step'}
class Buffer:
    def __init__(self):self.parts=[]
    def update(self,data):self.parts.append(bytes(data))
    def get(self):return b''.join(self.parts)
def optbytes(opts):
    h=Buffer();keys._hash_serialized_compile_options(h,opts,True);return h.get()
def safe(p,folder=False):
    st=p.lstat()
    assert (stat.S_ISDIR(st.st_mode) if folder else stat.S_ISREG(st.st_mode) and st.st_nlink==1 and 0<st.st_size<64*2**20)
    assert p.resolve()==p and p.is_relative_to(ROOT) and st.st_uid==os.getuid() and not st.st_mode&0o022
def install(src,target,digest):
    safe(src);safe(target.parent,True)
    assert re.fullmatch(r'jit_(?:eval_single_task|validate_step)-[0-9a-f]{64}-cache',target.name)
    assert sha(src)==digest
    if os.path.lexists(target):
        safe(target)
        assert sha(target)==digest,'cache collision'
        return False
    with tempfile.NamedTemporaryFile(dir=target.parent,prefix='.eval-') as out:
        with src.open('rb') as f:shutil.copyfileobj(f,out)
        out.flush();os.fsync(out.fileno())
        assert sha(Path(out.name))==sha(src)==digest
        os.link(out.name,target)
    safe(target);assert sha(target)==digest
    return True
def derive(desc,scope):
    # Neither host topology nor compiler flags, code, constants, dtype or layout may change.
    meta=read(desc/'entry.json');name=meta['name']
    assert name in NAMES and meta['key_sha']==sha(keys.__file__) and meta['cache_sha']==sha(cc.__file__)
    assert scope.resolve()==scope and scope.is_relative_to(ROOT) and len(str(scope))<256
    pre,body,post=[(desc/k).read_bytes() for k in ('head','options','tail')]
    assert [hashlib.sha256(v).hexdigest() for v in (pre,body,post)]==meta['parts']
    opt=xc.CompileOptions.ParseFromString(body)
    assert opt.SerializeAsString()==body
    make=lambda:name+'-'+hashlib.sha256(pre+optbytes(opt)+post).hexdigest()+'-cache'
    assert make()==meta['native']
    d=opt.executable_build_options.debug_options
    before=getattr(d,SUB);assert before==str(Path(meta['scope'])/SUB) and not d.xla_gpu_kernel_cache_file
    setattr(d,SUB,str(scope/SUB));result=make();setattr(d,SUB,before)
    assert opt.SerializeAsString()==body
    return result
def bind(work,stage,reference,alternate,allowed):
    """Only wrap the diagnostic worker. Native key and compiler inputs are returned unchanged."""
    original=cc.get_cache_key
    old_log=keys._log_cache_key_hash
    read_old=compiler._cache_read
    hits=[];candidates={}
    def observe(module,devices,options,backend,*args,**kwargs):
        name=keys.ir.StringAttr(module.operation.attributes['sym_name']).value
        assert name!='jit_train_step'
        if name not in allowed:return original(module,devices,options,backend,*args,**kwargs)
        assert backend.platform=='gpu' and len(devices.flat)==1
        pieces={}
        def record(state,label,fn):
            c=Buffer();fn(c);pieces[label]=c.get()
            old_log(state,label,fn)
        keys._log_cache_key_hash=record
        try:key=original(module,devices,options,backend,*args,**kwargs)
        finally:keys._log_cache_key_hash=old_log
        assert list(pieces)==['computation','jax_lib version','backend version','XLA flags','compile_options','accelerator_config','compression','custom_hook']
        assert not pieces['custom_hook'] and optbytes(options)==pieces['compile_options']
        desc=work/'inputs'/key;desc.mkdir(parents=True,mode=0o700,exist_ok=False)
        parts=list(pieces.values());data=[b''.join(parts[:4]),options.SerializeAsString(),b''.join(parts[5:])]
        for sub,value in zip(['head','options','tail'],data,strict=True):(desc/sub).write_bytes(value)
        write(desc/'entry.json',dict(name=name,scope=str(stage),native=key+'-cache',key_sha=sha(keys.__file__),
            cache_sha=sha(cc.__file__),parts=[hashlib.sha256(v).hexdigest() for v in data]))
        def native(dest):
            clone=copy.deepcopy(options)
            setattr(clone.executable_build_options.debug_options,SUB,str(dest/SUB))
            result=original(module,devices,clone,backend,*args,**kwargs)+'-cache'
            assert result==derive(desc,dest)
            return result
        assert key+'-cache'==derive(desc,stage)
        prev=native(reference);other=native(alternate)
        path=reference/prev
        row=dict(name=name,source=prev,staging=key+'-cache',alternate=other,operation_sha256=hashlib.sha256(pieces['computation']).hexdigest(),input_sha256=sha(desc/'entry.json'))
        if path.is_file():
            safe(path);row['sha256']=sha(path)
            assert install(path,stage/row['staging'],row['sha256'])
        else:
            row['source_missing']=True
            print('no source key',prev,flush=True)
        candidates[key]=row
        return key
    def monitor(name,key,*a,**kw):
        result=read_old(name,key,*a,**kw)
        if name in allowed:
            found=result[0] is not None
            if found:assert 'sha256' in candidates[key]
            hits.append(dict(candidates[key],loaded=found,original_compile_s=result[1]))
            print(name, key, 'hit',found,flush=True)
            if not found:raise RuntimeError('no matching existing program, avoid extra GPU work')
        return result
    cc.get_cache_key=observe
    compiler._cache_read=monitor
    return hits
