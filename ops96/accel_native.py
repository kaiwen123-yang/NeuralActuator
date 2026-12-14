"""Replay the native JAX 0.6.2 cache namespace for the SAME unmodified train_step.
Only one field may vary: the job-private XLA per-fusion autotune directory. The executable bytes,
StableHLO, compiler flags, memory policy, solver, backend, and topology are unchanged.
No import from the trainer. No fallback to a different computation on any mismatch.
"""
from common import *
import re,stat
import jax,jaxlib
from jax._src import cache_key as keys,compilation_cache as cc
from jaxlib import xla_client as xc
assert jax.__version__==jaxlib.__version__=='0.6.2' and not sys.flags.optimize
SUB='xla_gpu_per_fusion_autotune_cache_dir'
class Collector:
    def __init__(self):self.parts=[]
    def update(self,data):self.parts.append(bytes(data))
    def data(self):return b''.join(self.parts)

def fields(options):
    s=Collector()
    keys._hash_serialized_compile_options(s,options,True)
    return s.data()

def cache_file(path,scope,check=True):
    desc=read(path/'input.json')
    assert desc['name']=='jit_train_step' and sha(keys.__file__)==desc['key_code'] and sha(cc.__file__)==desc['cache_code']
    pre,body,post=[(path/f).read_bytes() for f in ('prefix','options','suffix')]
    digest=lambda data:hashlib.sha256(data).hexdigest()
    assert [digest(v) for v in [pre,body,post]]==desc['input_hashes']
    assert scope.is_absolute() and scope.resolve()==scope and len(str(scope))<256
    opts=xc.CompileOptions.ParseFromString(body)
    assert body==opts.SerializeAsString()
    base=fields(opts)
    src=desc['original_scope']
    opt=opts.executable_build_options.debug_options
    assert getattr(opt,SUB)==str(Path(src)/SUB) and not opt.xla_gpu_kernel_cache_file
    key=lambda b:'jit_train_step-'+digest(pre+b+post)+'-cache'
    assert key(base)==desc['source_name']
    setattr(opt,SUB,str(scope/SUB))
    other=fields(opts)
    setattr(opt,SUB,str(Path(src)/SUB))
    assert opts.SerializeAsString()==body
    if check:assert desc['native_alternate']==cache_file(path,Path(desc['alternate_scope']),False)
    return key(other)

def bind(work,source,alt):
    """Only in the separate compiler process. Observe and return JAX's own unmodified key."""
    import copy
    old_get=cc.get_cache_key
    old_log=keys._log_cache_key_hash
    def observe(module,devices,compile_options,backend,*args,**kwargs):
        name=keys.ir.StringAttr(module.operation.attributes['sym_name']).value
        if name!='jit_train_step':
            return old_get(module,devices,compile_options,backend,*args,**kwargs)
        assert backend.platform=='gpu' and len(devices.flat)==1
        parts={}
        def collect(state,label,fn):
            s=Collector();fn(s);parts[label]=s.data()
            old_log(state,label,fn)
        keys._log_cache_key_hash=collect
        try:key=old_get(module,devices,compile_options,backend,*args,**kwargs)
        finally:keys._log_cache_key_hash=old_log
        assert list(parts)==['computation','jax_lib version','backend version','XLA flags','compile_options','accelerator_config','compression','custom_hook']
        assert not parts['custom_hook'] and fields(compile_options)==parts['compile_options']
        modified=copy.deepcopy(compile_options)
        opt=modified.executable_build_options.debug_options
        assert getattr(opt,SUB)==str(source/SUB)
        setattr(opt,SUB,str(alt/SUB))
        alt_key=old_get(module,devices,modified,backend,*args,**kwargs)
        assert key!=alt_key and re.fullmatch('jit_train_step-[a-f0-9]{64}',key)
        folder=work/'inputs'/key
        folder.mkdir(parents=True,exist_ok=False,mode=0o700)
        raw=list(parts.values())
        data=[b''.join(raw[:4]),compile_options.SerializeAsString(),b''.join(raw[5:])]
        for label,buf in zip(['prefix','options','suffix'],data,strict=True):
            (folder/label).write_bytes(buf)
        write(folder/'input.json',dict(name=name,key_code=sha(keys.__file__),cache_code=sha(cc.__file__),
          source_name=key+'-cache',native_alternate=alt_key+'-cache',original_scope=str(source),alternate_scope=str(alt),
          input_hashes=[hashlib.sha256(v).hexdigest() for v in data]))
        assert cache_file(folder,source)==key+'-cache' and cache_file(folder,alt)==alt_key+'-cache'
        print('namespace verified',key,alt_key,flush=True)
        return key
    cc.get_cache_key=observe
