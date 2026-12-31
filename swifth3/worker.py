"""Opt into the combined path only for Swift's standard H3 graphs."""
import gc
import hashlib
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from uuid import UUID
from .recovery import fused_ffn, fused_norm
from .dense import dense_attention, paired_projection
from functools import wraps, lru_cache
from pathlib import Path

from .transfer import CACHE, NAME, READY, MODELS, PACK

VIDEO,AUDIO=[Path(m['file']).name for m in MODELS[1:]]
CURRENT=ContextVar('swift_h3_request',default=None)
RECOVERY='ProjectSwiftH3CheckpointSampler'
ARCH={(8,6):'3090',(8,9):'4090',(12,0):'5090'}


def supported():
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        return False
    card=ARCH.get(torch.cuda.get_device_capability())
    return bool(card and 'RTX '+card in torch.cuda.get_device_name() and
                torch.__version__.startswith('2.10.0') and str(torch.version.cuda).startswith('13.'))


def match(graph):
    try:
        kind={k:v['class_type'] for k,v in graph.items()}
        x={k:v['inputs'] for k,v in graph.items()}
        recovery=kind['8']==RECOVERY
        if recovery:
            # Validate against the normal graph without mutating the node or consuming the grant.
            args=x['8'].copy()
            handle=args.pop('ticket')
            if not isinstance(handle,str) or str(UUID(handle))!=handle.lower():
                return None
            kind['8']='SamplerCustomAdvanced'
            x['8']=args
        if not (kind['1']=='UNETLoader' and x['1']==dict(unet_name=NAME,weight_dtype='default')
                and kind['2']=='ProjectSwiftLoadH3Condition' and kind['3']=='EmptyMiniMaxH3LatentAV'
                and kind['4']=='RandomNoise' and kind['5']=='BasicGuider'
                and x['5']==dict(model=['17',0],conditioning=['2',0])
                and kind['6']=='BasicScheduler' and x['6']==dict(model=['17',0],scheduler='simple',steps=8,denoise=1)
                and kind['7']=='KSamplerSelect' and x['7']==dict(sampler_name='res_multistep')
                and kind['8']=='SamplerCustomAdvanced'
                and x['8']==dict(noise=['4',0],guider=['5',0],sigmas=['6',0],sampler=['7',0],latent_image=['3',0])
                and kind['17']=='MiniMaxH3SigmaShift'
                and x['17']==dict(model=['1',0],shift_video=12,shift_audio=3)
                and kind['16']=='ProjectSwiftReleaseH3Models' and x['16']==dict(samples=['8',0])):
            return None
        shape=dict(width=x['3']['width'],height=x['3']['height'],frame_count=x['3']['length'])
        if not all(x['2'][k]==v and type(v) is int and v>0 for k,v in shape.items()):
            return None
        stream=(set(kind)==set('1 2 3 4 5 6 7 8 9 10 11 12 16 17 20'.split())
                and kind['9']==kind['11']=='VAELoader' and x['9']==dict(vae_name=VIDEO) and x['11']==dict(vae_name=AUDIO)
                and kind['10']=='VAEDecodeTiled' and x['10']==dict(samples=['16',0],vae=['9',0],tile_size=512,overlap=64,temporal_size=64,temporal_overlap=8)
                and kind['12']=='VAEDecodeAudio' and x['12']==dict(samples=['16',0],vae=['11',0])
                and kind['20']=='ProjectSwiftSaveH3FFV1' and x['20']['images']==['10',0]
                and x['20']['audio']==['12',0] and x['20']['fps']==24 and isinstance(x['20']['filename_prefix'],str))
        if recovery and not stream:
            return None
        return shape,stream
    except (KeyError,ValueError,TypeError):
        return None


def remap(graph,stream):
    result=graph.copy()
    if graph['8']['class_type']!=RECOVERY:
        result['8']={**graph['8'],'class_type':'PSH3FastSampler'}
    if stream:
        del result['9'],result['10']
        x=graph['20']['inputs']
        result['20']=dict(class_type='PSH3FastMovie',inputs=dict(samples=['16',0],audio=['12',0],
                          fps=x['fps'],filename_prefix=x['filename_prefix']))
    return result


def state():
    active=CURRENT.get()
    if active is None:
        raise ValueError('H3 internal execution only')
    return active


def hints(meta):
    import torch
    key=hashlib.sha256(json.dumps([meta,torch.__version__,torch.version.cuda,torch.cuda.get_device_name(),
        torch.cuda.get_device_capability(),(Path(__file__).parent/'digest').read_text(),
        (Path(__file__).parent/'revision').read_text()],sort_keys=True).encode()).hexdigest()
    file=CACHE/'screened'/f'{key}.json'
    try:
        data=json.loads(file.read_bytes())
        if isinstance(data,dict) and all(type(k)==type(v)==str for k,v in data.items()):
            return file,data
    except (OSError,ValueError):
        pass
    return file,{}


def remember(active,plans):
    # Cache candidate names only. Recheck against live reference tensors on each load.
    choices={k:v['selected'] for k,v in plans.items() if 'selected' in v and k.startswith(('attention/','blocks/','mlp/','rms/','vae/'))}
    file=active['file']
    active['hints'].update(choices)
    try:
        file.parent.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile('w',dir=file.parent,delete=False) as tmp:
            json.dump(active['hints'],tmp)
        os.replace(tmp.name,file)
    except OSError:
        pass


@lru_cache(None)
def probe(device):
    from .packets import validate_device
    validate_device(device)
    return True


def stock_file():
    """If an accelerator probe fails, reconstruct the original, pinned safetensors locally."""
    import torch
    import folder_paths
    from . import h3pack
    from .packets import restore
    target=Path(folder_paths.models_dir)/'diffusion_models'/NAME
    raw=(PACK/'source.header').read_bytes()
    info=json.loads(raw[8:])
    info.pop('__metadata__',None)
    idx=h3pack.read_index(PACK,MODELS[0]['sha256'])
    ids={item['name']:i for i,item in enumerate(idx['tensors'])}
    rest=h3pack.load_file(str(PACK/'rest.safetensors'),device='cpu')
    tmp=target.with_suffix('.recovering')
    target.parent.mkdir(exist_ok=True,parents=True)
    try:
        digest=hashlib.sha256(raw)
        with tmp.open('wb') as out:
            out.write(raw)
            for k in sorted(info,key=lambda k:info[k]['data_offsets'][0]):
                if k in ids:
                    q=h3pack.projection(PACK,idx,ids[k],h3pack.EXPECTED)
                    value=restore(q._qdata,q._params)
                    del q
                else:
                    value=rest[k]
                buf=h3pack.bytes_of(value)
                digest.update(buf)
                out.write(buf)
                del buf,value
        if digest.hexdigest()!=MODELS[0]['sha256']:
            raise IOError('Reconstructed H3 checksum mismatch')
        os.replace(tmp,target)
        READY.clear()
    finally:
        tmp.unlink(missing_ok=True)
    return target


def packed_model():
    import torch
    import comfy.sd
    from . import h3pack
    try:
        probe(torch.device('cuda',torch.cuda.current_device()))
        patcher,stats=h3pack.load(PACK,MODELS[0]['sha256'])
        if stats['verified']!=200 or patcher.model.get_dtype_inference()!=torch.bfloat16:
            raise RuntimeError('Unexpected H3 model')
        patcher.model.diffusion_model._swift_h3_planes=True
        return patcher
    except Exception as exc:
        print('H3 native BF16 fallback:',type(exc).__name__,str(exc)[:120],flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    return comfy.sd.load_diffusion_model(str(stock_file()))


class Sample:
    RETURN_TYPES=('LATENT','LATENT')
    FUNCTION='sample'
    CATEGORY='ProjectSwift/H3'

    @classmethod
    def INPUT_TYPES(cls):
        return dict(required={k:(v,) for k,v in [('noise','NOISE'),('guider','GUIDER'),('sampler','SAMPLER'),('sigmas','SIGMAS'),('latent_image','LATENT')]})

    def sample(self,noise,guider,sampler,sigmas,latent_image):
        import torch
        from comfy_extras.nodes_custom_sampler import SamplerCustomAdvanced
        from .fastpath import Combined
        active=state()
        def native():
            return SamplerCustomAdvanced.execute(noise,guider,sampler,sigmas,latent_image).result
        patcher=guider.model_patcher
        net=patcher.model.diffusion_model
        if not getattr(net,'_swift_h3_planes',False) or len(sigmas)!=9:
            return native()
        try:
            fast=Combined(net,packed=True,saved=active['hints'])
            fast.validate_device(patcher.load_device)
            with fast.use():
                result=native()
            remember(active,fast.plans)
            return result
        except Exception as exc:
            print('H3 sampler falling back:',type(exc).__name__,str(exc)[:130],flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        return native()


class Movie:
    RETURN_TYPES=()
    FUNCTION='save'
    CATEGORY='ProjectSwift/H3'
    OUTPUT_NODE=True

    @classmethod
    def INPUT_TYPES(cls):
        return dict(required=dict(samples=('LATENT',),audio=('AUDIO',),filename_prefix=('STRING',),fps=('INT',)))

    def stream(self,samples,audio,filename_prefix,fps):
        import folder_paths
        import nodes
        import comfy.utils
        from .pixels import compact_decode
        from .tiles import FramePipe,static_video_loader
        from .h3_direct_ffv1 import encode_movie
        active=state()
        meta=active['shape']
        directory,_,_,folder,_=folder_paths.get_save_image_path(filename_prefix+'_ffv1/clip',folder_paths.get_output_directory())
        progress=comfy.utils.ProgressBar(meta['frame_count']+1)
        recovery=active.get('recovery',False)
        vae=nodes.VAELoader().load_vae(VIDEO)[0] if recovery else static_video_loader(nodes,VIDEO)
        row=dict(native_tiles=recovery)
        pipe=FramePipe(meta)
        with ThreadPoolExecutor(max_workers=1) as io:
            pipe.future=io.submit(encode_movie,directory,pipe,audio,fps,rgb_ready=True)
            try:
                with compact_decode(vae,row,pipe,active['hints']):
                    frames=nodes.VAEDecodeTiled().decode(vae,samples,512,64,64,8)[0]
                if tuple(frames.shape)!=pipe.shape:
                    raise ValueError('Video size changed')
                pipe.close()
                name=pipe.future.result()
            except BaseException:
                pipe.abort()
                raise
        progress.update_absolute(meta['frame_count']+1)
        if recovery:
            print('H3 recovery streamed frames',pipe.sent,flush=True)
        else:
            remember(active,row.get('tile_plans',{}))
        return {'ui':{'videos':[{'filename':name,'subfolder':folder,'type':'output'}]}}

    def save(self,samples,audio,filename_prefix,fps):
        import nodes
        import torch
        state()
        try:
            return self.stream(samples,audio,filename_prefix,fps)
        except Exception as exc:
            print('H3 reverting to native video decode:',type(exc).__name__,str(exc)[:130],flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        vae=nodes.VAELoader().load_vae(VIDEO)[0]
        images=nodes.VAEDecodeTiled().decode(vae,samples,512,64,64,8)[0]
        return nodes.NODE_CLASS_MAPPINGS['ProjectSwiftSaveH3FFV1']().save(images,audio,filename_prefix,fps)


def install():
    import execution
    import nodes
    from .transfer import ENABLED
    if not supported() or os.getenv('PROJECTSWIFT_H3_FAST','1')=='0':
        return {}
    types=nodes.UNETLoader.INPUT_TYPES
    loader=nodes.UNETLoader.load_unet
    original=execution.PromptExecutor.execute_async
    if getattr(original,'_swift_h3',False):
        return {}
    import torch
    recovery_enabled=(torch.cuda.get_device_capability()==(12,0)
                      and 'RTX 5090' in torch.cuda.get_device_name()
                      and os.getenv('PROJECTSWIFT_H3_RECOVERY_FAST','1')!='0')
    mapping={'PSH3FastSampler':Sample,'PSH3FastMovie':Movie}

    @classmethod
    def choices(cls):
        schema=types()
        if READY.is_set():
            current=schema['required']['unet_name']
            schema['required']['unet_name']=(sorted(set(current[0])|{NAME}),*current[1:])
        return schema

    @wraps(loader)
    def load(self,unet_name,weight_dtype):
        if unet_name==NAME and READY.is_set():
            if weight_dtype!='default':
                raise ValueError('H3 BF16 worker requires default dtype')
            return (packed_model(),)
        return loader(self,unet_name,weight_dtype)

    @wraps(original)
    async def execute(self,prompt,*args,**kw):
        options=match(prompt) if READY.is_set() else None
        if not options or any(nodes.NODE_CLASS_MAPPINGS.get(k) is not v for k,v in mapping.items()):
            return await original(self,prompt,*args,**kw)
        meta,stream=options
        if prompt['8']['class_type']==RECOVERY:
            if not recovery_enabled:
                return await original(self,prompt,*args,**kw)
            token=CURRENT.set(dict(shape=meta,recovery=True,hints={}))
            try:
                with (fused_ffn(CURRENT), fused_norm(CURRENT),
                      dense_attention(CURRENT), paired_projection(CURRENT)):
                    return await original(self,remap(prompt,stream),*args,**kw)
            finally:
                CURRENT.reset(token)
        file,saved=hints(meta)
        token=CURRENT.set(dict(shape=meta,file=file,hints=saved))
        try:
            return await original(self,remap(prompt,stream),*args,**kw)
        finally:
            CURRENT.reset(token)
    execute._swift_h3=True
    nodes.UNETLoader.INPUT_TYPES=choices
    nodes.UNETLoader.load_unet=load
    execution.PromptExecutor.execute_async=execute
    ENABLED.set()
    print('H3 runtime registered for the shared worker',flush=True)
    return mapping
