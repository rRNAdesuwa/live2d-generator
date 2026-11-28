"""Native full-body and explicit head-crop generation with original head pixels retained."""
from pathlib import Path
import argparse,ast,gc,json,os,subprocess,sys,time
from split_head_grid import ROOT,BODY,HEAD,sha,read,save,api
from frozen_docs import verify_frozen_docs

def generation_receipt(source, cfg):
    if source.name == 'qwen.png':
        receipt = source.with_name('qwen.json')
        if read(receipt)['output_sha256'] != sha(source):
            raise ValueError('Qwen generation changed')
        return receipt

    # ImageGen edits carry a tool return ID and the original request digest.
    receipt = source.with_name('imagegen_result.json')
    record = read(receipt)
    request = source.with_name('imagegen_request.json')
    if (source.name != 'imagegen.png' or record['provider'] != 'image_gen.imagegen'
            or not record['returned_file_id'] or Path(record['output_path']).resolve() != source
            or record['output_sha256'] != sha(source) or record['request_sha256'] != sha(request)
            or sha(receipt) != cfg['source_receipt_sha256']):
        raise ValueError('ImageGen source or its registered return has changed')
    decision = read(cfg['review'])
    if decision['source_sha256'] != record['output_sha256']:
        raise ValueError('Image review and source do not match')
    return receipt

def main(spec_path, *, local_gpu_locked=False):
    cfg=read(spec_path);freeze=verify_frozen_docs()
    if cfg['frozen_snapshot']!=freeze:raise ValueError('Frozen requirements changed')
    source=Path(cfg['input']).resolve();out=Path(cfg['output']).resolve()
    selected_groups=cfg.get('only_groups',[0,1]);parent_body_map=None
    if selected_groups not in ([0,1],[1],[0]):raise ValueError('Unknown native group selection')
    region_repair=len(selected_groups)==1
    region='head' if selected_groups==[1] else 'object'
    if region_repair:
        parent_path=Path(cfg['parent_split_receipt']).resolve();parent=read(parent_path)
        if sha(parent_path)!=cfg['parent_split_receipt_sha256'] or parent['status']!='completed' or parent['input_sha256']!=cfg['input_sha256'] or parent.get('frozen_snapshot',parent.get('frozen_docs'))!=freeze:raise ValueError('Registered crop parent changed')
        if not out.is_relative_to(parent_path.parent/(region+'_refine')):raise ValueError('A registered crop must preserve the original split')
        if parent.get('groups'):
            body=next(g for g in parent['groups'] if g['group']==0)['source_to_group']
            parent_body_map=(body['scale'],body['translation'])
        else:
            from psd_workflow import load_run, split_dir, validate_st
            project,plan=load_run(source.parents[4])
            job=next(x for x in plan['jobs'] if x['id']==source.parent.parent.name)
            local_input=parent.get('input')
            archived_cloud_input=(parent.get('job_id') and '--srcp' in parent.get('argv',[]))
            if (split_dir(project,job)!=parent_path.parent
                    or (Path(local_input).resolve()!=source if local_input else not archived_cloud_input)):
                raise ValueError('Standard parent belongs to a different image')
            validate_st(plan,parent,cfg['input_sha256'])
            if cfg['resolution']!=plan['st_resolution']:raise ValueError('Different native canvas')
    if not out.is_relative_to(ROOT/'workspace') or sha(source)!=cfg['input_sha256']:raise ValueError('Unexpected source/output')
    if not read(cfg['review'])['pass_for_split']:raise ValueError('Base image rejected')
    origin=generation_receipt(source,cfg)
    from urllib.error import URLError
    try:
        q=api('/queue')
    except URLError as error:
        if not local_gpu_locked or not isinstance(error.reason,ConnectionRefusedError):
            raise
        q=None
    if q is not None:
        if q.get('queue_running') or q.get('queue_pending'):raise ValueError('GPU occupied')
        api('/free',{'unload_models':True,'free_memory':True});time.sleep(3)
    out.mkdir(parents=True,exist_ok=False)
    rec={'schema':'single-front-native-split/1','status':'loading','input':str(source),'input_sha256':sha(source),'spec':str(spec_path),'spec_sha256':sha(spec_path),'frozen_snapshot':freeze,'groups':[],'generated_groups':selected_groups,'visual_acceptance':False}
    rec.update(generation_receipt=str(origin),generation_receipt_sha256=sha(origin),normalized_directory=source.stem)
    if region_repair:rec.update(parent_split_receipt=str(parent_path),parent_split_receipt_sha256=sha(parent_path),repair_scope=region+' region only')
    receipt=out/'execution-receipt.json';save(receipt,rec)
    os.environ.update(HF_HOME=str(ROOT/'.local/cache/see-through-hf'),TORCH_HOME=str(ROOT/'.local/cache/see-through-torch'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    sys.path[:0]=[str(ROOT/'vendor/see-through/common'),str(ROOT/'vendor/see-through')]
    import numpy as np,torch
    from PIL import Image
    from utils import inference_utils as native
    from utils.cv import center_square_pad_resize
    from utils.torch_utils import seed_everything
    if region_repair and parent_body_map is None:
        original=np.asarray(Image.open(source).convert('RGBA'))
        condition,canvas,pad=center_square_pad_resize(original,cfg['resolution'],return_pad_info=True)
        parent_condition=parent_path.parent/source.stem/'src_img.png'
        saved_condition=np.asarray(Image.open(parent_condition).convert('RGBA'))
        if not np.array_equal(condition,saved_condition):raise ValueError('Could not reproduce the standard body coordinate system')
        scale=cfg['resolution']/canvas[0]
        parent_body_map=(scale,[float(offset*scale) for offset in pad])
        rec['parent_transform_evidence']={'verified_full_condition':str(parent_condition),'pixel_equal':True,'scale':scale,'translation':parent_body_map[1]}
    commit=subprocess.check_output(['git','-C',str(ROOT/'vendor/see-through'),'rev-parse','HEAD'],text=True).strip()
    if commit!='df019de5129d6c4b406587a14c3501669441a783':raise ValueError('Native source changed')
    native_source=ROOT/'vendor/see-through/common/utils/inference_utils.py'
    tree=ast.parse(native_source.read_text(encoding='utf-8'));fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='apply_layerdiff')
    stop=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='saved' for t in n.targets))
    fn.name='load_single_pipeline';fn.body=fn.body[:stop]+[ast.Return(value=ast.Name(id='pipeline',ctx=ast.Load()))]
    module=ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[]));(out/'loader_adapter.txt').write_text(ast.unparse(module),encoding='utf-8')
    exec(compile(module,'<native loader>','exec'),native.__dict__)
    allowed_tags={0:('objects','bottomwear','legwear'),1:('headwear',)}
    conditioned=[tag for tags in allowed_tags.values() for tag in tags if tag+'_prompt' in cfg]
    if conditioned and (not region_repair or len(conditioned)!=1 or conditioned[0] not in allowed_tags[selected_groups[0]]):
        raise ValueError('Text conditioning must target the selected native group')
    text_tag=conditioned[0] if conditioned else ('objects' if selected_groups==[0] else 'headwear')
    region_prompt=cfg.get(text_tag+'_prompt')
    if region_prompt is not None and (not isinstance(region_prompt,str) or not region_prompt.startswith(text_tag+', ') or len(region_prompt)>240):
        raise ValueError('Unexpected native region conditioning')
    pipe=native.load_single_pipeline(str(source),str(ROOT/'models/see-through/layerdiff'),
                                     group_offload=True,cache_tag_embeds=region_prompt is None)
    if region_prompt:
        # Keep all trained output positions, changing only the named input
        # to the original text encoder for this independent region pass.
        pipe.cache_tag_embeds(unload_textencoders=False)
        embedded,pooled=pipe.encode_cropped_prompt_77tokens([region_prompt])
        pipe._cached_prompt_embeds[region_prompt]=[embedded.cpu(),pooled.cpu()]
        pipe.text_encoder.cpu();pipe.text_encoder_2.cpu()
        pipe.text_encoder=pipe.text_encoder_2=torch.nn.Identity()
        del embedded,pooled
        gc.collect();torch.cuda.empty_cache()
    if pipe.unet.get_tag_version()!='v3' or list(pipe.unet.config.group_embedding_num)!=[13,11]:raise ValueError('Native groups changed')
    image=Image.open(source).convert('RGBA');resolution=cfg['resolution'];normalized=out/source.stem;normalized.mkdir();body_map=parent_body_map
    for group,tags in ((0,BODY),(1,HEAD)):
        if group not in selected_groups:continue
        box=cfg['head_crop_xyxy'] if group==1 else (cfg['object_crop_xyxy'] if selected_groups==[0] else [0,0,*image.size])
        if verify_frozen_docs()!=freeze:raise ValueError('Frozen requirements changed')
        x0,y0,x1,y1=box
        if not (0<=x0<x1<=image.width and 0<=y0<y1<=image.height):raise ValueError('Crop outside image')
        condition,pad_size,pad_pos=center_square_pad_resize(np.asarray(image.crop(tuple(box))),resolution,return_pad_info=True)
        scale=resolution/pad_size[0];translation=[(pad_pos[0]-x0)*scale,(pad_pos[1]-y0)*scale]
        directory=out/('raw_body' if group==0 else 'raw_head');directory.mkdir();Image.fromarray(condition).save(directory/'conditioning_only.png')
        prompts=[region_prompt if region_prompt and t==text_tag else t for t in tags]
        item={'group':group,'crop_xyxy':box,'source_to_group':{'scale':scale,'translation':translation},'parts':[],'conditioning_only_sha256':sha(directory/'conditioning_only.png')}
        if prompts!=tags:item['text_prompts']=prompts
        rec.update(status='generating_group_'+str(group),source_commit=commit,source_sha256=sha(native_source));rec['groups'].append(item);save(receipt,rec)
        print('Native group '+str(group)+': '+str(len(tags))+' labels, '+str(cfg['steps'])+' steps',flush=True)
        seed_everything(cfg['seed']);rng=torch.Generator(device=pipe.unet.device).manual_seed(cfg['seed'])
        arrays=pipe(strength=1.0,num_inference_steps=cfg['steps'],batch_size=1,generator=rng,guidance_scale=1.0,prompt=prompts,negative_prompt='',fullpage=condition,group_index=group).images
        if len(arrays)!=len(tags):raise ValueError('Missing native labels')
        if group==0 and not region_repair:
            body_map=(scale,translation);Image.fromarray(condition).save(normalized/'src_img.png')
        bs,bt=body_map;factor=bs/scale;offset=[bt[i]-factor*translation[i] for i in range(2)]
        item['group_to_body']={'scale':factor,'translation':offset}
        for tag,arr in zip(tags,arrays):
            filename=tag.replace(' ','_')+'.png';raw=directory/filename;part=Image.fromarray(arr);part.save(raw)
            normalized_part=part if group==0 and not region_repair else part.transform((resolution,resolution),Image.Transform.AFFINE,(1/factor,0,-offset[0]/factor,0,1/factor,-offset[1]/factor),resample=Image.Resampling.BICUBIC)
            dest=normalized/(tag+'.png');normalized_part.save(dest)
            item['parts'].append({'tag':tag,'native_path':str(raw),'native_sha256':sha(raw),'normalized_path':str(dest),'normalized_sha256':sha(dest),'source_kind':'native_generated','original_native_resolution':list(part.size),'normalized_for_depth_only':group==1 or region_repair})
        save(receipt,rec);del arrays;gc.collect();torch.cuda.empty_cache()
    native.layerdiff_pipeline=None;pipe=None;gc.collect();torch.cuda.empty_cache()
    if selected_groups==[0,1]:
        rec['status']='native_depth';save(receipt,rec);print('Native semantic layers complete; generating depth',flush=True)
        native.apply_marigold(str(source),str(ROOT/'models/see-through/depth'),save_dir=str(out),seed=cfg['seed'],resolution=768,num_inference_steps=30,group_offload=True)
    else:rec['depth_notice']='The registered '+region+' crop retains native semantic output; the parent supplies full-body depth.'
    rec.update(status='completed',source_pixels_from_original_used_as_layers=False,original_head_generation_retained=True,finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    save(receipt,rec);verify_frozen_docs();print('Single front native body/head/depth completed',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',required=True,type=Path);a=p.parse_args();main(a.spec.resolve())
