"""Resolve specific v7 visual-review gaps without regenerating or re-auditing all poses."""
from pathlib import Path
import argparse,json,shutil,subprocess,sys,threading,time,urllib.request
import numpy as np
from audit_fresh_native_controls import SCRIPT
from capture_neck_roll_editor import open_model
from deepseek_visual_review import call
from deepseek_workflow_driver import ROOT,read,save,sha
from prepare_head_neck_depth_candidate import api
from preview_head_grid import HTML
from preview_project_nine_view_rig import serve
from frozen_docs import verify_frozen_docs


def main(project):
    folder=project/'rigging/native_controls_fresh_v7';b=read(folder/'binding.json');freeze=verify_frozen_docs()
    if b['frozen_snapshot']!=freeze or sha(b['model'])!=b['model_sha256']:raise ValueError('Stale source')
    out=folder/'detail_review';out.mkdir(exist_ok=False)
    poses=[{'name':'neutral','values':{}},{'name':'smile_open','values':{'ParamEyeLSmile':1,'ParamEyeRSmile':1}},
        {'name':'editor_exact','values':{'ParamAngleX':30,'ParamAngleY':-30,'ParamAngleZ':30,'ParamBodyAngleZ':10,'ParamBreath':1,'ParamClothSway':1}}]
    prefix=SCRIPT.split(" await sample('neutral'")[0]
    script=prefix+'\n const poses='+json.dumps(poses)+r''';
 const details=[];
 for(const q of poses){values(q.values);details.push({...inspect(q.name,'detail'),meshes:Object.fromEntries(['Native_face','Native_neck','Native_topwear'].map(id=>[id,world(id)]))});await capture(q.name,true);}
 window.result={status:'rendered_actual_official_Core_and_Framework',kind:'fresh_controls_detail',model_sha256:materials.model_sha256,geometry:details,states:details.length};
 await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});
}
main().catch(async e=>{window.result={status:'failed',error:String(e),stack:e.stack};await fetch('/result',{method:'POST',body:JSON.stringify(window.result)});});</script>'''
    html=HTML.split(' const axis=v=>')[0]+script.replace('REPLACE_BINDING',json.dumps({'measurement':b['measurement']}))
    port=48920;runtime=out/'runtime'
    threading.Thread(target=serve,args=(folder/'sdk',folder/'materials_motion.json',runtime,port),kwargs={'html':html},daemon=True).start()
    for _ in range(75):
        try:
            with urllib.request.urlopen('http://127.0.0.1:'+str(port),timeout=1) as r:
                if r.status==200:break
        except Exception:time.sleep(.2)
    else:raise RuntimeError('Detail preview unavailable')
    with (out/'browser.log').open('x',encoding='utf-8') as log:
        r=subprocess.run([sys.executable,'-B',str(ROOT/'tools/run_web_preview_check.py'),'--url','http://127.0.0.1:'+str(port),'--output',str(out/'browser'),
          '--debug-port',str(port+1),'--compact-result','--expected-kind','fresh_controls_detail','--timeout-seconds','90'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError('Detail runtime failed')
    data=read(runtime/'runtime_result.json');status=api({'op':'status'});previous=Path(status['current']['file'])
    previous_values=api({'op':'extension','action':'parameters','values':{},'reset':False})['values']
    frame=next(w for w in status['windows'] if w['title'].startswith('Live2D Cubism Editor'));captures=[];errors=[]
    try:
        open_model(Path(b['model']));api({'op':'extension','action':'frame_size','width':1600,'height':1000})
        for pose in poses:
            params=api({'op':'extension','action':'parameters','values':pose['values'],'reset':True});time.sleep(.35)
            geometry=api({'op':'extension','action':'native_body','phase':'inspect','mesh_ids':['Native_face','Native_neck','Native_topwear']})
            native={r['id']:np.array(r['positions']) for r in geometry['mesh_geometry']};core=next(r for r in data['geometry'] if r['name']==pose['name'])
            err={k:float(np.max(abs(v.reshape(-1)-core['meshes'][k]))) for k,v in native.items()};errors.append({'pose':pose['name'],'native_vs_core_max_coordinate_error_px':err})
            cap=api({'op':'extension','action':'capture','name':'fresh_detail_'+str(time.time_ns())})
            for row in cap['captures']:
                target=out/('editor_'+pose['name']+'.png');shutil.copy2(row['path'],target);row.update(local_copy=str(target),sha256=sha(target))
            captures.append({'pose':pose,'actual_parameters':params,'geometry':geometry,'capture':cap})
    finally:
        open_model(previous);api({'op':'extension','action':'parameters','values':previous_values,'reset':True})
        api({'op':'extension','action':'frame_size','width':frame['width'],'height':frame['height']})
    save(out/'editor_captures.json',captures);save(out/'editor_core_comparison.json',errors)
    images=[]
    for pose in poses:
        for label,path in [('Actual official Core full resolution',runtime/(pose['name']+'.png')),('Actual native Editor GL with overlays',out/('editor_'+pose['name']+'.png'))]:
            images.append({'label':label+' '+pose['name']+' '+json.dumps(pose['values']),'path':str(path),'sha256':sha(path)})
    prompt=('只补核v7两处待确认点，不重生成、不要求重跑整个检查。六张图是中立、满值笑眼、同一个Editor极值姿态的Core与Editor配对。'
      '请在原尺寸满值笑眼里检查上下眼睑弧线、虹膜切边自然度。再检查同姿态颈部/领口是否实际出现扭曲或分离。'
      '明确纠正旧报告：AngleZ=30是参数端点，实际头倾8度；BodyZ=10映射身体1.8度，随头另加0.3度，共2.1度，不是30/10度，也没有越界。'
      '原生Editor与Core的实际同Pose坐标对照：'+json.dumps(errors)+'。数值只是同步证据，不是美术结论。'
      '前一报告把combined端点称为中间值是不准确的；这批只是3个明确姿态，不代表完整视频。'
      '输出JSON含 decision(candidate/reject/uncertain)、smile_detail、neck_detail、editor_sync_assessment、remaining_visible_problems、limits。不要用一个像素接点吻合替代对颈部轮廓的视觉检查。')
    spec=out/'ds_spec.json';save(spec,{'frozen_snapshot':freeze,'model_sha256':b['model_sha256'],'prompt':prompt,'images':images,'effort':'high'})
    call(spec,out/'ds_review');return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,required=True);a=p.parse_args();main(a.project.resolve())
