"""One short check of ownership and nine-key routing in the running Editor."""
from pathlib import Path
import argparse,json,urllib.request

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--binding',required=True,type=Path)
    p.add_argument('--materials',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--port',type=int,default=47849);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    binding=json.loads(a.binding.read_text(encoding='utf-8'));materials=json.loads(a.materials.read_text(encoding='utf-8'))
    def call(action,**kwargs):
        req=urllib.request.Request(f'http://127.0.0.1:{a.port}/api',data=json.dumps({'op':'extension','action':action,**kwargs}).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=40) as response:data=json.load(response)
        assert data['ok'],data
        return data['result']
    live=call('bindings');assert Path(live['file']).resolve()==Path(binding['model']).resolve()
    expected={r['artmesh_id']:r['bone'] for r in binding['sources']}
    assert {r['id'] for r in live['sources']}==set(expected)
    wrong=[r for r in live['sources'] if r['parent']!=expected[r['id']] or r['keyforms']!=9]
    assert not wrong,wrong
    states=[];base_hashes={}
    checks=[(r['id'],{'ParamAngleX':r['yaw'],'ParamAngleY':r['pitch']}) for r in materials['poses']]
    checks += [('head_z',{'ParamAngleZ':24}),('body',{'ParamBodyAngleX':8,'ParamBodyAngleY':6,'ParamBodyAngleZ':6}),
               ('arms',{'ParamArmL':0.8,'ParamArmR':-0.8,'ParamElbowL':0.7,'ParamElbowR':-0.7}),
               ('legs',{'ParamLegL':0.7,'ParamLegR':-0.7}),('wings',{'ParamWingL':0.8,'ParamWingR':-0.8}),
               ('gaze_brows',{'ParamEyeBallX':0.7,'ParamEyeBallY':0.5,'ParamBrowLY':0.6,'ParamBrowRY':0.6}),
               ('hair_skirt',{'ParamHairFront':0.7,'ParamHairBack':-0.6,'ParamTail':0.6,'ParamSkirt':0.8})]
    wrong_sources=[]
    capabilities=json.loads((a.binding.parent/'capabilities.json').read_text(encoding='utf-8'))
    bounds={p['id']:(p['min'],p['max']) for p in capabilities['parameters']}
    for name,values in checks:
        for key,value in values.items():assert bounds[key][0]<=value<=bounds[key][1],(key,value,bounds[key])
        parameters=call('parameters',values=values)
        capture=call('capture',name=a.output.name+'_'+name)
        mesh=call('mesh_state');active=[r for r in mesh['meshes'] if r['opacity']>0.0001]
        pose=name if name in {r['id'] for r in materials['poses']} else 'base_open'
        expected_active={r['artmesh_id'] for r in materials['layers'] if r['pose']==pose}
        if {r['id'] for r in active}!=expected_active:wrong_sources.append(name)
        if name=='base_open':base_hashes={r['id']:r['geometry_sha256'] for r in active}
        changed=sum(r['geometry_sha256']!=base_hashes.get(r['id']) for r in active) if name not in {r['id'] for r in materials['poses']} else None
        states.append({'name':name,'parameters':values,'parameter_readback':{k:parameters['values'][k] for k in values},
                       'active_sources':[r['id'] for r in active],'changed_meshes_vs_base':changed,'capture':capture,
                       'last_updated_msec':mesh['last_updated_msec']})
        print(json.dumps({'state':name,'active_sources':len(active),'changed_meshes_vs_base':changed}),flush=True)
    call('parameters',values={})
    result={'status':'actual_editor_nine_views_and_controls_completed' if not wrong_sources else 'failed',
            'model':live['file'],'parent_checked':len(expected),'parent_or_keyform_mismatch':wrong,'wrong_direction_source_states':wrong_sources,
            'states':states,'ui_input_calls':0,'scope':'Actual installed Editor model/view APIs plus its own native GL framebuffer. Display diagnostics are not a claim of artist approval.'}
    (a.output/'editor_result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    assert not wrong_sources,wrong_sources

if __name__=='__main__':main()
