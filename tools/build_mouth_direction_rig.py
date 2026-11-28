"""Add nine-direction, depth-aware controls to the verified v9 mouth rigs only.

Creates a new folder and preserves source pixels. Requires independent native
export, numerical and actual Editor checks; this is not character skin closure.
"""
from pathlib import Path
import argparse,json,sys,subprocess,hashlib,math,shutil,uuid
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
from cubism_doc_api import ModelDocument
from build_reusable_mouths import project
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output-dir',required=True,type=Path)
parser.add_argument('--kind',required=True,choices=['normal','canine','shark','vampire'])
args=parser.parse_args();folder=args.output_dir.resolve();fine=32
divisions=[fine,fine] if fine!=12 else [12,8]
bezier=[v//4 for v in divisions]
if folder.exists():raise FileExistsError(folder)
kind=args.kind
assert kind in ['normal','canine','shark','vampire']
source=ROOT/f'assets/library/mouths/front_template_v9/{kind}/mouth_{kind}_front.cmo3'
expected=next(m for m in json.loads((source.parent.parent/'verified_manifest.json').read_text(encoding='utf-8'))['models'] if m['kind']==kind)
if hashlib.sha256(source.read_bytes()).hexdigest()!=expected['sha256']:raise ValueError('Verified v9 source changed')
lock=json.loads((ROOT/'FROZEN_TECH_PATH.lock.json').read_text(encoding='utf-8'))
if hashlib.sha256((ROOT/'FROZEN_TECH_PATH.md').read_bytes()).hexdigest()!=lock['sha256']:raise ValueError('Frozen document/lock mismatch')
doc=ModelDocument(source)
if {doc.source_id(s) for s in doc.sources if s.tag=='CArtMeshSource'}!={'mouth_inner','tongue','teeth_upper','lip_lower','lip_upper'}:raise ValueError('Mouth-only v9 source required')
folder.mkdir(parents=True,exist_ok=False)
# This fixture's PSD places the unscaled 512x512 source at (381,27).
# Read the saved placement root, rather than guessing an anatomical box.
placement=doc.forms(doc.source('TemporaryDeformer'))[0][1]
assert float(placement.get('scale'))==1 and float(placement.get('angle'))==0
stow=doc.select_forms(doc.source('Rotation'),{'ParamMouthOpenY':1})[0]
assert float(stow.get('angle'))==0 and float(stow.get('scale'))==1
raw_offset=np.array([float(placement.get('originX'))+float(stow.get('originX'))-381,
                     float(placement.get('originY'))+float(stow.get('originY'))-27])
rect=[-float(raw_offset[0]),-float(raw_offset[1]),512,512]
ops=[]
for identifier in ['Mouth_SurfaceXY','Mouth_TeethXY','Mouth_TongueXY']:
    ops.append({'op':'create_warp','id':identifier,'parent':'Rotation','rect':rect,'bezier':bezier,'divisions':divisions})
for target,parent in [('mouth_inner','Mouth_SurfaceXY'),('lip_upper','Mouth_SurfaceXY'),('lip_lower','Mouth_SurfaceXY'),
                      ('Rotation2','Mouth_TeethXY'),('Rotation3','Mouth_TongueXY')]:
    ops.append({'op':'reparent_preserve','target':target,'parent':parent})
spec=folder/'native_hierarchy_spec.json';spec.write_text(json.dumps({'operations':ops},indent=2),encoding='utf-8')
static=folder/'mouth_direction_static.cmo3'
subprocess.run([sys.executable,str(ROOT/'tools/cubism_native_hierarchy.py'),str(source),'--spec',str(spec),'--output',str(static)],check=True)
doc=ModelDocument(static);animation=[]
def unproject_front(points,depth):
    u=points[:,0]-256;v=points[:,1]-214;x=u.copy()
    a=24/(205**2*1500);b=1-(24+depth)/1500
    for _ in range(12):x-=(a*u*x*x-x+b*u)/(2*a*u*x-1)
    z=24*(1-(x/205)**2)+depth;y=v*(1500-z)/1500
    return x,y
for identifier,depth in [('Mouth_SurfaceXY',0),('Mouth_TeethXY',-7),('Mouth_TongueXY',-23)]:
    _,form=doc.forms(doc.source(identifier))[0]
    points=np.fromstring(doc.field(form,'positions').text,sep=' ').reshape(-1,2)
    x,y=unproject_front(points+raw_offset,depth);forms=[]
    for pitch in [-20,0,20]:
        for angle_x in [-30,0,30]:
            if angle_x==pitch==0:target=points
            else:target=np.array([project(float(px),float(py),-angle_x,pitch,depth) for px,py in zip(x,y)])-raw_offset
            forms.append({'parameters':{'ParamAngleX':angle_x,'ParamAngleY':pitch},'template_parameters':{},'positions':target.tolist()})
    animation.append({'op':'set_keyform_grid','target':identifier,'keys':{'ParamAngleX':[-30,0,30],'ParamAngleY':[-20,0,20]},'space':'parent_local','forms':forms})
animation.append({'op':'set_parameter','parameter':'ParamAngleY','values':{'minValue':-20,'maxValue':20,'defaultValue':0}})
for op in animation:doc.apply(op)
psd=folder/f'mouth_{kind}_source.psd';shutil.copy2(source.parent/f'mouth_{kind}_source.psd',psd)
layered=next(e for e in doc.root.iter('CLayeredImage') if not e.get('xs.ref'))
doc.field(layered,'psdFile').text=str(psd);doc.field(layered,'psdFileLastModified').text=str(int(psd.stat().st_mtime*1000))
model_source=next(e for e in doc.root.iter('CModelSource') if not e.get('xs.ref'))
doc.field(model_source,'guid').set('uuid',str(uuid.uuid4()))
doc.field(model_source,'name').text='Mouth_'+kind+'_nine_directions'
dest=folder/f'mouth_{kind}_direction.cmo3';doc.write_new(dest)
(folder/'direction_binding_spec.json').write_text(json.dumps({'operations':animation},indent=2),encoding='utf-8')
(folder/'direction_design.json').write_text(json.dumps({'status':'candidate_needs_runtime_and_editor_qa','source':str(source),
 'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'output':str(dest),'raw_offset':raw_offset.tolist(),
 'reference':'build_reusable_mouths.project; same curved-surface/depth projection as the existing nine SVG directions',
 'convention':{'yaw': '-ParamAngleX, positive yaw toward image LEFT','pitch':'ParamAngleY, positive pitch UP'},
 'layers':{'mouth_inner/lip_upper/lip_lower':0,'teeth_upper':-7,'tongue':-23},
 'limitations':['No face, body, native closed mouth or skin coverage','Nine angle keys interpolate the projected surface; this is an authored 2.5D mouth, not a 3D scan','Existing opening/form/mood keys and source pixels must remain intact at center angles']},indent=2),encoding='utf-8')
print(str(dest))
