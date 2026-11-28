"""Read selected installed feature classes for a bounded native API adapter."""
from pathlib import Path
import argparse,hashlib,json,subprocess,zipfile
from cubism_native_export import ROOT,APP,JAR_SHA

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(a):
    jar=APP/'lib/Live2D_Cubism.jar';cfr=ROOT/'.local/reverse/cfr-0.152.jar'
    if sha(jar)!=JAR_SHA:raise ValueError('Installed version changed')
    if sha(cfr)!='f686e8f3ded377d7bc87d216a90e9e9512df4156e75b06c655a16648ae8765b2':raise ValueError('Decompiler changed')
    out=a.output.resolve()
    if not out.is_relative_to(ROOT/'workspace'):raise ValueError('Project local evidence required')
    out.mkdir(parents=True,exist_ok=True);records=[]
    with zipfile.ZipFile(jar) as archive:
        for name in a.classes:
            if not name.startswith(('com.live2d.cubism.doc.model.extension.rotate3d.','com.live2d.cubism.doc.model.deformer.autoDeformerCreate.')):raise ValueError('Outside feature scope')
            member=name.replace('.','/')+'.class';data=archive.read(member)
            folder=out/('class_'+name.encode().hex());folder.mkdir(exist_ok=True)
            target=folder/(name.rsplit('.',1)[-1]+'.class')
            if not target.exists():target.write_bytes(data)
            if not (folder/'source').exists():
                with (folder/'decompile.log').open('w',encoding='utf-8') as log:
                    subprocess.run([str(APP/'jre/bin/java.exe'),'-jar',str(cfr),str(target),'--outputdir',str(folder/'source'),'--silent','true'],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
            candidates=list((folder/'source').rglob('*.java'))
            selected=next((p for p in candidates if p.name==name.rsplit('.',1)[-1]+'.java'),None)
            if selected:
                (folder/'readable.java').write_bytes(selected.read_bytes())
                records.append({'class':name,'member':member,'class_sha256':hashlib.sha256(data).hexdigest(),'readable':str(folder/'readable.java')})
    receipt={'installed_jar_sha256':JAR_SHA,'cfr_sha256':sha(cfr),'classes':records,'scope':'native 3D expression / whole-body deformer integration; no installed binary modifications'}
    (out/'latest_probe.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8');print(json.dumps(receipt,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('classes',nargs='+');a=p.parse_args();main(a)
