"""Record an actual image-tool annotation and observations against the current native frames."""
import argparse
import shutil
from pathlib import Path

from frozen_docs import verify_frozen_docs
from psd_workflow import read, sha, write
from run_character_binding import artifact


def record(directory, annotation, prompt, observations, passed):
    req = directory/'review_request.json'
    data = read(req)
    audit = read(directory/'audit.json')
    if (data['frozen_snapshot'] != verify_frozen_docs() or artifact(data['model']['path']) != data['model']
            or data['model']['sha256'] != audit['model_sha256'] or data['audit'] != artifact(directory/'audit.json')):
        raise ValueError('Stale model or audit')
    for row in [*data['inputs'], *audit.get('frames',[]), *audit.get('views',[])]:
        if sha(row.get('path') or row['file']) != row['sha256']:
            raise ValueError('Raw frame changed')
    dest = directory/'imagegen_annotation.png'
    if dest.exists() or (directory/'review.json').exists():
        raise FileExistsError('A decision already exists for this version')
    shutil.copyfile(annotation,dest)
    write(directory/'review.json',{
        'stage':data['stage'], 'status':'passed' if passed else 'needs_repair', 'model_sha256':data['model']['sha256'],
        'request_sha256':sha(req),'frozen_snapshot':data['frozen_snapshot'],'audit':data['audit'],
        'imagegen':{'tool':'image_gen.imagegen','input':data['inputs'][0],'inputs':data['inputs'],
                    'output':artifact(dest),'original_file':str(annotation),'prompt':prompt},
        'raw_frame_reviewed':True,'observations':observations,'user_acceptance':False})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('annotation',type=Path)
    parser.add_argument('--prompt',required=True)
    parser.add_argument('--observation',action='append',required=True)
    parser.add_argument('--decision',choices=['passed','needs_repair'],required=True)
    args=parser.parse_args()
    record(args.directory.resolve(),args.annotation.resolve(),args.prompt,args.observation,args.decision=='passed')
