"""Publish and verify a versioned Cubism model and every referenced runtime asset."""
import argparse
import shutil
import tempfile
from pathlib import Path

from frozen_docs import verify_frozen_docs
from psd_workflow import ROOT, read, sha, under, write


def runtime_files(model3):
    refs = read(model3)['FileReferences']
    names = [refs['Moc'], *refs['Textures']]
    names.extend(refs[key] for key in ('Physics', 'Pose', 'UserData', 'DisplayInfo') if key in refs)
    names.extend(entry['File'] for entry in refs.get('Expressions', []))
    for motions in refs.get('Motions', {}).values():
        for motion in motions:
            names.append(motion['File'])
            if motion.get('Sound'):
                names.append(motion['Sound'])
    return [model3, *(under(model3.parent/name, model3.parent) for name in dict.fromkeys(names))]


def verify(folder):
    receipt = read(folder/'FROZEN_MODEL.json')
    for name, expected in receipt['files'].items():
        path = under(folder/name, folder)
        if path.stat().st_size != expected['bytes'] or sha(path) != expected['sha256']:
            raise ValueError(f'Frozen asset changed: {name}')
    entry = folder/receipt['runtime']
    if any(p.relative_to(folder).as_posix() not in receipt['files'] for p in runtime_files(entry)):
        raise ValueError('Runtime references an unfrozen file')
    return receipt


def publish(plan):
    config = read(plan)
    docs = verify_frozen_docs()
    project = under(ROOT/config['project'], ROOT/'workspace')
    under(plan, project/'rigging/config')
    destination = under(ROOT/config['destination'], ROOT/'output/rigging'/project.name)
    if destination.exists():
        receipt = verify(destination)
        if receipt['plan_sha256'] != sha(plan):
            raise FileExistsError(destination)
        return destination
    source = under(ROOT/config['editable'], project/'rigging')
    sdk = under(ROOT/config['runtime'], source.parent)
    psd_manifest = under(ROOT/config['materials'], ROOT/'output/psd'/project.name)
    materials = read(psd_manifest)
    psd = Path(materials['psd'])
    if (docs != config['frozen_snapshot'] or sha(source) != config['editable_sha256']
            or sha(psd_manifest) != config['materials_sha256'] or sha(psd) != materials['psd_sha256']):
        raise ValueError('Release inputs differ from the approved plan')
    files = {source.name: source}
    files.update({f'sdk/{p.relative_to(sdk.parent).as_posix()}': p for p in runtime_files(sdk)})
    project_plan = project/'raw/config/plan.json'
    if project_plan.is_file() and read(project_plan).get('rigging_handoff_schema'):
        from native_rig_attachments import checked_audit
        checked = checked_audit(project, source, 'final', sdk)
        files['review/attachments.json'] = Path(checked['report'])
    for name, spec in config['evidence'].items():
        path = under(ROOT/spec['path'], project/'rigging')
        if sha(path) != spec['sha256']:
            raise ValueError(f'Review changed: {name}')
        files['review/'+name] = path
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp)/'release'
        stage.mkdir()
        for relative, origin in files.items():
            target = under(stage/relative, stage)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origin, target)
        write(stage/'FROZEN_MODEL.json', {
            'schema': 'character-rig-release/1', 'character': project.name, 'scope': config['scope'],
            'editable': source.name, 'runtime': 'sdk/'+sdk.name, 'plan_sha256': sha(plan),
            'source_psd': str(psd.relative_to(ROOT)), 'source_psd_sha256': sha(psd),
            'source_layer_count': len(materials['layers']), 'frozen_snapshot': docs,
            'files': {n: {'bytes': p.stat().st_size, 'sha256': sha(p)} for n, p in files.items()}})
        verify(stage)
        if verify_frozen_docs() != docs:
            raise ValueError('Project requirements changed during publication')
        stage.rename(destination)
    verify(destination)
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['publish', 'verify'])
    parser.add_argument('path', type=Path)
    args = parser.parse_args()
    location = args.path.resolve()
    if args.mode == 'publish':
        print(publish(location))
    else:
        print(verify(location)['editable'])
