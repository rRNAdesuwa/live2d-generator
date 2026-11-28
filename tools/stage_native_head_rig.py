"""Create and inspect this project's native Cubism head hierarchy and face keys."""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from capture_neck_roll_editor import open_model
from cubism_doc_api import ModelDocument
from cubism_native_autoface_ops import SLIDER_GROUPS
from frozen_docs import verify_frozen_docs
from prepare_head_neck_depth_candidate import api
from psd_workflow import ROOT, read, sha, write


def artifact(path):
    return {'path': str(path), 'sha256': sha(path)}


def verified(record, parent):
    path = Path(record['path']).resolve()
    if not path.is_relative_to(parent) or sha(path) != record['sha256']:
        raise ValueError('Missing or modified project artifact: ' + str(path))
    return path


def source_inventory(model):
    doc = ModelDocument(model)
    parents = {}
    for source in doc.sources:
        target = doc.resolve(doc.named(source, 'targetDeformerGuid', 'CDeformerGuid'))
        if target is not None:
            parents[doc.source_id(source)] = target.get('uuid')
    ids = {}
    for source in doc.sources:
        guid = doc.source_guid(source)
        if guid is not None and guid.get('uuid'):
            ids[guid.get('uuid')] = doc.source_id(source)
    return {name: ids.get(guid) for name, guid in parents.items()}


def repair_native_eye_frames(body, generated, face_parts, folder):
    """Recover visible eye and brow meshes if native automatic frames degenerate."""
    source = ModelDocument(body)
    result = ModelDocument(generated)
    base = source_inventory(body)
    targets = {
        'Native_iris_LEFT':'LEFT_EYE_BALL','Native_iris_RIGHT':'RIGHT_EYE_BALL',
        'Native_brow_LEFT':'LEFT_BROW','Native_brow_RIGHT':'RIGHT_BROW',
    }
    inserts = {}
    for name, category in targets.items():
        mesh = result.source(name)
        old_form = result.forms(mesh)[0][1]
        old = np.fromstring(result.field(old_form,'positions').text, sep=' ')
        if np.isfinite(old).all():
            continue
        parent = base[name]
        native_id = face_parts[category][0]['id']
        original = source.source(name)
        positions = np.fromstring(source.field(source.forms(original)[0][1],'positions').text,sep=' ').reshape(-1,2)
        if not np.isfinite(positions).all():
            raise ValueError('The native body input already has invalid geometry for '+name)
        # Automatic eye creation initially attached these meshes beneath empty
        # semantic warps. Replace that frame with a regular warp in the same
        # native, nondegenerate coordinate space as the original eye.
        left, top = positions.min(0)-2
        w,h = np.ptp(positions,axis=0)+4
        d = result.source(native_id)
        reference = result.resolve(result.named(d,'targetDeformerGuid','CDeformerGuid'))
        parent_guid = result.source_guid(result.source(parent))
        if reference is None or reference.get('uuid') != parent_guid.get('uuid'):
            result.set_ref(result.named(d,'targetDeformerGuid','CDeformerGuid'),parent_guid)
        col = int(result.field(d,'col').text)
        row = int(result.field(d,'row').text)
        grid = np.array([[left+w*x/col,top+h*y/row] for y in range(row+1) for x in range(col+1)])
        warp_form = result.forms(d)[0][1]
        wp = result.field(warp_form,'positions')
        wp.text=' '.join(f'{v:.10g}' for v in grid.ravel())
        wp.set('count',str(grid.size))
        result.set_ref(result.named(mesh,'targetDeformerGuid','CDeformerGuid'),result.source_guid(d))
        mesh_form = result.field(old_form,'positions')
        uv = (positions-[left,top])/[w,h]
        mesh_form.text=' '.join(f'{v:.10g}' for v in uv.ravel())
        mesh_form.set('count',str(uv.size))
        inserts[name] = {'native_warp':native_id,'static_parent':parent,'bounds':[left,top,w,h],
                         'unchanged_source_mesh_pixels':True}
    if not inserts:
        return generated
    fixed = folder/'NativeAutoFace_ValidEyeFrames.cmo3'
    result.write_new(fixed)
    write(folder/'eye_frame_repair.json',{'source':artifact(generated),'corrected':artifact(fixed),
          'input_native_body':artifact(body),'mesh_frames':inserts,'user_acceptance':False})
    return fixed


def record_capture(model, stage, directory, controls):
    open_model(model)
    api({'op':'extension', 'action':'parameters', 'reset':True, 'values':controls})
    captured = api({'op':'extension', 'action':'capture', 'name':f'{stage}_{time.time_ns()}'})
    if Path(captured['file']).resolve() != model:
        raise RuntimeError('Editor framebuffer belongs to another document')
    records = []
    for index, row in enumerate(captured['captures']):
        local = directory / f'{stage}_{index}.png'
        shutil.copyfile(row['path'], local)
        records.append(artifact(local))
        if records[-1]['sha256'] != row['sha256']:
            raise RuntimeError('Editor framebuffer changed on copy')
    return records


class Stage:
    def __init__(self, config_path):
        self.spec = read(config_path)
        self.config = config_path
        self.project = Path(self.spec['project']).resolve()
        self.rig = self.project / 'rigging'
        self.freeze = verify_frozen_docs()
        if (not self.project.is_relative_to(ROOT/'workspace') or
                not config_path.is_relative_to(self.rig/'config') or self.spec['frozen_snapshot'] != self.freeze):
            raise ValueError('Expected the current project and frozen snapshot')

    def native(self, model, action, phase, **options):
        if verify_frozen_docs() != self.freeze:
            raise ValueError('Frozen snapshot changed')
        invocation = self.config.parent / f'{self.config.stem}_{phase}.json'
        if invocation.exists():
            raise FileExistsError(invocation)
        write(invocation, {'source':str(model), 'source_sha256':sha(model),
                           'phase':phase, 'frozen_snapshot':self.freeze, **options})
        open_model(model)
        result = api({'op':'extension', 'action':action, 'phase':phase, 'spec':str(invocation)})
        saved = verified(result['model'], model.parent)
        write(self.config.parent / f'{self.config.stem}_{phase}_result.json', result)
        return saved, result

    def hierarchy(self):
        imported = verified(self.spec['source'], self.rig)
        mats_path = verified(self.spec['materials'], self.rig)
        mats = read(mats_path)
        if mats['model'] != str(imported) or mats['model_sha256'] != sha(imported):
            raise ValueError('Static materials do not match the actual imported model')
        review = read(verified(self.spec['source_review'], self.project))
        if review['model_sha256'] != sha(imported) or review['pass_for_hierarchy'] is not True:
            raise ValueError('The current static import still needs visual review')
        out = Path(self.spec['output']).resolve()
        if out.parent != self.rig or not out.name.startswith('native_autoface_'):
            raise ValueError('Use a versioned native hierarchy output')
        out.mkdir()
        staged = out / imported.name
        shutil.copyfile(imported, staged)
        write(out/'materials.json', mats)
        body_options = {}
        if self.spec.get('verified_categories'):
            body_options['verified_categories'] = self.spec['verified_categories']
        body, body_result = self.native(staged, 'native_body', 'auto_deformers', **body_options)
        face, face_result = self.native(body, 'native_autoface', 'create')
        face = repair_native_eye_frames(body,face,face_result['parts'],out)
        parents = source_inventory(face)
        category = body_result['category_deformers']
        face_roots = {item['id'] for roots in face_result['parts'].values() for item in roots}
        connections = {}
        for root in face_roots:
            if parents.get(root) not in face_roots:
                connections[root] = category['FACE_ROT']
        for row in mats['layers']:
            identifier, slot = row['artmesh_id'], row['slot']
            if slot in {'hair_front','hair_back','hair_side','headwear','ear_accessory'}:
                connections[identifier] = category['FACE_ROT']
            elif slot == 'neck':
                connections[identifier] = category['NECK']
            elif slot in {'skirt_front','skirt_back','legwear','footwear'}:
                connections[identifier] = category['LOWER_BODY']
            elif slot in {'topwear','topwear_back','neckwear'}:
                connections[identifier] = category['UPPER_BODY_Z']
        # Separate sock rims, garments and hand-held accessories can have
        # additional attachments measured in the current character's PSD.
        meshes = {row['artmesh_id'] for row in mats['layers']}
        for identifier, native_category in self.spec.get('mesh_category_parents', {}).items():
            if identifier not in meshes or native_category not in category:
                raise ValueError(f'Unregistered anatomical attachment: {identifier}, {native_category}')
            connections[identifier] = category[native_category]
        order = [{'id':name, 'parent':parent} for name,parent in sorted(connections.items())
                 if parents.get(name) != parent]
        eye_children = []
        for side in ('LEFT','RIGHT'):
            iris_parent = face_result['parts'][side+'_EYE_BALL'][0]['id']
            eye_parent = face_result['parts'][side+'_EYE'][0]['id']
            order = [entry for entry in order if entry['id'] != iris_parent]
            if parents.get(iris_parent) != eye_parent:
                eye_children.append({'id':iris_parent,'parent':eye_parent})
        order.extend(eye_children)
        connected, _ = self.native(face, 'native_body', 'connect_hierarchy', connections=order)
        rooted, _ = self.native(connected, 'native_body', 'motion_roots')
        coupled, _ = self.native(rooted, 'native_body', 'coupled_body_roots')
        rooted_parents = source_inventory(coupled)
        compensation = [
            {'op':'create_warp', 'id':'FaceXYCompensation', 'parent':'NativeHeadXY',
             'rect':[0,0,1,1], 'bezier':[2,2], 'divisions':[8,8]},
            *({'op':'reparent_preserve', 'target':name, 'parent':'FaceXYCompensation'}
              for name in sorted(face_roots) if rooted_parents.get(name)=='NativeHeadXY'),
        ]
        if len(compensation) == 1:
            raise ValueError('No actual facial roots are attached to the shared head frame')
        insertion = out/'face_frame_spec.json'
        write(insertion, {'operations':compensation,'source':artifact(coupled),'frozen_snapshot':self.freeze})
        model = out/'HeadFaceHierarchy.cmo3'
        with (out/'face_frame.log').open('w',encoding='utf-8') as log:
            subprocess.run([sys.executable,'-B',str(ROOT/'tools/cubism_native_hierarchy.py'),str(coupled),
                            '--spec',str(insertion),'--output',str(model),'--heap-gb','8'],
                           cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        frames = record_capture(model, 'static_hierarchy', out, {})
        open_model(model)
        ids = [layer['artmesh_id'] for layer in mats['layers']]
        rest = api({'op':'extension','action':'native_body','phase':'inspect','mesh_ids':ids})
        rest.update(model=str(model), model_sha256=sha(model), frozen_snapshot=self.freeze)
        if any(not np.isfinite(mesh['positions']).all() for mesh in rest['mesh_geometry']):
            bad=[mesh['id'] for mesh in rest['mesh_geometry'] if not np.isfinite(mesh['positions']).all()]
            raise ValueError('Visible meshes have invalid native geometry: '+', '.join(bad))
        write(out/'rest_native_geometry.json', rest)
        write(out/'hierarchy.json', {'source':artifact(imported), 'model':artifact(model),
              'materials':artifact(mats_path), 'static_frames':frames, 'parents':source_inventory(model),
              'frozen_snapshot':self.freeze, 'status':'pending_visual_review','user_acceptance':False})
        return model

    def face_keys(self, phase):
        source = verified(self.spec['source'], self.rig)
        created = artifact(source.parent/'native_create_receipt.json')
        options = {'schema':'cubism-native-face-phase/1', 'creation_receipt_sha256':created['sha256']}
        if phase == 'cardinals':
            review = read(verified(self.spec['source_review'], self.project))
            if review['model_sha256'] != sha(source) or review['pass_for_face_keys'] is not True:
                raise ValueError('The current head hierarchy still needs visual review')
            settings = {
                axis: {mode: dict.fromkeys(SLIDER_GROUPS, value) | overrides
                       for mode, (value, overrides) in groups.items()}
                for axis, groups in self.spec['settings'].items()
            }
            options['settings'] = settings
        else:
            options['cardinal_review'] = self.spec['source_review']
        saved, _ = self.native(source, 'native_autoface', phase, **options)
        return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('hierarchy','cardinals','corners'))
    parser.add_argument('spec', type=Path)
    arguments = parser.parse_args()
    stage = Stage(arguments.spec.resolve())
    model = stage.hierarchy() if arguments.phase == 'hierarchy' else stage.face_keys(arguments.phase)
    print(model)


if __name__ == '__main__':
    main()
