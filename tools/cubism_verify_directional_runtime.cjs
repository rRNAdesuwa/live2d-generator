// Validate actual compiled material routing with the official Cubism Core API.
// Usage: node cubism_verify_directional_runtime.cjs SDK_DIR DIRECTIONAL_RECEIPT OUTPUT_DIR
// This certifies node source routing only, never artistic/continuous rigging.
const fs=require('fs'),path=require('path'),vm=require('vm'),zlib=require('zlib'),assert=require('assert'),crypto=require('crypto');
const ROOT=path.resolve(__dirname,'..');
const [sdkArg,receiptArg,outArg]=process.argv.slice(2);
if(!sdkArg||!receiptArg||!outArg)throw Error('Expected SDK_DIR DIRECTIONAL_RECEIPT OUTPUT_DIR');
const sdk=path.resolve(sdkArg),receiptPath=path.resolve(receiptArg),out=path.resolve(outArg);
assert(!fs.existsSync(out),'Use a new output directory');
const hash=b=>crypto.createHash('sha256').update(b).digest('hex'),fileHash=p=>hash(fs.readFileSync(p));
const load=p=>JSON.parse(fs.readFileSync(p));
const receipt=load(receiptPath),spec=load(receipt.spec.path),exporter=load(path.join(sdk,'export_receipt.json'));
assert.equal(receipt.schema,'cubism-directional-keyforms-receipt/1');
assert.equal(spec.purpose,'source_routing_probe');
assert.equal(fileHash(receipt.model.path),receipt.model.sha256);
assert.equal(fileHash(receipt.spec.path),receipt.spec.sha256);
assert.equal(exporter.status,'generated_needs_runtime_and_visual_qa');
assert.equal(exporter.source_sha256,receipt.model.sha256);
for(const r of receipt.protected_inputs)assert.equal(fileHash(r.path),r.sha256,'Source changed since binding: '+r.path);
for(const r of exporter.outputs){
 const p=path.resolve(sdk,r.path);assert(p.startsWith(sdk+path.sep),'Unsafe native output path');
 assert.equal(fileHash(p),r.sha256,'SDK file changed since export: '+r.path);
}
const model3=fs.readdirSync(sdk).filter(n=>n.endsWith('.model3.json'));assert.equal(model3.length,1);
const meta=load(path.join(sdk,model3[0])),bytes=fs.readFileSync(path.join(sdk,meta.FileReferences.Moc));
const core=path.join(ROOT,'.local/reference_study/official_mouths/web_sdk');
const corePath=path.join(core,'live2dcubismcore.min.js');
globalThis.__dirname=core;globalThis.require=require;vm.runInThisContext(fs.readFileSync(corePath,'utf8'));
setTimeout(()=>{try{
 const C=Live2DCubismCore,moc=C.Moc.fromArrayBuffer(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength));assert(moc);
 const m=C.Model.fromMoc(moc),p=m.parameters,d=m.drawables;
 assert.equal(d.ids.length,receipt.sources.length);assert.equal(p.values.length,p.ids.length);
 assert.deepEqual(new Set(d.ids),new Set(receipt.sources.map(s=>s.artmesh_id)));
 const indices=Object.fromEntries(d.ids.map((id,i)=>[id,i])),axes=spec.axes;
 for(const a of axes){
  const i=p.ids.indexOf(a.id);assert(i>=0);assert.equal(p.minimumValues[i],a.keys[0]);
  assert.equal(p.maximumValues[i],a.keys[2]);assert.equal(p.defaultValues[i],0);
 }
 for(const slot of spec.slots){
  const regions=new Set(receipt.sources.filter(r=>r.slot===slot.id).map(r=>{const i=indices[r.artmesh_id];return JSON.stringify([d.textureIndices[i],Array.from(d.vertexUvs[i])]);}));
  assert.equal(regions.size,9,'Nine directions alias the same texture region: '+slot.id);
 }
 const metadata=d.ids.map((id,i)=>({id,index:i,texture:d.textureIndices[i],flags:d.constantFlags[i],triangles:Array.from(d.indices[i]),uvs:Array.from(d.vertexUvs[i]),masks:Array.from(d.masks[i])}));
 let finiteFailures=0,sampledStates=0;const nodes=[],captures=[],intermediates=[];
 const samples=a=>[...a.keys,...a.keys.slice(1).map((k,i)=>(k+a.keys[i])/2)].sort((a,b)=>a-b);
 for(const y of samples(axes[1]))for(const x of samples(axes[0])){
  sampledStates++;assert.equal(p.values.length,p.ids.length);p.values.set(p.defaultValues);
  const values={[axes[0].id]:x,[axes[1].id]:y};
  for(const [id,value]of Object.entries(values)){const i=p.ids.indexOf(id);p.values[i]=value;assert.equal(p.values[i],value);}
  m.update();const active=[],exact=axes[0].keys.includes(x)&&axes[1].keys.includes(y);
  for(const r of receipt.sources){
   const i=indices[r.artmesh_id],v=d.opacities[i],visible=C.Utils.hasIsVisibleBit(d.dynamicFlags[i]);
   assert(Number.isFinite(v)&&v>=0&&v<=1);
   for(const n of d.vertexPositions[i])if(!Number.isFinite(n))finiteFailures++;
   if(v>1e-7)active.push({id:r.artmesh_id,pose:r.pose,slot:r.slot,opacity:v,source_sha256:r.source_sha256});
   if(exact){const wanted=+axes.every(a=>r.parameters[a.id]===values[a.id]);
    assert(Math.abs(v-wanted)<1e-7,'Wrong direction at native key: '+r.artmesh_id);if(wanted)assert(visible,'Own source unexpectedly hidden');}
  }
  for(const slot of spec.slots)assert(Math.abs(active.filter(r=>r.slot===slot.id).reduce((v,r)=>v+r.opacity,0)-1)<1e-6);
  if(exact){
   const pose=spec.poses.find(r=>axes.every(a=>r.parameters[a.id]===values[a.id]));assert(pose);
   assert.equal(active.length,spec.slots.length);assert(active.every(r=>r.pose===pose.id));
   if(x||y)assert(active.every(r=>r.pose!==spec.center_pose),'Frontal branch leaked');
   nodes.push({parameters:values,pose:pose.id,active,wrong_direction_contributors:0});
   captures.push({label:pose.id,applied:values,meshes:d.ids.map((id,i)=>({index:i,positions:Array.from(d.vertexPositions[i]),opacity:d.opacities[i],visible:C.Utils.hasIsVisibleBit(d.dynamicFlags[i]),order:m.renderOrders[i],multiply:Array.from(d.multiplyColors.slice(i*4,i*4+4)),screen:Array.from(d.screenColors.slice(i*4,i*4+4))}))});
  }else intermediates.push({parameters:values,active_branches:active.length,geometric_transition_verified:false});
 }
 assert.equal(nodes.length,9);assert.equal(finiteFailures,0);
 fs.mkdirSync(out,{recursive:false});
 fs.writeFileSync(path.join(out,'runtime_geometry.json.gz'),zlib.gzipSync(Buffer.from(JSON.stringify({metadata,textures:meta.FileReferences.Textures,poses:captures}))));
 const result={schema:'cubism-directional-core-verification/1',status:'actual_Core_9_nodes_correct_same_direction_images_only',ui_input_calls:0,nodes_verified:9,
  source_branches:receipt.sources.length,compiled_keyforms:receipt.keyform_count,sampled_states:sampledStates,finite_failures:finiteFailures,
  front_contributors_at_8_noncenter_nodes:0,wrong_direction_contributors_at_nodes:0,native_moc_sha256:hash(bytes),core_js_sha256:fileHash(corePath),
  directional_receipt:{path:receiptPath,sha256:fileHash(receiptPath)},native_export_receipt:{path:path.join(sdk,'export_receipt.json'),sha256:fileHash(path.join(sdk,'export_receipt.json'))},
  model:receipt.model,nodes,intermediates,art_acceptance:false,continuous_rigging_acceptance:false,complete_rigging:false,
  limitation:'Source routing only. Native source geometry with opacity interpolation can ghost. Source defects and combined parts remain unresolved.'};
 fs.writeFileSync(path.join(out,'source_routing_core_result.json'),JSON.stringify(result,null,2));
 m.release();moc._release();
 console.log(JSON.stringify({status:result.status,nodes:9,source_branches:result.source_branches,compiled_keyforms:result.compiled_keyforms,frontal_leaks:0,complete_rigging:false}));
}catch(error){console.error(error.stack);process.exitCode=1;}},350);
