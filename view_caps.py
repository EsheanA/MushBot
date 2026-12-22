"""Inspect a filtered scene and its candidate suction contacts as an offline, standalone HTML viewer."""
import argparse
import base64
import json
from pathlib import Path
import numpy as np


from planning.candidates import generate_candidates


def load_scene(folder, radius_mm=5.0, count=5, separation=15.0):
    caps = []
    for path in sorted(folder.glob('cap_*.npz')):
        with np.load(path) as data:
            xyz = data['xyz']
            normal = data['normal']
            contact = xyz[int(data['contact_index'])]
            if not np.isfinite(xyz).all() or not np.isclose(np.linalg.norm(normal), 1):
                raise ValueError(f'Invalid geometry in {path}')
            np.testing.assert_allclose(contact, data['world_contact'][:3, 3])
            packed = np.column_stack((xyz, data['rgb'])).astype('<f4')
            caps.append(dict(id=int(path.stem.split('_')[1]),
                             p=contact.tolist(), n=normal.tolist(),
                             candidates=generate_candidates(data, radius_mm, count, separation),
                             points=base64.b64encode(packed.tobytes()).decode()))
    if not caps:
        raise SystemExit(f'No cap files found in {folder}')
    return caps


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MushroomRobot · 3D inspection</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0d151b;color:#eff6f6;font:15px system-ui}
main{max-width:1500px;margin:auto;padding:clamp(12px,3vw,38px)}
header,nav,footer{display:flex;align-items:center;flex-wrap:wrap;gap:12px}
header,footer{justify-content:space-between}h1{font-size:24px;margin:0;font-weight:560}
small,footer,#counts{color:#afc1cb;font-size:13px}nav{margin:18px 0 10px}
button,select{font:inherit;color:inherit;background:#1a2a34;border:1px solid #364b58;padding:8px 12px;border-radius:8px;cursor:pointer}
button:hover,select:hover{border-color:#62dec9}input{accent-color:#62dec9}
canvas{display:block;width:100%;height:clamp(350px,60vh,790px);border-radius:12px;touch-action:none;cursor:grab;background:#111e26}
canvas:active{cursor:grabbing}#info{display:flex;gap:12px 32px;flex-wrap:wrap;margin:18px 0;font-variant-numeric:tabular-nums}
small{display:block;margin-bottom:5px}footer{line-height:1.65}b{font-weight:550}
</style>
<main><header><h1>MushroomRobot / Cap geometry</h1><span id="counts"></span></header>
<nav><select id="cap" aria-label="Selected mushroom"></select>
<select id="candidate" aria-label="Contact candidate"></select>
<label><input type="checkbox" id="solo"> Isolate</label>
<label><input type="checkbox" id="arrows" checked> Other cap normals</label>
<button id="topview">Overhead</button><button id="side">Side</button><button id="reset">Reset view</button></nav>
<canvas aria-label="Rotatable 3D point cloud with contact points and normal vectors"></canvas>
<div id="info" aria-live="polite"></div>
<footer><span>Drag to orbit · Scroll to zoom · Click a cap to select</span>
<span><b style="color:#66edd3">↑ Upward</b> &nbsp; <b style="color:#ff9475">↓ Downward</b> · Arrows overlaid for visibility</span></footer>
<footer>Letters show sampling order. The ring shows the proposed cup rim. No collision or seal checks.</footer>
<footer>World coordinates · Illustrative calibration · Arrows show outward normals, opposite the approach direction.</footer>
</main>
<script>
const caps=CAP_DATA;
const $=id=>document.getElementById(id),cv=document.querySelector('canvas'),ctx=cv.getContext('2d');
const select=$('cap'), solo=$('solo'), arrows=$('arrows');
let total=0;
for(const cap of caps){
 cap.a=new Float32Array(Uint8Array.from(atob(cap.points),c=>c.charCodeAt(0)).buffer);
 delete cap.points;
 total+=cap.a.length/6;
 select.add(new Option('Cap '+cap.id+' · '+cap.candidates.length+' candidates',cap.id));
}
$('counts').textContent=caps.length+' caps · '+total.toLocaleString()+' points';
select.value=String(caps.find(c=>c.id===4)?.id??caps[0].id);
const candidate=$('candidate');
const letter=i=>String.fromCharCode(65+i);
function updateOptions(){
 const cap=caps.find(c=>c.id===+select.value);
 candidate.replaceChildren();
 cap.candidates.forEach((q,i)=>candidate.add(new Option('Candidate '+letter(i),i)));
 candidate.add(new Option(cap.candidates.length?'Centroid baseline':'No candidates · baseline only',-1));
 candidate.value=cap.candidates.length?'0':'-1';
}
updateOptions();
let yaw=0,pitch=0.93,zoom=1,drag=null,hit,frame=0;
const fmt=(v,k)=>v.map(n=>n.toFixed(k)).join(', ');
function draw(){
 frame=0;
 const chosen=caps.find(c=>c.id===+select.value), list=solo.checked?[chosen]:caps;
 const W=cv.clientWidth,H=cv.clientHeight;
 if(!W||!H)return;
 cv.width=W;cv.height=H;
 const a=Math.sin(yaw),b=Math.cos(yaw),s=Math.sin(pitch),t=Math.cos(pitch);
 const lo=[Infinity,Infinity,Infinity],hi=lo.map(x=>-x);
 for(const {a:data} of list)for(let i=0;i<data.length;i+=6)for(let j=0;j<3;j++){
  lo[j]=Math.min(lo[j],data[i+j]);hi[j]=Math.max(hi[j],data[i+j]);
 }
 const [cx,cy,cz]=lo.map((x,j)=>(x+hi[j])/2);
 const span=hi.map((x,j)=>x-lo[j]),wide=Math.abs(b)*span[0]+Math.abs(a)*span[1];
 const tall=s*(Math.abs(a)*span[0]+Math.abs(b)*span[1])+t*span[2];
 const scale=zoom*Math.min(W*.88/Math.max(wide,1),H*.71/Math.max(tall,1));
 function project([x,y,z]){
  x-=cx;y-=cy;z-=cz;
  return [W/2+scale*(b*x-a*y),H*.54-scale*(s*(a*x+b*y)+t*z)];
 }
 const image=ctx.createImageData(W,H),buf=image.data,depth=new Float32Array(W*H).fill(-Infinity);
 hit=new Int32Array(W*H).fill(-1);
 const r=Math.min(6,Math.max(1,Math.floor(scale*.28)));
 for(const cap of list){
  const p=cap.a;
  for(let i=0;i<p.length;i+=6){
   const x=p[i]-cx,y=p[i+1]-cy,z=p[i+2]-cz,u=a*x+b*y;
   const X=Math.round(W/2+scale*(b*x-a*y)),Y=Math.round(H*.54-scale*(s*u+t*z)),D=s*z-t*u;
   if(X< -r||X>=W+r||Y< -r||Y>=H+r)continue;
   for(let j=Math.max(0,Y-r);j<=Math.min(H-1,Y+r);j++)
   for(let k=Math.max(0,X-r);k<=Math.min(W-1,X+r);k++){
    const q=j*W+k;
    if(depth[q]>=D)continue;
    depth[q]=D;hit[q]=cap.id;
    for(let ch=0;ch<3;ch++)buf[4*q+ch]=p[i+3+ch];
    buf[4*q+3]=255;
   }
  }
 }
 ctx.putImageData(image,0,0);
 function arrow(cap,active=false){
  const [x,y]=project(cap.p);
  const length=Math.min(24,Math.min(W,H)*.19/scale);
  const [u,v]=project(cap.p.map((q,i)=>q+length*cap.n[i]));
  const theta=Math.atan2(v-y,u-x);
  ctx.strokeStyle=ctx.fillStyle=cap.n[2]<0?'#ff9475':'#66edd3';
  ctx.lineWidth=active?3:1.6;ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(u,v);
  if(Math.hypot(u-x,v-y)>9)for(const sign of [-1,1]){
   ctx.moveTo(u,v);ctx.lineTo(u-7*Math.cos(theta+sign*.5),v-7*Math.sin(theta+sign*.5));
  }
  ctx.stroke();ctx.beginPath();ctx.arc(x,y,active?5:2.7,0,7);ctx.fill();
  if(active){
   ctx.strokeStyle='#fff';ctx.lineWidth=2;ctx.beginPath();ctx.arc(x,y,10,0,7);ctx.stroke();
   ctx.font='bold 14px system-ui';ctx.strokeStyle='#0d151b';ctx.lineWidth=4;
   ctx.strokeText('#'+cap.id,x+13,y+7);ctx.fillStyle='#fff';ctx.fillText('#'+cap.id,x+13,y+7);
  }
 }
 if(arrows.checked)for(const cap of list)if(cap!==chosen)arrow(cap);
 const index=Number(candidate.value);
 const target=chosen.candidates[index]??chosen;
 if(index>=0){
  // Project the circular rim using the gripper's local X and Y directions.
  ctx.strokeStyle='#ffce73';ctx.lineWidth=2;ctx.beginPath();
  for(let j=0;j<=64;j++){
   const angle=2*Math.PI*j/64;
   const rim=target.p.map((v,i)=>v+target.radius_mm*(
    Math.cos(angle)*target.world_contact[i][0]+Math.sin(angle)*target.world_contact[i][1]));
   const [x,y]=project(rim);
   if(j===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);
  }
  ctx.stroke();
 }
 arrow({...target,id:chosen.id+(index<0?'':letter(index))},true);
 if(solo.checked){
  chosen.candidates.forEach((q,i)=>{
   if(i===index)return;
   const [x,y]=project(q.p);
   ctx.fillStyle='#ffce73';ctx.beginPath();ctx.arc(x,y,4,0,7);ctx.fill();
   ctx.fillText(letter(i),x+6,y-5);
  });
 }
 const angle=Math.acos(Math.max(-1,Math.min(1,target.n[2])))*180/Math.PI;
 const fields=[['Selected', 'Cap '+chosen.id],['Points',(chosen.a.length/6).toLocaleString()],['Contact XYZ (mm)',fmt(target.p,2)],['Normal XYZ',fmt(target.n,3)],['Tilt from +Z',angle.toFixed(1)+'°']];
 if(index>=0)fields.push(
  ['Pixel (u, v)',target.uv.join(', ')],
  ['Edge distance',target.edge_px.toFixed(1)+' px'],
  ['Cup radius',target.radius_mm+' mm / '+target.radius_px.toFixed(1)+' px'],
  ['PCA samples',target.neighbors],
  ['RMS plane error',target.rms_mm.toFixed(3)+' mm']);
 else fields.push(['Reference','Centroid baseline only']);
 $('info').innerHTML=fields.map(([k,v])=>'<div><small>'+k+'</small>'+v+'</div>').join('');
}
function redraw(){if(!frame)frame=requestAnimationFrame(draw)}
function view(angle){pitch=angle;yaw=0;zoom=1;redraw()}
$('reset').onclick=()=>view(.93);$('topview').onclick=()=>view(Math.PI/2);$('side').onclick=()=>view(0);
select.onchange=()=>{updateOptions();zoom=1;redraw()};
solo.onchange=()=>{zoom=1;redraw()};
candidate.onchange=arrows.onchange=redraw;
cv.onpointerdown=e=>{cv.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY,yaw,pitch]};
cv.onpointermove=e=>{
 if(!drag)return;
 yaw=drag[2]+(e.clientX-drag[0])*.009;
 pitch=Math.max(0,Math.min(Math.PI/2,drag[3]+(e.clientY-drag[1])*.008));redraw();
};
cv.onpointerup=e=>{
 if(drag&&Math.hypot(e.clientX-drag[0],e.clientY-drag[1])<4&&hit){
  const id=hit[Math.floor(e.offsetY)*cv.width+Math.floor(e.offsetX)];
  if(id>=0){select.value=String(id);updateOptions();redraw()}
 }
 drag=null;
};
cv.onpointercancel=()=>drag=null;
cv.onwheel=e=>{e.preventDefault();zoom=Math.max(.4,Math.min(12,zoom*Math.exp(-e.deltaY*.002)));redraw()};
new ResizeObserver(redraw).observe(cv);draw();
</script></html>"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scene', type=Path, nargs='?')
    parser.add_argument('--out', type=Path, default=Path('cap-viewer.html'))
    parser.add_argument('--radius-mm', type=float, default=5.0)
    parser.add_argument('--separation-px', type=float, default=15.0)
    parser.add_argument('--count', type=int, choices=range(1, 27), default=5)
    parser.add_argument('--export', type=Path, help='Optional JSON of world-frame candidates')
    args = parser.parse_args()
    scene = args.scene
    if scene is None:
        scenes = sorted({p.parent for p in Path('runs/connected/predictions').glob('*/cap_*.npz')})
        if len(scenes) != 1:
            parser.error('Specify one scene folder containing cap_*.npz')
        scene = scenes[0]
    caps = load_scene(scene, args.radius_mm, args.count, args.separation_px)
    total = sum(len(cap['candidates']) for cap in caps)
    empty = sum(not cap['candidates'] for cap in caps)
    print(total, 'candidates across', len(caps), 'caps;', empty, 'caps without candidates')
    if args.export:
        args.export.parent.mkdir(parents=True, exist_ok=True)
        results = {cap['id']: cap['candidates'] for cap in caps}
        args.export.write_text(json.dumps(results, indent=2, allow_nan=False), encoding='utf8')
    args.out.write_text(PAGE.replace('CAP_DATA', json.dumps(caps)), encoding='utf8')
    print(len(caps), 'caps in', args.out.resolve())
