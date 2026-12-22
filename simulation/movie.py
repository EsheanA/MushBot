"""Render the RGB-D reconstruction and stream a silent H.264 video to FFmpeg."""
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from planning.poses import transform_points
from simulation.cycle import ease, simulate
from simulation.preview import cup_mesh

W, H, FPS = 1440, 810, 24
WHITE, MINT, GREY, GOLD = '#edf6f7', '#5aebbb', '#a1b9c7', '#ffce78'
BG = '#0a131c'
# The view looks from the front of the bed, slightly to the right.
RIGHT = np.array([.96, .28, 0.])
UP = np.array([-.196, .672, np.sqrt(.51)])
BASIS = np.column_stack([RIGHT, -UP, np.cross(RIGHT, UP)])


@lru_cache(None)
def font(size, bold):
    for name in ['Arial Bold.ttf' if bold else 'Arial.ttf',
                 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf']:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def text(pen, x, y, value, size=22, color=WHITE, bold=False, anchor='lm'):
    pen.text((x, y), str(value), font=font(size, bold), fill=color, anchor=anchor)


def header(pen, title, right):
    pen.rectangle((0, 0, W, 78), fill=BG)
    pen.ellipse((38, 25, 66, 53), outline=MINT, width=3)
    pen.ellipse((47, 34, 57, 44), fill=MINT)
    text(pen, 80, 39, 'MushBot', 30, WHITE, True)
    text(pen, 245, 39, title, 22, GREY)
    text(pen, W-40, 39, right, 19, MINT, True, 'rm')
    pen.line((0, 77, W, 77), fill='#283d4c')


def intro(caps, candidates, image, masked):
    im = Image.new('RGB', (W,H), BG)
    pen = ImageDraw.Draw(im)
    header(pen, 'Mushroom harvesting simulation', 'M18K    /    RGB-D')
    rgb = np.array(Image.open(image).convert('RGB'))
    if masked:
        for cap in caps.values():
            u,v = cap['uv'].T
            mask = np.zeros(rgb.shape[:2], np.uint8)
            mask[v,u] = 1
            rgb[v,u] = rgb[v,u]*.56 + np.array([60,226,174])*.44
            lines,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(rgb, lines, -1, (121,255,214), 2, cv2.LINE_AA)
    photo = Image.fromarray(rgb)
    photo.thumbnail((946, 570))
    im.paste(photo, (38, (H-photo.height)//2))
    text(pen, 1035, 170, '02    /    PERCEPTION' if masked else '01    /    INPUT', 18, MINT, True)
    text(pen, 1035, 223, 'Filtered masks' if masked else 'Mushroom bed', 38, WHITE, True)
    fields = ([(len(caps),'reconstructed caps'), (sum(len(c['xyz']) for c in caps.values()),'surface points'),
               (sum(map(len, candidates.values())), 'grasp candidates')] if masked else
              [(f'{rgb.shape[1]} × {rgb.shape[0]}', 'RGB frame and depth map')]
              + [('YOLO26n-seg','fine-tuned on M18K'),('2 varieties','brown and white buttons')])
    for j,(value,unit) in enumerate(fields):
        y = 318 + j*116
        text(pen, 1035, y, f'{value:,}' if isinstance(value,int) else value, 32, WHITE, True)
        text(pen, 1035, y+38, unit, 22, GREY)
    text(pen, 38, 745, 'Instance segmentation and depth filtering' if masked else 'Recorded RGB image   /   M18K dataset', 21,GREY)
    return np.asarray(im)


def choice(caps, candidates, pick, ros_replay=False):
    """Show the first decision using the cap's actual image coordinates."""
    from planning.ranking import score
    im = Image.new('RGB', (W,H), BG)
    title = 'ROS 2 replay    /    C++ grasp planner' if ros_replay else 'Choosing a suction point'
    header(ImageDraw.Draw(im), title, '03    /    GRASP PLANNING')
    cap = caps[pick.key]
    uv = cap['uv']
    u,v = (uv - uv.min(0)).T
    image = np.full((v.max()+1,u.max()+1,3),[10,19,28],np.uint8)
    image[v,u] = cap['rgb']
    scale = min(590/image.shape[1], 505/image.shape[0])
    x0, y0 = (700-image.shape[1]*scale)/2, (794-image.shape[0]*scale)/2
    im.paste(Image.fromarray(cv2.resize(image,None,fx=scale,fy=scale)),(int(x0), int(y0)))
    pen = ImageDraw.Draw(im)
    text(pen, 48, 125, f'Cap {pick.key}    /    Image view', 24,GREY)
    text(pen, 705, 147, f'Candidate {pick.name} selected',38,WHITE,True)
    text(pen, 705, 204, f'{pick.eligible} eligible grasps across {pick.available_caps} caps',23,GREY)
    xs = (715,850,998,1157,1290)
    for x,title in zip(xs,['POINT','ERROR','TILT','EDGE','SCORE']):
        text(pen, x, 291,title,16,GREY,True)
    other = [d['xyz'] for k,d in caps.items() if k!=pick.key]
    obstacles = np.vstack(other) if other else np.empty((0,3))
    for j,q in enumerate(candidates[pick.key]):
        letter = chr(65+j)
        name = str(pick.key)+letter
        selected = letter == pick.letter
        color = MINT if selected else WHITE
        x,y = np.array([x0,y0]) + (q['uv']-uv.min(0)+.5)*scale
        if selected:
            r = q['radius_px']*scale
            pen.ellipse((x-r,y-r,x+r,y+r),outline=MINT,width=3)
        pen.ellipse((x-17,y-17,x+17,y+17),fill=BG,outline=color,width=2)
        text(pen,x,y,letter,19,color,True,'mm')
        val = pick.score if selected else score(q,obstacles)
        row = (name, f"{q['rms_mm']:.3f} mm", f"{q['tilt_deg']:.1f}°",
               f"{q['edge_px']:.1f} px", 'Reject' if val is None else f'{val:.2f}')
        y = 345+j*57
        if selected:
            pen.rounded_rectangle((700,y-25,1384,y+25),radius=6,fill='#113b39')
        for x,s in zip(xs,row):
            text(pen,x,y,s,22,color,selected)
    text(pen, 705,664,'Weights    50% flatness   /   30% verticality   /   20% edge clearance',19,GREY)
    text(pen, 47,736,'Projected cup rim    /    5 mm radius',20,MINT)
    text(pen, 705,736,'Heuristic scores out of 100    /    Assumed calibration',20,GREY)
    return np.asarray(im)


def mix(a, b, t):
    return a*(1-t) + b*t


class Renderer:
    def __init__(self, caps, picks, slots, size, ros_replay=False):
        self.ros_replay = ros_replay
        self.picks, self.slots, self.size = picks, slots, size
        self.clouds = {k:c['xyz'] for k,c in caps.items()}
        self.colors = {k:c['rgb'] for k,c in caps.items()}
        pts = np.vstack(list(self.clouds.values()))
        self.lo, self.hi = pts.min(axis=0)[:2]-20, pts.max(axis=0)[:2]+20
        self.sky = pts[:,2].max()+85
        self.tool, self.rgb = (a[::7] for a in cup_mesh())
        self.overview = np.array([(self.lo[0]+slots[0,0]+size/2)/2, slots[:,1].mean(), 72.])
        self.wide = min(1.85, 1190/(slots[0,0]+size/2-self.lo[0]), 580/(size*len(slots)*.7+165))
        self.all_rgb = np.vstack([*self.colors.values(), self.rgb])
        self.base = np.full((H,W,3),[14,26,37], dtype=np.uint8)

    def framing(self, i, stage, t, pose):
        p = self.picks[i]
        contact = np.asarray(p.grasp['p'])
        focus = contact + np.asarray(p.grasp['n'])*29
        dock = p.destination[:3,3] + [0,0,47]
        carry = pose[:3,3].copy()
        carry[2] = self.sky-50
        # Keep the tool in view through changes of scale.
        if stage in ('Return','Overview'):
            prev = self.picks[i-1].destination[:3,3] + [0,0,75]
            return mix(prev, self.overview, t), mix(3.65,self.wide,t)
        if stage == 'Align':
            return mix(self.overview, focus, t), mix(self.wide,5.0,t)
        if stage in ('Approach','Attach','Lift'):
            return focus, 5.0
        if stage == 'Raise':
            return mix(focus, carry,t), mix(5.0,3.1,t)
        if stage == 'Transfer':
            return carry, 3.1-1.0*np.sin(np.pi*t)
        if stage == 'Lower':
            return mix(carry,dock,t),mix(3.1,4.25,t)
        if stage == 'Release':
            return dock,4.25
        if stage == 'Retract':
            return mix(dock,p.destination[:3,3]+[0,0,75],t),mix(4.25,3.65,t)
        return self.overview,self.wide

    def draw(self, i, stage, t, pose, scene):
        pick = self.picks[i]
        centre, scale = self.framing(i,stage,t,pose)
        offset = np.array([W/2,H/2-10,0]) - centre @ BASIS * scale
        def project(q):
            return np.rint((np.asarray(q) @ BASIS * scale + offset)[..., :2]).astype(np.int32)
        image = self.base.copy()
        def plate(lo,hi,z,color,edge):
            a,b = lo
            c,d = hi
            pts = project([[a,b,z],[c,b,z],[c,d,z],[a,d,z]])
            cv2.fillConvexPoly(image,pts,color,cv2.LINE_AA)
            cv2.polylines(image,[pts],True,edge,2,cv2.LINE_AA)
        plate(self.lo,self.hi,0,(21,38,50),(56,82,94))
        for axis in range(2):
            for v in np.arange(self.lo[axis]+25,self.hi[axis],25):
                ab = np.array([[*self.lo,0],[*self.hi,0]])
                ab[:,axis] = v
                cv2.line(image,*project(ab),(31,51,62),1,cv2.LINE_AA)
        deposited = i + int(stage in ('Release','Retract','Overview','Complete'))
        for j,slot in enumerate(self.slots):
            rad = self.size/2-1
            plate(slot[:2]-rad,slot[:2]+rad,slot[2]-6,(30,51,66),(60,92,108))
            plate(slot[:2]-rad,slot[:2]+rad,slot[2],(41,67,79),
                  (73,206,165) if j<deposited else (107,144,160))
            plate(slot[:2]-rad+5,slot[:2]+rad-5,slot[2],(23,44,54),(65,94,110))
        # Soft projected shadows anchor the partial, single-view surfaces.
        for key,xyz in scene.items():
            x,y,z = xyz.mean(axis=0)
            deck = 28 if x>self.hi[0]+8 else 0
            axes = np.maximum(2, np.ptp(xyz[:,:2],axis=0)*[.43,.28]*scale).astype(int)
            cv2.ellipse(image,project([x,y,deck]),axes,0,0,360,(12,26,34),-1,cv2.LINE_AA)
        xyz = np.vstack([*scene.values(), transform_points(pose,self.tool)])
        xyz = xyz @ BASIS * scale + offset
        x,y = np.rint(xyz[:,:2]).astype(np.int32).T
        ids = np.flatnonzero((x>=0)&(x<W)&(y>=0)&(y<H))
        # The closest sample has the largest depth rank. Dilate ranks to fill pixel gaps.
        order = ids[np.argsort(xyz[ids,2])]
        ranks = np.zeros((H,W),np.float32)
        ranks[y[order],x[order]] = np.arange(1,len(order)+1)
        kernel = 5 if scale>3.7 else 3
        ranks = cv2.dilate(ranks,np.ones((kernel,kernel),np.uint8))
        mask = ranks>0
        image[mask] = self.all_rgb[order[ranks[mask].astype(int)-1]]
        im = Image.fromarray(image)
        pen = ImageDraw.Draw(im)
        title = 'ROS 2 replay    /    C++ planner    /    Kinematic simulation' if self.ros_replay else 'Kinematic simulation'
        header(pen,title,f'{deposited} / {len(self.picks)}    DEPOSITED')
        if stage in ('Plan','Align'):
            x0,y0 = project(pick.grasp['p'])
            pen.ellipse((x0-14,y0-14,x0+14,y0+14),outline=GOLD,width=3)
            text(pen,x0+20,y0-15,pick.name,22,GOLD,True)
        if stage=='Complete':
            text(pen,40,121,'Run complete',34,MINT,True)
        pen.rectangle((0,H-91,W,H),fill=BG)
        labels = [('PHASE',stage), ('TARGET','Cap '+pick.name), ('SCORE',f'{pick.score:.1f} / 100'),
                  ('TILT',f"{pick.grasp['tilt_deg']:.1f}°"),('PLANE ERROR',f"{pick.grasp['rms_mm']:.3f} mm")]
        if stage=='Complete':
            labels = [('SIMULATED PICKS',deposited), ('CAPS LEFT',len(scene)-deposited),
                      ('INITIAL OPTIONS',self.picks[0].eligible)]
        for x0,(name,val) in zip((40,260,470,675,840),labels):
            text(pen,x0,H-64,name,15,GREY,True)
            text(pen,x0,H-32,val,25,MINT if x0==40 else WHITE,True)
        text(pen,W-40,H-56,'Illustrative calibration',18,GREY,False,'rm')
        text(pen,W-40,H-30,'Rigid attachment',18,GREY,False,'rm')
        return np.asarray(im)


def render(caps, candidates, picks, slots, size, image, out, *, ros_replay=False):
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise SystemExit('FFmpeg required to encode MP4')
    renderer = Renderer(caps,picks,slots,size,ros_replay)
    cmd = [ffmpeg,'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
           '-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-preset','fast',
           '-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(out)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        def emit(frame,n=1):
            for _ in range(n):
                proc.stdin.write(frame.tobytes())
        if image:
            raw, masks = [intro(caps,candidates,image,flag) for flag in (False,True)]
            emit(raw,2*FPS)
            for t in np.linspace(0,1,12):
                emit(cv2.addWeighted(raw,1-t,masks,t,0))
            emit(masks,2*FPS)
        emit(choice(caps,candidates,picks[0],ros_replay),4*FPS)
        last_pick = None
        for i,phase,t,pose,scene in simulate(renderer.clouds,picks,FPS):
            if phase=='Align' and i != last_pick:
                last_pick = i
                print('Rendering',picks[i].name,flush=True)
                emit(renderer.draw(i,'Plan',0,pose,scene),FPS)
            emit(renderer.draw(i,phase,t,pose,scene))
        for t in np.linspace(0,1,FPS):
            emit(renderer.draw(i,'Overview',ease(t),pose,scene))
        emit(renderer.draw(i,'Complete',1,pose,scene),FPS*2)
        proc.stdin.close()
        if proc.wait():
            raise SystemExit("FFmpeg failed")
