"""Compose the synchronized Isaac camera frames and quantitative overlays."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
from functools import lru_cache
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from t701_pick.sdk_client import SDKArmClient

GREEN = '#a6e436'
WHITE = '#f4f7f8'
FAINT = '#afbac2'
CYAN = '#52e0f0'
BLACK = '#11161a'
FONT = 'C:/Windows/Fonts/'
STEPS = [('start','初始場景'),('mask','辨識水瓶'),('points','重建點雲'),('grasp','選擇抓姿'),
         ('pick_approach','接近水瓶'),('pick_descend','對準瓶身'),('pick_close','閉合夾爪'),
         ('pick_lift','提起水瓶'),('sort_transfer','移至籃口'),('sort_lower','放入籃內'),
         ('sort_release','鬆開夾爪'),('sort_retreat','退出收納籃'),('park','手臂歸位'),('settle','檢查放置結果')]
NAMES = dict(STEPS)


@lru_cache(None)
def font(size,bold):
    return ImageFont.truetype(FONT+('msjhbd.ttc' if bold else 'msjh.ttc'),size)


def label(d,x,y,txt,size=24,color=WHITE,bold=True,anchor='lt'):
    d.text((x,y),txt,font=font(size,bold),fill=color,anchor=anchor)


def project(pts,k,tf):
    local = (np.asarray(pts)-tf[:3,3])@tf[:3,:3]
    px = local@k.T
    return px[...,:2]/px[...,2:]


def pose_lines(draw,tcp,uv,color,w):
    # Physical parallel-jaw centre lines in the measured T701 TCP frame.
    pts = np.array([[.016,-.0375,0],[-.048,-.0375,0],[-.048,.0375,0],[.016,.0375,0],
                    [-.048,0,0],[-.080,0,0],[0,0,0]])
    xy = [tuple(p) for p in uv(pts@tcp[:3,:3].T+tcp[:3,3])]
    draw.line(xy[:4],fill=color,width=w,joint='curve')
    draw.line(xy[4:6],fill=color,width=w)
    if w>=5:
        x,y=xy[-1]
        draw.ellipse((x-9,y-9,x+9,y+9),fill=color,outline='#102316',width=3)


def render(out,port):
    report = json.loads((out/'report.json').read_text())
    cap = out/'capture'
    trace = json.loads((out/'trace.json').read_text()) if (out/'trace.json').exists() else []
    data = np.load(cap/'observation.npz')
    k,tf = data['K'],data['world_from_optical']
    ko,otf = data['overview_K'],data['overview_pose']
    first = {s:Image.open(cap/(s+'.png')).convert('RGB') for s in ['overview','head','right','left']}
    m = report.get('measured')
    g = report.get('graspgenx')
    chosen = report.get('selected')
    fixture = report['fixture_for_evaluation']
    initial_yaw = fixture['yaw_deg']
    mixed=report.get('mixed',False)
    oreo=report.get('oreo',{})
    oreo_choice=oreo.get('selected')
    if oreo_choice:
        carton=np.asarray(oreo['pose'])
        oreo_tcp=np.asarray(oreo_choice['tcp'])
        raw_box=json.loads((out/'oreo/grasps.json').read_text())['objects']['oreo']
        def box_projection(img,projector):
            from itertools import product,combinations
            corners=np.array(list(product([-1,1],repeat=3)))
            xyz=(corners*np.array(oreo['size_m'])/2)@carton[:3,:3].T+carton[:3,3]
            pts=[tuple(p) for p in projector(xyz)]
            d=ImageDraw.Draw(img)
            for u,v in combinations(range(8),2):
                if (corners[u]!=corners[v]).sum()==1:
                    d.line([pts[u],pts[v]],fill=CYAN,width=3)
            triad=[tuple(p) for p in projector(np.vstack([np.zeros(3),carton[:3,:3].T*.047])+carton[:3,3])]
            for i,col in enumerate(['#ff5243','#97df36','#3656ff']):
                d.line([triad[0],triad[i+1]],fill=col,width=6)
                label(d,*triad[i+1],'XYZ'[i],24,col)
        u0,v0,u1,v1=oreo['detection']['box']
        rect=np.array([(u0+u1)/2-128,(v0+v1)/2-96],dtype=int)
        fp_img=first['head'].crop((*rect,*(rect+[256,192]))).resize((1280,960),Image.Resampling.LANCZOS)
        def box_uv(points):
            return (project(points,k,tf)-rect)*5
        box_projection(fp_img,box_uv)
        box_selected=fp_img.copy()
        d=ImageDraw.Draw(box_selected,'RGBA')
        for j in np.argsort(raw_box['scores'])[::-1][:6]:
            pose_lines(d,np.asarray(raw_box['world_from_tcp'][j]),box_uv,(0,70,100,140),4)
        pose_lines(d,oreo_tcp,box_uv,BLACK,14)
        pose_lines(d,oreo_tcp,box_uv,GREEN,7)
    ev = report.get('evaluation')
    if m:
        cloud = np.load(cap/'cloud.npy')
        detection = report['vision']['detection']
        mask = np.array(Image.open(cap/'grounded'/detection['mask']))>0
        u0,v0,u1,v1 = detection['box']
        u,v = (u0+u1)/2,(v0+v1)/2
        crop = np.round([u-174,v-130.5,u+174,v+130.5]).astype(int)
        crop[2:] = crop[:2]+[348,261]
        rgb = np.array(first['head'])
        rgb[mask] = np.clip(.56*rgb[mask]+.44*np.array([156,239,39]),0,255)
        masked = Image.fromarray(rgb).crop(crop).resize((1280,960),Image.Resampling.LANCZOS)
        scale = 1280/348
        d = ImageDraw.Draw(masked)
        d.rectangle(tuple((np.array(detection['box'])-np.tile(crop[:2],2))*scale),outline=GREEN,width=4)
        d.rectangle((18,752,534,863),fill=BLACK)
        label(d,40,764,'Grounding DINO   +   SAM 2.1',29,WHITE)
        label(d,40,815,'water bottle with a handle',24,GREEN)
        # Oblique view of the measured surface only. No synthetic backside.
        dots = np.array(cloud)
        dots -= dots.mean(0)
        x = np.array(m['world_from_extent'])[:3,0]
        y = np.cross([0,0,1],x)
        local = dots@np.stack([x,y,[0,0,1]],axis=1)
        t = np.clip((cloud[:,2]-.10)/.065,0,1)
        colors = cv2.applyColorMap((t*255).astype('uint8'),cv2.COLORMAP_TURBO)[:,0,::-1]
    if chosen:
        raw = json.loads((out/'grasps.json').read_text())
        candidates = np.asarray(raw['world_from_tcp'])
        tcp = np.asarray(chosen['tcp'])
        ranked = np.argsort(raw['scores'])[::-1]
        visible = []
        for i in ranked:
            if candidates[i,2,0]>-.72:
                continue
            if all(np.linalg.norm(candidates[i,:3,3]-candidates[j,:3,3])>.020 or
                   abs(candidates[i,:3,1]@candidates[j,:3,1])<.95 for j in visible):
                visible.append(i)
            if len(visible)==9:
                break
        grasp_img = first['head'].crop(crop).resize((1280,960),Image.Resampling.LANCZOS)
        def uv(points):
            return (project(points,k,tf)-crop[:2])*scale
        d = ImageDraw.Draw(grasp_img,'RGBA')
        for i in visible:
            pose_lines(d,candidates[i],uv,(0,78,106,165),4)
        chosen_img = grasp_img.copy()
        d = ImageDraw.Draw(chosen_img)
        pose_lines(d,tcp,uv,BLACK,15)
        pose_lines(d,tcp,uv,GREEN,8)
        label(d,50,825,'GraspGen-X    /    selected TCP',30,BLACK)
    if trace:
        arm = SDKArmClient(port=port)
        try:
            assert not arm.metadata['hardware_initialized']
            path = np.stack([arm.fk(r['q'])[:3,3] for r in trace])
        finally:
            arm.close()
        path_px = project(path,ko,otf)
        np.save(out/'measured_tcp.npy',path)
    def points_image(alpha):
        angle = .38+.59*alpha
        angle2 = -.29+.60*alpha
        horizontal = local[:,0]*np.cos(angle2)-local[:,1]*np.sin(angle2)
        depth = local[:,1]*np.cos(angle2)+local[:,0]*np.sin(angle2)
        vertical = -depth*np.sin(angle)-local[:,2]*np.cos(angle)
        img = np.full((960,1280,3),[22,32,39],np.uint8)
        for i in range(9):
            cv2.line(img,(70,250+i*60),(1210,250+i*60),(34,47,54),1)
        centers = np.round(np.column_stack((horizontal,vertical))*4950+[555,495]).astype(int)
        for idx in np.argsort(-depth):
            cv2.circle(img,tuple(centers[idx]),3,colors[idx].tolist(),-1)
        img = Image.fromarray(img)
        d = ImageDraw.Draw(img)
        label(d,55,790,'單視角深度反投影',30)
        label(d,55,846,'離桌高度     0 mm',24,FAINT)
        for j in range(260):
            c = cv2.applyColorMap(np.uint8([[j*255/260]]),cv2.COLORMAP_TURBO)[0,0,::-1]
            d.line((296+j,850,296+j,866),fill=tuple(map(int,c)),width=1)
        label(d,570,846,'65 mm',24,FAINT)
        return img

    def composite(phase,views,rec=None,alpha=0.):
        cookie=phase.startswith('oreo_')
        phase=phase.removeprefix('oreo_')
        main = views['overview'].copy()
        side = views['head']
        stats = []
        heading = 'D435i  /  RGB-D'
        if phase=='pose':
            main,side=(fp_img if alpha<.5 else box_selected),first['overview']
            heading='Oreo   /   FoundationPose'
            det=oreo['detection']
            stats=[('DINO 偵測分數',f"{det['score']:.3f}"),('SAM 預測 IoU',f"{det['sam_iou']:.3f}"),
                   ('GraspGen-X 候選',str(oreo['count'])),('選中分支與分數',f"{oreo_choice['source'].upper()}   {oreo_choice['score']:.3f}")]
        elif phase=='mask':
            main,side = masked,first['overview']
            stats = [('文字提示','water bottle'),('偵測分數',f"{detection['score']:.3f}"),
                     ('SAM 預測 IoU',f"{detection['sam_iou']:.3f}"),('遮罩像素',f"{detection['pixels']:,}")]
        elif phase=='points':
            main,side = points_image(alpha),first['overview']
            heading = 'RGB-D  /  Point cloud'
            stats = [('有效點數',f"{len(cloud):,}"),('估計瓶徑',f"{m['diameter_m']*1000:.1f} mm"),
                     ('估計長度',f"{m['length_m']*1000:.1f} mm"),('水平軸角度',f"{m['axis_deg']:+.1f}°")]
        elif phase=='grasp':
            main,side = (grasp_img if alpha<.42 else chosen_img),first['overview']
            heading = 'GraspGen-X  /  T701'
            stats = [('候選數 / 通過篩選',f"{g['count']}  /  {g['accepted']}"),
                     ('選中分支與分數',f"{chosen['source'].upper()}   {chosen['score']:.3f}"),
                     ('手肘姿勢',dict(upper='高肘',lower='低肘').get(chosen.get('elbow'),'SDK')),
                     ('升降關節最小餘量',f"{chosen['min_joint_margin_rad']:.3f} rad" if 'min_joint_margin_rad' in chosen else '—')]
        elif rec:
            i = rec['frame']
            heading = 'cuMotion  /  T701'
            if phase in ('pick_approach','pick_descend'):
                d = ImageDraw.Draw(main)
                active_tcp=oreo_tcp if cookie else tcp
                if cookie:
                    box_projection(main,lambda p:project(p,ko,otf))
                pose_lines(d,active_tcp,lambda p:project(p,ko,otf),BLACK,8)
                pose_lines(d,active_tcp,lambda p:project(p,ko,otf),GREEN,5)
            if phase in ('pick_lift','sort_transfer','sort_lower'):
                d = ImageDraw.Draw(main)
                pts = [tuple(p) for p,r in zip(path_px[:i+1],trace) if r['phase'].startswith('oreo_')==cookie and
                       r['phase'].removeprefix('oreo_') in ('pick_lift','sort_transfer','sort_lower')]
                if len(pts)>1:
                    d.line(pts,fill='#143c41',width=7)
                    d.line(pts,fill=CYAN,width=3)
            stats = [('模擬時間',f"{rec['t_s']:.2f} s"),('夾爪開口',f"{rec['gap_m']*1000:.1f} mm"),
                     ('TCP 高度',f"{path[i,2]*1000:.1f} mm"),
                     ('瓶身抬升量',f"{(rec['p'][2]-trace[0]['p'][2])*1000:.1f} mm")]
            if cookie:
                stats[-1]=('Oreo 抬升量',f"{(rec['oreo']['p'][2]-trace[0]['oreo']['p'][2])*1000:.1f} mm")
            if phase=='settle' and ev and mixed:
                extra=oreo['evaluation']
                heading=('PASS' if report['status']=='passed' else 'FAIL')+'   /   同盤驗證'
                stats=[('水瓶抬升',f"{ev['lift_mm']:.1f} mm"),('Oreo 抬升',f"{extra['lift_mm']:.1f} mm"),
                       ('水瓶距盤緣',f"{ev['min_wall_clearance_mm']:.1f} mm"),('Oreo 距盤緣',f"{extra['min_wall_clearance_mm']:.1f} mm")]
            elif phase=='settle' and ev:
                heading = 'PASS   /   放置驗證' if ev['passed'] else 'FAIL   /   放置驗證'
                stats = [('最大抬升',f"{ev['lift_mm']:.1f} mm"),('距籃中心',f"{ev['center_xy_error_mm']:.1f} mm"),
                         ('最小側隙',f"{ev['min_wall_clearance_mm']:.1f} mm"),
                         ('末秒位移',f"{ev['last_second_motion_mm']:.3f} mm")]
        else:
            stats = [('物件','橫躺式提把水瓶'),('機器人','T701  /  右臂'),
                     ('辨識輸入','RGB + Depth'),('物件 Mesh','未使用')]
            if mixed:
                stats=[('物件','水瓶 + Oreo'),('任務','分兩次放入同一盤'),
                       ('水瓶','Point Cloud'),('Oreo','FoundationPose')]
        page = Image.new('RGB',(1920,1080),BLACK)
        page.paste(main,(20,80))
        page.paste(side.resize((580,435),Image.Resampling.LANCZOS),(1320,80))
        for j,key in enumerate(['left','right']):
            page.paste(views[key].resize((284,213)),(1320+j*296,530))
        d = ImageDraw.Draw(page)
        d.rectangle((20,22,28,57),fill=GREEN)
        label(d,46,20,'T701   /   水瓶與 Oreo 同盤取放' if mixed else 'T701   /   橫躺水瓶抓取與收納',34)
        label(d,640,26,'Point Cloud  +  FoundationPose  +  GraspGen-X  +  cuMotion' if mixed
              else 'POINT CLOUD    +    GraspGen-X    +    cuMotion',22,FAINT)
        label(d,1898,24,f"ISAAC SIM   /   SEED {report['seed']}   /   {initial_yaw:+.1f}°",24,GREEN,anchor='rt')
        def badge(x,y,txt):
            size = font(19,True).getlength(txt)
            d.rectangle((x,y,x+size+28,y+36),fill=BLACK)
            label(d,x+13,y+7,txt,19)
        analysis = phase in ['mask','points','grasp','pose']
        badge(1330,90,'Overview' if analysis else 'D435i    /    Head')
        badge(1330,540,'D405   /   Left')
        badge(1626,540,'D405   /   Right')
        badge(33,93,('開場觀測    /    '+{'mask':'RGB + Mask','points':'3D Point Cloud','grasp':'候選抓姿取樣  /  綠色為選中 TCP','pose':'Oreo   /   6DoF + GraspGen-X'}[phase]) if analysis else 'Overview    /    Isaac Sim')
        d.rectangle((1320,758,1899,1040),fill='#20282e')
        label(d,1346,776,heading,27,GREEN)
        for j,(key,val) in enumerate(stats):
            y0 = 833+j*48
            label(d,1346,y0,key,23,FAINT,False)
            label(d,1872,y0,val,24,WHITE,True,'rt')
        step = list(NAMES).index(phase if phase!='pose' else 'mask')
        if mixed:
            badge(970,93,'02   /   Oreo' if cookie else ('02   /   完成' if phase=='settle' else '01   /   水瓶'))
        d.rectangle((36,957,413,1022),fill=BLACK)
        label(d,55,974,f"{step+1:02d}",29,GREEN)
        title='Oreo 姿態估測' if phase=='pose' else NAMES[phase]
        if mixed:
            title=title.replace('籃','盤')
            if cookie:
                title=title.replace('水瓶','Oreo').replace('瓶身','餅乾盒')
        label(d,127,971,title,32)
        if phase in ('pick_lift','sort_transfer','sort_lower'):
            badge(1018,975,'青色軌跡  /  實測 TCP')
        if phase=='settle' and ev is None:
            badge(1040,975,'流程中止')
        for j in range(len(STEPS)):
            x0=20+int(1880*j/len(STEPS))
            d.rectangle((x0,1058,x0+128,1064),fill=GREEN if j<=step else '#414a51')
        return page

    video = out/'T701-Bottle.mp4'
    ff = subprocess.Popen(['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-y',
            '-f','rawvideo','-pixel_format','rgb24','-video_size','1920x1080','-framerate','15',
            '-i','pipe:0','-an','-c:v','libx264','-threads','8','-preset','fast','-crf','17',
            '-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE)
    def emit(image,n=1):
        pixels = image.tobytes()
        for _ in range(n):
            ff.stdin.write(pixels)
    try:
        emit(composite('start',first),23)
        if m:
            emit(composite('mask',first),32)
            for n in range(43):
                emit(composite('points',first,alpha=n/42))
        if chosen:
            emit(composite('grasp',first,alpha=0),20)
            selected = composite('grasp',first,alpha=1.)
            selected.save(out/'selected.jpg',quality=95)
            emit(selected,31)
        was_oreo=False
        for r in trace:
            if r['phase'].startswith('oreo_') and not was_oreo:
                emit(composite('oreo_pose',first,alpha=0),31)
                fp_page=composite('oreo_pose',first,alpha=1.)
                fp_page.save(out/'foundationpose.jpg',quality=94)
                emit(fp_page,33)
                was_oreo=True
            with Image.open(out/'frames'/('%05d.jpg'%r['frame'])) as img:
                views = {key:img.crop(rect) for key,rect in
                    [('overview',(0,0,1280,960)),('head',(1280,0,2240,720)),
                     ('right',(1280,720,1920,1200)),('left',(1920,720,2240,960))]}
            page = composite(r['phase'],views,r)
            if r['phase']=='pick_lift':
                lifted = page
            index = r['frame']
            repeats = 1 if index+1==len(trace) else round(trace[index+1]['t_s']*15)-round(r['t_s']*15)
            emit(page,max(1,repeats))
        if trace and ev:
            lifted.save(out/'lifted.jpg',quality=94)
            page.save(out/'result.jpg',quality=94)
            emit(page,28)
        elif report['status']=='failed':
            page = composite('start',first)
            d = ImageDraw.Draw(page)
            d.rectangle((80,300,1200,450),fill=BLACK)
            label(d,112,342,'流程中止    /    '+report['stage'],36,'#ffc568')
            emit(page,40)
    finally:
        ff.stdin.close()
        if ff.wait()!=0:
            raise RuntimeError('Video encoder failed')
    print(video)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--sdk-port',type=int,default=18712)
    a = p.parse_args()
    render(a.output,a.sdk_port)
