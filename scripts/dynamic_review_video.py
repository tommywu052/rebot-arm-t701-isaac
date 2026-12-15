"""Cut time-indexed event excerpts from the actual 15 fps Isaac Sim recording."""
from pathlib import Path
import hashlib
import json
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from t701_pick.geometry import optical_pose


def stamp(t):
    seconds=int(t)
    return f'{seconds//60:02}:{seconds%60:02}'


def project(world,transform):
    # Match the measured overview camera and its archived spatial crop.
    m=optical_pose([1.25,-.85,1.05],[.18,0,.30])
    x,y,z=(np.linalg.inv(m)@np.r_[world,1])[:3]
    u,v,w,h=transform['overview_raw_pixel_crop_xywh']
    return (int(24+1264*((400+600*x/z)-u)/w),int(100+948*((300+600*y/z)-v)/h))


def chapters(result):
    added=result['obstacle']
    moved=result['shift']
    affected=next(x for x in result['items'] if x['decision']=='path_blocked')
    shifted=next(x for x in result['items'] if x['object']==moved['object'])
    end=result['summary']['video_s']
    # Retain real speed and source frame IDs. Time jumps are chapter cuts.
    return [
        (0,8,'開場建圖','頭部雙目估深、FoundationPose 定位與 nvblox 障礙物地圖'),
        (added['insert_video_s']-2.,min(added['insert_video_s']+9.,affected['decision_video_s']-1.),
         '新增障礙柱','另一側手臂作業中，頭部深度持續更新障礙物地圖'),
        (affected['decision_video_s']-1.,affected['transfer_video_s']+9.,
         '避障後繼續分類','紅色虛線為已攔下的舊路徑，青色為重新規劃的搬運路徑'),
        (moved['event_video_s']-2.,moved['event_video_s']+6.,
         '移動待取的 Oreo','外部測試干擾移動未夾取的餅乾盒，原綠框保留上一次觀測位置'),
        (shifted['decision_video_s']-1.5,shifted['transfer_video_s']+9.,
         '重新定位與抓取',f"FoundationPose 量到位移 {moved['measured_xy_shift_mm']:.1f} mm，重新產生 {moved['candidates']} 組抓姿"),
        (end-5.,end,'最終驗證',f"物理取放 {result['summary']['physical_placements']}/10 件　｜　平均落盤 XY 誤差 {result['summary']['xy_mean_mm']:.2f} mm")]


def make_highlight(folder,out,result,report):
    meta=json.loads((folder/'overview_review_transform.json').read_text())
    full=folder/meta['output']
    fps=meta['fps']
    if fps!=15 or meta['output_frames']!=result['summary']['frames']:
        raise ValueError('Frame clock mismatch')
    if hashlib.sha256(full.read_bytes()).hexdigest()!=meta['output_sha256']:
        raise ValueError('Source video changed')
    capture=cv2.VideoCapture(str(full))
    out_path=out/'T701_dynamic_highlights.mp4'
    encoder=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080',
            '-r','15','-i','pipe:0','-an','-c:v','libx264','-preset','fast','-crf','17','-pix_fmt','yuv420p',
            '-movflags','+faststart',str(out_path)],stdin=subprocess.PIPE)
    font='C:/Windows/Fonts/msjh.ttc'
    title=ImageFont.truetype(font,34)
    subtitle=ImageFont.truetype(font,24)
    small=ImageFont.truetype(font,21)
    tab=chapters(result)
    if 'perception' in report:
        tab[0]=(0,10.5,'從影像找到物件','FoundationStereo 深度　｜　Grounding DINO 偵測框　｜　SAM 2.1 遮罩　｜　FoundationPose 6DoF')
    scan=next(x for x in report['dynamic']['scans'] if x['added'])
    marker=project(scan['added'][0]['position'],meta)
    delta=report['dynamic']['moved'][result['shift']['object']]
    old=project(np.asarray(delta['before'])[:3,3],meta)
    new=project(np.asarray(delta['after'])[:3,3],meta)
    n=0
    summary=[]
    try:
        for i,(start,stop,headline,caption) in enumerate(tab):
            first=max(0,round(start*fps))
            last=min(meta['output_frames'],round(stop*fps))
            if last<=first:raise ValueError('No frames in selected event')
            capture.set(cv2.CAP_PROP_POS_FRAMES,first)
            summary.append(dict(chapter=i+1,title=headline,first_source_frame=first,
                             source_stop_exclusive=last,first_highlight_frame=n,highlight_s=n/fps))
            header=Image.new('RGB',(1920,96),(15,20,24))
            d=ImageDraw.Draw(header)
            d.rectangle((20,9,26,87),fill=(118,185,0))
            d.text((48,3),f'{i+1:02d}   {headline}',fill='white',font=title)
            d.text((49,52),caption,fill=(205,220,229),font=subtitle)
            d.text((1660,8),'T701    /    ISAAC SIM',fill=(143,215,42),font=small)
            for j in range(first,last):
                ok,frame=capture.read()
                if not ok:raise RuntimeError('Failed to decode source frame '+str(j))
                top=header.copy()
                d=ImageDraw.Draw(top)
                d.text((1658,48),'原片  '+stamp(j/fps),font=subtitle,fill='white')
                frame[:96]=np.asarray(top)[:,:,::-1]
                if i==1 and j/fps>=result['obstacle']['insert_video_s']+.15:
                    cv2.circle(frame,marker,39,(0,190,255),3,cv2.LINE_AA)
                    cv2.line(frame,(marker[0]+27,marker[1]-28),(marker[0]+69,marker[1]-70),(0,190,255),2,cv2.LINE_AA)
                if i==3:
                    # Ring covers the region between the two measured poses.
                    mid=tuple((np.add(old,new)//2).astype(int))
                    cv2.circle(frame,mid,65,(0,190,255),3,cv2.LINE_AA)
                encoder.stdin.write(frame.tobytes())
                n+=1
    finally:
        capture.release()
        encoder.stdin.close()
        if encoder.wait()!=0:raise RuntimeError('Highlight encoding failed')
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(out_path),'-f','null','-'],check=True)
    count=int(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
          '-show_entries','stream=nb_frames','-of','csv=p=0',str(out_path)],text=True).strip())
    if count!=n:raise RuntimeError('Highlight length mismatch')
    manifest=dict(video=out_path.name,frames=n,seconds=n/fps,source=full.name,source_sha256=meta['output_sha256'],
                  highlight_sha256=hashlib.sha256(out_path.read_bytes()).hexdigest(),fps=fps,chapters=summary,
                  edits='Chronological source frames at native speed, chapter cuts, title bands and retrospective visual emphasis.')
    (out/'highlight.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    return manifest
