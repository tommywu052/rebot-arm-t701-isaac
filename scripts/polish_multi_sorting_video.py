"""Crop only the overview pane; preserve every recorded frame and all insets."""
from pathlib import Path
import argparse,hashlib,json,math,subprocess
import cv2
import numpy as np
p=argparse.ArgumentParser();p.add_argument('folder',type=Path);a=p.parse_args()
source=a.folder/'t701_multi_object_sorting.mp4';output=a.folder/'t701_multi_object_sorting_overview.mp4'
if output.exists():raise FileExistsError(output)
cap=cv2.VideoCapture(str(source));fps=cap.get(cv2.CAP_PROP_FPS)
width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
if (width,height)!=(1920,1080):raise ValueError('Unexpected recorded layout')
def overview(frame):
    # OVERVIEW extends into this title-bar region; HEAD does not.
    return np.count_nonzero(np.min(frame[103:130,100:145],axis=-1)>150)>30
low=np.array([800,600]);high=np.zeros(2,dtype=int);frames=sampled=0
while True:
    ok,frame=cap.read()
    if not ok:break
    if frames%5==0 and overview(frame):
        pane=cv2.resize(frame[100:1048,24:1288],(800,600))
        maximum=pane.max(axis=-1);minimum=pane.min(axis=-1)
        mask=((maximum.astype(int)-minimum)>35)&(maximum>80)
        yy,xx=np.where(mask)
        if len(xx):
            low=np.minimum(low,[xx.min(),yy.min()]);high=np.maximum(high,[xx.max(),yy.max()]);sampled+=1
    frames+=1
cap.release()
if not sampled:raise RuntimeError('No overview content detected')
padding=60;span=high-low+2*padding
crop_width=min(800,int(math.ceil(max(600,float(span[0]),float(span[1])*4/3)/4))*4)
crop_height=crop_width*3//4;center=(low+high)/2
x=int(np.clip(round(center[0]-crop_width/2),0,800-crop_width))
y=int(np.clip(round(center[1]-crop_height/2),0,600-crop_height))
sx,sy,sw,sh=[round(v*1.58) for v in (x,y,crop_width,crop_height)]
cap=cv2.VideoCapture(str(source))
encoder=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080',
    '-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p',
    '-movflags','+faststart',str(output)],stdin=subprocess.PIPE)
written=cropped=0
try:
    while True:
        ok,frame=cap.read()
        if not ok:break
        if overview(frame):
            title=frame[100:132,24:1288].copy()
            roi=frame[100+sy:100+sy+sh,24+sx:24+sx+sw]
            frame[100:1048,24:1288]=cv2.resize(roi,(1264,948),interpolation=cv2.INTER_CUBIC)
            frame[100:132,24:1288]=title;cropped+=1
        encoder.stdin.write(np.ascontiguousarray(frame).tobytes());written+=1
finally:
    cap.release();encoder.stdin.close()
    if encoder.wait()!=0:raise RuntimeError('Overview review encoding failed')
if written!=frames:raise RuntimeError('Frame count changed')
result={'source':source.name,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'output':output.name,'output_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),
        'source_frames':frames,'output_frames':written,'fps':fps,'overview_frames_cropped':cropped,
        'overview_raw_pixel_crop_xywh':[x,y,crop_width,crop_height],
        'sampled_colored_content_bounds_xyxy':[*low.tolist(),*high.tolist()],
        'padding_pixels':padding,'sampled_overview_frames':sampled,
        'operation':'Spatial crop and uniform resize of overview pane only. Head emphasis, three insets, time labels and frame order retained. No synthesized frames.'}
(a.folder/'overview_review_transform.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
