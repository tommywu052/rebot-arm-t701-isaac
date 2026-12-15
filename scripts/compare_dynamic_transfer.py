"""Synchronize two recorded right-arm transfers. Freeze only after the failed clip ends."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont


class RecordedTransfer:
    def __init__(self,folder,name):
        self.folder=folder
        trial=json.loads((folder/'sorting_report.json').read_text())
        self.event=next(e for e in trial['executed_segments'] if e['object']==name and e['phase']=='sort_transfer')
        rows=[json.loads(s) for s in (folder/'video_frames.jsonl').read_text().splitlines()]
        self.origin=min(rows,key=lambda el:abs(el['time_s']-self.event['start_s']))['frame']
        self.stop=rows[-1]['frame']
        self.source=folder/'t701_multi_object_sorting.mp4'
        self.capture=cv2.VideoCapture(str(self.source))
        if self.stop+1!=int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT)):
            raise ValueError('Video clock mismatch')
        self.previous=-1
        self.image=None

    def frame(self,offset):
        number=min(self.stop,self.origin+offset)
        if self.previous==number:
            return self.image
        if number!=self.previous+1:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES,number)
        ok,frame=self.capture.read()
        if not ok:raise RuntimeError('Missing recorded frame')
        self.previous=number
        self.image=frame
        return frame

    def provenance(self):
        return dict(trial=self.folder.name,sha256=hashlib.sha256(self.source.read_bytes()).hexdigest(),
                    transfer=self.event,frame_zero=self.origin,last_recorded_frame=self.stop)


def compare(before,after,out):
    analysis=json.loads((out/'validation.json').read_text())
    failed=json.loads((before/'missed_post.json').read_text())
    event=next(x for x in analysis['recovery'] if x['decision']=='path_blocked')
    if not analysis['summary']['validated'] or failed['status']!='failed' or not failed['sampled_overlaps']:
        raise ValueError('Require verified failure and recovery')
    pair=[RecordedTransfer(f,event['object']) for f in (before,after)]
    name='T701_obstacle_comparison.mp4'
    font_path='C:/Windows/Fonts/msjh.ttc'
    heading=ImageFont.truetype(font_path,32)
    detail=ImageFont.truetype(font_path,24)
    offsets=range(-60,150)
    # Reuse each frame once for 0.5x playback in the critical transfer window.
    schedule=[i for i in offsets for _ in range(2 if -5<=i<49 else 1)]
    def strip(stopped):
        bg=Image.new('RGB',(1920,1080),(17,23,29))
        d=ImageDraw.Draw(bg)
        for k,(tag,title,subtitle,info,extra) in enumerate([
            (before.name,'漏檢後停止','ESDF 已更新，原外框篩選漏掉細柱',
             f"僅保留 {failed['admitted_obstacles']} 個障礙外框",f"負載與新柱重疊 {failed['sampled_overlaps']} 筆"),
            (after.name,'攔下舊路徑並重新規劃','以深度像素補足柱身，再交給 cuMotion',
             f"辨識 {analysis['obstacle']['new_count']} 根柱子",f"新路徑通過 {event['new_checked_states']} 個狀態檢查")]):
            x=26+k*960
            color=(255,144,112) if not k else (154,224,62)
            d.text((x,12),f'{tag.upper()}   /   {title}',font=heading,fill=color)
            d.text((x,60),subtitle,font=detail,fill='white')
            d.text((x+462,685),'右腕 D405　←',font=detail,fill='#9daebe')
            d.text((x+462,750),info,font=heading,fill=color)
            d.text((x+462,819),extra,font=detail,fill='white')
            if not k and stopped:
                d.text((x+462,903),'已停止　｜　末幀定格',font=detail,fill='#ffbc77')
        d.line((960,18,960,989),fill='#425563',width=1)
        d.text((26,1020),'綠色方塊 01　｜　兩輪以搬運開始時間對齊　｜　上方為 Overview 局部放大',font=detail,fill='#d2dce5')
        return np.ascontiguousarray(np.asarray(bg)[:,:,::-1])
    backgrounds=[strip(False),strip(True)]
    encoder=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-r','15','-i','pipe:0',
        '-an','-c:v','libx264','-crf','17','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(out/name)],stdin=subprocess.PIPE)
    try:
        for i in schedule:
            bg=backgrounds[int(i+pair[0].origin>pair[0].stop)].copy()
            for k,recording in enumerate(pair):
                src=recording.frame(i)
                x=26+k*960
                bg[112:646,x:x+908]=cv2.resize(src[420:814,260:930],(908,534),interpolation=cv2.INTER_CUBIC)
                bg[666:982,x:x+421]=src[750:1066,1310:1731]
            speed='0.5x' if -5<=i<49 else '1.0x'
            cv2.putText(bg,f'{i/15:+.2f} s    {speed}',(1480,1048),cv2.FONT_HERSHEY_SIMPLEX,.89,(220,230,232),2,cv2.LINE_AA)
            encoder.stdin.write(bg.tobytes())
    finally:
        encoder.stdin.close()
        if encoder.wait():raise RuntimeError('Encoding failed')
        for video in pair:video.capture.release()
    result=dict(file=name,sources=[item.provenance() for item in pair],frames=len(schedule),
                offset_frames=schedule,rate=15,overview_crop=[260,420,670,394],wrist_crop=[1310,750,421,316],
                freeze='Repeat last frame when source ends. No extrapolation or simulated replacement frames.')
    (out/'comparison.json').write_text(json.dumps(result,indent=2))
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(out/name),'-f','null','-'],check=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for argument in ('before','after','output'):
        parser.add_argument(argument,type=Path)
    args=parser.parse_args()
    compare(args.before,args.after,args.output)
