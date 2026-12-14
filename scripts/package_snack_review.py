"""Join declared case videos, preserving all cases and adding seek chapters."""
from pathlib import Path
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]/'outputs/snack-sorting'
cases = json.loads((ROOT/'validation_protocol.json').read_text())['cases']
chapters = []
offset = 0.
concat = []
metadata = [';FFMETADATA1']
for case in cases:
    folder = ROOT/case['trial']
    report = json.loads((folder/'sorting_report.json').read_text())
    if report['status'] == 'running':
        raise RuntimeError('A case is still running: '+case['trial'])
    video = folder/'t701_snack_sorting.mp4'
    if not video.exists():
        raise FileNotFoundError('Missing declared case video: '+str(video))
    probe = subprocess.run(['ffprobe','-v','error','-show_entries','format=duration','-of','json',str(video)], capture_output=True,text=True,check=True)
    duration = float(json.loads(probe.stdout)['format']['duration'])
    title = case['trial']+' '+report['status']+' | yaw '+','.join(map(str,case['yaw_degrees']))
    metadata += ['[CHAPTER]','TIMEBASE=1/1000',f'START={round(offset*1000)}',f'END={round((offset+duration)*1000)}','title='+title]
    chapters.append({**case,'status':report['status'],'start_s':offset,'duration_s':duration})
    offset += duration
    concat.append("file '"+case['trial']+"/t701_snack_sorting.mp4'")
    subprocess.run(['ffmpeg','-y','-hide_banner','-loglevel','error','-sseof','-0.2','-i',str(video),
                    '-frames:v','1',str(folder/'review_final.png')], check=True)
(ROOT/'review_concat.txt').write_text('\n'.join(concat)+'\n')
(ROOT/'review_chapters.ffmetadata').write_text('\n'.join(metadata)+'\n')
(ROOT/'review_chapters.json').write_text(json.dumps(chapters,indent=2))
destination = ROOT/'t701_snack_sorting_validation.mp4'
subprocess.run(['ffmpeg','-y','-hide_banner','-loglevel','error','-f','concat','-safe','0','-i',str(ROOT/'review_concat.txt'),
                '-i',str(ROOT/'review_chapters.ffmetadata'),'-map_metadata','1','-map_chapters','1',
                '-c','copy','-movflags','+faststart',str(destination)], check=True)
subprocess.run(['ffmpeg','-hide_banner','-v','error','-i',str(destination),'-f','null','-'],check=True)
print(destination)
