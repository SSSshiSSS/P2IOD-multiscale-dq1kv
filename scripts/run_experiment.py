"""Portable launcher. --dry-run prints the command without importing the model."""
import argparse, datetime, json, os, shlex, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--method',required=True,choices=['baseline','multiscale_mlp','dq_1kv','multiscale_mlp_dq_1kv'])
p.add_argument('--seed',type=int,default=42)
p.add_argument('--dry-run',action='store_true')
a=p.parse_args()
cfg=json.loads((ROOT/'configs/voc15_5.json').read_text())
required=['TRAIN_IMG_DIR','TEST_IMG_DIR','DETECTOR_DIR']+(['DQ_WEIGHT'] if 'dq_1kv' in a.method else [])
missing=[k for k in required if not os.environ.get(k)]
if missing and not a.dry_run:p.error('Configure configs/paths.local.sh: '+', '.join(missing))
get=lambda k:os.environ.get(k,'/REQUIRED/'+k)
stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
out=Path(os.environ.get('RESULTS_DIR',ROOT/'results'))/f'voc15_5_{a.method}_seed{a.seed}_{stamp}'
ann=Path(os.environ.get('TASK_ANN_DIR',ROOT/'split_dataset/voc_15_5'))
args=cfg['common_args'][:];args[args.index('--seed')+1]=str(a.seed)
args+=['--output_dir',str(out),'--train_img_dir',get('TRAIN_IMG_DIR'),'--test_img_dir',get('TEST_IMG_DIR'),'--task_ann_dir',str(ann),'--repo_name',get('DETECTOR_DIR'),'--checkpoint_dir',str(out/'Task_1')]
args+=cfg['methods'][a.method]
if 'dq_1kv' in a.method:args+=['--dq_pretrained_path',get('DQ_WEIGHT')]
cmd=[sys.executable,'train.py']+args
print(shlex.join(cmd),flush=True)
if a.dry_run:sys.exit(0)
for k in required:
 if not Path(get(k)).exists():p.error('Missing path: '+get(k))
if not (ROOT/'resnet50.a1_in1k/pytorch_model.bin').is_file():p.error('Missing resnet50.a1_in1k/pytorch_model.bin; see README')
for name in ['train_task_1.json','train_task_2.json','test_task_1.json','test_task_2.json','test_task_12.json']:
 if not (ann/name).is_file():p.error('Missing annotation: '+str(ann/name))
out.mkdir(parents=True,exist_ok=False)
(out/'launch.json').write_text(json.dumps({'command':cmd,'method':a.method,'seed':a.seed,'cwd':str(ROOT),'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES'),'annotation_dir':str(ann)},indent=2))
with (out/'console.log').open('w') as log:
 process=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 for line in process.stdout:sys.stdout.write(line);log.write(line);log.flush()
 code=process.wait()
sys.exit(code)
