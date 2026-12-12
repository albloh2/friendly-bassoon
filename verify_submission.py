"""Instructor-supplied 4-image compatibility checker. Run in a fresh process.
This is an interface sanity check, NOT an accuracy score or proof of compliance.
Only load a full Part 3 model in a trusted/student environment or isolated grading sandbox.
"""
import argparse, hashlib, json, re, sys
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms
from fixed_models import ADLCategoryModel, ADLStudentModel, FixedEncoder

PATTERNS = {
 'part1': r'adl_part1_\d{8}_\d{6}\.pt',
 'part2': r'adl_part2_\d{8}_\d{6}\.pt',
 'part3': r'adl_part3_model_\d{8}_\d{6}\.pt',
}

def sha256(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
 return h.hexdigest()

def images_from_manifest(root):
 import pandas as pd
 frame=pd.read_csv(root/'student_manifest.csv')
 assert 'filename' in frame, 'student_manifest.csv missing filename'
 # Four deterministic actual garment images from the released student dataset.
 paths=[root/str(p) for p in frame['filename'].head(4)]
 assert len(paths)==4 and all(p.is_file() for p in paths), 'Need four released garment images'
 tfm=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),
                         transforms.Normalize([0.5]*3,[0.5]*3)])
 tensors=[]
 for p in paths:
  with Image.open(p) as img: tensors.append(tfm(img.convert('RGB')))
 return torch.stack(tensors),[str(p) for p in paths]

def validate(name,path,x):
 assert re.fullmatch(PATTERNS[name],path.name), f'{name}: wrong filename: {path.name}'
 assert path.is_file(), f'{name}: file missing: {path}'
 if name=='part1':
  obj=torch.load(path,map_location='cpu',weights_only=True)
  assert isinstance(obj,dict) and 'model_state_dict' in obj
  model=ADLCategoryModel()
  model.load_state_dict(obj['model_state_dict'],strict=True)
 elif name=='part2':
  obj=torch.load(path,map_location='cpu',weights_only=True)
  assert isinstance(obj,dict) and 'model_state_dict' in obj
  model=ADLStudentModel()
  model.load_state_dict(obj['model_state_dict'],strict=True)
 else:
  import student_model # ensure student module is importable in fresh Python process
  # Only for trusted/sandboxed input: complete-model pickle can execute code on load.
  model=torch.load(path,map_location='cpu',weights_only=False)
  assert isinstance(model,student_model.ADLImprovedModel), 'Part3 expected ADLImprovedModel'
  assert type(model.encoder) is FixedEncoder, 'Part3 must use instructor FixedEncoder'
  reference=FixedEncoder()
  assert str(model.encoder)==str(reference), 'FixedEncoder architecture differs'
  assert len(list(model.modules()))>0
  calls=[]
  def before(_module,args):
   assert args[0].shape==(4,3,224,224), 'Encoder input must be 224x224 RGB'
  def after(_module,args,output):
   assert output.shape==(4,256,7,7), 'Encoder feature map shape invalid'
   calls.append(True)
  h1=model.encoder.register_forward_pre_hook(before)
  h2=model.encoder.register_forward_hook(after)
 model.eval()
 with torch.inference_mode(): output=model(x)
 if name=='part3':
  h1.remove();h2.remove()
  assert len(calls)==1, 'Encoder must be called exactly once'
 if name=='part1':
  assert isinstance(output,torch.Tensor) and output.shape==(4,8)
  assert torch.isfinite(output).all(), 'Nonfinite category logits'
 else:
  assert isinstance(output,(tuple,list)) and len(output)==2
  cat,attr=output
  assert cat.shape==(4,8) and attr.shape==(4,10), 'Incorrect dual-head shapes'
  assert torch.isfinite(cat).all() and torch.isfinite(attr).all(), 'Nonfinite logits'
 print(f'PASS {name}: file, load, shapes and finite logits')
 return {'file':str(path),'sha256':sha256(path),'kind':'full_model' if name=='part3' else 'weights_checkpoint'}

def main():
 p=argparse.ArgumentParser()
 for part in ('part1','part2','part3'): p.add_argument('--'+part,required=True)
 p.add_argument('--data-root',required=True)
 p.add_argument('--manifest-out',default='submission_manifest.json')
 a=p.parse_args()
 x,example_paths=images_from_manifest(Path(a.data_root))
 result={k:validate(k,Path(getattr(a,k)),x) for k in ('part1','part2','part3')}
 result['sample_images']=[Path(s).name for s in example_paths]
 result['note']='Four-image interface test only; instructor conducts independent grading.'
 Path(a.manifest_out).write_text(json.dumps(result,indent=2),encoding='utf-8')
 print('ALL COMPATIBILITY CHECKS PASSED; manifest:',a.manifest_out)

if __name__=='__main__': main()
