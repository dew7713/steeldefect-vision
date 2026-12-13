import copy
import hashlib
import io
import json
import os
import random
import re
import threading
import zipfile
from urllib.parse import urlsplit
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from PIL import Image, ImageEnhance, ImageOps
from torch import nn
from torchvision.models import (
    EfficientNet_B3_Weights, ResNet50_Weights, ViT_B_16_Weights,
    efficientnet_b3, resnet50, vit_b_16,
)

from train import CLASSES, LABELS, backbone, image_tensor

ROOT = Path(__file__).resolve().parent
ARCHIVE = Path(os.environ.get('CV5_DATA', ROOT/'neu.zip'))
RUNS = Path(os.environ.get('CV5_RUNS', ROOT/'runs'))
BASE = json.loads((ROOT/'results.json').read_text(encoding='utf8'))
ENCODER_STATE = torch.load(ROOT/f"{BASE['selected']}.pt", map_location='cpu', weights_only=True)
ENCODER = backbone()
ENCODER.load_state_dict(ENCODER_STATE['encoder'])
LOCK = threading.Lock()
STATES = {slot: {'status':'idle','history':[]} for slot in 'AB'}
CACHE = {}

BACKBONES = {
    'resnet18': (None, None, 512, 160),
    'resnet50': (resnet50, ResNet50_Weights.DEFAULT, 2048, 224),
    'efficientnet_b3': (efficientnet_b3, EfficientNet_B3_Weights.DEFAULT, 1536, 300),
    'vit_b_16': (vit_b_16, ViT_B_16_Weights.DEFAULT, 768, 224),
}
ENCODER_LOCK = threading.Lock()
ENCODERS = {'resnet18': ENCODER}


def make_encoder(name, pretrained=True):
    factory, weights, _, _ = BACKBONES[name]
    if factory is None:
        return copy.deepcopy(ENCODER)
    model = factory(weights=weights if pretrained else None)
    if name == 'resnet50':
        model.fc = nn.Identity()
    elif name == 'efficientnet_b3':
        model.classifier = nn.Identity()
    else:
        model.heads = nn.Identity()
    return model.eval().requires_grad_(False)


def get_encoder(name):
    with ENCODER_LOCK:
        if name not in ENCODERS:
            ENCODERS[name] = make_encoder(name)
        return ENCODERS[name]


def input_tensor(image, name):
    size = BACKBONES[name][3]
    return image_tensor(image, size)


def head(model, arch='resnet18'):
    width = BACKBONES[arch][2]
    if model == 'linear':
        return nn.Linear(width, 6)
    return nn.Sequential(nn.Linear(width,128), nn.ReLU(), nn.Dropout(.2), nn.Linear(128,6))


def checkpoint(slot):
    return RUNS/f'{slot}.pt'

MODEL_NAME = re.compile(r'[AB](?:-epoch-[0-9]{3})?[.]pt')


def model_inventory():
    items = []
    for path in sorted(RUNS.glob('*.pt')):
        if not MODEL_NAME.fullmatch(path.name):
            continue
        try:
            saved = torch.load(path, map_location='cpu', weights_only=True)
            stat = path.stat()
        except FileNotFoundError:
            continue
        history = saved['history']
        last = history[-1] if history else {}
        cfg = saved['cfg']
        arch = cfg.get('arch', 'resnet18')
        items.append(dict(name=path.name, slot=path.name[0], arch=arch, size=stat.st_size,
                          updated=stat.st_mtime, epoch=last.get('epoch'), metrics=last,
                          history=history, cfg=cfg, input_size=BACKBONES[arch][3],
                          latest=len(path.stem)==1, best=False))
    for slot in 'AB':
        snapshots = [item for item in items if item['slot']==slot and not item['latest']]
        if snapshots:
            max(snapshots,key=lambda item:item['updated'])['latest_snapshot'] = True
        candidates = [item for item in items if item['slot']==slot and 'val' in item['metrics']]
        if candidates:
            best = max(candidates,key=lambda item:(item['metrics']['val'],
                -item['metrics'].get('val_loss',item['metrics'].get('loss',float('inf'))),
                item['latest'],item['updated']))
            best['best'] = True
    return items


def config(raw):
    cfg = dict(model=raw['model'], lr=float(raw['lr']), epochs=int(raw['epochs']),
               batch=int(raw['batch']), train=int(raw['train']), val=int(raw['val']),
               seed=int(raw['seed']), augment=raw['augment'],
               arch=raw.get('arch','resnet18'), device=raw.get('device','auto'), save_every=int(raw.get('save_every',5)))
    if (cfg['arch'] not in BACKBONES or cfg['model'] not in ('linear','mlp') or not 0 < cfg['lr'] <= .1
        or not 1 <= cfg['epochs'] <= 100 or not 8 <= cfg['batch'] <= 256
        or not 10 <= cfg['train'] <= 90 or not 5 <= cfg['val'] <= 80
        or cfg['train']+cfg['val']>95 or not 0<=cfg['seed']<=2**32-1
        or cfg['device'] not in ('auto','cpu','cuda') or not 1 <= cfg['save_every'] <= 100
        or not isinstance(cfg['augment'], bool)):
        raise ValueError('请检查参数与划分比例，测试集至少保留 5%。')
    return cfg

def records(cfg):
    rng=random.Random(cfg['seed'])
    result=[]
    with zipfile.ZipFile(ARCHIVE) as archive:
        seen=set()
        for i,label in enumerate(CLASSES):
            rows=[]
            for name in sorted(archive.namelist()):
                path=Path(name)
                if path.suffix.lower() not in ('.jpg','.jpeg','.png','.bmp'):
                    continue
                if path.parent.name!=label and not path.stem.startswith(label+'_'):
                    continue
                digest=hashlib.sha256(archive.read(name)).digest()
                if digest not in seen:
                    rows.append(name)
                    seen.add(digest)
            if not rows:
                raise ValueError(f'数据集中缺少 {label}')
            rng.shuffle(rows)
            ntrain=len(rows)*cfg['train']//100
            nval=len(rows)*cfg['val']//100
            result.extend((name,i,0 if j<ntrain else 1 if j<ntrain+nval else 2)
                          for j,name in enumerate(rows))
    return result

TRAIN_BUDGET = 6000


def augmentation_plan(rows, seed, target):
    pools = [[name for name, label, group in rows if label == cls and group == 0]
             for cls in range(len(CLASSES))]
    rng = random.Random(seed)
    plan = []
    for cls, pool in enumerate(pools):
        needed = target // len(CLASSES) - len(pool)
        for index in range(needed):
            if index % len(pool) == 0:
                rng.shuffle(pool)
            transform = (rng.choice((False, True)), rng.uniform(-12, 12),
                         rng.uniform(.85, 1.15), rng.uniform(.9, 1.1))
            plan.append((pool[index % len(pool)], cls, transform))
    return plan


def features(items, encoder, device, arch, state, stage):
    stat = ARCHIVE.stat()
    key = (arch, stat.st_size, stat.st_mtime_ns, tuple(items))
    state['progress']=dict(stage=stage,done=0,total=len(items))
    if key in CACHE:
        state['progress']['done']=len(items)
        return CACHE[key]
    batches = []
    with zipfile.ZipFile(ARCHIVE) as archive, torch.inference_mode():
        for start in range(0, len(items), 32):
            images = []
            for name, _, transform in items[start:start+32]:
                with Image.open(io.BytesIO(archive.read(name))) as img:
                    img = img.convert('RGB')
                if transform is not None:
                    mirror, angle, contrast, brightness = transform
                    if mirror:
                        img = ImageOps.mirror(img)
                    if angle:
                        img = img.rotate(angle, resample=Image.Resampling.BILINEAR,
                                         fillcolor=img.getpixel((0, 0)))
                    img = ImageEnhance.Contrast(img).enhance(contrast)
                    img = ImageEnhance.Brightness(img).enhance(brightness)
                images.append(input_tensor(img, arch))
            batches.append(encoder(torch.stack(images).to(device)).cpu())
            state['progress']['done']=min(start+len(images),len(items))
        result = torch.cat(batches)
    result = result.clone()
    if len(CACHE) >= 4:
        CACHE.pop(next(iter(CACHE)))
    CACHE[key] = result
    return result


def train_slot(slot,cfg,resume,state):
    try:
        state['progress']=dict(stage='检查数据划分')
        rows=records(cfg)
        state['counts']=[sum(r[2]==i for r in rows) for i in range(3)]
        state['dataset']=hashlib.sha256(repr(rows).encode()).hexdigest()
        if resume and resume['dataset']!=state['dataset']:
            raise ValueError('数据划分已变化，无法续训。')
        use_gpu=cfg['device'] != 'cpu' and torch.cuda.is_available()
        if cfg['device']=='cuda' and not use_gpu:
            raise ValueError('当前 PyTorch 环境没有可用的 CUDA GPU。')
        device=torch.device('cuda' if use_gpu else 'cpu')
        state['device']=str(device)
        arch=cfg['arch']
        state['progress']=dict(stage='加载预训练权重（首次使用需下载）')
        base_encoder=get_encoder(arch)
        encoder=copy.deepcopy(base_encoder).to(device) if use_gpu else base_encoder
        x=features([(name,label,None) for name,label,_ in rows],encoder,device,arch,state,'提取原图特征').to(device)
        y=torch.tensor([r[1] for r in rows],device=device)
        split=torch.tensor([r[2] for r in rows],device=device)
        tx,ty=x[split==0],y[split==0]
        if cfg['augment']:
            if resume and 'train_budget' not in resume['cfg']:
                plan=[(name,label,(True,0,1.1,1.0)) for name,label,group in rows if group==0]
            else:
                cfg['train_budget']=TRAIN_BUDGET
                plan=augmentation_plan(rows,cfg['seed'],TRAIN_BUDGET)
            tx=torch.cat((tx,features(plan,encoder,device,arch,state,'提取增强图特征').to(device)))
            ty=torch.cat((ty,torch.tensor([label for _,label,_ in plan],device=device)))
        state['train_samples']=len(ty)
        torch.manual_seed(cfg['seed'])
        model=head(cfg['model'],arch).to(device)
        optim=torch.optim.AdamW(model.parameters(),lr=cfg['lr'])
        if resume:
            model.load_state_dict(resume['head'])
            optim.load_state_dict(resume['optimizer'])
            for group in optim.param_groups:
                group['lr']=cfg['lr']
        state.pop('progress',None)
        state['status']='training'
        for epoch in range(len(state['history'])+1,cfg['epochs']+1):
            torch.manual_seed(cfg['seed']+epoch)
            model.train()
            for idx in torch.randperm(len(ty)).split(cfg['batch']):
                optim.zero_grad()
                nn.functional.cross_entropy(model(tx[idx]),ty[idx]).backward()
                optim.step()
            model.eval()
            with torch.inference_mode():
                row={'epoch':epoch}
                for index,name in enumerate(('train','val','test')):
                    mask=split==index
                    logits=model(x[mask])
                    row[name]=(logits.argmax(1)==y[mask]).float().mean().item()
                    row[name+'_loss']=nn.functional.cross_entropy(logits,y[mask]).item()
                    matrix=torch.bincount(y[mask]*6+logits.argmax(1),minlength=36).reshape(6,6)
                    row[name+'_f1']=(2*matrix.diag()/(matrix.sum(0)+matrix.sum(1)).clamp_min(1)).mean().item()
                row['loss']=row['val_loss']
            history=[*state['history'],row]
            saved=dict(cfg=cfg,history=history,dataset=state['dataset'],counts=state['counts'],
                       head=model.state_dict(),optimizer=optim.state_dict(),train_samples=len(ty))
            targets=[checkpoint(slot)]
            if epoch%cfg['save_every']==0 or epoch==cfg['epochs'] or state.get('pause'):
                targets.append(RUNS/f'{slot}-epoch-{epoch:03}.pt')
            for target in targets:
                tmp=target.with_suffix('.tmp')
                torch.save(saved,tmp)
                tmp.replace(target)
            state['history']=history
            if state.get('pause'):
                state['status']='paused'
                return
        state['status']='done'
    except Exception as exc:
        state.update(status='error',error=str(exc))
    finally:
        LOCK.release()

def main():
    torch.set_num_threads(5)
    RUNS.mkdir(parents=True,exist_ok=True)
    for slot in 'AB':
        if checkpoint(slot).exists():
            saved=torch.load(checkpoint(slot),map_location='cpu',weights_only=True)
            history=saved['history']
            completed=history and history[-1]['epoch']>=saved['cfg']['epochs']
            STATES[slot]=dict(status='done' if completed else 'paused',history=history,
                              cfg=saved['cfg'],counts=saved['counts'],dataset=saved.get('dataset'),
                              train_samples=saved.get('train_samples'))
    class Handler(BaseHTTPRequestHandler):
        def send(self,data,kind='application/json; charset=utf-8',status=200,filename=None):
            body=data if isinstance(data,bytes) else json.dumps(data,ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(body)))
            if filename:
                self.send_header('Content-Disposition',f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(body)
        def read(self,limit):
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=limit:
                raise ValueError('输入大小超出限制。')
            return self.rfile.read(size)
        def do_GET(self):
            if self.path=='/':
                self.send((ROOT/'studio.html').read_bytes(),'text/html; charset=utf-8')
            elif self.path=='/status':
                self.send(STATES)
            elif self.path=='/data':
                self.send(dict(labels=LABELS,available=ARCHIVE.is_file(),baseline=BASE['counts'],cuda=torch.cuda.is_available()))
            elif self.path=='/model-inventory':
                self.send(model_inventory())
            elif self.path=='/models':
                self.send(sorted(p.name for p in RUNS.glob('*.pt') if re.fullmatch(r'[AB](?:-epoch-[0-9]{3})?[.]pt',p.name)))
            elif (match:=re.fullmatch(r'/export/([AB](?:-epoch-[0-9]{3})?)[.](pt|torchscript)',urlsplit(self.path).path)):
                name,kind=match.groups()
                target=RUNS/f'{name}.pt'
                try:
                    content=target.read_bytes()
                    if kind=='torchscript':
                        state=torch.load(io.BytesIO(content),map_location='cpu',weights_only=True)
                        arch=state['cfg'].get('arch','resnet18')
                        classifier=head(state['cfg']['model'],arch)
                        classifier.load_state_dict(state['head'])
                        model=nn.Sequential(get_encoder(arch),classifier).eval()
                        with torch.inference_mode():
                            exported=torch.jit.trace(model,torch.zeros(1,3,BACKBONES[arch][3],BACKBONES[arch][3]))
                        buffer=io.BytesIO()
                        torch.jit.save(exported,buffer)
                        content=buffer.getvalue()
                    self.send(content,'application/octet-stream',filename=f'{name}.{kind}')
                except (OSError,RuntimeError,ValueError) as exc:
                    self.send({'error':str(exc)},status=400)
            elif re.fullmatch(r'/sample-[0-5]\.png',self.path):
                self.send((ROOT/self.path[1:]).read_bytes(),'image/png')
            else:
                self.send({'error':'页面不存在'},status=404)
        def do_POST(self):
            try:
                if self.path.startswith('/infer/'):
                    slot=self.path.removeprefix('/infer/')
                    if slot!='base' and not MODEL_NAME.fullmatch(slot+'.pt'):
                        raise ValueError('模型不存在。')
                    saved=ENCODER_STATE if slot=='base' else torch.load(checkpoint(slot),map_location='cpu',weights_only=True)
                    cfg=saved.get('cfg', {})
                    arch=cfg.get('arch','resnet18')
                    with Image.open(io.BytesIO(self.read(8_000_000))) as img:
                        if img.width*img.height>16_000_000:
                            raise ValueError('图像尺寸过大。')
                        x=input_tensor(img,arch).unsqueeze(0)
                    model=head(cfg.get('model','linear'),arch).eval()
                    model.load_state_dict(saved['head'])
                    with torch.inference_mode():
                        scores=model(get_encoder(arch)(x)).softmax(1)[0].tolist()
                    self.send(dict(labels=LABELS,scores=scores))
                    return
                raw=json.loads(self.read(8192))
                if self.path in ('/models/export-batch','/models/delete'):
                    names=raw['names']
                    if not isinstance(names,list) or not names or len(names)>100 or any(
                        not isinstance(name,str) or not MODEL_NAME.fullmatch(name) for name in names
                    ):
                        raise ValueError('请选择有效的模型文件。')
                    names=list(dict.fromkeys(names))
                    if self.path=='/models/export-batch':
                        buffer=io.BytesIO()
                        with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as archive:
                            for name in names:
                                archive.writestr(name,(RUNS/name).read_bytes())
                        self.send(buffer.getvalue(),'application/zip',filename='steeldefect-checkpoints.zip')
                        return
                    if not LOCK.acquire(blocking=False):
                        raise ValueError('训练运行期间无法删除模型。')
                    try:
                        inventory={item['name']:item for item in model_inventory()}
                        if any(name not in inventory for name in names):
                            raise ValueError('列表已变化，请刷新后再试。')
                        if any(inventory[name]['best'] for name in names) and raw.get('confirm_best') is not True:
                            raise ValueError('删除最佳模型需要二次确认。')
                        deleted, failed=[], []
                        for name in names:
                            try:
                                (RUNS/name).unlink()
                                deleted.append(name)
                                if name in ('A.pt','B.pt'):
                                    STATES[name[0]]={'status':'idle','history':[]}
                            except OSError as exc:
                                failed.append(dict(name=name,error=str(exc)))
                        self.send(dict(deleted=deleted,failed=failed))
                    finally:
                        LOCK.release()
                    return

                if self.path=='/split':
                    items=records(config(raw))
                    self.send([[sum(c==i and g==j for _,c,g in items) for j in range(3)] for i in range(6)])
                    return
                slot=raw['slot']
                if slot not in STATES:
                    raise ValueError('模型槽位不存在。')
                if self.path=='/pause':
                    STATES[slot]['pause']=True
                    self.send({'ok':True})
                    return
                if self.path not in ('/start','/resume'):
                    raise ValueError('请求不存在。')
                cfg=config(raw)
                if not ARCHIVE.is_file():
                    raise ValueError('未找到 NEU 数据包。')
                saved=None
                if self.path=='/resume':
                    saved=torch.load(checkpoint(slot),map_location='cpu',weights_only=True)
                    fixed=('model','train','val','seed','augment')
                    if cfg['arch']!=saved['cfg'].get('arch','resnet18') or any(cfg[k]!=saved['cfg'][k] for k in fixed) or cfg['epochs']<=len(saved['history']):
                        raise ValueError('续训需保持模型、增强和数据划分一致，并提高总轮数。')
                if not LOCK.acquire(blocking=False):
                    raise ValueError('已有训练运行，请等当前任务结束或先暂停。')
                state=dict(status='preparing',cfg=cfg,history=saved['history'] if saved else [])
                STATES[slot]=state
                threading.Thread(target=train_slot,args=(slot,cfg,saved,state),daemon=True).start()
                self.send({'ok':True})
            except (ValueError,KeyError,TypeError,OSError,RuntimeError,Image.DecompressionBombError) as exc:
                self.send({'error':str(exc) or '无法读取输入图像。'},status=400)
    with ThreadingHTTPServer(('127.0.0.1',int(os.environ.get('CV5_PORT','8767'))),Handler) as server:
        print('http://127.0.0.1:8767/',flush=True)
        server.serve_forever()

if __name__=='__main__':
    main()
