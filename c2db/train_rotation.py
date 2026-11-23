"""Explicit rotation experiment. Original train_source.py and vendor code stay unchanged."""
import argparse
import csv
import importlib.metadata
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from common import ROOT, digest, load_prepared, metrics, sha256, verify_vendor, write_json


def configure(args, run):
    from torch_geometric.graphgym.config import cfg, set_cfg
    set_cfg(cfg)
    values = dict(seed=args.seed, name='c2db_hform_'+args.model, run_dir=str(run),
                  batch=64, batch_accumulation=1, figshare_target='hform',
                  wandb_project='C2DB_formation', wandb_entity='PRISM_PROJECT', loss='MAE',
                  lr=args.lr, warmup=0.01, model='prism' if args.model=='prism' else 'LGCNet',
                  optimizer='adam_schedulefree' if args.model=='prism' else 'adam',
                  w_decay=0.0, radius=5.0, radius_cell=15.0, radius_feat=1.0, rbf_feat=5.0,
                  num_layers=4, dim_in=256, dim_rbf=64, dropout=0.0, invariant=False,
                  envelope=True, use_atom_types=True, augment=args.rotation=='on', workers=args.workers,
                  use_temp=False, save_test_predictions=False, full_metrics_every=1,
                  disable_tqdm=False, dataset_path=str(args.prepared))
    for key,value in values.items():
        setattr(cfg,key,value)
    cfg.dataset.name='c2db_local'
    cfg.dataset.task_type='regression'
    cfg.optim.max_epoch=args.epochs
    return cfg


def create_network(model):
    if model=='prism':
        from models.prism import Prism
        return Prism(dim_in=256,dim_rbf=64,num_layers=4,radius=5.0,
                     invariant=False,use_envelope=True)
    from models.lgcnet import LGCNet
    return LGCNet(dim_in=256,dim_rbf=64,num_layers=4,radius=5.0,invariant=False,
                   temperature=False,use_envelope=True,atom_types=True,
                   use_virtual_bridge=True,virtual_num_nodes=8,virtual_hidden_dim=256,
                   virtual_num_heads=4,virtual_basis_dim=16,virtual_dropout=0.1,
                   virtual_position='interleave',virtual_mix_slots=True,
                   use_composition_fingerprint=True,bertos_max_formula_tokens=100,
                   bertos_num_layers=2,bertos_num_heads=4,bertos_reduce_formula_tokens=True,
                   bertos_use_element_context=True,bertos_use_fourier_element_projector=False,
                   property_target='e_form',property_head='composition_residual',
                   context_dropout=0.15,use_les=False)


def graph_datasets(args, rows, manifest, contract_hash):
    from dataset.figshare_dataset import Figshare_Dataset
    by_id={r['id']:r for r in rows}
    cache=ROOT/'cache'/args.model/contract_hash
    cache.mkdir(parents=True,exist_ok=True)
    # Prevent two preparations from writing the same PyG cache simultaneously.
    lock=cache/'building.lock'
    try:
        fd=os.open(str(lock),os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError('Graph cache is being built, or an earlier process was interrupted. '
                           'After checking no process is using it, remove only '+str(lock))
    try:
        os.close(fd)
        datasets=[]
        for split,ids in manifest['splits'].items():
            data=[{'atoms':{'props': [], **by_id[i]['atoms']}} for i in ids]
            targets=[by_id[i]['hform'] for i in ids]
            # Use the vendor's own augmentation, only for training samples.
            ds=Figshare_Dataset(root=str(cache),data=data,targets=targets,
                               radius=5.0,name=split,augment=(args.rotation=='on' and split=='train'))
            if ds.augment != (args.rotation=='on' and split=='train'):
                raise ValueError('Effective dataset augmentation differs from requested setting')
            print('Dataset',split,'rotation=',ds.augment,flush=True)
            if len(ds)!=len(ids):
                raise ValueError('Graph cache length mismatch')
            datasets.append((split,ds))
        return dict(datasets)
    finally:
        lock.unlink()


def loaders_for(args,datasets):
    from torch_geometric.loader import DataLoader
    return [DataLoader(datasets[split],batch_size=64,shuffle=split=='train',
                       num_workers=args.workers,pin_memory=True,
                       persistent_workers=(args.workers>0 and split!='test'))
            for split in ('train','val','test')]


def evaluation(model,loader,ids,by_id,output):
    import torch
    model.eval();predictions=[]
    with torch.no_grad():
        for batch in loader:
            pred,true=model(batch.to('cuda:0'))
            predictions.extend(pred.detach().cpu().reshape(-1).tolist())
    truth=[by_id[i]['hform'] for i in ids]
    result=metrics(truth,predictions)
    with output.open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['id','true_eV_per_atom','pred_eV_per_atom','abs_error_eV_per_atom'])
        writer.writerows((i,y,p,abs(y-p)) for i,y,p in zip(ids,truth,predictions))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=['lgcnet','prism'],required=True)
    p.add_argument('--prepared',type=Path,default=ROOT/'prepared/c2db_v1')
    p.add_argument('--run-id',required=True)
    p.add_argument('--rotation',choices=['on','off'],required=True)
    p.add_argument('--profile',choices=['controlled','historical'],default='controlled')
    p.add_argument('--seed',type=int,choices=[0,1,2],default=0)
    p.add_argument('--epochs',type=int,default=500)
    p.add_argument('--lr',type=float,default=0.001)
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--check',action='store_true',help='CPU import/source/manifest checks only')
    p.add_argument('--smoke',action='store_true',help='Server GPU forward pass, no fitting or test labels')
    p.add_argument('--report-only',action='store_true',help='Recover reports after completed official train loop')
    args=p.parse_args()
    if not args.run_id.startswith('c2db_rotation_'):
        p.error('Use a new run ID beginning with c2db_rotation_')
    if args.profile=='historical' and (args.model!='lgcnet' or args.epochs!=600 or args.lr!=0.0005):
        p.error('Historical LGCNet profile requires model=lgcnet, epochs=600 and lr=0.0005')
    if args.profile=='controlled' and (args.epochs!=500 or args.lr!=0.001):
        p.error('Controlled comparison requires the original C2DB epochs=500 and lr=0.001')
    if args.epochs<1 or args.lr<=0 or args.workers<0 or not args.run_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.run_id):
        p.error('Invalid configuration or run ID')
    if sys.platform=='win32' and not args.check:
        raise RuntimeError('GPU jobs run only on the Linux GPU environment')
    for key,value in {'WANDB_MODE':'disabled','WANDB_DISABLED':'true','WANDB_SILENT':'true'}.items():
        os.environ[key]=value
    # Upstream loads its own trusted PyG caches via torch.load without a weights_only argument.
    # Compatibility with PyTorch >=2.6, without editing upstream files.
    os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
    audit=json.loads((ROOT/'rotation_audit.json').read_text(encoding='utf-8'))
    for name,expected in audit['protected_original_files'].items():
        if sha256(ROOT/name)!=expected:
            raise ValueError('Original experiment file changed; audit before comparison: '+name)
    code,provenance=verify_vendor(args.model)
    sys.path.insert(0,str(code))
    import torch
    from torch_geometric import seed_everything
    from torch_geometric.graphgym.logger import set_printing
    from dataset.figshare_dataset import Figshare_Dataset
    from logger.logger import create_logger
    from train.train import train
    rows,manifest,manifest_hash=load_prepared(args.prepared)
    run=ROOT/'runs'/args.run_id/args.model/('seed'+str(args.seed))
    cfg=configure(args,run)
    if args.model=='prism':
        import schedulefree
    if args.check:
        print(args.model,'source/import/manifest OK;',manifest['split_counts'],flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no CPU training fallback')
    run_contract={'model':args.model,'run_id':args.run_id,'seed':args.seed,'epochs':args.epochs,
                  'lr':args.lr,'batch':64,'workers':args.workers,'manifest_sha256':manifest_hash,
                  'source_code':provenance,'adapter_sha256':sha256(__file__),
                  'common_sha256':sha256(ROOT/'common.py'),'initialization':'random; no weights loaded',
                  'target':'hform','unit':'eV/atom','optimizer':cfg.optimizer,
                  'selection':'minimum source validation MAE; test never used for selection',
                  'external_energy_labels_used':False,
                  'effective_augmentation':args.rotation=='on',
                  'rotation':args.rotation,'profile':args.profile,
                  'augmentation_by_split':{'train':args.rotation=='on','val':False,'test':False},
                  'augmentation_implementation':'unmodified vendor Figshare_Dataset.augment_data',
                  'original_adapter_sha256':sha256(ROOT/'train_source.py')}
    if run.exists() and not args.smoke:
        saved=run/'run_contract.json'
        if not saved.is_file() or json.loads(saved.read_text(encoding='utf-8'))!=run_contract:
            raise RuntimeError('Existing run has a different contract; set a fresh RUN_ID: '+str(run))
        if (run/'report.json').is_file() and not args.report_only:
            report=json.loads((run/'report.json').read_text(encoding='utf-8'))
            if sha256(run/'ckpt/best.ckpt')!=report['checkpoint_sha256']:
                raise ValueError('Completed checkpoint changed')
            print('Already complete, verified and skipped:',run);return
        if not args.report_only:
            raise RuntimeError('Incomplete run preserved. Use a fresh RUN_ID; if official test/stats.json '
                               'exists, --report-only can recover analysis: '+str(run))
    if args.report_only and not (run/'test/stats.json').is_file():
        raise RuntimeError('--report-only requires a completed official train+test loop')
    seed_everything(args.seed)
    start=time.perf_counter()
    cache_hash=digest({'manifest':manifest_hash,'model_sources':provenance['files'],
                       'adapter':sha256(__file__),'torch':torch.__version__,
                       'pyg':importlib.metadata.version('torch-geometric')})
    # Rotation is applied at get(), not cached; on/off safely reuse the same raw graph cache.
    datasets=graph_datasets(args,rows,manifest,cache_hash)
    loaders=loaders_for(args,datasets)
    model=create_network(args.model).to('cuda:0')
    count=sum(x.numel() for x in model.parameters())
    cfg.params_count=count
    if args.model=='lgcnet' and count!=8127262:
        raise ValueError('Unexpected LGCNet architecture/parameter count: '+str(count))
    if args.smoke:
        model.eval()
        with torch.no_grad():
            batch=next(iter(loaders[0])).to('cuda:0')
            pred,true=model(batch)
        if pred.shape!=true.shape or not torch.isfinite(pred).all():
            raise ValueError('Nonfinite output or shape mismatch')
        print('GPU forward OK:',args.model,'parameters=',count,'batch=',tuple(pred.shape))
        return
    if not args.report_only:
        run.mkdir(parents=True,exist_ok=False)
        write_json(run/'run_contract.json',run_contract)
        write_json(run/'manifest.json',manifest)
        set_printing()
        environment={name:importlib.metadata.version(name) for name in
                     ['torch','torch-geometric','numpy','pymatgen','ase','jarvis-tools']}
        environment.update(python=sys.version,gpu=torch.cuda.get_device_name(0),platform=platform.platform())
        if args.model=='prism':
            environment['schedulefree']=importlib.metadata.version('schedulefree')
            # Exact optimizer construction from upstream main.py.
            optimizer=schedulefree.AdamWScheduleFree(model.parameters(),lr=cfg.lr,
                        weight_decay=0.0,betas=(0.9,0.999),eps=1e-8,
                        warmup_steps=int(cfg.optim.max_epoch*len(loaders[0])*cfg.warmup))
        else:
            optimizer=torch.optim.Adam(model.parameters(),lr=cfg.lr)
        write_json(run/'environment.json',environment)
        graph_seconds=time.perf_counter()-start
        train_start=time.perf_counter()
        print('Calling unchanged',code/'train/train.py','seed',args.seed,flush=True)
        train(model,loaders,optimizer,create_logger())
        write_json(run/'timing.json',{'graph_setup_seconds':graph_seconds,
                    'official_train_and_source_test_seconds':time.perf_counter()-train_start})
    checkpoint=run/'ckpt/best.ckpt'
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model.load_state_dict(state['model_state'],strict=True)
    by_id={r['id']:r for r in rows}
    summary={}
    eval_start=time.perf_counter()
    train_y=[by_id[i]['hform'] for i in manifest['splits']['train']]
    for split,index in [('val',1),('test',2)]:
        ids=manifest['splits'][split]
        summary[split]=evaluation(model,loaders[index],ids,by_id,run/(split+'_predictions.csv'))
        truth=[by_id[i]['hform'] for i in ids]
        summary[split]['training_mean_baseline']=metrics(truth,[statistics.mean(train_y)]*len(ids))
        summary[split]['training_median_baseline']=metrics(truth,[statistics.median(train_y)]*len(ids))
    val_stats=[json.loads(line) for line in (run/'val/stats.json').read_text().splitlines() if line.strip()]
    best=min(val_stats,key=lambda r:r['MAE'])
    report={**run_contract,'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),
            'total_parameters':count,'trainable_parameters':count,'best_epoch':best['epoch'],
            'split_counts':manifest['split_counts'],'metrics':summary,
            'analysis_seconds':time.perf_counter()-eval_start,
            'timing':json.loads((run/'timing.json').read_text()) if (run/'timing.json').exists() else None}
    write_json(run/'report.json',report)
    print('Completed:',run/'report.json',flush=True)


if __name__=='__main__':
    main()
