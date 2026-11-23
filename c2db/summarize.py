"""Report ALL completed seeds; never rank/select seeds on test error."""
import argparse
import json
import statistics
from common import ROOT, sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id',default='c2db_v1')
    args=p.parse_args()
    if not args.run_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.run_id):
        p.error('Invalid run ID')
    reports=[]
    for model in ('lgcnet','prism'):
        for seed in (0,1,2):
            directory=ROOT/'runs'/args.run_id/model/('seed'+str(seed))
            path=directory/'report.json'
            if not path.exists():
                print(model,'seed',seed,'INCOMPLETE');continue
            r=json.loads(path.read_text(encoding='utf-8'))
            if r['seed']!=seed or r['model']!=model:
                raise ValueError('Report identity mismatch')
            if (directory/'ckpt/best.ckpt').exists() and sha256(directory/'ckpt/best.ckpt')!=r['checkpoint_sha256']:
                raise ValueError('Checkpoint changed: '+str(directory))
            reports.append(r)
            print(model,'seed',seed,'val',r['metrics']['val']['MAE_meV_per_atom'],
                  'test',r['metrics']['test']['MAE_meV_per_atom'],'meV/atom')
    if len({r['manifest_sha256'] for r in reports})>1:
        raise ValueError('Models used different sample manifests; cannot pool results')
    for model in ('lgcnet','prism'):
        rs=[r for r in reports if r['model']==model]
        if len(rs)==3:
            for split in ('val','test'):
                for metric in ('MAE_meV_per_atom','RMSE_meV_per_atom','R2'):
                    values=[r['metrics'][split][metric] for r in rs]
                    if all(v is not None for v in values):
                        print(model,split,metric,'mean=',statistics.mean(values),'sample_sd=',statistics.stdev(values))
        else:
            print(model,'three-seed aggregate withheld until all three are complete')


if __name__=='__main__':
    main()
