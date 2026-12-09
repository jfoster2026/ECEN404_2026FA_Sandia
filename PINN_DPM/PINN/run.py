"""Standalone PINN commands: demo, loocv, train-all, predict and configure."""
from __future__ import annotations
import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import train
    from .data import load_shots, load_profile, load_time_grid, load_response
else:
    import train
    from data import load_shots, load_profile, load_time_grid, load_response
ROOT=Path(__file__).resolve().parent
SETTINGS=ROOT/'results/settings.json'


def settings(args):
    value=json.loads(SETTINGS.read_text()) if SETTINGS.exists() else asdict(train.RunConfig())
    model=dict(value['model'])
    for option,key in [('neurons','hidden'),('layers','depth')]:
        if getattr(args,option,None) is not None:
            model[key]=getattr(args,option)
    value['model']=model
    for option,key in [('updates','epochs'),('learning_rate','learning_rate'),
            ('samples','samples_per_shot'),('pde_points','collocation_per_shot'),
            ('physics_weight','physics_weight'),('threads','threads')]:
        if getattr(args,option,None) is not None:
            value[key]=getattr(args,option)
    return train.RunConfig(**value).validate()


def output_path(name,command):
    path=Path(name) if name else Path(command+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    path=(ROOT/'results'/path) if not path.is_absolute() else path
    path=path.resolve()
    if 'results' not in path.parts:
        raise ValueError('Outputs must be placed under a results/ directory')
    if path.exists():
        raise FileExistsError('Output already exists; choose a fresh name: '+str(path))
    return path


def normalized_id(value):
    value=str(value)
    return 'shot'+value if value.isdigit() else value


def plot_comparison(shot,time_s,voltage,path,title):
    # Called only after predictions have been saved/frozen.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t,y=load_response(shot); y=shot.polarity*y
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    ax.plot(t*1e9,y,label='Measured',linewidth=1.2)
    ax.plot(time_s*1e9,voltage,label='Predicted',linewidth=1.2)
    ax.set(title=title,xlabel='Time (ns)',ylabel='Voltage (V)')
    ax.legend(frameon=False)
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=130); plt.close(fig)
    if t[0]<time_s[0] or t[-1]>time_s[-1]:
        return {'full_record_nrmse_pct':None,'reason':'Prediction does not support the full reference'}
    pred=np.interp(t,time_s,voltage); error=pred-y
    span=float(np.ptp(y)); variance=float(np.sum((y-y.mean())**2))
    return {'full_record_nrmse_pct':float(100*np.sqrt(np.mean(error**2))/span) if span>0 else None,
            'full_record_r2':float(1-np.sum(error**2)/variance) if variance>0 else None}


def options(parser):
    parser.add_argument('--neurons',type=int)
    parser.add_argument('--layers',type=int)
    parser.add_argument('--updates',type=int)
    parser.add_argument('--learning-rate',type=float)
    parser.add_argument('--samples',type=int)
    parser.add_argument('--pde-points',type=int)
    parser.add_argument('--physics-weight',type=float)
    parser.add_argument('--threads',type=int)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    configure=sub.add_parser('configure',help='Save defaults for future runs under results/settings.json')
    options(configure); configure.add_argument('--show',action='store_true')
    for name in ('loocv','train-all'):
        p=sub.add_parser(name)
        options(p); p.add_argument('--metadata',type=Path); p.add_argument('--data-dir',type=Path)
        p.add_argument('--output')
        if name=='loocv': p.add_argument('--shot',help='One held-out shot; all other selected shots train it')
    for name in ('predict','demo'):
        p=sub.add_parser(name)
        p.add_argument('--checkpoint',type=Path,default=ROOT/'examples/model.pt')
        p.add_argument('--metadata',type=Path)
        p.add_argument('--data-dir',type=Path)
        p.add_argument('--shot')
        p.add_argument('--output')
    args=parser.parse_args(argv)
    if args.command=='configure':
        config=settings(args)
        if not args.show: train.write_json(SETTINGS,asdict(config))
        print(json.dumps({'settings_file':str(SETTINGS),'settings':asdict(config)},indent=2))
        return 0
    if args.command in ('loocv','train-all'):
        config=settings(args)
        shots=load_shots(args.metadata,args.data_dir)
        out=output_path(args.output,args.command)
        if args.command=='train-all':
            train.train_all(shots,config,out)
            print(json.dumps({'checkpoint':str(out/'checkpoint.pt'),'scope':'all-selected-shots; not validation'}))
            return 0
        selected=shots if args.shot is None else [s for s in shots if s.shot_id==normalized_id(args.shot)]
        if not selected: raise ValueError('Selected held-out shot is not in metadata')
        out.mkdir(parents=True,exist_ok=False)
        train.write_json(out/'settings.json',asdict(config))
        rows=[]
        for shot in selected:
            fold=train.train_fold(shots,shot.shot_id,config,out/'folds'/shot.shot_id)
            train.verify_frozen(fold)
            with np.load(fold/'prediction.npz') as result:
                metrics=plot_comparison(shot,result['time_s'],result['voltage_v'],out/'images'/(shot.shot_id+'.png'),'PINN LOOCV: '+shot.shot_id)
            rows.append({'shot_id':shot.shot_id,'training_shots':[s.shot_id for s in shots if s.shot_id!=shot.shot_id],**metrics})
            train.write_json(out/'scores.json',rows)
        print(json.dumps({'output':str(out),'completed_folds':len(rows),'updates_per_fold':config.epochs}))
        return 0
    checkpoint=train.load_checkpoint(args.checkpoint)
    shot=None; conditions=None; times=None; profile=None
    if args.shot is not None or args.metadata is not None or args.command=='demo':
        shots=load_shots(args.metadata,args.data_dir)
        identity=normalized_id(args.shot) if args.shot else checkpoint['heldout_conditions']['shot_id']
        selected=[s for s in shots if s.shot_id==identity]
        if len(selected)!=1: raise ValueError('Prediction shot must occur once in metadata')
        shot=selected[0]
        conditions=train.known_shot(shot)
        # Independent PCD and requested times are allowed, never diode response.
        profile=load_profile(shot)
        raw=load_time_grid(shot)
        times=raw[train.select_time_indices(raw,shot.exposure_s,checkpoint['run_config'].get('prediction_grid_points',4096))]
    out=output_path(args.output,args.command); out.mkdir(parents=True,exist_ok=False)
    t,current,voltage=train.predict(checkpoint,conditions,times,profile)
    np.savez_compressed(out/'prediction.npz',time_s=t,current_a=current,voltage_v=voltage)
    predicted_conditions=conditions or checkpoint['heldout_conditions']
    prediction_id=predicted_conditions['shot_id']
    if prediction_id in checkpoint['training_shots']:
        scope='in-sample-training-shot'
    elif prediction_id==checkpoint.get('heldout_id',checkpoint['heldout_conditions']['shot_id']) and checkpoint.get('training_scope','whole-shot-loocv')=='whole-shot-loocv':
        scope='whole-shot-held-out'
    else:
        scope='new-condition-inference'
    train.write_json(out/'prediction.json',{'checkpoint_sha256':train.sha256(args.checkpoint),
        'prediction_sha256':train.sha256(out/'prediction.npz'),
        'conditions':predicted_conditions,'scope':scope,'response_used_for_prediction':False})
    # The optional demonstration comparison occurs only after prediction save.
    if args.command=='demo':
        label={'in-sample-training-shot':'PINN training shot: ','whole-shot-held-out':'PINN LOOCV: ','new-condition-inference':'PINN prediction: '}[scope]
        scores=plot_comparison(shot,t,voltage,out/'images'/f'{shot.shot_id}.png',label+shot.shot_id)
        train.write_json(out/'scores.json',scores)
    print(json.dumps({'output':str(out),'prediction':str(out/'prediction.npz'),'samples':len(t)}))
    return 0


if __name__=='__main__':
    try:
        raise SystemExit(main())
    except (ValueError,FileNotFoundError,FileExistsError) as exc:
        print('Error: '+str(exc),file=sys.stderr)
        raise SystemExit(2)
