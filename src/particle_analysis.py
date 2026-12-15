"""Numerical experimental inference and controlled transitions; no rendered-map digitization."""
from pathlib import Path
import json,shutil,hashlib
import numpy as np,h5py,torch
from particle_model import ShapeBank,load_model,prepare_cssas,predict,make_image

def calibration(path,image):
    with h5py.File(path,'r') as f:
        group=f['Data/Image'];g=group[next(iter(group))]
        native_shape=g['Data'].shape[:2]
        md=json.loads(bytes(np.asarray(g['Metadata'])[:,0]).decode('utf-8','ignore').rstrip('\x00'))['BinaryResult']
    assert md['PixelUnitX']==md['PixelUnitY']=='m'
    dx,dy=[float(md['PixelSize'][k])*1e9 for k in ['width','height']]
    # scipy.ndimage.zoom uses grid_mode=False: first/last sample centers coincide.
    model_dx=dx*(native_shape[1]-1)/(image.shape[1]-1)
    model_dy=dy*(native_shape[0]-1)/(image.shape[0]-1)
    assert np.isclose(model_dx,model_dy,rtol=1e-6),'Scalar size conversion requires isotropic prepared sampling'
    return {'native_shape':list(native_shape),'prepared_shape':list(image.shape),'native_pitch_nm':[dx,dy],
            'prepared_pitch_nm':[model_dx,model_dy],'resize_grid_mode':False,
            'source_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()}

def analyze(repo,data):
    repo=Path(repo);out=repo/'outputs/particles';out.mkdir(exist_ok=True)
    checkpoint=repo/'checkpoints/particle_shapenet.pt'
    if not checkpoint.exists():shutil.copy2(out/'particle_shapenet.pt',checkpoint)
    model=load_model(checkpoint);torch.set_num_threads(3)
    with torch.inference_mode():
        initial=ShapeBank().kernels().cpu().numpy()
        trained=model.bank.kernels().cpu().numpy()
    np.savez_compressed(out/'filter_arrays.npz',initial=initial,trained=trained)
    all_calibration={}
    for ident in ['0146','0111','0139']:
        path=Path(data)/f'cssas_{ident}.emd'
        if not path.exists():
            matches=list(Path(data).glob(ident+' *.emd'))
            if len(matches)!=1:raise FileNotFoundError(f'Supply CSSAS {ident} EMD as documented in docs/DATA_ACCESS.md')
            path=matches[0]
        image,scale=prepare_cssas(path);cal=calibration(path,image)
        maps=predict(model,image);maps['length_nm']=maps['length_px']*cal['prepared_pitch_nm'][0];maps['width_nm']=maps['width_px']*cal['prepared_pitch_nm'][0]
        for key in ['length_px','width_px','aspect_ratio']:
            assert np.isnan(maps[key][maps['classes']==0]).all()
        assert np.isnan(maps['square_angle_deg'][maps['classes']!=2]).all()
        assert np.isnan(maps['rectangle_angle_deg'][maps['classes']!=3]).all()
        np.savez_compressed(out/f'cssas_{ident}_masked.npz',**maps)
        cal['nominal_resize_factor']=scale;all_calibration[ident]=cal
        print('Particle inference and valid-class masks checked:',ident,flush=True)
    (out/'calibration.json').write_text(json.dumps(all_calibration,indent=2),encoding='utf-8')
    sequences=[[(p,1.) for p in np.linspace(8,2,41)],[(8.,r) for r in np.linspace(1,2.2,21)]+[(8.,r) for r in np.linspace(2.2,1,21)[1:]]+[(p,1.) for p in np.linspace(8,2,21)[1:]]]
    for number,(sequence,seed) in enumerate(zip(sequences,[3900100,3900101]),1):
        rows=[];images=[]
        for index,(rounding,ratio) in enumerate(sequence):
            length=28*np.sqrt(ratio);width=length/ratio
            sample=make_image(seed,p=float(rounding),ratio=float(ratio),length=float(length),theta=np.deg2rad(27),center=(32,32))
            with torch.inference_mode():logits,geo=model(torch.from_numpy(sample['image'][None,None]))
            scores=logits.softmax(1)[0].numpy();geo=geo[0].numpy();mask=sample['mask'];kind=sample['kind']
            valid=kind==3 or (kind==2 and sample['square_orientation_valid'])
            angle=np.nan
            if valid:
                multiplier,a,b=(4,4,5) if kind==2 else (2,2,3)
                angle=(np.degrees(np.arctan2(geo[b,mask].mean(),geo[a,mask].mean()))/multiplier)%(360/multiplier)
            rows.append([*scores[:,mask].mean(1),np.median(geo[0,mask])*32,np.median(geo[1,mask])*32,length,width,ratio,angle])
            images.append(sample['image'])
        np.savez_compressed(out/f'transition_{number}.npz',values=np.array(rows),images=np.array(images))
    print('Both complete synthetic transitions saved',flush=True)
    return all_calibration
