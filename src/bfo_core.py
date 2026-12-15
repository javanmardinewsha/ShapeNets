"""Core BFO bank and renderer copied from supplied HQO v2; controlled smoke calibration only."""
import math,numpy as np,scipy.ndimage as ndi,torch
from scipy.spatial import cKDTree
from torch import nn
from torch.nn import functional as F
SIZE=120;PPC=12.;LATTICE_RANGE_FACTOR=1.5;QUARTER_Q_JITTER=.03
U,V=np.meshgrid((np.arange(SIZE)-(SIZE-1)/2)/PPC,(np.arange(SIZE)-(SIZE-1)/2)/PPC)
# Explicitly declared fixture, not a replacement for image-by-image BFO calibration.
CALIBRATION=[{'spacing_px':[26.361472,25.732736],'pixel_pm_xy':[15.625,15.625]}]

def clean_image(im):
    finite=np.isfinite(im);values=im[finite]
    if not len(values):raise ValueError('No finite pixels')
    lo,hi=np.percentile(values,[1,99]);x=np.where(finite,np.clip(im,lo,hi),np.median(values)).astype(np.float32)
    return x,finite

def fft_basis(im):
    x,finite=clean_image(im);H,W=x.shape
    # Average native-resolution FFT power over spatially distributed tiles.
    side=min(1024,H,W);power=[]
    for cy in np.linspace(side//2,H-side//2,3).astype(int):
        for cx in np.linspace(side//2,W-side//2,3).astype(int):
            tile=x[cy-side//2:cy-side//2+side,cx-side//2:cx-side//2+side]
            mask=finite[cy-side//2:cy-side//2+side,cx-side//2:cx-side//2+side]
            if mask.mean()<.8:continue
            tile=tile-ndi.gaussian_filter(tile,10)
            p=abs(np.fft.fftshift(np.fft.fft2(tile*np.hanning(side)[:,None]*np.hanning(side)[None,:])))**2
            power.append(p)
    if not power:raise RuntimeError('No supported calibration tiles')
    p=np.mean(power,axis=0);p/=max(p.max(),1e-12);freq=np.fft.fftshift(np.fft.fftfreq(side));qx,qy=np.meshgrid(freq,freq);r=np.hypot(qx,qy)
    peaks=(p==ndi.maximum_filter(p,7))&(r>1/120)&(r<1/6)&((qy>0)|((abs(qy)<1e-12)&(qx>0)))
    iy,ix=np.where(peaks&(p>.05*p.max()));sort=np.argsort(p[iy,ix])[::-1][:40];iy=iy[sort];ix=ix[sort]
    candidates=[]
    for y,x0 in zip(iy,ix):
        # Weighted spectral centroid refines frequency without a target label.
        ys=slice(max(0,y-1),y+2);xs=slice(max(0,x0-1),x0+2);w=p[ys,xs]
        q=np.array([(w*qx[ys,xs]).sum(),(w*qy[ys,xs]).sum()])/w.sum()
        candidates.append((q,p[y,x0]))
    options=[]
    for i,(q1,s1) in enumerate(candidates):
        for q2,s2 in candidates[i+1:]:
            cosine=abs(q1@q2)/(np.linalg.norm(q1)*np.linalg.norm(q2));ratio=np.linalg.norm(q1)/np.linalg.norm(q2)
            if cosine>.35 or not .80<ratio<1.25:continue
            score=np.log(s1*s2+1e-12)-.5*np.log(np.linalg.norm(q1)*np.linalg.norm(q2))
            options.append((score,np.linalg.inv(np.stack([q1,q2]))))
    if not options:raise RuntimeError('No near-orthogonal parent-lattice pair; inspect FFT and set a raw-image override')
    B=max(options,key=lambda z:z[0])[1]
    # u is the more horizontal direct vector; v is the more vertical, both positive along their major image axis.
    if abs(B[0,0])/np.linalg.norm(B[:,0])<abs(B[0,1])/np.linalg.norm(B[:,1]):B=B[:,::-1]
    if B[0,0]<0:B[:,0]*=-1
    if B[1,1]<0:B[:,1]*=-1
    return B,p,freq,np.array([q for q,_ in candidates])

def locate_cells(im,B,strict=True):
    x,finite=clean_image(im);s=float(np.min(np.linalg.norm(B,axis=0)))
    smooth=ndi.gaussian_filter(x,max(.5,.04*s));hp=smooth-ndi.gaussian_filter(smooth,.35*s)
    localmax=hp==ndi.maximum_filter(hp,max(3,int(.35*s)//2*2+1))
    peak_scale=float(np.percentile(hp[finite],99.8))
    mask=localmax&finite&(hp>np.percentile(hp[finite],70))
    y,xp=np.where(mask);pts=np.c_[xp,y].astype(float)
    margin=.3*s;ok=(pts[:,0]>margin)&(pts[:,0]<im.shape[1]-1-margin)&(pts[:,1]>margin)&(pts[:,1]<im.shape[0]-1-margin)
    pts=pts[ok]
    # Subpixel centroid of positive peak contrast, within a small local disk.
    radius=max(2,int(.20*s));dy,dx=np.mgrid[-radius:radius+1,-radius:radius+1];disk=(dx*dx+dy*dy)<=radius**2
    refined=[];strength=[]
    for start in range(0,len(pts),4096):
        p=pts[start:start+4096];xx=p[:,0,None,None]+dx;yy=p[:,1,None,None]+dy
        vals=ndi.map_coordinates(smooth,[yy.ravel(),xx.ravel()],order=1).reshape(-1,*dx.shape)
        floor=np.percentile(vals,20,axis=(1,2))[:,None,None];w=np.maximum(vals-floor,0)*disk
        sw=w.sum((1,2))+1e-8
        refined.append(p+np.c_[(w*dx).sum((1,2))/sw,(w*dy).sum((1,2))/sw]);strength.append(vals.max((1,2))-floor[:,0,0])
    pts=np.concatenate(refined);strength=ndi.map_coordinates(hp,[pts[:,1],pts[:,0]],order=1);tree=cKDTree(pts)
    # Refine lattice lengths from image peaks alone before locating four-corner cells.
    for j in range(2):
        distance,ids=tree.query(pts+B[:,j]);ok=distance<.20*s
        if ok.sum()>30:B[:,j]=np.median(pts[ids[ok]]-pts[ok],axis=0)
    offsets=np.array([[0,0],B[:,0],B[:,1],B[:,0]+B[:,1]])
    distances,ids=tree.query(pts[:,None,:]+offsets[None]);ok=(distances<.22*s).all(1)
    ids=ids[ok];corners=pts[ids];pc=corners.mean(1)
    # Reject the inverted sublattice: four A columns must be brighter than the enclosed B column.
    center_dist,center_id=tree.query(pc);center_strength=strength[center_id]
    valid=(center_dist<.28*s)&(strength[ids].mean(1)>1.08*center_strength)&(strength[ids].min(1)>.15*peak_scale)&(center_strength>.04*strength[ids].mean(1))
    if not strict:
        center_peak=ndi.maximum_filter(hp,2*max(2,int(.24*s))+1)
        center_strength=ndi.map_coordinates(center_peak,[pc[:,1],pc[:,0]],order=1)
        valid=(strength[ids].mean(1)>1.08*center_strength)&(strength[ids].min(1)>.15*peak_scale)
    ids=ids[valid];corners=corners[valid];pc=pc[valid]
    local_u=((corners[:,1]-corners[:,0])+(corners[:,3]-corners[:,2]))/2
    local_v=((corners[:,2]-corners[:,0])+(corners[:,3]-corners[:,1]))/2
    local_B=np.stack([local_u,local_v],axis=-1)
    # Each rectangle is keyed by its corner peak IDs, avoiding duplicate outputs.
    _,unique=np.unique(np.sort(ids,axis=1),axis=0,return_index=True)
    pc=pc[unique];local_B=local_B[unique]
    good=(np.linalg.det(local_B)>0)&(np.linalg.cond(local_B)<2)
    return pc[good],local_B[good],B,pts,strength

def canonical_basis(B):
    B=np.array(B,float,copy=True)
    if abs(B[0,0])/np.linalg.norm(B[:,0])<abs(B[0,1])/np.linalg.norm(B[:,1]):B=B[:,::-1]
    if B[0,0]<0:B[:,0]*=-1
    if B[1,1]<0:B[:,1]*=-1
    return B

def select_parent_basis(tile,initial):
    # A two-sublattice image can have stronger diagonal sum peaks than fundamental difference peaks.
    # Resolve this sqrt(2) ambiguity using occupied bright-corner / dim-center cells in raw pixels.
    transforms=[np.eye(2),np.array([[1,1],[-1,1]]),np.array([[1,1],[-1,1]])*.5,
                np.eye(2)*2,np.eye(2)*.5]
    choices=[]
    for transform in transforms:
        candidate=canonical_basis(initial@transform)
        if np.min(np.linalg.norm(candidate,axis=0))<6:continue
        pc,local,B,peaks,strength=locate_cells(tile,candidate)
        score=len(pc)/max(abs(np.linalg.det(B)),1)**.5
        choices.append((score,pc,local,B,peaks,strength))
    if not choices:raise RuntimeError('No usable image-only lattice candidate')
    best=max(choices,key=lambda item:item[0])
    return best[1:]

def sample_patches(im,centers,bases):
    if np.ndim(bases)==2:bases=np.broadcast_to(bases,(len(centers),2,2))
    delta=np.einsum('hwj,nij->nhwi',np.stack([U,V],-1),bases)
    co=centers[:,None,None,:]+delta
    return ndi.map_coordinates(im,[co[...,1].ravel(),co[...,0].ravel()],order=1,mode='constant',cval=np.nan).reshape(-1,SIZE,SIZE)
#@title 5. Synthetic A/B sublattices, half-order and diagonal quarter-order modes
MODE_NAMES=['half_u','half_v','checker','quarter_plus_cos','quarter_plus_sin','quarter_minus_cos','quarter_minus_sin']
Q_NOMINAL=np.array([[.25,.25],[-.25,.25]],float)
def cell_grid(n,half=False):
    a=np.arange(n)-(n-1)/2
    y,x=np.meshgrid(a,a,indexing='ij');return np.c_[x.ravel(),y.ravel()]
B_GRID=cell_grid(9);A_GRID=cell_grid(10)
B_RENDER=cell_grid(11);A_RENDER=cell_grid(12)
B_IDS=np.flatnonzero((abs(B_RENDER)<=4).all(1));A_IDS=np.flatnonzero((abs(A_RENDER)<=4.5).all(1))
def design(points,site='B',q=None):
    q=Q_NOMINAL if q is None else np.asarray(q)
    indices=points+(.5 if site=='A' else 0.)
    x,y=indices.T
    phase=2*np.pi*indices@q.T
    return np.c_[np.ones(len(points)),points, np.cos(np.pi*x),np.cos(np.pi*y),np.cos(np.pi*(x+y)),
                 np.cos(phase[:,0]),np.sin(phase[:,0]),np.cos(phase[:,1]),np.sin(phase[:,1])]
DESIGN_B=design(B_GRID);DESIGN_A=design(A_GRID,'A')
PINV_B=np.linalg.pinv(DESIGN_B);PINV_A=np.linalg.pinv(DESIGN_A)
assert np.linalg.matrix_rank(DESIGN_B)==np.linalg.matrix_rank(DESIGN_A)==10
TARGET_NAMES=['local_Pu','local_Pv','uniform_Pu','uniform_Pv']
TARGET_NAMES += [f'P_{m}_{c}' for m in MODE_NAMES for c in ['u','v']]
TARGET_NAMES += [f'{site}_{m}_{c}' for site in ['A','B'] for m in MODE_NAMES for c in ['u','v']]
assert len(TARGET_NAMES)==46
TARGET_GROUPS={'local':slice(0,2),'P_uniform':slice(2,4),'P_order':slice(4,18),'A_order':slice(18,32),'B_order':slice(32,46)}
# The four A corners of each of the 81 labelled B cells, in the render grid.
CORNER_IDS=np.array([[int(np.argmin(np.linalg.norm(A_RENDER-(p+d),axis=1))) for d in [(-.5,-.5),(.5,-.5),(-.5,.5),(.5,.5)]] for p in B_GRID])
MID_B=int(np.flatnonzero((B_GRID==0).all(1))[0]);MID_CORNERS=CORNER_IDS[MID_B]

def render_columns(side,points,amplitude,sx,sy):
    radius=int(math.ceil(4*max(sx,sy)));dy,dx=np.mgrid[-radius:radius+1,-radius:radius+1]
    ix=np.floor(points[:,0]).astype(int)[:,None,None]+dx;iy=np.floor(points[:,1]).astype(int)[:,None,None]+dy
    z=amplitude[:,None,None]*np.exp(-.5*((ix-points[:,0,None,None])**2/sx**2+(iy-points[:,1,None,None])**2/sy**2))
    valid=(ix>=0)&(ix<side)&(iy>=0)&(iy<side);im=np.zeros((side,side),np.float32)
    np.add.at(im,(iy[valid],ix[valid]),z[valid]);return im

def synthetic_sample(seed,stress=False):
    rng=np.random.default_rng(int(seed));cal=CALIBRATION[rng.integers(len(CALIBRATION))]
    factor=np.exp(rng.uniform(-np.log(LATTICE_RANGE_FACTOR),np.log(LATTICE_RANGE_FACTOR)))
    lengths=np.array(cal['spacing_px'])*factor*rng.uniform(.97,1.03,2)
    angle=rng.uniform(-np.pi,np.pi);R=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    native=R@np.diag(lengths)
    q=Q_NOMINAL+rng.uniform(-QUARTER_Q_JITTER,QUARTER_Q_JITTER,(2,2))
    ca=np.zeros((10,2));cb=np.zeros((10,2));kind=int(rng.integers(8))
    if kind!=7 and rng.random()<.85:
        t=rng.uniform(-np.pi,np.pi);cb[0]=-rng.uniform(.015,.17)*np.array([np.cos(t),np.sin(t)])
    choices=[] if kind in [0,7] else [kind-1] if kind in [1,2,3,4,5] else list(rng.choice(5,size=2,replace=False))
    for m in choices:
        t=rng.uniform(-np.pi,np.pi);vector=rng.uniform(.012,.11)*np.array([np.cos(t),np.sin(t)])
        site=int(rng.integers(4)) # A only, B only, counter-moving, independent mixed
        va=vector if site in [0,2,3] else vector*0
        vb=vector if site==1 else -vector*rng.uniform(.4,1.0) if site==2 else rng.normal(0,.04,2) if site==3 else vector*0
        if m<3:ca[3+m]+=va;cb[3+m]+=vb
        else:
            phase=rng.uniform(-np.pi,np.pi);k=6+2*(m-3)
            ca[k:k+2]+=np.array([np.cos(phase),np.sin(phase)])[:,None]*va
            phase_b=rng.uniform(-np.pi,np.pi) if site==3 else phase
            cb[k:k+2]+=np.array([np.cos(phase_b),np.sin(phase_b)])[:,None]*vb
    da=design(A_RENDER,'A',q)@ca;db=design(B_RENDER,'B',q)@cb
    largest=max(np.linalg.norm(da,axis=1).max(),np.linalg.norm(db,axis=1).max())
    if largest>.22:da*=.22/largest;db*=.22/largest
    wall=rng.random()<(.2 if not stress else .5)
    if wall:
        t=rng.uniform(-np.pi,np.pi);normal=np.array([np.cos(t),np.sin(t)]);pos=rng.uniform(-2,2);width=rng.uniform(.5,1.6)
        va=rng.normal(0,.015,2);vb=rng.normal(0,.025,2)
        da+=np.tanh((A_RENDER@normal-pos)/width)[:,None]*va
        db+=np.tanh((B_RENDER@normal-pos)/width)[:,None]*vb
    shear=rng.uniform(-.025,.025);affine=np.array([[rng.uniform(.98,1.02),shear],[0,rng.uniform(.98,1.02)]])
    a=(A_RENDER+da)@affine.T+rng.normal(0,.002,A_RENDER.shape)
    b=(B_RENDER+db)@affine.T+rng.normal(0,.002,B_RENDER.shape)
    # Smooth common distortion acts on rendered coordinates and exact geometry labels.
    scan_amp=rng.uniform(0,.008 if not stress else .02);scan_phase=rng.uniform(0,2*np.pi)
    a[:,0]+=scan_amp*np.sin(.8*a[:,1]+scan_phase);b[:,0]+=scan_amp*np.sin(.8*b[:,1]+scan_phase)
    native_delta=np.stack([U,V],-1)@native.T
    side=int(math.ceil(2*abs(native_delta).max()))+int(math.ceil(2*max(lengths)))+20
    origin=np.full(2,(side-1)/2);ap=a@native.T+origin;bp=b@native.T+origin
    corners=ap[MID_CORNERS];center=corners.mean(0)
    basis=native@affine # Shared parent frame preserves alternating A-cell shapes.
    # Mimic small errors in image-only center/basis estimation; labels use this same frame.
    residual=rng.uniform(-.025,.025);rot=np.array([[np.cos(residual),-np.sin(residual)],[np.sin(residual),np.cos(residual)]])
    basis=basis@rot@np.diag(rng.uniform(.99,1.01,2));center=center+basis@rng.uniform(-.025,.025,2)
    inv=np.linalg.inv(basis)
    aa=(ap-center)@inv.T;bb=(bp-center)@inv.T
    true_P=aa[CORNER_IDS].mean(1)-bb[B_IDS]
    pc=PINV_B@true_P;ac=PINV_A@(aa[A_IDS]-A_GRID);bc=PINV_B@(bb[B_IDS]-B_GRID)
    target=np.r_[true_P[MID_B],pc[0],pc[3:].ravel(),ac[3:].ravel(),bc[3:].ravel()]*PPC
    # Strong A-site alternation changes the local registration basis; cover its
    # actual sampling footprint rather than assuming the undistorted frame.
    footprint=np.stack([U,V],-1)@basis.T+(center-origin)
    needed=int(math.ceil(2*abs(footprint).max()))+20
    if needed>side:
        shift_canvas=(needed-side)/2;side=needed;ap+=shift_canvas;bp+=shift_canvas;center+=shift_canvas
    sigma=rng.uniform(.065,.14)*np.mean(lengths)*(1.3 if stress else 1)
    sx=sigma*rng.uniform(.85,1.15);sy=sigma*rng.uniform(.85,1.15)
    ampA=rng.uniform(.9,1.3)*rng.uniform(.88,1.12,len(ap));ampB=rng.uniform(.35,.8)*rng.uniform(.85,1.15,len(bp))
    # Contrast ordering is independent of displacement ordering.
    qa=rng.choice([.25,.5]);contrast_q=np.array([qa,qa*rng.choice([-1,0,1])])
    phase=rng.uniform(-np.pi,np.pi)
    ampA*=1+rng.uniform(-.12,.12)*np.cos(2*np.pi*A_RENDER@contrast_q+phase)
    ampB*=1+rng.uniform(-.2,.2)*np.cos(2*np.pi*B_RENDER@contrast_q+phase)
    image=render_columns(side,ap,ampA,sx,sy)+render_columns(side,bp,ampB,sx,sy)
    yy,xx=np.mgrid[:side,:side];image+=rng.uniform(.02,.15)+rng.uniform(-.04,.04)*(xx/side-.5)+rng.uniform(-.04,.04)*(yy/side-.5)
    dose=np.exp(rng.uniform(np.log(30 if stress else 100),np.log(200 if stress else 3000)))
    image=rng.poisson(np.maximum(image,0)*dose).astype(np.float32)/dose
    noise=rng.uniform(.01,.055)*(1.5 if stress else 1)
    image+=rng.normal(0,noise,image.shape).astype(np.float32)+rng.normal(0,.2*noise,(side,1)).astype(np.float32)
    patch=sample_patches(image,center[None],basis)[0]
    if not np.isfinite(patch).all():raise RuntimeError('Synthetic support outside canvas')
    return patch.astype(np.float16),target.astype(np.float32),basis.astype(np.float32),np.r_[cal['pixel_pm_xy'],factor,noise,dose,float(wall),kind,q.ravel()].astype(np.float32),(true_P*PPC).astype(np.float32)


class ShapeBank(nn.Module):
    def __init__(self,extended=True):
        super().__init__();self.extended=extended
        self.log_sigma=nn.Parameter(torch.tensor([.8,1.25,1.8]).log())
        self.raw_aspect=nn.Parameter(torch.zeros(3));self.raw_spacing=nn.Parameter(torch.zeros(2))
        self.raw_offset=nn.Parameter(torch.zeros(2));self.raw_angle=nn.Parameter(torch.tensor(0.))
        self.raw_q=nn.Parameter(torch.zeros(2,2),requires_grad=extended)
        self.register_buffer('axis',torch.arange(SIZE,dtype=torch.float32)-(SIZE-1)/2)
        self.register_buffer('quarter_q',torch.tensor(Q_NOMINAL,dtype=torch.float32))
        self.last_names=[]
    def kernels(self):
        spacing=PPC*(1+.08*torch.tanh(self.raw_spacing));offset=.6*torch.tanh(self.raw_offset)
        sig=self.log_sigma.exp().clamp(.5,2.8);asp=torch.exp(.3*torch.tanh(self.raw_aspect))
        q=self.quarter_q+.03*torch.tanh(self.raw_q)
        kernels=[];names=[];device=self.axis.device
        def geometry(n,s):
            atom=torch.arange(n,dtype=torch.float32,device=device)-(n-1)/2
            yy,xx=torch.meshgrid(atom,atom,indexing='ij')
            dx=(self.axis[:,None]-(atom*spacing[0]+offset[0])[None,:])/sig[s]
            dy=(self.axis[:,None]-(atom*spacing[1]+offset[1])[None,:])/(sig[s]*asp[s])
            gx=torch.exp(-.5*dx.square());gy=torch.exp(-.5*dy.square())
            return xx,yy,(gx,dx*gx,(dx.square()-1)*gx),(gy,dy*gy,(dy.square()-1)*gy)
        def make(weight,gx,gy,profile):
            if profile=='g':return gy[0]@weight@gx[0].T
            if profile=='dx':return gy[0]@weight@gx[1].T
            if profile=='dy':return gy[1]@weight@gx[0].T
            if profile=='log':return gy[0]@weight@gx[2].T+gy[2]@weight@gx[0].T
            return gy[1]@weight@gx[1].T
        # Original local families; 5 B cells / 6 A columns along each direction.
        for s in range(3):
            x,y,gx,gy=geometry(5,s)
            weights=[torch.ones_like(x),torch.cos(np.pi*x),torch.cos(np.pi*y),torch.cos(np.pi*(x+y))]
            for m,w in enumerate(weights):
                for profile in ['g','dx','dy','log','dxy']:
                    kernels.append(make(w,gx,gy,profile));names.append(f'B_local_s{s}_mode{m}_{profile}')
        for s in range(3):
            x,y,gx,gy=geometry(6,s)
            for m,w in enumerate([torch.ones_like(x),x/2.5,y/2.5]):
                for profile in ['g','dx','dy']:
                    kernels.append(make(w,gx,gy,profile));names.append(f'A_registration_s{s}_weight{m}_{profile}')
        if self.extended:
            for s in range(3):
                x,y,gx,gy=geometry(10,s);ix=x+.5;iy=y+.5
                for m,w in enumerate([torch.cos(np.pi*ix),torch.cos(np.pi*iy),torch.cos(np.pi*(ix+iy))]):
                    for profile in ['dx','dy']:
                        kernels.append(make(w,gx,gy,profile));names.append(f'A_half_s{s}_mode{m}_{profile}')
            for s in range(3):
                for mode in range(2):
                    for phase in range(2):
                        for site,n in [('A',10),('B',9)]:
                            x,y,gx,gy=geometry(n,s);offset_index=.5 if site=='A' else 0.
                            phi=2*np.pi*((x+offset_index)*q[mode,0]+(y+offset_index)*q[mode,1])
                            w=torch.cos(phi) if phase==0 else torch.sin(phi)
                            for profile in ['dx','dy']:
                                kernels.append(make(w,gx,gy,profile));names.append(f'{site}_quarter{mode}_phase{phase}_s{s}_{profile}')
        k=torch.stack(kernels);angle=.10*torch.tanh(self.raw_angle);c,s=torch.cos(angle),torch.sin(angle)
        zero=angle*0;affine=torch.stack([torch.stack([c,-s,zero]),torch.stack([s,c,zero])])
        grid=F.affine_grid(affine[None].expand(len(k),-1,-1),(len(k),1,SIZE,SIZE),align_corners=False)
        k=F.grid_sample(k[:,None],grid,align_corners=False,padding_mode='zeros')[:,0]
        k=k.flatten(1);k=k-k.mean(1,keepdim=True);k=k/torch.linalg.vector_norm(k,dim=1,keepdim=True).clamp_min(1e-8)
        self.last_names=names
        assert len(k)==(153 if self.extended else 87)
        return k
    def forward(self,x,kernels=None):
        x=x.flatten(1);x=(x-x.mean(1,keepdim=True))/(x.std(1,keepdim=True,correction=0)+1e-6)
        return F.linear(x,self.kernels() if kernels is None else kernels)/10.
    def settings(self):
        return {'sigma_px':self.log_sigma.detach().exp().clamp(.5,2.8).cpu().tolist(),
                'aspect':torch.exp(.3*torch.tanh(self.raw_aspect.detach())).cpu().tolist(),
                'spacing_px':(PPC*(1+.08*torch.tanh(self.raw_spacing.detach()))).cpu().tolist(),
                'offset_px':(.6*torch.tanh(self.raw_offset.detach())).cpu().tolist(),
                'kernel_rotation_degrees':float(.10*torch.tanh(self.raw_angle.detach()).cpu()*180/np.pi),
                'quarter_q':(self.quarter_q+.03*torch.tanh(self.raw_q.detach())).cpu().tolist()}

class ShapeNet(nn.Module):
    def __init__(self,extended=True):
        super().__init__();self.bank=ShapeBank(extended)
        self.decoder=nn.Sequential(nn.Linear(153 if extended else 87,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,46))
    def forward(self,x,kernels=None):return self.decoder(self.bank(x,kernels))