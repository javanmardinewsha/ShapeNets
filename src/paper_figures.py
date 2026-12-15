"""Publication figures from numerical predictions and documented class-validity masks."""
from pathlib import Path
import json,string
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch,Polygon
COLORS=['#171426','#318ed0','#2ca467','#efc342']
CLASS_CMAP=ListedColormap(COLORS)
def style():
    plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6})
def save(fig,out,stem):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    for fmt in ['svg','png','pdf']:fig.savefig(out/f'{stem}.{fmt}',dpi=360,metadata={'Date':None} if fmt in ['svg','pdf'] else None)
    plt.close(fig)
def badge(ax,text):ax.text(-.01,1.035,text,transform=ax.transAxes,fontsize=10,weight='bold',va='bottom')
def particle_figures(repo,out=None):
    style();repo=Path(repo);out=Path(out) if out else repo/'paper_figures';data=repo/'outputs/particles'
    z=np.load(data/'cssas_0146_masked.npz');cal=json.loads((data/'calibration.json').read_text())['0146']
    fig,axes=plt.subplots(2,4,figsize=(180/25.4,111/25.4));fig.subplots_adjust(left=.025,right=.985,top=.90,bottom=.12,wspace=.16,hspace=.33)
    for i,(ax,key,label,cmap,lo,hi) in enumerate(zip(axes.flat,
        ['image','classes','length_nm','width_nm','aspect_ratio','square_angle_deg','rectangle_angle_deg','bank'],
        ['Intensity','Particle class','Length (nm)','Width (nm)','Length / width','Square axis (°)','Rectangle axis (°)','Analytical bank'],
        ['gray',CLASS_CMAP,'viridis','viridis','viridis','twilight_shifted','twilight_shifted',None],
        [0,0,0,0,.5,0,0,0],[1,3,16,16,2.5,90,180,1])):
        badge(ax,string.ascii_lowercase[i]);ax.text(.5,1.12,label,ha='center',transform=ax.transAxes,fontsize=8)
        ax.set(xticks=[],yticks=[]);ax.set_facecolor('#e5e5e3')
        if key=='bank':
            ax.axis('off');bank=np.load(data/'filter_arrays.npz')['trained'];limit=abs(bank).max()
            for j,k in enumerate(bank):
                small=ax.inset_axes([.01+(j%4)*.25,.68-(j//4)*.32,.24,.30]);small.imshow(k[0] if k.ndim==3 else k,cmap='RdBu_r',vmin=-limit,vmax=limit);small.axis('off')
        else:
            cmap=plt.get_cmap(cmap).copy() if isinstance(cmap,str) else cmap;cmap.set_bad('#e5e5e3')
            m=ax.imshow(z[key],cmap=cmap,vmin=lo,vmax=hi,interpolation='nearest')
            if key not in ['image','classes']:
                cb=fig.colorbar(m,ax=ax,orientation='horizontal',fraction=.044,pad=.025,ticks=[lo,(lo+hi)/2,hi]);cb.ax.tick_params(labelsize=6,length=1,pad=1);cb.outline.set_linewidth(.4)
            if key=='image':
                bar=20/cal['prepared_pitch_nm'][0];ax.plot([25,25+bar],[478,478],color='white',lw=2.5);ax.text(25,462,'20 nm',fontsize=7,color='white')
        for sp in ax.spines.values():sp.set_visible(False)
    fig.legend(handles=[Patch(color=c,label=s) for c,s in zip(COLORS,['Background','Round','Square','Rectangle'])],loc='lower left',bbox_to_anchor=(.014,.006),frameon=False,ncol=4,fontsize=7)
    fig.text(.985,.037,'Gray: geometry outside the relevant predicted class',ha='right',fontsize=7)
    save(fig,out,'Figure_06_particle_geometry')
    fig=plt.figure(figsize=(180/25.4,85/25.4));grid=fig.add_gridspec(2,3,left=.025,right=.985,top=.91,bottom=.17,wspace=.35,hspace=.57,width_ratios=[1.1,1,1])
    for row in range(2):
        z=np.load(data/f'transition_{row+1}.npz');v=z['values'];images=z['images'];indices=np.linspace(0,len(v)-1,6,dtype=int)
        ax=fig.add_subplot(grid[row,0]);ax.axis('off');badge(ax,'ad'[row])
        for j,index in enumerate(indices):
            small=ax.inset_axes([j%3/3,(1-j//3)/2,.31,.47]);small.imshow(images[index],cmap='gray',vmin=0,vmax=1);small.axis('off');small.text(.02,.04,str(index),color='white',fontsize=6,transform=small.transAxes)
        ax=fig.add_subplot(grid[row,1]);badge(ax,'be'[row]);x=np.arange(len(v))
        for j,color in enumerate(COLORS):ax.plot(x,v[:,j],color=color,lw=1.2)
        ax.set(xlim=(0,len(v)-1),ylim=(0,1),xlabel='Frame',ylabel='Mean class score',yticks=[0,.5,1]);ax.tick_params(length=2,pad=1)
        ax=fig.add_subplot(grid[row,2]);badge(ax,'cf'[row]);ax.plot(x,v[:,4]/np.maximum(v[:,5],1e-6),color='#215d84',lw=1.3,label='Predicted');ax.plot(x,v[:,8],color='#445565',lw=1.1,ls='--',label='Known target')
        ax.set(xlim=(0,len(v)-1),ylim=(.7,2.6),xlabel='Frame',ylabel='Length / width',yticks=[1,1.5,2,2.5]);ax.tick_params(length=2,pad=1)
    fig.legend(handles=[Patch(color=c,label=s) for c,s in zip(COLORS,['Background','Round','Square','Rectangle'])],loc='lower left',bbox_to_anchor=(.017,.005),ncol=4,frameon=False,fontsize=7)
    fig.legend(*ax.get_legend_handles_labels(),loc='lower right',bbox_to_anchor=(.99,.005),ncol=2,frameon=False,fontsize=7)
    save(fig,out,'Figure_07_particle_transitions')
    return out

def pzt_figure(repo,out=None):
    # The portable notebook regenerates selected numerical outputs before plotting.
    style();repo=Path(repo);out=Path(out) if out else repo/'paper_figures'
    fig,axes=plt.subplots(2,6,figsize=(180/25.4,84/25.4));fig.subplots_adjust(left=.025,right=.985,bottom=.19,top=.91,wspace=.16,hspace=.24)
    classes=ListedColormap(['#e5e5e3','#18786d','#df9c30'])
    for row,(review_id,alias) in enumerate([('R0023','Field A'),('A0569','Field B')]):
        z=np.load(repo/f'outputs/pzt/{review_id}.npz');r=json.loads((repo/f'outputs/pzt/{review_id}.json').read_text())
        image=z['image'];prediction=z['probabilities'].argmax(0);xe,ye=z['x_edges'],z['y_edges'];grid=z['domain_grid']
        maps={k:np.full(grid.shape,np.nan) for k in ['angle','width','delta']};dominant=max(r['domains'],key=lambda d:d['area_px2'])['angle_deg']
        for tile in r['tiles']:
            ix=np.searchsorted(xe,tile['x'],side='right')-1;iy=np.searchsorted(ye,tile['y'],side='right')-1
            maps['angle'][iy,ix]=tile['angle_deg'];maps['width'][iy,ix]=tile['width_nm'] if tile['width_nm'] is not None else np.nan;maps['delta'][iy,ix]=abs((tile['angle_deg']-dominant+90)%180-90)
        for col,ax in enumerate(axes[row]):
            ax.set_facecolor('#e5e5e3');ax.set(xticks=[],yticks=[],xlim=(0,image.shape[1]),ylim=(0,image.shape[0]),aspect='equal');badge(ax,chr(97+row*6+col))
            if col in [0,5]:ax.imshow(image,origin='lower',cmap='gray',vmin=np.percentile(image,1),vmax=np.percentile(image,99),extent=(0,image.shape[1],0,image.shape[0]))
            if col==1:ax.imshow(prediction,origin='lower',cmap=classes,vmin=0,vmax=2,extent=(0,image.shape[1],0,image.shape[0]),interpolation='nearest')
            if col in [2,3,4]:
                key,cmap,limits=[('angle','twilight_shifted',(0,180)),('width','viridis',(0,250)),('delta','magma',(0,90))][col-2];m=ax.pcolormesh(xe,ye,maps[key],cmap=cmap,vmin=limits[0],vmax=limits[1],shading='flat',rasterized=True)
                if row==1:
                    cax=fig.add_axes([ax.get_position().x0,.13,ax.get_position().width,.015]);cb=fig.colorbar(m,cax=cax,orientation='horizontal',ticks=[limits[0],limits[1]]);cb.ax.tick_params(labelsize=6,length=1,pad=1)
            if col==0:
                bar=500/abs(z['spacing_nm'][0]);ax.plot([.08*image.shape[1],.08*image.shape[1]+bar],[.08*image.shape[0]]*2,color='white',lw=2);ax.text(.08*image.shape[1],.12*image.shape[0],'500 nm',color='white',fontsize=6);ax.text(.02,.98,alias,va='top',color='white',weight='bold',fontsize=7,transform=ax.transAxes)
            if col==5:
                for i,item in enumerate(r['triangles']):
                    supported=item['boundary_supported'];ax.add_patch(Polygon(np.array(item['vertices_px']),closed=True,fill=False,edgecolor='#edb83d' if supported else '#e7e7e7',lw=.9,ls='-' if supported else '--'))
                    if supported:ax.text(item['center_x_px'],item['center_y_px'],str(i+1),fontsize=5.5,color='#edb83d',ha='center')
            for sp in ax.spines.values():sp.set_visible(False)
    for ax,label in zip(axes[0],['Amplitude','Network class','Stripe axis (°)','Band width (nm)','Axis separation (°)','Triangle proposals']):ax.text(.5,1.16,label,ha='center',transform=ax.transAxes,fontsize=7)
    fig.legend(handles=[Patch(color=c,label=s) for c,s in zip(['#e5e5e3','#18786d','#df9c30'],['Other contrast','Stripe','Triangle'])],loc='lower left',bbox_to_anchor=(.015,.002),ncol=3,frameon=False,fontsize=6.7)
    fig.text(.985,.037,'Gray: unresolved geometry   Solid / dashed: boundary check passed / failed',ha='right',fontsize=6.5)
    save(fig,out,'Figure_05_PZT_experimental_maps')
