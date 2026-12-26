import React from 'react';
import {ArrowUpRight, ArrowRight, ScanLine, Layers3, Grid2X2, Network, Database, BookOpen, Activity, Image, Ruler, Info, CheckCircle2, FileText, Download, Cpu} from 'lucide-react';

const assets='/research/';
const seg=[['Pixel accuracy',93.55],['Precision',89.23],['Recall',84.64],['Dice / F1',86.87],['IoU',76.79],['ROC-AUC',97.58]];
const tol=[['Within 5 cm',27.87],['Within 10 cm',49.66],['Within 20 cm',80.25]];
export const paperTitle='MTSFC: Multi-Task SegFormer-CNN Network for Simultaneous Pothole Localization and Depth Estimation';
const authors='Subhojit Paul, Buddhadeb Pradhan, Nilanjan Mondal, Debjeet Banerjee, Sukalyan Goswami, Arijit Ganguly and Ranodip Ghosh';
const keyMetrics=[['93.55','%','Pixel accuracy','Binary segmentation'],['86.87','%','Dice score','Pothole localisation'],['15.22','%','Depth MAPE','Lower is better'],['80.25','%','Within 20 cm','Valid pothole pixels']];
export function PaperKpis(){return <div className="paper-kpis">{keyMetrics.map(([v,u,t,d])=><article className="paper-kpi" key={t}><span>{t}</span><div>{v}<small>{u}</small></div><p>{d}</p></article>)}</div>}
function Figure({src,alt,caption,onExpand}){return <figure className="paper-figure"><button aria-label={'Expand '+alt} className="figure-open" onClick={()=>onExpand?.({name:alt,src:assets+src})}><img src={assets+src} alt={alt}/><span>View figure <ArrowUpRight size={13}/></span></button><figcaption>{caption}</figcaption></figure>}
export function Architecture(){return <div className="architecture-flow">
 <div className="flow-node input-node"><div className="flow-icon"><Image size={22}/></div><b>RGB image</b><small>352 × 352 × 3</small></div>
 <ArrowRight className="flow-arrow" size={22}/>
 <div className="flow-node encoder-node"><div className="flow-icon"><Layers3 size={22}/></div><b>SegFormer-B0</b><small>Shared hierarchical encoder</small><div className="feature-scales"><span>1/4</span><span>1/8</span><span>1/16</span><span>1/32</span></div></div>
 <ArrowRight className="flow-arrow" size={22}/>
 <div className="flow-branches"><div className="flow-node"><div className="flow-icon"><Grid2X2 size={20}/></div><div><b>All-MLP decoder</b><small>Binary mask · Softmax / argmax</small></div></div><div className="flow-node depth-node"><div className="flow-icon"><Ruler size={20}/></div><div><b>Lightweight CNN head</b><small>Dense depth · Sigmoid / upsample</small></div></div></div>
 </div>}
function Block({title,desc,children,actions}){return <section className="panel research-panel"><div className="panel-head"><div><h2>{title}</h2>{desc&&<p>{desc}</p>}</div>{actions}</div>{children}</section>}
export function Overview({go,onExpand}){
 return <div className="research-overview">
  <section className="hero">
    <div className="hero-copy"><div className="hero-tag"><span className="hero-mark"><ScanLine size={15}/></span> MTSFC RESEARCH FRAMEWORK</div>
      <h1>Road surface<br/>intelligence.</h1>
      <p>Simultaneous pothole localisation and depth estimation from a single RGB image, using a multi-task SegFormer–CNN network.</p>
      <div className="hero-actions"><button className="primary hero-primary" onClick={()=>go('analysis')}>Start inspection <ArrowRight size={18}/></button><button className="hero-link" onClick={()=>go('metrics')}>Explore results <ArrowUpRight size={16}/></button></div>
    </div>
    <div className="hero-visual"><img src={assets+'road-03.jpg'} alt="Real pothole photograph from the PothRGBD dataset, reproduced in Figure 1 of the MTSFC paper"/><div className="hero-photo-shade"/><div className="hero-photo-label"><span><span className="live-dot"/> RGB INPUT</span><small>PothRGBD · Figure 1</small></div></div>
  </section>
  <div className="research-heading"><div><h2>Model at a glance</h2><p>Reported results on the PothRGBD test set</p></div><button className="text-button" onClick={()=>go('metrics')}>Full evaluation <ArrowUpRight size={15}/></button></div>
  <PaperKpis/>
  <div className="overview-grid">
    <Block title="Model architecture" desc="One shared encoder, two task-specific prediction heads." actions={<Network size={20} className="section-icon"/>}>
     <Architecture/>
     <div className="architecture-note"><span><CheckCircle2 size={15}/> RGB-only at inference</span><span><CheckCircle2 size={15}/> Joint segmentation & depth</span></div>
     <details className="paper-details"><summary>Technical configuration</summary><div className="technical-grid"><div><span>Input resolution</span><b>352 × 352</b></div><div><span>Encoder channels</span><b>32 / 64 / 160 / 256</b></div><div><span>Depth fusion</span><b>4 × 48 → 192</b></div><div><span>Training</span><b>AdamW · 60 epochs</b></div><div><span>Segmentation loss</span><b>0.5 CE + 0.5 Dice</b></div><div><span>Multi-task objective</span><b>Lseg + 2 Ldepth</b></div></div><p className="muted">Depth supervision: valid annotated pothole pixels; Smooth L1 (β = 0.05). Valid target range: 1–120 cm.</p><Figure src="architecture.png" alt="Original MTSFC network architecture" caption="Original architecture diagram · paper Figure 2" onExpand={onExpand}/></details>
    </Block>
    <Block title="Research dataset" desc="Paired RGB, depth maps and annotations" actions={<Database size={20} className="section-icon"/>}>
     <div className="dataset-count">1,000 <span>RGB-D samples</span></div><div className="splitbar"><i style={{flex:70}}/><i style={{flex:15}}/><i style={{flex:15}}/></div>
     <div className="splitlegend"><div><i/> <b>700</b><span>Train</span></div><div><i/> <b>150</b><span>Validation</span></div><div><i/> <b>150</b><span>Test</span></div></div>
     <div className="dataset-note">Intel RealSense D415 · 640 × 480 source images</div>
     
    </Block>
  </div>
  <Block title="Qualitative results" desc="Representative outputs reproduced from the research paper, not live predictions." actions={<span className="source-label"><FileText size={14}/> Figure 3</span>}>
    <div className="qual-grid">
      {[
        ['fig3-rgb.png','RGB image','Original road photograph'],
        ['fig3-probability.png','Pothole probability','SegFormer confidence map'],
        ['fig3-mask.png','Predicted mask','Pixel-level localisation'],
        ['fig3-depth.png','Masked depth','CNN output · cm; scale in full figure']
      ].map(([src,label,desc])=><figure key={src} className="qual-item"><button onClick={()=>onExpand({name:label+' — paper Figure 3',src:assets+src})} aria-label={'Expand '+label}><img src={assets+src} alt={label}/></button><figcaption><b>{label}</b><span>{desc}</span></figcaption></figure>)}
    </div><div className="panel-foot"><small>Figure 3 · Cropped representative panels from the original paper.</small><button className="secondary small" onClick={()=>onExpand({name:'Original qualitative results — Figure 3',src:assets+'qualitative.png'})}>Full figure <ArrowUpRight size={14}/></button></div>
  </Block>
  <div className="overview-grid bottom-grid">
   <Block title="What the model estimates" desc="Interpret depth outputs in their research context."><p className="research-copy">MTSFC learns depth targets from paired RGB-D training data, but requires only RGB imagery for prediction. Values are learned camera-relative distances, not calibrated road-surface depression measurements.</p><div className="interpretation"><Info size={18}/><p>Physical pothole depth, dimensions and volume require camera calibration and a road reference surface.</p></div></Block>
   <Block title="Research paper" actions={<BookOpen size={20} className="section-icon"/>}><p className="citation-title">{paperTitle}</p><p className="citation-authors">{authors}</p><p className="muted">Institute of Engineering and Management, Kolkata<br/>University of Engineering and Management, Kolkata</p><a className="secondary paper-download" href={assets+'MTSFC-paper.pdf'} target="_blank" rel="noreferrer"><BookOpen size={16}/> Read paper <ArrowUpRight size={15}/></a></Block>
  </div>
 </div>
}
function Bars({items,kind}){return <div className={'paper-bars '+(kind||'')}>{items.map(([label,val])=><div className="paper-bar" key={label}><div><span>{label}</span><b>{val.toFixed(2)}%</b></div><div className="bar-track"><i style={{width:val+'%'}}/></div></div>)}</div>}
export function PaperPerformance({onExpand}){return <>
 <div className="research-heading"><div><h2>Reported paper results</h2><p>PothRGBD held-out test split · Tables II–III</p></div><span className="source-label"><FileText size={14}/> Paper benchmark</span></div>
 <PaperKpis/>
 <div className="performance-grid">
  <Block title="Segmentation" desc="Binary classification of pothole pixels"><Bars items={seg}/></Block>
  <Block title="Depth estimation" desc="Valid pothole pixel error tolerances"><Bars items={tol} kind="depth-bars"/><div className="paper-depth-stats"><div><span>MAPE</span><b>15.22%</b></div><div><span>Range-normalised RMSE</span><b>16.79%</b></div><div><span>Global mean difference</span><b>0.81 cm</b></div></div><p className="muted">0.81 cm is the absolute difference between global predicted and reference means, not per-pixel mean absolute error.</p></Block>
 </div>
 <Block title="Ground-truth comparison" desc="Representative depth and absolute percentage error maps from Figure 4."><Figure src="depth-comparison.png" alt="Ground-truth depth, predicted depth and absolute percentage error" caption="Source: MTSFC paper · Figure 4" onExpand={onExpand}/></Block>
 <Block title="Pothole-level mean depth estimates" desc="Selected examples from Table IV, including both close estimates and substantial errors. All values are in centimetres."><div className="data-table paper-table"><table><thead><tr><th>Sample ID</th><th>Reference (cm)</th><th>Predicted (cm)</th><th>Absolute error (cm)</th></tr></thead><tbody>{[['20250305 133633','78.76','70.88','7.88'],['20250227 165536','118.35','78.57','39.78'],['20250305 050349','90.33','58.16','32.17'],['20250305 053817','96.44','101.40','4.96']].map((row)=><tr key={row[0]}>{row.map((v,i)=><td key={i}>{v}</td>)}</tr>)}</tbody></table></div></Block>
 </>}
export function DatasetPreview(){return <Block title="PothRGBD research dataset" desc="Sample images from Figure 1 of the supplied paper. Connect the original archive to browse individual samples and run evaluation."><div className="dataset-preview">{['road-01.jpg','road-02.jpg','road-03.jpg'].map((s,i)=><figure key={s}><img src={assets+s} alt={'Example pothole road photograph '+(i+1)}/></figure>)}</div><div className="dataset-note">1,000 paired RGB-D samples · 640 × 480 source resolution · 70 / 15 / 15 split</div></Block>}
