import React,{useEffect,useRef,useState} from 'react';
let loader;
const load=()=>loader||(loader=import('plotly.js-dist-min').then(m=>m.default));
export default function Plot({data,layout={},height=320}){
 const ref=useRef(null);const [error,setError]=useState('');
 useEffect(()=>{let gone=false;let observer;let p;load().then(Plotly=>{if(gone||!ref.current)return;p=Plotly;
  p.react(ref.current,data,{paper_bgcolor:'transparent',plot_bgcolor:'transparent',font:{family:'Inter, system-ui, sans-serif',color:'#50627a',size:11},margin:{l:48,r:18,t:20,b:45},autosize:true,...layout},{responsive:true,displaylogo:false,modeBarButtonsToRemove:['select2d','lasso2d'],scrollZoom:true}).catch(e=>!gone&&setError(e.message));
  observer=new ResizeObserver(()=>{if(ref.current)p.Plots.resize(ref.current).catch(()=>{})});observer.observe(ref.current);
 }).catch(e=>!gone&&setError(e.message));return()=>{gone=true;observer?.disconnect()}},[data,layout]);
 useEffect(()=>{const node=ref.current;return()=>{if(node)load().then(p=>p.purge(node)).catch(()=>{})}},[]);
 return <div className="plot-holder" style={{height}}>{error?<p className="error">{error}</p>:<div ref={ref} style={{width:'100%',height:'100%'}}/>}</div>
}
