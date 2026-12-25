// 用網頁的播放核心算頂點，和官方前向（Python 匯出的參考頂點）逐點比。
import fs from 'node:fs';
import vm from 'node:vm';
// 用法：node 程式/核對.mjs [網頁資料夾，預設 docs/] [參考頂點資料夾，預設 測試/網頁核對_docs/（匯出時寫的）]
import {pathToFileURL} from 'node:url';
import path from 'node:path';
const dirUrl=p=>pathToFileURL(path.resolve(p)+path.sep);
const web=process.argv[2]?dirUrl(process.argv[2]):new URL('../docs/',import.meta.url);
const refDir=process.argv[3]?dirUrl(process.argv[3]):new URL('../測試/網頁核對_docs/',import.meta.url);
globalThis.window=globalThis;
for(const f of ['data_meta.js','data_anim.js','data_mesh.js','core.js'])vm.runInThisContext(fs.readFileSync(new URL(f,web),'utf8'),{filename:f});
const idx=JSON.parse(fs.readFileSync(new URL('ref_index.json',refDir),'utf8'));
const buf=fs.readFileSync(new URL('ref_vertices.f32',refDir));
const ref=new Float32Array(buf.buffer,buf.byteOffset,buf.byteLength/4);
const D=await GNMCore.decode(D_META,D_ANIM,D_MESH);
const V=D.V,ps=GNMCore.newPose(D);let worst=0,sum=0,cnt=0,worstAt=-1;const per=[];
let lastSeg=-1,bind=null;
idx.frames.forEach((gi,n)=>{
  const si=D.meta.segs.findIndex(s=>gi>=s.off&&gi<s.off+s.n);
  if(si!==lastSeg){bind=GNMCore.shapeFor(D,si);lastSeg=si;}
  GNMCore.evalPose(D,si,gi,0,ps);
  const out=GNMCore.skinCPU(D,si,ps,bind);
  let mx=0,s=0;
  for(let v=0;v<V;v++){const e=Math.hypot(out[3*v]-ref[(n*V+v)*3],out[3*v+1]-ref[(n*V+v)*3+1],out[3*v+2]-ref[(n*V+v)*3+2])*1000;if(e>mx)mx=e;s+=e;}
  per.push([gi,si,+mx.toFixed(2),+(s/V).toFixed(3)]);
  if(mx>worst){worst=mx;worstAt=gi;}sum+=s;cnt+=V;
});
console.log('比對',idx.frames.length,'格 ×',V,'點');
console.log('最大誤差 mm',worst.toFixed(2),'（流水號',worstAt,'）  平均誤差 mm',(sum/cnt).toFixed(3));
console.log('各格 [流水號,段,最大,平均]：',JSON.stringify(per.slice(0,12)),'…');
// 三角形索引、權重的基本檢查
let bad=0;for(let i=0;i<D.tri.length;i++)if(D.tri[i]>=V)bad++;
let ws=0;for(let v=0;v<V;v++){const s=D.skinWeight[4*v]+D.skinWeight[4*v+1]+D.skinWeight[4*v+2]+D.skinWeight[4*v+3];ws=Math.max(ws,Math.abs(s-1));}
console.log('三角形索引超出範圍',bad,'；權重總和離 1 最遠',ws.toExponential(2));
