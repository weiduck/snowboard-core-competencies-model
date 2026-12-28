// 播放核心：解開資料、前向運動學、扭轉輔助關節、（核對用的）CPU 蒙皮。網頁和核對程式共用這一支。
// 座標＝定距跟拍座標：原點＝板子中心、X＝行進方向的右手邊、Y＝上、Z＝行進方向的反向。
(function(G){
'use strict';
// 資料不對（截斷、長度或 CRC 不合）就丟錯。寫成函式宣告，遊戲.html 前面那段才叫得到。
function gunzip(z){
  const bad=()=>{throw new Error('動作資料壞了，請重新開啟頁面');},end=z.length-8;
  if(end<10||z[0]!==31||z[1]!==139||z[2]!==8)bad();
  const u32=i=>(z[i]|z[i+1]<<8|z[i+2]<<16|z[i+3]<<24)>>>0,fl=z[3];
  let p=10,bb=0,bn=0,n=0;                                         // p 讀到第幾個位元組、bb／bn 還沒用的位元、n 寫了幾個
  if(fl&4)p+=2+(z[p]|z[p+1]<<8);                                  // 檔頭的選用欄位：額外資料、檔名、註解、檔頭 CRC
  for(const f of [8,16])if(fl&f){while(p<end&&z[p])p++;p++;}
  if(fl&2)p+=2;
  const size=u32(end+4);if(size>end*1032)bad();                   // deflate 最多壓 1032 倍，超過就是壞資料，不要去要那麼大的記憶體
  const out=new Uint8Array(size);
  const bits=k=>{while(bn<k){if(p>=end)bad();bb|=z[p++]<<bn;bn+=8;}const v=bb&(1<<k)-1;bb>>>=k;bn-=k;return v;};
  // 霍夫曼表：c[長度]＝那個長度有幾個碼，s＝照碼的順序排好的符號
  const table=L=>{const c=new Uint16Array(16),o=new Uint16Array(17),s=new Uint16Array(L.length);
    for(const l of L)c[l]++;c[0]=0;for(let i=1;i<16;i++)o[i+1]=o[i]+c[i];
    L.forEach((l,i)=>{if(l)s[o[l]++]=i;});return {c,s};};
  const sym=t=>{let code=0,first=0,at=0;for(let l=1;l<16;l++){code|=bits(1);const c=t.c[l];
    if(code-c<first)return t.s[at+code-first];at+=c;first=first+c<<1;code<<=1;}return bad();};
  const ORD=[16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15];
  let last=0;
  while(!last){last=bits(1);const type=bits(2);
    if(type===3)bad();
    if(type===0){                                                 // 沒壓縮的區塊：對齊到整個位元組，長度＋反相長度，後面照抄
      bb=bn=0;const len=z[p]|z[p+1]<<8,inv=z[p+2]|z[p+3]<<8;p+=4;
      if((len^inv)!==65535||p+len>end||n+len>size)bad();
      out.set(z.subarray(p,p+len),n);p+=len;n+=len;continue;}
    let lt,dt;
    if(type===1){const L=[];for(let i=0;i<288;i++)L.push(i<144?8:i<256?9:i<280?7:8);lt=table(L);dt=table(Array(30).fill(5));}
    else{const nl=bits(5)+257,nd=bits(5)+1,nc=bits(4)+4,C=Array(19).fill(0),L=[];
      for(let i=0;i<nc;i++)C[ORD[i]]=bits(3);
      const ct=table(C);
      while(L.length<nl+nd){const s=sym(ct);if(s<16){L.push(s);continue;}
        if(s===16&&!L.length)bad();
        const v=s===16?L[L.length-1]:0;for(let r=s===16?3+bits(2):s===17?3+bits(3):11+bits(7);r--;)L.push(v);}
      if(L.length>nl+nd)bad();
      lt=table(L.slice(0,nl));dt=table(L.slice(nl));}
    for(;;){const s=sym(lt);
      if(s<256){if(n>=size)bad();out[n++]=s;continue;}
      if(s===256)break;if(s>285)bad();
      let e=s<265||s===285?0:s-261>>2,len=s===285?258:s<265?s-254:(4+(s-261&3)<<e)+3;len+=bits(e);
      const d=sym(dt);if(d>29)bad();e=d<4?0:(d>>1)-1;
      const far=(d<4?d:2+(d&1)<<e)+1+bits(e);
      if(far>n||n+len>size)bad();
      while(len--){out[n]=out[n-far];n++;}}}
  let crc=-1;for(let i=0;i<n;i++){crc^=out[i];for(let k=8;k--;)crc=crc>>>1^(crc&1?0xEDB88320:0);}
  if(n!==size||(~crc>>>0)!==u32(end))bad();
  return out;
}
function b64Bytes(s){const b=atob(s),n=b.length,u=new Uint8Array(n);for(let i=0;i<n;i++)u[i]=b.charCodeAt(i);return u;}
async function unzip(z){
  try{return new Uint8Array(await new Response(new Blob([z]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());}
  catch(_){return gunzip(z);}                       // 沒有 DecompressionStream 或它丟錯：用自己寫的解壓
}
// 位元組平面 → 整數。資料排法：先依通道（每個通道沿時間連續），再把低位、高位元組分開放。
function planes16(u,off,n){const o=new Int16Array(n);for(let i=0;i<n;i++)o[i]=u[off+i]|u[off+n+i]<<8;return o;}
function planes32(u,off,n){const o=new Int32Array(n);for(let i=0;i<n;i++)o[i]=u[off+i]|u[off+n+i]<<8|u[off+2*n+i]<<16|u[off+3*n+i]<<24;return o;}
// 每段各自沿時間累加（還原差分）。a 是 C 個通道 × N 格。
function undelta(a,C,N,segs){
  for(let c=0;c<C;c++){const b=c*N;
    for(const s of segs){for(let t=s.off+1;t<s.off+s.n;t++)a[b+t]+=a[b+t-1];}}
  return a;
}
async function decode(meta,animB64,meshB64){
  const N=meta.nBody,V=meta.nV,A=meta.anim.length;
  const ua=await unzip(b64Bytes(animB64)),um=await unzip(b64Bytes(meshB64));
  const ta=meta.animToc,tm=meta.meshToc;
  const D={meta,N,V};
  D.rootq=undelta(planes16(ua,ta.rootq[0],4*N),4,N,meta.segs);
  D.rootp=undelta(planes16(ua,ta.rootp[0],3*N),3,N,meta.segs);
  D.boardq=undelta(planes16(ua,ta.boardq[0],4*N),4,N,meta.segs);
  D.loc=undelta(planes16(ua,ta.loc[0],3*A*N),3*A,N,meta.segs);
  // 體型：平均＋主成分（存成 x 全部、y 全部、z 全部）→ 轉成 xyz 交錯
  const m16=planes16(um,tm.mean[0],3*V);
  D.mean=new Float32Array(3*V);
  for(let v=0;v<V;v++)for(let c=0;c<3;c++)D.mean[3*v+c]=m16[c*V+v]/meta.meanS;
  D.comps=[];
  for(let k=0;k<meta.K;k++){const o=tm['comp'+k][0],f=new Float32Array(3*V),sc=meta.compScale[k];
    if(meta.compBytes[k]===2){const q=planes16(um,o,3*V);for(let v=0;v<V;v++)for(let c=0;c<3;c++)f[3*v+c]=q[c*V+v]/sc;}
    else{const q=new Int8Array(um.buffer,um.byteOffset+o,3*V);for(let v=0;v<V;v++)for(let c=0;c<3;c++)f[3*v+c]=q[c*V+v]/sc;}
    D.comps.push(f);}
  const d=planes32(um,tm.tri[0],3*meta.nTri);
  D.tri=new Uint16Array(3*meta.nTri);let acc=0;
  for(let i=0;i<d.length;i++){acc+=d[i];D.tri[i]=acc;}
  D.skinIndex=new Uint16Array(4*V);D.skinWeight=new Float32Array(4*V);
  for(let v=0;v<V;v++)for(let k=0;k<4;k++){D.skinIndex[4*v+k]=um[tm.widx[0]+k*V+v];D.skinWeight[4*v+k]=um[tm.wval[0]+k*V+v]/255;}
  // 每一格屬於哪一段（−1＝這格沒有人體）
  D.segOf=new Int16Array(meta.nFrames).fill(-1);
  meta.segs.forEach((s,i)=>{for(let f=s.f0;f<s.f0+s.n;f++)D.segOf[f]=i;});
  D.animSlot=new Int16Array(64).fill(-1);meta.anim.forEach((j,a)=>{D.animSlot[j]=a;});
  return D;
}
// 這一段的站姿頂點（平均＋Σ係數×主成分）
function shapeFor(D,si,out){
  const s=D.meta.segs[si],n=3*D.V;out=out||new Float32Array(n);out.set(D.mean);
  for(let k=0;k<D.meta.K;k++){const c=s.coef[k],f=D.comps[k];for(let i=0;i<n;i++)out[i]+=c*f[i];}
  return out;
}
function newPose(D){const nD=D.meta.nD;
  return {ql:new Float64Array(64*4),qw:new Float64Array(64*4),P:new Float64Array(64*3),
          bq:new Float64Array(nD*4),bp:new Float64Array(nD*3),board:new Float64Array(4)};}
function qmul(a,ai,b,bi,o,oi){const ax=a[ai],ay=a[ai+1],az=a[ai+2],aw=a[ai+3],bx=b[bi],by=b[bi+1],bz=b[bi+2],bw=b[bi+3];
  o[oi]=aw*bx+ax*bw+ay*bz-az*by;o[oi+1]=aw*by-ax*bz+ay*bw+az*bx;o[oi+2]=aw*bz+ax*by-ay*bx+az*bw;o[oi+3]=aw*bw-ax*bx-ay*by-az*bz;}
function qrot(q,qi,x,y,z,o,oi){const qx=q[qi],qy=q[qi+1],qz=q[qi+2],qw=q[qi+3];
  const tx=2*(qy*z-qz*y),ty=2*(qz*x-qx*z),tz=2*(qx*y-qy*x);
  o[oi]=x+qw*tx+(qy*tz-qz*ty);o[oi+1]=y+qw*ty+(qz*tx-qx*tz);o[oi+2]=z+qw*tz+(qx*ty-qy*tx);}
function qnorm(o,i){const l=Math.hypot(o[i],o[i+1],o[i+2],o[i+3])||1;o[i]/=l;o[i+1]/=l;o[i+2]/=l;o[i+3]/=l;}
// 讀第 gi 格（有人體的格的流水號；和下一格之間取 t 的內插，t=0 就是原格）→ 所有關節和變形關節的姿勢
const tmp=new Float64Array(8);
function evalPose(D,si,gi,t,ps){
  const m=D.meta,N=D.N,s=m.segs[si],jb=s.jb,qs=m.qs,A=m.anim;
  const g2=(t>0&&gi+1<s.off+s.n)?gi+1:gi,u=g2===gi?0:t,w0=1-u;
  const ql=ps.ql,qw=ps.qw,P=ps.P;
  // 本地旋轉：沒動的關節＝不轉
  for(let j=0;j<64;j++){ql[4*j]=ql[4*j+1]=ql[4*j+2]=0;ql[4*j+3]=1;}
  for(let a=0;a<A.length;a++){const j=A[a],b=3*a*N;let x=0,y=0,z=0,w=0;
    for(let r=0;r<2;r++){const g=r?g2:gi,wt=r?u:w0;if(!wt)continue;
      const qx=D.loc[b+g]/qs,qy=D.loc[b+N+g]/qs,qz=D.loc[b+2*N+g]/qs,qq=Math.sqrt(Math.max(0,1-qx*qx-qy*qy-qz*qz));
      x+=wt*qx;y+=wt*qy;z+=wt*qz;w+=wt*qq;}
    ql[4*j]=x;ql[4*j+1]=y;ql[4*j+2]=z;ql[4*j+3]=w;qnorm(ql,4*j);}
  // 根關節、板子
  for(let c=0;c<4;c++){qw[c]=w0*D.rootq[c*N+gi]+u*D.rootq[c*N+g2];ps.board[c]=w0*D.boardq[c*N+gi]+u*D.boardq[c*N+g2];}
  qnorm(qw,0);qnorm(ps.board,0);
  for(let c=0;c<3;c++)P[c]=(w0*D.rootp[c*N+gi]+u*D.rootp[c*N+g2])/m.posS;
  // 前向運動學
  for(let j=1;j<64;j++){const p=m.parents[j];
    qmul(qw,4*p,ql,4*j,qw,4*j);
    qrot(qw,4*p,jb[3*j]-jb[3*p],jb[3*j+1]-jb[3*p+1],jb[3*j+2]-jb[3*p+2],tmp,0);
    P[3*j]=P[3*p]+tmp[0];P[3*j+1]=P[3*p+1]+tmp[1];P[3*j+2]=P[3*p+2]+tmp[2];}
  // 變形關節：跟著控制關節；有扭轉來源的，再繞骨頭軸轉（比例 × 來源關節的扭轉角）
  const bq=ps.bq,bp=ps.bp,ax=m.boneAxis;
  for(let d=0;d<m.nD;d++){const c=m.ctrl[d],dr=m.drv[d];
    if(dr>=0){const x=ax[3*c],y=ax[3*c+1],z=ax[3*c+2];
      const th=2*Math.atan2(ql[4*dr]*x+ql[4*dr+1]*y+ql[4*dr+2]*z,ql[4*dr+3]),h=0.5*m.twScale[d]*th,sn=Math.sin(h);
      tmp[4]=x*sn;tmp[5]=y*sn;tmp[6]=z*sn;tmp[7]=Math.cos(h);
      qmul(qw,4*c,tmp,4,bq,4*d);}
    else{bq[4*d]=qw[4*c];bq[4*d+1]=qw[4*c+1];bq[4*d+2]=qw[4*c+2];bq[4*d+3]=qw[4*c+3];}
    bp[3*d]=P[3*c];bp[3*d+1]=P[3*c+1];bp[3*d+2]=P[3*c+2];}
  return ps;
}
// 核對用：在 CPU 上做線性混合蒙皮（網頁上這一步交給顯示卡）
function skinCPU(D,si,ps,bind,out){
  const m=D.meta,V=D.V,jb=m.segs[si].jb;out=out||new Float32Array(3*V);
  for(let v=0;v<V;v++){let x=0,y=0,z=0;
    for(let k=0;k<4;k++){const w=D.skinWeight[4*v+k];if(!w)continue;const d=D.skinIndex[4*v+k],c=m.ctrl[d];
      qrot(ps.bq,4*d,bind[3*v]-jb[3*c],bind[3*v+1]-jb[3*c+1],bind[3*v+2]-jb[3*c+2],tmp,0);
      x+=w*(tmp[0]+ps.bp[3*d]);y+=w*(tmp[1]+ps.bp[3*d+1]);z+=w*(tmp[2]+ps.bp[3*d+2]);}
    out[3*v]=x;out[3*v+1]=y;out[3*v+2]=z;}
  return out;
}
G.GNMCore={decode,shapeFor,newPose,evalPose,skinCPU,unzip,b64Bytes};
})(typeof window!=='undefined'?window:globalThis);
