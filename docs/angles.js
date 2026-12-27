// 關節角度：從播放核心算出的骨架姿勢（ps.qw＝各關節相對站姿轉了多少、ps.P＝關節位置、ps.board＝板子）算出
// 髖、膝、踝、腰的角度。網頁和核對程式共用這一支。
// 這些角度是「模型骨架」的角度，不是感測器量的；0°＝GNM 的直立站姿。只適用左腳在前的資料（標準模型就是）。
// 做法：相對旋轉 R＝父關節⁻¹·子關節，拆成 R＝Rx(a)·Rz(b)·Ry(c)：a＝前後彎、b＝左右開、c＝繞骨頭長軸轉。
// 站姿座標：+X＝人的左邊、+Y＝頭頂、+Z＝臉朝的方向。
(function(G){
'use strict';
const DEG=180/Math.PI;
const R3=new Float64Array(3);
// 父關節⁻¹·子關節 → [a,b,c]（度）
function cardan(q,pi,ci,o){
  const ax=-q[pi],ay=-q[pi+1],az=-q[pi+2],aw=q[pi+3],bx=q[ci],by=q[ci+1],bz=q[ci+2],bw=q[ci+3];
  const x=aw*bx+ax*bw+ay*bz-az*by,y=aw*by-ax*bz+ay*bw+az*bx,z=aw*bz+ax*by-ay*bx+az*bw,w=aw*bw-ax*bx-ay*by-az*bz;
  o[0]=Math.atan2(2*(y*z+x*w),1-2*(x*x+z*z))*DEG;
  o[1]=-Math.asin(Math.max(-1,Math.min(1,2*(x*y-z*w))))*DEG;
  o[2]=Math.atan2(2*(x*z+y*w),1-2*(y*y+z*z))*DEG;
  return o;
}
function index(names){const J=n=>names.indexOf(n);
  return {pel:J('hips'),ch:J('spine_3'),hipL:J('left_leg'),kneeL:J('left_knee'),footL:J('left_foot'),
          hipR:J('right_leg'),kneeR:J('right_knee'),footR:J('right_foot'),shL:J('left_arm'),shR:J('right_arm')};}
// o：算好的數字（角度＝度、位置＝公分）。F＝前腳（左腳）、B＝後腳（右腳）
function compute(ps,ix,o){
  o=o||{};const q=ps.qw,P=ps.P,b=ps.board;
  // 板子的三個軸（跟拍座標）：bx＝長軸（指向前腳）、by＝橫軸（指向腳跟側）、bz＝法線（指向身體）
  const x=b[0],y=b[1],z=b[2],w=b[3];
  const bxx=1-2*(y*y+z*z),bxy=2*(x*y+z*w),bxz=2*(x*z-y*w);
  const byx=2*(x*y-z*w),byy=1-2*(x*x+z*z),byz=2*(y*z+x*w);
  const bzx=2*(x*z+y*w),bzy=2*(y*z-x*w),bzz=1-2*(x*x+y*y);
  o.tilt=Math.atan2(Math.abs(byy),Math.abs(bzy))*DEG;                    // 立刃角
  // 髖：骨盆 → 大腿。彎曲＝大腿往前抬；外展＝大腿往外開；外旋＝大腿繞長軸往外轉（膝蓋朝外）
  cardan(q,4*ix.pel,4*ix.hipL,R3);o.hipF=-R3[0];o.abdF=R3[1];o.rotF=R3[2];
  cardan(q,4*ix.pel,4*ix.hipR,R3);o.hipB=-R3[0];o.abdB=-R3[1];o.rotB=-R3[2];
  // 膝：大腿 → 小腿。彎曲為正
  cardan(q,4*ix.hipL,4*ix.kneeL,R3);o.kneeF=R3[0];
  cardan(q,4*ix.hipR,4*ix.kneeR,R3);o.kneeB=R3[0];
  // 踝：小腿 → 腳掌。背屈（小腿往腳尖倒）為正
  cardan(q,4*ix.kneeL,4*ix.footL,R3);o.ankF=-R3[0];
  cardan(q,4*ix.kneeR,4*ix.footR,R3);o.ankB=-R3[0];
  // 腰：骨盆 → 胸廓（spine_3，三節脊椎加起來）。前彎為正；側彎正＝上身往右倒；扭轉正＝胸口比骨盆更朝板頭
  cardan(q,4*ix.pel,4*ix.ch,R3);o.trFlex=R3[0];o.trSide=R3[1];o.trRot=R3[2];
  // 肩線、髖線對板子長軸的水平夾角（和頁面原本的肩線算法一樣；正＝朝行進方向打開）
  let sx=P[3*ix.shL]-P[3*ix.shR],sz=P[3*ix.shL+2]-P[3*ix.shR+2];
  o.shLine=Math.atan2(bxz*sx-bxx*sz,bxx*sx+bxz*sz)*DEG;
  sx=P[3*ix.hipL]-P[3*ix.hipR];sz=P[3*ix.hipL+2]-P[3*ix.hipR+2];
  o.hipLine=Math.atan2(bxz*sx-bxx*sz,bxx*sx+bxz*sz)*DEG;
  // 骨盆相對兩腳踝中點的位置，用板子的座標講（公分）：往前腳、往腳尖側（＝−by）、離板面
  const hx=P[3*ix.pel]-(P[3*ix.footL]+P[3*ix.footR])/2,hy=P[3*ix.pel+1]-(P[3*ix.footL+1]+P[3*ix.footR+1])/2,hz=P[3*ix.pel+2]-(P[3*ix.footL+2]+P[3*ix.footR+2])/2;
  o.pelFore=(hx*bxx+hy*bxy+hz*bxz)*100;o.pelToe=-(hx*byx+hy*byy+hz*byz)*100;o.pelH=(hx*bzx+hy*bzy+hz*bzz)*100;
  return o;
}
G.GNMAngles={index,compute,cardan};
})(typeof window!=='undefined'?window:globalThis);
