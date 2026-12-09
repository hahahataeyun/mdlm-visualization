const $=id=>document.getElementById(id);
const {vocab,length:sentenceLength,params:[input,bias,output,offset]}=mdlmWeights;
function hiddenState(state){
 return bias.map((b,j)=>Math.tanh(state.reduce((v,w,i)=>v+input[i*(vocab.length+1)+(w??vocab.length)][j],b)));
}
function predict(state){
 const h=hiddenState(state);
 return state.map((_,i)=>{
  const logits=vocab.map((_,k)=>h.reduce((sum,a,j)=>sum+a*output[j][i*vocab.length+k],offset[i*vocab.length+k]));
  const exp=logits.map(x=>Math.exp(x-Math.max(...logits)));
  const sum=exp.reduce((a,b)=>a+b);
  return exp.map(x=>x/sum);
 });
}
// Draw each pass from its saved inputs and outputs so replay never samples again.
function drawFlow(host, frame) {
 const {state, prob, clean, losses, after, phase, selected}=frame;
 const training=Boolean(clean), reduced=window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
 const first=training?clean:state;
 const markup=[],wires=[],pulses=[];
 const text=(x,y,label,style='')=>'<text x="'+x+'" y="'+y+'" class="'+style+'">'+label+'</text>';
 function pill(x,y,width,label,kind=''){
  return '<g class="flow-pill '+kind+'"><rect x="'+(x-width/2)+'" y="'+(y-12)+'" width="'+width+'" height="24" rx="7"/>'+text(x,y+4,label)+'</g>';
 }
 function wire(x,y,endX,endY,active,delay,color){
  const mid=(x+endX)/2;
  const path='M '+x+' '+y+' C '+mid+' '+y+' '+mid+' '+endY+' '+endX+' '+endY;
  wires.push('<path stroke-width="'+(active?5:1)+'" stroke-linecap="round" d="'+path+'" stroke="'+(active?color:'#cad5cf')+'" fill="none" stroke-opacity="'+(active ? 0.24 : 0.40)+'"/>');
  if(active&&!reduced){
   const start=delay.toFixed(2)+'s';
   pulses.push('<circle r="4" fill="'+color+'" opacity="0"><set attributeName="opacity" to="1" begin="'+start+'" dur="0.66s"/><animateMotion path="'+path+'" begin="'+start+'" dur="0.66s"/></circle>');
  }
 }
 const moss='#7367aa',amber='#bc792b',blue='#328777';
 const xs=training?[60,220,390,567,736]:[76,215,390,565,730];
 const [a,b,m,c,d]=xs;
 const headers=training?['원문 x₀','모델 입력 xₜ','Language Diffusion Model','정답 확률','CE · nats']:['단계 시작 문장','모델 입력','Language Diffusion Model','예측 후보','샘플링 결과'];
 headers.forEach((h,i)=>markup.push(text(xs[i],22,h,'flow-head')));
 const modelOn=phase>=2;
 markup.push('<g class="flow-model '+(modelOn?'active':'')+'"><rect x="'+(m-55)+'" y="95" width="110" height="92" rx="12"/>'+text(m,149,'x<tspan dy="6" font-size="15">φ</tspan>','model-symbol')+'</g>');
 first.forEach((id,i)=>{
  const y=50+i*31,missing=state[i]===null,lag=i*.034;
  const inputLabel=missing?'[MASK]':vocab[state[i]];
  markup.push(pill(a,y,106,id===null?'[MASK]':vocab[id],selected===i?'picked':''));
  const showInput=phase>=1;
  markup.push(pill(b,y,103,showInput?inputLabel:'·',showInput&&missing?'masked':''));
  wire(a+53,y,b-52,y,showInput,lag,missing?amber:moss);
  wire(b+52,y,m-55,111+i*10,modelOn,.70+lag,missing?amber:moss);
  const predictHere=modelOn&&missing;
  const dist=prob[i];
  const committed=after&&missing&&after[i]!==null;
  const token=training?clean[i]:committed?after[i]:dist.indexOf(Math.max(...dist));
  const prediction=training?(dist[token]*100).toPrecision(3)+'%':vocab[token];
  wire(m+55,111+i*10,c-52,y,predictHere,1.42+lag,blue);
  markup.push(pill(c,y,103,predictHere?prediction:'—',predictHere?'output':''));
  const endActive=predictHere&&phase===3;
  const gate=!training&&endActive;
  wire(c+52,y,d-44,y,endActive,2.12+lag,gate?(committed?'#208249':'#b73842'):amber);
  if(gate)markup.push(text((c+52+d-44)/2,y-4,committed?'Open!':'X','gate-label '+(committed?'gate-open':'gate-closed')));
  let result='—';
  if(training&&phase===3)result=missing?losses[i].toFixed(3):'제외';
  if(!training&&after)result=after[i]===null?'[MASK]':vocab[after[i]];
  markup.push('<g data-result-slot="'+i+'">'+pill(d,y,88,result,committed?'opened':endActive?'masked':'')+'</g>');
 });
 $(host).innerHTML='<svg viewBox="0 0 795 262" role="img" aria-label="'+headers.join(' → ')+'"><g>'+wires.join('')+'</g>'+markup.join('')+pulses.join('')+'</svg>';
 $(host).firstElementChild?.setCurrentTime?.(0);
}
const arrivals=new Set();
function clearArrivals(){
 for(const stopArrival of [...arrivals])stopArrival();
}
function flyOpenedTokens(frame){
 if(!frame.opened.length||window.matchMedia?.('(prefers-reduced-motion: reduce)').matches)return;
 const diagram=$('inferFlow').closest('.inference-diagram');
 for(const slot of frame.opened){
  const destination=$('tiles').children[slot];
  const source=$('inferFlow').querySelector('[data-result-slot="'+slot+'"] rect');
  if(!source||!destination.animate)continue;
  destination.classList.add('pending');
  let flight=null,chip=null;
  function finish(){
   clearTimeout(delay);arrivals.delete(finish);
   if(flight){flight.onfinish=null;flight.cancel()}
   chip?.remove();destination.classList.remove('pending');
  }
  const delay=setTimeout(()=>{
   const origin=source.getBoundingClientRect(),bounds=diagram.getBoundingClientRect();
   // Reserve the final word's width while its mask is still shown.
   const target=destination.getBoundingClientRect();
   chip=document.createElement('span');chip.className='flying-token';
   chip.textContent=vocab[frame.state[slot]];chip.setAttribute('aria-hidden','true');
   Object.assign(chip.style,{left:(origin.left-bounds.left)+'px',top:(origin.top-bounds.top)+'px',width:origin.width+'px',height:origin.height+'px'});
   diagram.append(chip);
   const dx=target.left-origin.left,dy=target.top-origin.top;
   flight=chip.animate([{transform:'translate(0,0)'},{transform:'translate('+dx+'px,'+dy+'px) scale('+target.width/origin.width+','+target.height/origin.height+')'}],
    {duration:650,easing:'cubic-bezier(.37,0,.22,1)',fill:'forwards'});
   flight.onfinish=finish;
  },2780+34*slot);
  arrivals.add(finish);
 }
}
function drawInferenceFlow(animateArrival=false){
 clearArrivals();
 const current=historyFrames[cursor],previous=cursor?historyFrames[cursor-1]:current;
 drawFlow('inferFlow',{state:previous.state,prob:previous.prob,after:cursor?current.state:null,phase:cursor?3:2,selected:focus});
 if(animateArrival)flyOpenedTokens(current);
}

function sample(prob){let u=Math.random();for(let j=0;j<prob.length-1;j++){u-=prob[j];if(u<0)return j}return prob.length-1}
let historyFrames=[],cursor=0,focus=1,timer=null,total=5;
function stop(){clearInterval(timer);timer=null;$('play').textContent='자동 재생'}
function reset(){stop();total=Number($('steps').value);cursor=0;focus=1;const state=Array(sentenceLength).fill(null);historyFrames=[{state,prob:predict(state),opened:[]}];render()}
function done(){return historyFrames[cursor].state.every(x=>x!==null)}
function revealRate(step){return 1/(total-step+1)}
const formatRate=p=>Number((100*p).toFixed(1))+'%';
function renderSchedule(){
 const step=cursor||1,rate=revealRate(step);
 const cells=Array.from({length:total},(_,i)=>{
  const r=revealRate(i+1),current=i+1===step;
  return '<div class="phase-cell'+(current?' active':'')+'"'+(current?' aria-current="step"':'')+'><span>'+(i+1)+'단계</span><div class="phase-meter"><i style="width:'+100*r+'%"></i></div><b>'+formatRate(r)+'</b></div>';
 });
 $('scheduleTrack').style.setProperty('--count',total);
 $('scheduleTrack').style.setProperty('--mobile-count',Math.min(total,5));
 $('scheduleTrack').innerHTML=cells.join('');
 const before=historyFrames[Math.max(0,cursor-1)];
 $('outcomeTitle').textContent=step+'단계 · '+(focus+1)+'번 칸의 추첨 전 확률';
 if(before.state[focus]!==null){
  $('outcomes').innerHTML='';
  $('outcomeNote').textContent='‘'+vocab[before.state[focus]]+'’ 유지 · 100%';
  return;
 }
 const dist=before.prob[focus],top=dist.indexOf(Math.max(...dist)),p=dist[top];
 const word=vocab[top];
 const outcomes=[['[MASK] 유지',1-rate],['‘'+word+'’ 공개',rate*p],['다른 단어 공개',rate*(1-p)]];
 $('outcomes').innerHTML=outcomes.map(([label,value])=>'<div>'+label+'<b>'+formatRate(value)+'</b></div>').join('');
 $('outcomeNote').textContent='P(‘'+word+'’ 공개) = '+formatRate(rate)+' × '+formatRate(p)+' ≈ '+formatRate(rate*p);
}
function advance(){
 if(done())return;
 if(cursor===historyFrames.length-1){
  const old=historyFrames[cursor],state=old.state.slice(),opened=[];
  state.forEach((w,i)=>{if(w===null&&Math.random()<revealRate(cursor+1)){state[i]=sample(old.prob[i]);opened.push(i)}});
  historyFrames.push({state,opened,prob:predict(state)});
 }
 cursor++;if(done())stop();render(true);
}
function render(animateArrival=false){
 const {state,prob,opened}=historyFrames[cursor],finished=done();
 $('phase').textContent='STEP '+cursor+' / '+total;
 $('chance').textContent=finished?'복원 완료':'다음 단계 · 마스크당 공개 확률 '+(100/(total-cursor)).toFixed(0)+'%';
 $('tiles').replaceChildren(...state.map((w,i)=>{
  const b=document.createElement('button');b.className='sentence-token'+(w===null?' masked':'')+(opened.includes(i)?' new':'');b.setAttribute('aria-pressed',String(focus===i));
  b.textContent=vocab[w]??'[MASK]';b.setAttribute('aria-label',(i+1)+'번 칸 · '+b.textContent);b.onclick=()=>{focus=i;render()};return b;
 }));
 let dist=prob[focus];
 if(state[focus]!==null){
  const when=historyFrames.findIndex(f=>f.opened.includes(focus));dist=historyFrames[when-1].prob[focus];
 }
 $('title').textContent=(focus+1)+'번 칸의 후보';
 const ranked=dist.map((p,i)=>({p,i})).sort((a,b)=>b.p-a.p);
 const shown=$('allWords').checked?ranked:ranked.slice(0,5);
 $('bars').innerHTML=shown.map(({p,i})=>'<div class="line"><b>'+vocab[i]+'</b><span>'+(p<0.0005?'&lt;0.05':(100*p).toFixed(1))+'%</span></div><div class="bar"><i style="width:'+100*p+'%"></i></div>').join('');
 drawInferenceFlow(animateArrival===true);
 renderSchedule();
 const log=historyFrames.slice(1,cursor+1).map(f=>'<li>'+(f.opened.map(i=>(i+1)+'번 '+vocab[f.state[i]]).join(' · ')||'모든 마스크 유지')+'</li>');
 $('log').innerHTML=log.join('')||'<li style="list-style:none">아직 모든 칸이 가려져 있습니다.</li>';
 $('next').disabled=finished;$('prev').disabled=cursor===0;$('play').disabled=finished;
}
$('play').onclick=()=>{if(timer)stop();else{$('play').textContent='일시 정지';timer=setInterval(advance,3950)}};
$('next').onclick=()=>{stop();advance()};$('prev').onclick=()=>{stop();if(cursor)cursor--;render()};
$('allWords').onchange=render;$('steps').onchange=reset;$('fresh').onclick=reset;reset();
const examples=[
 ['음악','아침에 연주자는 공연장에서 기타를 조율하고 연주를 시작했다.'],
 ['등산','산길에서 새벽에 등산객은 배낭을 메고 산행을 이어갔다.'],
 ['요리','요리사는 주방에서 저녁에 냄비를 들고 요리를 준비했다.'],
 ['촬영','한낮에 산길에서 사진가는 카메라를 꺼내고 촬영을 마쳤다.']
];
const stageTitles=['정답이 있는 문장','원문에서 마스크로','모델이 읽는 문장','정답 확률을 손실로'];
let stage=2,inspect=3;
let draws=Array.from({length:sentenceLength},()=>Math.random());
function trainingState(){
 const clean=examples[Number($('example').value)][1].split(' ').map(w=>vocab.indexOf(w));
 const t=Number($('trainTime').value)/100;
 const state=clean.map((id,i)=>draws[i]<t?null:id);
 const prob=predict(state);
 const losses=state.map((id,i)=>id===null?-Math.log(prob[i][clean[i]]):0);
 return {clean,t,state,prob,losses};
}
function trainRender(){
 const {clean,t,state,prob,losses}=trainingState();
 const masked=state.map((w,i)=>w===null?i:-1).filter(i=>i>=0);
 if(stage>=2&&masked.length&&!masked.includes(inspect))inspect=masked[0];
 drawFlow('trainFlow',{clean,state,prob,losses,phase:stage,selected:inspect});
 $('trainReplay').disabled=stage===0;
 $('stageTitle').textContent=stageTitles[stage];
 $('maskCount').textContent=stage?'가려진 칸 '+masked.length+' / '+sentenceLength:'원문 x₀';
 $('noiseTools').hidden=stage===0;$('reroll').disabled=stage===0;
 $('timeOutput').textContent=t.toFixed(2);$('stageNext').disabled=stage===3;$('stageBack').disabled=stage===0;
 document.querySelectorAll('[data-stage]').forEach(b=>b.setAttribute('aria-pressed',String(Number(b.dataset.stage)===stage)));
 $('trainTiles').replaceChildren(...clean.map((id,i)=>{
  const b=document.createElement('button'),maskedHere=stage>0&&state[i]===null;
  b.className='tile'+(maskedHere?' new':'');b.disabled=stage>=2&&!maskedHere;
  b.setAttribute('aria-pressed',String(i===inspect&&!b.disabled));
  b.innerHTML='<small>'+(i+1)+'번 칸</small><b>'+(maskedHere?'[MASK]':vocab[id])+'</b>';
  b.onclick=()=>{inspect=i;trainRender()};return b;
 }));
 const word=vocab[clean[inspect]], p=prob[inspect][clean[inspect]];
 const titles=[['원문','이 칸의 정답'],['순방향 표본 xₜ','이 칸이 가려지는 조건'],['모델의 후보 확률','원문과 대조'],['마스크별 교차 엔트로피','문장 손실']];
 [$('leftTitle').textContent,$('rightTitle').textContent]=titles[stage];
 const left=$('evidence'),right=$('explanation');
 if(stage===0){left.textContent=examples[Number($('example').value)][1];right.textContent=(inspect+1)+'번 칸의 정답은 ‘'+word+'’입니다. 정답 분포에서 이 어절의 확률은 1이고 다른 27개의 확률은 0입니다.';return}
 if(stage===1){
  left.textContent='각 칸이 가려질 확률은 '+Math.round(100*t)+'%입니다. 지금 표본에서는 '+masked.length+'칸이 가려졌습니다.';
  right.textContent=(inspect+1)+'번 칸의 추첨값 u ≈ '+draws[inspect].toFixed(4)+', t = '+t.toFixed(2)+' → '+(state[inspect]===null?'[MASK]':'‘'+word+'’ 유지')+'. 같은 추첨값을 유지하므로 t를 되감아 비교할 수 있습니다.';return;
 }
 if(stage===2){
  if(!masked.length){left.textContent='예측할 마스크가 없습니다.';right.textContent='t를 높이면 가려진 칸의 후보를 볼 수 있습니다.';return}
  const ranked=prob[inspect].map((value,id)=>({value,id})).sort((a,b)=>b.value-a.value);
  const targetRank=ranked.findIndex(x=>x.id===clean[inspect]);
  const shown=ranked.slice(0,4);if(targetRank>=4)shown.push(ranked[targetRank]);
  left.innerHTML=shown.map(({id,value})=>'<div class="line"><b>'+vocab[id]+(id===clean[inspect]?' ✓ 정답':'')+'</b><span>'+(100*value).toPrecision(3)+'%</span></div><div class="bar"><i style="width:'+100*value+'%"></i></div>').join('');
  right.textContent=(inspect+1)+'번 칸의 실제 단어 ‘'+word+'’는 28개 중 '+(targetRank+1)+'위입니다. 손실을 계산할 때 이 단어의 확률 '+p.toPrecision(4)+'를 사용합니다.';return;
 }
 const sum=losses.reduce((a,b)=>a+b,0);
 left.innerHTML=masked.length?masked.map(i=>'<div class="lossrow '+(inspect===i?'selected':'')+'"><b>'+ (i+1)+' · '+vocab[clean[i]]+'</b><span>−ln('+prob[i][clean[i]].toPrecision(3)+') ≈ '+losses[i].toFixed(3)+'</span></div>').join(''):'가려진 칸이 없어 CE의 합은 0입니다.';
 right.innerHTML='<p>마스크 CE 합　<b>'+sum.toFixed(3)+'</b></p><p>마스크당 평균　<b>'+(masked.length?(sum/masked.length).toFixed(3):'—')+'</b></p>'+
 (t>0?'<p>이 표본의 MDLM 손실<br><strong>'+sum.toFixed(3)+' / (7 × '+t.toFixed(2)+') ≈ '+(sum/(7*t)).toFixed(3)+'</strong></p>':'<p>t = 0은 깨끗한 끝점입니다. 1/t 가중 손실은 여기서 계산하지 않습니다.</p>');
}
function selectMode(training){
 stop();$('training').hidden=!training;$('inference').hidden=training;
 $('modeTrain').setAttribute('aria-current',training?'page':'false');$('modeInfer').setAttribute('aria-current',training?'false':'page');
 if(training){clearArrivals();trainRender()}
}
$('example').replaceChildren(...examples.map(([label],i)=>new Option(label,i)));
$('stageBack').onclick=()=>{stage=Math.max(0,stage-1);trainRender()};
$('stageNext').onclick=()=>{stage=Math.min(3,stage+1);trainRender()};
document.querySelectorAll('[data-stage]').forEach(b=>b.onclick=()=>{stage=Number(b.dataset.stage);trainRender()});
$('reroll').onclick=()=>{draws=draws.map(()=>Math.random());trainRender()};
$('trainTime').oninput=trainRender;$('example').onchange=trainRender;
$('trainReplay').onclick=trainRender;$('inferReplay').onclick=()=>{stop();drawInferenceFlow(true)};
function route(){selectMode(location.hash==='#training')}
window.addEventListener('hashchange',route);route();
