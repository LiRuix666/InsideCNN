const $=s=>document.querySelector(s), d=s=>d3.select(s)
const stages=['pool','r1','r2','r3','r4','r5','r6','r7','r8']
const title=i=>i?'残差 '+Math.ceil(i/2)+'.'+(i%2?1:2):'卷积与池化'
const order=['dog','chelsea','coffee','rocket','astronaut']
const cn={'Samoyed':'萨摩耶犬','Arctic fox':'北极狐','white wolf':'白狼','Pomeranian':'博美犬','Great Pyrenees':'大白熊犬','Egyptian cat':'埃及猫','tiger cat':'虎斑猫','tabby':'斑纹猫','lynx':'猞猁','Persian cat':'波斯猫',espresso:'浓缩咖啡','chocolate sauce':'巧克力酱',consomme:'清汤','soup bowl':'汤碗',cup:'杯子',obelisk:'方尖碑','space shuttle':'航天飞机',missile:'导弹',projectile:'抛射物','drilling platform':'钻井平台',reel:'卷线轮',stethoscope:'听诊器',drumstick:'鼓槌',gasmask:'防毒面具','football helmet':'橄榄球头盔'}
const label=i=>cn[meta.labels[i]]||meta.labels[i], fmt=d3.format('.4f'), pct=v=>v<.00005?'<0.01%':d3.format('.2%')(v)
const ramp=d3.interpolateRgbBasis(['#f6f8fb','#dce6f2','#9abada','#607fc0','#3b4c96','#1b224d'])
const colors=d3.range(256).map(i=>d3.rgb(ramp(i/255)))
document.documentElement.style.setProperty('--colors',colors.join(','))
let session,model,outputs,input,img,ranking,prob,sorted,active=0,k=0,channel=0,pos=0,category=0,version=0,tab='graph',ready=false
const weights=new Map()
function coeff(name){
 if(!weights.has(name)){const [a,b]=meta.offsets[name];weights.set(name,new Float32Array(model.slice(a,a+b).buffer))}
 return weights.get(name)
}
function canvas(n){const c=document.createElement('canvas');c.width=c.height=n;return c}
async function predict(src,idx){
 const token=++version;ready=false;stop();$('#status').hidden=false;$('#status').textContent='正在识别图片…';$('#views').hidden=true
 try{
 const im=new Image();im.src=src;await im.decode();if(token!==version)return
 const c=canvas(224),g=c.getContext('2d'),scale=256/Math.min(im.width,im.height)
 g.imageSmoothingQuality='high'
 if(idx<0){const w=Math.floor(im.width*scale),h=Math.floor(im.height*scale);g.drawImage(im,-Math.round((w-224)/2),-Math.round((h-224)/2),w,h)}
 else g.drawImage(im,0,0)
 const raw=g.getImageData(0,0,224,224).data, arr=new Float32Array(3*50176)
 for(let j=0;j<3;j++)for(let p=0;p<50176;p++)arr[j*50176+p]=(raw[4*p+j]/255-[.485,.456,.406][j])/[.229,.224,.225][j]
 const tensor=new ort.Tensor('float32',arr,[1,3,224,224])
 const result=await session.run({image:tensor})
 if(token!==version)return
 outputs=result;input=tensor;img=c;active=idx
 const scores=result.scores.data,m=d3.max(scores),e=Array.from(scores,v=>Math.exp(v-m)),sum=d3.sum(e)
 prob=e.map(v=>v/sum);sorted=d3.range(1000).sort((a,b)=>prob[b]-prob[a]);category=sorted[0]
 ranking=stages.map(name=>{const t=result[name],n=t.dims[2]**2,v=new Float64Array(t.dims[1]);for(let i=0;i<t.data.length;i++)v[Math.floor(i/n)]+=t.data[i]**2;return d3.range(v.length).sort((a,b)=>v[b]-v[a])})
 d('#samples').selectAll('button').attr('aria-pressed',(_,i)=>i===active)
 $('#search').value='';$('#status').hidden=true;$('#views').hidden=false;$('#detail').hidden=true;ready=true;show(tab)
 }catch(err){if(token===version)fail(err)}
}
function fail(e){console.error(e);$('#status').hidden=false;$('#status').textContent='无法完成推理，请使用支持 WebAssembly SIMD 的新版浏览器或更换图片。 '+e.message}
async function init(){
 $('#upload').disabled=true
 ort.env.wasm.numThreads=1;ort.env.wasm.simd=true
 $('#status').textContent='正在加载 ResNet-18 模型，首次访问约需下载 55 MB…'
 const chunks=await Promise.all([0,1,2].map(async i=>{
   const r=await fetch('weights-'+i+'.bin')
   if(!r.ok)throw Error('模型加载失败 '+r.status)
   return r.arrayBuffer()
 }))
 model=new Uint8Array(await new Blob(chunks).arrayBuffer())
 session=await ort.InferenceSession.create(model,{executionProviders:['wasm'],graphOptimizationLevel:'basic'})
 $('#upload').disabled=false
 d('#samples').selectAll('button').data(order).join('button').attr('title',(_,i)=>['白犬','猫','咖啡','火箭发射场','宇航员'][i]).on('click',(e,name)=>predict(samples[name],order.indexOf(name))).append('img').attr('src',name=>samples[name]).attr('alt',function(){return this.parentNode.title})
 await predict(samples.dog,0)
}
function plane(t,j){const size=t.dims[2]**2;return t.data.subarray(size*j,size*(j+1))}
function heat(t,j){
 const a=plane(t,j),n=t.dims[2],c=canvas(n),g=c.getContext('2d'),im=g.createImageData(n,n)
 const [lo,hi]=d3.extent(a),factor=255/(hi-lo||1)
 for(let i=0;i<a.length;i++){const col=colors[Math.round((a[i]-lo)*factor)];im.data.set([col.r,col.g,col.b,255],4*i)}
 g.putImageData(im,0,0);return c
}
function action(g,name,fn){return g.attr('tabindex',0).attr('role','button').attr('aria-label',name).on('click',fn).on('keydown',e=>{if(['Enter',' '].includes(e.key)){e.preventDefault();fn()}})}
function text(g,x,y,str,size=14,anchor='middle'){return g.append('text').attr('x',x).attr('y',y).attr('text-anchor',anchor).attr('font-size',size).text(str)}
const shortcut=i=>[3,5,7].includes(i)
function graph(){
 const svg=d('#network').attr('viewBox','0 0 1440 492')
 svg.selectAll('*').remove()
 const x=[218,344,445,574,675,804,905,1034,1135]
 const size=i=>[62,56,56,50,50,44,44,38,38][i],y=(i,j)=>257+(j-2)*(size(i)+11)
 const wires=svg.append('g').attr('class','wires').style('display',$('#links').checked?null:'none')
 function edge(a,b,c,f,i){wires.append('path').attr('class','step s'+i).attr('d',d3.linkHorizontal()({source:[a,b],target:[c,f]}))}
 const group=i=>svg.append('g').attr('class','step s'+i)
 const src=group(-1)
 text(src,81,29,'输入图片',16);text(src,81,49,'224 × 224',12).attr('class','sub')
 src.append('image').attr('href',img.toDataURL()).attr('x',11).attr('y',187).attr('width',140).attr('height',140)
 action(text(src,81,354,'更换图片',13).attr('class','link'),'上传图片',()=>$('#file').click())
 for(let i=0;i<9;i++){
  const g=group(i).attr('data-block',i),cx=x[i],t=outputs[stages[i]],s=size(i)
  const h=action(g.append('g'),title(i),()=>inspect(i,ranking[i][0]))
  text(h,cx,29,title(i),16);text(h,cx,49,i?'3 × 3 · 两次':'7 × 7 · 最大池化',12).attr('class','sub')
  if(i){
   const a=x[i-1],mid=(a+cx)/2
   wires.append('path').attr('class','step skip s'+i).attr('stroke-dasharray',shortcut(i)?'4 4':null).attr('d','M'+(a+7)+','+(y(i-1,0)-size(i-1)/2-3)+' Q'+(a+12)+',67 '+mid+',67 T'+(cx-7)+','+(y(i,0)-s/2-3))
   text(g,cx-7,y(i,0)-s/2-5,'+',14).attr('class','link')
  }
  ranking[i].slice(0,5).forEach((j,r)=>{
   const cy=y(i,r)
   if(!i)edge(151,257,cx-s/2,cy,i)
   else for(let a=0;a<5;a++)edge(x[i-1]+size(i-1)/2,y(i-1,a),cx-s/2,cy,i)
   const node=action(g.append('g').attr('class','tile').attr('data-channel',j),title(i)+' 通道 '+(j+1),()=>inspect(i,j))
   node.append('image').attr('href',heat(t,j).toDataURL()).attr('x',cx-s/2).attr('y',cy-s/2).attr('width',s).attr('height',s)
   node.append('rect').attr('x',cx-s/2).attr('y',cy-s/2).attr('width',s).attr('height',s)
   node.append('title').text('查看通道 '+(j+1))
  })
  action(text(g,cx,465,t.dims[2]+'² × '+t.dims[1],13).attr('class','sub'),'全部通道',()=>{k=i;show('channels')})
 }
 const out=group(9)
 text(out,1315,29,'分类输出',16);text(out,1315,49,'全局平均池化 · 全连接',12).attr('class','sub')
 sorted.slice(0,5).forEach((j,r)=>{
  const cy=257+(r-2)*60
  for(let a=0;a<5;a++)edge(1154,y(8,a),1210,cy,9)
  const row=action(out.append('g').attr('class','result'),'查看 '+label(j),()=>{category=j;$('#search').value='';show('classes')})
  row.append('rect').attr('x',1208).attr('y',cy-28).attr('width',221).attr('height',53).attr('fill','transparent')
  let name=label(j)
  const txt=text(row,1218,cy-3,name,14,'start')
  if(txt.node().getComputedTextLength()>138){while(name.length>2&&txt.node().getComputedTextLength()>135){name=name.slice(0,-1);txt.text(name+'…')}}
  row.append('title').text(meta.labels[j])
  text(row,1419,cy-3,pct(prob[j]),13,'end')
  for(const filled of [false,true])row.append('rect').attr('x',1218).attr('y',cy+8).attr('width',201*(filled?prob[j]:1)).attr('height',5).attr('fill',filled?(r?'#9db1d5':'#425da5'):'#edf1f6')
 })
 action(text(out,1315,465,'查看全部类别 →',14).attr('class','link'),'查看全部类别',()=>show('classes'))
 ambient()
}
// Reuse the exact Bézier paths so the moving strokes stay aligned at every zoom.
const reducedMotion=matchMedia('(prefers-reduced-motion: reduce)')
const speed=()=>parseFloat($('#speed').value)
let playback=[],drift=[]
$('#flow').checked=!reducedMotion.matches
function clearFlow(){
 for(const animation of drift)animation.cancel()
 drift=[]
 d('#network').selectAll('.pulse').remove()
}
function pulse(path,duration,delay,loop){
 const trace=path.cloneNode(false)
 const skip=path.classList.contains('skip')
 trace.setAttribute('class','pulse'+(skip?' bypass':'')+(loop?' ambient':''))
 trace.setAttribute('pathLength','100')
 trace.setAttribute('stroke-dasharray','13 120')
 trace.setAttribute('aria-hidden','true')
 path.parentNode.appendChild(trace)
 const anim=trace.animate([
  {strokeDashoffset:'13',opacity:0},
  {strokeDashoffset:'0',opacity:1,offset:.11},
  {strokeDashoffset:'-87',opacity:1,offset:.89},
  {strokeDashoffset:'-100',opacity:0}
 ],{duration,delay,iterations:loop?Infinity:1,fill:'both',easing:'linear'})
 anim.playbackRate=speed()
 return anim
}
function ambient(){
 clearFlow()
 if(playback.length||!ready||tab!=='graph'||!$('#links').checked||!$('#flow').checked)return
 for(let i=0;i<=9;i++){
  const paths=document.querySelectorAll('.wires .s'+i+':not(.skip)')
  paths.forEach((path,j)=>{
   // One moving segment per destination, staggered across rows and layers.
   const row=Math.floor(j/5)
   if(paths.length>5 && j%5!==(row+1+i%3)%5)return
   drift.push(pulse(path,1850,-((j*427+i*1163)%1850),true))
  })
  const skip=$('.wires .skip.s'+i)
  if(skip)drift.push(pulse(skip,2250,-((i*1637)%2250),true))
 }
}
function stop(){
 haltScan()
 for(const animation of playback){animation.onfinish=null;animation.cancel()}
 playback=[]
 $('#play').textContent='▶　播放推理'
 ambient()
}
function play(){
 if(!ready)return
 if(playback.length)return stop()
 collapse();clearFlow()
 $('#play').textContent='■　停止播放'
 const motion=$('#flow').checked
 const area=$('.scroll')
 const beat=890
 function animate(node,frames,delay,duration){
  const anim=node.animate(frames,{delay,duration,fill:'both',easing:'ease-out'})
  anim.playbackRate=speed()
  playback.push(anim)
  return anim
 }
 area.scrollLeft=0
 for(let i=0;i<=9;i++){
  const start=180+i*beat
  const step=$('#network > g.s'+i)
  const paths=document.querySelectorAll('.wires .s'+i)
  paths.forEach((path,j)=>{
   animate(path,[{opacity:.16},{opacity:1}],start,motion?150:1)
   if(!motion)return
   const skip=path.classList.contains('skip')
   const delay=skip?0:((j%5)*24+Math.floor(j/5)*17)
   playback.push(pulse(path,660-delay,start+delay,false))
  })
  animate(step,[{opacity:.13},{opacity:1}],start+(motion?535:0),motion?305:1)
  if(motion){
   for(const rect of step.querySelectorAll('.tile rect')){
    animate(rect,[{stroke:'#c5ceda',strokeWidth:'1px'},{stroke:'#4266b7',strokeWidth:'2px',offset:.3},{stroke:'#c5ceda',strokeWidth:'1px'}],start+515,410)
   }
  }
  const cue=animate(area,[{outlineOffset:'0px'},{outlineOffset:'0px'}],start,1)
  cue.onfinish=()=>{
   const center=step.getBoundingClientRect().left-area.getBoundingClientRect().left+area.scrollLeft+step.getBoundingClientRect().width/2
   area.scrollTo({left:center-area.clientWidth/2,behavior:motion?'smooth':'instant'})
  }
 }
 const end=animate(area,[{outlineOffset:'0px'},{outlineOffset:'0px'}],beat*10+380,1)
 end.onfinish=stop
}
$('#speed').onchange=()=>{for(const anim of [...drift,...playback])anim.updatePlaybackRate(speed())}
$('#flow').onchange=stop
reducedMotion.onchange=e=>{$('#flow').checked=!e.matches;stop()}
function collapse(){stop();$('#detail').hidden=true;if($('#network').classList.contains('compact')){
 $('#network').classList.remove('compact');if(tab==='graph')graph()
}}
function inspect(i,j,selection){
 stop();clearFlow();k=i;channel=j
 const n=outputs[stages[k]].dims[2];pos=Math.floor(n/2)*(n+1)
 // Keep the nine stage selectors at reading size during calculation.
 const svg=d('#network').attr('class','compact').attr('viewBox','0 0 1440 158')
 svg.selectAll('*').remove()
 text(svg,78,34,'模型输入',15)
 svg.append('image').attr('href',img.toDataURL()).attr('x',37).attr('y',52).attr('width',82).attr('height',82)
 stages.forEach((name,idx)=>{
  const cx=216+idx*128,selected=idx===k
  const g=action(svg.append('g'),title(idx),()=>inspect(idx,ranking[idx][0]))
  if(selected)g.append('rect').attr('fill','#edf2fb').attr('x',cx-57).attr('y',5).attr('width',114).attr('height',145)
  text(g,cx,34,title(idx),15)
  g.append('image').attr('href',heat(outputs[name],selected?channel:ranking[idx][0]).toDataURL()).attr('x',cx-41).attr('y',52).attr('width',82).attr('height',82)
 })
 const end=action(svg.append('g'),'分类依据',()=>{category=sorted[0];show('classes')})
 text(end,1350,34,'分类输出',15)
 text(end,1350,87,label(sorted[0]).slice(0,17),14)
 text(end,1350,112,pct(prob[sorted[0]]),14).attr('class','link')
 $('#detail').hidden=false
 $('#detail').innerHTML='<div class="row"><strong>'+title(k)+'</strong><select id="channel" aria-label="输出通道"></select><span id="coords"></span><button id="back">收起计算 ↑</button></div><div id="formula"></div><div id="explain"></div>'
 d('#channel').selectAll('option').data(d3.range(outputs[stages[k]].dims[1])).join('option').attr('value',v=>v).text(v=>'输出通道 '+(v+1))
 $('#channel').value=channel
 $('#channel').onchange=e=>{
  channel=+e.target.value
  d('#network').selectAll('g').filter((_,i)=>i===k).select('image').attr('href',heat(outputs[stages[k]],channel).toDataURL())
  openScan()
 }
 $('#back').onclick=collapse
 openScan(selection)
 $('#detail').scrollIntoView({block:'nearest'})
}
function channels(){
 const t=outputs[stages[k]]
 $('#stage').value=k;$('#count').textContent=t.dims[1]+' 个通道　·　'+t.dims[2]+' × '+t.dims[2]
 d('#grid').selectAll('button').data(d3.range(t.dims[1])).join('button').each(function(j){this.replaceChildren(heat(t,j),String(j+1))}).on('click',(_,j)=>{show('graph');inspect(k,j)})
}
function classes(){
 const q=$('#search').value.trim().toLowerCase()
 const ids=sorted.filter(i=>!q||String(i+1)===q||meta.labels[i].toLowerCase().includes(q)||label(i).includes(q))
 const list=d('#list').html('')
 if(!ids.length){list.text('没有匹配类别');$('#cam').replaceChildren();return}
 if(!ids.includes(category))category=ids[0]
 list.selectAll('button').data(ids).join('button').on('click',(_,i)=>{category=i;cam()}).each(function(i){
  const b=d3.select(this);b.append('small').text(i+1);b.append('span').text(label(i));b.append('b').text(pct(prob[i]))
 })
 cam()
}
function cam(){
 d('#list').selectAll('button').attr('aria-pressed',i=>i===category)
 const box=d('#cam').html(''),t=outputs.r8.data,w=coeff('fcW'),a=new Float64Array(49)
 for(let j=0;j<512;j++)for(let p=0;p<49;p++)a[p]+=t[j*49+p]*w[category*512+j]/49
 const max=d3.max(a,Math.abs)||1,bias=coeff('fcB')[category]
 box.append('h2').text(label(category)+'　'+pct(prob[category]))
 box.append('p').text('类别 '+(category+1)+'　'+meta.labels[category])
 const holder=box.append('div').attr('class','maps')
 const c=canvas(224),g=c.getContext('2d')
 g.drawImage(img,0,0)
 a.forEach((v,p)=>{g.fillStyle=v>0?'#ed8b29':'#306dc3';g.globalAlpha=.8*Math.abs(v)/max;g.fillRect((p%7)*32,Math.floor(p/7)*32,32,32)})
 holder.node().append(img.cloneNode(),c);holder.select('canvas').node().getContext('2d').drawImage(img,0,0)
 box.append('p').text('左侧为模型输入，右侧为末层 7 × 7 特征的空间贡献。橙色提高该类得分，蓝色降低得分，色深按本图缩放。')
 box.append('strong').text('空间贡献 '+fmt(d3.sum(a))+'　偏置 '+fmt(bias)+'　分类分数 '+fmt(outputs.scores.data[category]))
 box.append('p').text('分类分数经过 Softmax 得到概率。特征区块的感受野彼此重叠，热图不能说明原图某个像素的因果作用。')
}
function show(name){
 if(!ready)return
 tab=name;stop();$('#detail').hidden=true;$('#network').classList.remove('compact')
 for(const b of document.querySelectorAll('[data-tab]')){const current=b.dataset.tab===tab;b.setAttribute('aria-pressed',current);$('#'+b.dataset.tab).hidden=!current}
 $('#transport').hidden=tab!=='graph'
 if(tab==='graph'){graph();$('.scroll').scrollLeft=0;}else if(tab==='structure')architecture();else if(tab==='channels')channels();else {$('#search').value='';classes()}
}
document.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>show(b.dataset.tab))
d('#stage').selectAll('option').data(d3.range(9)).join('option').attr('value',i=>i).text(title)
$('#stage').onchange=e=>{k=+e.target.value;channels()}
$('#search').oninput=classes
$('#links').onchange=()=>{d('.wires').style('display',$('#links').checked?null:'none');if(!playback.length)ambient()}
$('#play').onclick=play
$('#reset').onclick=()=>{if(!session)return;k=0;$('#speed').selectedIndex=1;$('#links').checked=true;predict(samples.dog,0)}
$('#upload').onclick=()=>$('#file').click()
$('#file').onchange=async e=>{const f=e.target.files[0];e.target.value='';if(!f)return;const url=URL.createObjectURL(f);try{await predict(url,-1)}finally{URL.revokeObjectURL(url)}}
$('#help').onclick=()=>$('dialog').showModal()
$('#close').onclick=()=>$('dialog').close()
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&!$('dialog').open)collapse()})
// Pixel-level playback uses the same tensors and folded parameters as the inference session.
let scan=null,scanRate='1×'
function haltScan(){
 if(!scan)return
 cancelAnimationFrame(scan.frame)
 scan.running=false
 scan.frame=0
 if($('#scanPlay'))$('#scanPlay').textContent='▶ 连续扫描'
 if($('#termPlay'))$('#termPlay').textContent='▶ 逐项拆解'
}
function openScan(selection){
 haltScan()
 const j=channel, n=outputs[stages[k]].dims[2]
 const prev=k?outputs[stages[k-1]]:input
 const maps=k?[
  ['conv1','卷积 1 · ReLU',outputs['a'+k]],
  ['conv2','卷积 2 · BN',outputs['b'+k]],
  ['skip',shortcut(k)?'捷径 · 投影':'捷径 · 原值',shortcut(k)?outputs['s'+k]:prev],
  ['add','相加',outputs['z'+k]],
  ['relu','ReLU 输出',outputs['r'+k]]
 ]:[
  ['initial','首层卷积 · BN',outputs.initial],
  ['stem','ReLU',outputs.stem],
  ['pool','最大池化',outputs.pool]
 ]
 const row=d('#formula').html('')
 const state=scan={running:false,frame:0,phase:1,index:0,first:j,source:0}
 const controls=d('#detail').selectAll('.scanbar').data([1]).join('div').attr('class','scanbar')
 $('#detail').insertBefore(controls.node(),$('#formula'))
 controls.html('<button id="scanPlay">▶ 连续扫描</button><button id="prevPixel" aria-label="上一格">‹</button><input id="pixel" type="range" min="0" step="1" aria-label="输出位置"><button id="nextPixel" aria-label="下一格">›</button><output id="progress"></output><select id="rate" aria-label="逐格播放速度"><option>0.25×</option><option>0.5×</option><option selected>1×</option><option>2×</option><option>4×</option></select>')
 $('#rate').value=scanRate;$('#rate').onchange=e=>scanRate=e.target.value
 const tiles=maps.map(([id,name,t],idx)=>{
  if(idx)row.append('span').text((k?['→','+','=','→']:['→','→'])[idx-1])
  const fig=row.append('figure').attr('data-op',id)
  const caption=fig.append('figcaption').append('button').text(name)
  const area=fig.append('div'),c=canvas(t.dims[2]),ctx=c.getContext('2d')
  area.node().append(c)
  c.tabIndex=0;c.setAttribute('aria-label',name+'，点击或用方向键选取位置')
  const marker=area.append('i'),value=fig.append('strong')
  const tile={id,name,t,fig,caption,c,ctx,marker,value,w:c.width}
  caption.on('click',()=>choose(idx))
  c.onclick=e=>{
   const r=c.getBoundingClientRect(),coord=v=>Math.max(0,Math.min(c.width-1,Math.floor(v*c.width)))
   choose(idx,coord((e.clientY-r.top)/r.height)*c.width+coord((e.clientX-r.left)/r.width))
  }
  c.onkeydown=e=>{
   const off={ArrowLeft:-1,ArrowRight:1,ArrowUp:-c.width,ArrowDown:c.width,Enter:0,' ':0}[e.key]
   if(off!==undefined){e.preventDefault();choose(idx,Math.max(0,Math.min(c.width**2-1,tile.point+off)))}
  }
  return tile
 })
 function choose(idx,p){
  haltScan()
  const target=tiles[idx],w=target.w
  pos=p??target.point??(Math.floor(w/2)*(w+1))
  const sameKernel=state.conv&&state.index===idx
  state.index=idx;state.phase=1
  tiles.forEach((a,i)=>{
   a.fig.classed('chosen',i===idx)
   a.caption.attr('aria-pressed',i===idx)
  })
  $('#pixel').max=w*w-1
  const id=target.id
  const ops={
   initial:['initial',input,7,2],
   conv1:['c'+k,prev,3,shortcut(k)?2:1],
   conv2:['b'+k,outputs['a'+k],3,1]
  }
  if(k&&shortcut(k))ops.skip=['s'+k,prev,1,2]
  state.conv=ops[id]
  state.loop=false;state.lens=null
  $('#detail').classList.toggle('sliding',!!state.conv)
  const box=d('#explain').html('')
  const line=box.append('div').attr('class','calcTitle')
  state.autoSource=!!state.conv&&!selection&&!sameKernel
  line.append('strong').text(target.name)
  if(state.conv){
   const [key,src,width,stride]=state.conv
   const count=src.dims[1]
   state.source=selection?selection.source:sameKernel?state.source:(id==='conv2'?state.first:0)
   if(id==='conv2')state.first=state.source
   line.append('button').attr('id','kernelLink').text('查看卷积核 ↗').on('click',()=>viewKernel(key,id==='conv1'?state.first:j,state.source))
   const sel=line.append('select').attr('aria-label','卷积输入通道')
   sel.selectAll('option').data(d3.range(count)).join('option').attr('value',z=>z).text(z=>'输入 '+(count===3?'RGB'[z]:'通道 '+(z+1)))
   sel.property('value',state.source).on('change',function(){
    haltScan();state.loop=false;state.source=+this.value;if(id==='conv2')state.first=state.source
    state.phase=0;paint()
   })
   line.append('small').text('步幅 '+stride+' · 批归一化已合入权重和偏置')
   const bar=box.append('div').attr('class','termbar')
   bar.html('<button id="termPlay">▶ 演示本格</button><button id="termPrev">上一项</button><button id="termNext">下一项</button><output id="termIndex"></output><button id="termEnd">看合计</button><small>点选矩阵中的数字，可直接查看对应乘法。</small>')
   $('#termPlay').onclick=()=>toggle(false)
   $('#termPrev').onclick=()=>pickTerm(state.term-1)
   $('#termNext').onclick=()=>pickTerm(state.term+1)
   $('#termEnd').onclick=()=>pickTerm(width*width)
   const strip=box.append('div').attr('class','calcStrip').classed('largeKernel',width===7)
   strip.append('section').attr('class','zoom').html('<small>输入特征图 · 局部放大</small><canvas id="patch" width="480" height="480"></canvas><output id="where"></output>')
   const source=strip.append('section').attr('class','source')
   source.append('small').text('完整输入')
   const wrap=source.append('div');wrap.append('canvas');wrap.append('i')
   for(const [index,title] of ['局部输入','卷积核','逐项乘积'].entries()){
    if(index)strip.append('b').text(index===1?'×':'=')
    matrix(strip,title,width)
   }
   strip.append('section').attr('class','sumLink').html('<small>乘积求和</small><strong></strong><b>→</b><small>合并通道<br>与偏置</small>')
   strip.append('section').attr('class','zoom').html('<small>输出特征图 · 局部放大</small><canvas id="written" width="480" height="480"></canvas><output id="writtenVal"></output>')
   $('#written').onclick=e=>{
    const r=e.target.getBoundingClientRect(),l=state.lens
    const col=l.ox+Math.floor(l.out*(e.clientX-r.left)/r.width)
    const row=l.oy+Math.floor(l.out*(e.clientY-r.top)/r.height)
    if(row<w&&col<w)seek(row*w+col)
   }
   box.append('div').attr('id','termLine')
   box.node().appendChild(bar.node())
   $('#termPlay').textContent='▶ 逐项拆解'
   line.append('small').text('橙框内逐项相乘，乘积求和后合并其余通道与偏置。')
  }else if(id==='pool'){
   line.append('small').text('窗口沿输入每次移动两格，边界外不参与比较。')
   matrix(box,'池化窗口',3)
  }else line.append('small').text(id==='add'?'主分支和捷径取相同通道、相同位置相加。':id==='skip'?'输入直接传到相加节点，数值保持不变。':'负值变为零，非负值保持不变。')
  state.live=line.append('output').attr('class','liveCalc')
  box.append('div').attr('class','steps')
  paint()
  if(!reducedMotion.matches)run(!!state.conv)
  else if(state.conv)pickTerm(0)
 }
 function matrix(el,name,w){
  const col=el.append('section').attr('class','numbers')
  col.append('small').text(name)
  col.append('div').attr('class','cells').style('--cols',w).selectAll('b').data(d3.range(w*w)).join('b')
 }
 function neighborhood(p,w){
  const x=p%w,y=Math.floor(p/w),values=[],indices=[]
  for(let v=2*y-1;v<=2*y+1;v++)for(let u=2*x-1;u<=2*x+1;u++){
   const q=u<0||v<0||u>=112||v>=112?-1:v*112+u
   indices.push(q);values.push(q<0?-Infinity:plane(outputs.stem,j)[q])
  }
  const best=d3.maxIndex(values)
  return {values,indices,best}
 }
 function paint(){
  const current=tiles[state.index],{id,w}=current
  const x=pos%w,y=Math.floor(pos/w)
  const windowData=id==='pool'?neighborhood(pos,w):null
  const pre=windowData?windowData.indices[windowData.best]:pos
  const pooled=windowData?pos:Math.floor(y/2)*56+Math.floor(x/2)
  $('#coords').textContent='第 '+(y+1)+' 行 · 第 '+(x+1)+' 列'
  $('#pixel').value=pos;$('#progress').textContent=(pos+1)+' / '+w*w
  for(const a of tiles){
   const p=a.point=k?pos:a.id==='pool'?pooled:pre
   const ch=a.id==='conv1'?state.first:j
   if(a.ch!==ch){
    a.ch=ch;a.image=heat(a.t,ch)
    a.ctx.drawImage(a.image,0,0)
    if(a.id==='conv1')a.caption.text('卷积 1 · 通道 '+(ch+1))
   }
   a.ctx.drawImage(a.image,0,0)
   a.value.text(fmt(plane(a.t,ch)[p]))
   let left=p%a.w,top=Math.floor(p/a.w),size=1
   if(id==='pool'&&a.id==='stem'){left=x*2-1;top=y*2-1;size=3}
   if(id==='conv2'&&a.id==='conv1'){left--;top--;size=3}
   mark(a.marker,left,top,size,a.w)
  }
  const get=(name,z=j,q=pos)=>plane(outputs[name],z)[q]
  const steps=[]
  if(state.conv){
   const [key,src,width,stride]=state.conv
   const ch=id==='conv1'?state.first:j,z=state.source
   const W=coeff(key+'W'),bias=coeff(key+'B')[ch],side=src.dims[2],count=src.dims[1]
   const left=x*stride-(width>>1),top=y*stride-(width>>1)
   const vals=[],weights=[],products=[],sums=new Float64Array(count)
   for(let r=0;r<count;r++)for(let l=0;l<width*width;l++){
    const v=top+Math.floor(l/width),u=left+l%width
    const a=u<0||v<0||u>=side||v>=side?0:src.data[(r*side+v)*side+u]
    const b=W[(ch*count+r)*width*width+l]
    sums[r]+=a*b
    if(r===z){vals.push(a);weights.push(b);products.push(a*b)}
   }
   // Select once, then keep the channel fixed while scanning spatial positions.
   if(state.autoSource){
    state.autoSource=false
    const best=d3.maxIndex(sums,Math.abs)
    if(best!==z){
     state.source=best
     if(id==='conv2')state.first=best
     $('.calcTitle select').value=best
     return paint()
    }
   }
   state.accum=d3.cumsum(products)
   state.kernel={vals,weights,products,left,top,side,width,stride}
   const c=$('.source canvas')
   if(c.dataset.src!==String(z)){
    c.width=c.height=side;c.dataset.src=z;c.getContext('2d').drawImage(heat(src,z),0,0)
   }
   mark(d('.source i'),left,top,width,side)
   prepareLens(current)
   fill([vals,weights,products])
   const sum=d3.sum(sums)
   steps.push(['本通道',sums[z]],['其余通道',sum-sums[z]],['偏置',bias],['卷积与 BN',sum+bias])
   if(id==='conv1')steps.push(['ReLU',Math.max(0,sum+bias)])
  }else if(windowData){
   fill([windowData.values]);state.winner=windowData.best
   state.accum=windowData.values.map((_,i)=>Math.max(...windowData.values.slice(0,i+1)))
   steps.push(['窗口最大值',windowData.values[windowData.best]],['池化输出',get('pool')])
  }else if(id==='skip'){
   steps.push(['上一个块的输出',plane(prev,j)[pos]],['捷径原值',plane(prev,j)[pos]])
  }else if(id==='add'){
   steps.push(['主分支',get('b'+k)],['捷径',shortcut(k)?get('s'+k):plane(prev,j)[pos]],['相加',get('z'+k)])
  }else{
   const a=get(k?'z'+k:'initial')
   steps.push(['输入',a],['与零比较',0],['ReLU 输出',Math.max(0,a)])
  }
  d('#explain .steps').selectAll('div').data(steps).join('div').html(([name,v])=>'<small>'+name+'</small><strong>'+fmt(v)+'</strong>')
  state.steps=Array.from(document.querySelectorAll('.steps div'))
  state.cells=Array.from(document.querySelectorAll('.cells b'))
  if(state.conv)state.cells.forEach((cell,i)=>{
   cell.onclick=()=>pickTerm(i%(state.conv[2]**2))
  })
  state.lastTerm=-1
  animate(state.phase)
 }
 function mark(el,x,y,w,n){
  const lo=t=>Math.max(0,t),len=t=>Math.min(n,t+w)-lo(t)
  el.style('left',100*lo(x)/n+'%').style('top',100*lo(y)/n+'%').style('width',100*len(x)/n+'%').style('height',100*len(y)/n+'%')
 }
 function fill(groups){
  d('#explain').selectAll('.cells').each(function(_,i){
   d3.select(this).selectAll('b').data(groups[i]).text(v=>Number.isFinite(v)?d3.format('.3f')(v):'—').attr('title',v=>Number.isFinite(v)?String(v):'边界外')
  })
 }
 // Keep the local viewport stationary until the next patch would leave it.
 function prepareLens(a){
  const {left,top,width,side}=state.kernel
  const pad=width>>1,span=Math.min(side+2*pad,width===7?17:9)
  const out=Math.min(a.w,9),x=pos%a.w,y=Math.floor(pos/a.w),old=state.lens
  const origin=(v,previous,extent,limit,margin,low=0)=>{
   if(previous!=null&&v>=previous&&v+margin<=previous+extent)return previous
   return Math.max(low,Math.min(limit-extent,v-Math.floor((extent-margin)/3)))
  }
  const l=state.lens={
   span,out,
   ix:origin(left,old?.ix,span,side+pad,width,-pad),
   iy:origin(top,old?.iy,span,side+pad,width,-pad),
   ox:origin(x,old?.ox,out,a.w,1),oy:origin(y,old?.oy,out,a.w,1)
  }
  l.patch=canvas(480);l.result=canvas(480)
  function grid(c,image,x0,y0,n,limit){
   const g=c.getContext('2d'),s=480/n
   g.imageSmoothingEnabled=false
   g.fillStyle='#e1e5ec';g.fillRect(0,0,480,480)
   g.drawImage(image,-x0*s,-y0*s,limit*s,limit*s)
   g.strokeStyle='#ffffffaa';g.lineWidth=1.6
   for(let i=0;i<n;i++)for(let j=0;j<n;j++){
    g.strokeRect(i*s,j*s,s,s)
    if(x0+i<0||y0+j<0||x0+i>=limit||y0+j>=limit){
     g.fillStyle='#737e91';g.font='17px sans-serif';g.textAlign='center';g.fillText('0',(i+.5)*s,(j+.68)*s)
    }
   }
  }
  grid(l.patch,$('.source canvas'),l.ix,l.iy,span,side)
  grid(l.result,a.image,l.ox,l.oy,out,a.w)
  $('#where').textContent='中心　'+(top+pad+1)+' 行　'+(left+pad+1)+' 列'
 }
 function drawLens(a,t,current,q,sliding){
  const l=state.lens,{width,left,top,stride}=state.kernel
  const g=$('#patch').getContext('2d'),s=480/l.span
  const x=pos%a.w,y=Math.floor(pos/a.w)
  const move=sliding&&state.running&&!reducedMotion.matches&&x<a.w-1&&left+stride+width<=l.ix+l.span?d3.easeCubicInOut(Math.max(0,(t-.88)/.12)):0
  const u=(left-l.ix+stride*move)*s,v=(top-l.iy)*s
  g.drawImage(l.patch,0,0)
  g.fillStyle='rgba(249,145,32,.14)';g.fillRect(u,v,width*s,width*s)
  g.lineWidth=2;g.strokeStyle='#c56811'
  for(let i=0;i<width*width;i++){
   const dx=u+(i%width)*s,dy=v+Math.floor(i/width)*s
   if(i>=current&&i<current+(sliding?width:1)){
    g.fillStyle='rgba(255,172,58,.72)';g.fillRect(dx,dy,s,s)
   }
   g.strokeRect(dx,dy,s,s)
  }
  g.strokeStyle='#f38217';g.lineWidth=5;g.strokeRect(u,v,width*s,width*s)
  const h=$('#written').getContext('2d'),b=480/l.out,col=x-l.ox,row=y-l.oy
  h.drawImage(l.result,0,0)
  const written=q>=.85
  h.fillStyle='rgba(255,255,255,.86)'
  h.fillRect((col+Number(written))*b,row*b,480,b)
  h.fillRect(0,(row+1)*b,480,480)
  h.strokeStyle=written?'#2548a3':'#f38217';h.lineWidth=5
  h.strokeRect(col*b+2,row*b+2,b-4,b-4)
  const value=plane(a.t,a.ch)[pos]
  const summed=Math.min(width*width,current+(sliding?width:1))
  $('.sumLink strong').textContent=fmt(state.accum[summed-1])
  $('.sumLink').classList.toggle('complete',q>=.01)
  $('.sumLink b').style.opacity=written?'1':'.25'
  $('#writtenVal').textContent=written?'写入　'+fmt(value):'待写入　'+(y+1)+' 行　'+(x+1)+' 列'
 }

 function pickTerm(index){
  haltScan();state.loop=false
  const len=state.kernel.width**2
  const i=Math.max(0,Math.min(len,index))
  state.phase=i===len?1:(i+.01)*850/duration()
  animate(state.phase)
 }
 function duration(){
  // Keep the reading time per multiplication independent of kernel size.
  return state.conv?(state.loop?3400:state.kernel.width**2*850+2400):state.cells.length?5400:2800
 }
 function renderTerm(i){
  const {vals,weights,products,width,left,top,side}=state.kernel
  const len=width*width,done=i===len
  state.term=i
  const r=Math.min(i,len-1),col=r%width,row=Math.floor(r/width)
  const x=left+col,y=top+row,pad=x<0||y<0||x>=side||y>=side
  $('#termIndex').textContent=done?'已完成 '+len+' 项':'第 '+(i+1)+' / '+len+' 项　·　核内第 '+(row+1)+' 行，第 '+(col+1)+' 列'
  $('#termPrev').disabled=i===0
  $('#termNext').disabled=done
  const line=d('#termLine')
  const data=[
   [pad?'输入 · 补零':'输入 · 第 '+(y+1)+' 行 '+(x+1)+' 列',vals[r]],
   ['权重',weights[r]],['本项乘积',products[r]],['此前累加',r?state.accum[r-1]:0],[done?'本通道合计':'累加结果',state.accum[r]]
  ]
  line.selectAll('div').data(data).join('div').html(([name,v],j)=>'<small>'+name+'</small><strong>'+d3.format('.6f')(v)+'</strong>')
  state.live.text(done?'通道求和与偏置':'逐项相乘 · 按行累加')
 }
 function animate(t){
  const a=tiles[state.index],w=a.w
  const len=state.conv?state.kernel.width**2:9
  const sliding=state.conv&&state.loop
  const elapsed=t*duration()
  const current=sliding?Math.min(len,Math.max(0,Math.floor((t-.13)/.43*state.kernel.width))*state.kernel.width):state.conv?Math.min(len,Math.floor(elapsed/850)):Math.min(len,Math.floor(t/.66*len))
  const q=sliding?Math.max(0,(t-.56)/.32):state.conv?Math.max(0,(elapsed-len*850)/2400):state.cells.length?Math.max(0,(t-.66)/.34):t
  if(current!==state.lastTerm){
   state.lastTerm=current
   if(state.conv){
    renderTerm(current)
    if(sliding){
     const width=state.kernel.width, row=Math.min(width,current/width+1)
     $('#termIndex').textContent='卷积核 '+width+' × '+width
     state.live.text(t<.56?'第 '+row+' 行 · 对应位置相乘':'本通道合计　'+fmt(state.accum[len-1]))
    }
   }
   else if(state.cells.length){
    const total=state.accum[Math.min(len-1,current)]
    state.live.text('当前最大值　'+Math.min(len,current+1)+' / '+len+'　'+(Number.isFinite(total)?fmt(total):'—'))
   }else state.live.text(t<.45?'读取输入':t<.85?'计算中':'已写入输出')
   state.cells.forEach((el,i)=>{
    const l=i%len
    el.classList.toggle('lit',sliding?l>=current&&l<current+state.kernel.width:current===l)
    el.classList.toggle('best',a.id==='pool'&&current===len&&l===state.winner)
    el.style.opacity=i>=2*len&&l>current+(sliding?state.kernel.width-1:0)?'.16':'1'
   })
  }
  state.steps.forEach((el,i)=>el.classList.toggle('pending',q<(i+1)/state.steps.length*.85))
  a.value.style('opacity',q<.85?.18:1)
  if(state.conv){
   $('#termLine').hidden=!!sliding
   drawLens(a,t,current,q,sliding)
  }
  a.ctx.drawImage(a.image,0,0)
  if(state.running&&state.loop){
   const p=pos+(q>=.85?1:0),r=Math.floor(p/w)
   a.ctx.fillStyle='rgba(255,255,255,.87)'
   a.ctx.fillRect(p%w,r,w,1);a.ctx.fillRect(0,r+1,w,w)
  }
 }
 function run(loop,resume=false){
  haltScan()
  state.running=true;state.loop=loop;state.lastTerm=-1;if(!resume)state.phase=0
  animate(state.phase)
  let last=performance.now()
  if(loop||!state.conv)$('#scanPlay').textContent='Ⅱ 暂停'
  else $('#termPlay').textContent='Ⅱ 暂停本格'
  function tick(now){
   const delta=Math.min(100,now-last);last=now
   state.phase+=delta*parseFloat($('#rate').value)/duration()
   if(state.phase>=1){
    if(!loop||pos===tiles[state.index].w**2-1){haltScan();state.phase=1;animate(1);return}
    pos++;state.phase=0;paint()
   }else animate(state.phase)
   state.frame=requestAnimationFrame(tick)
  }
  state.frame=requestAnimationFrame(tick)
 }
 function seek(p){
  haltScan();state.loop=false;pos=Math.max(0,Math.min(+$('#pixel').max,p));state.phase=1;paint()
 }
 $('#pixel').oninput=e=>seek(+e.target.value)
 $('#prevPixel').onclick=()=>{seek(pos-1);if(!reducedMotion.matches)run(false)}
 $('#nextPixel').onclick=()=>{seek(pos+1);if(!reducedMotion.matches)run(false)}
 function toggle(loop){
  if(state.running&&(loop===state.loop||!state.conv)){
   haltScan()
   $(loop||!state.conv?'#scanPlay':'#termPlay').textContent='▶ 继续播放'
   return
  }
  if(loop&&pos===+$('#pixel').max&&state.phase>=1)seek(0)
  run(loop,state.loop===loop&&state.phase>0&&state.phase<1)
 }
 $('#scanPlay').onclick=()=>toggle(true)
 choose(selection?selection.step:(k?1:0))
 selection=null
}

init().catch(fail)
