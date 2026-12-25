// The graph and inspector share ONNX coefficient offsets with the sliding-window view.
const kernelMap = new Map(kernelSpecs.map(layer => [layer.key, layer]))
const bank = { key:'initial', input:0, output:0, folded:false, axis:'output', page:0 }
const layerName = l => l.block ? title(l.block)+' · '+['卷积 1','卷积 2','捷径投影'][l.step] : '首层卷积'
const rgbName = (l,i) => l.block ? String(i+1) : ['R 红','G 绿','B 蓝'][i]
function kernelSlice(l, out, inc, folded) {
 const area=l.size*l.size, offset=(out*l.inc+inc)*area
 const scale=folded?1:l.scale[out]
 return Array.from(coeff(l.key+'W').subarray(offset,offset+area),v=>v/scale)
}
const weightColor=d3.scalePow().exponent(.5).domain([-1,0,1]).range(['#bb6025','#faf9f6','#244e99']).clamp(true)
function kernelCanvas(values,size,maximum){
 const c=canvas(size),g=c.getContext('2d')
 values.forEach((v,i)=>{
  g.fillStyle=weightColor(v/(maximum||1))
  g.fillRect(i%size,Math.floor(i/size),1,1)
 })
 return c
}
function architecture(){
 const svg=d('#scheme').attr('viewBox','0 0 1480 235')
 svg.selectAll('*').remove()
 const path=(str,skip=false)=>svg.append('path').attr('d',str).attr('class',skip?'route shortcut':'route')
 const label=(x,y,t,size=13)=>text(svg,x,y,t,size)
 function node(key,x,y){
  const l=kernelMap.get(key),v=kernelSlice(l,0,0,bank.folded)
  const g=action(svg.append('g').attr('class','layer').attr('data-key',key),layerName(l),()=>selectKernel(key))
  g.append('rect').attr('x',x-24).attr('y',y-24).attr('width',48).attr('height',48).attr('rx',3)
  g.append('image').attr('x',x-19).attr('y',y-19).attr('width',38).attr('height',38)
   .attr('href',kernelCanvas(v,l.size,d3.max(v,Math.abs)).toDataURL())
  text(g,x,y+42,l.size+' × '+l.size,12)
  g.append('title').text(layerName(l)+'　'+l.inc+' → '+l.out+' 通道')
 }
 path('M30 110 H1339')
 for(const x of [158,301,446,591,736,881,1026,1171,1316]){
  svg.append('path').attr('d','M'+x+' 106l6 4 -6 4Z').attr('fill','#5876a2')
 }
 label(80,21,'输入与下采样',15)
 label(80,43,'224 → 112 → 56')
 svg.append('image').attr('x',4).attr('y',90).attr('width',40).attr('height',40).attr('href',img.toDataURL())
 label(24,152,'RGB',12)
 node('initial',83,110)
 svg.append('rect').attr('x',121).attr('y',84).attr('width',32).attr('height',52).attr('fill','#edf1f7')
 label(137,107,'最大',12);label(137,122,'池化',12)
 for(let i=1;i<=8;i++){
  const left=166+(i-1)*145, end=left+127
  if(i%2){
   const stage=(i+1)/2,n=56/2**(stage-1)
   label(left+135,21,'阶段 '+stage,15)
   label(left+135,43,n+' × '+n+'　·　'+64*2**(stage-1)+' 通道')
   svg.append('path').attr('d','M'+(left-5)+' 4v218').attr('class','divider')
  }
  const mid=left+63
  label(mid,73,title(i),12)
  const depth=shortcut(i)?187:175
  path('M'+left+' 110V'+(depth-8)+'q0 8 8 8H'+(end-8)+'q8 0 8 -8V110',true)
  if(shortcut(i))node('s'+i,mid,depth)
  else label(mid,195,'恒等捷径',12).attr('class','sub')
  node('c'+i,left+31,110);node('b'+i,left+91,110)
  svg.append('circle').attr('cx',end).attr('cy',110).attr('r',9).attr('fill','white').attr('stroke','#6c84ab')
  label(end,115,'+',15)
 }
 label(1410,21,'分类头',15);label(1410,43,'512 → 1,000')
 path('M1339 110H1476')
 for(const [i,name] of ['平均池化','全连接','Softmax'].entries()){
  const x=1360+i*46
  svg.append('rect').attr('x',x-13).attr('y',85).attr('width',26).attr('height',50).attr('fill',['#dae3f3','#9fb4dc','#48669d'][i])
  label(x,152,name,11)
 }
 d('#layerPicker').selectAll('option').data(kernelSpecs).join('option').attr('value',l=>l.key).text(layerName)
 $('#layerPicker').onchange=e=>selectKernel(e.target.value)
 $('#weightKind').value=bank.folded?'fold':'raw'
 $('#weightKind').onchange=e=>{bank.folded=e.target.value==='fold';architecture()}
 $('#bankAxis').onchange=e=>{bank.axis=e.target.value;bank.page=Math.floor(bank[bank.axis]/64);drawBank()}
 $('#bankPrev').onclick=()=>{bank.page--;drawBank()}
 $('#bankNext').onclick=()=>{bank.page++;drawBank()}
 $('#tryKernel').onclick=()=>{
  const l=kernelMap.get(bank.key)
  show('graph');inspect(l.block,bank.output,{step:l.step,source:bank.input})
 }
 selectKernel(bank.key,true)
}
function selectKernel(key,keep=false){
 const l=kernelMap.get(key)
 if(!keep)Object.assign(bank,{key,input:0,output:0,page:0,axis:'output'})
 $('#layerPicker').value=key
 $('#bankAxis').value=bank.axis
 d('#scheme').selectAll('.layer').attr('aria-pressed',function(){return this.dataset.key===key})
 const node=$('#scheme [data-key="'+key+'"]')
 const box=node.getBoundingClientRect(),view=$('.schemeScroll').getBoundingClientRect()
 if(box.left<view.left||box.right>view.right)$('.schemeScroll').scrollLeft+=box.left-view.left-view.width/2
 for(const axis of ['input','output']){
  const s=d('#'+axis+'Index')
  s.selectAll('option').data(d3.range(axis==='input'?l.inc:l.out)).join('option').attr('value',i=>i)
   .text(i=>axis==='input'?rgbName(l,i):i+1)
  s.property('value',bank[axis]).on('change',function(){
   bank[axis]=+this.value;bank.page=Math.floor(bank[bank.axis]/64);drawBank()
  })
 }
 const n=outputs[key].dims[2]
 $('#layerInfo').textContent=l.name+'　·　'+l.inc+' → '+l.out+' 通道　·　步幅 '+l.stride+'　·　填充 '+(l.size>>1)+'　·　输出 '+n+' × '+n+'　·　'+(l.inc*l.out*l.size*l.size).toLocaleString('en-US')+' 个卷积权重'
 drawBank()
}
function drawBank(){
 const l=kernelMap.get(bank.key),out=bank.axis==='output',total=out?l.out:l.inc
 const start=bank.page*64,end=Math.min(total,start+64)
 const slices=d3.range(total).map(i=>kernelSlice(l,out?i:bank.output,out?bank.input:i,bank.folded))
 const max=d3.max(slices,v=>d3.max(v,Math.abs))||1
 $('#weightRange').textContent='±'+d3.format('.3~g')(max)
 $('#bankPrev').disabled=!start;$('#bankNext').disabled=end>=total
 $('#pageLabel').textContent=(start+1)+'–'+end+' / '+total
 $('#bankHint').textContent=out?'固定输入 '+rgbName(l,bank.input)+'，每张小图对应一个输出通道。':'固定输出 '+(bank.output+1)+'，下方展示该滤波器的各输入通道切片。'
 $('#bankHint').textContent+=' 色深按权重绝对值的平方根映射，所有分页共用色阶。'
 d('#filters').selectAll('button').data(d3.range(start,end)).join('button')
  .attr('aria-pressed',i=>bank[bank.axis]===i)
  .each(function(i){this.replaceChildren(kernelCanvas(slices[i],l.size,max),out?i+1:rgbName(l,i))})
  .on('click',(_,i)=>{bank[bank.axis]=i;$('#'+bank.axis+'Index').value=i;drawBank()})
 const slice=slices[bank[bank.axis]]
 const format=v=>Math.abs(v)<.0001&&v!==0?v.toExponential(1):v.toFixed(4)
 d('#weightGrid').style('--ks',l.size).selectAll('span').data(slice).join('span')
  .style('background',v=>weightColor(v/max)).style('color',v=>Math.abs(v/max)>.66?'white':'#19263b')
  .attr('title',v=>String(v)).text(format)
 $('#weightGrid').classList.toggle('single',l.size===1)
 $('#kernelTitle').textContent='输入 '+rgbName(l,bank.input)+'  →  输出 '+(bank.output+1)
 $('#kernelNote').textContent=(l.size===1?'投影对同一位置的通道加权求和。':'一个输出滤波器含 '+l.inc+' 张 '+l.size+' × '+l.size+' 权重切片。')+
 (bank.folded?' 已合入批归一化，偏置为 '+fmt(coeff(l.key+'B')[bank.output])+'。':' 下方演示使用合入批归一化后的权重。')
}
function viewKernel(key,output,input){
 Object.assign(bank,{key,output,input,axis:'output',page:Math.floor(output/64),folded:true})
 show('structure')
 $('#structure').scrollIntoView({block:'start'})
}
