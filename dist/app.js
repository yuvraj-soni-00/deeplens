import {microSteps,walkHTML,derivation} from './derivations.js'
import {pass,models,range,example,acts,advance,evaluate,snapshot,sum} from './engine.js'
import {ico,esc,f,pct,value,btn,ib,select,num,field,note,title,plot,palette} from './ui.js'
import {lessons,foundations,theory} from './lessons.js'
import {position,canvas,inspector,phases,description} from './views.js'
import {labView,challenge,basics,compare,batchView} from './practice.js'
const $=id=>document.getElementById(id)
const dialog=$('dialog'),app=$('app')
const get=(key,defaultVal)=>{try{return JSON.parse(localStorage.getItem('lens.'+key))??defaultVal}catch{return defaultVal}}
const save=(key,v)=>{try{localStorage.setItem('lens.'+key,JSON.stringify(v))}catch{}}
const configs=Object.fromEntries(models.map(m=>[m,example(m)])),histories={}
const fresh=()=>({step:1,unit:0,cell:0,gate:'h',channel:0,edge:-1,zoom:1,pan:[0,0],fold:false,matrix:false,head:0,key:0,query:0,back:false,tab:0,full:false,historyIndex:0,reveal:false})
const s={...fresh(),unit:1,page:'model',model:'ANN',mode:get('mode','Beginner'),light:get('light',false),done:get('progress',[]),compact:false,menu:false,speed:1,play:false,lab:0,topic:0,quiz:0,question:0,answer:-1,solved:get('solved',[]),batchTime:0,opts:{}}
let c=configs.ANN,r,toastTimer,timer,trail=[]
const names=['Forward pass','Backpropagation','Training','Testing']
const model=()=>lessons[s.model]
const modes=['Beginner','Advanced','Revision']
function toast(text){
  clearTimeout(toastTimer);$('toast').textContent=text;$('toast').hidden=false
  toastTimer=setTimeout(()=>$('toast').hidden=true,3200)
}
function modal(name,body,wide=false){
  pause();stopWalk()
  dialog.className=wide?'wideDialog':''
  dialog.innerHTML=`<header><h2 id="dialog-title">${name}</h2>${ib('close','X','Close')}</header><div class="dialogBody">${body}</div>`
  if(!dialog.open)dialog.showModal()
  dialog.scrollTop=0
}
function nav(){
  const item=(cmd,label,icon,on)=>btn(cmd,'<span>'+label+'</span>',icon,'navitem '+(on?'current':''),label)
  return `<aside class="sidebar"><div class="brand"><img src="./assets/lens.svg" alt="">DeepLens${ib('menu','X','Close menu','mobile')}</div>
  <div class="navscroll"><div class="navlabel">Learn</div>
  ${item('page:basics','Fundamentals','BookOpen',s.page==='basics')}
  <div class="navlabel">Architectures</div>
  ${models.map(m=>item('model:'+m,m,lessons[m].icon,s.page==='model'&&m===s.model)).join('')}
  <div class="navlabel">Practice</div>
  ${item('page:labs','Playgrounds','FlaskConical',s.page==='labs')}
  ${item('page:compare','Compare models','Columns2',s.page==='compare')}
  ${item('page:quiz','Knowledge check','ListChecks',s.page==='quiz')}</div>
  <div class="sidefoot">${btn('progress',`<span>Learning progress</span><small>${s.done.length}/6</small>`,'ChartNoAxesCombined','progress')}<div class="track"><div style="width:${100*s.done.length/6}%"></div></div></div></aside>${s.menu?'<button class="scrim" data-do="menu" aria-label="Close menu"></button>':''}`
}
function top(){
  return `<header class="top"><div class="row">${ib('menu','PanelLeft','Toggle sidebar')}<span class="divider"></span><span class="crumb">${s.page==='model'?'Architectures':s.page==='basics'?'Learn':'Practice'}</span>${ico('ChevronRight',15)}<b>${s.page==='model'?s.model:({labs:'Playgrounds',compare:'Compare models',quiz:'Knowledge check',basics:'Fundamentals'})[s.page]}</b></div>
  <div class="row">${s.page==='model'?`<div class="seg modes">${modes.map((n,i)=>btn('mode:'+i,n,'',n===s.mode?'on':'')).join('')}</div><div class="modeSmall">${select('mode',modes,s.mode,'Learning mode')}</div>`:''}
  <span class="divider"></span>${ib('theme',s.light?'Moon':'Sun','Switch theme')}${ib('guide','CircleHelp','Quick guide')}</div></header>`
}
function header(){
  return `<div class="heading"><div><h1>${model().name}</h1><p>${model().intro}</p></div><div class="row">${btn('theory','Theory','BookOpen','outline')}${btn('config','Configure','SlidersHorizontal','outline')}</div></div>`
}
function controls(){
  const q=phases(r),i=position(r,s)
  return `<div class="transport"><div class="row buttons">${ib('reset','RotateCcw','Reset playback')}${ib('prev','StepBack','Previous step',s.step===0?'muted':'')}${ib('play',s.play?'Pause':'Play',s.play?'Pause':'Play steps','go')}${ib('next','StepForward','Next step')}</div>
   <div class="scrub"><input aria-label="Step" type="range" min="0" max="${q.length-1}" value="${s.step}" data-field="step" style="--fill:${s.step/(q.length-1)*100}%"></div>
   <small>${s.step+1} / ${q.length}</small>${select('speed',['0.5×','1×','1.5×','2×'],s.speed+'×','Playback speed')}</div>
   <div class="stepcard">${ico('Lightbulb',19)}<div><strong>${q[i]}${s.back?' · backward':''}</strong><p>${description(r,s)}${s.mode==='Advanced'?' '+shapeText():''}</p></div></div>`
}
function shapeText(){
  return c.model==='ANN'?'Widths ['+r.layers.map(a=>a.length).join(', ')+']':r.steps?'Hidden state [1 × '+c.width+']':r.map?'Map ['+r.n+' × '+r.n+']':'Attention ['+c.words.length+' × '+c.words.length+']'
}
function visual(){
  const m=c.model
  return `<div class="workspace"><section class="panel mainpanel"><div class="panelbar"><div class="row">${ico('Workflow',19)}<h3>${s.back?'Gradient flow':'Network view'}</h3>${s.mode==='Advanced'?`<small>${Object.keys(r.params).length} parameters</small>`:''}</div><div class="row zoom">${r.layers?ib('layerMatrix','Table2','Layer matrix')+ib('boundary','ChartScatter','Decision boundary')+'<span class="divider"></span>':''}${ib('zout','Minus','Zoom out')}${btn('zreset',Math.round(s.zoom*100)+'%','','zoomlevel','Reset zoom and position')}${ib('zin','Plus','Zoom in')}<span class="divider"></span>${ib('full',s.full?'Minimize':'Maximize',s.full?'Exit full screen':'Full screen')}</div></div>
  ${canvas(r,s)}${controls()}</section>${inspector(r,s)}</div>`
}
function main(){
  if(s.page==='labs')return labView(s)
  if(s.page==='compare')return compare(s)
  if(s.page==='basics')return basics(s)
  if(s.page==='quiz')return challenge(s)
  if(s.mode==='Revision')return header()+revision()
  return header()+`<div class="tabs">${names.map((t,i)=>btn('tab:'+i,t,['Play','Undo2','ChartNoAxesCombined','ClipboardCheck'][i],s.tab===i?'on':'')).join('')}</div>${s.tab<=1?visual():experiment()}`
}
function render(){
  c=configs[s.model];r=pass(c)
  document.documentElement.className=s.light?'light':''
  app.className=[s.compact?'compact':'',s.menu?'open':'',s.full?'fullscreen':''].join(' ')
  app.innerHTML=nav()+`<main>${top()}<div class="content">${main()}</div></main>`
}
function revision(){
  return `<div class="workspace study"><section class="panel padded"><h2>Quick revision</h2>${theory(s.model,true)}${btn('derive','Gradient derivation','Sigma','outline')}</section><aside class="panel padded"><h3>Interview questions</h3>${model().quiz.map(([q,options,answer,why])=>`<details><summary>${q}</summary><p>${options[answer]}. ${why}</p></details>`).join('')}${btn('quizFor','Take the quiz','ListChecks','primary wide')}${btn('done',s.done.includes(s.model)?'Reviewed':'Mark reviewed','Check','outline wide')}</aside></div>`
}
function guide(){
  modal('Welcome to DeepLens',`<div class="reading"><p>These are small numerical simulations. Everything runs here in your browser. The numbers come from illustrative inputs and weights.</p><h3>Follow one signal</h3><ol><li>Choose an architecture. Use the play button to follow the computation, or use the left and right arrow keys.</li><li>Select a neuron, gate or patch. Use the table and scatter icons above the ANN to see its weight matrix and decision boundary. Select a number in the inspector to trace or edit it.</li><li>Switch to Backpropagation to see gradients instead of activations. Select a weight to preview an update.</li><li>Training has its own small example set. Testing uses the selected training snapshot without changing any weights.</li></ol><h3>Choose your depth</h3><p>Beginner explains each step. Advanced adds shapes, parameter counts and gradients. Revision brings the core equations and interview questions together.</p>${note('Drag the canvas to pan when zoomed in. Press Space to play or pause and Escape to leave full screen.')}${btn('page:basics','Start with fundamentals','BookOpen','primary')}</div>`)
}
function configure(){
  const m=c.model
  const inputs=(k,x,lab,min=-2,max=2)=>`<div class="numset">${x.map((v,i)=>field(lab+(i+1),num(k+':'+i,v,lab+(i+1),min,max))).join('')}</div>`
  const sel=(k,opts,label,v=c[k])=>field(label,select('cfg:'+k,opts,v,label))
  let body=''
  if(m==='ANN'){
    body+=sel('inputs',[1,2,3,4,5],'Input features',c.x.length)+inputs('x',c.x,'x')+sel('depth',[1,2,3],'Hidden layers',c.layers.length)+c.layers.map((n,j)=>sel('layer'+j,[1,2,3,4,5],'Hidden '+(j+1)+' width',n)).join('')
  }else if(m==='CNN'){
    body+=sel('channels',[1,3],'Input channels')+sel('k',[2,3],'Kernel width')+sel('stride',[1,2],'Stride')+sel('pad',[0,1],'Padding')+sel('pool',['Max','Mean','Flatten'],'Reduction')+'<small>Choose a pixel or filter entry on the canvas to edit it. RGB uses scaled copies of the first channel.</small>'
  }else if(m==='Transformer'){
    body+=field('Prompt · 1–8 words',`<input type="text" id="prompt" maxlength="90" value="${esc(c.words.join(' '))}">`)+sel('heads',[1,2,4],'Attention heads')+sel('mask',['On','Off'],'Causal mask',c.mask?'On':'Off')+sel('temp',[.5,1,1.5,2],'Temperature')
  }else{
    body+=sel('length',[2,3,4,5,6],'Timesteps',c.seq.length)+inputs('seq',c.seq,'x')+sel('width',[1,2,3],'Hidden units')
  }
  if(['ANN','CNN','RNN'].includes(m))body+=sel('act',['ReLU','Sigmoid','Tanh','Leaky ReLU','Linear'],'Activation')
  body+=sel('y',[0,1],m==='Transformer'?'Target · 1 mat, 0 rug':'Target label')+sel('lr',[.001,.01,.05,.1,.2,.5,1],'Learning rate')
  modal('Configure '+m,`<div class="reading"><p>Changes update the example and reset its training timeline. The training and test datasets have their own inputs and labels.</p>${body}<div class="row spread">${btn('defaults','Reset example','RotateCcw','outline')}${btn('apply','Done','Check','primary')}</div></div>`)
}
let walkTimer,walkIndex=0,walkId,walkItems
function stopWalk(){clearInterval(walkTimer);walkTimer=null}
dialog.addEventListener('close',stopWalk)
function showWalk(){
  dialog.querySelector('.dialogBody').innerHTML=walkHTML(walkId,walkIndex,walkItems,!!walkTimer)
}
function walk(id){
  walkIndex=0;walkId=id;walkItems=microSteps(r.nodes[id],s.back)
  modal('Step through the math',walkHTML(id,0,walkItems,false))
}
function trace(id,push=true){
  if(push&&trail.at(-1)!==id)trail.push(id)
  const a=r.nodes[id];if(!a)return
  let editable=a.op==='Parameter'||(a.op==='Input'&&!a.name.match(/^Pixel [23]/))
  const args=a.args.map((b,i)=>`<tr><td>${btn('trace:'+b.id,esc(b.name),'','link')}</td><td>${f(b.v,5)}</td><td>${f(a.ds[i],5)}</td><td>${f(a.ds[i]*a.g,5)}</td></tr>`).join('')
  const uses=a.uses.map(([u,d])=>`<div class="kv">${btn('trace:'+u.id,esc(u.name),'','link')}<code>${f(u.g,4)} × ${f(d,4)} = ${f(u.g*d,5)}</code></div>`).join('')
  const formulas={Multiply:'a × b',Sum:'Σ inputs',Sigmoid:'1 / (1 + exp(−z))',Tanh:'tanh(z)',ReLU:'max(0, z)',Softmax:'exp(sᵢ) / Σ exp(sⱼ)',Maximum:'max(inputs)',Complement:'1 − x','Leaky ReLU':'max(0.1z, z)',Linear:'1 × z'}
  const op=formulas[a.op]||a.op
  let steps=['Multiply','Sum'].includes(a.op)?a.args.map(x=>x.v<0?'('+f(x.v,5)+')':f(x.v,5)).join(a.op==='Sum'?' + ':' × '):op
  modal('Calculation trace',`<div class="reading">${trail.length>1?btn('traceback','Previous calculation','Undo2','outline'):''}<h3>${esc(a.name)} · ${esc(a.op)}</h3><div class="formula">${esc(steps)} = ${f(a.v,6)}<br>∂L / ∂value = ${f(a.g,6)}</div>
  ${microSteps(a,s.back).length>1?btn('walk:'+id,'Step through the math','CirclePlay','outline'):''}${editable?field('Edit value',num('edit:'+id,a.v,a.name,a.name.startsWith('Pixel ')?0:-4,a.name.startsWith('Pixel ')?1:4,.05))+btn('editDone:'+id,'Apply value','Check','primary'):''}
  ${a.op==='Parameter'?`<h3>One SGD step</h3><div class="formula">w′ = w − η × gradient<br>${f(a.v)} − ${c.lr} × (${f(a.g,5)}) = ${f(a.v-c.lr*a.g,5)}</div>${btn('one:'+id,'Apply to this weight','Check','outline')}`:''}
  ${args?`<h3>Inputs and local derivatives</h3><p>Choose an input to follow its calculation. Multiply the incoming gradient by the local derivative to get this path’s contribution.</p><div class="scroll"><table><tr><th>Input x</th><th>Value</th><th>∂out/∂x</th><th>Contribution</th></tr>${args}</table></div>`:''}
  ${uses?`<h3>Where the gradient comes from</h3><small>Downstream gradient × local derivative, summed over uses</small>${uses}`:''}
  ${note('Displayed values are rounded. The simulation uses full precision. Editing the example resets its training timeline.','Info')}</div>`)
}
function history(){
  return histories[c.model]??=[snapshot(c)]
}
function experiment(){
  const h=history(),snap=h[s.historyIndex],params=snap.params
  const hint=c.model==='ANN'?'High vs low feature values':c.model==='CNN'?'Vertical vs horizontal lines':c.model==='Transformer'?'Cat or kitten → mat (1), dog or puppy → rug (0)':'Positive vs negative sequences'
  const desc=row=>row.words?esc(row.words.join(' ')):row.image?(row.y?'Vertical':'Horizontal')+' · '+f(Math.max(...row.image)): (row.seq||row.x).join(', ')
  const cards=items=>`<div class="stats">${items.map(([k,v])=>`<div><small>${k}</small><strong>${v}</strong></div>`).join('')}</div>`
  const label=`<p>${hint}. Six training, two validation and four test samples.</p>`
  if(s.tab===3){
    const test=evaluate({...c,params},[8,9,10,11]),cm=[0,0,0,0]
    test.rows.forEach(t=>cm[t.y*2+t.guess]++)
    const [tn,fp,fn,tp]=cm,ratio=(a,b)=>b?pct(a/b):'—'
    return `<div class="workspace study"><section class="panel padded"><div class="row spread"><h2>Test set</h2>${btn('reveal',s.reveal?'Hide labels':'Reveal results','Eye','primary')}</div>${label}
    <div class="scroll"><table><tr><th>Input</th><th>p(1)</th><th>Predicted</th><th>Actual</th></tr>${test.rows.map(o=>`<tr><td>${desc(o)}</td><td>${pct(o.p)}</td><td>${o.guess}</td><td>${s.reveal?o.y:'?'}</td></tr>`).join('')}</table></div>
    ${s.reveal?cards([['Accuracy',pct(test.acc)],['Precision',ratio(tp,tp+fp)],['Recall',ratio(tp,tp+fn)],['F1',ratio(2*tp,2*tp+fp+fn)]]):note('At a threshold of 0.5, which samples will the model classify correctly? Reveal the labels to check.')}
    ${note('Testing freezes the parameters at update '+s.historyIndex+'. No gradients are applied. These tiny samples illustrate evaluation and cannot estimate real-world performance.','Lock')}</section>
    <aside class="panel padded"><h3>Confusion matrix</h3><p>Rows are actual classes. Columns are predictions.</p><div class="cm"><span></span><span>Pred 0</span><span>Pred 1</span>${[0,1].map(j=>`<span>True ${j}</span>${[0,1].map(k=>`<b class="${j===k?'yes':''}">${s.reveal?cm[j*2+k]:'?'}</b>`).join('')}`).join('')}</div><small>A dash means the denominator is zero.</small>${btn('tab:2','Training timeline','ChartLine','outline')}</aside></div>`
  }
  const d=snap.delta,N=6/c.batch
  return `<div class="workspace study"><section class="panel padded"><div class="row spread"><h2>Training simulation</h2>${ib('rewind','RotateCcw','Reset timeline')}</div>${label}
  ${cards([['Epochs completed',Math.floor(s.historyIndex/N)],['Updates',s.historyIndex],['Training loss',f(snap.train.loss)],['Validation loss',f(snap.valid.loss)]])}
  ${plot(['train','valid'].map((k,i)=>({name:i?'Validation':'Training',color:i?palette[1]:palette[4],data:h.slice(0,s.historyIndex+1).map(z=>z[k].loss)})),s.historyIndex?[0,'Update',s.historyIndex]:['Start'])}
  <div class="row center wrap">${ib('trainprev','StepBack','Previous update')}${btn('trainplay',s.play?'Pause':'Play',s.play?'Pause':'Play','primary')}${btn('trainstep','One batch','StepForward','outline')}${btn('epoch','One epoch','Repeat','outline')}</div>
  <small>Up to 30 updates per simulation. One epoch visits all six examples in batches of ${c.batch}.</small>
  <details><summary>See training samples</summary><table><tr><th>Sample</th><th>Input</th><th>Target</th><th>p(1)</th></tr>${snap.train.rows.map(t=>`<tr><td>${t.j+1}</td><td>${desc(t)}</td><td>${t.y}</td><td>${f(t.p)}</td></tr>`).join('')}</table></details></section>
  <aside class="panel padded"><h3>Simulation settings</h3>${[['lr','Learning rate',[.001,.01,.05,.1,.2,.5,1]],['batch','Batch size',[1,2,3,6]],['optimizer','Optimizer',['SGD','Adam']]].map(([k,l,arr])=>field(l,select('sim:'+k,arr,c[k],l))).join('')}
  <small>Changing settings restarts this simulation.</small>${d?`<h4>Batch ${snap.ids.map(j=>j+1).join(', ')}</h4><p>Largest absolute average gradient</p><div class="formula">${esc(d.k)}<br>g = ${f(d.g,5)}<br>${f(d.old,4)} − ${c.lr} × (${f(d.d,4)})<br>= ${f(d.value,5)}</div><small>${c.optimizer==='SGD'?'SGD uses the average batch gradient.':'Adam rescales the average gradient using corrected first and second moments.'}</small>`:note('Each batch runs a forward pass, calculates loss, propagates gradients and updates the parameters.')}
  ${btn('tab:3','Test this snapshot','ClipboardCheck','outline')}</aside></div>`
}

function pause(){clearInterval(timer);s.play=false;const b=app.querySelector('[data-do="play"],[data-do="trainplay"]');if(b){b.innerHTML=ico('Play')+(s.tab===2?'Play':'');b.title='Play';b.setAttribute('aria-label','Play')}}
function resetTimeline(){
  delete histories[c.model];s.historyIndex=0;s.reveal=false;pause()
}
function mark(){
  if(!s.done.includes(s.model)){s.done.push(s.model);save('progress',s.done);toast(s.model+' marked as reviewed')}
}
function stepTo(v){
  s.step=Math.max(0,Math.min(phases(r).length-1,v));s.edge=-1;s.gate='h'
  if(r.layers)s.unit=0
  if(r.heads)s.key=Math.min(s.key,s.query)
  if(r.map&&s.step===1)s.cell=0
  if(s.step===phases(r).length-1){pause();if(s.back)mark()}
}
function train(n){
  const h=history()
  for(let j=0;j<n&&s.historyIndex<30;j++){
    if(s.historyIndex===h.length-1){
      const next=advance(c,h.at(-1))
      if(!Number.isFinite(next.train.loss+next.valid.loss)||Object.values(next.params).some(x=>Math.abs(x)>1e5)){
        pause();toast('Updates diverged. Reduce the learning rate to continue.');return
      }
      h.push(next)
    }
    s.historyIndex++
  }
  if(s.historyIndex===30){pause();toast('End of simulation. Reset to try another setting.')}
}
function play(trainMode=false){
  if(s.play){pause();render();return}
  if(trainMode&&s.historyIndex===30)s.historyIndex=0
  if(!trainMode&&s.step===phases(r).length-1)stepTo(0)
  s.play=true;render()
  timer=setInterval(()=>{
    if(trainMode)train(1)
    else if(r.map&&position(r,s)===1&&s.cell+1<r.map.length)s.cell++
    else stepTo(s.step+1)
    render()
  },trainMode?730:(r.map?1000:2350)/s.speed)
}
function toStage(i){s.step=s.back?phases(r).length-1-i:i}
function inputsChanged(){
  resetTimeline();Object.assign(s,{unit:0,channel:0,edge:-1,head:0,gate:'h',cell:0,key:0,query:0})
  r=pass(c);s.step=Math.min(s.step,phases(r).length-1)
  if(c.model==='Transformer')s.query=c.words.length-1
}
function promptValue(){
  const input=$('prompt')
  if(!input)return true
  const words=input.value.trim().split(/\s+/).filter(x=>x)
  if(!words.length||words.length>8||words.some(t=>t.length>18)){
    input.setCustomValidity('Use 1 to 8 words of up to 18 characters each.');input.reportValidity();input.oninput=()=>input.setCustomValidity('');return false
  }
  if(words.join(' ')!==c.words.join(' ')){c.words=words;inputsChanged()}
  return true
}
function go(page){
  s.page=page;s.menu=false;s.full=false;dialog.close();scrollTo(0,0)
}
function changeMode(v){s.mode=v;save('mode',v);s.full=false}
function act(command){
  let [key,v,w,t]=command.split(':'),i=+v,j=+w
  if(key==='play'||key==='trainplay')return play(key==='trainplay')
  pause()
  if(key!=='trace'&&key!=='traceback')trail=[]
  switch(key){
    case 'page':go(v);break
    case 'model':
      Object.assign(s,fresh(),{model:v,step:v==='Transformer'?2:1,unit:v==='ANN'?1:0,query:configs[v].words.length-1,historyIndex:(histories[v]?.length||1)-1})
      go('model');break
    case 'theme':s.light=!s.light;save('light',s.light);break
    case 'menu':if(innerWidth<1000)s.menu=!s.menu;else s.compact=!s.compact;break
    case 'guide':return guide()
    case 'progress':return modal('Learning progress',`<div class="reading"><p>Finish a backward walkthrough or mark a revision sheet as reviewed. Progress is stored in this browser.</p>${models.map(m=>btn('model:'+m,m,s.done.includes(m)?'CircleCheck':lessons[m].icon,'outline')).join('')}<small>${s.solved.length} of 18 knowledge checks solved.</small></div>`)
    case 'theory':return modal(model().name,theory(s.model)+btn('derive','Gradient derivation','Sigma','outline wide')+btn('done','Mark reviewed','Check','primary'))
    case 'done':mark();dialog.close();break
    case 'boundary':return boundary()
    case 'probe':
      c.x[0]=j/8-1;if(c.x.length>1)c.x[1]=1-i/8
      dialog.close();stepTo(0);break
    case 'layerMatrix':return layerMatrix()
    case 'matrixLayer':toStage(i);s.unit=0;s.edge=-1;render();return layerMatrix()
    case 'config':case 'prompt':return configure()
    case 'apply':if(!promptValue())return;dialog.close();break
    case 'defaults':configs[s.model]=c=example(s.model);inputsChanged();stepTo(s.model==='Transformer'?2:1);dialog.close();break
    case 'close':dialog.close();break
    case 'mode':changeMode(modes[i]);break
    case 'tab':s.tab=i;s.back=i===1;s.full=false;s.reveal=false;stepTo(0);break
    case 'full':s.full=!s.full;break
    case 'zout':s.zoom=Math.max(.6,+(s.zoom-.2).toFixed(1));s.pan=[0,0];break
    case 'zin':s.zoom=Math.min(2.6,+(s.zoom+.2).toFixed(1));break
    case 'zreset':s.zoom=1;s.pan=[0,0];break
    case 'next':stepTo(s.step===phases(r).length-1?0:s.step+1);break
    case 'prev':stepTo(s.step-1);break
    case 'reset':stepTo(0);s.pan=[0,0];s.zoom=1;s.cell=0;break
    case 'unit':case 'edge':toStage(i);s.unit=j;s.edge=key==='edge'?+t:-1;break
    case 'trace':if(!dialog.open)trail=[];return trace(i)
    case 'traceback':trail.pop();return trace(trail.at(-1),false)
    case 'editDone':{
      const el=dialog.querySelector('input'),a=r.nodes[i]
      if(!el.value||+el.value<+el.min||+el.value>+el.max){el.setCustomValidity('Enter a number between '+el.min+' and '+el.max+'.');el.reportValidity();el.oninput=()=>el.setCustomValidity('');return}
      const n=+el.value
      if(a.op==='Parameter')c.params[a.name]=n
      else if(a.name.startsWith('Pixel'))c.image[r.images[0].indexOf(a)]=n
      else c[c.model==='ANN'?'x':'seq'][+a.name.slice(1)-1]=n
      resetTimeline();dialog.close();break
    }
    case 'walk':return walk(i)
    case 'walkPrev':case 'walkNext':case 'walkReset':
      stopWalk();walkIndex=key==='walkReset'?0:Math.max(0,Math.min(walkItems.length-1,walkIndex+(key==='walkNext'?1:-1)));return showWalk()
    case 'walkPlay':
      if(walkTimer){stopWalk();return showWalk()}
      if(walkIndex===walkItems.length-1)walkIndex=0
      walkTimer=setInterval(()=>{walkIndex=Math.min(walkItems.length-1,walkIndex+1);if(walkIndex===walkItems.length-1)stopWalk();showWalk()},2350/s.speed)
      return showWalk()
    case 'derive':return modal('Gradient derivation',derivation(c.model))
    case 'architecture':return architecture()
    case 'context':s.context=i;return architecture()
    case 'archToken':s.archToken=i;return architecture()
    case 'one':{const a=r.nodes[i],next=a.v-c.lr*a.g;if(!Number.isFinite(next)||Math.abs(next)>10)return modal('Step too large',note('Lower the learning rate to keep this example in range.'));c.params[a.name]=next;resetTimeline();dialog.close();toast('Weight updated');break}
    case 'cell':s.cell=i;if(position(r,s)!==2)toStage(1);break
    case 'time':toStage(i+1);s.gate='h';break
    case 'gate':s.gate=v;toStage(Math.max(1,Math.min(position(r,s),r.steps.length)));break
    case 'fold':s.fold=!s.fold;break
    case 'batch':s.batchTime=0;return modal('Parallel sequences',batchView(s,c),true)
    case 'bt':s.batchTime=i;return modal('Parallel sequences',batchView(s,c),true)
    case 'mask':c.mask=!c.mask;resetTimeline();toStage(2);break
    case 'matrix':s.matrix=position(r,s)===2?!s.matrix:true;toStage(2);break
    case 'pair':s.query=i;s.key=j;break
    case 'query':s.query=i;s.key=Math.min(s.key,i);break
    case 'append':if(c.words.length>=8)return toast('Eight positions filled. Shorten the prompt to continue.');c.words.push(r.p.v>=.5?'mat':'rug');inputsChanged();toStage(2);break
    case 'trainstep':train(1);break
    case 'rewind':resetTimeline();break
    case 'trainprev':s.historyIndex=Math.max(0,s.historyIndex-1);break
    case 'epoch':train(6/c.batch);break
    case 'reveal':s.reveal=!s.reveal;break
    case 'compareTime':s.compareTime=i;break
    case 'topic':s.topic=i;break
    case 'lab':s.lab=i;s.opts={};go('labs');break
    case 'labsReset':s.opts={};break
    case 'quizFor':s.quiz=models.indexOf(s.model);s.question=0;s.answer=-1;go('quiz');break
    case 'question':s.quiz=i;s.question=j;s.answer=-1;break
    case 'answer':s.answer=i;{
      const key=s.quiz*3+s.question
      if(i===lessons[models[s.quiz]].quiz[s.question][2]&&!s.solved.includes(key)){s.solved.push(key);save('solved',s.solved)}
    }break
    case 'quizReset':s.solved=[];s.question=s.quiz=0;s.answer=-1;save('solved',s.solved);break
    default:return
  }
  render()
}
document.addEventListener('click',e=>{
  if(e.target===dialog){dialog.close();return}
  const el=e.target.closest('[data-do]');if(el&&!skipClick)act(el.dataset.do)
})
document.addEventListener('change',e=>{
  const el=e.target,id=el.dataset.field;if(!id)return
  const [k,key]=id.split(':'),i=+key,v=el.value;let n=+v
  if(k==='edit')return
  if(el.type==='number'){
    if(!v||!Number.isFinite(n))return render()
    n=Math.max(+el.min,Math.min(+el.max,n));if(n!==+v)el.value=n
  }
  const was=s.play;pause()
  switch(k){
    case 'speed':s.speed=parseFloat(v);if(was)return play();break
    case 'mode':changeMode(v);break
    case 'step':stepTo(n);break
    case 'unit':s.unit=+v.split(' ')[1]-1;break
    case 'head':s.head=+v.split(' ')[1]-1;break
    case 'time':toStage(n);break
    case 'channel':s.channel=Math.max(0,['Red','Green','Blue'].indexOf(v));break
    case 'cfg':
      if(!promptValue())return
      if(key==='depth')c.layers=range(n,j=>c.layers[j]||3)
      else if(key==='inputs')c.x=range(n,j=>c.x[j]??.5)
      else if(key==='length')c.seq=range(n,j=>c.seq[j]??.25)
      else if(key.startsWith('layer'))c.layers[+key.slice(5)]=n
      else c[key]=key==='mask'?v==='On':isNaN(n)?v:n
      if(['depth','inputs','k','channels','width','layer0','layer1','layer2','pool','pad','stride'].includes(key))c.params={}
      inputsChanged();render();configure();return
    case 'x':case 'seq':c[k][i]=n;resetTimeline();break
    case 'edit':return
    case 'sim':c[key]=isNaN(n)?v:n;resetTimeline();break
    case 'opt':s.opts[key]=isNaN(n)?v:n;break
    case 'question':s.quiz=models.indexOf(v);s.question=0;s.answer=-1;break
    case 'compare':s[key]=v;break
    default:return
  }
  render()
})
let drag=null,skipClick=false
document.addEventListener('pointerdown',e=>{
  skipClick=false
  if(!e.target.closest('#board')||e.target.closest('button,select,input,[data-do]')||s.zoom<=1)return
  drag=[e.clientX-s.pan[0],e.clientY-s.pan[1]]
})
document.addEventListener('pointermove',e=>{
  if(!drag)return
  const board=$('board');if(!board)return
  const limit=(v,d)=>Math.max(-d,Math.min(d,v))
  s.pan=[limit(e.clientX-drag[0],board.clientWidth*(s.zoom-1)/2),limit(e.clientY-drag[1],board.clientHeight*(s.zoom-1)/2)]
  board.firstChild.style.transform=`translate(${s.pan[0]}px,${s.pan[1]}px) scale(${s.zoom})`;skipClick=true
})
for(const ev of ['pointerup','pointercancel'])document.addEventListener(ev,()=>{drag=null;setTimeout(()=>skipClick=false,0)})
document.addEventListener('keydown',e=>{
  if(dialog.open||e.target.matches('input,select,textarea'))return
  if(e.key==='Escape'){if(s.full)act('full');else if(s.menu)act('menu');return}
  if(e.target.closest('[role=button]')&&['Enter',' '].includes(e.key)){e.preventDefault();act(e.target.closest('[data-do]').dataset.do);return}
  if(s.page!=='model'||s.tab>1||s.mode==='Revision')return
  if(['ArrowLeft','ArrowRight',' '].includes(e.key)&&!e.target.matches('button')){e.preventDefault();act(e.key===' '?'play':e.key==='ArrowLeft'?'prev':'next')}
})
render()

// Separate fixed two-dimensional example contrasting attention masks and sources.
function architecture(){
  const mode=s.context||0,index=s.archToken??1
  const src=['The','cat','sleeps'],dst=['Start','Le','chat']
  const qWords=mode?dst:src,kWords=mode===1?dst:src
  const enc=[[1,.1],[.2,1],[-.6,.3]],dec=[[.3,.8],[.9,.2],[.1,1.1]]
  const q=(mode?dec:enc)[index],keys=mode===1?dec:enc
  const scores=keys.map((v,j)=>mode===1&&j>index?-Infinity:(v[0]*q[0]+v[1]*q[1])/Math.sqrt(2))
  const ex=scores.map(Math.exp),a=ex.map(x=>x/sum(ex))
  const subtext=['Every source word can use the whole source sentence. Queries, keys and values come from the encoder.','A decoder query can see itself and earlier target positions. Future positions are masked.','Each decoder query can read the entire encoder output. The target-side causal mask belongs to the preceding self-attention operation.'][mode]
  modal('Encoder and decoder',`<div class="reading"><p>A separate translation example with hand-set, two-dimensional vectors. The main lab runs the decoder-only example.</p>
   <div class="archmap"><div class="stack"><h4>Encoder</h4><span>Source embeddings</span>${btn('context:0','Self-attention','','outline '+(!mode?'yes':''))}<span>Feed-forward + skip paths</span><strong>Source memory</strong></div>
   <div class="stack"><h4>Decoder</h4><span>Shifted target embeddings</span>${btn('context:1','Masked self-attention','','outline '+(mode===1?'yes':''))}${btn('context:2','Cross-attention','','outline '+(mode===2?'yes':''))}<span>Feed-forward + skip paths</span><strong>Next word</strong></div></div>
   ${note(subtext)}<h4>Select a query</h4><div class="row">${qWords.map((w,j)=>btn('archToken:'+j,w,'',index===j?'primary':'outline')).join('')}</div>
   <div class="formula">q = [${q.join(', ')}] · score = q · k / √2</div>
   <table><tr><th>Word</th><th>Key</th><th>Score</th><th>Softmax</th></tr>${keys.map((k,j)=>`<tr><td>${kWords[j]}</td><td>[${k.join(', ')}]</td><td>${isFinite(scores[j])?f(scores[j]):'Masked'}</td><td>${pct(a[j])}</td></tr>`).join('')}</table></div>`,true)
}

// Slice the current dense classifier along two inputs, fixing all remaining features.
function boundary(){
  const n=17
  const points=range(n,row=>range(n,col=>{
    const x=c.x.slice()
    x[0]=col/8-1
    if(x.length>1)x[1]=1-row/8
    const {p}=pass(c,{x})
    return `<button data-do="probe:${row}:${col}" style="--shade:${p.v>=.5?'var(--mint)':'var(--violet)'};--strength:${25+Math.abs(p.v-.5)*145}%" title="x₁ = ${x[0]}${x.length>1?', x₂ = '+x[1]:''} · p = ${f(p.v)}" aria-label="Sample ${row+1}, ${col+1}, p = ${f(p.v)}"></button>`
  }).join('')).join('')
  modal('Decision boundary',`<div class="reading"><p>Each tile is a forward pass with the current weights. Select a tile to load that input into the network.</p>
  <div class="surfacePlot"><div class="axisY">${c.x.length>1?'x₂ · −1 to +1':'Same input across rows'}</div><div class="map2d">${points}</div><div class="axisX">x₁ · −1 to +1</div></div>
  <div class="legend"><span style="--color:var(--violet)">p &lt; 0.5</span><span style="--color:var(--mint)">p ≥ 0.5</span></div>
  ${note('Brighter tiles mean more confident predictions. Other features stay fixed. A single color means every point in this slice gets the same class.')}</div>`)
}
function layerMatrix(){
  const k=Math.max(1,Math.min(position(r,s),r.layers.length-1))
  const layer=r.layers[k],inputs=r.layers[k-1]
  const cells=layer.map(a=>`<tr><th>${a.name}</th>${a.dense.w.map(w=>`<td>${value(w,s.back)}</td>`).join('')}<td>${value(a.dense.b,s.back)}</td><td>${value(a,s.back)}</td></tr>`).join('')
  modal(s.back?'Parameter gradients':'Layer matrix',`<div class="reading">
  <div class="row wrap">${r.layers.slice(1).map((l,i)=>btn('matrixLayer:'+(i+1),i===r.layers.length-2?'Output':'Hidden '+(i+1),'',k===i+1?'primary':'outline')).join('')}</div>
  <p>${s.back?'Every entry below is a loss derivative. Select one to see how the reverse pass arrived at it.':'Each row belongs to one receiving neuron. Multiply its weights by the input column, add the bias and apply the activation.'}</p>
  <div class="formula">x = [${inputs.map(a=>f(a.v)).join(', ')}]ᵀ<br>W [${layer.length} × ${inputs.length}] · x [${inputs.length} × 1] + b [${layer.length} × 1]</div>
  <div class="scroll"><table><tr><th>Neuron</th>${inputs.map((_,i)=>'<th>w'+(i+1)+'</th>').join('')}<th>Bias</th><th>${s.back?'∂L/∂a':'Output'}</th></tr>${cells}</table></div>
  ${note('The diagram uses rounded values. Click any entry to inspect it at higher precision.')}</div>`,true)
}
