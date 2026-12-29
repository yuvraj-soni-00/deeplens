import {microSteps} from './derivations.js'
import {range,sum,acts} from './engine.js'
import {ico,esc,btn,ib,f,pct,palette as colors,value,title,sub,note,select,plot} from './ui.js'
const [blue,purple,pink,orange,mint,red]=colors
const group=a=>a.join('')
const roll=(n,fn)=>group(range(n,fn))
const rows=a=>a.map(([k,v])=>`<div class="kv"><span>${k}</span><b>${v}</b></div>`).join('')
const badge=(name,color=purple)=>`<div class="badge" style="--t:${color}"><i></i>${name}</div>`
const equation=(k,v)=>`<div class="eq"><span>${k}</span>${v}</div>`
const seq=m=>['RNN','LSTM','GRU'].includes(m)
export function phases(r){
  const {c}=r
  const labels=c.model==='ANN'?r.layers.slice(0,-1).map((_,i)=>i?'Hidden layer '+i:'Input layer'):
    c.model==='CNN'?['Input image','Convolution','Activation',c.pool==='Flatten'?'Flatten':'Global pooling']:
    seq(c.model)?['Initial state',...c.seq.map((_,i)=>'Timestep '+(i+1))]:
    ['Embeddings','Q, K, V','Self-attention','Join heads','Feed-forward']
  return labels.concat('Output layer','Loss')
}
export function position(r,s){
  const count=phases(r).length
  return s.back?count-1-s.step:s.step
}
export function description(r,s){
  const i=position(r,s),q=phases(r),m=r.c.model
  if(i===q.length-1)return s.back?'Begin with ∂L/∂L = 1. Pass the loss gradient back through the prediction.':'Compare the prediction with the target using binary cross-entropy.'
  if(i===q.length-2)return s.back?'Sigmoid and cross-entropy combine to give the logit gradient p − y.':'The sigmoid converts the output score to a probability between 0 and 1.'
  if(m==='ANN'){
    if(!i)return s.back?'Each input gradient sums all paths into the first hidden layer.':'Each blue node holds one input feature. Select a node to edit it.'
    return s.back?'Add gradients from the next layer, then multiply by the local activation derivative.':'Each neuron weighs its inputs, adds a bias and applies '+r.c.act+'.'
  }
  if(m==='CNN')return (s.back?['Overlapping patches add their derivatives at each input pixel.','Each filter weight collects gradients from all patches.','Multiply the upstream gradient by the activation derivative.',r.c.pool==='Flatten'?'Reshape the gradient to the original map.':'Route gradients through the pooling operation.']:['Inspect the 5 × 5 input. Select a pixel to change its intensity.','The same filter moves over the grid. Select a map cell to move the patch.','Apply '+r.c.act+' to each filter score independently.','Turn the feature map into a vector for the output layer.'])[i]
  if(seq(m))return !i?(s.back?'The initial state is fixed. Shared weight gradients sum over every step.':'Start with zero memory. Each sample has its own state.'):s.back?'Follow the gradient to the previous state and the shared weights.':'Combine input x'+sub(i)+' with the previous state. Select a gate to inspect its calculation.'
  return (s.back?['Gradients reach the embedding table. Repeated words share entries.','Sum contributions through query, key and value projections.','Softmax couples each visible score to the others in its row.','Split the projected gradient across the heads and the residual path.','Add the shortcut gradient to the feed-forward gradient.']:['Give each word a vector and add its position signal.','Project each normalized input into query, key and value vectors.','Each query mixes visible value vectors. Select a row or a weight.','Concatenate the heads, project and add the original input.','Normalize each row, apply the MLP, then add the residual.'])[i]
}
function backward(a){
  const list=a.uses.slice(0,5)
  return `<h4>Gradient contributions</h4>${list.map(([next,d])=>`<div class="kv"><span>${esc(next.name)}</span>${value(next,true)} × ${f(d)}</div>`).join('')}${a.uses.length>5?`<small>+ ${a.uses.length-5} more paths in trace</small>`:''}${equation('∂L / ∂a',value(a,true,5))}`
}
function denseInfo(a,s){
  const {x,w,b,z,terms,fn}=a.dense
  if(s.back)return backward(a)+`<h4>Chain rule</h4><div class="formula">δ = ∂L/∂a × ${fn}′(z)<br>${f(a.g,5)} × ${f(a.ds[0])} = ${value(z,true,5)}</div><h4>Weight gradients</h4>${rows(w.map((q,j)=>['∂L/∂w'+sub(j+1),value(q,true,5)]))}`
  return `<h4>Weighted sum</h4><div class="notation">z = Σ wᵢxᵢ + b</div><div class="weights">${terms.map((t,i)=>`<div><small>x${sub(i+1)}</small>${value(x[i])}<span>×</span>${value(w[i])}<span>=</span>${value(t)}</div>`).join('')}</div>${b?`<div class="kv bias"><span>Bias (b)</span>${value(b)}</div>`:''}${equation('z',value(z,false,4))}${s.mode==='Advanced'?`<small>W row [1 × ${x.length}] · input [${x.length} × 1]</small>`:''}
  <h4>Activation · ${fn}</h4><div class="notation">${fn==='ReLU'?'max(0, '+f(z.v)+')':fn+'('+f(z.v)+')'} = <b>${value(a)}</b></div>`
}
function outputInfo(r,s,i){
  let a=i===phases(r).length-1?r.loss:r.p
  if(a===r.p&&a.dense)return [a,badge('Output neuron',orange)+denseInfo(a,s)]
  return [a,badge(a===r.p?'Output probability':'Loss function',orange)+rows([['Target (y)',r.c.y],['Prediction (p)',value(r.p)]])+`<div class="formula">L = −y ln p − (1−y) ln(1−p)<br>${r.c.y?'−ln('+f(r.p.v,5)+')':'−ln(1 − '+f(r.p.v,5)+')'} = ${value(r.loss,false,5)}</div>${s.back?backward(r.p)+equation('∂L / ∂logit',value(r.p.args[0],true,5)):note('A lower loss means the prediction is closer to the target.')}`]
}
export function inspector(r,s){
  const i=position(r,s),m=r.c.model,end=i>=phases(r).length-2,adv=s.mode==='Advanced'
  let a,body='',name='Neuron inspector'
  if(end&&!(r.layers&&s.edge>=0)){[a,body]=outputInfo(r,s,i);name=i===phases(r).length-1?'Loss inspector':'Output inspector'}
  else if(m==='ANN'){
    const j=Math.min(s.unit,r.layers[i].length-1)
    a=r.layers[i][j]
    body=badge(i?'Hidden '+i+' · Neuron '+(j+1):'Input '+(j+1),colors[i])
    if(s.edge>=0&&i){
      a=a.dense.w[s.edge]
      name='Weight inspector'
      const d=r.layers[i][j].dense
      body+=rows([['Input',value(d.x[s.edge])],['Weight',value(a)],['Contribution',value(d.terms[s.edge])]])+backward(a)+btn('unit:'+i+':'+j,'Return to neuron','Focus','lineBtn')
    }else if(!i)body+=equation('x'+sub(j+1),value(a))+note('Each example supplies one value for each feature. Select the number to edit this input.')+(s.back?backward(a):'')
    else body+=denseInfo(a,s)
  }else if(m==='CNN'){
    name='Filter inspector'
    const j=Math.min(s.cell,r.map.length-1),cell=r.map[j],d=cell.dense
    a=[d.x.find(x=>x.op==='Input')||r.images[0][0],d.z,cell,r.pool[Math.min(j,r.pool.length-1)]][i]
    body=badge('Patch '+(1+Math.floor(j/r.n))+', '+(1+j%r.n),blue)+`<h4>${r.c.k} × ${r.c.k} × ${r.c.channels} filter</h4><div class="notation">${d.w.length} products + 1 bias</div>`+rows([['Raw score',value(d.z)],[r.c.act,value(cell)],[r.c.pool,value(r.pool[Math.min(j,r.pool.length-1)])]])
    if(s.back)body+=backward(a)+note('A shared filter gets a contribution from every patch. Select a kernel entry for the total.')
    else body+=`<h4>Output size</h4><div class="formula">⌊(5 + 2 × ${r.c.pad} − ${r.c.k}) / ${r.c.stride}⌋ + 1 = ${r.n}</div>`+note('Select any kernel value to change the shared filter.')
  }else if(seq(m)){
    name='State inspector'
    const t=r.steps[Math.max(0,i-1)],u=Math.min(s.unit,r.c.width-1)
    a=!i?t.prev[u]:(t[s.gate]||t.h)[u]
    body=badge(i?'Time '+i+' · Unit '+(u+1):'Initial state',purple)
    if(!i)body+=note('Hidden states start at zero. We reuse the same weights at each time.')+equation('h₀',value(a))
    else if(a.dense)body+=denseInfo(a,s)
    else body+=`<h4>${s.gate==='c'?'Cell update':'Hidden state'}</h4><div class="formula">${m==='GRU'?'h = (1−z)h_prev + zg':s.gate==='c'?'c = f c_prev + i g':'h = o tanh(c)'}</div>`+rows(a.args.map(x=>[x.name,value(x)]))+equation(a.name,value(a))+(s.back?backward(a):note('Select any gate to unpack its inputs, weights and activation.'))
  }else{
    name='Token inspector'
    const row=Math.min(s.query,r.X.length-1),h=r.heads[s.head],j=Math.min(s.key,r.X.length-1)
    a=[r.X[row][0],r.q[row][0],h.att[row][j],r.res[row][0],r.out[row][0]][i]
    body=badge(esc(r.c.words[row])+' · Position '+(row+1),blue)
    if(i===2)body+=`<h4>${s.back?'Attention gradients':'Attention weights'}</h4>${h.att[row].map((v,k)=>`<button data-do="pair:${row}:${k}" class="weightbar ${j===k?'on':''}"><span>${esc(r.c.words[k])}</span><i><b style="width:${100*v.v}%"></b></i>${s.back?f(v.g):pct(v.v)}</button>`).join('')}<div class="formula">${a.op==='Masked'?'Future key · masked to 0':`Q · K / √${4/r.c.heads} = ${value(h.scores[row][j])}<br>Softmax weight = ${value(a)}`}</div>${equation('Mixed value [1]',value(h.mix[row][0],s.back))}`
    else body+=`<h4>Channel 1</h4>`+rows([['Embedding',value(r.emb[row][0])],['Input',value(r.X[row][0])],['Query',value(r.q[row][0])],['Key',value(r.k[row][0])],['Value',value(r.v[row][0])],['After attention',value(r.res[row][0])],['After MLP',value(r.out[row][0])]])+(s.back?backward(a):'')
  }
  return `<aside class="panel inspector">${title(name,'Scan')}<div class="inside">${body}${adv?`<div class="micro">${esc(a.op)} · gradient ${f(a.g,6)}</div>`:''}<div class="calcBtns">${microSteps(a,s.back).length>1?btn('walk:'+a.id,'Step through the math','CirclePlay','outline wide'):''}${btn('trace:'+a.id,'Trace calculation','SquareFunction','lineBtn wide')}${s.back?btn('derive','Gradient derivation','Sigma','link wide'):''}</div></div></aside>`
}
const drawable=(cmd,label,content,cls='')=>`<g role="button" tabindex="0" data-do="${cmd}" aria-label="${esc(label)}" class="object ${cls}"><title>${esc(label)}</title>${content}</g>`
function ann(r,s){
  const layers=r.layers,n=layers.length,L=Math.min(position(r,s),n-1),U=Math.min(s.unit,layers[L].length-1)
  const W=740,H=418,pad=85,step=(W-pad*2)/(n-1)
  const points=layers.map((layer,i)=>layer.map((a,j)=>({x:pad+step*i,y:229+(j-(layer.length-1)/2)*Math.min(105,326/layer.length),a})))
  let edges='',tags='',nodes='',labels='',defs=''
  points.forEach((col,i)=>{
    const color=i===n-1?orange:colors[i],x=col[0].x
    defs+=`<radialGradient id="ball${i}" cx=".32" cy=".20" r=".95"><stop offset="0" stop-color="${color}" stop-opacity=".32"/><stop offset="1" stop-color="${color}" stop-opacity=".07"/></radialGradient>`
    labels+=`<g transform="translate(${x},31)"><text fill="${color}" class="layername">${i===0?'Input':i===n-1?'Output':'Hidden '+i}</text><text y="21" class="layerdim">${s.mode==='Advanced'?`[1 × ${col.length}]`:col.length+' neuron'+(col.length===1?'':'s')}</text></g>`
    col.forEach(({a,x,y},j)=>{
      const active=i===L&&U===j,R=col.length>4?24:28
      if(i)points[i-1].forEach(({x:ax,y:ay},k)=>{
        const w=a.dense.w[k],hit=active&&(s.edge<0||s.edge===k),isPos=s.back?w.g>=0:w.v>=0
        const stroke=hit?(s.back?(isPos?red:mint):color):s.back?(isPos?red:mint):'url(#line'+i+')'
        const d=`M${ax} ${ay} C${ax+step*.4} ${ay} ${x-step*.4} ${y} ${x} ${y}`
        const flow=s.back?`M${x} ${y} C${x-step*.4} ${y} ${ax+step*.4} ${ay} ${ax} ${ay}`:d
        let sw=s.back?1.3+Math.min(4,Math.sqrt(Math.abs(w.g))*6):1.35+Math.min(Math.abs(w.v),1)*.9
        edges+=drawable('edge:'+i+':'+j+':'+k,'Weight '+f(w.v)+' · gradient '+f(w.g),`<path d="${d}" stroke="transparent" stroke-width="12"/><path stroke="${stroke}" d="${d}" opacity="${hit?1:s.back?.46:.47}" stroke-width="${hit?sw+1:sw}"/>${hit?`<circle r="4" fill="${s.back?stroke:'#e3daff'}" class="spark"><animateMotion dur="2.2s" begin="-${k*.57}s" path="${flow}" repeatCount="indefinite"/></circle>`:''}`,'wire')
        if(hit){
          const tx=ax+step*.425,ty=ay*.62+y*.38,lab=f(s.back?w.g:w.v,2),ww=Math.max(44,lab.length*9+10)
          tags+=drawable('trace:'+w.id,'Edit weight '+w.name,`<rect x="${tx-ww/2}" y="${ty-12}" rx="6" width="${ww}" height="24" stroke="${stroke}" stroke-opacity=".5" fill="var(--surface)"/><text x="${tx}" y="${ty+5}" fill="var(--ink)" class="numeric">${lab}</text>`)
        }
      })
      const v=s.back?a.g:a.v,lab=f(v,Math.abs(v)>=10?1:2)
      nodes+=drawable('unit:'+i+':'+j,`${a.name} · ${f(v,5)}`,`<g transform="translate(${x},${y})" style="--node:${color}">
        ${active?`<circle r="${R+7}" stroke="${color}" stroke-opacity=".64" stroke-width="1.5" fill="none"/><circle r="${R+4}" fill="${color}" opacity=".16" filter="url(#glow)"/>`:''}
        <circle r="${R}" fill="var(--base)"/><circle class="nodeface" fill="url(#ball${i})" r="${R}" stroke="${color}" stroke-width="${active?3:2}"/>
        <text y="5" class="numeric" style="font-size:${lab.length>5?12:15}px" fill="var(--ink)">${lab}</text>
        ${!i?`<text x="-48" y="5" class="id" fill="${color}">x${sub(j+1)}</text>`:''}
        ${i===n-1?`<text y="-43" fill="${color}" class="id">${s.back?'∂L/∂p':'ŷ'}</text>`:''}
        </g>`)
    })
    if(i)defs+=`<linearGradient id="line${i}" gradientUnits="userSpaceOnUse" x1="${x-step}" x2="${x}" y1="0" y2="0"><stop stop-color="${colors[i-1]}"/><stop offset="1" stop-color="${color}"/></linearGradient>`
  })
  return `<svg class="ann" viewBox="0 0 ${W} ${H}" aria-label="Fully connected layers. Select a neuron or a weight."><defs>${defs}<filter id="glow" x="-80%" y="-80%" width="260%" height="260%"><feGaussianBlur stdDeviation="9"/></filter></defs>${labels}<g fill="none">${edges}</g>${tags}${nodes}</svg>`
}
function grid(a,n,id,s,color,index=-1,active=[],cls=''){
  return `<div class="gridnum ${cls}" style="--n:${n};--t:${color}">${a.map((x,k)=>{
    let v=s.back?x.g:x.v
    return `<button class="${index===k?'picked':''} ${active.includes(x)?'lit':''}" style="--a:${8+Math.min(60,Math.abs(v)*48)}%;${v<0?'--t:var(--red)':''}" data-do="${id?id+':'+k:'trace:'+x.id}" title="${esc(x.name)} · ${f(v,5)}">${f(v,2)}</button>`
  }).join('')}</div>`
}
function cnn(r,s){
  const {c}=r,cell=r.map[s.cell],k=c.k,base=s.channel*k*k,i=position(r,s)
  return `<div class="diagram"><div class="row center">${select('channel',range(c.channels,j=>c.channels===1?'Grayscale':['Red','Green','Blue'][j]),c.channels===1?'Grayscale':['Red','Green','Blue'][s.channel],'Image channel')}<span class="muted">Stride ${c.stride} · Padding ${c.pad}</span></div>
  <div class="conv"><div><h4>Input · 5 × 5</h4>${grid(r.images[s.channel],5,'',s,blue,-1,cell.dense.x)}</div>
  <b>×</b><div><h4>Filter · ${k} × ${k}</h4>${grid(r.kernel.slice(base,base+k*k),k,'',s,purple)}</div>
  <b>=</b><div><h4>${i===1?'Scores':'Map'} · ${r.n} × ${r.n}</h4>${grid(i===1?r.map.map(a=>a.dense.z):r.map,r.n,'cell',s,mint,s.cell)}</div></div>
  <div class="pipeline">${btn('trace:'+cell.dense.z.id,'Score '+f(cell.dense.z.v),'Sigma')}${ico('ChevronRight')}${btn('trace:'+cell.id,c.act+' '+f(cell.v))}${ico('ChevronRight')}${btn('trace:'+r.pool[Math.min(s.cell,r.pool.length-1)].id,c.pool+' '+(c.pool==='Flatten'?r.pool.length+'D':f(r.pool[0].v)))}${ico('ChevronRight')}${btn('trace:'+r.p.id,'ŷ '+f(r.p.v))}</div>
  <div class="micro">${s.back?'Grid values are gradients · red indicates a negative derivative':'Each score includes the filter bias'+(c.channels===3?' and products across all three channels.':'.')}</div></div>`
}
function recurrent(r,s){
  const i=Math.min(r.steps.length-1,Math.max(0,position(r,s)-1)),t=r.steps[i],u=s.unit
  const n=r.c.model
  const gates=n==='RNN'?{h:'Hidden'}:n==='GRU'?{r:'Reset',z:'Update',a:'Candidate',h:'Hidden'}:{f:'Forget',i:'Input',a:'Candidate',c:'Cell',o:'Output',h:'Hidden'}
  const cell=(a,tag)=>`<div>${tag} ${value(a,s.back)}</div>`
  return `<div class="diagram recurrent">
    <div class="row center">${btn('fold',s.fold?'Unroll time':'Fold time','Repeat','outline')}${select('unit',range(r.c.width,j=>'Unit '+(j+1)),'Unit '+(u+1),'Hidden unit')}${btn('batch','Batch view','Rows3','outline')}</div>
    <div class="timesteps ${s.back?'reverse':''}">${s.fold?`<div class="fold">${ico('RefreshCcw',28)} ${n} · t = ${i+1} ${select('time',range(r.steps.length,j=>j+1),i+1,'Select timestep')}</div>`:r.steps.map((step,j)=>`${j?ico(s.back?'ArrowLeft':'ArrowRight',21):''}<button data-do="time:${j}" class="timestep ${i===j?'on':''}"><span>x${sub(j+1)} · ${f(s.back?step.x.g:step.x.v,2)}</span>${ico('ArrowLeft',15)}<b>${n}</b><span>h${sub(j+1)} · ${f(s.back?step.h[u].g:step.h[u].v,2)}</span></button>`).join('')}</div>
    <div class="cellbox"><div class="row spread"><h4>Inside t = ${i+1}</h4><small>${s.back?'Gradients':'Values'} · shared weights</small></div><div class="gateflow">${cell(t.prev[u],'h'+sub(i))}${n==='LSTM'?cell(t.old[u],'c'+sub(i)):''}${cell(t.x,'x'+sub(i+1))}</div>
    <div class="gates">${Object.entries(gates).map(([key,label],j)=>`<button style="--t:${colors[j]}" class="${s.gate===key?'on':''}" data-do="gate:${key}">${label}<strong>${f(s.back?t[key][u].g:t[key][u].v)}</strong></button>`).join('')}</div></div>
    <div class="micro">${n==='RNN'?'hₜ = φ(Wxₜ + Uhₜ₋₁ + b)':n==='GRU'?'hₜ = (1−z) hₜ₋₁ + z g':'cₜ = f cₜ₋₁ + i g   ·   hₜ = o tanh(cₜ)'}</div></div>`
}
function transformer(r,s){
  const {words,mask,heads}=r.c,w=words.length,i=position(r,s),h=r.heads[s.head],j=s.query
  const tokens=`<div class="tokenline">${words.map((word,k)=>btn('query:'+k,esc(word),'',j===k?'on':'')).join('')}</div>`
  let view=''
  if(i===2&&!s.matrix){
    const x=k=>(k+.5)*660/w
    view=tokens+`<svg class="attention" viewBox="0 0 660 206">${h.att.map((row,t)=>row.map((a,k)=>{
      const v=s.back?Math.abs(a.g):a.v,d=`M${x(k)} 3 C${x(k)} 115 ${x(t)} 91 ${x(t)} 203`
      return mask&&k>t?'':drawable('pair:'+t+':'+k,words[t]+' to '+words[k]+' '+pct(a.v),`<path d="${d}" stroke="${s.back&&a.g<0?red:colors[k%6]}" stroke-width="${2+Math.min(13,Math.sqrt(v)*11)}" fill="none" opacity="${j===t?.95:.29}"/>${j===t&&!s.back?`<circle r="3" fill="white"><animateMotion dur="3s" path="${d}" repeatCount="indefinite"/></circle>`:''}`)
    }).join('')).join('')}</svg>`+tokens
  }else if(i===2)view=`<div class="attgrid" style="--n:${w+1}"><span></span>${words.map(t=>'<span>'+esc(t)+'</span>').join('')}${h.att.map((row,t)=>btn('query:'+t,esc(words[t]),'',t===j?'on':'')+row.map((a,k)=>a.op==='Masked'?'<span>–</span>':`<button style="--a:${10+70*Math.sqrt(a.v)}%" class="${t===j&&k===s.key?'picked':''}" data-do="pair:${t}:${k}">${s.back?f(a.g):pct(a.v)}</button>`).join('')).join('')}</div>`
  else{
    const vectors=i===0?{'Word':r.emb,'Word + position':r.X}:i===1?{Query:r.q,Key:r.k,Value:r.v}:i===3?{'Joined heads':r.concat,'After projection + skip':r.res}:{'After attention':r.res,'ReLU':r.hidden,'After MLP + skip':r.out}
    view=tokens+`<div class="vectorlist">${Object.entries(vectors).map(([label,vec],t)=>`<div>${label}${grid(vec[j],vec[j].length,'',s,colors[t])}</div>`).join('')}</div>`
  }
  return `<div class="diagram"><div class="row center">${select('head',range(heads,k=>'Head '+(k+1)),'Head '+(s.head+1),'Head')}${btn('mask','Mask '+(mask?'on':'off'),mask?'Lock':'LockOpen','outline')}${btn('matrix',s.matrix?'Flow':'Matrix',s.matrix?'Waypoints':'Grid3X3','outline')}${btn('prompt','Prompt','Pencil','outline')}${btn('architecture','Encoder & decoder','Layers','outline')}</div>
  <div class="attentionbody">${view}</div><div class="row center">${btn('trace:'+r.p.id,'mat · '+pct(r.p.v),'','outline')}${btn('trace:'+r.p.id,'rug · '+pct(1-r.p.v),'','outline')}${btn('append','Append top token','Plus','outline')}</div><small>Two possible next tokens · illustrative embeddings</small></div>`
}
export function canvas(r,s){
  const m=r.c.model,content=m==='ANN'?ann(r,s):m==='CNN'?cnn(r,s):seq(m)?recurrent(r,s):transformer(r,s)
  return `<div class="board ${m==='ANN'?'neural':''}" id="board"><div class="drawing" style="transform:translate(${s.pan[0]}px,${s.pan[1]}px) scale(${s.zoom})">${content}</div></div>`
}

