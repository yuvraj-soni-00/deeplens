// An operation records its local partial derivatives. Each pass owns its tape.
// All constants and initial parameters are chosen examples, independent of any dataset.
export const range=(n,f=i=>i)=>Array.from({length:n},(_,i)=>f(i))
export const sum=a=>a.reduce((s,v)=>s+v,0)
export const sig=x=>1/(1+Math.exp(-x))
export const acts={ReLU:[x=>Math.max(0,x),x=>+(x>0)],Sigmoid:[sig,(_,y)=>y*(1-y)],Tanh:[Math.tanh,(_,y)=>1-y*y],Linear:[x=>x,()=>1],'Leaky ReLU':[x=>Math.max(.1*x,x),x=>x>0?1:.1],GELU:[x=>x*sig(1.702*x),x=>{let s=sig(1.702*x);return s+1.702*x*s*(1-s)}]}
export const models=['ANN','CNN','RNN','LSTM','GRU','Transformer']
export function example(model){
  return {model,x:[.8,.4,.6],layers:[4,3],act:model==='RNN'?'Tanh':'ReLU',y:1,params:{},lr:.1,optimizer:'SGD',batch:2,
    image:[0,0,1,0,0,0,.1,.9,.1,0,0,.2,1,.2,0,0,.1,.9,.1,0,0,0,.8,0,0],k:3,stride:1,pad:0,channels:1,pool:'Max',
    seq:[.6,-.3,.9,.4],width:1,words:['The','cat','sat','on','the'],heads:2,mask:true,temp:1}
}
export function pass(cfg,overrides={}){
  const c={...cfg,...overrides}, nodes=[],params={},r={nodes,params,c}
  function node(name,v,op='Constant',args=[],ds=[]){
    const a={id:nodes.length,name,v,op,args,ds,g:0,uses:[]}
    args.forEach((b,i)=>b.uses.push([a,ds[i]]))
    nodes.push(a)
    return a
  }
  function par(name,v){
    return params[name]??=node(name,c.params[name]??v,'Parameter')
  }
  const input=(name,v)=>node(name,v,'Input')
  const add=(name,...a)=>node(name,sum(a.map(x=>x.v)),'Sum',a,a.map(()=>1))
  const mul=(name,a,b)=>node(name,a.v*b.v,'Multiply',[a,b],[b.v,a.v])
  const scale=(name,a,s)=>node(name,a.v*s,'Scale × '+s.toFixed(4),[a],[s])
  const oneMinus=a=>node('1 − '+a.name,1-a.v,'Complement',[a],[-1])
  function act(name,z,fn){
    const [f,df]=acts[fn],v=f(z.v)
    return node(name,v,fn,[z],[df(z.v,v)])
  }
  function dense(name,x,w,b,fn){
    const terms=x.map((v,i)=>mul(name+' term '+(i+1),v,w[i]))
    const z=add('z · '+name,...terms,...b?[b]:[])
    const out=act(name,z,fn)
    out.dense={x,w,b,z,terms,fn};return out
  }
  const recipe=(i,j)=>[.5,-.3,.7,.2,-.45,.8,.35,-.25,.6][(i*5+3*j+j*j)%9]
  function readout(x,weights){
    return dense('Prediction',x,x.map((_,i)=>par('Output w'+(i+1),weights?.[i]??recipe(i,2))),par('Output bias',-.25),'Sigmoid')
  }
  let p
  if(c.model==='ANN'){
    let layer=c.x.map((v,i)=>input('x'+(i+1),v))
    r.layers=[layer]
    const w0=[[.4,.6,-.2],[.5,-.3,.8],[-.4,.7,.6],[.2,.5,.4]]
    const w1=[[.5,-.4,.7,.3],[.3,.6,-.2,.4],[-.2,.4,.3,.5]]
    c.layers.forEach((n,l)=>{
      layer=range(n,i=>{
        let key=`L${l+1} · N${i+1}`
        return dense(key,layer,layer.map((_,j)=>par(key+' w'+(j+1),[w0,w1][l]?.[i]?.[j]??recipe(i+j,l))),par(key+' bias',[.1,.1,.2,-.1,.05][i]),c.act)
      })
      r.layers.push(layer)
    })
    p=readout(layer,[.7,.5,-.4,.6,.3]);r.layers.push([p])
  }else if(c.model==='CNN'){
    const {k,pad,stride,channels}=c
    const n=Math.floor((5+2*pad-k)/stride)+1
    r.n=n
    r.images=range(channels,d=>c.image.map((x,i)=>input('Pixel '+(d+1)+' · '+(i+1),d===0?x:d===1?x*.6:x*.3)))
    r.kernel=range(channels*k*k,j=>par('K'+(1+Math.floor(j/k**2))+' · '+(j%k**2+1),(k===3?[-.25,.5,-.25][j%3]:[-.5,.5][j%2])/channels))
    const zero=node('Padding',0)
    r.map=range(n*n,i=>{
      let patch=r.kernel.map((_,j)=>{
        const row=Math.floor(i/n)*stride+Math.floor(j%(k*k)/k)-pad,col=(i%n)*stride+j%k-pad
        return row<0||row>=5||col<0||col>=5?zero:r.images[Math.floor(j/(k*k))][row*5+col]
      })
      return dense(`Map ${Math.floor(i/n)+1},${1+i%n}`,patch,r.kernel,par('Filter bias',.05),c.act)
    })
    if(c.pool==='Flatten'){r.pool=r.map;p=readout(r.map)}
    else{
      const best=Math.max(...r.map.map(x=>x.v)),index=r.map.findIndex(a=>a.v===best)
      r.pool=[c.pool==='Max'?node('Global max',best,'Maximum',r.map,r.map.map((_,j)=>+(j===index))):scale('Global mean',add('Map sum',...r.map),1/r.map.length)]
      p=readout(r.pool,[1.25])
    }
  }else if(c.model==='Transformer'){
    // Four illustrative embedding channels per word, with deterministic positions.
    const D=4,d=D/c.heads
    r.emb=c.words.map((word,i)=>range(D,j=>{
      let h=17+j
      for(let s of word.toLowerCase())h=(h*(19+2*j)+s.codePointAt(0))%127
      return par('E['+word.toLowerCase()+','+(j+1)+']',(h%21-10)/10)
    }))
    r.X=r.emb.map((v,i)=>v.map((e,j)=>add('Input '+(i+1)+' · '+(j+1),e,node('Position '+(i+1)+' · '+(j+1),.3*(j%2?Math.cos:Math.sin)(i/(j<2?1:10))))))
    function norm(vec,prefix){
      const mean=scale(prefix+' mean',add('Sum',...vec),1/vec.length)
      const centered=vec.map((a,i)=>add('Centered '+(i+1),a,scale('−μ',mean,-1)))
      const variance=scale(prefix+' variance',add('Sum of squares',...centered.map(a=>mul('Square',a,a))),1/vec.length)
      const inv=(variance.v+1e-5)**(-.5),den=node('Inverse std',inv,'(variance + ε)⁻¹ᐟ²',[variance],[-.5*inv**3])
      return centered.map((a,i)=>mul(prefix+' · '+(i+1),a,den))
    }
    function proj(x,key,size=D,fn='Linear'){
      return x.map((v,i)=>range(size,j=>dense(key+' '+(i+1)+' · '+(j+1),v,v.map((_,m)=>par(key+' W'+(m+1)+','+(j+1),+(m===j)*.65+recipe(m+j*2,key.charCodeAt(0))*.55)),null,fn)))
    }
    r.norm=r.X.map((v,i)=>norm(v,'Norm '+(i+1)))
    r.q=proj(r.norm,'Q');r.k=proj(r.norm,'K');r.v=proj(r.norm,'V')
    r.heads=range(c.heads,h=>{
      const slice=v=>v.slice(h*d,(h+1)*d)
      const scores=r.q.map((q,i)=>r.k.map((k,j)=>scale('Score '+(i+1)+','+(j+1),add('Q · K',...slice(q).map((x,a)=>mul('Product '+(a+1),x,slice(k)[a]))),1/Math.sqrt(d))))
      const att=scores.map((row,i)=>{
        const visible=c.mask?row.slice(0,i+1):row
        const max=Math.max(...visible.map(a=>a.v)),e=visible.map(a=>Math.exp(a.v-max)),weights=e.map(v=>v/sum(e))
        return row.map((_,j)=>j>=visible.length?node('Masked',0):node('Attention '+(i+1)+','+(j+1),weights[j],'Softmax',visible,weights.map((w,k)=>weights[j]*(+(j===k)-w))))
      })
      const mix=att.map((row,i)=>range(d,t=>add('Mix '+(i+1)+' · '+(t+1),...row.map((a,j)=>mul('Weighted value '+(j+1),a,slice(r.v[j])[t])))))
      return {scores,att,mix}
    })
    r.concat=r.X.map((_,i)=>r.heads.flatMap(h=>h.mix[i]))
    const skip=(x,u)=>x.map((v,i)=>v.map((a,j)=>add('Residual '+(i+1)+' · '+(j+1),a,u[i][j])))
    r.res=skip(r.X,proj(r.concat,'O'))
    r.hidden=proj(r.res.map((a,i)=>norm(a,'Norm 2 · '+(i+1))),'F',6,'ReLU')
    r.out=skip(r.res,proj(r.hidden,'B'))
    const prediction=readout(norm(r.out.at(-1),'Final norm'),[.5,-.25,.8,-.4])
    p=act('Next token',scale('Scaled logit',prediction.dense.z,1/c.temp),'Sigmoid')
  }else{
    const n=c.width
    let state=range(n,i=>node('Initial h'+(i+1),0)),memory=range(n,i=>node('Initial c'+(i+1),0))
    r.steps=c.seq.map((v,t)=>{
      const x=input('x'+(t+1),v),prev=state,old=memory
      function gate(key,fn,w,u,b,h=prev){
        return range(n,i=>dense(key+(t+1)+' · '+(i+1),[x,...h],[par(key+' Wx'+(i+1),w*(i%2?-.75:1)),...range(n,j=>par(key+' Uh'+(i+1)+','+(j+1),i===j?u:.15))],par(key+' b'+(i+1),b),fn))
      }
      const s={x,prev,old}
      if(c.model==='RNN')state=gate('h',c.act,.8,.65,.05)
      if(c.model==='LSTM'){
        s.f=gate('f','Sigmoid',-.4,.5,.8);s.i=gate('i','Sigmoid',.6,-.3,.1)
        s.o=gate('o','Sigmoid',.7,.2,0);s.a=gate('g','Tanh',.9,.55,.02)
        s.c=memory=range(n,j=>add('Cell '+(t+1),mul('Retain',s.f[j],old[j]),mul('Write',s.i[j],s.a[j])))
        state=range(n,j=>mul('h'+(t+1)+' · '+(j+1),s.o[j],act('Bound cell',memory[j],'Tanh')))
      }
      if(c.model==='GRU'){
        s.z=gate('z','Sigmoid',.5,.35,.2);s.r=gate('r','Sigmoid',-.4,.5,.25)
        s.a=gate('g','Tanh',.8,.6,.05,prev.map((h,j)=>mul('Reset state',h,s.r[j])))
        state=range(n,j=>add('h'+(t+1)+' · '+(j+1),mul('Keep',oneMinus(s.z[j]),prev[j]),mul('Write',s.z[j],s.a[j])))
      }
      s.h=state;return s
    })
    p=readout(state,[1.2,-.6,.7])
  }
  r.p=p
  // Softplus form avoids log(0). Fuse the derivative at a saturated sigmoid.
  const z=p.args[0], loss=Math.max(0,z.v)-c.y*z.v+Math.log1p(Math.exp(-Math.abs(z.v)))
  const saturated=p.v<1e-12||p.v>1-1e-12
  r.loss=saturated?node('Binary cross-entropy',loss,'BCE from logit · y = '+c.y,[z],[p.v-c.y])
    :node('Binary cross-entropy',loss,'BCE · y = '+c.y,[p],[(p.v-c.y)/(p.v*(1-p.v))])
  r.loss.g=1
  for(let j=nodes.length-1;j>=0;j--){
    const a=nodes[j]
    a.args.forEach((b,i)=>b.g+=a.g*a.ds[i])
  }
  return r
}
// Fixed illustrative examples. Split before making any updates.
export function sample(c,j){
  const y=+(j%2===0),v=((j*7)%13)/40
  if(c.model==='ANN')return {x:c.x.map((_,i)=>+(i===1?.3+v:y?.95-v:.05+v).toFixed(2)),y}
  if(c.model==='CNN')return {image:range(25,i=>+(y?i%5===1+(j%3):Math.floor(i/5)===1+(j%3))*(1-v)),y}
  if(c.model==='Transformer')return {words:(y?['The cat sat','A small cat','Our cat sat','Her kitten slept','The kitten sat','A kitten slept']:['The dog sat','A small dog','Our dog sat','Her puppy slept','The puppy sat','A puppy slept'])[Math.floor(j/2)].split(' ').concat('on','the'),y}
  return {seq:c.seq.map((_,i)=>+((y?1:-1)*(.85-v-.07*i)).toFixed(2)),y}
}
export function evaluate(c,ids){
  const rows=ids.map(j=>{const s=sample(c,j),t=pass(c,s);return {j,...s,p:t.p.v,loss:t.loss.v,guess:+(t.p.v>=.5)}})
  return {rows,loss:sum(rows.map(x=>x.loss))/ids.length,acc:rows.filter(x=>x.y===x.guess).length/ids.length}
}
export function snapshot(c){
  return {params:{...c.params},m:{},v:{},n:0,train:evaluate(c,range(6)),valid:evaluate(c,[6,7]),delta:null}
}
export function advance(c,last){
  const n=last.n+1,ids=range(c.batch,j=>(last.n*c.batch+j)%6)
  const params={...last.params},m={...last.m},v={...last.v}
  const grad={},old={}
  for(const id of ids){
    const t=pass({...c,params:last.params},sample(c,id))
    for(const [k,a] of Object.entries(t.params)){
      old[k]=a.v;grad[k]=(grad[k]||0)+a.g/c.batch
    }
  }
  let delta=null
  for(const [k,g] of Object.entries(grad)){
    const a=c.optimizer==='Adam'?.9:0,b=.999
    m[k]=a*(m[k]||0)+(1-a)*g
    v[k]=b*(v[k]||0)+(1-b)*g*g
    const d=c.optimizer==='Adam'?m[k]/(1-a**n)/(Math.sqrt(v[k]/(1-b**n))+1e-8):g
    params[k]=old[k]-c.lr*d
    if(!delta||Math.abs(g)>Math.abs(delta.g))delta={k,g,old:old[k],value:params[k],d}
  }
  return {...snapshot({...c,params}),m,v,n,delta,ids}
}

