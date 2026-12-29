import {test} from 'node:test'
import assert from 'node:assert/strict'
import {pass,example,range,sum,snapshot,advance,evaluate,models,sample} from '../dist/engine.js'
import {canvas,inspector,description,phases} from '../dist/views.js'
import {labView,challenge,compare,batchView,basics} from '../dist/practice.js'
import {theory} from '../dist/lessons.js'
function near(a,b,tol=1e-7){
  assert.ok(Math.abs(a-b)<tol,`${a} vs ${b}`)
}
function valid(html){
  assert.ok(html.length>60)
  assert.doesNotMatch(html,/NaN|undefined|Infinity/)
}
for (const model of models){
  const c=example(model)
  test(model+' gradients agree with central differences',()=>{
    const t=pass(c)
    const eps=1e-5
    for (const [name,node] of Object.entries(t.params)){
      const loss=d=>pass(c,{params:{[name]:node.v+d}}).loss.v
      const numeric=(loss(eps)-loss(-eps))/(2*eps)
      assert.ok(Math.abs(numeric-node.g)<2e-5,`${name} expected ${numeric}, received ${node.g}`)
    }
  })
  test(model+' training and evaluation are isolated',()=>{
    for(const optimizer of ['SGD','Adam']){
      const conf={...c,optimizer}
      let a=snapshot(conf),b=advance(conf,a)
      assert.deepEqual(a.params,{})
      assert.ok(Number.isFinite(b.train.loss))
      assert.notEqual(a.train.loss,b.train.loss)
      const before=JSON.stringify(b.params)
      const report=evaluate({...conf,params:b.params},[8,9,10,11])
      assert.equal(report.rows.length,4)
      assert.equal(JSON.stringify(b.params),before)
      if(optimizer==='SGD'){
        const k='Output bias'
        const grad=sum([0,1].map(j=>pass(c,sample(c,j)).params[k].g))/2
        near(b.params[k],pass(c).params[k].v-c.lr*grad)
      }
    }
  })
  test(model+' step views in both directions',()=>{
    for(const config of [c,{...c,x:[1,2],layers:[2,3,5],pool:'Mean',width:3,pad:1,channels:3,heads:4,mask:false}]){
      const r=pass(config)
      for (const step of range(phases(r).length))for(const back of [true,false]){
        const s={step,unit:0,edge:-1,query:0,head:0,key:0,cell:0,channel:0,back,gate:'h',mode:'Advanced',pan:[0,0],zoom:1}
        valid(inspector(r,s));valid(canvas(r,s));assert.ok(description(r,s))
      }
      if(r.steps)valid(batchView({batchTime:3},config))
    }
    valid(theory(model));valid(theory(model,true))
  })
}
test('ANN arithmetic and prediction',()=>{
  const r=pass(example('ANN'))
  near(r.layers[1][1].v,.86)
  near(r.p.v,.556803708)
  near(r.p.dense.z.g,r.p.v-1)
})
test('attention rows sum to one, later tokens cannot influence earlier rows',()=>{
  const c=example('Transformer'),a=pass(c),b=pass(c,{words:c.words.slice(0,3)})
  for(const h of a.heads)h.att.forEach((row,i)=>{
    near(sum(row.map(x=>x.v)),1)
    assert.ok(row.slice(i+1).every(e=>e.v===0))
  })
  b.out.forEach((v,i)=>v.forEach((t,j)=>near(t.v,a.out[i][j].v)))
})
test('convolution sizes and shared kernel',()=>{
  const t=pass(example('CNN'),{channels:3,pad:1,stride:2})
  assert.equal(t.kernel.length,27)
  assert.equal(t.map.length,9)
  assert.equal(t.map[0].dense.w[0],t.map[8].dense.w[0])
})
test('training, validation and test examples differ',()=>{
  for(const m of models)assert.equal(new Set(range(12,j=>JSON.stringify(sample(example(m),j)))).size,12)
})
test('practice views and quiz content',()=>{
  range(10,lab=>valid(labView({lab,opts:{}})))
  range(7,topic=>valid(basics({topic})))
  range(6,quiz=>range(3,question=>valid(challenge({quiz,question,answer:1,solved:[]}))))
  valid(compare({}))
})

test('global max sends a tie to the first winner',()=>{
  const r=pass(example('CNN'),{image:Array(25).fill(0)})
  assert.ok(r.map.every(x=>x.v===r.map[0].v))
  near(r.map[0].g,r.pool[0].g)
  for(const x of r.map.slice(1))near(x.g,0)
})
test('saturated logit retains finite loss and the fused gradient',()=>{
  const t=pass(example('ANN'),{params:{'Output bias':100},y:0})
  assert.ok(t.loss.v>99&&Number.isFinite(t.loss.v))
  near(t.params['Output bias'].g,1)
})
test('unequal sequences keep distinct recurrent state histories',()=>{
  for(const model of ['RNN','LSTM','GRU']){
    const c={...example(model),width:3}
    const a=pass(c),prefix=pass(c,{seq:c.seq.slice(0,2)})
    assert.equal(a.steps.length,4)
    a.steps[1].h.forEach((h,i)=>near(h.v,prefix.steps[1].h[i].v))
    assert.equal(a.steps[0].h.length,3)
  }
})
test('input strings cannot inject markup into the attention diagram',()=>{
  const c=example('Transformer'),t=pass(c,{words:['<test>','"&']})
  assert.doesNotMatch(canvas(t,{step:2,back:false,head:0,key:0,query:0,zoom:1,pan:[0,0]}),/<test>/)
})
