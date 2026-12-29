import {esc,btn,ib,f,note,value} from './ui.js'
// Local microsteps keep each explanation close to its actual node on the tape.
export function microSteps(a,back){
  if(back){
    let acc=0
    const out=a.uses.map(([u,d],j)=>{
      const term=u.g*d
      acc+=term
      return ['Path '+(j+1)+' · '+u.name, 'The downstream gradient is multiplied by the derivative of this operation with respect to the selected value.', f(u.g,5)+' × '+f(d,5)+' = '+f(term,5),'Running total '+f(acc,6)]
    })
    if(!out.length)return [['Starting point','At the loss the derivative with respect to itself is one. A disconnected value has no active path to the loss.','∂L / ∂value = '+f(a.g,5),'']]
    out.push(['Sum the paths','Add the contributions. When a weight is reused at several positions, each use contributes separately.', '∂L / ∂value = '+f(a.g,6),''])
    if(a.dense)out.push(['Pass through '+a.op,'Multiply by the slope of this activation to reach the weighted sum.',f(a.g,6)+' × '+f(a.ds[0],6)+' = '+f(a.dense.z.g,6),'δ = ∂L/∂z'])
    return out
  }
  if(a.dense){
    let acc=0
    const d=a.dense
    const out=d.terms.map((term,i)=>{
      const [x,w]=term.args
      acc+=term.v
      return ['Multiply term '+(i+1),'Pair '+x.name+' with '+w.name+'. Add this product to the running total.',f(x.v,5)+' × '+f(w.v,5)+' = '+f(term.v,5),'Running total '+f(acc,5)]
    })
    if(d.b)out.push(['Add the bias','The bias belongs to the receiving neuron. Add it once after summing the products.',f(acc,5)+' + ('+f(d.b.v)+') = '+f(d.z.v,5),'Pre-activation z'])
    out.push(['Apply '+a.op,'Use the activation function to transform the weighted sum.',a.op+'('+f(d.z.v,5)+') = '+f(a.v,5),'Local derivative '+f(a.ds[0],5)])
    return out
  }
  if(a.op==='Sum'){
    let tot=0
    return a.args.map((x,j)=>{
      const prev=tot;tot+=x.v
      return ['Add '+x.name,x.op==='Multiply'?'First compute '+x.args.map(v=>f(v.v)).join(' × ')+'. Then add the product.':'Accumulate this operand.',f(prev,5)+' + ('+f(x.v,5)+') = '+f(tot,5),j===a.args.length-1?'Final sum':'Running total']
    })
  }
  if(a.op==='Softmax'){
    const m=Math.max(...a.args.map(v=>v.v)),ex=a.args.map(v=>Math.exp(v.v-m)),total=ex.reduce((x,y)=>x+y)
    return [['Stabilize scores','Subtract the largest visible score. This keeps exponentials small without changing the probabilities.',a.args.map(v=>f(v.v-m)).join('  '),'Maximum '+f(m)],['Exponentiate','Every visible score now contributes a positive number.',ex.map(x=>f(x)).join('  '),'Denominator '+f(total,5)],['Normalize','Divide this key’s exponential by the sum for the entire query row.',f(a.v*total,5)+' / '+f(total,5)+' = '+f(a.v,5),'Masked positions contribute zero.']]
  }
  return []
}
export function walkHTML(id,index,steps,playing){
  const [name,copy,expression,result]=steps[index]
  return `<div class="reading">
  <div class="row spread"><small>Operation ${index+1} of ${steps.length}</small>${btn('trace:'+id,'Full trace','ListTree','outline')}</div>
  <div class="track"><div style="width:${(index+1)/steps.length*100}%"></div></div>
  <h3>${esc(name)}</h3><p>${esc(copy)}</p>
  <div class="formula arithmetic">${esc(expression)}</div><strong>${esc(result)}</strong>
  <div class="row center">${ib('walkReset','RotateCcw','Restart calculation')}${ib('walkPrev','StepBack','Previous operation')}${ib('walkPlay',playing?'Pause':'Play',playing?'Pause calculation':'Play calculation','go')}${ib('walkNext','StepForward','Next operation')}</div></div>`
}
const notes={
  ANN:['For this layer write z = Wx + b and a = φ(z). Each row of W feeds a single neuron.','If g = ∂L/∂a, then δ = g ⊙ φ′(z). Holding the inputs fixed, a weight changes z by xⱼ per unit.','∂L/∂Wᵢⱼ = δᵢ xⱼ · ∂L/∂bᵢ = δᵢ','To reach the previous layer, collect every path through the current neurons.','∂L/∂x = Wᵀδ'],
  CNN:['One filter weight is present at many locations. Each location is a separate path back to the same parameter.','At location i,j, multiply the incoming activation gradient by φ′(zᵢⱼ). Call this δᵢⱼ.','∂L/∂Kᵤᵥ = Σᵢⱼ δᵢⱼ xᵢₛ₊ᵤ,ⱼₛ₊ᵥ','For each pixel, add the terms from all overlapping patches. With global mean pooling every location receives 1/N of the incoming gradient. Max pooling sends it to a maximum, using the first one for ties in this demo.','∂L/∂b = Σᵢⱼ δᵢⱼ'],
  RNN:['Each state feeds the next state and possibly an output. Add those contributions before differentiating the activation.','Write gₜ for the gradient from the output at t. Only the final step has a direct output in this lab.','δₜ = (gₜ + Uᵀδₜ₊₁) ⊙ φ′(zₜ)','Backpropagation through time sums the separate uses of W, U and b. A long path multiplies many factors of U and activation derivatives.','∂L/∂W = Σₜ δₜxₜᵀ · ∂L/∂U = Σₜ δₜhₜ₋₁ᵀ'],
  LSTM:['Start with the upstream hidden gradient dh and the cell gradient dc_next already routed from the next step.','The output depends on the cell through tanh, so both routes reach c.','dc = dc_next + dh ⊙ o ⊙ (1 − tanh²(c))','The retain path yields df = dc ⊙ c_prev and dc_prev = dc ⊙ f. The write path yields di = dc ⊙ g and dg = dc ⊙ i. The output gate receives do = dh ⊙ tanh(c).','For each sigmoid gate q use δq = dq ⊙ q ⊙ (1 − q). The candidate gets δg = dg ⊙ (1 − g²). Sum the four recurrent projection gradients to get dh_prev.'],
  GRU:['The state blends the old state and candidate, using z as the fraction of the candidate.','For gradient dh, compute dz = dh ⊙ (g − h_prev), dg = dh ⊙ z and the direct carry gradient dh ⊙ (1 − z).','δg = dg ⊙ (1 − g²) · du = Uᵀδg','For u = r ⊙ h_prev, compute dr = du ⊙ h_prev. The old state receives du ⊙ r in addition to the direct carry and both gate projections.','δr = dr ⊙ r ⊙ (1 − r) · δz = dz ⊙ z ⊙ (1 − z)'],
  Transformer:['Use G for the upstream gradient of head output AV. Matrix multiplication splits this into a value path and an attention path.','The softmax derivative couples every visible score in a row. For one row, let g denote its gradient with respect to the attention weights.','dV = AᵀG · dA = GVᵀ · dsᵢ = aᵢ(gᵢ − Σⱼ aⱼgⱼ)','Masked positions contribute zero. Divide the score gradient by the same head scale as in the forward pass. Each residual route adds an identity contribution.','dQ = dS K / √dₕ · dK = dSᵀ Q / √dₕ']
}
export function derivation(model){
  const n=notes[model]
  return `<div class="reading"><h3>From loss to logit</h3><p>The lab uses one probability p = σ(z) and a binary target y. The loss is −y ln p − (1−y) ln(1−p).</p>
  <div class="formula">∂L/∂p = (p − y) / (p(1 − p))<br>∂p/∂z = p(1 − p)<br>∂L/∂z = p − y</div>
  <h3>Inside the ${model}</h3><p>${n[0]}</p><p>${n[1]}</p><div class="formula">${n[2]}</div><p>${n[3]}</p><div class="formula">${n[4]}</div>${note('The prefix d denotes the derivative of loss with respect to that quantity. ⊙ multiplies matching entries. Superscript T transposes a matrix.')}</div>`
}
