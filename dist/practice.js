import {pass,example,models,range,sum,acts,sig} from './engine.js'
import {lessons,foundations} from './lessons.js'
import {btn,ico,select,num,field,f,pct,plot,palette,note,esc} from './ui.js'
const head=(title,copy)=>`<div class="heading"><div><h1>${title}</h1><p>${copy}</p></div></div>`
const formulas=lines=>`<div class="formula">${lines.join('<br>')}</div>`
const listing=(items,action,index)=>`<div class="panel listing">${items.map((x,i)=>btn(action+':'+i,x,'',index===i?'on':'')).join('')}</div>`
const stats=pairs=>`<div class="stats">${pairs.map(([k,v])=>`<div><small>${k}</small><strong>${v}</strong></div>`).join('')}</div>`
export function basics(s){
  const [name,intro,formula,example,action,cta]=foundations[s.topic]
  return head('Fundamentals','Build intuition one operation at a time.')+`<div class="toolgrid">${listing(foundations.map(x=>x[0]),'topic',s.topic)}<section class="panel padded"><small>Concept ${s.topic+1} of 7</small><h2>${name}</h2><p>${intro}</p>${formulas([formula])}<h3>Worked example</h3><p>${example}</p>${note('Use the interactive lab to change a number, then trace the result.')}<div class="row spread wrap">${btn(action,cta,'FlaskConical','primary')}${btn('topic:'+((s.topic+1)%7),s.topic===6?'Review from start':'Next concept','','outline')}</div></section></div>`
}
export function batchView(s,c){
  const words=[['I','love','AI'],['He','plays','football'],['She','likes','deep','learning'],['We','study','together']]
  const vals=[[.2,.6,.9],[.3,-.2,.7],[.4,.8,-.1,.5],[.5,-.3,.1]],t=s.batchTime
  return `<div class="reading"><p>Read down the highlighted column. Four rows enter the same ${c.model} cell at once, each with its own state. Each word has one illustrative input number.</p>
  <div class="seg">${range(4,k=>btn('bt:'+k,'t = '+(k+1),'',t===k?'on':'')).join('')}</div>
  <div class="scroll"><table><thead><tr><th>Sample</th>${range(4,j=>`<th>t${j+1}</th>`).join('')}<th>Hidden state</th></tr></thead><tbody>${words.map((row,i)=>{
    let r=pass(c,{seq:vals[i].slice(0,t+1)})
    return `<tr><td>${i+1}</td>${range(4,j=>`<td class="${j===t?'highlight':''}">${row[j]??'PAD'}<br>${vals[i][j]??'–'}</td>`).join('')}<td>[${r.steps.at(-1).h.map(x=>f(x.v)).join(', ')}]</td></tr>`
  }).join('')}</tbody></table></div>${formulas(['Xₜ [4 × 1] · hₜ [4 × '+c.width+']',c.model==='LSTM'?'cₜ [4 × '+c.width+']':'One shared set of weights'])}${note(t===3?'The masked PAD rows keep their last valid states. Only sample 3 processes a new word.':'Advance to t = 4 to see what happens to the three shorter sentences.')}</div>`
}
export function compare(s){
  const seq=[.6,-.3,.9,.4],ms=['RNN','LSTM','GRU']
  const rs=ms.map(m=>pass({...example(m),seq})),k=s.compareTime||2
  const a=s.first||'CNN',b=s.second||'Transformer'
  return head('Compare models','Look at the same input through different architectures.')+`<div class="compare"><section class="panel padded"><h2>Recurrent memory</h2><p>All three cells receive [0.6, −0.3, 0.9, 0.4]. Select a timestep to compare their hidden states.</p>
  <div class="row wrap">${range(4,j=>btn('compareTime:'+(j+1),'t = '+(j+1),'',j+1===k?'primary':'outline')).join('')}</div>
  ${plot(rs.map((r,j)=>({name:ms[j],color:palette[j===2?4:j],data:[0,...r.steps.slice(0,k).map(t=>t.h[0].v)]})),range(k+1,j=>'t'+j))}
  ${stats(rs.map((r,i)=>[ms[i],f(r.steps[k-1].h[0].v,4)]))}
  <small>Each cell has its own example weights. These values demonstrate differences in computation, not a ranking.</small></section>
  <section class="panel padded"><h2>Architecture trade-offs</h2>${['first','second'].map((key,j)=>{const m=j?b:a,l=lessons[m];return `<div class="stack">${field('Model '+(j+1),select('compare:'+key,models,m,'Model '+(j+1)))}<h3>${l.tag}</h3><p>${l.good} ${l.limit}</p><small>${l.shape}</small></div>`}).join('<hr>')}</section></div>`
}
export function challenge(s){
  const m=models[s.quiz],l=lessons[m],[q,answers,a,why]=l.quiz[s.question],correct=s.answer===a
  return head('Knowledge check','Test your understanding and get an explanation after every answer.')+`<div class="workspace study"><div class="panel padded">
    <div class="row spread">${select('question',models,m,'Question topic')}<small>Question ${s.question+1} / 3</small></div><h2>${q}</h2>
    ${answers.map((v,i)=>btn('answer:'+i,v,s.answer===i?(correct?'CircleCheck':'CircleX'):'CircleDot','choice '+(s.answer===i?correct?'yes':'no':''))).join('')}
    ${s.answer<0?'':note((correct?'Correct. ':'Try again. ')+why,correct?'Check':'Lightbulb')}
    <div class="row spread wrap">${btn('model:'+m,'Explore '+m,'Network','outline')}${btn('question:'+((s.quiz+(s.question===2?1:0))%6)+':'+((s.question+1)%3),s.question===2?'Next topic':'Next question','','primary')}</div></div>
    <aside class="panel padded"><h3>${s.solved.length} of 18 solved</h3>${models.map((name,i)=>`<div class="row spread"><span>${name}</span><div class="row">${range(3,j=>btn('question:'+i+':'+j,j+1,'',s.solved.includes(i*3+j)?'yes':'outline')).join('')}</div></div>`).join('')}${btn('quizReset','Reset quiz','RotateCcw','outline')}</aside></div>`
}
const labs=['Activations','Loss functions','Optimizers','Matrix operations','Regularization','Normalization','Initialization','Gradient descent','Gradient flow','Evaluation metrics']
export function labView(s){
  const o=s.opts,options=[]
  function control(label,k,v,choices,min=-4,max=4){
    const x=o[k]??v
    options.push(field(label,choices?select('opt:'+k,choices,x,label):num('opt:'+k,x,label,min,max,.1)));return x
  }
  const curves=(arr,axis)=>plot(arr.map(([name,data],j)=>({name,data,color:palette[[4,1,3,0][j]]})),axis)
  let viz='',info='',task=''
  switch(s.lab){
    case 0:{
      const fn=control('Function','fn','ReLU',[...Object.keys(acts),'Softmax']),x=control('Input x','x',.8,null,-5,5)
      const [g,d]=fn==='Softmax'?[t=>Math.exp(t)/(Math.exp(t)+1+Math.E),(_,y)=>y*(1-y)]:acts[fn]
      const a=range(101,j=>j/10-5)
      viz=curves([['Output',a.map(g)],['Derivative',a.map(t=>d(t,g(t)))]],[-5,-2.5,0,2.5,5])+stats([['Input',x],['Output',f(g(x),4)],['Local derivative',f(d(x,g(x)),4)]])
      info=fn==='Softmax'?'First probability in softmax([x, 0, 1]). Its local slope is p(1 − p).':fn==='GELU'?'Here GELU uses the approximation x σ(1.702x).':'The derivative is the local slope. ReLU uses 0 at the origin in this lab.'
      task='Try −2 and compare the slope of ReLU and Leaky ReLU.';break
    }
    case 1:{
      const y=control('Target','y',1,[0,1]),p=control('Probability','p',.7,null,.001,.999)
      const fs=[['MSE',x=>(y-x)**2],['MAE',x=>Math.abs(y-x)],['Binary CE',x=>-Math.log(y?x:1-x)]]
      viz=curves(fs.map(([k,fn])=>[k,range(99,j=>fn((j+1)/100))]),[.01,.5,.99])+stats(fs.map(([k,fn])=>[k,f(fn(p),4)]))+formulas(['Categorical CE for a one-hot target = −ln p(true class)','If p(true class) = '+p+', loss = '+f(-Math.log(p),4)])
      info='A confident mistake has a large cross-entropy cost. The horizontal axis shows the probability assigned to class 1.';task='Set the target to 0 and increase p toward 1.';break
    }
    case 2:case 7:{
      const lr=control('Learning rate','lr',.1,[.01,.05,.1,.2,.5,.9,1,1.1]),start=control('Starting weight','start',2),count=control('Steps','steps',12,[5,10,12,20])
      const lines=['SGD','Momentum','RMSProp','Adam'].slice(0,s.lab===7?1:4).map((name,i)=>{
        let m=0,v=0,w=start
        const a=[w];for(let t=1;t<=count;t++){
          const g=2*w
          m=.9*m+g;v=(i===3?.999:.9)*v+(i===3?.001:.1)*g*g
          w-=lr*[g,m,g/(Math.sqrt(v)+1e-8),.1*m/(1-.9**t)/(Math.sqrt(v/(1-.999**t))+1e-8)][i];a.push(w)
        }return [name,a]
      })
      viz=curves(lines,[0,'Iteration',count])+stats(lines.map(([k,a])=>[k+' final loss',f(a.at(-1)**2,4)]))+formulas(['L = w² · gradient = 2w','First SGD step = '+start+' − '+lr+' × '+f(2*start)+' = '+f(start-2*lr*start)])
      info='The plot shows weight against iteration. Zero is the minimum. Momentum carries updates forward. RMSProp scales by recent squared gradients. Adam uses both moments with bias correction.'
      task='Choose 1.1 and see why the SGD step overshoots the minimum.';break
    }
    case 3:{
      const row=control('Selected row','row',1,[1,2])-1,col=control('Selected column','col',1,[1,2])-1
      const A=[[1,2,3],[4,5,6]],B=[[2,1],[1,3],[0,2]],C=A.map(a=>range(2,k=>sum(a.map((v,j)=>v*B[j][k]))))
      const transpose=control('Operation','op','Multiply',['Multiply','Transpose A','Broadcast bias'])
      const mat=(M,lit)=>`<div class="mat" style="--n:${M[0].length}">${M.map((v,j)=>v.map((x,k)=>`<b class="${lit(j,k)?'highlight':''}">${x}</b>`).join('')).join('')}</div>`
      const bias=control('Bias for broadcast','b',1)
      viz='<div class="multiply">'+mat(A,(j,k)=>j===row)
      if(transpose==='Multiply')viz+=' × '+mat(B,(j,k)=>k===col)+' = '+mat(C,(j,k)=>j===row&&k===col)+'</div>'+formulas([A[row].map((v,j)=>v+' × '+B[j][col]).join(' + ')+' = '+C[row][col]])
      else if(transpose==='Transpose A')viz+=' becomes '+mat(range(3,j=>A.map(v=>v[j])),(j,k)=>k===row)+'</div>'
      else viz+=' + '+bias+' = '+mat(A.map(a=>a.map(x=>x+bias)),(j,k)=>j===row)+'</div>'
      info='A dot product pairs one row with one column. Transpose exchanges the axes. Broadcasting adds a shared value across positions.';task='Switch rows and columns to trace each dot product.';break
    }
    case 4:{
      const reg=control('Regularizer','kind','L2',['L1','L2','Dropout']),lambda=control('Strength / drop rate','rate',.2,[0,.1,.2,.4,.6,.8]),epoch=control('Stop at epoch','e',10,[3,5,8,10,15,20])
      const tr=range(epoch,i=>Math.exp(-i/4)+.08+lambda*.2),va=tr.map((v,i)=>v+.05+Math.max(i-4,0)**2*.005*(1-lambda))
      const arr=[.3,-.8,.5,1.2]
      viz=curves([['Training',tr],['Validation',va]],[1,'Epoch',epoch])+formulas(['Example vector [0.3, −0.8, 0.5, 1.2]',reg==='Dropout'?'One fixed mask, scaled survivors ['+arr.map((a,j)=>f([.12,.55,.33,.91][j]<lambda?0:a/(1-lambda))).join(', ')+']':reg+' penalty = '+f(lambda*sum(arr.map(v=>reg==='L1'?Math.abs(v):v*v))),'Lowest shown validation loss at epoch '+(va.indexOf(Math.min(...va))+1)])
      info='Illustrative curves show overfitting and early stopping. The calculation below uses L1 absolute values, L2 squared values or a fixed dropout mask. Dropout is disabled for evaluation.'
      task='Increase the epoch count to see when the validation trend reverses.';break
    }
    case 5:{
      const type=control('Normalize','axis','Layer',['Layer','Batch']),v=control('First feature','x',1,null,-10,10)
      const a=[[v,2,3],[4,8,6],[3,6,1]]
      const out=a.map((row,i)=>row.map((x,j)=>{
        const z=type==='Layer'?row:a.map(r=>r[j]),mu=sum(z)/3
        return f((x-mu)/Math.sqrt(sum(z.map(t=>(t-mu)**2))/3+1e-5),3)
      }))
      viz=formulas(['Samples × features',...a.map(row=>'[ '+row.join(', ')+' ]')])+formulas([type+' normalization',...out.map(row=>'[ '+row.join(', ')+' ]')])
      info='Layer normalization uses each row. Batch normalization here uses each column across training samples. Both examples use scale 1, bias 0 and ε = 0.00001.';task='Change the first feature and see which other entries respond.';break
    }
    case 6:{
      const n=control('Fan in','n',8,[2,4,8,16,32,64]),m=control('Fan out','m',4,[2,4,8,16,32]),fn=control('Initialization','fn','He',['Zeros','Random','Xavier','He'])
      const std={Zeros:0,Random:1,Xavier:Math.sqrt(2/(m+n)),He:Math.sqrt(2/n)}[fn]
      const a=range(32,j=>std*Math.sqrt(-2*Math.log(((j*13)%32+.5)/32))*Math.cos(j*2.41))
      viz=curves([['Example weights',a]],[1,'Sample',32])+stats([['Target σ',f(std,4)],['Sample mean',f(sum(a)/32,4)]])+formulas(['He σ = √(2 / fan in)','Xavier σ = √(2 / (fan in + fan out))'])
      info='The same fixed sample pattern is scaled by the selected standard deviation. Identical zeros can prevent hidden neurons from breaking symmetry.';task='Compare He and Xavier with unequal input and output widths.';break
    }
    case 8:{
      const g=control('Local derivative','g',.6,[0,.2,.6,.9,1,1.2,1.5,2]),d=control('Depth','d',10,[4,8,10,15,20])
      viz=curves([['Gradient magnitude',range(d+1,j=>g**j)]],[0,'Steps back',d])+formulas(['Starting gradient = 1','After '+d+' steps = '+g+'^'+d+' = '+f(g**d,6)])
      info='This scalar chain multiplies one derivative at every step. Values below one vanish with depth. Values above one explode. A zero derivative blocks this path entirely.';task='Compare 0.9 with 1.2 over 20 steps.';break
    }
    default:{
      const [tp,fp,fn,tn]=['TP','FP','FN','TN'].map((k,i)=>Math.floor(control(k,k,[8,2,3,7][i],null,0,100)))
      const div=(a,b)=>b?pct(a/b):'Undefined'
      viz=stats([['Accuracy',div(tp+tn,tp+tn+fp+fn)],['Precision',div(tp,tp+fp)],['Recall',div(tp,tp+fn)],['F1',div(2*tp,2*tp+fp+fn)]])+formulas(['Precision = TP / (TP + FP)','Recall = TP / (TP + FN)','F1 = 2TP / (2TP + FP + FN)'])
      info='TP and TN are correct positives and negatives. FP is a false alarm. FN is a missed positive. Counts are rounded down.';task='Increase false negatives. Which metric stays unchanged?'
    }
  }
  return head('Playgrounds','Change one variable and follow its effect on the calculation.')+`<div class="toolgrid">${listing(labs,'lab',s.lab)}<section class="panel padded"><div class="row spread"><h2>${labs[s.lab]}</h2>${btn('labsReset','Reset','RotateCcw','outline')}</div><div class="optiongrid">${options.join('')}</div>${viz}<p>${info}</p>${note(task)}</section></div>`
}
