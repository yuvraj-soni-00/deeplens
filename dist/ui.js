import {icons} from './icons.js'
export const ico=(name,size=18)=>`<svg viewBox="0 0 24 24" width="${size}" height="${size}" fill="${['Pause','Play'].includes(name)?'currentColor':'none'}" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icons[name]||icons.Info}</svg>`
export const esc=v=>String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
export const f=(v,n=3)=>Math.abs(v)>1e4||(Math.abs(v)>0&&Math.abs(v)<.5*10**-n)?v.toExponential(1):String(+v.toFixed(n))
export const pct=v=>(v*100).toFixed(1)+'%'
export const btn=(a,label,icon='',cls='',title='')=>`<button type="button" data-do="${esc(a)}" class="${cls}" ${title?'title="'+esc(title)+'" aria-label="'+esc(title)+'"':''}>${icon?ico(icon):''}${label}</button>`
export const ib=(a,icon,title,cls='')=>btn(a,'',icon,'icon '+cls,title)
export const select=(id,options,v,label='Choose')=>`<span class="select"><select aria-label="${label}" data-field="${id}">${options.map(o=>`<option ${o==v?'selected':''}>${esc(o)}</option>`).join('')}</select>${ico('ChevronDown',14)}</span>`
export const num=(id,v,label,min=-4,max=4,step=.1)=>`<input aria-label="${esc(label)}" data-field="${id}" type="number" min="${min}" max="${max}" step="${step}" value="${+v.toFixed(6)}">`
export const field=(label,html)=>`<label class="field"><span>${label}</span>${html}</label>`
export const note=(text,icon='Lightbulb')=>`<div class="note">${ico(icon,18)}<div>${text}</div></div>`
export const value=(a,grad=false,n=3,label='')=>`<button class="val" data-do="trace:${a.id}" title="Trace ${esc(a.name)}">${label||f(grad?a.g:a.v,n)}</button>`
export const title=(name,icon='Focus')=>`<div class="ptitle">${ico(icon,19)}<h3>${name}</h3></div>`
export const sub=n=>String(n).replace(/\d/g,d=>'₀₁₂₃₄₅₆₇₈₉'[d])
export const palette=['#60aaff','#a48aff','#cb8afd','#ffad68','#4fe2bb','#fb839c']
export const plot=(lines,labels=[],fixed=null)=>{
  const vals=lines.flatMap(l=>l.data),min=fixed?fixed[0]:Math.min(0,...vals),max=fixed?fixed[1]:Math.max(.01,...vals)*1.08
  const y=v=>182-(v-min)*160/(max-min),x=(j,n)=>54+j*425/Math.max(1,n-1)
  return `<svg class="plot" viewBox="0 0 500 212" role="img" aria-label="${esc(lines.map(l=>l.name).join(' and '))}">${Array.from({length:5},(_,i)=>`<path d="M54 ${22+i*40}H479" stroke="var(--line)" stroke-dasharray="4 4"/><text x="45" y="${26+i*40}" text-anchor="end">${f(max-(max-min)*i/4,2)}</text>`).join('')}
  ${min<0?`<path d="M54 ${y(0)}H479" stroke="var(--muted)"/>`:''}
  ${lines.map(({data,color})=>`<path fill="none" stroke="${color}" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round" d="M${data.map((v,j)=>x(j,data.length)+' '+y(v)).join('L')}"/><circle cx="${x(data.length-1,data.length)}" cy="${y(data.at(-1))}" r="4" fill="${color}"/>`).join('')}
  ${labels.map((label,i)=>`<text x="${x(i,labels.length)}" y="203" text-anchor="middle">${label}</text>`).join('')}</svg><div class="legend">${lines.map(l=>`<span style="--color:${l.color}">${l.name}</span>`).join('')}</div>`
}
