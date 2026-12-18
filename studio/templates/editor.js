const $=s=>document.querySelector(s);
const searchBox=$('#search'),filterBox=$('#filter'),sourceBox=$('#source');
const records=[...document.querySelectorAll('.record')];
function update(){
 let count=0;
 for(const rec of records){
 const tag=filterBox.value;
 rec.hidden=(tag&&!rec.dataset.tags.split(' ').includes(tag))||
   (sourceBox.value&&sourceBox.value!==rec.dataset.source)||
   !(rec.textContent+rec.dataset.text).toLowerCase().includes(searchBox.value.toLowerCase());
 const link=new URL(rec.href);
 for(const [k,v] of [['flag',tag],['source',sourceBox.value]])v?link.searchParams.set(k,v):link.searchParams.delete(k);
 rec.href=link;
 if(!rec.hidden) count++;
 }
 $('#total').textContent=count;
 if($('#none'))$('#none').hidden=Boolean(count);
}
if(!$('#server-filter')){
 searchBox.oninput=filterBox.onchange=sourceBox.onchange=update;
 update();
}
const active=$('.record.active');
if(active && !active.hidden)active.parentNode.scrollTop=Math.max(0,active.offsetTop-$('.tools').offsetHeight-active.parentNode.offsetTop);
const form=$('#edit'),thread=$('#thread');
if(form && $('#add')){
 const template=thread.querySelector('.msg').cloneNode(true);
 const system=form.elements.system;
 const feedback=$('#feedback');
 const stack=[];
 let dirty=false;
 const items=()=>[...thread.querySelectorAll('.msg')];
 function state(){
   return items().map(el=>({role:el.querySelector('[name=role]').value,content:el.querySelector('textarea').value,score:el.querySelector('.rating').value}));
 }
 function snapshot(){
   stack.push([state(),system?.value]);
   if(stack.length>40)stack.shift();
   dirty=true;
 }
 function render(data){
   thread.replaceChildren();
   data.forEach((m,i)=>{
    const el=template.cloneNode(true);
    el.className='msg '+m.role;
    el.querySelector('[name=role]').value=m.role;
    el.querySelector('[name=role]').ariaLabel='Роль '+(i+1);
    el.querySelector('.rating').value=m.score||'';
    const field=el.querySelector('textarea');
    field.value=m.content;
    field.ariaLabel='Сообщение '+(i+1);
    thread.append(el);
   });
 }
 function apply(data){
   snapshot();
   if(system)system.value='';
   render(data);
 }
 thread.addEventListener('focusin',e=>{
   if(e.target.matches('textarea,select')){
     const before=state(),instruction=system?.value;
     e.target.onchange=()=>{stack.push([before,instruction]);if(stack.length>40)stack.shift();};
   }
 });
 document.addEventListener('input',e=>{if(e.target.form===form){dirty=true;feedback.textContent='';}});
 thread.onchange=e=>{
   if(e.target.name==='role'){
     const el=e.target.closest('.msg');
     el.className='msg '+e.target.value;
     el.querySelector('.rating').value='';
   }
 };
 thread.onclick=e=>{
   const op=e.target.dataset.move;if(!op)return;
   const data=state(),i=items().indexOf(e.target.closest('.msg'));
   if(op==='delete'){
     if(data.length===1)return feedback.textContent='Добавьте другую реплику перед удалением последней.';
     data.splice(i,1);
   }else{
     const j=i+(op==='up'?-1:1);
     if(!data[j])return;
     [data[i],data[j]]=[data[j],data[i]];
   }
   snapshot();render(data);
 };
 $('#add').onclick=()=>{
   snapshot();
   const data=state();
   data.push({role:data.at(-1)?.role==='user'?'assistant':'user',content:''});
   render(data);thread.lastChild.querySelector('textarea').focus();
 };
 $('#undo').onclick=()=>{
   const prev=stack.pop();
   if(!prev)return feedback.textContent='Нет предыдущего состояния сообщений.';
   render(prev[0]);if(system)system.value=prev[1];
   feedback.textContent='Изменение сообщений отменено.';
 };
 for(const button of document.querySelectorAll('.restore')){
   button.onclick=()=>{apply(JSON.parse(document.getElementById(button.dataset.target).textContent));feedback.textContent='Текст восстановлен в черновик. Проверьте оценки и сохраните редакцию.';};
 }
 let busy=false;
 async function send(op){
   if(busy)return;
   busy=true;feedback.textContent="";
   const body=new FormData(form);
   body.set('op',op);
   const snapshotText=JSON.stringify([...body]);
   try{
    const res=await fetch(form.action,{method:'POST',body,headers:{'X-Editor':'1'}});
    const now=new FormData(form);now.set('op',op);
    if(JSON.stringify([...now])!==snapshotText){feedback.textContent='Текст изменился во время запроса. Сверьте редакцию перед продолжением.';return;}
    if(res.redirected){
      if(new URL(res.url).pathname!=='/')throw Error();
      dirty=false;
      location.assign(res.url);
      return;
    }
    const obj=await res.json();
    if(obj.next){
      const target=new URL(obj.next,location.href);
      if(filterBox.value)target.searchParams.set('flag',filterBox.value);
      if(sourceBox.value)target.searchParams.set('source',sourceBox.value);
      dirty=false;location.assign(target);return;
    }
    if(obj.error){feedback.textContent=obj.error;return;}
    if(obj.issue && obj.issue!=='masked'){
      feedback.textContent=obj.issue==='order'?'После необязательной инструкции чередуйте user и assistant. Завершите ответом.':'Проверьте пустые поля и длину сообщений.';
      return;
    }
    const old=state();
    if(system?.value.trim())old.unshift({role:'system',content:system.value});
    if(obj.data.some((m,i)=>m.content!==old[i]?.content)){
      apply(obj.data.map((m,i)=>({...m,score:old[i]?.score})));
      feedback.textContent='Черновик очищен. Заменено значений — '+obj.count+'. Проверьте изменения и сохраните.';
    }else feedback.textContent='Формат корректен. Правила не нашли новых совпадений.';
   }catch{feedback.textContent='Ответ не получен. Черновик сохранён во вкладке. Проверьте соединение и вход.';}
   finally{busy=false;}
 }
 $('#clean').onclick=()=>send('preview');
 form.onsubmit=e=>{e.preventDefault();send('edit');};
 window.addEventListener('beforeunload',e=>{if(dirty){e.preventDefault();e.returnValue=true;}});
 document.addEventListener('keydown',e=>{if(e.ctrlKey&&e.key==='Enter'&&e.target.form===form)form.requestSubmit();});
}
