// Dependency-free Chrome DevTools Protocol checks. Uses an isolated temporary profile.
// CHROME_BIN may override the local Google Chrome executable.
const fs=require('node:fs');
const path=require('node:path');
const os=require('node:os');
const assert=require('node:assert/strict');
const {spawn}=require('node:child_process');
const {pathToFileURL}=require('node:url');
const root=path.resolve(__dirname,'..');
const chromeBin=process.env.CHROME_BIN||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const profile=fs.mkdtempSync(path.join(os.tmpdir(),'gaac-oasp-browser-'));
const results=[],errors=[],requests=[];
let chrome,ws,id=0,session;
const pending=new Map(),listeners=new Map();
function delay(ms){return new Promise(r=>setTimeout(r,ms));}
function event(method){return new Promise(resolve=>{const arr=listeners.get(method)||[];arr.push(resolve);listeners.set(method,arr);});}
function send(method,params={},useSession=true){return new Promise((resolve,reject)=>{const callId=++id;const timeout=setTimeout(()=>{pending.delete(callId);reject(new Error('CDP timeout: '+method));},20000);pending.set(callId,{resolve,reject,timeout});ws.send(JSON.stringify({id:callId,method,params,...(useSession&&session?{sessionId:session}:{})}));});}
async function evaluate(expression){const r=await send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});if(r.exceptionDetails)throw new Error(r.exceptionDetails.text+': '+JSON.stringify(r.exceptionDetails.exception));return r.result.value;}
async function check(name,fn){await fn();results.push({name,status:'passed'});console.log('PASS',name);}
async function click(selector){await evaluate(`document.querySelector(${JSON.stringify(selector)}).click()`);}
async function set(id,value){await evaluate(`(()=>{const e=document.getElementById(${JSON.stringify(id)});${typeof value==='boolean'?'e.checked='+value:'e.value='+JSON.stringify(String(value))};e.dispatchEvent(new Event('input',{bubbles:true}));})()`);}
async function text(id){return evaluate(`document.getElementById(${JSON.stringify(id)}).textContent`);}
async function shot(name){const r=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false});fs.writeFileSync(path.join(root,'reports',name),Buffer.from(r.data,'base64'));}
async function navigate(url){const loaded=event('Page.loadEventFired');await send('Page.navigate',{url});await loaded;await delay(150);}

(async()=>{
 try{
  if(typeof WebSocket==='undefined')throw new Error('Node with built-in WebSocket is required');
  const endpoint=await new Promise((resolve,reject)=>{
   chrome=spawn(chromeBin,['--headless=new','--remote-debugging-port=0','--user-data-dir='+profile,'--no-first-run','--no-default-browser-check','--disable-background-networking','--disable-component-update','--disable-sync','--disable-extensions','--hide-scrollbars','about:blank'],{stdio:['ignore','ignore','pipe']});
   let stderr='';const timeout=setTimeout(()=>reject(new Error('Chrome launch timed out')),20000);
   chrome.on('error',e=>{clearTimeout(timeout);reject(e);});chrome.stderr.on('data',d=>{stderr+=d;const match=stderr.match(/DevTools listening on (ws:\/\/[^\s]+)/);if(match){clearTimeout(timeout);resolve(match[1]);}});
  });
  ws=new WebSocket(endpoint);await new Promise((resolve,reject)=>{ws.addEventListener('open',resolve,{once:true});ws.addEventListener('error',reject,{once:true});});
  ws.addEventListener('message',e=>{const data=JSON.parse(e.data);if(data.id){const p=pending.get(data.id);if(p){pending.delete(data.id);clearTimeout(p.timeout);data.error?p.reject(new Error(JSON.stringify(data.error))):p.resolve(data.result);}}else{if(data.method==='Runtime.exceptionThrown')errors.push(data.params.exceptionDetails);if(data.method==='Network.requestWillBeSent')requests.push(data.params.request.url);const arr=listeners.get(data.method);if(arr){listeners.delete(data.method);arr.forEach(f=>f(data.params));}}});
  const target=await send('Target.createTarget',{url:'about:blank'},false);session=(await send('Target.attachToTarget',{targetId:target.targetId,flatten:true},false)).sessionId;
  await send('Page.enable');await send('Runtime.enable');await send('Network.enable');
  await send('Emulation.setDeviceMetricsOverride',{width:1440,height:1000,deviceScaleFactor:1,mobile:false});
  const url=pathToFileURL(path.join(root,'index.html')).href;await navigate(url);
  await check('offline file report initializes',async()=>assert.match(await evaluate('document.title'),/OASP CUDA/));
  await check('accepted backend and precision are real CUDA FP32',async()=>{assert.equal(await evaluate('D.numeric.dtype'),'float32');assert.equal(await evaluate('D.behavior_count'),29);});
  await check('report headings use declarative wording and revision r1.1',async()=>{const headings=await evaluate('Array.from(document.querySelectorAll("h1,h2,h3,summary")).map(e=>e.textContent)');assert.ok(headings.every(t=>!/[？?]|如何|什么|由谁|凭什么|为什么|哪些|怎样|是否/.test(t)),JSON.stringify(headings));assert.equal(await evaluate('D.report_revision'),'r1.1');});
  await check('all 39 displayed real checks pass',async()=>{assert.equal(await evaluate('document.querySelectorAll("#test-table tbody tr").length'),39);assert.equal(await evaluate('D.tests.filter(t=>t.status!=="pass").length'),0);});
  await check('eight numeric comparisons show matching greedy tokens',async()=>{assert.equal(await evaluate('document.querySelectorAll("#numeric-rows tr").length'),8);assert.ok(await evaluate('D.numeric.results.every(r=>r.variants.every(v=>v.greedy_equal))'));});
  await shot('desktop-overview.png');
  await check('architecture selection points to real source',async()=>{await click('[data-layer="3"]');assert.match(await text('layer-text'),/FP32/);assert.equal(await evaluate('document.getElementById("layer-file").getAttribute("href")'),'src/backend.rs');});
  await check('protocol filter selects core cases',async()=>{await click('[data-filter="CORE"]');assert.ok(await evaluate('Array.from(document.querySelectorAll("#test-table tbody tr")).every(t=>t.cells[0].textContent.startsWith("CORE"))'));});
  await check('search, evidence detail and reset work',async()=>{await click('[data-filter="all"]');await set('test-search','SCHED-02');assert.equal(await evaluate('document.querySelectorAll("#test-table tbody tr").length'),1);await click('#test-table summary');assert.match(await evaluate('document.querySelector("#test-table pre").textContent'),/task.preempted/);await set('test-search','');});
  await check('three actual traces render valid task packets',async()=>{for(let i=0;i<3;i++){await evaluate(`document.getElementById('trace-select').value=${i};document.getElementById('trace-select').dispatchEvent(new Event('change'))`);const packet=JSON.parse(await text('trace-packet'));assert.match(packet.task_id,/^tsk_/);assert.match(packet.type,/^task\./);assert.ok(await evaluate('document.querySelectorAll("#timeline li").length>0'));}});
  await check('all local evidence links and anchors resolve',async()=>{const hrefs=await evaluate('Array.from(document.querySelectorAll("a[href]")).map(a=>a.getAttribute("href"))');for(const href of hrefs){if(/^https?:/.test(href))continue;const u=new URL(href,url);if(u.protocol==='file:'){assert.ok(fs.existsSync(decodeURIComponent(u.pathname)),href);if(u.pathname===new URL(url).pathname&&u.hash)assert.ok(await evaluate(`!!document.getElementById(${JSON.stringify(decodeURIComponent(u.hash.slice(1)))})`),href);}}});
  await evaluate('document.getElementById("results").scrollIntoView({behavior:"instant"})');await delay(100);await shot('desktop-results.png');
  await check('no horizontal overflow at 320/390/768/1440px',async()=>{for(const width of [320,390,768,1440]){await send('Emulation.setDeviceMetricsOverride',{width,height:900,deviceScaleFactor:1,mobile:width<500});await delay(70);const m=await evaluate('({w:innerWidth,scroll:document.documentElement.scrollWidth})');assert.ok(m.scroll<=m.w+1,JSON.stringify(m));}});
  await send('Emulation.setDeviceMetricsOverride',{width:390,height:844,deviceScaleFactor:1,mobile:true});await evaluate('window.scrollTo(0,0)');await delay(80);await shot('mobile-overview.png');
  await evaluate('document.getElementById("trace").scrollIntoView({behavior:"instant"})');await delay(80);await shot('mobile-trace.png');
  await check('print keeps results and deferred matrix visible',async()=>{await send('Emulation.setEmulatedMedia',{media:'print'});assert.ok(await evaluate('["results","next","precision"].every(id=>getComputedStyle(document.getElementById(id)).display!=="none")'));await send('Emulation.setEmulatedMedia',{media:''});});
  await check('no JS errors and no runtime HTTP dependencies',async()=>{assert.deepEqual(errors,[]);assert.deepEqual(requests.filter(u=>/^https?:/.test(u)),[]);});
  fs.writeFileSync(path.join(root,'reports/browser-results.json'),JSON.stringify({status:'passed',date:'2026-12-13',mode:'isolated headless Chrome, file://',checks:results,uncaught_errors:errors,runtime_http_requests:requests.filter(u=>/^https?:/.test(u)),screenshots:['desktop-overview.png','desktop-results.png','mobile-overview.png','mobile-trace.png']},null,2)+'\n');
  console.log(`${results.length} browser checks passed`);
 }catch(error){results.push({name:'browser run',status:'failed',error:String(error)});fs.writeFileSync(path.join(root,'reports/browser-results.json'),JSON.stringify({status:'failed',checks:results,uncaught_errors:errors},null,2)+'\n');console.error(error);process.exitCode=1;
 }finally{for(const p of pending.values())clearTimeout(p.timeout);if(ws)ws.close();if(chrome){chrome.kill('SIGTERM');await delay(200);}try{fs.rmSync(profile,{recursive:true,force:true});}catch{}}
})();
