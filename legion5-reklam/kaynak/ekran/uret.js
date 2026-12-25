// Ekran goruntulerini kare kare uretir: node uret.js <dongu|dogus> <cikti> <parca> <parca_sayisi>
const {chromium}=require('playwright');const fs=require('fs');const path=require('path');
const cl=(x,a=0,b=1)=>Math.min(b,Math.max(a,x)),oc=x=>1-Math.pow(1-cl(x),3),sm=x=>{x=cl(x);return x*x*(3-2*x)};
const MOD={
  dongu:{n:240,f:t=>[t+3,{rise:1,zoom:1.0}]},
  dogus:{n:120,f:t=>[t+1,{rise:sm((t-.42)/.75),sunY:.09+.41*oc((t-.42)/1.75),zoom:1+.05*sm(t/4),emb:sm((t-1.0)/1.0)}]},
};
(async()=>{const [,,mod,out,i,k]=process.argv;const M=MOD[mod];fs.mkdirSync(out,{recursive:true});
const b=await chromium.launch({args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist']});
const p=await b.newPage();await p.goto('file://'+path.join(__dirname,'lejyoner.html')+'?w=1440&h=900');
for(let f=+i;f<M.n;f+=+k){const d=await p.evaluate(([t,o])=>window.grab(t,o,'image/jpeg',.96),M.f(f/30));fs.writeFileSync(path.join(out,String(f).padStart(4,'0')+'.jpg'),Buffer.from(d,'base64'))}
await b.close();console.log('tamam',mod,i)})();
