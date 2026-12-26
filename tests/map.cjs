const {chromium}=require("playwright")
const assert=require("node:assert/strict")
const fs=require("node:fs")
fs.mkdirSync("tmp",{recursive:true})
;(async()=>{
 const browser=await chromium.launch({headless:true,args:['--enable-unsafe-swiftshader']})
 try{
  for(const [width,height] of [[1360,820],[390,844]]){
   const page=await browser.newPage({viewport:{width,height},hasTouch:width<500})
   const errors=[],ranges=[]
   page.on('pageerror',e=>errors.push(e.message))
   page.on('response',r=>{if(r.url().includes('survey.pmtiles'))ranges.push(r.status())})
   await page.goto("http://127.0.0.1:8017/")
   await page.waitForSelector('body[data-ready=true]',{state:'attached',timeout:15000})
   console.log("Local idle in ms",Math.round(await page.evaluate(()=>performance.now())))
   console.log(width,await page.textContent('#error'),errors,ranges.length)
   await page.screenshot({path:'tmp/live-'+width+'.png'})
   assert.deepEqual(errors,[])
   assert.equal(await page.textContent('#error'),'')
   assert.equal(await page.locator('#district option').count(),8)
   assert(ranges.length>1&&ranges.every(r=>r===206))
   await page.getByText('OSM outlines',{exact:true}).click()
   const popup=page.locator('.maplibregl-popup')
   outer:for(let y=height*0.3;y<height*0.6;y+=24){
     for(let x=width*0.53;x<width*0.78;x+=26){
       await page.mouse.click(x,y)
       if(await popup.count()) break outer
     }
   }
   assert.match(await popup.innerText({timeout:2000}),/Survey/)
   await page.locator('.maplibregl-popup-close-button').click()
   await page.locator('#district').selectOption('odra')
   await page.locator('[data-key="classes"]').click()
   await page.locator('[data-key="off"]').click()
   await page.locator('#home').click()
   await page.waitForTimeout(1000)
   await page.screenshot({path:'tmp/live-classes-'+width+'.png'})
   assert.equal(await page.textContent('#error'),'')
   assert.deepEqual(errors,[])
   await page.close()
  }
 }finally{await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1})
