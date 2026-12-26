const {chromium}=require("playwright");
const {pathToFileURL}=require("url");
const path=require("path");
const assert=require("node:assert/strict");
require("fs").mkdirSync("tmp",{recursive:true});
(async()=>{
  const browser=await chromium.launch({headless:true});
  try {
    for(const [width,height] of [[1344,850],[390,844]]){
      const page=await browser.newPage({viewport:{width,height},hasTouch:width<500});
      const errors=[];
      page.on("pageerror",err=>errors.push(err.message));
      await page.goto(pathToFileURL(path.resolve("web/atlas.html")).href);
      await page.waitForFunction(()=>document.querySelector("#bar").style.width);
      await page.waitForTimeout(500);
      assert.equal(await page.locator("select option").count(),8);
      assert.equal(await page.locator("#area").inputValue(),"Odra");
      await page.screenshot({path:"tmp/atlas-"+width+".png"});
      const canvas=page.locator("canvas");
      const size=await canvas.boundingBox();
      outer:for(let y=100;y<size.height-60;y+=50){
        for(let x=45;x<size.width-55;x+=45){
          await canvas.click({position:{x,y},force:true});
          if(await page.locator("#info").isVisible())break outer;
        }
      }
      assert.equal(await page.locator("#info").isVisible(),true);
      assert.match(await page.locator("#link").getAttribute("href"),/^https:\/\/www.openstreetmap.org\/(way|relation)\/\d+$/);
      await page.locator(".close").click();
      await page.locator("#shade").click();
      await page.locator("#toggle").click();
      await page.locator("#area").selectOption("Stare Miasto");
      await page.locator("#plus").click();
      await page.locator("#reset").click();
      await page.waitForTimeout(200);
      await page.screenshot({path:"tmp/shade-"+width+".png"});
      assert.equal(await page.locator("#key").isVisible(),false);
      assert.equal(await page.locator("#build").innerText(),"1,143");
      assert.deepEqual(errors,[]);
      console.log(width,"OK");
      await page.close();
    }
  } finally {await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1});
