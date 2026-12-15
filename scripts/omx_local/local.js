"use strict";
const $ = id => document.getElementById(id);
const tab = crypto.randomUUID();
const labels = ["Base","Shoulder","Elbow","Wrist bend","Wrist roll"];
const directions = [["Back","Forward"],["Right","Left"],["Down","Up"]];
const size = {joint:1,move:2};
let mode = "move", state, sent, picture, pictureTime = -Infinity, latest = 0;

function post(path, data, keepalive=false) {
  return fetch(path,{method:"POST",headers:{"Content-Type":"application/json","X-OMX-Tab":tab},
    body:JSON.stringify(data),cache:"no-store",signal:AbortSignal.timeout(1100),keepalive});
}

function update() {
  const fresh = state && performance.now()-latest < 800;
  if (!state?.camera) pictureTime = -Infinity;
  const usable = fresh && state.owner && state.camera && performance.now()-pictureTime < 650 && !document.hidden;
  const stage = fresh ? state.stage : "Disconnected";
  const waiting = sent && sent === state?.ticket;
  const canMove = usable && stage === "Enabled" && !waiting;
  $("status").textContent = stage;
  $("clock").textContent = state?.left ? Math.floor(state.left/60)+":"+String(state.left%60).padStart(2,"0") : "";
  $("message").textContent = !fresh ? "Local connection lost. Check the arm and power switch." :
    !state.owner && state.left ? "Another tab controls this session." :
    stage === "Checked" && !state.camera ? "Wrist video lost. Check the connection again." : state.message;
  $("check").disabled = waiting || !["Offline","Blocked","Off","Checked"].includes(stage);
  $("enable").disabled = !usable || waiting || stage !== "Checked";
  $("release").disabled = fresh && ["Offline","Off","Blocked"].includes(stage);
  $("video").hidden = !usable;
  $("placeholder").hidden = !!usable;
  document.querySelectorAll("[data-jog]").forEach(b => b.disabled = !canMove);
  const values = fresh && state[mode==="move"?"xyz":"deg"];
  document.querySelectorAll("#axes output").forEach((o,i) => o.textContent = values ? values[i]+(mode==="move"?" mm":"°"):"—");
  $("finger").textContent = fresh && state.deg ? state.deg[5]+"°":"—";
}

async function command(op, axis, step) {
  if (op!=="stop" && (!state?.ticket || sent === state.ticket)) return;
  const ticket = state?.ticket;
  if (op!=="stop") sent = ticket;
  update();
  try {
    const result = await post("/command",{op,axis,step,ticket});
    if (!result.ok) throw Error();
  } catch {
    sent = null;
    latest = -Infinity;
    update();
  }
}

function makeButton(parent, title, action) {
  const b = document.createElement("button");
  b.textContent = title;
  b.onclick = action;
  parent.append(b);
  return b;
}

function draw(next) {
  mode = next;
  const moving = mode === "move";
  $("guide").textContent = moving ? "Forward moves away from the base. Left and right are from behind the arm. Positions are encoder estimates." : "Angles are measured relative to calibration. Use the smallest step to verify direction.";
  $("axes").classList.toggle("joints",!moving);
  for (const m of ["move","joint"]) $(m).setAttribute("aria-pressed",mode===m);
  $("steps").replaceChildren();
  for (const n of moving?[2,5,10]:[1,3,5]) {
    const b = makeButton($("steps"),n+(moving?" mm":"°"),()=>{size[mode]=n;draw(mode)});
    b.setAttribute("aria-pressed",size[mode]===n);
  }
  $("axes").replaceChildren();
  for(let i=0;i<(moving?3:5);i++){
    const r = document.createElement("div");
    r.className="axis";
    const label=document.createElement("span");
    label.append(moving?"XYZ"[i]:labels[i],document.createElement("output"));
    r.append(label);
    for(const sign of [-1,1]){
      const text = moving ? directions[i][sign===1?1:0] : sign===1?"+":"−";
      const b=makeButton(r,text,()=>command(mode,i,sign*size[mode]));
      b.dataset.jog="";
      if(!moving)b.setAttribute("aria-label",labels[i]+(sign===1?" increase":" decrease"));
    }
    $("axes").append(r);
  }
  update();
}

async function poll() {
  try {
    const r = await post("/status",{visible:!document.hidden,decoded:performance.now()-pictureTime<650});
    if(!r.ok) throw Error();
    state=await r.json();
    latest=performance.now();
  } catch {latest=-Infinity}
  update();
  setTimeout(poll,document.hidden?900:150);
}

async function pollImage() {
  if(state?.owner && state.camera && !document.hidden){
    try {
      const r=await post("/frame",{});
      if(r.status===200){
        const url=URL.createObjectURL(await r.blob());
        if(picture)URL.revokeObjectURL(picture);
        picture=url;
        $("video").src=url;
        await $("video").decode();
        pictureTime=performance.now();
      }
    } catch {pictureTime=-Infinity}
  }
  setTimeout(pollImage,state?.camera?100:350);
}

$("check").onclick=()=>command("check");
$("enable").onclick=()=>$("consent").showModal();
$("cancel").onclick=()=>$("consent").close();
$("confirm").onclick=()=>{$("consent").close();command("enable")};
$("release").onclick=()=>command("stop");
$("open").onclick=()=>command("joint",5,5);
$("close").onclick=()=>command("joint",5,-5);
for(const m of ["move","joint"])$(m).onclick=()=>draw(m);
window.addEventListener("keydown",e=>{
  if(e.repeat && (e.key==="Enter" || e.key===" "))e.preventDefault();
  if(e.key==="Escape"&&!$("consent").open)command("stop");
});
window.addEventListener("pagehide",()=>{if(state?.owner)post("/command",{op:"stop"},true).catch(()=>{})});
draw("move");
poll();
pollImage();
