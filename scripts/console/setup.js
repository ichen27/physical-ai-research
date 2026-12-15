"use strict";
const $ = id => document.getElementById(id);
const angles = {perspective:[117,-22], sideView:[90,-10], top:[90,-85]};
const defaults = {reach:190, side:0, height:185, forward:200, left:0, azimuth:117, elevation:-22};
const settings = {...defaults};
let rendering = false, starting = false, generation = 0, ready = 0;

function message(text, error=false) {
  $("message").textContent = text;
  $("message").dataset.error = error;
}

function setting(group, key, title, min, max) {
  const label = document.createElement("label");
  const input = document.createElement("input");
  const output = document.createElement("output");
  label.className = "setting";
  input.type = "range";
  input.id = key;
  input.min = min;
  input.max = max;
  input.setAttribute("aria-label", title);
  input.oninput = () => { settings[key] = Number(input.value); change(); };
  label.append(title,input,output);
  $(group).append(label);
}

setting("arm","height","Height",90,195);
setting("arm","reach","Reach",150,210);
setting("arm","side","Side",-40,40);
setting("ball","forward","Distance",180,240);
setting("ball","left","Offset",-60,60);

function change() {
  if (starting) return;
  for (const input of document.querySelectorAll("input")) {
    const n = settings[input.id];
    const side = input.id === "side" || input.id === "left";
    const unit = side && n ? n > 0 ? " L" : " R" : "";
    input.value = n;
    const text = Math.abs(n) + " mm" + unit;
    input.nextElementSibling.textContent = text;
    input.setAttribute("aria-valuetext", text);
  }
  for (const [id,[az,el]] of Object.entries(angles))
    $(id).setAttribute("aria-pressed", settings.azimuth === az && settings.elevation === el);
  generation++;
  $("start").disabled = true;
  if (!rendering) preview();
}

async function post(path, body) {
  const r = await fetch(path, {method:"POST", headers:{"Content-Type":"application/json"},
    body:JSON.stringify(body),signal:AbortSignal.timeout(10000)});
  if (r.status === 409) throw Error("Wait for the arm to finish its step, then try again.");
  if (r.status === 400) throw Error("Try a different gripper position.");
  if (!r.ok) throw Error("Setup unavailable. Reload to reconnect.");
  return r.json();
}

async function preview() {
  rendering = true;
  const version = generation;
  try {
    const result = await post("/preview", settings);
    const images = await Promise.all(["overview","wrist"].map(async id => {
      const image = new Image();
      image.src = "data:image/jpeg;base64," + result[id];
      image.id = id;
      image.alt = $(id).alt;
      image.draggable = false;
      await image.decode();
      return image;
    }));
    for (const image of images) $(image.id).replaceWith(image);
    if (version === generation) {
      ready = version;
      $("start").disabled = false;
      message("Start replaces the current trial and closes this view.");
    }
  } catch (error) {
    message(error.message,true);
  } finally {
    rendering = false;
    if (version !== generation) preview();
  }
}

function orbit(az, el) {
  settings.azimuth = ((Math.round(az) % 360 + 540) % 360) - 180;
  settings.elevation = Math.min(-8,Math.max(-85,Math.round(el)));
  change();
}

let drag;
$("orbit").onpointerdown = e => {
  if (starting || !e.isPrimary || e.button !== 0) return;
  $("orbit").setPointerCapture(e.pointerId);
  drag = {x:e.clientX,y:e.clientY,az:settings.azimuth,el:settings.elevation};
};
$("orbit").onpointermove = e => {
  if (!drag || !e.isPrimary || starting) return;
  orbit(drag.az + (e.clientX-drag.x)*.36, drag.el + (e.clientY-drag.y)*.24);
};
$("orbit").onlostpointercapture = () => {drag = null;};
for (const [id, values] of Object.entries(angles)) $(id).onclick = () => orbit(...values);
$("rotateLeft").onclick = () => orbit(settings.azimuth-15,settings.elevation);
$("rotateRight").onclick = () => orbit(settings.azimuth+15,settings.elevation);
$("reset").onclick = () => {Object.assign(settings,defaults); change();};
$("random").onclick = () => {
  settings.forward = 180 + Math.round(Math.random()*30);
  settings.left = Math.round(Math.random()*80)-40;
  change();
};
$("start").onclick = async () => {
  if (starting || rendering || ready !== generation) return;
  starting = true;
  const inputs = document.querySelectorAll("input,button");
  for (const input of inputs) input.disabled = true;
  message("Opening the wrist camera…");
  try {
    const result = await post("/start", settings);
    document.body.replaceChildren();
    location.replace(result.controls);
  } catch (error) {
    message(error.message,true);
    starting = false;
    for (const input of inputs) input.disabled = false;
  }
};
change();
