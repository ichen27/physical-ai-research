import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {test} from "node:test";
import {setImmediate as flush} from "node:timers/promises";
import {runInNewContext} from "node:vm";

const source = readFileSync(new URL("../scripts/console/setup.js", import.meta.url), "utf8");
const response = (data, status=200) => ({ok:true, status, json:async () => data});
const preview = height => response({position:{height}, overview:"desk"+height, wrist:"arm"+height});

async function setup() {
  const nodes = new Map(), requests = [], frames = [], redirects = [];
  class Element {
    dataset = {};
    append() {}
    setAttribute() {}
    async decode() {}
    replaceWith(next) { frames.push(next.src.split(",")[1]); }
  }
  function get(id) {
    if (!nodes.has(id)) nodes.set(id, new Element());
    return nodes.get(id);
  }
  const document = {getElementById:get, createElement:() => new Element(), querySelectorAll:() => [],
    body:{replaceChildren(){}}};
  const fetch = async (path, options) => {
    if (path === "/limits") return response({position:{height:[0,300],reach:[0,300],side:[-90,90]},joints:{}});
    return new Promise((resolve,reject) => requests.push({path, options, resolve, reject}));
  };
  runInNewContext(source, {document, Image:Element, fetch, AbortSignal, setTimeout:setImmediate,
    location:{replace:url => redirects.push(url)}});
  await flush();
  return {get, requests, frames, redirects};
}

for (const stale of ["image", "error"]) {
  test("a superseded preview cannot paint its "+stale, async () => {
    const {get, requests, frames} = await setup();
    get("pickup").onclick();
    const old = requests.shift();
    if (stale === "image") old.resolve(preview(250));
    else old.reject(new Error("old error"));
    await flush();
    assert.deepEqual(frames, []);
    assert.equal(get("heightReadout").textContent, undefined);
    assert.equal(get("message").textContent, undefined);
    assert.equal(get("start").disabled, true);
    requests.shift().resolve(preview(185));
    await flush();
    assert.deepEqual(frames, ["desk185","arm185"]);
    assert.match(get("heightReadout").textContent, /185 mm/);
    assert.equal(get("start").disabled, false);
  });
}

test("a claimed Start is polled without a second submission", async () => {
  const {get, requests, redirects} = await setup();
  requests.shift().resolve(preview(250));
  await flush();
  const done = get("start").onclick();
  assert.equal(requests[0].path, "/start");
  requests.shift().resolve(response({pending:"/start/ticket"}, 202));
  await flush();
  await flush();
  assert.equal(requests[0].path, "/start/ticket");
  assert.equal(requests[0].options.method, undefined);
  requests.shift().resolve(response({controls:"/wrist"}));
  await done;
  assert.deepEqual(redirects, ["/wrist"]);
});
