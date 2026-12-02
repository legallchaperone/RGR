"""Dependency-free local human judging module."""

import hashlib
import json

import rubric

__all__ = ["launch_human_ui"]


_HUMAN_UI_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>CF-VEdit Human Judge</title>
<style>
body{font-family:-apple-system,system-ui,Segoe UI,sans-serif;margin:0;padding:16px;background:#0f1115;color:#e6e6e6}
#nav{display:flex;gap:8px;align-items:center;margin:8px 0}
#status{margin-left:auto;color:#9ca3af}
.videos{display:flex;gap:16px;flex-wrap:wrap}
.videos figure{margin:0}
video{width:420px;max-width:46vw;background:#000;border-radius:8px}
h3{margin:4px 0}
.box{background:#1a1d24;border:1px solid #2a2f3a;border-radius:10px;padding:12px 16px;margin:12px 0}
label.chk{display:block;margin:4px 0}
.flags label{margin-right:18px;display:inline-block}
button{background:#3b82f6;color:#fff;border:0;border-radius:8px;padding:8px 16px;font-size:14px;cursor:pointer}
button.secondary{background:#374151}
textarea{width:100%;background:#0f1115;color:#e6e6e6;border:1px solid #2a2f3a;border-radius:8px;padding:8px;box-sizing:border-box}
.muted{color:#9ca3af;font-size:13px}
</style></head><body>
<div id="nav">
  <button class="secondary" onclick="go(-1)">&larr; Prev</button>
  <button class="secondary" onclick="go(1)">Next &rarr;</button>
  <span id="counter"></span><span id="status"></span>
</div>
<div id="meta"></div>
<div class="videos">
  <figure><h3>Source</h3><video id="src" controls loop muted></video></figure>
  <figure><h3>Edited</h3><video id="edt" controls loop muted></video></figure>
</div>
<div class="box"><b>Preserve items &mdash; how well is each left unchanged? (0-4)</b><div id="preserve"></div></div>
<div class="box"><b>Counterfactual effects &mdash; how well is each realised? (0-4)</b><div id="effects"></div></div>
<div class="box flags"><b>Overall (0-4, 4 = best)</b><div id="scalars"></div></div>
<div class="box muted" id="anchors"></div>
<div class="box"><b>Short reason</b><br><textarea id="short_reason" rows="2"></textarea></div>
<div id="nav"><button onclick="save(true)">Save &amp; next</button>
  <button class="secondary" onclick="save(false)">Save</button></div>
<script>
let samples=[], i=0;
function el(id){return document.getElementById(id);}
async function load(){samples=await (await fetch('api/samples')).json(); render();}
let LEVELS=[], ANCHORS={};
function scoreRow(container, key, label, value){
  const wrap=document.createElement('div'); wrap.className='chk';
  wrap.appendChild(document.createTextNode(label+' '));
  LEVELS.forEach(function(lv){
    const l=document.createElement('label'); l.style.marginRight='8px';
    const rb=document.createElement('input'); rb.type='radio'; rb.name=container+'__'+key;
    rb.value=lv; rb.checked=(value===lv); rb.title=ANCHORS[lv];
    l.appendChild(rb); l.appendChild(document.createTextNode(' '+lv));
    wrap.appendChild(l);
  });
  wrap.dataset.key=key;
  el(container).appendChild(wrap);
}
function scores(container, items, existing){
  const c=el(container); c.innerHTML='';
  if(!items.length){c.innerHTML='<span class="muted">none</span>'; return;}
  items.forEach(function(it){
    scoreRow(container, it.id, '['+it.id+'] '+it.label, existing[it.id]);
  });
}
function getScores(container){
  const out={};
  Array.prototype.slice.call(el(container).querySelectorAll('div.chk')).forEach(function(row){
    const sel=row.querySelector('input:checked');
    if(sel){out[row.dataset.key]=parseInt(sel.value,10);}
  });
  return out;
}
function render(){
  const s=samples[i];
  el('counter').textContent=(i+1)+' / '+samples.length+'  ['+s.sample_id+']';
  el('meta').innerHTML='<div class="box"><div><b>'+s.operation+'</b> &mdash; '+s.instruction+'</div>'
    +'<div class="muted">target: '+s.target_ref+' &middot; prediction status: '+s.status+'</div></div>';
  el('src').src='video/source/'+s.sample_id;
  if(s.has_edited){el('edt').src='video/edited/'+s.sample_id; el('edt').style.display='';}
  else {el('edt').removeAttribute('src'); el('edt').style.display='none';}
  LEVELS=s.levels; ANCHORS=s.anchors;
  el('anchors').innerHTML=LEVELS.map(function(lv){return lv+' = '+ANCHORS[lv];}).join(' &middot; ');
  scores('preserve', s.preserve_items, s.existing.preserve_scores);
  scores('effects', s.effects, s.existing.effect_scores);
  el('scalars').innerHTML='';
  scoreRow('scalars','edit_score','Target removed', s.existing.edit_score);
  scoreRow('scalars','temporal_consistency','Temporal consistency', s.existing.temporal_consistency);
  scoreRow('scalars','artifact_freedom','Artifact freedom (4 = clean)', s.existing.artifact_freedom);
  el('short_reason').value=s.existing.short_reason||'';
  setStatus(s.saved_ids);
}
function setStatus(ids){el('status').textContent=ids.length+' / '+samples.length+' labeled';}
function go(d){i=Math.max(0,Math.min(samples.length-1,i+d)); render();}
async function save(next){
  const s=samples[i];
  const scalars=getScores('scalars');
  const effects=getScores('effects');
  // edit_score 0 means the target is still there, so nothing downstream follows.
  if(scalars.edit_score===0){Object.keys(effects).forEach(function(k){effects[k]=0;});}
  const payload={sample_id:s.sample_id, preserve_scores:getScores('preserve'),
    effect_scores:effects, edit_score:scalars.edit_score,
    temporal_consistency:scalars.temporal_consistency, artifact_freedom:scalars.artifact_freedom,
    short_reason:el('short_reason').value};
  const r=await (await fetch('api/save',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify(payload)})).json();
  if(r.ok){
    samples[i].existing={preserve_scores:payload.preserve_scores, effect_scores:payload.effect_scores,
      edit_score:payload.edit_score, temporal_consistency:payload.temporal_consistency,
      artifact_freedom:payload.artifact_freedom, short_reason:payload.short_reason};
    samples.forEach(function(x){x.saved_ids=r.saved_ids;});
    setStatus(r.saved_ids); if(next) go(1);
  } else { alert('save failed: '+r.error); }
}
load();
</script></body></html>
"""


def launch_human_ui(run_name, annotator_id, host="127.0.0.1", port=0, open_browser=True):
    from bench import (
        BENCHMARK_VERSION,
        ROOT,
        invalidate_human_derivatives,
        load_contract_for_manifest_row,
        normalize_score_row,
        prediction_bundle_sha256,
        read_jsonl,
        resolve_repo_path,
        sha256_file,
        utc_now,
        validate_predictions,
        write_json,
        write_jsonl,
    )
    import http.server
    import socketserver
    import webbrowser
    from urllib.parse import urlparse

    rows, predictions, run_meta, run_dir = validate_predictions(run_name)
    rows = sorted(
        rows,
        key=lambda row: hashlib.sha256(
            f"{annotator_id}:{row['sample_id']}".encode("utf-8")
        ).hexdigest(),
    )
    pred_by_id = {row["sample_id"]: row for row in predictions}
    manifest_by_id = {row["sample_id"]: row for row in rows}
    output_path = ROOT / "results" / run_name / "human" / f"{annotator_id}.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def load_saved():
        return {row["sample_id"]: row for row in read_jsonl(output_path)} if output_path.exists() else {}

    def sample_view(index, saved):
        manifest_row = rows[index]
        sample_id = manifest_row["sample_id"]
        contract = load_contract_for_manifest_row(manifest_row)
        prediction = pred_by_id[sample_id]
        existing = saved.get(sample_id, {})
        return {
            "index": index,
            "sample_id": sample_id,
            "instruction": manifest_row["instruction"],
            "operation": manifest_row["operation"],
            "target_ref": manifest_row["target_ref"],
            "preserve_items": [
                {"id": item["id"], "label": item["description"]}
                for item in contract["preserve_items"]
            ],
            "effects": [
                {"id": item["id"], "label": f"{item['kind']}: {item['description']}"}
                for item in contract["effects"]
            ],
            "status": prediction.get("status"),
            "has_edited": bool(prediction.get("video")),
            "saved_ids": sorted(saved.keys()),
            "levels": list(rubric.LEVELS),
            "anchors": {str(level): text for level, text in rubric.LEVEL_ANCHORS.items()},
            "existing": {
                "preserve_scores": existing.get("preserve_scores", {}),
                "effect_scores": existing.get("effect_scores", {}),
                "edit_score": existing.get("edit_score"),
                "temporal_consistency": existing.get("temporal_consistency"),
                "artifact_freedom": existing.get("artifact_freedom"),
                "short_reason": existing.get("short_reason", ""),
            },
        }

    def save_label(payload):
        sample_id = payload["sample_id"]
        manifest_row = manifest_by_id[sample_id]
        contract = load_contract_for_manifest_row(manifest_row)
        row = normalize_score_row(
            {
                "edit_score": payload.get("edit_score"),
                "preserve_scores": payload.get("preserve_scores", {}),
                "effect_scores": payload.get("effect_scores", {}),
                "temporal_consistency": payload.get("temporal_consistency"),
                "artifact_freedom": payload.get("artifact_freedom"),
                "short_reason": payload.get("short_reason", ""),
            },
            sample_id,
            "human",
            pred_by_id[sample_id].get("status", "failed"),
            contract,
        )
        row["annotator_id"] = annotator_id
        saved = load_saved()
        saved[sample_id] = row
        ordered = [saved[r["sample_id"]] for r in rows if r["sample_id"] in saved]
        invalidate_human_derivatives(ROOT / "results" / run_name)
        write_jsonl(output_path, ordered)
        write_json(
            output_path.with_suffix(".meta.json"),
            {
                "annotator_id": annotator_id,
                "backend": "human_ui",
                "created_at": utc_now(),
                "run_name": run_name,
                "benchmark_version": BENCHMARK_VERSION,
                "asset_bundle_sha256": run_meta["asset_bundle_sha256"],
                "prediction_bundle_sha256": prediction_bundle_sha256(
                    run_dir, predictions
                ),
                "normalized_judge_sha256": sha256_file(output_path),
            },
        )
        return {"ok": True, "saved_ids": sorted(saved.keys())}

    def serve_video(handler, video_path):
        if not video_path.exists():
            handler.send_error(404)
            return
        file_size = video_path.stat().st_size
        range_header = handler.headers.get("Range")
        start, end = 0, file_size - 1
        partial = bool(range_header and range_header.startswith("bytes="))
        if partial:
            spec = range_header[len("bytes="):].split("-")
            start = int(spec[0]) if spec[0] else 0
            if len(spec) > 1 and spec[1]:
                end = min(int(spec[1]), file_size - 1)
        length = end - start + 1
        handler.send_response(206 if partial else 200)
        handler.send_header("Content-Type", "video/mp4")
        handler.send_header("Accept-Ranges", "bytes")
        if partial:
            handler.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        handler.send_header("Content-Length", str(length))
        handler.end_headers()
        with video_path.open("rb") as handle:
            handle.seek(start)
            handler.wfile.write(handle.read(length))

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def _send_json(self, obj, code=200):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            route = urlparse(self.path).path
            if route in ("/", "/index.html"):
                body = _HUMAN_UI_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif route == "/api/samples":
                saved = load_saved()
                self._send_json([sample_view(i, saved) for i in range(len(rows))])
            elif route.startswith("/video/source/"):
                manifest_row = manifest_by_id.get(route[len("/video/source/"):])
                if not manifest_row:
                    self.send_error(404)
                else:
                    serve_video(self, resolve_repo_path(manifest_row["source_video"]))
            elif route.startswith("/video/edited/"):
                prediction = pred_by_id.get(route[len("/video/edited/"):])
                if not prediction or not prediction.get("video"):
                    self.send_error(404)
                else:
                    serve_video(self, run_dir / prediction["video"])
            else:
                self.send_error(404)

        def do_POST(self):
            if urlparse(self.path).path != "/api/save":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                self._send_json(save_label(payload))
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, code=400)

    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    server = Server((host, port), Handler)
    url = f"http://{host}:{server.server_address[1]}/"
    print(f"CF-VEdit human judge for run '{run_name}' (annotator: {annotator_id})")
    print(f"open {url}")
    print(f"labels save to results/{run_name}/human/{annotator_id}.jsonl  (Ctrl-C to stop)")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping human judge")
    finally:
        server.server_close()
    return 0
