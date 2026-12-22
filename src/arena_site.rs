//! Arena pages: leaderboard, machines and compare view, built from the rows `arena::build` collects.
//!
//! Submissions are untrusted. Text from them is HTML-escaped in markup, and the compare page gets
//! its data as JSON in a non-executing script block with `<`, `>` and `&` written as \u escapes.
//! The scripts build DOM nodes with `textContent`; they never parse data as HTML.
//!
//! Charts follow the report: a backend keeps its colour wherever it appears, labels use text ink,
//! bars are thin with a rounded data end, every chart has a table next to it.

use crate::{registry, report};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fmt::Write;

/// How many rows the chart of a board shows. The table lists all of them.
const CHART_ROWS: usize = 10;

pub fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;").replace('\'', "&#39;")
}

/// JSON that is safe inside a `<script type="application/json">` block.
pub fn script_json(v: &Value) -> String {
    v.to_string().replace('<', "\\u003c").replace('>', "\\u003e").replace('&', "\\u0026").replace('\u{2028}', "\\u2028").replace('\u{2029}', "\\u2029")
}

fn num(v: &Value) -> String {
    v.as_f64().map_or("–".into(), |x| if x >= 100.0 { format!("{x:.0}") } else { format!("{x:.1}") })
}

fn fmt(v: f64) -> String {
    if v >= 100.0 { format!("{v:.0}") } else if v >= 10.0 { format!("{v:.1}") } else { format!("{v:.2}") }
}

fn st<'a>(r: &'a Value, k: &str) -> &'a str {
    r[k].as_str().unwrap_or("")
}

fn backend_name(b: &str) -> String {
    crate::report::backend_label(b)
}

/// The colour class of a backend. Anything unknown is drawn in neutral ink, never in a new hue.
fn backend_class(b: &str) -> &'static str {
    match b {
        "rocm" => "rocm",
        "vulkan" => "vulkan",
        // Another engine on the same channel is a different thing to compare: neutral ink.
        _ => "other",
    }
}

/// Trust marks beside a result: verified by a maintainer, reproducible from its request
/// records, or far from the usual figure for that machine.
fn marks(r: &Value) -> String {
    let mut s = String::new();
    if r["verified"] == true {
        s.push_str(" <span class=\"badge g\">verified</span>");
    } else if r["reproducible"] == true {
        s.push_str(" <span class=\"badge g\">reproducible</span>");
    }
    if r["review"] == true {
        s.push_str(" <span class=\"badge w\">needs review</span>");
    }
    s
}

fn placement(r: &Value) -> String {
    match r["placement"].as_str() {
        Some("full_offload") => "<span class=\"badge g\">all on GPU</span>".to_string(),
        Some("full_offload_with_caveats") => "<span class=\"badge w\">with caveats</span>".to_string(),
        // A server the user started: the engine is named in the backend column, nothing to add.
        // The engine's own word, where it gives one.
        Some(crate::endpoint::VERDICT) => match r["gpu_share"].as_f64() {
            Some(x) if x >= 0.999 => "<span class=badge>engine says all on GPU</span>".to_string(),
            Some(x) => format!("<span class=\"badge w\">engine says {:.0}% on GPU</span>", x * 100.0),
            None => "–".to_string(),
        },
        other => format!("<span class=badge>{}</span>", esc(other.unwrap_or("unknown"))),
    }
}

fn peak(r: &Value) -> String {
    match (r["peak_total_tokens_per_second"].as_f64(), r["peak_total_clients"].as_str()) {
        (Some(v), Some(k)) => format!("{} <span class=sub>at {}</span>", num(&json!(v)), esc(k)),
        _ => "–".into(),
    }
}

const CSP_STATIC: &str = "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'";
const CSP_SCRIPT: &str = "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'";

fn head(title: &str, csp: &str, current: &str) -> String {
    let mut h = format!(
        "<!doctype html><html lang=en><meta charset=utf-8><meta http-equiv=\"Content-Security-Policy\" content=\"{csp}\"><meta name=viewport content=\"width=device-width,initial-scale=1\"><title>{}</title><style>{}{CSS}</style><main>",
        esc(&if current == "index.html" { title.to_string() } else { format!("{title} · Radeon Arena") }),
        report::CSS
    );
    let _ = write!(h, "<h1>{}</h1>", esc(title));
    h.push_str("<nav class=nav aria-label=\"Site\">");
    for (href, name) in [("index.html", "Leaderboard"), ("machines.html", "Machines"), ("compare.html", "Compare"), ("index.html#add", "Add your result")] {
        let _ = write!(h, "<a href=\"{href}\"{}>{name}</a>", if href == current { " aria-current=page" } else { "" });
    }
    h + "</nav>"
}

/// A report page as published on the site: no scripts can run on it, and it links back.
pub fn report_page(html: &str) -> String {
    html.replacen("<meta charset=utf-8>", &format!("<meta charset=utf-8><meta http-equiv=\"Content-Security-Policy\" content=\"{CSP_STATIC}\">"), 1)
        .replacen("<main>", "<main><p class=sub><a href=\"../index.html\">Radeon Arena</a> · full report of one run</p>", 1)
}

struct Bar {
    key: String,
    sub: String,
    class: &'static str,
    value: Option<f64>,
    title: String,
}

/// One horizontal bar with its label and value. `max` is the longest bar of the chart.
fn bar_row(b: &Bar, max: f64) -> String {
    let mut s = format!("<div class=br title=\"{}\"><span class=bk><b>{}</b>", esc(&b.title), esc(&b.key));
    if !b.sub.is_empty() {
        let _ = write!(s, " <span class=sub>{}</span>", esc(&b.sub));
    }
    s.push_str("</span><span class=bt>");
    match b.value {
        Some(v) if max > 0.0 => {
            let _ = write!(s, "<i class=\"bar {}\" style=\"width:calc((100% - 64px)*{:.4})\"></i><span class=bv>{}</span>", b.class, (v / max).clamp(0.0, 1.0), fmt(v));
        }
        _ => s.push_str("<span class=bv>–</span>"),
    }
    s + "</span></div>"
}

fn legend(backends: &[&str]) -> String {
    if backends.len() < 2 {
        return String::new();
    }
    let mut s = String::from("<div class=legend>");
    for b in backends {
        let _ = write!(s, "<span><i class=\"{}\"></i>{}</span>", backend_class(b), esc(&backend_name(b)));
    }
    s + "</div>"
}

/// Backends in a fixed order, so the same backend is always the same bar of a group.
fn backends_of(rows: &[&Value]) -> Vec<String> {
    let mut v: Vec<String> = rows.iter().map(|r| st(r, "backend").to_string()).collect();
    v.sort_by_key(|b| (match b.as_str() { "rocm" => 0, "vulkan" => 1, _ => 2 }, b.clone()));
    v.dedup();
    v
}

pub fn index(rows: &[Value], failed: &[Value], accepted: usize) -> String {
    let mut by_model: BTreeMap<String, Vec<&Value>> = BTreeMap::new();
    for r in rows {
        by_model.entry(r["model"].as_str().unwrap_or("?").to_string()).or_default().push(r);
    }
    let mut h = head("Radeon Arena", CSP_SCRIPT, "index.html");
    let _ = write!(
        h,
        "<p class=sub>Local AI speed on AMD Radeon and Ryzen AI systems, measured with radeon-bench. The built-in engine is llama.cpp {}; other engines are measured as the user runs them. {accepted} run{} · ranked on one user sending 2,048 tokens and receiving 256.</p><p class=sub>Results are self-reported unless marked verified. Every row links to its full report, including what the engine actually placed on the GPU.</p>",
        esc(&registry::engine().source_tag),
        if accepted == 1 { "" } else { "s" }
    );

    // Filters are shown by the script; without it the page is the full ranked tables.
    let mut gpus: Vec<&str> = rows.iter().map(|r| st(r, "gpu")).collect();
    gpus.sort();
    gpus.dedup();
    h.push_str("<form id=f class=\"card filters js\" aria-label=\"Filter and sort the leaderboard\"><label>Model<select name=model><option value=\"\">All models</option>");
    for m in by_model.keys() {
        let _ = write!(h, "<option value=\"{0}\">{0}</option>", esc(m));
    }
    h.push_str("</select></label><label>Engine · channel<select name=backend><option value=\"\">All</option>");
    for b in backends_of(&rows.iter().collect::<Vec<_>>()) {
        let _ = write!(h, "<option value=\"{}\">{}</option>", esc(&b), esc(&backend_name(&b)));
    }
    h.push_str("</select></label><label>GPU<select name=gpu><option value=\"\">All GPUs</option>");
    for g in &gpus {
        let _ = write!(h, "<option value=\"{0}\">{0}</option>", esc(g));
    }
    h.push_str("</select></label><label>Sort by<select name=sort><option value=tps>Tokens/s, fastest first</option><option value=ttft>First-token wait, shortest first</option><option value=peak>Peak total tokens/s, highest first</option><option value=date>Date, newest first</option></select></label><label class=check><input type=checkbox name=verified> Verified only</label><div class=fend><span id=count class=sub role=status></span><button type=button id=reset>Reset</button></div></form>");

    for (model, list) in &mut by_model {
        list.sort_by(|a, b| b["tokens_per_second"].as_f64().unwrap_or(0.0).total_cmp(&a["tokens_per_second"].as_f64().unwrap_or(0.0)));
        let _ = write!(h, "<section class=model data-model=\"{0}\"><h2>{0}</h2>", esc(model));
        let max = list.first().and_then(|r| r["tokens_per_second"].as_f64()).unwrap_or(0.0);
        let backends = backends_of(list);
        let _ = write!(
            h,
            "<div class=\"card chart\"><h3 class=ct>Tokens per second</h3><p class=\"sub cn\">One user, 2,048 tokens in and 256 out. Higher is better.</p>{}<div class=\"bars wide\">",
            legend(&backends.iter().map(String::as_str).collect::<Vec<_>>())
        );
        for r in list.iter().take(CHART_ROWS) {
            let (gpu, system, backend) = (st(r, "gpu"), st(r, "system"), st(r, "backend"));
            let value = r["tokens_per_second"].as_f64();
            let sub = [system.to_string(), backend_name(backend)].iter().filter(|x| !x.is_empty()).cloned().collect::<Vec<_>>().join(" · ");
            let title = format!("{gpu}, {sub}: {} tokens/s", value.map_or("–".into(), fmt));
            h.push_str(&bar_row(&Bar { key: gpu.into(), sub, class: backend_class(backend), value, title }, max));
        }
        let _ = write!(h, "</div><p class=\"sub more\"{}>Top {CHART_ROWS} of {}. The table lists all.</p></div>", if list.len() > CHART_ROWS { "" } else { " hidden" }, list.len());

        h.push_str("<div class=card><div class=wrap><table class=board><thead><tr><th class=js>Compare</th><th>#</th><th>GPU</th><th>System</th><th>Engine · channel</th><th class=n>Tokens/s</th><th class=n>Score</th><th class=n>First token, s</th><th class=n>Peak total tokens/s</th><th>Placement</th><th>Date</th><th>Report</th></tr></thead><tbody>");
        for (i, r) in list.iter().enumerate() {
            let s = |k: &str| esc(st(r, k));
            let f = |k: &str| r[k].as_f64().map(|v| v.to_string()).unwrap_or_default();
            let _ = write!(
                h,
                "<tr data-id=\"{id}\" data-gpu=\"{gpu}\" data-system=\"{system}\" data-backend=\"{backend}\" data-date=\"{date}\" data-verified=\"{ver}\" data-tps=\"{}\" data-ttft=\"{}\" data-peak=\"{}\"><td class=js><label class=pick><input type=checkbox class=pk value=\"{id}\" data-model=\"{model}\" aria-label=\"Compare {gpu}, {bname}\"></label></td>",
                f("tokens_per_second"),
                f("first_token_seconds"),
                f("peak_total_tokens_per_second"),
                id = s("id"),
                gpu = s("gpu"),
                system = s("system"),
                backend = s("backend"),
                date = s("date"),
                ver = if r["verified"] == true { 1 } else { 0 },
                model = esc(model),
                bname = esc(&backend_name(st(r, "backend"))),
            );
            let _ = write!(
                h,
                "<td class=rk>{}</td><td>{}{}</td><td><a href=\"machines.html#{}\">{}</a><br><span class=sub>{}</span></td><td>{}</td><td class=n><b>{}</b></td><td class=n>{}</td><td class=n>{}</td><td class=n>{}</td><td>{}</td><td>{}</td><td><a href=\"{}\">open</a></td></tr>",
                i + 1,
                s("gpu"),
                marks(r),
                s("machine"),
                if st(r, "system").is_empty() { "this machine".into() } else { s("system") },
                s("kernel"),
                esc(&backend_name(st(r, "backend"))),
                num(&r["tokens_per_second"]),
                r["score"].as_f64().map_or("–".to_string(), |v| format!("{v:.0}")),
                num(&r["first_token_seconds"]),
                peak(r),
                placement(r),
                s("date"),
                s("page"),
            );
        }
        h.push_str("</tbody></table></div><p class=\"sub empty\" hidden>No result matches the filters.</p></div></section>");
    }
    if rows.is_empty() {
        h.push_str("<p class=sub>No results yet.</p>");
    }
    if !failed.is_empty() {
        h.push_str("<h2>Could not run</h2><p class=sub>Combinations that were tried and failed. They are part of the record.</p><div class=card><div class=wrap><table><tr><th>GPU</th><th>Model</th><th>Engine · channel</th><th>Reason</th><th>Date</th><th>Report</th></tr>");
        for r in failed {
            let s = |k: &str| esc(st(r, k));
            let _ = write!(h, "<tr><td>{}</td><td>{}</td><td>{}</td><td><span class=\"badge c\">{}</span></td><td>{}</td><td><a href=\"{}\">open</a></td></tr>", s("gpu"), s("model"), s("backend"), s("failure"), s("date"), s("page"));
        }
        h.push_str("</table></div></div>");
    }
    h.push_str(ADD);
    h.push_str("<div id=cmp class=\"cmpbar js\" hidden><span id=cmpt role=status></span><span class=cmpa><a id=cmpgo class=btn>Compare</a><button type=button id=cmpx>Clear</button></span></div>");
    let _ = write!(h, "<footer>The same numbers are in <a href=\"data.json\">data.json</a>. Filters and the compare view need JavaScript; the tables and reports do not.</footer></main><script>{JS_COMMON}{JS_INDEX}</script></html>");
    h
}

const ADD: &str = "<h2 id=add>Add your result</h2><div class=card><ol class=steps>\
<li><b>Run.</b> On the machine, run <code>radeon-bench run</code>. The quick preset is enough for a row here; <code>--preset standard</code> adds long inputs, more clients and a sustained load.</li>\
<li><b>Submit.</b> Run <code>radeon-bench submit &lt;run folder&gt;</code>. It checks the run, writes the submission file into that folder and prints its name. Nothing is uploaded.</li>\
<li><b>Pull request.</b> Add the file, under the name it was given, to <code>submissions/</code> on the <code>arena-data</code> branch and open a pull request against that branch. Only runs with the default settings are listed. A check validates the file; once merged, the site rebuilds.</li>\
</ol><p><b>What the file contains:</b> the machine model, BIOS, kernel and driver versions, and the measurements with a digest of the request records.</p>\
<p><b>What it does not contain:</b> no host name, no serial number, no user name. It is a plain JSON file, so you can read it before sending it. Everything on the <code>arena-data</code> branch is public.</p>\
<p class=sub>Results are self-reported. A run sent with its per-request records is marked reproducible once the figures have been recomputed from them, and verified only when a maintainer lists its file name in <code>verified.txt</code>. A result far from the others for the same machine is marked as needing review. A combination that failed is listed as failed.</p></div>";

/// All results of one GPU in one system, so an owner can see what to expect.
pub fn machines(rows: &[Value], failed: &[Value]) -> String {
    let mut groups: BTreeMap<(String, String, String), (Vec<&Value>, Vec<&Value>)> = BTreeMap::new();
    let key = |r: &Value| (st(r, "gpu").to_string(), st(r, "system").to_string(), st(r, "machine").to_string());
    for r in rows {
        groups.entry(key(r)).or_default().0.push(r);
    }
    for r in failed {
        groups.entry(key(r)).or_default().1.push(r);
    }
    let mut h = head("Machines", CSP_STATIC, "machines.html");
    h.push_str("<p class=sub>Every result from the same GPU in the same system, across models and backends. One user sending 2,048 tokens and receiving 256. Results are self-reported unless marked verified.</p>");
    if groups.is_empty() {
        h.push_str("<p class=sub>No results yet.</p>");
    }
    if groups.len() > 1 {
        h.push_str("<div class=card><ul class=toc>");
        for ((gpu, system, id), (ok, bad)) in &groups {
            let n = ok.len() + bad.len();
            let _ = write!(h, "<li><a href=\"#{}\">{}</a> <span class=sub>{} · {n} result{}</span></li>", esc(id), esc(gpu), esc(system), if n == 1 { "" } else { "s" });
        }
        h.push_str("</ul></div>");
    }
    for ((gpu, system, id), (ok, bad)) in &mut groups {
        let _ = write!(h, "<section id=\"{}\"><h2>{}</h2><p class=sub>{}</p>", esc(id), esc(gpu), esc(system));
        // Newest first, so the chart and the facts describe the machine as last measured.
        ok.sort_by(|a, b| st(b, "date").cmp(st(a, "date")).then(b["tokens_per_second"].as_f64().unwrap_or(0.0).total_cmp(&a["tokens_per_second"].as_f64().unwrap_or(0.0))));
        if !ok.is_empty() {
            let backends = backends_of(ok);
            let mut models: Vec<&str> = ok.iter().map(|r| st(r, "model")).collect();
            models.sort();
            models.dedup();
            let latest = |m: &str, b: &str| ok.iter().find(|r| st(r, "model") == m && st(r, "backend") == b);
            let max = models.iter().flat_map(|m| backends.iter().filter_map(|b| latest(m, b)?["tokens_per_second"].as_f64())).fold(0.0f64, f64::max);
            let _ = write!(
                h,
                "<div class=\"card chart\"><h3>Tokens per second by model</h3><p class=sub>The most recent run of each model and backend. Higher is better.</p>{}<div class=bars>",
                legend(&backends.iter().map(String::as_str).collect::<Vec<_>>())
            );
            for m in &models {
                let _ = write!(h, "<div class=bg><div class=bc>{}</div>", esc(m));
                for b in &backends {
                    let value = latest(m, b).and_then(|r| r["tokens_per_second"].as_f64());
                    let title = format!("{}, {m}: {}", backend_name(b), value.map_or("no result".into(), |v| format!("{} tokens/s", fmt(v))));
                    h.push_str(&bar_row(&Bar { key: backend_name(b).into(), sub: String::new(), class: backend_class(b), value, title }, max));
                }
                h.push_str("</div>");
            }
            h.push_str("</div></div><div class=card><div class=wrap><table class=board><tr><th>Model</th><th>Engine · channel</th><th class=n>Tokens/s</th><th class=n>First token, s</th><th class=n>Peak total tokens/s</th><th>Placement</th><th>Kernel</th><th>Date</th><th>Report</th></tr>");
            let mut listed = ok.clone();
            listed.sort_by(|a, b| st(a, "model").cmp(st(b, "model")).then(b["tokens_per_second"].as_f64().unwrap_or(0.0).total_cmp(&a["tokens_per_second"].as_f64().unwrap_or(0.0))));
            for r in listed {
                let s = |k: &str| esc(st(r, k));
                let _ = write!(
                    h,
                    "<tr><td>{}</td><td>{}{}</td><td class=n><b>{}</b></td><td class=n>{}</td><td class=n>{}</td><td>{}</td><td>{}</td><td>{}</td><td><a href=\"{}\">open</a></td></tr>",
                    s("model"),
                    esc(&backend_name(st(r, "backend"))),
                    marks(r),
                    num(&r["tokens_per_second"]),
                    num(&r["first_token_seconds"]),
                    peak(r),
                    placement(r),
                    s("kernel"),
                    s("date"),
                    s("page"),
                );
            }
            h.push_str("</table></div></div>");
            let facts = &ok[0]["facts"];
            let _ = write!(h, "<div class=card><h3>As last measured</h3><p class=sub>{}</p><div class=wrap><table>", esc(st(ok[0], "date")));
            for (k, label) in [("system", "System"), ("bios", "BIOS"), ("os", "OS"), ("kernel", "Kernel"), ("cpu", "CPU"), ("memory", "Memory split"), ("mesa", "Mesa"), ("linux_firmware", "linux-firmware"), ("gpu_driver", "GPU driver and VBIOS")] {
                let _ = write!(h, "<tr><th scope=row>{label}</th><td>{}</td></tr>", facts[k].as_str().map_or("–".into(), esc));
            }
            h.push_str("</table></div></div>");
        }
        if !bad.is_empty() {
            h.push_str("<div class=card><h3>Could not run</h3><div class=wrap><table><tr><th>Model</th><th>Engine · channel</th><th>Reason</th><th>Date</th><th>Report</th></tr>");
            for r in bad.iter() {
                let s = |k: &str| esc(st(r, k));
                let _ = write!(h, "<tr><td>{}</td><td>{}</td><td><span class=\"badge c\">{}</span></td><td>{}</td><td><a href=\"{}\">open</a></td></tr>", s("model"), esc(&backend_name(st(r, "backend"))), s("failure"), s("date"), s("page"));
            }
            h.push_str("</table></div></div>");
        }
        h.push_str("</section>");
    }
    h + "<footer>Grouped by GPU label and system model as reported by the machine. Two units of the same model share a section.</footer></main></html>"
}

/// The compare view. Its content is built in the browser from the embedded rows.
pub fn compare(rows: &[Value]) -> String {
    let mut h = head("Compare", CSP_SCRIPT, "compare.html");
    h.push_str("<p class=sub>Two to four results of the same model, side by side. The address of this page keeps the selection, so it can be shared.</p><noscript><div class=card><p>This view needs JavaScript. The <a href=\"index.html\">leaderboard</a>, the <a href=\"machines.html\">machine pages</a> and every report work without it.</p></div></noscript>");
    h.push_str("<form id=pick class=\"card js\" aria-label=\"Choose results\"><label class=fl>Model<select id=pm name=model></select></label><p class=sub id=ph>Pick two to four results.</p><div id=pl class=picks></div></form><div id=out class=js></div>");
    let _ = write!(h, "<footer>Colour marks the backend. Letters mark the selected results; a lighter bar is a further result on the same backend.</footer></main><script type=\"application/json\" id=arena-data>{}</script><script>{JS_COMMON}{JS_COMPARE}</script></html>", script_json(&json!({ "rows": rows })));
    h
}

const CSS: &str = r##"
:root{--s-other:#8a8a8a;--diff:rgba(251,179,21,.16);--edge:#8d8d8d}
@media(prefers-color-scheme:dark){:root{--s-other:#8a8a8a;--diff:rgba(251,179,21,.14);--edge:#777}}
[hidden]{display:none!important}a{color:var(--ink);text-underline-offset:2px}
.grid{grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr))}
.nav{display:flex;flex-wrap:wrap;gap:0 20px;margin:10px 0 14px;border-bottom:1px solid var(--rule)}
.nav a{display:inline-flex;align-items:center;min-height:44px;color:var(--ink2);text-decoration:none;border-bottom:2px solid transparent;margin-bottom:-1px}
.nav a:hover{color:var(--ink)}.nav a[aria-current]{color:var(--ink);border-color:var(--ink);font-weight:600}
:not(html).js{display:none}html.js .js{display:revert}html.js .filters{display:grid}html.js .cmpbar{display:flex}
.filters{grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px 14px;align-items:end}
.filters label,.fl{display:flex;flex-direction:column;gap:3px;font-size:13px;color:var(--ink2)}.fl{max-width:340px}
select,button,.btn{min-height:44px;font:inherit;color:var(--ink);background:var(--surface);border:1px solid var(--edge);border-radius:8px;padding:0 14px;max-width:100%}
button,.btn{cursor:pointer;display:inline-flex;align-items:center;text-decoration:none}.btn[aria-disabled]{color:var(--ink2);border-style:dashed;cursor:default}
select:focus-visible,button:focus-visible,a:focus-visible,input:focus-visible{outline:2px solid var(--ink);outline-offset:2px}
input[type=checkbox]{width:20px;height:20px;margin:0;flex:none;accent-color:var(--ink)}
.filters label.check,.picks label{flex-direction:row;align-items:center;gap:10px;min-height:44px;font-size:14px;color:var(--ink)}
.fend{display:flex;align-items:center;justify-content:space-between;gap:12px;grid-column:1/-1}
.pick{display:flex;align-items:center;justify-content:center;width:44px;height:44px;margin:-4px 0}
.picks label{display:flex;padding:4px 0;border-bottom:1px solid var(--rule)}.picks label:last-child{border-bottom:0}.picks{margin-top:6px}
.cmpbar{position:sticky;bottom:12px;z-index:2;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px 14px;margin:16px 0;padding:10px 14px;background:var(--surface);border:1px solid var(--edge);border-radius:10px;box-shadow:0 4px 18px rgba(0,0,0,.18)}
.cmpa{display:flex;gap:8px}
.board{min-width:780px}.board td{vertical-align:middle}.wrap{-webkit-overflow-scrolling:touch}
th[scope=row]{font-weight:400;color:var(--ink2);white-space:nowrap;padding-right:18px;width:1%}
td,th[scope=row]+td{overflow-wrap:anywhere}
.bars{margin:8px 0 2px}.br{display:grid;grid-template-columns:64px minmax(0,1fr);gap:10px;align-items:center}.br+.br{margin-top:2px}
.bars.wide .br{grid-template-columns:minmax(0,300px) minmax(0,1fr)}.bars.wide .br+.br{margin-top:10px}
.bk{font-size:12px;line-height:16px;color:var(--ink2);overflow-wrap:anywhere}.bk b{font-weight:400}.wide .bk{font-size:13px;line-height:18px}.wide .bk b{color:var(--ink);font-weight:600}.bk .sub{font-size:12px}
.bt{display:flex;align-items:center;gap:6px;min-width:0;border-left:1px solid var(--rule);padding:1px 0}
.bar{display:block;flex:none;height:16px;min-width:2px;border-radius:0 4px 4px 0}.bv{font-size:12px;line-height:16px;font-variant-numeric:tabular-nums;white-space:nowrap}
.bt:hover .bar{filter:brightness(.9)}
.other{fill:var(--s-other);background:var(--s-other)}.o1{opacity:.68}.o2{opacity:.46}.o3{opacity:.3}
.bg{margin-top:14px}.bg:first-child{margin-top:0}.bc{font-size:12px;color:var(--ink);margin-bottom:3px;font-variant-numeric:tabular-nums}
.legend{flex-wrap:wrap;gap:4px 16px}.key{list-style:none;margin:0;padding:0}.key li{display:flex;align-items:baseline;gap:8px;padding:5px 0;flex-wrap:wrap}
.key i{display:inline-block;width:10px;height:10px;border-radius:3px;flex:none}.lt{display:inline-block;min-width:20px;text-align:center;border:1px solid var(--edge);border-radius:5px;font-size:12px;font-weight:600;line-height:18px;flex:none}
tr.diff td,tr.diff th{background:var(--diff)}.badge.d::before{content:"≠ ";color:var(--ink)}
.steps{margin:0 0 10px;padding-left:22px}.steps li{margin:6px 0}.card p{margin:8px 0 0}.card p.sub{margin:0}
.toc{margin:0;padding-left:18px}.toc li{padding:3px 0}.toc a{display:inline-block;padding:8px 0}
section{scroll-margin-top:12px}
@media(max-width:620px){main{padding:18px 12px 56px}.card{padding:12px}h1{font-size:22px}.bars.wide .br{grid-template-columns:minmax(0,1fr);gap:3px}.br{grid-template-columns:52px minmax(0,1fr);gap:8px}.fend{flex-wrap:wrap}}
"##;

const JS_COMMON: &str = r##"'use strict';
var d=document;
function q(e,s){return Array.prototype.slice.call(e.querySelectorAll(s))}
function el(t,c,x){var e=d.createElement(t);if(c)e.className=c;if(x!=null)e.textContent=x;return e}
function clear(e){while(e.firstChild)e.removeChild(e.firstChild)}
function fmt(v){return v>=100?v.toFixed(0):v>=10?v.toFixed(1):v.toFixed(2)}
function bname(b){var N={rocm:'ROCm',vulkan:'Vulkan',cpu:'CPU',npu:'NPU'};if(N[b]&&b!=='cpu'&&b!=='npu')return 'llama.cpp · '+N[b];var i=(b||'').lastIndexOf('-'),c=i>0?N[b.slice(i+1)]:null;return c?b.slice(0,i)+' · '+c:(b||'?')}
function bcls(b){return b==='rocm'?'rocm':b==='vulkan'?'vulkan':'other'}
function barRow(key,sub,cls,v,max,title){
var r=el('div','br'),k=el('span','bk'),t=el('span','bt');r.title=title;k.appendChild(el('b',null,key));
if(sub){k.appendChild(d.createTextNode(' '));k.appendChild(el('span','sub',sub))}
if(v!=null&&max>0){var i=el('i','bar '+cls);i.style.width='calc((100% - 64px)*'+Math.min(1,Math.max(0,v/max)).toFixed(4)+')';t.appendChild(i);t.appendChild(el('span','bv',fmt(v)))}
else t.appendChild(el('span','bv','–'));
r.appendChild(k);r.appendChild(t);return r}
"##;

const JS_INDEX: &str = r##"(function(){
var f=d.getElementById('f');if(!f)return;
d.documentElement.classList.add('js');
var secs=q(d,'section.model'),count=d.getElementById('count'),cmp=d.getElementById('cmp'),cmpt=d.getElementById('cmpt'),go=d.getElementById('cmpgo'),boxes=q(d,'input.pk'),E=f.elements;
var M={tps:{dir:-1,h:'Tokens per second',n:'One user, 2,048 tokens in and 256 out. Higher is better.',u:'tokens/s'},
ttft:{dir:1,h:'Wait for the first token, seconds',n:'One user, 2,048 tokens in and 256 out. Lower is better.',u:'s'},
peak:{dir:-1,h:'Peak total tokens per second',n:'Summed over all clients, at the client count where it was highest. Higher is better.',u:'tokens/s'}};
var KEYS=['model','backend','gpu','sort'];
function at(tr,k){return tr.getAttribute('data-'+k)||''}
function nm(tr,k){var v=parseFloat(at(tr,k));return isFinite(v)?v:null}
function apply(){
var sort=E.sort.value,key=M[sort]?sort:'tps',m=M[key],shown=0,total=0;
secs.forEach(function(sec){
var tb=sec.querySelector('tbody'),trs=q(tb,'tr'),off=!!E.model.value&&at(sec,'model')!==E.model.value,vis=[];
total+=trs.length;sec.hidden=off;
trs.forEach(function(tr){var ok=!off&&(!E.backend.value||at(tr,'backend')===E.backend.value)&&(!E.gpu.value||at(tr,'gpu')===E.gpu.value)&&(!E.verified.checked||at(tr,'verified')==='1');tr.hidden=!ok;if(ok)vis.push(tr)});
vis.sort(function(a,b){
if(sort==='date'){var x=at(a,'date'),y=at(b,'date');if(x!==y)return x<y?1:-1}
else{var p=nm(a,key),r=nm(b,key);if(p!==r){if(p==null)return 1;if(r==null)return -1;return(p-r)*m.dir}}
return(nm(b,'tps')||0)-(nm(a,'tps')||0)});
vis.forEach(function(tr,i){tb.appendChild(tr);tr.querySelector('.rk').textContent=String(i+1)});
var items=vis.filter(function(tr){return nm(tr,key)!=null}).slice(0,10),max=0,box=sec.querySelector('.bars'),more=sec.querySelector('.more');
items.forEach(function(tr){max=Math.max(max,nm(tr,key))});
clear(box);
items.forEach(function(tr){var v=nm(tr,key),b=at(tr,'backend'),g=at(tr,'gpu'),sub=[at(tr,'system'),bname(b)].filter(Boolean).join(' · ');
box.appendChild(barRow(g,sub,bcls(b),v,max,g+', '+sub+': '+fmt(v)+' '+m.u))});
sec.querySelector('.ct').textContent=m.h;sec.querySelector('.cn').textContent=m.n;
more.hidden=vis.length<=10;more.textContent='Top 10 of '+vis.length+'. The table lists all.';
sec.querySelector('.chart').hidden=!items.length;sec.querySelector('.empty').hidden=vis.length>0;
shown+=vis.length});
count.textContent='Showing '+shown+' of '+total+' result'+(total===1?'':'s');
}
function save(){
var p=[];KEYS.forEach(function(k){var v=E[k].value;if(v&&!(k==='sort'&&v==='tps'))p.push(k+'='+encodeURIComponent(v))});
if(E.verified.checked)p.push('verified=1');
try{history.replaceState(null,'',p.length?'#'+p.join('&'):location.pathname+location.search)}catch(e){}
}
function load(){
var h=location.hash.slice(1);if(h.indexOf('=')<0)return;
h.split('&').forEach(function(kv){var i=kv.indexOf('='),k=kv.slice(0,i),v;try{v=decodeURIComponent(kv.slice(i+1))}catch(e){return}
if(k==='verified')E.verified.checked=v==='1';
else if(KEYS.indexOf(k)>=0){for(var j=0;j<E[k].options.length;j++)if(E[k].options[j].value===v)E[k].selectedIndex=j}});
}
function picked(){
var on=boxes.filter(function(b){return b.checked}),model=on.length?on[0].getAttribute('data-model'):null;
boxes.forEach(function(b){b.disabled=!b.checked&&(on.length>=4||(model!==null&&b.getAttribute('data-model')!==model))});
cmp.hidden=!on.length;
cmpt.textContent=on.length+' selected'+(on.length<2?'. Pick two to four results of the same model.':' · '+model);
if(on.length>=2){go.setAttribute('href','compare.html#r='+on.map(function(b){return encodeURIComponent(b.value)}).join(','));go.removeAttribute('aria-disabled')}
else{go.removeAttribute('href');go.setAttribute('aria-disabled','true')}
}
f.addEventListener('submit',function(e){e.preventDefault()});
f.addEventListener('change',function(){apply();save()});
d.getElementById('reset').addEventListener('click',function(){f.reset();apply();save()});
d.getElementById('cmpx').addEventListener('click',function(){boxes.forEach(function(b){b.checked=false});picked()});
boxes.forEach(function(b){b.addEventListener('change',picked)});
window.addEventListener('hashchange',function(){if(location.hash.indexOf('=')>=0){f.reset();load();apply()}});
load();apply();picked();
})();"##;

const JS_COMPARE: &str = r##"(function(){
var src=d.getElementById('arena-data'),out=d.getElementById('out'),pm=d.getElementById('pm'),pl=d.getElementById('pl'),ph=d.getElementById('ph');if(!src||!out)return;
var rows=[];try{rows=JSON.parse(src.textContent).rows||[]}catch(e){}
d.documentElement.classList.add('js');
var byId=Object.create(null),models=[],sel=[],L=['A','B','C','D'];
rows.forEach(function(r){if(typeof r.id==='string'){byId[r.id]=r;if(models.indexOf(r.model)<0)models.push(r.model)}});
models.sort();
var FACTS=[['backend','Backend'],['score','Score'],['efficiency','Efficiency'],['date','Date'],['status','Status'],['system','System'],['bios','BIOS'],['os','OS'],['kernel','Kernel'],['cpu','CPU'],['power','CPU power policy'],['memory','Memory split'],['mesa','Mesa'],['linux_firmware','linux-firmware'],['gpu_driver','GPU driver and VBIOS'],['engine','Engine'],['preset','Preset'],['placement','Placement'],['layers','Layers on GPU'],['model_buffers','Model buffers'],['peak_vram','Peak VRAM'],['least_free_ram','Least free RAM'],['caveats','Disabled or on CPU'],['digest','Cell digest']];
function name(r){return[r.gpu,r.system,bname(r.backend),r.date].filter(Boolean).join(' · ')}
function fact(r,k){
if(k==='backend')return bname(r.backend);if(k==='date')return r.date||'–';if(k==='status')return (r.verified?'verified':r.reproducible?'reproducible':'self-reported')+(r.review?' · needs review':'');
var v=r.facts&&r.facts[k];return v==null||v===''?'–':String(v)}
function parse(){
var m=/(?:^|&)r=([^&]*)/.exec(location.hash.slice(1)),ids=[],got=[];
if(m){try{ids=decodeURIComponent(m[1]).split(',')}catch(e){}}
ids.forEach(function(id){var r=byId[id];if(r&&got.indexOf(r)<0&&got.length<4&&(!got.length||r.model===got[0].model))got.push(r)});
return got}
function save(){try{history.replaceState(null,'',sel.length?'#r='+sel.map(function(r){return encodeURIComponent(r.id)}).join(','):location.pathname+location.search)}catch(e){}}
function shade(i){var n=0;for(var j=0;j<i;j++)if(sel[j].backend===sel[i].backend)n++;return bcls(sel[i].backend)+(n?' o'+Math.min(n,3):'')}
function picker(){
clear(pl);
rows.filter(function(r){return r.model===pm.value}).sort(function(a,b){return(b.tokens_per_second||0)-(a.tokens_per_second||0)}).forEach(function(r){
var lab=el('label'),box=el('input');box.type='checkbox';box.checked=sel.indexOf(r)>=0;box.disabled=!box.checked&&sel.length>=4;
box.addEventListener('change',function(){if(box.checked){if(sel.length<4)sel.push(r)}else sel=sel.filter(function(x){return x!==r});save();picker();render()});
lab.appendChild(box);lab.appendChild(el('span',null,name(r)+' · '+(typeof r.tokens_per_second==='number'?fmt(r.tokens_per_second)+' tokens/s':'–')+(r.verified?' · verified':'')));pl.appendChild(lab)});
ph.textContent=sel.length+' of 4 selected. Pick two to four results.';
}
function table(head,body,marks){
var w=el('div','wrap'),t=el('table'),tr=el('tr');head.forEach(function(h,i){tr.appendChild(el('th',i&&!marks?'n':null,h))});t.appendChild(tr);
body.forEach(function(row,ri){var tr=el('tr',marks&&marks[ri]?'diff':null);row.forEach(function(c,i){var e;if(i===0){e=el('th',null,c);e.scope='row';if(marks&&marks[ri]){e.appendChild(d.createTextNode(' '));e.appendChild(el('span','badge d','differs'))}}else e=el('td',marks?null:'n',c);tr.appendChild(e)});t.appendChild(tr)});
w.appendChild(t);return w}
function chart(title,note,unit,cats,get){
var card=el('div','card chart'),box=el('div','bars'),max=0,vals=cats.map(function(c){return sel.map(function(r){var v=get(r,c.k);return typeof v==='number'&&isFinite(v)?v:null})});
vals.forEach(function(a){a.forEach(function(v){if(v!=null)max=Math.max(max,v)})});
card.appendChild(el('h3',null,title));card.appendChild(el('p','sub',note));
if(!(max>0)){card.appendChild(el('p','sub','No measurement in the selected results.'));return card}
cats.forEach(function(c,ci){var g=el('div','bg');g.appendChild(el('div','bc',c.label));
sel.forEach(function(r,i){var v=vals[ci][i];g.appendChild(barRow(L[i],'',shade(i),v,max,L[i]+' · '+name(r)+', '+c.label+': '+(v==null?'no measurement':fmt(v)+' '+unit)))});box.appendChild(g)});
card.appendChild(box);
var det=el('details');det.appendChild(el('summary',null,'Table'));
det.appendChild(table(['Request'].concat(sel.map(function(r,i){return L[i]})),cats.map(function(c,ci){return[c.label].concat(vals[ci].map(function(v){return v==null?'–':fmt(v)}))})));
card.appendChild(det);return card}
function keys(field,cmpf){var k=[];sel.forEach(function(r){Object.keys(r[field]||{}).forEach(function(x){if(k.indexOf(x)<0)k.push(x)})});return k.sort(cmpf)}
function render(){
clear(out);
if(sel.length<2){out.appendChild(el('p','sub',sel.length?'One result selected. Pick at least one more of the same model.':'Nothing selected yet. Pick results above, or tick rows on the leaderboard.'));return}
var card=el('div','card'),ul=el('ul','key');card.appendChild(el('h3',null,sel[0].model));
sel.forEach(function(r,i){var li=el('li'),sw=el('i',shade(i));li.appendChild(el('span','lt',L[i]));li.appendChild(sw);li.appendChild(el('span',null,name(r)));
if(r.verified)li.appendChild(el('span','badge g','verified'));
if(/^runs\/[A-Za-z0-9-]+\.html$/.test(r.page||'')){var a=el('a',null,'full report');a.href=r.page;li.appendChild(a)}ul.appendChild(li)});
card.appendChild(ul);out.appendChild(card);
var tiers=keys('tiers',function(a,b){var x=a.split('/').map(Number),y=b.split('/').map(Number);return(x[0]-y[0])||(x[1]-y[1])}).map(function(k){var p=k.split('/');return{k:k,label:p[0]+' in / '+(p[1]||'?')+' out'}});
var levels=keys('concurrency',function(a,b){return Number(a)-Number(b)}).map(function(k){return{k:k,label:k+(k==='1'?' client':' clients')}});
var grid=el('div','grid');
grid.appendChild(chart('Generation speed','Tokens per second after the first token, one user, by request size in tokens. Higher is better.','tokens/s',tiers,function(r,k){return r.tiers&&r.tiers[k]&&r.tiers[k].tokens_per_second}));
grid.appendChild(chart('Wait for the first token','Seconds from sending the request, one user, by request size in tokens. Lower is better.','s',tiers,function(r,k){return r.tiers&&r.tiers[k]&&r.tiers[k].first_token_seconds}));
if(levels.length){
grid.appendChild(chart('Total output with several users','Tokens per second summed over all clients, each sending 2,048 in / 256 out. Higher is better.','tokens/s',levels,function(r,k){return r.concurrency&&r.concurrency[k]&&r.concurrency[k].total_tokens_per_second}));
grid.appendChild(chart('Speed each user sees','Median tokens per second per client. Higher is better.','tokens/s',levels,function(r,k){return r.concurrency&&r.concurrency[k]&&r.concurrency[k].per_user_tokens_per_second}))}
out.appendChild(grid);
var body=[],marks=[],n=0;
FACTS.forEach(function(f){var v=sel.map(function(r){return fact(r,f[0])}),diff=v.some(function(x){return x!==v[0]});if(v.every(function(x){return x==='–'}))return;body.push([f[1]].concat(v));marks.push(diff);if(diff)n++});
var fc=el('div','card');fc.appendChild(el('h3',null,'Configuration'));fc.appendChild(el('p','sub',n?n+' of '+body.length+' rows differ. They are marked.':'The selected results report the same configuration.'));
fc.appendChild(table([''].concat(sel.map(function(r,i){return L[i]})),body,marks));out.appendChild(fc);
}
function start(){
sel=parse();
clear(pm);models.forEach(function(m){var o=el('option',null,m);o.value=m;pm.appendChild(o)});
if(sel.length)pm.value=sel[0].model;
picker();render();
}
pm.addEventListener('change',function(){sel=[];save();picker();render()});
d.getElementById('pick').addEventListener('submit',function(e){e.preventDefault()});
window.addEventListener('hashchange',start);
start();
})();"##;
