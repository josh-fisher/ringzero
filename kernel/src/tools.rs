// Typed program tools: a manifest in /var/lib/ringzero/tools/NAME.tool turns a WASI program in /bin into a tool
// with named, typed parameters next to the built-in ones. The model calls it like any other tool
// (loan(amount=450000, rate_percent=5.75, years=25)); the grammar (gram.rs) holds the call to the manifest's
// schema as it does for the built-in tools, and the kernel runs the program in the WASI sandbox (wasm.rs) with the
// values as its arguments, in manifest order: there is no command line for the model to write or quote.
//
// Manifests are read once at boot, before the grammar and the system prompt are built, from ringzero's own data
// directory: the agent's file tools cannot write there (agent::fs_tool) and programs can only read it (wasm.rs),
// so only the user installs a tool. The format follows /var/lib/ringzero/settings: key=value lines, # comments.
//
//   name=loan                       tool name: a-z, 0-9, _ (at most 24 bytes), not a built-in tool's name
//   program=loan                    /bin/PROGRAM.wasm (default: the name)
//   effects=none                    none (computes only) | writes (changes files: a low-confidence call asks)
//                                   | asks (every call asks y/N, like rm)
//   description=...                 what the tool does, for the model (one line, at most 400 bytes)
//   param=NAME TYPE required|optional DESCRIPTION
//                                   TYPE: number (decimal), integer, string, path, enum(a|b|c); at most 4,
//                                   in argument order, required ones first
use crate::agent::{Spec, Ty};
use crate::klog;
use crate::log::SBuf;
use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;

pub const DIR: &str = "/var/lib/ringzero/tools";
/// Each tool adds its JSON line (about 100 tokens) to the boot prefix that every conversation starts from.
const MAX_TOOLS: usize = 8;
/// agent::Call keeps 4 arguments.
const MAX_PARAMS: usize = 4;
/// gram::G buffers a tool or parameter name in 24 bytes.
const NAME_MAX: usize = 24;
const DESC_MAX: usize = 400;
const FILE_MAX: usize = 4096;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Effects {
    None,
    Writes,
    Asks,
}

struct Tool {
    name: &'static str,
    program: &'static str,
    effects: Effects,
    params: &'static [(&'static str, Ty, bool)],
    json: &'static str,
}

static mut TOOLS: Vec<Tool> = Vec::new();
/// The built-in specs followed by the manifest tools' specs; empty until load().
static mut ALL: Vec<Spec> = Vec::new();

fn tools() -> &'static [Tool] {
    unsafe { &*core::ptr::addr_of!(TOOLS) }
}

/// The tool table the grammar, validation and the prompt use (agent::specs).
pub fn specs() -> &'static [Spec] {
    let all = unsafe { &*core::ptr::addr_of!(ALL) };
    if all.is_empty() { &crate::agent::BUILTIN_SPECS } else { all }
}

pub fn count() -> usize {
    tools().len()
}

/// The manifest tools' JSON lines for the system prompt, after the built-in ones.
pub fn json() -> impl Iterator<Item = &'static str> {
    tools().iter().map(|t| t.json)
}

pub fn effects(name: &str) -> Option<Effects> {
    tools().iter().find(|t| t.name == name).map(|t| t.effects)
}

fn leak(s: &str) -> &'static str {
    Box::leak(String::from(s).into_boxed_str())
}

/// Boot: read every NAME.tool in DIR (sorted), skip the ones that do not parse, log each outcome.
pub fn load() {
    if !crate::fs::mounted() {
        return;
    }
    let Ok(list) = crate::fs::list(DIR) else { return }; // no directory: no manifest tools
    let mut files: Vec<String> = list.into_iter().filter(|(n, dir, _)| !dir && n.ends_with(".tool")).map(|e| e.0).collect();
    files.sort();
    let mut loaded: Vec<Tool> = Vec::new();
    for f in files {
        let path = format!("{}/{}", DIR, f);
        if loaded.len() == MAX_TOOLS {
            klog!(b'W', "tools: {} skipped: at most {} manifest tools", path, MAX_TOOLS);
            continue;
        }
        let r = crate::fs::read(&path, 0, FILE_MAX).map_err(String::from).and_then(|(b, size)| {
            if size > FILE_MAX as u64 {
                return Err(format!("over {} bytes", FILE_MAX));
            }
            parse(&b, &loaded)
        });
        match r {
            Ok(t) => {
                klog!(b'I', "tools: {} from {}: /bin/{}.wasm, {} parameters, effects {:?}", t.name, path, t.program,
                    t.params.len(), t.effects);
                loaded.push(t);
            }
            Err(e) => klog!(b'W', "tools: {} skipped: {}", path, e),
        }
    }
    if loaded.is_empty() {
        return;
    }
    let mut all: Vec<Spec> = crate::agent::BUILTIN_SPECS.to_vec();
    all.extend(loaded.iter().map(|t| (t.name, t.params)));
    unsafe {
        *core::ptr::addr_of_mut!(TOOLS) = loaded;
        *core::ptr::addr_of_mut!(ALL) = all;
    }
}

fn ident(v: &str, what: &str) -> Result<&'static str, String> {
    let ok = !v.is_empty() && v.len() <= NAME_MAX && v.as_bytes()[0].is_ascii_lowercase()
        && v.bytes().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_');
    if !ok {
        return Err(format!("{} '{}': a-z first, then a-z, 0-9 or _, at most {} bytes", what, v, NAME_MAX));
    }
    Ok(leak(v))
}

fn ty(v: &str) -> Result<Ty, String> {
    Ok(match v {
        "number" => Ty::Num,
        "integer" => Ty::Int,
        "string" => Ty::Str(&[]),
        "path" => Ty::Path,
        _ => {
            let Some(inner) = v.strip_prefix("enum(").and_then(|r| r.strip_suffix(')')) else {
                return Err(format!("type '{}': number, integer, string, path or enum(a|b|c)", v));
            };
            let vals: Vec<&'static str> = inner.split('|').map(str::trim).map(leak).collect();
            if vals.iter().any(|x| x.is_empty() || x.len() > NAME_MAX || x.contains(char::is_whitespace)) {
                return Err(format!("enum values '{}': one word each, at most {} bytes", inner, NAME_MAX));
            }
            Ty::Str(Box::leak(vals.into_boxed_slice()))
        }
    })
}

/// JSON string as the chat template's tojson renders it (UTF-8 kept).
fn quote(s: &str) -> String {
    let mut q = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => q.push_str("\\\""),
            '\\' => q.push_str("\\\\"),
            '\n' => q.push_str("\\n"),
            '\t' => q.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(q, "\\u{:04x}", c as u32);
            }
            c => q.push(c),
        }
    }
    q.push('"');
    q
}

/// The tool's JSON line, in the layout of the built-in ones (agent::TOOLS).
fn to_json(name: &str, desc: &str, params: &[(&str, Ty, bool, &str)]) -> String {
    let mut j = format!("{{\"type\": \"function\", \"function\": {{\"name\": \"{}\", \"description\": {}, \
        \"parameters\": {{\"type\": \"object\", \"properties\": {{", name, quote(desc));
    for (i, (p, t, _, d)) in params.iter().enumerate() {
        let kind = match t {
            Ty::Num => "number",
            Ty::Int => "integer",
            _ => "string",
        };
        let _ = write!(j, "{}\"{}\": {{\"type\": \"{}\"", if i > 0 { ", " } else { "" }, p, kind);
        if let Ty::Str(a) = t {
            if !a.is_empty() {
                let vals: Vec<String> = a.iter().map(|v| quote(v)).collect();
                let _ = write!(j, ", \"enum\": [{}]", vals.join(", "));
            }
        }
        if !d.is_empty() {
            let _ = write!(j, ", \"description\": {}", quote(d));
        }
        j.push('}');
    }
    j.push('}');
    let req: Vec<String> = params.iter().filter(|p| p.2).map(|p| quote(p.0)).collect();
    if !req.is_empty() {
        let _ = write!(j, ", \"required\": [{}]", req.join(", "));
    }
    j.push_str("}}}");
    j
}

/// The first whitespace-separated word of s and the rest after it.
fn word(s: &str) -> (&str, &str) {
    let s = s.trim_start();
    s.split_at(s.find(char::is_whitespace).unwrap_or(s.len()))
}

fn parse(b: &[u8], loaded: &[Tool]) -> Result<Tool, String> {
    let s = core::str::from_utf8(b).map_err(|_| String::from("not UTF-8 text"))?;
    let (mut name, mut program, mut desc, mut effects) = (None, None, None, Effects::None);
    let mut params: Vec<(&'static str, Ty, bool, &str)> = Vec::new();
    for (i, line) in s.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let at = |e: String| format!("line {}: {}", i + 1, e);
        let Some((k, v)) = line.split_once('=') else { return Err(at(String::from("expected key=value"))) };
        let (k, v) = (k.trim(), v.trim());
        match k {
            "name" => name = Some(ident(v, "name").map_err(at)?),
            "program" => program = Some(ident(v, "program").map_err(at)?),
            "description" => desc = Some(v),
            "effects" => {
                effects = match v {
                    "none" => Effects::None,
                    "writes" => Effects::Writes,
                    "asks" => Effects::Asks,
                    _ => return Err(at(format!("effects '{}': none, writes or asks", v))),
                }
            }
            "param" => {
                let (n, rest) = word(v);
                let (t, rest) = word(rest);
                let (r, rest) = word(rest);
                if r.is_empty() {
                    return Err(at(String::from("param=NAME TYPE required|optional DESCRIPTION")));
                }
                let req = match r {
                    "required" => true,
                    "optional" => false,
                    _ => return Err(at(format!("'{}': required or optional", r))),
                };
                let n = ident(n, "parameter").map_err(at)?;
                if params.iter().any(|p| p.0 == n) {
                    return Err(at(format!("parameter '{}' twice", n)));
                }
                if req && params.iter().any(|p| !p.2) {
                    return Err(at(format!("required parameter '{}' after an optional one", n)));
                }
                params.push((n, ty(t).map_err(at)?, req, rest.trim()));
            }
            _ => return Err(at(format!("unknown key '{}'", k))),
        }
    }
    let name = name.ok_or("no name=")?;
    let desc = desc.filter(|d| !d.is_empty()).ok_or("no description=")?;
    if desc.len() > DESC_MAX {
        return Err(format!("description over {} bytes", DESC_MAX));
    }
    if params.len() > MAX_PARAMS {
        return Err(format!("{} parameters, at most {}", params.len(), MAX_PARAMS));
    }
    if crate::agent::BUILTIN_SPECS.iter().any(|s| s.0 == name) || loaded.iter().any(|t| t.name == name) {
        return Err(format!("the tool name '{}' is taken", name));
    }
    let json = leak(&to_json(name, desc, &params));
    let spec: Vec<(&'static str, Ty, bool)> = params.iter().map(|p| (p.0, p.1, p.2)).collect();
    Ok(Tool { name, program: program.unwrap_or(name), effects, params: Box::leak(spec.into_boxed_slice()), json })
}

/// The program's argv for a call: the program, then the values in manifest order. A left-out optional parameter
/// ends the arguments, so a value after one is an error for the model (positional arguments cannot skip).
fn argv(t: &Tool, args: &[(&str, &str)]) -> Result<Vec<String>, String> {
    let mut words = alloc::vec![String::from(t.program)];
    let mut gap: Option<&str> = None;
    for (p, _, _) in t.params {
        match args.iter().find(|(k, _)| k == p) {
            Some((_, v)) => {
                if let Some(g) = gap {
                    return Err(format!("{} takes its arguments in order: give {} too, or leave out {}", t.name, g, p));
                }
                words.push(String::from(*v));
            }
            None => gap = gap.or(Some(*p)),
        }
    }
    Ok(words)
}

/// Run manifest tool `name` with the call's arguments (validated against its spec by agent::validate).
/// false = `name` is not a manifest tool.
pub fn exec<const N: usize>(name: &str, args: &[(&str, &str)], o: &mut SBuf<N>) -> bool {
    let Some(t) = tools().iter().find(|t| t.name == name) else { return false };
    let words = match argv(t, args) {
        Ok(w) => w,
        Err(e) => {
            let _ = write!(o, "error: {}", e);
            return true;
        }
    };
    if t.effects == Effects::Asks {
        let q = format!("\n[agent] wants to run the tool {} ({}). Proceed?", name, words[1..].join(" "));
        if !crate::shell::confirm(&q) {
            let _ = write!(o, "{}", crate::agent::DECLINED);
            return true;
        }
    }
    crate::wasm::tool_argv(&words, o);
    true
}

/// Boot self-test: a manifest parses into the expected spec and JSON line; malformed ones are refused.
pub fn selftest() -> bool {
    let m = b"# test\nname=loan\nprogram=loan\neffects=none\ndescription=Loan \"calc\"\n\
        param=amount number required the amount\nparam=years integer required\nparam=unit enum(m|y) optional\n";
    let ok1 = match parse(m, &[]) {
        Ok(t) => t.name == "loan" && t.effects == Effects::None && t.params.len() == 3
            && matches!(t.params[0].1, Ty::Num) && matches!(t.params[1].1, Ty::Int)
            && matches!(t.params[2].1, Ty::Str(a) if a == ["m", "y"]) && !t.params[2].2
            && t.json == "{\"type\": \"function\", \"function\": {\"name\": \"loan\", \"description\": \"Loan \\\"calc\\\"\", \
                \"parameters\": {\"type\": \"object\", \"properties\": {\"amount\": {\"type\": \"number\", \"description\": \
                \"the amount\"}, \"years\": {\"type\": \"integer\"}, \"unit\": {\"type\": \"string\", \"enum\": [\"m\", \"y\"]}}, \
                \"required\": [\"amount\", \"years\"]}}}",
        Err(_) => false,
    };
    let bad: [&[u8]; 6] = [
        b"name=rm\ndescription=x\n",                                                 // a built-in's name
        b"name=Loan\ndescription=x\n",                                               // not a-z first
        b"name=a\ndescription=x\nparam=p float required\n",                          // unknown type
        b"name=a\ndescription=x\nparam=p number optional\nparam=q number required\n", // required after optional
        b"name=a\nparam=p number required\n",                                        // no description
        b"name=a\ndescription=x\ncolour=red\n",                                      // unknown key
    ];
    // argv: values in manifest order, a left-out optional ends them, a value after the gap is refused
    let ok2 = match parse(b"name=t\ndescription=x\nparam=a string required\nparam=b number optional\nparam=c number optional\n", &[]) {
        Ok(t) => argv(&t, &[("c", "3"), ("a", "x y")]).is_err()
            && argv(&t, &[("a", "x y")]).is_ok_and(|w| w == ["t", "x y"])
            && argv(&t, &[("c", "3"), ("b", "2"), ("a", "x")]).is_ok_and(|w| w == ["t", "x", "2", "3"]),
        Err(_) => false,
    };
    ok1 && ok2 && bad.iter().all(|b| parse(b, &[]).is_err())
}
