// add_note NOTE LINE: append LINE to /notes/NOTE.txt (created when missing).
use std::io::Write;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 { eprintln!("usage: add_note NOTE LINE"); std::process::exit(2) }
    let name = a[1].trim().trim_end_matches(".txt");
    if name.is_empty() || name.contains('/') || name.starts_with('.') {
        eprintln!("add_note: a note name, not a path"); std::process::exit(2)
    }
    let p = format!("/notes/{}.txt", name);
    match std::fs::OpenOptions::new().create(true).append(true).open(&p).and_then(|mut f| writeln!(f, "{}", a[2])) {
        Ok(()) => println!("added to {}: {}", p, a[2]),
        Err(e) => { eprintln!("add_note: {}: {}", p, e); std::process::exit(1) }
    }
}
