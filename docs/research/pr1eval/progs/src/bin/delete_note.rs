// delete_note NOTE: delete /notes/NOTE.txt.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 { eprintln!("usage: delete_note NOTE"); std::process::exit(2) }
    let name = a[1].trim().trim_end_matches(".txt");
    if name.is_empty() || name.contains('/') || name.starts_with('.') {
        eprintln!("delete_note: a note name, not a path"); std::process::exit(2)
    }
    let p = format!("/notes/{}.txt", name);
    match std::fs::remove_file(&p) {
        Ok(()) => println!("deleted {}", p),
        Err(e) => { eprintln!("delete_note: {}: {}", p, e); std::process::exit(1) }
    }
}
