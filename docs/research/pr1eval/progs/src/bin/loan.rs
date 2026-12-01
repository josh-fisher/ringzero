// loan AMOUNT RATE_PERCENT YEARS [EXTRA_PER_MONTH]: monthly payment and total interest of a fixed-rate loan.
fn num(a: &[String], i: usize, what: &str) -> f64 {
    match a.get(i).map(|s| s.parse::<f64>()) {
        Some(Ok(v)) if v.is_finite() && v >= 0.0 => v,
        _ => { eprintln!("loan: {} must be a number >= 0", what); std::process::exit(2) }
    }
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (p, r, y) = (num(&a, 1, "amount"), num(&a, 2, "rate_percent"), num(&a, 3, "years"));
    let extra = if a.len() > 4 { num(&a, 4, "extra_per_month") } else { 0.0 };
    let n = (y * 12.0).round();
    if n < 1.0 { eprintln!("loan: years must give at least one month"); std::process::exit(2) }
    let i = r / 1200.0;
    let pay = if i == 0.0 { p / n } else { p * i / (1.0 - (1.0 + i).powf(-n)) };
    let (mut bal, mut interest, mut months) = (p, 0.0, 0u32);
    while bal > 0.005 && months < 1200 {
        let it = bal * i;
        interest += it;
        bal = bal + it - (pay + extra);
        months += 1;
    }
    println!("monthly payment {:.2}", pay);
    if extra > 0.0 { println!("with {:.2} extra per month: paid off in {} months", extra, months); }
    println!("total interest {:.2}", interest);
    println!("total paid {:.2}", p + interest);
}
