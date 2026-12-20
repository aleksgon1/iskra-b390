fn increment_version(version: u32, amount: u32) -> Result<u32, &'static str> {
    version
        .checked_add(amount)
        .ok_or("Переполнение при увеличении версии")
}

fn main() {
    let original_version: u32 = 17;

    match increment_version(original_version, 5) {
        Ok(new_version) => println!("Новая версия: {}", new_version),
        Err(e) => eprintln!("Ошибка: {}", e),
    }

    // Пример переполнения
    match increment_version(u32::MAX, 5) {
        Ok(new_version) => println!("Новая версия: {}", new_version),
        Err(e) => eprintln!("Ошибка: {}", e),
    }
}

#[test] fn standard(){assert_eq!(increment_version(17,5), Ok(22));}
#[test] fn overflow(){assert!(increment_version(u32::MAX,5).is_err());}
#[test] fn exact_limit(){assert_eq!(increment_version(u32::MAX - 5, 5),Ok(u32::MAX));}
#[test] fn zero(){assert_eq!(increment_version(0,0),Ok(0));}
