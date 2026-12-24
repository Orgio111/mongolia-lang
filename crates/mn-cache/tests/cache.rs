use mn_cache::{hir_content_hash, sha256_hex, CacheStore};
use mn_core::{engine, frontend};
use std::{
    fs,
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT: AtomicUsize = AtomicUsize::new(0);

#[test]
fn sha256_matches_nist_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn en_and_mn_share_identical_content_hash_and_cache_detects_tampering() {
    let en = "fn main() { let x: i64 = 42; print(x); }";
    let mn = "функц main() { хувьсагч x: бүхэл64 = 42; хэвлэх(x); }";
    let p_en = frontend::parse(en).unwrap();
    let p_mn = frontend::parse(mn).unwrap();
    let c_en = engine::validate(&p_en).unwrap();
    let c_mn = engine::validate(&p_mn).unwrap();
    let h_en = hir_content_hash(&c_en);
    let h_mn = hir_content_hash(&c_mn);
    assert_eq!(
        h_en, h_mn,
        "EN and MN must share the exact same HIR SHA-256"
    );

    let dir = std::env::temp_dir().join(format!(
        "mn-cache-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&dir);
    let store = CacheStore::open(&dir).unwrap();
    assert!(store.get(&h_en).unwrap().is_none());

    let mnbc = c_en.mir().unwrap().compile(true).unwrap().encode().unwrap();
    store.put(&h_en, &mnbc).unwrap();
    assert_eq!(store.status().unwrap().entries, 1);
    assert_eq!(store.get(&h_mn).unwrap().as_deref(), Some(mnbc.as_slice()));

    // Tamper with one byte inside the cached payload
    let obj = store.object_path(&h_en).unwrap();
    let mut tampered = fs::read(&obj).unwrap();
    let last = tampered.len() - 1;
    tampered[last] ^= 0xFF;
    fs::write(&obj, tampered).unwrap();
    assert!(
        store.get(&h_en).is_err(),
        "tampered object must be rejected"
    );

    assert_eq!(store.clear().unwrap(), 1);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn en_and_mn_control_flow_and_match_share_identical_hash() {
    let en = r#"
fn main() {
    let mut x: i64 = 0;
    while x < 3 {
        if x == 1 {
            let v = match Some(x) {
                Some(n) => n,
                None => 0
            };
            print(v);
        }
        x = x + 1;
    }
}
"#;
    let mn = r#"
функц main() {
    хувьсагч өөрчлөгдөх x: бүхэл64 = 0;
    зуур x < 3 {
        хэрэв x == 1 {
            хувьсагч v = тохируулах Байгаа(x) {
                Байгаа(n) => n,
                Хоосон => 0
            };
            хэвлэх(v);
        }
        x = x + 1;
    }
}
"#;
    let p_en = frontend::parse(en).unwrap();
    let p_mn = frontend::parse(mn).unwrap();
    let c_en = engine::validate(&p_en).unwrap();
    let c_mn = engine::validate(&p_mn).unwrap();
    assert_eq!(hir_content_hash(&c_en), hir_content_hash(&c_mn));
}
