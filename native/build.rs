// Copyright (c) 2026 Hocine Benkelaya - NeuroBrix / nbxtensor (Apache-2.0)
//! Writes into the module the fingerprint of the native source it is compiled from. `nbxtensor/_native_loader.py`
//! computes the same one over the source tree it was imported from and refuses a module compiled from another source.
//! The two walks must stay the same: `tests/test_a_stale_native_module_is_refused_by_name.py` compares them.

use sha2::{Digest, Sha256};
use std::{env, fs, path::Path};

fn main() {
    let root = env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR");
    let root = Path::new(&root);
    let mut names = vec!["Cargo.toml".to_string(), "build.rs".to_string()];
    for entry in fs::read_dir(root.join("src")).expect("native/src is readable") {
        let path = entry.expect("native/src is readable").path();
        assert!(!path.is_dir(), "native/src holds a directory ({}): name its files in both walks first", path.display());
        if path.extension().is_some_and(|e| e == "rs") {
            names.push(format!("src/{}", path.file_name().unwrap().to_str().expect("a source file name is UTF-8")));
        }
    }
    names.sort();
    let mut hash = Sha256::new();
    for name in &names {
        println!("cargo:rerun-if-changed={name}");
        let text = fs::read_to_string(root.join(name)).expect("a source file is UTF-8").replace("\r\n", "\n");
        for part in [name.as_str(), &text] {
            hash.update((part.len() as u64).to_le_bytes());
            hash.update(part.as_bytes());
        }
    }
    println!("cargo:rerun-if-changed=src"); // a file added or removed
    println!("cargo:rustc-env=NBXTENSOR_NATIVE_SOURCE={:x}", hash.finalize());
}
