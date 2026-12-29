fn main() {
    // The engine keeps each duel in an arena by replacing the global C++
    // `operator new` and `operator delete`.  Python loads this library with
    // `dlopen`, after other libraries that carry their own: bind the engine's
    // calls to the ones compiled in here, or a restored snapshot goes wrong
    // (see the engine's `docs/snapshot-restore-prototype.md`).
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-Bsymbolic-functions");
    }
    // A page's module holds this crate (crates/ygo-ahead); the library made
    // beside it on the way there has no `main` and is not used.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("emscripten") {
        for argument in ["--no-entry", "-O0"] {
            println!("cargo:rustc-cdylib-link-arg={argument}");
        }
    }
    relist();
}

/// Compile `src/relist.cpp`, which replaces a hidden card of a duel by
/// another: written against the engine's own headers, and built with the
/// flags `ygo-policies-duel` builds the engine with.
fn relist() {
    let engine = std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap())
        .join("../../native/ygo-policies/vendor/ocgcore");
    cc::Build::new()
        .cpp(true)
        .file("src/relist.cpp")
        .include(&engine)
        .include(engine.join("lua/src"))
        .include(engine.join("lua"))
        .flag_if_supported("-std=c++17")
        .flag_if_supported("-Wno-unused-parameter")
        .define("OCGCORE_EXPORT_FUNCTIONS", None)
        .warnings(false)
        .opt_level(2)
        .compile("ygo_env_relist");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/relist.cpp");
    println!("cargo:rerun-if-changed={}", engine.display());
}
