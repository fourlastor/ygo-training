fn main() {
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
