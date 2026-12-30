// Emscripten's settings for the page's module.  Any other target gets a program that does nothing.
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("emscripten") {
        return;
    }
    let exported = [
        "_main",
        "_malloc",
        "_free",
        "_ahead_open",
        "_ahead_position",
        "_ahead_play",
        "_ahead_ended",
        "_ahead_stands",
        "_ahead_respond",
        "_ahead_redeal",
        "_ahead_leave",
        "_ahead_result",
    ];
    for argument in [
        "-sMODULARIZE=1",
        "-sEXPORT_ES6=1",
        "-sENVIRONMENT=web,worker,node",
        "-sALLOW_MEMORY_GROWTH=1",
        // Lua runs the card scripts on this stack.
        "-sSTACK_SIZE=8MB",
        "-sEXPORTED_RUNTIME_METHODS=HEAPU8",
    ] {
        println!("cargo:rustc-link-arg-bins={argument}");
    }
    println!("cargo:rustc-link-arg-bins=-sEXPORTED_FUNCTIONS={}", exported.join(","));
}
