include!("../build.rs");

#[test]
fn up_to_date_dlls_are_not_overwritten() {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("windows_runtime_dlls");
    let _ = fs::remove_dir_all(&root);

    let lib_dir = root.join("lib");
    fs::create_dir_all(&lib_dir).unwrap();
    fs::write(lib_dir.join("onnxruntime.dll"), "same").unwrap();
    fs::write(lib_dir.join("sherpa-onnx-c-api.dll"), "new!").unwrap();
    fs::write(lib_dir.join("sherpa-onnx-cxx-api.dll"), "missing").unwrap();

    let profile_dir = root.join("target").join("debug");
    let dest_dirs = [profile_dir.clone(), profile_dir.join("examples")];
    for dir in &dest_dirs {
        fs::create_dir_all(dir).unwrap();
        fs::write(dir.join("sherpa-onnx-c-api.dll"), "old!").unwrap();

        // Like a DLL loaded by a running process, a read-only file can be read
        // but not overwritten.
        let in_use = dir.join("onnxruntime.dll");
        fs::write(&in_use, "same").unwrap();
        let mut permissions = fs::metadata(&in_use).unwrap().permissions();
        permissions.set_readonly(true);
        fs::set_permissions(&in_use, permissions).unwrap();
    }

    env::set_var("OUT_DIR", profile_dir.join("build/sherpa-onnx-sys-0/out"));
    env::set_var("PROFILE", "debug");
    copy_windows_runtime_dlls(&lib_dir).unwrap();

    for dir in &dest_dirs {
        let in_use = dir.join("onnxruntime.dll");
        assert!(fs::metadata(&in_use).unwrap().permissions().readonly());
        for (name, expected) in [
            ("onnxruntime.dll", "same"),
            ("sherpa-onnx-c-api.dll", "new!"),
            ("sherpa-onnx-cxx-api.dll", "missing"),
        ] {
            assert_eq!(fs::read_to_string(dir.join(name)).unwrap(), expected);
        }
    }
}
