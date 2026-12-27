include!("../build.rs");

use std::sync::Mutex;

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let dir = Self(
            Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}-{}", std::process::id())),
        );
        // A killed run with the same process id may have left its files behind.
        dir.remove();
        fs::create_dir_all(&dir.0).unwrap();
        dir
    }

    fn profile_dir(&self) -> PathBuf {
        self.0
            .join("target")
            .join("debug")
    }

    fn remove(&self) {
        let profile_dir = self.profile_dir();
        for dir in [profile_dir.clone(), profile_dir.join("examples")] {
            // Read-only files can't be removed on Windows.
            let dll = dir.join("onnxruntime.dll");
            if let Ok(metadata) = fs::metadata(&dll) {
                let mut permissions = metadata.permissions();
                #[allow(clippy::permissions_set_readonly_false)]
                permissions.set_readonly(false);
                let _ = fs::set_permissions(&dll, permissions);
            }
        }
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        self.remove();
    }
}

fn copy_dlls(lib_dir: &Path, profile_dir: &Path) -> Result<(), DynError> {
    // Tests run in parallel, but environment variables are per process.
    static ENV_LOCK: Mutex<()> = Mutex::new(());
    let _guard = ENV_LOCK
        .lock()
        .unwrap();

    env::set_var("OUT_DIR", profile_dir.join("build/sherpa-onnx-sys-0/out"));
    env::set_var("PROFILE", "debug");
    copy_windows_runtime_dlls(lib_dir)
}

#[test]
fn up_to_date_dlls_are_not_overwritten() {
    let root = TempDir::new("up_to_date_dlls");

    let lib_dir = root
        .0
        .join("lib");
    fs::create_dir_all(&lib_dir).unwrap();
    fs::write(lib_dir.join("onnxruntime.dll"), "same").unwrap();
    fs::write(lib_dir.join("sherpa-onnx-c-api.dll"), "new!").unwrap();
    fs::write(lib_dir.join("sherpa-onnx-cxx-api.dll"), "missing").unwrap();

    let profile_dir = root.profile_dir();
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

    copy_dlls(&lib_dir, &profile_dir).unwrap();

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

#[test]
fn copy_error_names_the_destination() {
    let root = TempDir::new("copy_error");

    let lib_dir = root
        .0
        .join("lib");
    fs::create_dir_all(&lib_dir).unwrap();
    let dll = lib_dir.join("sherpa-onnx-c-api.dll");
    fs::write(&dll, "new").unwrap();

    // A directory can't be overwritten by a file on any platform.
    let profile_dir = root.profile_dir();
    let dest = profile_dir.join("sherpa-onnx-c-api.dll");
    fs::create_dir_all(&dest).unwrap();
    let os_error = fs::copy(&dll, &dest)
        .unwrap_err()
        .to_string();

    let error = copy_dlls(&lib_dir, &profile_dir)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(
            &dest
                .display()
                .to_string()
        ),
        "{error}"
    );
    assert!(error.contains(&os_error), "{error}");
}
