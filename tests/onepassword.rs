mod common;

use common::TempDir;
use fornax::secrets::configured_secret;
use fornax::wake::{StoredT3LoginStore, T3LoginStore};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};

fn write_fake_op(directory: &Path) -> PathBuf {
    let program = directory.join("fake-op");
    let calls = directory.join("calls.log");
    let body = format!(
        "#!/bin/sh\nprintf '%s\\n' \"$*\" >> '{}'\ncase \"$3\" in\n  op://vault/good/credential) printf 'resolved-secret' ;;\n  op://vault/login/credential) printf '{{\"origin\":\"http://127.0.0.1:1\",\"client_id\":\"c1\",\"access_token\":\"tok\",\"expires_at\":4000000000}}' ;;\n  *) echo 'missing item' >&2; exit 1 ;;\nesac\n",
        calls.display()
    );
    std::fs::write(&program, body).unwrap();
    std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
    program
}

fn recorded_calls(directory: &Path) -> Vec<String> {
    std::fs::read_to_string(directory.join("calls.log"))
        .unwrap_or_default()
        .lines()
        .map(str::to_string)
        .collect()
}

#[test]
fn references_in_the_secrets_file_are_read_once_through_the_op_command() {
    let directory = TempDir::new("onepassword");
    let secrets_file = directory.path.join("secrets.env");
    let program = write_fake_op(directory.path.as_path());
    std::fs::write(
        &secrets_file,
        format!(
            "FORNAX_OP_BIN={}\nGOOD_SECRET=op://vault/good/credential\nBROKEN_SECRET=op://vault/absent/credential\nPLAIN_SECRET=written-in-clear\n",
            program.display()
        ),
    )
    .unwrap();
    std::env::set_var("FORNAX_SECRETS_FILE", &secrets_file);
    std::env::remove_var("FORNAX_OP_BIN");
    std::env::set_var("DIRECT_SECRET", "from-environment");
    std::env::set_var("REFERENCE_SECRET", "op://vault/good/credential");

    assert_eq!(configured_secret("GOOD_SECRET"), Ok(Some("resolved-secret".to_string())));
    assert_eq!(configured_secret("REFERENCE_SECRET"), Ok(Some("resolved-secret".to_string())));
    assert!(configured_secret("BROKEN_SECRET").is_err());
    assert!(configured_secret("BROKEN_SECRET").is_err());
    assert!(configured_secret("PLAIN_SECRET").is_err());
    assert_eq!(configured_secret("DIRECT_SECRET"), Ok(Some("from-environment".to_string())));
    assert_eq!(configured_secret("UNSET_SECRET"), Ok(None));
    std::env::set_var("FORNAX_SECRETS_FILE", &directory.path);
    assert!(configured_secret("UNSET_SECRET").is_err());
    std::env::set_var("FORNAX_SECRETS_FILE", &secrets_file);
    assert_eq!(
        recorded_calls(directory.path.as_path()),
        ["read --no-newline op://vault/good/credential", "read --no-newline op://vault/absent/credential"]
    );


    std::env::remove_var("FORNAX_TOKEN");
    std::env::remove_var("FORNAX_RELAY_ADMIN_TOKEN");
    std::env::remove_var("FORNAX_T3_LOGIN");
    std::fs::write(
        &secrets_file,
        format!(
            "FORNAX_OP_BIN={}\nFORNAX_TOKEN=op://vault/good/credential\nFORNAX_RELAY_ADMIN_TOKEN=op://vault/good/credential\nFORNAX_T3_LOGIN=op://vault/login/credential\n",
            program.display()
        ),
    )
    .unwrap();
    assert_eq!(fornax::daemon::resolve_auth_token().as_deref(), Ok("resolved-secret"));
    assert_eq!(fornax::config::Config::from_env().resolve_relay_admin_token(), "resolved-secret");
    assert_eq!(fornax::relay_server::RelayServerConfig::from_env().unwrap().admin_token, "resolved-secret");
    assert_eq!(StoredT3LoginStore::new().load().unwrap().client_id, "c1");
}

#[test]
fn servers_refuse_to_start_on_loopback_when_the_configured_token_cannot_be_read() {
    let directory = TempDir::new("onepassword-refuse");
    let program = write_fake_op(&directory.path);
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_fornax"))
        .arg0("fornax-daemon")
        .env("FORNAX_DATA_DIR", directory.path.join("data"))
        .env("FORNAX_HOST", "127.0.0.1")
        .env("FORNAX_PORT", "0")
        .env("FORNAX_OP_BIN", &program)
        .env("FORNAX_SECRETS_FILE", directory.path.join("absent.env"))
        .env("FORNAX_TOKEN", "op://vault/absent/credential")
        .output()
        .unwrap();
    assert!(!output.status.success());
    let message = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(message.contains("Refusing to start without the configured FORNAX_TOKEN"), "{message}");
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_fornax"))
        .arg0("fornax-relay")
        .env("FORNAX_RELAY_DATA_DIR", directory.path.join("relay"))
        .env("FORNAX_RELAY_WORKER_PORT", "0")
        .env("FORNAX_RELAY_ADMIN_PORT", "0")
        .env("FORNAX_OP_BIN", &program)
        .env("FORNAX_SECRETS_FILE", directory.path.join("absent.env"))
        .env("FORNAX_RELAY_ADMIN_TOKEN", "op://vault/absent/credential")
        .output()
        .unwrap();
    assert!(!output.status.success());
    let message = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(message.contains("Refusing to start without the configured FORNAX_RELAY_ADMIN_TOKEN"), "{message}");
}
