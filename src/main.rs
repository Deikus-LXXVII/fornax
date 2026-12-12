use std::path::Path;

fn invoked_name() -> String {
    std::env::args()
        .next()
        .as_deref()
        .and_then(|path| Path::new(path).file_name())
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn main() {
    let code = match invoked_name().as_str() {
        "fornax-mcp" => fornax::mcp::run_stdio(fornax::config::Config::from_env()),
        "fornax-daemon" => match fornax::daemon::run_daemon(fornax::config::Config::from_env()) {
            Ok(()) => 0,
            Err(message) => {
                eprintln!("{message}");
                1
            }
        },
        "fornax-relay" => fornax::relay_server::run_from_env(),
        _ => fornax::cli::run(std::env::args().skip(1).collect()),
    };
    std::process::exit(code);
}
