use crate::colab::ColabClient;
use crate::config::Config;
use crate::engine::Engine;
use crate::store::Store;
use crate::wake::{KeychainT3LoginStore, T3McpWaker};
use std::sync::Arc;

pub fn build_engine(cfg: Config) -> Result<Arc<Engine>, String> {
    let store = Arc::new(Store::open(&cfg.db_path())?);
    let colab = Arc::new(ColabClient::new(cfg.colab_bin.clone()));
    let t3_login_store = Arc::new(KeychainT3LoginStore::new());
    let thread_waker = Arc::new(T3McpWaker::new(t3_login_store.clone()));
    Ok(Arc::new(Engine::new(cfg, colab, store, t3_login_store, thread_waker)))
}
