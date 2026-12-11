use crate::colab::ColabClient;
use crate::config::Config;
use crate::engine::Engine;
use crate::store::Store;
use crate::webhook::WebhookNotifier;
use std::sync::Arc;

pub fn build_engine(cfg: Config) -> Result<Arc<Engine>, String> {
    let store = Arc::new(Store::open(&cfg.db_path())?);
    let colab = Arc::new(ColabClient::new(cfg.colab_bin.clone()));
    let notifier = Arc::new(WebhookNotifier::new());
    Ok(Arc::new(Engine::new(cfg, colab, store, notifier)))
}
