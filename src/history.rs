use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistoryItem {
    pub source: String,
    pub target: String,
    pub target_lang: String,
    pub timestamp_secs: u64,
}

#[derive(Debug, Clone, Default)]
pub struct HistoryStore {
    pub items: Vec<HistoryItem>,
    path: Option<PathBuf>,
}

impl HistoryStore {
    const MAX_ITEMS: usize = 80;

    pub fn load() -> Self {
        let path = Self::storage_path();
        let items = path
            .as_ref()
            .and_then(|p| fs::read_to_string(p).ok())
            .and_then(|raw| serde_json::from_str::<Vec<HistoryItem>>(&raw).ok())
            .unwrap_or_default();
        Self { items, path }
    }

    fn storage_path() -> Option<PathBuf> {
        let home = std::env::var_os("HOME")?;
        Some(PathBuf::from(home).join(".config").join("helio").join("history.json"))
    }

    pub fn record(&mut self, source: &str, target: &str, target_lang: &str) {
        let src = source.trim();
        let tgt = target.trim();
        if src.is_empty() || tgt.is_empty() {
            return;
        }
        self.items.retain(|i| i.source != src);
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        self.items.insert(
            0,
            HistoryItem {
                source: src.to_string(),
                target: tgt.to_string(),
                target_lang: target_lang.to_string(),
                timestamp_secs: ts,
            },
        );
        if self.items.len() > Self::MAX_ITEMS {
            self.items.truncate(Self::MAX_ITEMS);
        }
        self.save();
    }

    pub fn clear(&mut self) {
        self.items.clear();
        self.save();
    }

    pub fn remove(&mut self, index: usize) {
        if index < self.items.len() {
            self.items.remove(index);
            self.save();
        }
    }

    fn save(&self) {
        let Some(path) = &self.path else { return };
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(&self.items) {
            let _ = fs::write(path, json);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_history_dedup_and_order() {
        let mut store = HistoryStore::default();
        store.record("hello", "你好", "中文");
        store.record("world", "世界", "中文");
        store.record("hello", "哈喽", "中文");
        assert_eq!(store.items.len(), 2);
        assert_eq!(store.items[0].source, "hello");
        assert_eq!(store.items[0].target, "哈喽");
        assert_eq!(store.items[1].source, "world");
    }
}
