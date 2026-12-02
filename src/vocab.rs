use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VocabEntry {
    pub word: String,
    pub reading: String,
    pub meaning: String,
}

#[derive(Debug, Clone, Default)]
pub struct VocabStore {
    pub items: Vec<VocabEntry>,
    path: Option<PathBuf>,
}

impl VocabStore {
    pub fn load() -> Self {
        let path = Self::storage_path();
        let items = path
            .as_ref()
            .and_then(|p| fs::read_to_string(p).ok())
            .and_then(|raw| serde_json::from_str::<Vec<VocabEntry>>(&raw).ok())
            .unwrap_or_default();
        Self { items, path }
    }

    fn storage_path() -> Option<PathBuf> {
        let home = std::env::var_os("HOME")?;
        Some(PathBuf::from(home).join(".config").join("helio").join("vocab.json"))
    }

    pub fn contains(&self, word: &str) -> bool {
        let key = word.trim().to_lowercase();
        self.items.iter().any(|e| e.word.trim().to_lowercase() == key)
    }

    pub fn toggle(&mut self, word: String, reading: String, meaning: String) -> bool {
        let key = word.trim().to_lowercase();
        if let Some(idx) = self
            .items
            .iter()
            .position(|e| e.word.trim().to_lowercase() == key)
        {
            self.items.remove(idx);
            self.save();
            false
        } else {
            self.items.insert(
                0,
                VocabEntry {
                    word: word.trim().to_string(),
                    reading: reading.trim().to_string(),
                    meaning: meaning.trim().to_string(),
                },
            );
            self.save();
            true
        }
    }

    pub fn remove(&mut self, index: usize) {
        if index < self.items.len() {
            self.items.remove(index);
            self.save();
        }
    }

    pub fn to_markdown(&self) -> String {
        if self.items.is_empty() {
            return String::from("# Helio 生词本\n\n（暂无收藏）");
        }
        let mut out = String::from("# Helio 生词本\n\n");
        for item in &self.items {
            if item.reading.is_empty() {
                out.push_str(&format!("- **{}** — {}\n", item.word, item.meaning));
            } else {
                out.push_str(&format!(
                    "- **{}** `{}` — {}\n",
                    item.word, item.reading, item.meaning
                ));
            }
        }
        out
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
