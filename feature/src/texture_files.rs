//! The sky textures' files: the code a row carries for each.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use crate::source;

fn file_table() -> &'static Mutex<Vec<PathBuf>> {
    static TABLE: OnceLock<Mutex<Vec<PathBuf>>> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(Vec::new()))
}

/// The source code of the project file at `path` (the same path always gets the
/// same code). An empty path is [`source::NONE`].
pub fn file_source(path: &Path) -> u32 {
    if path.as_os_str().is_empty() {
        return source::NONE;
    }
    let mut table = file_table().lock().unwrap_or_else(|e| e.into_inner());
    let index = match table.iter().position(|known| known == path) {
        Some(index) => index,
        None => {
            table.push(path.to_path_buf());
            table.len() - 1
        }
    };
    source::FILE | index as u32
}

/// The file behind a [`source::FILE`] code.
pub fn file_path(code: u32) -> Option<PathBuf> {
    if code & source::FILE == 0 {
        return None;
    }
    let table = file_table().lock().unwrap_or_else(|e| e.into_inner());
    table.get((code & !source::FILE) as usize).cloned()
}
