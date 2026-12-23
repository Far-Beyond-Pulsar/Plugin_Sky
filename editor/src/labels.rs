//! What the level editor calls this plugin's entries, in the current language (`locales/`).

pub fn title() -> String {
    rust_i18n::t!("Sky.Section.Title").into_owned()
}

pub fn sidebar_title() -> String {
    rust_i18n::t!("Sky.Section.SidebarTitle").into_owned()
}

pub fn sidebar_missing() -> String {
    rust_i18n::t!("Sky.Section.SidebarMissing").into_owned()
}

pub fn missing_note() -> String {
    rust_i18n::t!("Sky.Section.MissingNote").into_owned()
}

pub fn create_sky() -> String {
    rust_i18n::t!("Sky.Section.Create").into_owned()
}
